//! Per-GPU telemetry aggregation, `nvidia-smi` fallback polling, and lightweight JSON `/metrics` HTTP endpoint.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::Serialize;

use crate::dev_fee::DevFeeAudit;
use crate::nvml::normalize_pci_bus_id;

const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);
const NVIDIA_SMI_MIN_INTERVAL: Duration = Duration::from_secs(5);
const HTTP_CLIENT_TIMEOUT: Duration = Duration::from_millis(500);
const HTTP_MAX_CONCURRENT_CLIENTS: usize = 4;

#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuTelemetrySnapshot {
    pub device_idx: i32,
    pub pci_bus_id: String,
    pub gpu_name: String,
    pub sku_name: String,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub static_vram_mib: f64,
    pub rounds_completed: u64,
    pub effective_tflops: f64,
    pub burst_tflops: f64,
    pub gpu_share_pct: f64,
    pub tiles_per_sec: f64,
    pub hits_found: u64,
    pub hits_verified: u64,
    pub hits_submitted: u64,
    pub hits_accepted: u64,
    /// R5b-05 (OQ-024): shares accepted into `pearl-gateway`'s local proving queue (NOT pool
    /// acceptance; exported separately as `result="queued_gateway"` in Prometheus).
    pub hits_queued_gateway: u64,
    pub hits_rejected: u64,
    pub hits_dropped_backpressure: u64,
    pub hits_ring_overflow: u64,
    pub stale_jobs: u64,
    pub watchdog_restarts: u64,
    pub sdc_canaries_passed: u64,
    pub sdc_canaries_failed: u64,
    pub vf_backoff_steps: u64,
    pub core_offset_mhz: Option<i32>,
    pub canary_failures_golden: u64,
    pub canary_failures_dmr: u64,
    pub canary_failures_local_verify: u64,
    pub last_fault_smid: Option<u32>,
    pub vf_state: String,
    pub thermal_cap_pct: u32,
    pub auto_yield_state: String,
    pub last_round_ms: f64,
    pub last_heartbeat_unix_s: u64,
    pub status: String,
    pub power_w: Option<f64>,
    pub temp_c: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub fan_pct: Option<u32>,
    pub vram_used_mib: Option<f64>,
    pub vram_free_mib: Option<f64>,
    pub display_active: Option<bool>,
    pub throttle_reasons: Option<u64>,
    pub ecc_uncorrected: Option<u64>,
    pub tflops_per_watt: Option<f64>,
    /// SM count used for `peak_pct_at_clk` (R2 W0 0d).
    pub sm_count: i32,
    /// `power_metrics::decode_throttle_reasons(throttle_reasons)`, e.g. `SW_PWR_CAP`.
    pub throttle_decoded: Option<String>,
    /// Board energy per FP8 MAC (pJ) from the fast-tier power and effective TF/s.
    pub pj_per_mac: Option<f64>,
    /// Effective TF/s as % of dense FP8 peak at the sampled SM clock.
    pub peak_pct_at_clk: Option<f64>,
    /// `--power-save` state (proposal P4): `off`, `armed`, `locked`, `refused` or
    /// `hook_active` (`PowerSaveState::as_str`).
    pub power_save_state: String,
    /// Why power-save is refused, retrying or releasing, when there is a reason to show.
    pub power_save_reason: Option<String>,
    /// Active operand mode (`"stock"` default, `"eco"` opt-in).
    pub operands: String,
    /// Session median SM clock (MHz) over observed positive NVML samples (B14 Step 0).
    pub median_sm_clock_mhz: Option<f64>,
    /// Last non-zero burst/kernel TF/s retained across shutdown for Fleet summary peak reporting.
    #[serde(skip)]
    pub last_active_burst_tflops: f64,
}

impl GpuTelemetrySnapshot {
    /// Clears instantaneous throughput rates when a GPU is paused, thermally throttled,
    /// resetting, recovering, or stopped so `/metrics` never reports stale figures.
    pub fn zero_instantaneous_rates(&mut self) {
        self.effective_tflops = 0.0;
        self.burst_tflops = 0.0;
        self.tiles_per_sec = 0.0;
        self.tflops_per_watt = None;
        self.pj_per_mac = None;
        self.peak_pct_at_clk = None;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetTelemetrySnapshot {
    pub uptime_s: u64,
    pub timestamp_unix_s: u64,
    pub total_effective_tflops: f64,
    pub total_burst_tflops: f64,
    pub total_tiles_per_sec: f64,
    pub total_power_w: Option<f64>,
    pub fleet_tflops_per_watt: Option<f64>,
    pub total_hits_verified: u64,
    pub total_hits_submitted: u64,
    pub total_hits_accepted: u64,
    pub total_hits_rejected: u64,
    pub total_hits_dropped_backpressure: u64,
    pub total_hits_ring_overflow: u64,
    pub total_stale_jobs: u64,
    pub dev_fee_pct: f64,
    pub dev_fee_active: bool,
    pub dev_fee_seconds: u64,
    pub dev_fee_millis: u64,
    pub dev_fee_rounds: u64,
    pub user_rounds: u64,
    pub measured_dev_fee_pct: f64,
    pub dev_fee_wallet: String,
    pub dev_fee_pools: Vec<String>,
    pub dev_fee_windows_completed: u64,
    pub dev_fee_windows_skipped_disconnected: u64,
    pub dev_fee_windows_skipped_no_overlap: u64,
    pub dev_fee_windows_aborted_early: u64,
    pub gpus: Vec<GpuTelemetrySnapshot>,
}

/// Pearl consensus hashrate: `TH/s = effective TFLOP/s * 0.5` (same factor as `hiveos/h-stats.sh`).
const PEARL_TH_PER_TFLOP: f64 = 0.5;

/// Build the periodic console statistics table from a fleet snapshot (hashrate in Pearl TH/s).
pub fn stats_view(
    snap: &FleetTelemetrySnapshot,
    history: &crate::stats_view::HashrateHistory,
) -> crate::stats_view::StatsView {
    use crate::stats_view::{GpuRow, StatsView, short_gpu_name};
    let gpus = snap
        .gpus
        .iter()
        .map(|g| GpuRow {
            id: g.device_idx,
            name: short_gpu_name(&g.gpu_name),
            th_s: g.effective_tflops * PEARL_TH_PER_TFLOP,
            power_w: g.power_w,
            eff_th_w: g.tflops_per_watt.map(|e| e * PEARL_TH_PER_TFLOP),
            fan_pct: g.fan_pct,
            temp_c: g.temp_c,
            core_mhz: g.sm_clock_mhz,
            mem_mhz: g.mem_clock_mhz,
            accepted: g.hits_accepted,
            rejected: g.hits_rejected,
            status: if g.status == "mining" && g.thermal_cap_pct < 100 {
                format!("cap {}%", g.thermal_cap_pct)
            } else {
                g.status.replace('_', " ")
            },
        })
        .collect();
    StatsView {
        version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_s: snap.uptime_s,
        gpus,
        total_th_s: snap.total_effective_tflops * PEARL_TH_PER_TFLOP,
        total_power_w: snap.total_power_w,
        total_eff_th_w: snap.fleet_tflops_per_watt.map(|e| e * PEARL_TH_PER_TFLOP),
        accepted: snap.total_hits_accepted,
        rejected: snap.total_hits_rejected,
        stale: snap.total_stale_jobs,
        averages: history.standard_rows(),
    }
}

#[derive(Clone)]
pub struct TelemetryStore {
    inner: Arc<RwLock<Vec<GpuTelemetrySnapshot>>>,
    sm_clock_history: Arc<RwLock<std::collections::HashMap<i32, Vec<u32>>>>,
    dev_fee: DevFeeAudit,
    started_at: Instant,
}

impl TelemetryStore {
    #[cfg(test)]
    pub fn new(initial: Vec<GpuTelemetrySnapshot>) -> Self {
        Self::new_with_dev_fee(initial, DevFeeAudit::new(0.0))
    }

    pub fn new_with_dev_fee(initial: Vec<GpuTelemetrySnapshot>, dev_fee: DevFeeAudit) -> Self {
        Self {
            inner: Arc::new(RwLock::new(initial)),
            sm_clock_history: Arc::new(RwLock::new(std::collections::HashMap::new())),
            dev_fee,
            started_at: Instant::now(),
        }
    }

    pub fn dev_fee_audit(&self) -> &DevFeeAudit {
        &self.dev_fee
    }

    pub fn update_gpu(&self, device_idx: i32, f: impl FnOnce(&mut GpuTelemetrySnapshot)) {
        const MAX_SM_CLOCK_SAMPLES: usize = 4096;
        let mut guard = self.inner.write().unwrap();
        if let Some(slot) = guard.iter_mut().find(|g| g.device_idx == device_idx) {
            let prev_clk = slot.sm_clock_mhz;
            f(slot);
            if let Some(clk) = slot.sm_clock_mhz.filter(|&c| c > 0)
                && (prev_clk != Some(clk) || slot.median_sm_clock_mhz.is_none())
            {
                let mut hist = self.sm_clock_history.write().unwrap();
                let buf = hist.entry(device_idx).or_default();
                if buf.len() >= MAX_SM_CLOCK_SAMPLES {
                    buf.remove(0);
                }
                buf.push(clk);
                slot.median_sm_clock_mhz =
                    crate::power_metrics::SmClockStats::from_samples(buf).map(|s| s.median_mhz);
            }
        }
    }

    pub fn read_gpus(&self) -> Vec<GpuTelemetrySnapshot> {
        self.inner.read().unwrap().clone()
    }

    pub fn snapshot(&self) -> FleetTelemetrySnapshot {
        let gpus = self.read_gpus();
        let total_effective_tflops: f64 = gpus.iter().map(|g| g.effective_tflops).sum();
        let total_burst_tflops: f64 = gpus.iter().map(|g| g.burst_tflops).sum();
        let total_tiles_per_sec: f64 = gpus.iter().map(|g| g.tiles_per_sec).sum();
        let any_power = gpus.iter().any(|g| g.power_w.is_some());
        let total_power_w = if any_power {
            Some(gpus.iter().filter_map(|g| g.power_w).sum())
        } else {
            None
        };
        let fleet_tflops_per_watt = total_power_w.and_then(|p| {
            if p > 0.0 {
                Some(total_effective_tflops / p)
            } else {
                None
            }
        });
        let fee_snap = self.dev_fee.snapshot();
        FleetTelemetrySnapshot {
            uptime_s: self.started_at.elapsed().as_secs(),
            timestamp_unix_s: unix_now_s(),
            total_effective_tflops,
            total_burst_tflops,
            total_tiles_per_sec,
            total_power_w,
            fleet_tflops_per_watt,
            total_hits_verified: gpus.iter().map(|g| g.hits_verified).sum(),
            total_hits_submitted: gpus.iter().map(|g| g.hits_submitted).sum(),
            total_hits_accepted: gpus.iter().map(|g| g.hits_accepted).sum(),
            total_hits_rejected: gpus.iter().map(|g| g.hits_rejected).sum(),
            total_hits_dropped_backpressure: gpus.iter().map(|g| g.hits_dropped_backpressure).sum(),
            total_hits_ring_overflow: gpus.iter().map(|g| g.hits_ring_overflow).sum(),
            total_stale_jobs: gpus.iter().map(|g| g.stale_jobs).sum(),
            dev_fee_pct: fee_snap.dev_fee_pct,
            dev_fee_active: fee_snap.dev_fee_active,
            dev_fee_seconds: fee_snap.dev_fee_seconds,
            dev_fee_millis: fee_snap.dev_fee_millis,
            dev_fee_rounds: fee_snap.dev_fee_rounds,
            user_rounds: fee_snap.user_rounds,
            measured_dev_fee_pct: fee_snap.measured_dev_fee_pct,
            dev_fee_wallet: fee_snap.dev_fee_wallet,
            dev_fee_pools: fee_snap.dev_fee_pools,
            dev_fee_windows_completed: fee_snap.dev_fee_windows_completed,
            dev_fee_windows_skipped_disconnected: fee_snap.dev_fee_windows_skipped_disconnected,
            dev_fee_windows_skipped_no_overlap: fee_snap.dev_fee_windows_skipped_no_overlap,
            dev_fee_windows_aborted_early: fee_snap.dev_fee_windows_aborted_early,
            gpus,
        }
    }
}

/// The `--power-save` part of the periodic console line, e.g. `power-save gpu0=locked`.
/// `None` when no GPU has power-save configured (every state `off` with no reason).
pub fn format_power_save_status(gpus: &[GpuTelemetrySnapshot]) -> Option<String> {
    let parts: Vec<String> = gpus
        .iter()
        .filter(|g| g.power_save_state != "off" || g.power_save_reason.is_some())
        .map(|g| {
            let flag = if g.power_save_reason.is_some() {
                "*"
            } else {
                ""
            };
            format!("gpu{}={}{flag}", g.device_idx, g.power_save_state)
        })
        .collect();
    (!parts.is_empty()).then(|| format!("power-save {}", parts.join(" ")))
}

pub fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Normalizes a `--metrics-bind` address so bare ports or empty strings bind strictly
/// to loopback (`127.0.0.1`) by default.
pub fn normalize_metrics_bind(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "127.0.0.1:9191".to_string();
    }
    if let Some(port) = trimmed.strip_prefix(':') {
        return format!("127.0.0.1:{port}");
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return format!("127.0.0.1:{trimmed}");
    }
    trimmed.to_string()
}

#[derive(Debug, Clone)]
pub struct NvidiaSmiSample {
    pub pci_bus_id: String,
    pub power_w: f64,
    pub temp_c: f64,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub fan_pct: Option<u32>,
}

static NVIDIA_SMI_CACHE: OnceLock<Mutex<(Option<Instant>, Vec<NvidiaSmiSample>)>> = OnceLock::new();

/// Fallback poller for live GPU thermals, power draw, fan speed, and clocks via `nvidia-smi`,
/// matched strictly on canonical `pci.bus_id`, throttled to `>= 5.0 s`, and bounded by a hard
/// 3-second child timeout.
pub fn poll_nvidia_smi_stats() -> Vec<NvidiaSmiSample> {
    let cache = NVIDIA_SMI_CACHE.get_or_init(|| Mutex::new((None, Vec::new())));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(last) = guard.0
            && last.elapsed() < NVIDIA_SMI_MIN_INTERVAL
        {
            return guard.1.clone();
        }
    }

    let fresh = poll_nvidia_smi_stats_uncached();
    {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = Some(Instant::now());
        guard.1 = fresh.clone();
    }
    fresh
}

fn poll_nvidia_smi_stats_uncached() -> Vec<NvidiaSmiSample> {
    #[cfg(unix)]
    let smi_bin = if std::path::Path::new("/usr/bin/nvidia-smi").exists() {
        "/usr/bin/nvidia-smi"
    } else {
        "nvidia-smi"
    };
    #[cfg(not(unix))]
    let smi_bin = "nvidia-smi";

    let Ok(mut child) = Command::new(smi_bin)
        .args([
            "--query-gpu=pci.bus_id,power.draw,temperature.gpu,clocks.sm,clocks.mem,fan.speed",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Vec::new();
    };

    let deadline = Instant::now() + NVIDIA_SMI_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Vec::new();
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Vec::new();
            }
        }
    };

    if !status.is_some_and(|s| s.success()) {
        return Vec::new();
    }

    let mut raw_stdout = Vec::new();
    if let Some(mut stdout) = child.stdout.take()
        && stdout.read_to_end(&mut raw_stdout).is_err()
    {
        return Vec::new();
    }

    parse_nvidia_smi_csv(&String::from_utf8_lossy(&raw_stdout))
}

fn parse_nvidia_smi_csv(text: &str) -> Vec<NvidiaSmiSample> {
    let mut samples = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 5 {
            continue;
        }
        let pci_bus_id = normalize_pci_bus_id(parts[0]);
        if pci_bus_id.is_empty() {
            continue;
        }
        let Ok(power_w) = parts[1].parse::<f64>() else {
            continue;
        };
        let Ok(temp_c) = parts[2].parse::<f64>() else {
            continue;
        };
        let Ok(sm_clock_mhz) = parts[3].parse::<u32>() else {
            continue;
        };
        let Ok(mem_clock_mhz) = parts[4].parse::<u32>() else {
            continue;
        };
        let fan_pct = parts.get(5).and_then(|s| s.parse::<u32>().ok());
        samples.push(NvidiaSmiSample {
            pci_bus_id,
            power_w,
            temp_c,
            sm_clock_mhz,
            mem_clock_mhz,
            fan_pct,
        });
    }
    samples
}

fn escape_prom_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// Renders fleet and per-GPU telemetry in Prometheus text exposition format 0.0.4.
pub fn render_prometheus_metrics(snap: &FleetTelemetrySnapshot) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(2048);

    let _ = writeln!(out, "# HELP fp8_uptime_seconds Miner uptime in seconds.");
    let _ = writeln!(out, "# TYPE fp8_uptime_seconds gauge");
    let _ = writeln!(out, "fp8_uptime_seconds {}", snap.uptime_s);

    let _ = writeln!(
        out,
        "# HELP fp8_fleet_hashrate_ths Fleet effective Pearl hashrate in TH/s."
    );
    let _ = writeln!(out, "# TYPE fp8_fleet_hashrate_ths gauge");
    let _ = writeln!(
        out,
        "fp8_fleet_hashrate_ths {:.6}",
        snap.total_effective_tflops * 0.5
    );

    let _ = writeln!(
        out,
        "# HELP fp8_fleet_tflops Fleet effective FP8 compute throughput in TFLOP/s."
    );
    let _ = writeln!(out, "# TYPE fp8_fleet_tflops gauge");
    let _ = writeln!(out, "fp8_fleet_tflops {:.6}", snap.total_effective_tflops);

    if let Some(p) = snap.total_power_w {
        let _ = writeln!(
            out,
            "# HELP fp8_fleet_power_watts Fleet GPU power draw in watts."
        );
        let _ = writeln!(out, "# TYPE fp8_fleet_power_watts gauge");
        let _ = writeln!(out, "fp8_fleet_power_watts {:.3}", p);
    }
    if let Some(eff) = snap.fleet_tflops_per_watt {
        let _ = writeln!(
            out,
            "# HELP fp8_fleet_efficiency_tf_per_w Fleet efficiency in TFLOP/W."
        );
        let _ = writeln!(out, "# TYPE fp8_fleet_efficiency_tf_per_w gauge");
        let _ = writeln!(out, "fp8_fleet_efficiency_tf_per_w {:.6}", eff);
    }

    let _ = writeln!(
        out,
        "# HELP fp8_hashrate_ths Per-GPU effective Pearl hashrate in TH/s."
    );
    let _ = writeln!(out, "# TYPE fp8_hashrate_ths gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_hashrate_ths{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.6}",
            g.device_idx,
            g.effective_tflops * 0.5
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_tflops Per-GPU effective FP8 compute throughput in TFLOP/s."
    );
    let _ = writeln!(out, "# TYPE fp8_tflops gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_tflops{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.6}",
            g.device_idx, g.effective_tflops
        );
    }

    let _ = writeln!(out, "# HELP fp8_power_watts Per-GPU power draw in watts.");
    let _ = writeln!(out, "# TYPE fp8_power_watts gauge");
    for g in &snap.gpus {
        if let Some(p) = g.power_w {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_power_watts{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.3}",
                g.device_idx, p
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_throttle_reasons_mask Raw NVML clocks-event (throttle) reason bitmask per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_throttle_reasons_mask gauge");
    for g in &snap.gpus {
        if let Some(mask) = g.throttle_reasons {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_throttle_reasons_mask{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {mask}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_efficiency_tf_per_w Per-GPU compute efficiency in TFLOP/W."
    );
    let _ = writeln!(out, "# TYPE fp8_efficiency_tf_per_w gauge");
    for g in &snap.gpus {
        if let Some(eff) = g.tflops_per_watt {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_efficiency_tf_per_w{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.6}",
                g.device_idx, eff
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_temp_celsius Per-GPU core temperature in degrees Celsius."
    );
    let _ = writeln!(out, "# TYPE fp8_temp_celsius gauge");
    for g in &snap.gpus {
        if let Some(t) = g.temp_c {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_temp_celsius{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.2}",
                g.device_idx, t
            );
        }
    }

    let _ = writeln!(out, "# HELP fp8_sm_clock_mhz Per-GPU SM core clock in MHz.");
    let _ = writeln!(out, "# TYPE fp8_sm_clock_mhz gauge");
    for g in &snap.gpus {
        if let Some(mhz) = g.sm_clock_mhz {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_sm_clock_mhz{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {mhz}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(out, "# HELP fp8_mem_clock_mhz Per-GPU memory clock in MHz.");
    let _ = writeln!(out, "# TYPE fp8_mem_clock_mhz gauge");
    for g in &snap.gpus {
        if let Some(mhz) = g.mem_clock_mhz {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_mem_clock_mhz{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {mhz}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(out, "# HELP fp8_vram_used_mib Per-GPU VRAM usage in MiB.");
    let _ = writeln!(out, "# TYPE fp8_vram_used_mib gauge");
    for g in &snap.gpus {
        if let Some(mib) = g.vram_used_mib {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_vram_used_mib{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {:.2}",
                g.device_idx, mib
            );
        }
    }

    let _ = writeln!(out, "# HELP fp8_fan_pct Per-GPU fan speed percentage.");
    let _ = writeln!(out, "# TYPE fp8_fan_pct gauge");
    for g in &snap.gpus {
        if let Some(fan) = g.fan_pct {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_fan_pct{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {fan}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_thermal_cap_pct Per-GPU proportional thermal duty-cycle cap percentage."
    );
    let _ = writeln!(out, "# TYPE fp8_thermal_cap_pct gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_thermal_cap_pct{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.thermal_cap_pct
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_power_save_state Per-GPU --power-save state (one series per state, 1 = current)."
    );
    let _ = writeln!(out, "# TYPE fp8_power_save_state gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        for st in crate::power_save::PowerSaveState::ALL {
            let _ = writeln!(
                out,
                "fp8_power_save_state{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\",state=\"{}\"}} {}",
                g.device_idx,
                st.as_str(),
                u8::from(g.power_save_state == st.as_str())
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_watchdog_restarts_total Total watchdog Stage-1 resets per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_watchdog_restarts_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_watchdog_restarts_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.watchdog_restarts
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_hits_ring_overflow_total Total GPU hit-ring overflow events per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_hits_ring_overflow_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_hits_ring_overflow_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.hits_ring_overflow
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_status Per-GPU operational status label (value=1)."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_status gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let st = escape_prom_label(&g.status);
        let _ = writeln!(
            out,
            "fp8_gpu_status{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\",status=\"{st}\"}} 1",
            g.device_idx
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_healthy Per-GPU health indicator (1=healthy, 0=faulted)."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_healthy gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let healthy = u8::from(!matches!(
            g.status.as_str(),
            "faulted" | "fatal_error" | "sdc_fault"
        ));
        let _ = writeln!(
            out,
            "fp8_gpu_healthy{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {healthy}",
            g.device_idx
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_shares_total Total shares by outcome per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_shares_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        for (result, val) in [
            ("verified", g.hits_verified),
            ("submitted", g.hits_submitted),
            ("accepted", g.hits_accepted),
            ("queued_gateway", g.hits_queued_gateway),
            ("rejected", g.hits_rejected),
            ("dropped", g.hits_dropped_backpressure),
        ] {
            let _ = writeln!(
                out,
                "fp8_shares_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\",result=\"{result}\"}} {val}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_stale_jobs_total Total stale shares/jobs skipped per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_stale_jobs_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_stale_jobs_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.stale_jobs
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_sdc_canary_failures_total Total silent data corruption canary failures per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_sdc_canary_failures_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_sdc_canary_failures_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.sdc_canaries_failed
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_vf_backoff_steps_total Total closed-loop V/f backoff steps taken per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_vf_backoff_steps_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let _ = writeln!(
            out,
            "fp8_gpu_vf_backoff_steps_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {}",
            g.device_idx, g.vf_backoff_steps
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_core_offset_mhz Active NVML core clock V/f offset in MHz per GPU."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_core_offset_mhz gauge");
    for g in &snap.gpus {
        if let Some(off) = g.core_offset_mhz {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_gpu_core_offset_mhz{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {off}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_canary_failures_total Per-GPU SDC canary failures broken down by detection layer."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_canary_failures_total counter");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        for (layer, val) in [
            ("golden", g.canary_failures_golden),
            ("dmr", g.canary_failures_dmr),
            ("local_verify", g.canary_failures_local_verify),
        ] {
            let _ = writeln!(
                out,
                "fp8_gpu_canary_failures_total{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\",layer=\"{layer}\"}} {val}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_last_fault_smid Last hardware SM index (%smid) that failed a Layer A golden canary."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_last_fault_smid gauge");
    for g in &snap.gpus {
        if let Some(smid) = g.last_fault_smid {
            let pci = escape_prom_label(&g.pci_bus_id);
            let sku = escape_prom_label(&g.sku_name);
            let _ = writeln!(
                out,
                "fp8_gpu_last_fault_smid{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\"}} {smid}",
                g.device_idx
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP fp8_gpu_vf_state Active V/f backoff state machine state per GPU (1=active)."
    );
    let _ = writeln!(out, "# TYPE fp8_gpu_vf_state gauge");
    for g in &snap.gpus {
        let pci = escape_prom_label(&g.pci_bus_id);
        let sku = escape_prom_label(&g.sku_name);
        let st = escape_prom_label(&g.vf_state);
        let _ = writeln!(
            out,
            "fp8_gpu_vf_state{{gpu=\"{}\",pci=\"{pci}\",sku=\"{sku}\",state=\"{st}\"}} 1",
            g.device_idx
        );
    }

    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_pct Configured effective dev-fee percentage."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_pct gauge");
    let _ = writeln!(out, "fp8_dev_fee_pct {:.4}", snap.dev_fee_pct);

    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_active Whether a dev-fee window is currently active (1=active, 0=inactive)."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_active gauge");
    let _ = writeln!(out, "fp8_dev_fee_active {}", u8::from(snap.dev_fee_active));

    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_millis_total Cumulative dev-fee window time in milliseconds."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_millis_total counter");
    let _ = writeln!(out, "fp8_dev_fee_millis_total {}", snap.dev_fee_millis);

    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_rounds_total Cumulative rounds executed for dev-fee windows."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_rounds_total counter");
    let _ = writeln!(out, "fp8_dev_fee_rounds_total {}", snap.dev_fee_rounds);

    let _ = writeln!(
        out,
        "# HELP fp8_user_rounds_total Cumulative rounds executed for the user."
    );
    let _ = writeln!(out, "# TYPE fp8_user_rounds_total counter");
    let _ = writeln!(out, "fp8_user_rounds_total {}", snap.user_rounds);

    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_windows_total Dev-fee window lifecycle counts by outcome."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_windows_total counter");
    for (outcome, val) in [
        ("completed", snap.dev_fee_windows_completed),
        (
            "skipped_disconnected",
            snap.dev_fee_windows_skipped_disconnected,
        ),
        (
            "skipped_no_overlap",
            snap.dev_fee_windows_skipped_no_overlap,
        ),
        ("aborted_early", snap.dev_fee_windows_aborted_early),
    ] {
        let _ = writeln!(
            out,
            "fp8_dev_fee_windows_total{{outcome=\"{outcome}\"}} {val}"
        );
    }

    let dev_wallet_lbl = escape_prom_label(&snap.dev_fee_wallet);
    let dev_pools_lbl = escape_prom_label(&snap.dev_fee_pools.join(","));
    let _ = writeln!(
        out,
        "# HELP fp8_dev_fee_info Auditable dev-fee wallet and pool endpoints."
    );
    let _ = writeln!(out, "# TYPE fp8_dev_fee_info gauge");
    let _ = writeln!(
        out,
        "fp8_dev_fee_info{{wallet=\"{dev_wallet_lbl}\",pools=\"{dev_pools_lbl}\"}} 1"
    );

    out
}

fn handle_http_client(mut stream: TcpStream, store: &TelemetryStore) {
    const MAX_HTTP_REQ_BYTES: usize = 4096;
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(HTTP_CLIENT_TIMEOUT));

    let deadline = Instant::now() + HTTP_CLIENT_TIMEOUT;
    let mut raw = Vec::with_capacity(256);
    let mut buf = [0u8; 512];
    let mut got_line = false;
    while raw.len() < MAX_HTTP_REQ_BYTES {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        if remaining.is_zero() {
            return;
        }
        let _ = stream.set_read_timeout(Some(remaining.min(Duration::from_millis(250))));
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let take = n.min(MAX_HTTP_REQ_BYTES - raw.len());
                raw.extend_from_slice(&buf[..take]);
                if raw.contains(&b'\n') {
                    got_line = true;
                    break;
                }
                if take < n {
                    let resp = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    return;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if (e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut)
                    && Instant::now() < deadline =>
            {
                continue;
            }
            Err(_) => return,
        }
    }
    if !got_line {
        if raw.len() >= MAX_HTTP_REQ_BYTES {
            let resp = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
        return;
    }

    let first_nl = raw.iter().position(|&b| b == b'\n').unwrap_or(raw.len());
    let req_line = String::from_utf8_lossy(&raw[..first_nl]);
    let path = req_line.split_whitespace().nth(1).unwrap_or("/");
    let (status, content_type, body) = match path {
        "/metrics" | "/metrics/" => {
            let snap = store.snapshot();
            match serde_json::to_string_pretty(&snap) {
                Ok(json) => ("200 OK", "application/json", json),
                Err(e) => (
                    "500 Internal Server Error",
                    "application/json",
                    format!("{{\"error\":\"{e}\"}}\n"),
                ),
            }
        }
        "/metrics/prometheus" | "/metrics/prometheus/" => {
            let snap = store.snapshot();
            (
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                render_prometheus_metrics(&snap),
            )
        }
        "/health" | "/health/" => {
            let snap = store.snapshot();
            (
                "200 OK",
                "application/json",
                format!(
                    "{{\"status\":\"ok\",\"active_gpus\":{}}}\n",
                    snap.gpus.len()
                ),
            )
        }
        _ => (
            "404 Not Found",
            "application/json",
            "{\"error\":\"not_found\"}\n".to_string(),
        ),
    };

    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

struct ActiveClientGuard(Arc<AtomicUsize>);

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Spawns a bounded-concurrency lightweight HTTP server exposing `GET /metrics`,
/// `GET /metrics/prometheus`, and `GET /health` (max 4 concurrent handler threads so a slow
/// scraper never stalls other scrapers or HiveOS stats polls).
pub fn spawn_metrics_server(
    bind_addr: &str,
    store: TelemetryStore,
    stop: Arc<AtomicBool>,
) -> Result<(SocketAddr, JoinHandle<()>)> {
    let normalized = normalize_metrics_bind(bind_addr);
    let listener = TcpListener::bind(&normalized)
        .with_context(|| format!("failed to bind metrics server on {normalized}"))?;
    let local_addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;

    let active_clients = Arc::new(AtomicUsize::new(0));
    let handle = thread::Builder::new()
        .name("fp8-metrics-http".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _addr)) => {
                        // Reserve a bounded concurrency slot atomically.
                        let mut reserved = false;
                        let mut cur = active_clients.load(Ordering::Acquire);
                        while cur < HTTP_MAX_CONCURRENT_CLIENTS {
                            match active_clients.compare_exchange(
                                cur,
                                cur + 1,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            ) {
                                Ok(_) => {
                                    reserved = true;
                                    break;
                                }
                                Err(next) => cur = next,
                            }
                        }
                        if !reserved {
                            let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
                            let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.flush();
                            continue;
                        }
                        let guard = ActiveClientGuard(Arc::clone(&active_clients));
                        let store_c = store.clone();
                        let spawn_res = thread::Builder::new()
                            .name("fp8-metrics-req".into())
                            .spawn(move || {
                                let _slot_guard = guard;
                                handle_http_client(stream, &store_c);
                            });
                        if spawn_res.is_err() {
                            // Guard was moved into closure (already dropped on spawn failure).
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        })?;

    Ok((local_addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn stats_view_maps_snapshot_to_pearl_units() {
        let gpu = |idx: i32, status: &str, temp: Option<f64>| GpuTelemetrySnapshot {
            device_idx: idx,
            pci_bus_id: format!("00000000:0{}:00.0", idx + 1),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            sku_name: "rtx5090".into(),
            m: 4096,
            n: 10880,
            k: 5120,
            static_vram_mib: 108.0,
            rounds_completed: 1,
            effective_tflops: 731.78,
            burst_tflops: 744.53,
            gpu_share_pct: 100.0,
            tiles_per_sec: 2.81e6,
            hits_found: 12,
            hits_verified: 12,
            hits_submitted: 12,
            hits_accepted: 12,
            hits_rejected: 0,
            hits_dropped_backpressure: 0,
            hits_ring_overflow: 0,
            stale_jobs: 0,
            watchdog_restarts: 0,
            sdc_canaries_passed: 0,
            sdc_canaries_failed: 0,
            vf_backoff_steps: 0,
            core_offset_mhz: None,
            canary_failures_golden: 0,
            canary_failures_dmr: 0,
            canary_failures_local_verify: 0,
            last_fault_smid: None,
            vf_state: "mining".into(),
            thermal_cap_pct: if temp.is_some() { 100 } else { 90 },
            auto_yield_state: "off".into(),
            last_round_ms: 0.4,
            last_heartbeat_unix_s: 0,
            status: status.into(),
            power_w: Some(555.4),
            temp_c: temp,
            sm_clock_mhz: Some(2294),
            mem_clock_mhz: Some(14001),
            fan_pct: Some(62),
            vram_used_mib: None,
            vram_free_mib: None,
            display_active: Some(false),
            throttle_reasons: None,
            ecc_uncorrected: None,
            tflops_per_watt: Some(1.318),
            ..Default::default()
        };
        let store = TelemetryStore::new(vec![
            gpu(0, "mining", Some(53.0)),
            gpu(1, "thermal_pause", None),
        ]);
        let mut history = crate::stats_view::HashrateHistory::default();
        history.push(60, 731.78);
        let v = stats_view(&store.snapshot(), &history);
        assert_eq!(v.gpus.len(), 2);
        assert_eq!(v.gpus[0].name, "RTX 5090");
        assert!((v.gpus[0].th_s - 365.89).abs() < 1e-9);
        assert!((v.gpus[0].eff_th_w.unwrap() - 0.659).abs() < 1e-9);
        assert_eq!(v.gpus[0].temp_c, Some(53.0));
        assert_eq!(v.gpus[0].fan_pct, Some(62));
        assert_eq!(v.gpus[0].status, "mining");
        assert_eq!(v.gpus[1].status, "thermal pause");
        assert!((v.total_th_s - 731.78).abs() < 1e-9);
        assert_eq!(v.accepted, 24);
        assert_eq!(v.averages[0], ("1 min", Some(731.78)));
    }

    #[test]
    fn normalize_metrics_bind_defaults_to_loopback() {
        assert_eq!(normalize_metrics_bind(""), "127.0.0.1:9191");
        assert_eq!(normalize_metrics_bind("9191"), "127.0.0.1:9191");
        assert_eq!(normalize_metrics_bind(":9292"), "127.0.0.1:9292");
        assert_eq!(normalize_metrics_bind("0.0.0.0:9191"), "0.0.0.0:9191");
    }

    #[test]
    fn parse_nvidia_smi_csv_normalizes_pci_bus_id() {
        let rows = parse_nvidia_smi_csv("00000000:01:00.0, 450.25, 62, 2850, 14001\n");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].pci_bus_id, "00000000:01:00.0");
        assert_eq!(rows[0].sm_clock_mhz, 2850);
    }

    fn sample_gpu_snapshot() -> GpuTelemetrySnapshot {
        GpuTelemetrySnapshot {
            device_idx: 0,
            pci_bus_id: "00000000:01:00.0".into(),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            sku_name: "rtx5090".into(),
            m: 4096,
            n: 4096,
            k: 4096,
            static_vram_mib: 108.22,
            rounds_completed: 42,
            effective_tflops: 310.5,
            burst_tflops: 310.5,
            gpu_share_pct: 100.0,
            tiles_per_sec: 74_000_000.0,
            hits_found: 3,
            hits_verified: 3,
            hits_submitted: 2,
            hits_accepted: 2,
            hits_queued_gateway: 0,
            hits_rejected: 0,
            hits_dropped_backpressure: 1,
            hits_ring_overflow: 2,
            stale_jobs: 4,
            watchdog_restarts: 0,
            sdc_canaries_passed: 3,
            sdc_canaries_failed: 0,
            vf_backoff_steps: 1,
            core_offset_mhz: Some(165),
            canary_failures_golden: 1,
            canary_failures_dmr: 0,
            canary_failures_local_verify: 0,
            last_fault_smid: Some(42),
            vf_state: "probation".into(),
            thermal_cap_pct: 100,
            auto_yield_state: "off".into(),
            last_round_ms: 0.443,
            last_heartbeat_unix_s: unix_now_s(),
            status: "mining".into(),
            power_w: Some(450.0),
            temp_c: Some(61.0),
            sm_clock_mhz: Some(2850),
            mem_clock_mhz: Some(16801),
            fan_pct: Some(55),
            vram_used_mib: Some(2048.0),
            vram_free_mib: Some(30559.0),
            display_active: Some(true),
            throttle_reasons: Some(0x4),
            ecc_uncorrected: None,
            tflops_per_watt: Some(0.69),
            sm_count: 170,
            throttle_decoded: Some("SW_PWR_CAP".into()),
            pj_per_mac: Some(2.9),
            peak_pct_at_clk: Some(64.4),
            power_save_state: "locked".into(),
            power_save_reason: None,
            operands: "stock".into(),
            median_sm_clock_mhz: Some(2850.0),
            last_active_burst_tflops: 310.5,
        }
    }

    /// Proposal P4: `power_save_state` is in `/metrics` (with its reason) and Prometheus (one
    /// series per state), and the console line names each power-save GPU's state, `*` when
    /// there is a reason, staying silent when power-save is not in use.
    #[test]
    fn power_save_state_is_in_metrics_prometheus_and_console() {
        let mut refused_gpu = sample_gpu_snapshot();
        refused_gpu.power_save_state = "refused".into();
        refused_gpu.power_save_reason = Some("NVML rc=4".into());
        let snap = TelemetryStore::new(vec![refused_gpu]).snapshot();
        let json = serde_json::to_value(&snap).unwrap();
        assert_eq!(
            json["gpus"][0]["power_save_state"].as_str(),
            Some("refused")
        );
        assert_eq!(
            json["gpus"][0]["power_save_reason"].as_str(),
            Some("NVML rc=4")
        );
        let prom = render_prometheus_metrics(&snap);
        let series = |state: &str, v: u8| {
            format!(
                "fp8_power_save_state{{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\",state=\"{state}\"}} {v}"
            )
        };
        assert!(prom.contains(&series("refused", 1)), "{prom}");
        for other in ["off", "armed", "locked", "hook_active"] {
            assert!(prom.contains(&series(other, 0)), "{other}");
        }

        let mut off = sample_gpu_snapshot();
        off.power_save_state = "off".into();
        assert_eq!(format_power_save_status(std::slice::from_ref(&off)), None);
        let mut locked = sample_gpu_snapshot();
        locked.device_idx = 1;
        let mut refused = sample_gpu_snapshot();
        refused.device_idx = 2;
        refused.power_save_state = "refused".into();
        refused.power_save_reason = Some("NVML rc=4".into());
        assert_eq!(
            format_power_save_status(&[off, locked, refused]).as_deref(),
            Some("power-save gpu1=locked gpu2=refused*")
        );
    }

    #[test]
    fn metrics_http_server_serves_health_and_json_and_stops_cleanly() {
        let store = TelemetryStore::new(vec![sample_gpu_snapshot()]);

        let stop = Arc::new(AtomicBool::new(false));
        let (addr, handle) = spawn_metrics_server("127.0.0.1:0", store, Arc::clone(&stop)).unwrap();

        let http_get = |path: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(
                s,
                "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut buf = String::new();
            s.read_to_string(&mut buf).unwrap();
            buf
        };

        let health = http_get("/health");
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"active_gpus\":1"));

        let metrics = http_get("/metrics");
        assert!(metrics.starts_with("HTTP/1.1 200 OK"));
        let (_, body) = metrics.split_once("\r\n\r\n").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(parsed["gpus"][0]["rounds_completed"].as_u64(), Some(42));
        assert_eq!(parsed["gpus"][0]["sku_name"].as_str(), Some("rtx5090"));
        assert_eq!(
            parsed["gpus"][0]["pci_bus_id"].as_str(),
            Some("00000000:01:00.0")
        );
        assert_eq!(parsed["total_hits_dropped_backpressure"].as_u64(), Some(1));
        assert_eq!(parsed["total_hits_ring_overflow"].as_u64(), Some(2));
        assert_eq!(parsed["total_stale_jobs"].as_u64(), Some(4));

        let prom = http_get("/metrics/prometheus");
        assert!(prom.starts_with("HTTP/1.1 200 OK"));
        assert!(prom.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"));
        assert!(prom.contains(
            "fp8_hashrate_ths{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 155.250000"
        ));
        assert!(
            prom.contains(
                "fp8_tflops{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 310.500000"
            )
        );
        assert!(prom.contains(
            "fp8_power_watts{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 450.000"
        ));
        assert!(prom.contains(
            "fp8_efficiency_tf_per_w{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 0.690000"
        ));
        assert!(prom.contains(
            "fp8_temp_celsius{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 61.00"
        ));
        assert!(
            prom.contains(
                "fp8_sm_clock_mhz{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 2850"
            )
        );
        assert!(prom.contains(
            "fp8_mem_clock_mhz{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 16801"
        ));
        assert!(prom.contains(
            "fp8_vram_used_mib{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 2048.00"
        ));
        assert!(
            prom.contains("fp8_fan_pct{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 55")
        );
        assert!(prom.contains(
            "fp8_thermal_cap_pct{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 100"
        ));
        assert!(prom.contains(
            "fp8_watchdog_restarts_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 0"
        ));
        assert!(prom.contains(
            "fp8_hits_ring_overflow_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 2"
        ));
        assert!(prom.contains(
            "fp8_gpu_status{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\",status=\"mining\"} 1"
        ));
        assert!(
            prom.contains("fp8_gpu_healthy{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 1")
        );
        assert!(prom.contains("fp8_shares_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\",result=\"accepted\"} 2"));
        assert!(prom.contains(
            "fp8_stale_jobs_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 4"
        ));
        assert!(prom.contains(
            "fp8_sdc_canary_failures_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 0"
        ));
        assert!(prom.contains(
            "fp8_gpu_vf_backoff_steps_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 1"
        ));
        assert!(prom.contains(
            "fp8_gpu_core_offset_mhz{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 165"
        ));
        assert!(prom.contains("fp8_gpu_canary_failures_total{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\",layer=\"golden\"} 1"));
        assert!(prom.contains(
            "fp8_gpu_last_fault_smid{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 42"
        ));
        assert!(prom.contains("fp8_gpu_vf_state{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\",state=\"probation\"} 1"));
        assert!(prom.contains(
            "fp8_throttle_reasons_mask{gpu=\"0\",pci=\"00000000:01:00.0\",sku=\"rtx5090\"} 4"
        ));
        assert_eq!(
            parsed["gpus"][0]["throttle_decoded"].as_str(),
            Some("SW_PWR_CAP")
        );
        assert_eq!(parsed["gpus"][0]["sm_count"].as_i64(), Some(170));
        assert!(parsed["gpus"][0]["pj_per_mac"].as_f64().is_some());
        assert!(prom.contains("fp8_dev_fee_pct 0.0000"));
        assert!(prom.contains("fp8_dev_fee_millis_total 0"));
        assert!(prom.contains("fp8_dev_fee_windows_total{outcome=\"completed\"} 0"));
        assert!(prom.contains(&format!(
            "fp8_dev_fee_info{{wallet=\"{}\",pools=",
            crate::dev_fee::resolve_dev_fee_wallet()
        )));

        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();
    }

    #[test]
    fn m8_metrics_http_server_rejects_oversized_request_and_stays_responsive() {
        let store = TelemetryStore::new(Vec::new());
        let stop = Arc::new(AtomicBool::new(false));
        let (addr, handle) = spawn_metrics_server("127.0.0.1:0", store, Arc::clone(&stop)).unwrap();

        // Client 1 sends >4 KiB with no newline (previously unbounded read_line / blocking risk).
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let oversized = vec![b'A'; 8192];
            let _ = s.write_all(&oversized);
            let _ = s.flush();
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            assert!(
                resp.starts_with("HTTP/1.1 431"),
                "expected 431 for oversized request, got: {resp:?}"
            );
        }

        // Client 2 immediately gets a healthy 200 OK response.
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            write!(
                s,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            assert!(
                resp.starts_with("HTTP/1.1 200 OK"),
                "unexpected response: {resp:?}"
            );
        }

        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();
    }
}

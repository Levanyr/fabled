//! Continuous live FP8 benchmark mode (`fp8-miner bench`).
//!
//! Runs the 100% GPU-resident Certificate v4 / PIP-3 FP8 pipeline in a continuous loop
//! until Ctrl-C (or `--duration`), printing live `TH/s`, `TF/s`, clocks, temperature,
//! power, `GH/W`, `% peak @ clk`, and optional comparison against Pearl's reference
//! FP8 miner baseline. Zero pool/wallet required, 0.0% dev fee, zero clock mutations.

use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Result, ensure};
use fp8_cuda_sys::{Fp8GemmConfig, Fp8PipelineConfig, GemmMode, GpuPipeline, get_device_info};
use fp8_protocol::v4_bridge::{build_dense_plain_proof_v4, verify_plain_proof_v4};
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::HashId,
};

use crate::autotune::efficiency_geometry_for_device;
use crate::config::PerGpuOverride;
use crate::nvml::{NvmlSession, normalize_pci_bus_id};
use crate::oq043_guard::Oq043Action;
use crate::power_metrics;
use crate::worker::{
    MinerClockGuards, best_effort_zero_offsets_before_drain, resolve_sku_for_device,
};

/// CLI / caller options for `fp8-miner bench`.
#[derive(Debug, Clone)]
pub struct LiveBenchConfig {
    pub device: i32,
    pub config: Option<PathBuf>,
    pub efficiency: bool,
    pub m: Option<i32>,
    pub n: Option<i32>,
    pub k: Option<i32>,
    pub swizzle: Option<i32>,
    pub block_k: i32,
    pub stages: i32,
    pub blocks_per_sm: Option<i32>,
    pub tile: Option<(i32, i32)>,
    pub interval_secs: f64,
    pub duration_secs: Option<f64>,
    pub verify_startup: bool,
    pub ref_ths: Option<f64>,
    pub ref_watts: Option<f64>,
    pub json: bool,
    pub power_limit_w: Option<u32>,
    pub core_clock_mhz: Option<u32>,
    pub core_clock_lock: bool,
    pub core_offset_mhz: Option<i32>,
    pub mem_clock_mhz: Option<u32>,
    pub core_voltage_mv: Option<u32>,
    pub core_voltage_dry_run: bool,
    pub voff_mode: crate::core_voltage::VoffMode,
    pub operand_mode: fp8_protocol::OperandMode,
    pub allow_eco_uv: bool,
}

/// Stock Pearl reference FP8 miner baseline for comparison (`TH/s` and `W`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PearlRefBaseline {
    pub label: &'static str,
    pub ths: f64,
    pub watts: f64,
}

impl PearlRefBaseline {
    pub fn gh_per_w(self) -> f64 {
        if self.watts > 0.0 {
            (self.ths * 1000.0) / self.watts
        } else {
            0.0
        }
    }
}

/// Computed relative gains against a [`PearlRefBaseline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PearlRefDelta {
    pub speed_pct: f64,
    pub eff_pct: Option<f64>,
}

/// Returns known published stock Pearl reference FP8 miner baselines by GPU name,
/// if available. Callers can always override with `--ref-ths` / `--ref-watts`.
pub fn known_pearl_ref_baseline(gpu_name: &str) -> Option<PearlRefBaseline> {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("5070 ti") {
        Some(PearlRefBaseline {
            label: "Pearl ref stock (5070 Ti)",
            ths: 149.0,
            watts: 300.0,
        })
    } else {
        None
    }
}

/// Resolves the active reference baseline from explicit CLI overrides or known defaults.
pub fn resolve_pearl_ref_baseline(
    gpu_name: &str,
    ref_ths: Option<f64>,
    ref_watts: Option<f64>,
) -> Option<PearlRefBaseline> {
    match (ref_ths, ref_watts) {
        (Some(ths), Some(watts)) if ths > 0.0 && watts > 0.0 => Some(PearlRefBaseline {
            label: "Pearl ref",
            ths,
            watts,
        }),
        (Some(ths), None) if ths > 0.0 => Some(PearlRefBaseline {
            label: "Pearl ref",
            ths,
            watts: 0.0,
        }),
        _ => known_pearl_ref_baseline(gpu_name),
    }
}

/// Computes speed (`%` faster/slower) and efficiency (`%` more/less efficient) vs reference.
pub fn compare_against_pearl_ref(
    measured_ths: f64,
    measured_watts: Option<f64>,
    baseline: PearlRefBaseline,
) -> Option<PearlRefDelta> {
    if baseline.ths <= 0.0 || measured_ths <= 0.0 {
        return None;
    }
    let speed_pct = ((measured_ths / baseline.ths) - 1.0) * 100.0;
    let eff_pct = match measured_watts {
        Some(w) if w > 0.0 && baseline.watts > 0.0 => {
            let cur_ghw = (measured_ths * 1000.0) / w;
            let ref_ghw = baseline.gh_per_w();
            (ref_ghw > 0.0).then_some(((cur_ghw / ref_ghw) - 1.0) * 100.0)
        }
        _ => None,
    };
    Some(PearlRefDelta { speed_pct, eff_pct })
}

/// Shortens `"NVIDIA GeForce RTX 5090"` -> `"RTX 5090"` for compact table display.
pub fn short_gpu_name(name: &str) -> String {
    let trimmed = name
        .trim()
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.trim().strip_prefix("NVIDIA "))
        .unwrap_or(name.trim());
    if trimmed.len() <= 16 {
        trimmed.to_string()
    } else {
        trimmed.chars().take(16).collect()
    }
}

/// Formats uptime seconds compactly (`42s`, `3m 05s`, `1h 04m`).
pub fn format_uptime(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

/// Adapts the GPU burst round count to hit `interval_secs` smoothly, aligned to 64 rounds.
pub fn adaptive_rounds_for_interval(ms_per_round: f64, interval_secs: f64) -> u32 {
    if !ms_per_round.is_finite() || ms_per_round <= 0.0 {
        return 512;
    }
    let raw = ((interval_secs.max(0.5) * 1000.0) / ms_per_round).round() as u32;
    let snapped = (raw / 64).max(1) * 64;
    snapped.clamp(64, 65_536)
}

pub fn run_live_bench(cfg: LiveBenchConfig) -> Result<()> {
    ensure!(
        cfg.interval_secs.is_finite() && cfg.interval_secs >= 0.5,
        "--interval must be >= 0.5 seconds"
    );
    if let Some(d) = cfg.duration_secs {
        ensure!(d.is_finite() && d > 0.0, "--duration must be > 0 seconds");
    }
    if let Some(t) = cfg.ref_ths {
        ensure!(t.is_finite() && t > 0.0, "--ref-ths must be > 0");
    }
    if let Some(w) = cfg.ref_watts {
        ensure!(w.is_finite() && w > 0.0, "--ref-watts must be > 0");
    }

    let dev_info = get_device_info(cfg.device)?;
    let sku = resolve_sku_for_device(&dev_info, cfg.config.as_ref())?;
    let (base_m, base_n, base_k) = if cfg.efficiency {
        efficiency_geometry_for_device(dev_info.sm_count, dev_info.l2_cache_bytes)
    } else {
        (
            sku.default_m as i32,
            sku.default_n as i32,
            sku.default_k as i32,
        )
    };
    let eff_m = cfg.m.unwrap_or(base_m);
    let eff_n = cfg.n.unwrap_or(base_n);
    let eff_k = cfg.k.unwrap_or(base_k);
    let (eff_h, eff_w) = cfg
        .tile
        .unwrap_or((sku.lottery_h as i32, sku.lottery_w as i32));
    let eff_swz = cfg.swizzle.unwrap_or(sku.swizzle_group as i32);
    let bps = cfg.blocks_per_sm.unwrap_or(sku.blocks_per_sm as i32);

    let pipe_cfg = Fp8PipelineConfig {
        device_idx: cfg.device,
        m: eff_m,
        n: eff_n,
        k: eff_k,
        lottery_h: eff_h,
        lottery_w: eff_w,
        chunk_len: 1024,
        gemm_cfg: Fp8GemmConfig {
            mode: GemmMode::MxF8F6F4 as i32,
            swizzle_group: eff_swz,
            blocks_per_sm: bps,
            block_k: cfg.block_k,
            stages: cfg.stages,
        },
        vram_budget_bytes: sku.vram_budget_mb * 1024 * 1024,
    };

    let canonical_pci = normalize_pci_bus_id(&dev_info.pci_bus_id);
    let parsed_cv = match cfg.core_voltage_mv {
        Some(mv) => crate::core_voltage::validate_core_voltage_mv(mv)?,
        None => None,
    };
    let is_gb202 = crate::core_voltage::is_gb202_die(&dev_info.name, Some(dev_info.sm_count))
        || crate::core_voltage::is_gb202_die(&sku.name, Some(sku.sm_count as i32));
    crate::core_voltage::validate_gb202_eco_uv_guard(
        is_gb202,
        cfg.operand_mode,
        parsed_cv.is_some(),
        cfg.allow_eco_uv,
    )?;
    if let Some(mv) = parsed_cv {
        let has_full_lock = cfg.core_clock_mhz.is_some_and(|c| c > 0) && cfg.core_clock_lock;
        crate::core_voltage::validate_write_policy(
            mv,
            false,
            has_full_lock,
            crate::core_voltage::is_effective_root(),
            cfg.core_voltage_dry_run,
        )?;
    }
    if cfg.core_voltage_dry_run {
        crate::core_voltage::run_probe_zero_write(&canonical_pci, parsed_cv)?;
        return Ok(());
    }
    if let Some(mv) = parsed_cv {
        crate::core_voltage::precheck_offset_guard_live(
            &canonical_pci,
            mv,
            cfg.core_offset_mhz.unwrap_or(0),
            false,
        )?;
    }

    let mut ov_map = HashMap::new();
    if cfg.power_limit_w.is_some()
        || cfg.core_clock_mhz.is_some()
        || cfg.core_offset_mhz.is_some()
        || cfg.mem_clock_mhz.is_some()
        || parsed_cv.is_some()
    {
        let ov = PerGpuOverride {
            power_limit_w: cfg.power_limit_w.filter(|&w| w > 0),
            core_clock_mhz: cfg.core_clock_mhz.filter(|&c| c > 0),
            core_clock_lock: cfg.core_clock_lock,
            core_offset_mhz: cfg.core_offset_mhz,
            mem_clock_mhz: cfg.mem_clock_mhz.filter(|&m| m > 0),
            core_voltage_mv: parsed_cv,
            voff_mode: cfg.voff_mode,
            ..Default::default()
        };
        ov_map.insert(cfg.device, ov);
    }
    let clock_guard = MinerClockGuards::apply_checked(
        &[(cfg.device, canonical_pci.clone())],
        &ov_map,
        &HashMap::new(),
        false,
        "bench",
    )?;
    if clock_guard.is_core_voltage_applied(cfg.device) {
        let rep = crate::canary::run_selftest(cfg.device)?;
        eprintln!(
            "[core-voltage][gpu={} pci={canonical_pci}] post-apply selftest PASS (B200 0-ULP + Layer A {}/{} SMs + Layer B DMR)",
            cfg.device, rep.layer_a_canary.raw.sms_tested, rep.layer_a_canary.raw.sm_count
        );
    }
    let mut oq043 = clock_guard.oq043_guard_for(cfg.device);
    if let Some(msg) = oq043.take_startup_inactive_log() {
        eprintln!("{msg}");
    }

    let mut pipe = GpuPipeline::new(pipe_cfg)?;
    pipe.set_operand_mode(cfg.operand_mode, 0xB13E_C000u64 ^ (cfg.device as u64))?;
    if cfg.operand_mode.is_eco() && !cfg.json {
        println!("operands: {} (opt-in)", pipe.operand_mode());
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop_sig = Arc::clone(&stop);
    let abort_handle = pipe.abort_handle();
    let _ = ctrlc::set_handler(move || {
        // OQ-043: zero core offset while GPU launches are still in flight before aborting.
        best_effort_zero_offsets_before_drain();
        stop_sig.store(true, Ordering::SeqCst);
        abort_handle.set_abort(true);
    });

    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x11u8; 32],
            merkle_root: [0x22u8; 32],
            timestamp: 1_770_000_000,
            nbits: 0x0300_0001,
        },
        proof_commitment: [0x33u8; 32],
    };
    let proposed = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x44u8; 32],
        timestamp: 1_770_000_194,
        nbits: 0x0300_0001,
    };

    // Optional startup 0-ULP zk-pow v4 verification before entering the live loop.
    let mut verified_tag = "unverified";
    if cfg.verify_startup {
        let verify_nbits = 0x1e00_0200;
        let mut proposed_verify = proposed;
        proposed_verify.nbits = verify_nbits;
        pipe.clear_hits()?;
        pipe.update_job_from_headers(
            1,
            &proposed_verify,
            &parent,
            0x5090_120A_0001,
            verify_nbits,
            true,
        )?;
        pipe.run_rounds(1000, 16, true)?;
        let (hits, _ovf) = pipe.poll_hits(64)?;
        ensure!(
            !hits.is_empty(),
            "startup zk-pow v4 verification found no winning tile in 16 rounds"
        );
        let openings = pipe.extract_opening_for_hit(&hits[0])?;
        let hash_id = HashId::from_chunk_len(pipe_cfg.chunk_len as usize)
            .ok_or_else(|| anyhow::anyhow!("unsupported chunk_len {}", pipe_cfg.chunk_len))?;
        let proof = build_dense_plain_proof_v4(
            parent,
            vec![],
            eff_m as u32,
            eff_n as u32,
            eff_k as u32,
            eff_h as u32,
            eff_w as u32,
            hash_id,
            openings.a_values,
            openings.a_scales,
            openings.b_values,
            openings.b_scales,
        );
        verify_plain_proof_v4(&proposed_verify, &proof, Some(verify_nbits))?;
        verified_tag = "zk-pow v4 OK";
    }

    // Load steady-state benchmark job and warm up CUDA graphs.
    pipe.clear_hits()?;
    pipe.update_job_from_headers(
        2,
        &proposed,
        &parent,
        0x5090_120A_0001,
        0x0300_0001,
        !cfg.verify_startup,
    )?;
    let t_warm = Instant::now();
    pipe.run_rounds(0, 128, false)?;
    let warm_ms_per_round = (t_warm.elapsed().as_secs_f64() * 1000.0) / 128.0;
    pipe.clear_hits()?;
    crate::worker::run_deferred_core_voltage_for_pipeline(
        cfg.device,
        &canonical_pci,
        &mut pipe,
        &clock_guard,
        || stop.load(Ordering::Relaxed),
    )?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }

    let nvml = NvmlSession::shared().and_then(|s| {
        let h = s.device_by_pci_bus_id(&canonical_pci).ok()?;
        Some((s, h))
    });
    let ref_baseline = resolve_pearl_ref_baseline(&dev_info.name, cfg.ref_ths, cfg.ref_watts);
    let gpu_short = short_gpu_name(&dev_info.name);
    let ops_per_round = 2.0 * (eff_m as f64) * (eff_n as f64) * (eff_k as f64);
    let is_tty = io::stdout().is_terminal() && !cfg.json;

    let start = Instant::now();
    let mut nonce: u64 = 128;
    let mut rounds_per_tick = adaptive_rounds_for_interval(warm_ms_per_round, cfg.interval_secs);
    let mut total_rounds: u64 = 0;
    let mut total_exec_secs: f64 = 0.0;
    let mut total_kernel_secs: f64 = 0.0;
    let mut sm_clock_samples: Vec<u32> = Vec::new();
    let mut last_rendered_lines: usize = 0;

    while !stop.load(Ordering::Relaxed) {
        if let Some(max_s) = cfg.duration_secs
            && start.elapsed().as_secs_f64() >= max_s
        {
            break;
        }

        let t0 = Instant::now();
        let executed = pipe.run_rounds(nonce, rounds_per_tick, false)?;
        let dt = t0.elapsed().as_secs_f64();
        let kernel_ms = pipe.last_kernel_ms();
        if executed == 0 || dt <= 0.0 {
            break;
        }
        nonce = nonce.wrapping_add(u64::from(executed));
        total_rounds += u64::from(executed);
        total_exec_secs += dt;
        if kernel_ms > 0.0 {
            total_kernel_secs += kernel_ms * 1e-3;
        }

        let ms_per_round = (dt * 1000.0) / f64::from(executed);
        rounds_per_tick = adaptive_rounds_for_interval(ms_per_round, cfg.interval_secs);

        let tick_tflops = (ops_per_round * f64::from(executed)) / dt / 1e12;
        let tick_ths = tick_tflops * 0.5;
        let avg_tflops = (ops_per_round * total_rounds as f64) / total_exec_secs / 1e12;
        let avg_ths = avg_tflops * 0.5;

        let (sm_clk, mem_clk, temp_c, power_w, fan_pct) = if let Some((s, h)) = &nvml {
            let fast = s.poll_device_fast(h);
            let slow = s.poll_device_slow(h, false);
            if let Some(action) = oq043.observe_sm_clock(Instant::now(), true, fast.sm_clock_mhz) {
                match action {
                    Oq043Action::TightenLock { new_lock_mhz, .. } => {
                        match s.set_gpu_locked_clocks(h, new_lock_mhz, new_lock_mhz) {
                            Ok(()) => {
                                oq043.confirm_tightened(new_lock_mhz);
                                clock_guard.update_tightened_lock(cfg.device, new_lock_mhz);
                                eprintln!("{}", action.format_log_line());
                            }
                            Err(rc) => {
                                eprintln!(
                                    "[OQ-043][gpu={} pci={canonical_pci}] warning: failed to tighten full SM lock to {new_lock_mhz} MHz (NVML rc={rc})",
                                    cfg.device
                                );
                            }
                        }
                    }
                    Oq043Action::LogInactiveOnce(_) => {
                        eprintln!("{}", action.format_log_line());
                    }
                }
            }
            (
                fast.sm_clock_mhz,
                slow.mem_clock_mhz,
                fast.temp_c,
                fast.power_w,
                fast.fan_pct,
            )
        } else {
            (None, None, None, None, None)
        };

        if let Some(c) = sm_clk.filter(|&c| c > 0) {
            sm_clock_samples.push(c);
        }
        let ghw = power_w.and_then(|w| (w > 0.0).then_some((tick_ths * 1000.0) / w));
        let peak_pct = sm_clk.and_then(|c| {
            power_metrics::compute_fp8_peak_pct_at_clk(dev_info.sm_count, f64::from(c), tick_tflops)
        });
        let uptime_s = start.elapsed().as_secs();
        let delta = ref_baseline.and_then(|b| compare_against_pearl_ref(tick_ths, power_w, b));

        if cfg.json {
            let line = serde_json::json!({
                "uptime_s": uptime_s,
                "device": cfg.device,
                "gpu": dev_info.name,
                "sku": sku.name,
                "m": eff_m,
                "n": eff_n,
                "k": eff_k,
                "tile": format!("{eff_h}x{eff_w}"),
                "verified": cfg.verify_startup,
                "pearl_ths": tick_ths,
                "avg_pearl_ths": avg_ths,
                "effective_tflops": tick_tflops,
                "sm_clock_mhz": sm_clk,
                "mem_clock_mhz": mem_clk,
                "peak_pct_at_clk": peak_pct,
                "temp_c": temp_c,
                "power_w": power_w,
                "gh_per_w": ghw,
                "fan_pct": fan_pct,
                "ref_speed_pct": delta.map(|d| d.speed_pct),
                "ref_eff_pct": delta.and_then(|d| d.eff_pct),
            });
            println!("{}", serde_json::to_string(&line)?);
        } else {
            let mut lines = Vec::with_capacity(8);
            lines.push(
                "================================================================================"
                    .to_string(),
            );
            lines.push(format!(
                "FP8 Engine Live Bench {} | up {} | {}x{}x{} ({}x{}) | {}",
                env!("CARGO_PKG_VERSION"),
                format_uptime(uptime_s),
                eff_m,
                eff_n,
                eff_k,
                eff_h,
                eff_w,
                verified_tag
            ));
            lines.push(
                "--------------------------------------------------------------------------------"
                    .to_string(),
            );
            lines.push(format!(
                "{:<2} {:<16} {:>7} {:>7} {:>5} {:>6} {:>5} {:>4} {:>5} {:>6} {:>4}",
                "#", "gpu", "TH/s", "TF/s", "core", "mem", "%pk", "C", "W", "GH/W", "fan"
            ));
            lines.push(format!(
                "{:<2} {:<16} {:>7.2} {:>7.2} {:>5} {:>6} {:>5} {:>4} {:>5} {:>6} {:>4}",
                cfg.device,
                gpu_short,
                tick_ths,
                tick_tflops,
                sm_clk.map_or_else(|| "-".into(), |v| format!("{v}")),
                mem_clk.map_or_else(|| "-".into(), |v| format!("{v}")),
                peak_pct.map_or_else(|| "-".into(), |v| format!("{v:.1}")),
                temp_c.map_or_else(|| "-".into(), |v| format!("{v:.0}")),
                power_w.map_or_else(|| "-".into(), |v| format!("{v:.0}")),
                ghw.map_or_else(|| "-".into(), |v| format!("{v:.0}")),
                fan_pct.map_or_else(|| "-".into(), |v| format!("{v}")),
            ));
            lines.push(
                "--------------------------------------------------------------------------------"
                    .to_string(),
            );
            if let (Some(b), Some(d)) = (ref_baseline, delta) {
                let eff_str = match d.eff_pct {
                    Some(e) => format!(", {e:+.1}% efficiency"),
                    None => String::new(),
                };
                if b.watts > 0.0 {
                    lines.push(format!(
                        "avg {:.2} TH/s | vs {} ({:.1} TH/s, {:.0} W, {:.0} GH/W): {:+.1}% speed{}",
                        avg_ths,
                        b.label,
                        b.ths,
                        b.watts,
                        b.gh_per_w(),
                        d.speed_pct,
                        eff_str
                    ));
                } else {
                    lines.push(format!(
                        "avg {:.2} TH/s | vs {} ({:.1} TH/s): {:+.1}% speed",
                        avg_ths, b.label, b.ths, d.speed_pct
                    ));
                }
            } else {
                lines.push(format!(
                    "avg {:.2} TH/s ({:.2} TF/s) | Ctrl-C to stop | pass --ref-ths/--ref-watts to compare",
                    avg_ths, avg_tflops
                ));
            }
            lines.push(
                "================================================================================"
                    .to_string(),
            );

            let mut stdout = io::stdout().lock();
            if is_tty && last_rendered_lines > 0 {
                write!(stdout, "\x1b[{last_rendered_lines}A\x1b[J")?;
            }
            for l in &lines {
                writeln!(stdout, "{l}")?;
            }
            stdout.flush()?;
            last_rendered_lines = lines.len();
        }
    }

    if !cfg.json && total_rounds > 0 && total_exec_secs > 0.0 {
        let avg_tflops = (ops_per_round * total_rounds as f64) / total_exec_secs / 1e12;
        let full_wall_ths = avg_tflops * 0.5;
        println!(
            "Live bench stopped after {} rounds ({:.1}s) | session avg: {:.2} Pearl TH/s ({:.2} TF/s)",
            total_rounds, total_exec_secs, full_wall_ths, avg_tflops
        );
        if let Some(med_sm) =
            power_metrics::SmClockStats::from_samples(&sm_clock_samples).map(|s| s.median_mhz)
            && let Some(peak_tmacs) =
                power_metrics::compute_fp8_tensor_peak_tmacs(dev_info.sm_count, med_sm)
        {
            let kernel_tmacs = (total_kernel_secs > 0.0)
                .then(|| (0.5 * ops_per_round * total_rounds as f64) / total_kernel_secs / 1e12);
            let kernel_pct = kernel_tmacs.and_then(|k| {
                power_metrics::compute_fp8_peak_pct_tmacs(dev_info.sm_count, med_sm, k)
            });
            let wall_pct =
                power_metrics::compute_fp8_peak_pct_tmacs(dev_info.sm_count, med_sm, full_wall_ths);
            let kernel_str = match (kernel_tmacs, kernel_pct) {
                (Some(k), Some(p)) => format!("{k:.2} TMAC/s ({p:.2}% peak)"),
                _ => "N/A".into(),
            };
            let wall_str = wall_pct
                .map(|p| format!("{full_wall_ths:.2} TH/s ({p:.2}% peak)"))
                .unwrap_or_else(|| format!("{full_wall_ths:.2} TH/s"));
            println!(
                "Tensor peak ({} SMs x 1024 MAC/clk @ {:.0} MHz med = {:.2} TMAC/s): kernel {} | full-wall {}",
                dev_info.sm_count, med_sm, peak_tmacs, kernel_str, wall_str
            );
        }
    }
    clock_guard.zero_offset_before_drain(cfg.device);
    drop(pipe);
    drop(clock_guard);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pearl_ref_comparison_math() {
        let base = known_pearl_ref_baseline("NVIDIA GeForce RTX 5070 Ti").unwrap();
        assert_eq!(base.ths, 149.0);
        assert_eq!(base.watts, 300.0);

        let d = compare_against_pearl_ref(175.30, Some(193.7), base).unwrap();
        assert!((d.speed_pct - 17.651).abs() < 0.05, "got {}", d.speed_pct);
        assert!(
            (d.eff_pct.unwrap() - 82.22).abs() < 0.2,
            "got {:?}",
            d.eff_pct
        );

        assert!(compare_against_pearl_ref(0.0, Some(200.0), base).is_none());
        let no_w = compare_against_pearl_ref(175.30, None, base).unwrap();
        assert!(no_w.eff_pct.is_none());
    }

    #[test]
    fn known_and_override_baseline_resolution() {
        assert!(known_pearl_ref_baseline("NVIDIA GeForce RTX 5090").is_none());
        let ov = resolve_pearl_ref_baseline("NVIDIA GeForce RTX 5090", Some(300.0), Some(575.0))
            .unwrap();
        assert_eq!(ov.ths, 300.0);
        assert_eq!(ov.watts, 575.0);
        assert!((ov.gh_per_w() - 521.739).abs() < 0.01);
    }

    #[test]
    fn adaptive_rounds_clamping_and_alignment() {
        let r = adaptive_rounds_for_interval(0.72, 2.0);
        assert_eq!(r % 64, 0);
        assert!((2688..=2816).contains(&r), "got {r}");
        assert_eq!(adaptive_rounds_for_interval(100.0, 0.5), 64);
        assert_eq!(adaptive_rounds_for_interval(0.001, 10.0), 65_536);
        assert_eq!(adaptive_rounds_for_interval(0.0, 2.0), 512);
    }

    #[test]
    fn formatting_helpers() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 5090"), "RTX 5090");
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 5070 Ti"), "RTX 5070 Ti");
        assert_eq!(format_uptime(5), "5s");
        assert_eq!(format_uptime(185), "3m 05s");
        assert_eq!(format_uptime(3725), "1h 02m");
    }
}

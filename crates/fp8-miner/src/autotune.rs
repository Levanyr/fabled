//! `fp8-miner autotune` — steady-state 5 Hz NVML power-efficiency & geometry tuner.
//!
//! Features:
//! - Active steady-state 5 Hz (`200 ms`) NVML power/temp/clock sampling strictly AFTER a 2s active warmup.
//! - RAII `ClockGuard` (`Drop` + `Ctrl-C`) restoring stock power limit, core/mem clocks, and VF offset.
//! - Fail-closed display-active guard: NEVER applies `-lmc` memory clock locks when `display_active != Some(false)`.
//! - Mandatory `B200` bit-exactness gate: multi-round deterministic `B200` SDC canary + live `verify_plain_proof_v4`;
//!   any single-bit divergence disqualifies the point and automatically backs off `--core-offset-mhz` by `-30 MHz`.
//! - Ships L2-safe `--preset efficiency` geometries (e.g. `4096x12288x4096` = 83% of RTX 5090's 96 MiB L2).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use fp8_cuda_sys::{Fp8GemmConfig, Fp8PipelineConfig, GemmMode, GpuPipeline, get_device_info};
use fp8_protocol::v4_bridge::{build_dense_plain_proof_v4, verify_plain_proof_v4};
use serde::{Deserialize, Serialize};
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::HashId,
};

use crate::canary::run_canary_layer_a;
use crate::mem_switch::{ClockState, ClockWriter, MemSwitchOp, SmLock};
use crate::nvml::{MemPstatePair, NvmlGpuHandle, NvmlSession, normalize_pci_bus_id};
use crate::telemetry::poll_nvidia_smi_stats;
use crate::worker::resolve_sku_for_device;

const CORE_OFFSET_BACKOFF_STEP_MHZ: i32 = 30;
pub const VF_FRONTIER_STEP_MHZ: i32 = 30;
#[allow(dead_code)]
pub const VF_FRONTIER_MAX_OFFSET_MHZ: i32 = 360;
pub const VF_GUARDBAND_NORMAL_MHZ: i32 = 30;
pub const VF_GUARDBAND_FAULT_MHZ: i32 = 60;
pub const VMIN_KNEE_MIN_DROP_WATTS: f64 = 1.5;
pub const VF_J_PER_TF_MIN_IMPROVEMENT_FRAC: f64 = 0.005; // >= 0.5% J/TF drop
pub const VF_SM_CLOCK_TOLERANCE_MHZ: f64 = 30.0;
pub const VF_PROFILE_SCHEMA_VERSION: u32 = 2;
pub const DEFAULT_THERMAL_SOAK_SECS: f64 = 45.0;
pub const DEFAULT_XBAR_MAX_LOSS_PCT: f64 = 3.0;
const VF_GUARDBAND_WARMUP_SECS: f64 = 1.5;
/// Burst size for `measure_active_window` and `run_thermal_soak` (matches `pipeline.cu`'s
/// `kMaxRoundsPerBurst = 64` and `worker.rs`'s 2-deep mining loop).
///
/// B6-M5 (Verdict 1C): previously `measure_active_window` called `run_rounds(..., 16, false)`
/// in a loop, which could never fill both burst slots and drained the GPU to 0% idle every
/// ~8.7 ms (~115 Hz), losing ~1.1% TF/s and letting Blackwell Boost climb to 2,365–2,392 MHz
/// under a 2,550 MHz lock while standalone continuous `bench-pipeline` held flat 2,317 MHz.
const AUTOTUNE_BURST_ROUNDS: u32 = 64;

// ---- R2 W1-c7: hang watchdog --------------------------------------------------------------
//
// `run_rounds` blocks with no timeout, and Ctrl-C only sets `stop`, so an undervolt hang (no Xid
// reset) stalled forever with clocks applied and ClockGuard's Drop never ran. Every autotune
// GPU call (`run_rounds`, job update, Layer A canary, hit extraction) goes through
// `watched_pipe_call`; one watchdog thread per process aborts any call running longer than
// `max(2 s, 50 x expected)` through the pipeline's abort handle, and if the call still has not
// returned 5 s later it undoes what this run's ClockGuard changed (`restore_steps`: nothing
// without --apply-clocks) from its own NVML handle and exits `EX_GPU_FATAL`.

const HANG_MIN_TIMEOUT: Duration = Duration::from_secs(2);
const HANG_TIMEOUT_FACTOR: u32 = 50;
const HANG_ABORT_GRACE: Duration = Duration::from_secs(5);

/// Hang deadline for a `run_rounds` call expected to take `expected`.
fn hang_timeout(expected: Duration) -> Duration {
    (expected * HANG_TIMEOUT_FACTOR).max(HANG_MIN_TIMEOUT)
}

/// Watchdog verdict for a call that started `elapsed` ago, aborted `since_abort` ago (if at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HangVerdict {
    Ok,
    Abort,
    RestoreAndExit,
}

fn hang_verdict(
    elapsed: Duration,
    expected: Duration,
    since_abort: Option<Duration>,
) -> HangVerdict {
    match since_abort {
        Some(t) if t >= HANG_ABORT_GRACE => HangVerdict::RestoreAndExit,
        Some(_) => HangVerdict::Ok,
        None if elapsed > hang_timeout(expected) => HangVerdict::Abort,
        None => HangVerdict::Ok,
    }
}

/// One GPU call in flight under the hang watchdog.
struct HangInflight {
    start: Instant,
    expected: Duration,
    what: &'static str,
    abort: Box<dyn Fn() + Send>,
}

struct HangWatch {
    inflight: Mutex<Option<HangInflight>>,
    /// Smoothed per-round wall time (ns) of completed calls; 0 until the first call returns.
    per_round_ns: AtomicU64,
    /// Set by the watchdog when it aborted the call in flight.
    fired: AtomicBool,
    /// GPU of the current autotune run, and what its `ClockGuard` changed (kept current by the
    /// guard). The watchdog restores exactly that before exiting, and nothing otherwise.
    pci_bus_id: Mutex<String>,
    restore: Mutex<TuneRestore>,
    /// D12: LACT profile to re-apply after the NVML restore (an override replaced its curve).
    lact_profile: Mutex<Option<String>>,
}

static HANG_WATCH: OnceLock<Arc<HangWatch>> = OnceLock::new();
/// Watchdog threads spawned by this process (must stay at 1).
static HANG_WATCHDOG_SPAWNS: AtomicU32 = AtomicU32::new(0);

const TOUCHED_POWER: u8 = 1;
const TOUCHED_GPU_CLOCK: u8 = 1 << 1;
const TOUCHED_MEM_CLOCK: u8 = 1 << 2;
const TOUCHED_OFFSET: u8 = 1 << 3;

/// What an autotune run changed through NVML, with the originals needed to undo it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct TuneRestore {
    /// `TOUCHED_*` bits.
    touched: u8,
    orig_core_offset_mhz: Option<i32>,
    /// Offset in effect now (for the monotone restore order).
    applied_offset_mhz: Option<i32>,
    orig_power_limit_mw: Option<u32>,
    /// SM clock lock in effect (for the OQ-032 cap step before a memory reset).
    sm: SmLock,
    /// This run may write the NVML offset (no D12 external curve, original read).
    offset_writable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RestoreStep {
    Clock(MemSwitchOp),
    PowerLimitMw(u32),
}

/// NVML writes that undo `r`, in order ([`crate::mem_switch::release_ops`]). Only settings
/// this run touched are written, and an offset or power limit only when its original value was
/// read (never a guessed `0`). With a memory lock to release (OQ-032): offset 0 (also an
/// original offset this run did not touch, when it may write it), SM full lock -> cap, memory
/// reset, SM release, offset last. Without one, an offset decrease goes before the clock lock is
/// released and an increase after (see [`actuation_order`]).
fn restore_steps(r: TuneRestore) -> Vec<RestoreStep> {
    let release_mem = r.touched & TOUCHED_MEM_CLOCK != 0;
    let final_offset = if r.touched & TOUCHED_OFFSET != 0 || (release_mem && r.offset_writable) {
        r.orig_core_offset_mhz
    } else {
        None
    };
    let sm = if r.touched & TOUCHED_GPU_CLOCK != 0 {
        r.sm
    } else {
        SmLock::Released
    };
    let plan = crate::mem_switch::release_ops(r.applied_offset_mhz, final_offset, release_mem, sm);
    let mut steps: Vec<RestoreStep> = plan.ops.into_iter().map(RestoreStep::Clock).collect();
    if r.touched & TOUCHED_POWER != 0
        && let Some(mw) = r.orig_power_limit_mw
    {
        steps.push(RestoreStep::PowerLimitMw(mw));
    }
    steps
}

/// Runs `steps` on one GPU; returns `(step, rc)` for every write that failed (`rc = None`: the
/// memory reset was skipped because a step before it failed, OQ-032).
fn run_restore_steps(
    session: &NvmlSession,
    handle: &NvmlGpuHandle,
    steps: &[RestoreStep],
) -> Vec<(RestoreStep, Option<u32>)> {
    let clock: Vec<MemSwitchOp> = steps
        .iter()
        .filter_map(|s| match s {
            RestoreStep::Clock(op) => Some(*op),
            RestoreStep::PowerLimitMw(_) => None,
        })
        .collect();
    let mut writer = crate::mem_switch::NvmlClockWriter {
        session,
        handle,
        sm_cap_min_mhz: 0,
    };
    let mut failed: Vec<(RestoreStep, Option<u32>)> =
        crate::mem_switch::run_release(&mut writer, &clock)
            .into_iter()
            .map(|(op, rc)| (RestoreStep::Clock(op), rc))
            .collect();
    for step in steps {
        if let RestoreStep::PowerLimitMw(mw) = *step
            && let Err(rc) = session.set_power_limit_mw(handle, mw)
        {
            failed.push((*step, Some(rc)));
        }
    }
    failed
}

/// How a failed restore step is logged.
fn restore_failure_text(rc: Option<u32>) -> String {
    match rc {
        Some(rc) => format!("failed (rc={rc})"),
        None => "skipped: a step before it failed, so the memory clock stays locked (OQ-032); set the core offset to 0, then run `nvidia-smi -rmc`".into(),
    }
}

fn hang_watch() -> &'static Arc<HangWatch> {
    HANG_WATCH.get_or_init(|| {
        let watch = Arc::new(HangWatch {
            inflight: Mutex::new(None),
            per_round_ns: AtomicU64::new(0),
            fired: AtomicBool::new(false),
            pci_bus_id: Mutex::new(String::new()),
            restore: Mutex::new(TuneRestore::default()),
            lact_profile: Mutex::new(None),
        });
        // Spawned here, inside the once-initializer: one watchdog thread per process however
        // often autotune runs.
        HANG_WATCHDOG_SPAWNS.fetch_add(1, Ordering::SeqCst);
        let thread_watch = Arc::clone(&watch);
        let _ = thread::Builder::new()
            .name("fp8-autotune-hang-wd".into())
            .spawn(move || hang_watchdog_loop(&thread_watch));
        watch
    })
}

/// Arms the process-wide hang watchdog for an autotune run on `pci_bus_id`.
fn start_hang_watchdog(pci_bus_id: String) {
    let watch = hang_watch();
    *watch.pci_bus_id.lock().unwrap() = normalize_pci_bus_id(&pci_bus_id);
    *watch.restore.lock().unwrap() = TuneRestore::default();
    *watch.lact_profile.lock().unwrap() = None;
}

fn hang_watchdog_loop(watch: &HangWatch) {
    let mut aborted_at: Option<(Instant, Instant)> = None; // (call start, abort time)
    loop {
        thread::sleep(Duration::from_millis(100));
        let guard = watch.inflight.lock().unwrap();
        let Some(call) = guard.as_ref() else {
            aborted_at = None;
            continue;
        };
        let since_abort = aborted_at
            .filter(|(s, _)| *s == call.start)
            .map(|(_, t)| t.elapsed());
        match hang_verdict(call.start.elapsed(), call.expected, since_abort) {
            HangVerdict::Ok => {}
            HangVerdict::Abort => {
                warn!(
                    "[autotune] HANG WATCHDOG: {} exceeded {:.1} s (expected {:.0} ms); aborting via the pipeline abort handle",
                    call.what,
                    hang_timeout(call.expected).as_secs_f64(),
                    call.expected.as_secs_f64() * 1000.0
                );
                watch.fired.store(true, Ordering::SeqCst);
                (call.abort)();
                aborted_at = Some((call.start, Instant::now()));
            }
            HangVerdict::RestoreAndExit => {
                let steps = restore_steps(*watch.restore.lock().unwrap());
                warn!(
                    "[autotune] HANG WATCHDOG: {} did not return within {} s of the abort; {} and exiting {}",
                    call.what,
                    HANG_ABORT_GRACE.as_secs(),
                    if steps.is_empty() {
                        "no NVML setting was changed by this run".to_string()
                    } else {
                        format!("restoring {steps:?}")
                    },
                    crate::worker::EX_GPU_FATAL
                );
                if !steps.is_empty()
                    && let Some(s) = NvmlSession::shared()
                    && let Ok(h) = s.device_by_pci_bus_id(&watch.pci_bus_id.lock().unwrap())
                {
                    for (step, rc) in run_restore_steps(&s, &h, &steps) {
                        warn!(
                            "[autotune] HANG WATCHDOG: {step:?} {}",
                            restore_failure_text(rc)
                        );
                    }
                }
                if let Some(profile) = watch.lact_profile.lock().unwrap().clone()
                    && let Err(e) = crate::lact::restore_lact_profile(&profile)
                {
                    error!(
                        "[autotune] HANG WATCHDOG: re-applying LACT profile \"{profile}\" failed: {e}"
                    );
                }
                crate::restore_journal::clear(&watch.pci_bus_id.lock().unwrap());
                std::process::exit(crate::worker::EX_GPU_FATAL);
            }
        }
    }
}

/// Runs `f` as the watchdog's call in flight. `Err` when the watchdog aborted it.
fn watched_scope<T>(
    watch: &HangWatch,
    expected: Duration,
    what: &'static str,
    abort: Box<dyn Fn() + Send>,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let t0 = Instant::now();
    *watch.inflight.lock().unwrap() = Some(HangInflight {
        start: t0,
        expected,
        what,
        abort,
    });
    let res = f();
    *watch.inflight.lock().unwrap() = None;
    if watch.fired.swap(false, Ordering::SeqCst) {
        anyhow::bail!(
            "hang watchdog aborted {what} after {:.1} s (expected {:.0} ms); stopping the sweep",
            t0.elapsed().as_secs_f64(),
            expected.as_secs_f64() * 1000.0
        );
    }
    res
}

/// Expected duration of the short GPU calls around a measurement (job update, Layer A canary,
/// hit poll / opening extraction): the watchdog aborts them after `hang_timeout` = 5 s.
const HANG_AUX_EXPECTED: Duration = Duration::from_millis(100);

/// Any pipeline call under the hang watchdog (a plain call when no watchdog is armed).
fn watched_pipe_call<T>(
    pipe: &mut GpuPipeline,
    expected: Duration,
    what: &'static str,
    f: impl FnOnce(&mut GpuPipeline) -> Result<T>,
) -> Result<T> {
    let Some(watch) = HANG_WATCH.get() else {
        return f(pipe);
    };
    let abort_handle = pipe.abort_handle();
    let res = watched_scope(
        watch,
        expected,
        what,
        Box::new(move || abort_handle.trigger()),
        || f(pipe),
    );
    if res.is_err() {
        // A fired abort must not leak into the next call (no-op when nothing was aborted).
        pipe.abort_handle().clear();
    }
    res
}

/// `pipe.run_rounds` under the hang watchdog (a plain call when no watchdog is running).
fn watched_run_rounds(
    pipe: &mut GpuPipeline,
    start_nonce: u64,
    rounds: u32,
    sync_hits: bool,
) -> Result<u32> {
    let Some(watch) = HANG_WATCH.get() else {
        return pipe.run_rounds(start_nonce, rounds, sync_hits);
    };
    let per_round = watch.per_round_ns.load(Ordering::Relaxed);
    let expected = Duration::from_nanos(per_round.saturating_mul(u64::from(rounds)));
    let t0 = Instant::now();
    let ex = watched_pipe_call(pipe, expected, "run_rounds", |p| {
        p.run_rounds(start_nonce, rounds, sync_hits)
    })?;
    if ex > 0 {
        let ns = (t0.elapsed().as_nanos() / u128::from(ex)) as u64;
        let prev = watch.per_round_ns.load(Ordering::Relaxed);
        watch.per_round_ns.store(
            if prev == 0 { ns } else { (prev * 3 + ns) / 4 },
            Ordering::Relaxed,
        );
    }
    Ok(ex)
}

/// `pipe.submit_burst` under the hang watchdog.
fn watched_submit_burst(
    pipe: &mut GpuPipeline,
    start_nonce: u64,
    rounds: u32,
    stop_on_hit: bool,
) -> Result<fp8_cuda_sys::BurstTicket> {
    let Some(watch) = HANG_WATCH.get() else {
        return pipe.submit_burst(start_nonce, rounds, stop_on_hit);
    };
    let per_round = watch.per_round_ns.load(Ordering::Relaxed);
    let expected = Duration::from_nanos(per_round.saturating_mul(u64::from(rounds)));
    watched_pipe_call(pipe, expected, "submit_burst", |p| {
        p.submit_burst(start_nonce, rounds, stop_on_hit)
    })
}

/// `pipe.collect_burst_into` under the hang watchdog, returning executed rounds.
fn watched_collect_burst(
    pipe: &mut GpuPipeline,
    ticket: fp8_cuda_sys::BurstTicket,
    expected_rounds: u32,
) -> Result<u32> {
    let Some(watch) = HANG_WATCH.get() else {
        let (_, _, ex, _) = pipe.collect_burst_into(ticket, 0)?;
        return Ok(ex);
    };
    let per_round = watch.per_round_ns.load(Ordering::Relaxed);
    let expected = Duration::from_nanos(per_round.saturating_mul(u64::from(expected_rounds)));
    let t0 = Instant::now();
    let ex = watched_pipe_call(pipe, expected, "collect_burst", |p| {
        let (_, _, ex, _) = p.collect_burst_into(ticket, 0)?;
        Ok(ex)
    })?;
    if ex > 0 {
        let ns = (t0.elapsed().as_nanos() / u128::from(ex)) as u64;
        let prev = watch.per_round_ns.load(Ordering::Relaxed);
        watch.per_round_ns.store(
            if prev == 0 { ns } else { (prev * 3 + ns) / 4 },
            Ordering::Relaxed,
        );
    }
    Ok(ex)
}

/// `run_canary_layer_a` under the hang watchdog.
fn watched_canary_layer_a(
    pipe: &mut GpuPipeline,
    iters: u32,
) -> Result<crate::canary::CanaryLayerASummary> {
    watched_pipe_call(pipe, HANG_AUX_EXPECTED, "Layer A canary", |p| {
        run_canary_layer_a(p, iters)
    })
}

/// `clear_hits` + `update_job_from_headers` under the hang watchdog.
fn watched_update_job(
    pipe: &mut GpuPipeline,
    seq: u32,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    b_seed: u64,
    nbits: u32,
    flag: bool,
) -> Result<()> {
    watched_pipe_call(pipe, HANG_AUX_EXPECTED, "job update", |p| {
        p.clear_hits()?;
        p.update_job_from_headers(seq, proposed, parent, b_seed, nbits, flag)?;
        Ok(())
    })
}
const NVML_SAMPLE_INTERVAL: Duration = Duration::from_millis(200); // 5 Hz

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutotuneObjective {
    Efficiency,
    Throughput,
}

#[derive(Debug, Clone)]
pub struct AutotuneConfig {
    pub device_idx: i32,
    pub config_path: Option<PathBuf>,
    pub tile_override: Option<(i32, i32)>,
    pub warmup_secs: f64,
    pub sample_secs: f64,
    pub thermal_soak_secs: f64,
    pub quick: bool,
    pub efficiency_only: bool,
    pub objective: AutotuneObjective,
    pub apply_clocks: bool,
    pub power_limits_w: Vec<u32>,
    pub core_clocks_mhz: Vec<u32>,
    pub core_offsets_mhz: Vec<i32>,
    pub mem_clocks_mhz: Vec<u32>,
    pub vf_frontier: bool,
    pub xbar_crossover: bool,
    pub xbar_max_loss_pct: f64,
    pub save_vf_profile: bool,
    pub csv_path: Option<PathBuf>,
    pub json: bool,
    /// Accepted for old scripts; has no effect (widened offsets need `widen` and a clock cap).
    pub allow_unlocked_high_offset: bool,
    /// Widened SDC-gated V/f frontier above +210 MHz (always clock-capped).
    pub widen: bool,
    /// D12: allow NVML offset / memory-lock writes over an active LACT curve / memory offset.
    pub override_external_vf: bool,
}

/// Persisted per-GPU V/f frontier profile saved under `~/.config/fp8-engine/vf_<sanitized_pci>.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VfProfile {
    pub pci_bus_id: String,
    pub gpu_name: String,
    pub core_clock_mhz: u32,
    pub core_offset_mhz: i32,
    pub mem_clock_mhz: Option<u32>,
    pub measured_tflops: f64,
    pub measured_watts: f64,
    pub measured_tf_per_w: f64,
    pub verified_b200: bool,
    #[serde(default)]
    pub backoff_events: u32,
    #[serde(default)]
    pub last_fault_sm_mask: Option<String>,
}

fn write_toml_atomic(path: &Path, body: &str) -> Result<()> {
    use std::io::Write as _;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("vf_profile.toml"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp VfProfile {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        f.write_all(body.as_bytes())
            .with_context(|| format!("failed to write temp VfProfile {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to fsync temp VfProfile {}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename VfProfile to {}",
            path.display()
        )
    })?;
    Ok(())
}

impl VfProfile {
    /// Sanitizes a PCI Bus ID (`0000:01:00.0` -> `00000000_01_00_0`) for safe filenames.
    pub fn sanitize_pci_for_filename(pci_bus_id: &str) -> String {
        normalize_pci_bus_id(pci_bus_id)
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect()
    }

    /// Resolves the per-user FP8 Engine config directory respecting `XDG_CONFIG_HOME`.
    pub fn default_config_dir() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join("fp8-engine"));
            }
        }
        #[cfg(unix)]
        {
            if let Ok(home) = std::env::var("HOME") {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    return Some(PathBuf::from(trimmed).join(".config").join("fp8-engine"));
                }
            }
        }
        #[cfg(windows)]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                let trimmed = appdata.trim();
                if !trimmed.is_empty() {
                    return Some(PathBuf::from(trimmed).join("fp8-engine"));
                }
            }
        }
        None
    }

    pub fn default_path_for_pci(pci_bus_id: &str) -> Option<PathBuf> {
        let dir = Self::default_config_dir()?;
        let san = Self::sanitize_pci_for_filename(pci_bus_id);
        Some(dir.join(format!("vf_{san}.toml")))
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        let body = toml::to_string_pretty(self).context("failed to serialize VfProfile TOML")?;
        write_toml_atomic(path, &body)
    }

    /// Atomically updates an existing `vf_<pci>.toml` (either v2 multi-profile or legacy v1)
    /// after an SDC backoff or sticky fatal fault, recording the stepped-down offset/clock,
    /// incrementing `backoff_events`, and storing the hex SM fault mask if present.
    ///
    /// R2 W1-c5: in a v2 file only the slot that was actually running (`slot`, as chosen by
    /// `select_preset`) is stepped down; a fault in one slot never rewrites another slot's
    /// offset or `core_clock_mhz`. With no slot (or a slot absent from the file) nothing is
    /// written and `Ok(None)` is returned.
    pub fn persist_stepdown_at_path(
        path: &Path,
        slot: Option<&str>,
        new_offset_mhz: i32,
        new_core_clock_mhz: Option<u32>,
        fault_sm_mask_hex: Option<String>,
    ) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read VfProfile {}", path.display()))?;
        let val: toml::Value =
            toml::from_str(&raw).with_context(|| format!("invalid TOML in {}", path.display()))?;
        if val.get("schema_version").and_then(|v| v.as_integer()) == Some(2) {
            let mut v2: VfProfileV2 = toml::from_str(&raw)
                .with_context(|| format!("invalid VfProfileV2 TOML in {}", path.display()))?;
            let entry = match slot {
                Some("efficiency") => v2.profiles.efficiency.as_mut(),
                Some("balanced") => v2.profiles.balanced.as_mut(),
                Some("max") => v2.profiles.max.as_mut(),
                _ => None,
            };
            let Some(entry) = entry else {
                return Ok(None);
            };
            entry.core_offset_mhz = new_offset_mhz;
            if let Some(clk) = new_core_clock_mhz {
                entry.core_clock_mhz = Some(clk);
            }
            entry.backoff_events = entry.backoff_events.saturating_add(1);
            if fault_sm_mask_hex.is_some() {
                entry.last_fault_sm_mask = fault_sm_mask_hex;
            }
            v2.save_to_path(path)?;
            return Ok(Some(v2.to_legacy_summary()));
        }

        let mut prof: Self = toml::from_str(&raw)
            .with_context(|| format!("invalid VfProfile TOML in {}", path.display()))?;
        prof.core_offset_mhz = new_offset_mhz;
        if let Some(clk) = new_core_clock_mhz {
            prof.core_clock_mhz = clk;
        }
        prof.backoff_events = prof.backoff_events.saturating_add(1);
        if fault_sm_mask_hex.is_some() {
            prof.last_fault_sm_mask = fault_sm_mask_hex;
        }
        prof.save_to_path(path)?;
        Ok(Some(prof))
    }

    pub fn persist_stepdown_for_pci(
        pci_bus_id: &str,
        slot: Option<&str>,
        new_offset_mhz: i32,
        new_core_clock_mhz: Option<u32>,
        fault_sm_mask_hex: Option<String>,
    ) -> Result<Option<PathBuf>> {
        let Some(path) = Self::default_path_for_pci(pci_bus_id) else {
            return Ok(None);
        };
        if Self::persist_stepdown_at_path(
            &path,
            slot,
            new_offset_mhz,
            new_core_clock_mhz,
            fault_sm_mask_hex,
        )?
        .is_some()
        {
            Ok(Some(path))
        } else {
            Ok(None)
        }
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read VfProfile {}", path.display()))?;
        toml::from_str(&raw)
            .with_context(|| format!("invalid VfProfile TOML in {}", path.display()))
    }

    #[allow(dead_code)]
    pub fn save_default(&self) -> Result<PathBuf> {
        let path = Self::default_path_for_pci(&self.pci_bus_id).ok_or_else(|| {
            anyhow::anyhow!(
                "cannot resolve config directory (neither XDG_CONFIG_HOME nor HOME is set)"
            )
        })?;
        self.save_to_path(&path)?;
        Ok(path)
    }

    #[allow(dead_code)]
    pub fn load_for_pci(pci_bus_id: &str) -> Result<Option<Self>> {
        let Some(path) = Self::default_path_for_pci(pci_bus_id) else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(Self::load_from_path(&path)?))
    }
}

/// Hardware identity metadata stored in `vf_<pci>.toml` v2 so driver/VBIOS changes trigger a
/// startup Layer A canary and swapped cards in the same PCI slot are rejected on UUID mismatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VfGpuIdentity {
    pub pci_bus_id: String,
    #[serde(default)]
    pub gpu_uuid: Option<String>,
    pub gpu_name: String,
    #[serde(default)]
    pub vbios_version: Option<String>,
    #[serde(default)]
    pub driver_version: Option<String>,
}

/// Measured P3 vs. P1 L2/XBAR crossover knee recorded by `fp8-miner autotune --xbar-crossover`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VfXbarSection {
    pub p3_mem_clock_mhz: u32,
    pub max_mem_clock_mhz: u32,
    pub knee_sm_clock_mhz: u32,
    pub max_loss_pct: f64,
    pub measured_loss_pct_at_knee: f64,
}

fn default_thermal_derate_mhz_per_c() -> f64 {
    1.5
}

/// Per-preset calibrated V/f operating point inside `vf_<pci>.toml` v2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VfPresetEntry {
    pub geometry: String,
    #[serde(default = "default_preset_stages")]
    pub stages: i32,
    #[serde(default = "default_preset_bps")]
    pub blocks_per_sm: i32,
    #[serde(default)]
    pub power_limit_w: Option<u32>,
    #[serde(default)]
    pub core_clock_mhz: Option<u32>,
    pub core_offset_mhz: i32,
    #[serde(default)]
    pub mem_clock_mhz: Option<u32>,
    #[serde(default)]
    pub allow_unlocked_high_offset: bool,
    #[serde(default)]
    pub calibrated_temp_c: Option<f64>,
    #[serde(default = "default_thermal_derate_mhz_per_c")]
    pub thermal_derate_mhz_per_c: f64,
    pub measured_tflops: f64,
    pub measured_watts: f64,
    pub measured_tf_per_w: f64,
    pub verified_b200_fulldie: bool,
    #[serde(default)]
    pub backoff_events: u32,
    #[serde(default)]
    pub last_fault_sm_mask: Option<String>,
    /// Checked MACs of the widened qualification soak (0 = not soaked).
    #[serde(default)]
    pub widened_soak_macs: f64,
    /// When the entry was calibrated (widened qualifications expire after 30 days).
    #[serde(default)]
    pub calibrated_at_unix_s: Option<u64>,
}

fn default_preset_stages() -> i32 {
    3
}

fn default_preset_bps() -> i32 {
    1
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VfProfilesMap {
    #[serde(default)]
    pub efficiency: Option<VfPresetEntry>,
    #[serde(default)]
    pub balanced: Option<VfPresetEntry>,
    #[serde(default)]
    pub max: Option<VfPresetEntry>,
}

/// Multi-profile v2 `vf_<pci>.toml` schema with hardware UUID/VBIOS/driver tracking, optional
/// `[xbar]` crossover metadata, and per-preset `[profiles.efficiency|balanced|max]` sections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VfProfileV2 {
    pub schema_version: u32,
    pub gpu: VfGpuIdentity,
    #[serde(default)]
    pub xbar: Option<VfXbarSection>,
    #[serde(default)]
    pub profiles: VfProfilesMap,
}

impl VfProfileV2 {
    pub fn from_legacy_v1(v1: VfProfile) -> Self {
        Self {
            schema_version: VF_PROFILE_SCHEMA_VERSION,
            gpu: VfGpuIdentity {
                pci_bus_id: v1.pci_bus_id,
                gpu_uuid: None,
                gpu_name: v1.gpu_name,
                vbios_version: None,
                driver_version: None,
            },
            xbar: None,
            profiles: VfProfilesMap {
                efficiency: Some(VfPresetEntry {
                    geometry: "legacy_v1".into(),
                    stages: 3,
                    blocks_per_sm: 1,
                    power_limit_w: None,
                    core_clock_mhz: (v1.core_clock_mhz > 0).then_some(v1.core_clock_mhz),
                    core_offset_mhz: v1.core_offset_mhz,
                    mem_clock_mhz: v1.mem_clock_mhz,
                    allow_unlocked_high_offset: false,
                    calibrated_temp_c: None,
                    thermal_derate_mhz_per_c: default_thermal_derate_mhz_per_c(),
                    measured_tflops: v1.measured_tflops,
                    measured_watts: v1.measured_watts,
                    measured_tf_per_w: v1.measured_tf_per_w,
                    verified_b200_fulldie: v1.verified_b200,
                    backoff_events: v1.backoff_events,
                    last_fault_sm_mask: v1.last_fault_sm_mask,
                    widened_soak_macs: 0.0,
                    calibrated_at_unix_s: None,
                }),
                balanced: None,
                max: None,
            },
        }
    }

    pub fn to_legacy_summary(&self) -> VfProfile {
        let entry = self
            .profiles
            .efficiency
            .as_ref()
            .or(self.profiles.balanced.as_ref())
            .or(self.profiles.max.as_ref());
        VfProfile {
            pci_bus_id: self.gpu.pci_bus_id.clone(),
            gpu_name: self.gpu.gpu_name.clone(),
            core_clock_mhz: entry.and_then(|e| e.core_clock_mhz).unwrap_or(0),
            core_offset_mhz: entry.map(|e| e.core_offset_mhz).unwrap_or(0),
            mem_clock_mhz: entry.and_then(|e| e.mem_clock_mhz),
            measured_tflops: entry.map(|e| e.measured_tflops).unwrap_or(0.0),
            measured_watts: entry.map(|e| e.measured_watts).unwrap_or(0.0),
            measured_tf_per_w: entry.map(|e| e.measured_tf_per_w).unwrap_or(0.0),
            verified_b200: entry.is_some_and(|e| e.verified_b200_fulldie),
            backoff_events: entry.map(|e| e.backoff_events).unwrap_or(0),
            last_fault_sm_mask: entry.and_then(|e| e.last_fault_sm_mask.clone()),
        }
    }

    /// Selects the preset matching `preset_name` (`efficiency`, `balanced`, `max`; `desktop`
    /// maps to `efficiency`). R2 W1-c8: there is no cross-slot fallback any more. Headless
    /// `auto` resolves to `max`, and silently running an `efficiency` slot's 1,545 MHz / P3
    /// clocks under the `max` label was wrong; a missing slot now returns `None` and the caller
    /// runs stock clocks with a warning.
    pub fn select_preset(&self, preset_name: &str) -> Option<(&'static str, &VfPresetEntry)> {
        match preset_name.trim().to_ascii_lowercase().as_str() {
            "efficiency" | "desktop" => {
                self.profiles.efficiency.as_ref().map(|e| ("efficiency", e))
            }
            "balanced" => self.profiles.balanced.as_ref().map(|e| ("balanced", e)),
            "max" => self.profiles.max.as_ref().map(|e| ("max", e)),
            _ => None,
        }
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        let body = toml::to_string_pretty(self).context("failed to serialize VfProfileV2 TOML")?;
        write_toml_atomic(path, &body)
    }

    pub fn save_default(&self) -> Result<PathBuf> {
        let path = VfProfile::default_path_for_pci(&self.gpu.pci_bus_id).ok_or_else(|| {
            anyhow::anyhow!(
                "cannot resolve config directory (neither XDG_CONFIG_HOME nor HOME is set)"
            )
        })?;
        self.save_to_path(&path)?;
        Ok(path)
    }

    /// Loads either a v2 multi-profile TOML or a legacy v1 flat `VfProfile` transparently.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read VfProfile {}", path.display()))?;
        let val: toml::Value =
            toml::from_str(&raw).with_context(|| format!("invalid TOML in {}", path.display()))?;
        if val.get("schema_version").and_then(|v| v.as_integer()) == Some(2) {
            toml::from_str(&raw)
                .with_context(|| format!("invalid VfProfileV2 TOML in {}", path.display()))
        } else {
            let v1: VfProfile = toml::from_str(&raw).with_context(|| {
                format!("invalid legacy v1 VfProfile TOML in {}", path.display())
            })?;
            Ok(Self::from_legacy_v1(v1))
        }
    }

    pub fn load_for_pci(pci_bus_id: &str) -> Result<Option<Self>> {
        let Some(path) = VfProfile::default_path_for_pci(pci_bus_id) else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(Self::load_from_path(&path)?))
    }
}

/// Clock-band V/f offset search ceiling (Research 7):
/// - `<= 2000 MHz`: `+480 MHz`
/// - `2001..=2400 MHz`: `+390 MHz`
/// - `> 2400 MHz` or uncapped: `+300 MHz`
///
/// Every band is then capped at autotune's +210 MHz offset limit (tune policy) and clamped to
/// the driver-reported NVML maximum offset when available.
pub fn vf_frontier_offset_ceiling(
    target_lgc_mhz: Option<u32>,
    nvml_max_offset: Option<i32>,
) -> i32 {
    let band_cap = match target_lgc_mhz {
        Some(c) if c <= 2000 => 480,
        Some(c) if c <= 2400 => 390,
        _ => 300,
    }
    .min(MAX_AUTOTUNE_CORE_OFFSET_MHZ);
    match nvml_max_offset {
        Some(max_off) => band_cap.min(max_off).max(0),
        None => band_cap,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VfStepEvaluation {
    pub j_per_tf: Option<f64>,
    pub clock_within_band: bool,
    pub improved: bool,
    /// R3-08 stretch guard against the +0 anchor (`None` without an anchor).
    pub stretch_loss_pct: Option<f64>,
    pub stretched: bool,
}

/// Evaluates whether a V/f frontier step achieved a genuine efficiency improvement:
/// - Active SM clock must stay within `±30 MHz` of `target_lgc_mhz` (rejects power/thermal throttle artifacts).
/// - Energy per TFLOP (`J/TF = W / TF_s`) must drop by at least `0.5%` (`<= anchor * 0.995`)
///   relative to the last genuine anchor (preventing plateau overshoot of `knee_anchor_offset`).
pub fn eval_vf_step_improvement(
    target_lgc_mhz: Option<u32>,
    avg_sm_mhz: f64,
    avg_power_w: f64,
    effective_tflops: f64,
    anchor_j_per_tf: Option<f64>,
) -> VfStepEvaluation {
    let clock_within_band = match target_lgc_mhz {
        Some(target) if avg_sm_mhz.is_finite() && avg_sm_mhz > 0.0 => {
            (avg_sm_mhz - f64::from(target)).abs() <= VF_SM_CLOCK_TOLERANCE_MHZ
        }
        _ => true,
    };
    let j_per_tf = if avg_power_w.is_finite()
        && effective_tflops.is_finite()
        && avg_power_w > 0.0
        && effective_tflops > 0.0
    {
        Some(avg_power_w / effective_tflops)
    } else {
        None
    };
    let improved = match (clock_within_band, j_per_tf) {
        (true, Some(j)) => match anchor_j_per_tf {
            None => true,
            Some(anchor) if anchor.is_finite() && anchor > 0.0 => {
                j <= anchor * (1.0 - VF_J_PER_TF_MIN_IMPROVEMENT_FRAC)
            }
            Some(_) => true,
        },
        _ => false,
    };
    VfStepEvaluation {
        j_per_tf,
        clock_within_band,
        improved,
        stretch_loss_pct: None,
        stretched: false,
    }
}

/// Returns the `(low_mhz, high_mhz)` SM clock bisection bracket for paired `P3` vs. `P1` XBAR
/// crossover discovery across all 6 Blackwell consumer SKUs.
pub fn xbar_bracket_for_sku(sm_count: i32, l2_cache_bytes: usize) -> (u32, u32) {
    const MIB: usize = 1024 * 1024;
    if sm_count >= 128 || l2_cache_bytes >= 80 * MIB {
        (1350, 2160) // RTX 5090 (170 SMs, 96 MiB L2)
    } else if sm_count >= 76 || l2_cache_bytes >= 60 * MIB {
        (1500, 2400) // RTX 5080 (84 SMs, 64 MiB L2)
    } else if sm_count >= 56 {
        (1500, 2340) // RTX 5070 Ti (70 SMs, 48 MiB L2)
    } else if sm_count >= 40 {
        (1500, 2460) // RTX 5070 (48 SMs, 48 MiB L2)
    } else {
        (1500, RTX5060TI_P3_SM_CEILING_MHZ) // RTX 5060 Ti 8 GB / 16 GB (36 SMs, 32 MiB L2; R5b-08 up to 2,625 MHz)
    }
}

/// Snaps a target SM frequency (MHz) to Blackwell's native `15 MHz` PLL bin granularity.
pub fn snap_15mhz(mhz: u32) -> u32 {
    ((mhz.saturating_add(7)) / 15).saturating_mul(15)
}

/// Computes `Δ_XBAR(f) = (1 - eta(f, P3) / eta(f, P1)) * 100%`, where `eta = TFLOP/s / avg_sm_mhz`
/// (normalizing for any small boost bin difference between the paired interleaved probes).
pub fn compute_xbar_loss_pct(
    tflops_p1: f64,
    sm_mhz_p1: f64,
    tflops_p3: f64,
    sm_mhz_p3: f64,
) -> Option<f64> {
    if !tflops_p1.is_finite() || !tflops_p3.is_finite() || tflops_p1 <= 0.0 || tflops_p3 <= 0.0 {
        return None;
    }
    let eta_p1 = if sm_mhz_p1.is_finite() && sm_mhz_p1 > 0.0 {
        tflops_p1 / sm_mhz_p1
    } else {
        tflops_p1
    };
    let eta_p3 = if sm_mhz_p3.is_finite() && sm_mhz_p3 > 0.0 {
        tflops_p3 / sm_mhz_p3
    } else {
        tflops_p3
    };
    if eta_p1 <= 0.0 {
        return None;
    }
    Some((1.0 - (eta_p3 / eta_p1)) * 100.0)
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PairedXbarSample {
    pub sm_clock_mhz: u32,
    pub p1_tflops: f64,
    pub p1_watts: f64,
    pub p3_tflops: f64,
    pub p3_watts: f64,
    pub loss_pct: f64,
    /// P3 beat P1 at equal TH/s by the margin within the loss budget ([`xbar_p3_accepted`]).
    pub accepted: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct XbarCrossoverResult {
    pub p3_mem_clock_mhz: u32,
    pub max_mem_clock_mhz: u32,
    pub knee_sm_clock_mhz: u32,
    pub max_loss_pct: f64,
    pub measured_loss_pct_at_knee: f64,
    pub samples: Vec<PairedXbarSample>,
    /// At least one bisection probe met the loss budget. `false` means the knee saturated at
    /// the bracket floor and `knee_sm_clock_mhz` is not a measurement (R2 W1-c7).
    pub knee_valid: bool,
}

/// `AutotuneResult::notes` of a raw ascending V/f frontier step: verified at that offset, but
/// with no guardband below the fault cliff.
const VF_FRONTIER_STEP_NOTE: &str = "vf_frontier_step";

/// Profile entry for `--save-vf-profile` when the sweep produced no guardbanded V/f point: the
/// best (first, results are sorted) verified result that is not a raw frontier step. A raw
/// step sits right below the cliff with zero guardband and is never persisted as
/// `verified_b200_fulldie` (M3).
fn fallback_vf_entry(results: &[AutotuneResult]) -> Option<VfPresetEntry> {
    results
        .iter()
        .find(|r| r.verified_b200 && r.notes != VF_FRONTIER_STEP_NOTE)
        .map(|best| VfPresetEntry {
            geometry: format!("{}x{}x{}", best.m, best.n, best.k),
            stages: best.stages,
            blocks_per_sm: best.blocks_per_sm,
            power_limit_w: best.power_limit_w,
            core_clock_mhz: best
                .core_clock_mhz
                .or_else(|| (best.avg_sm_mhz > 0.0).then_some(best.avg_sm_mhz.round() as u32)),
            core_offset_mhz: best.core_offset_mhz.unwrap_or(0),
            mem_clock_mhz: best.mem_clock_mhz,
            allow_unlocked_high_offset: false,
            calibrated_temp_c: (best.max_temp_c > 0.0).then_some(best.max_temp_c),
            thermal_derate_mhz_per_c: default_thermal_derate_mhz_per_c(),
            measured_tflops: best.effective_tflops,
            measured_watts: best.avg_power_w,
            measured_tf_per_w: best.tflops_per_watt,
            verified_b200_fulldie: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
            widened_soak_macs: 0.0,
            calibrated_at_unix_s: None,
        })
}

/// The run's summary line: the point it keeps (the guardbanded frontier point or the best
/// verified non-ladder result), not the best raw ladder row (which has no guardband).
fn best_verified_line(objective: AutotuneObjective, entry: &VfPresetEntry, saved: bool) -> String {
    format!(
        "Best verified ({objective:?}, {}): {} | core={:?} MHz offset={:+} MHz mem={:?} MHz | {:.2} TF/s ({:.2} Pearl TH/s) | {:.1} W | {:.4} TF/W",
        if saved { "saved" } else { "kept, not saved" },
        entry.geometry,
        entry.core_clock_mhz,
        entry.core_offset_mhz,
        entry.mem_clock_mhz,
        entry.measured_tflops,
        entry.measured_tflops * 0.5,
        entry.measured_watts,
        entry.measured_tf_per_w
    )
}

/// The best verified raw ladder step (results are sorted by the objective), for information.
fn best_raw_frontier_step(results: &[AutotuneResult]) -> Option<&AutotuneResult> {
    results
        .iter()
        .find(|r| r.verified_b200 && r.notes == VF_FRONTIER_STEP_NOTE)
}

/// How the P3-vs-P1 XBAR crossover step ended.
#[derive(Debug, Clone)]
pub enum XbarOutcome {
    /// No safe P3 memory clock was discovered (or the display guard blocks it); nothing ran.
    NoP3Clock,
    /// The bisection ran but no probe met the loss budget: there is no knee, and P3 is not
    /// worth an arm of its own.
    Saturated {
        probes: usize,
        bracket_floor_mhz: u32,
    },
    Knee(XbarCrossoverResult),
}

/// Memory-clock arms of the V/f frontier after the XBAR crossover step. Arms the user chose
/// with `--mem-clocks-mhz` are kept; otherwise a knee runs P3 and P1 and a saturated crossover
/// drops the P3 arm (M2).
fn mem_clock_arms_after_xbar(
    current: Vec<Option<u32>>,
    user_chose_mem_clocks: bool,
    outcome: &XbarOutcome,
) -> Vec<Option<u32>> {
    if user_chose_mem_clocks {
        return current;
    }
    match outcome {
        XbarOutcome::Knee(x) => vec![Some(x.p3_mem_clock_mhz), None],
        XbarOutcome::Saturated { .. } => vec![None],
        XbarOutcome::NoP3Clock => current,
    }
}

/// Whether any paired probe was accepted within the XBAR loss budget (R2 W1-c7 `knee_valid`).
pub fn xbar_knee_valid(samples: &[PairedXbarSample], max_loss_pct: f64) -> bool {
    samples
        .iter()
        .any(|s| s.accepted && s.loss_pct <= max_loss_pct)
}

/// Legacy wattage-delta knee check retained for compatibility; prefer [`eval_vf_step_improvement`].
#[allow(dead_code)]
pub fn detect_vmin_knee(prev_watts: f64, curr_watts: f64) -> bool {
    if !prev_watts.is_finite() || !curr_watts.is_finite() || prev_watts <= 0.0 || curr_watts <= 0.0
    {
        return false;
    }
    (curr_watts - prev_watts) > -VMIN_KNEE_MIN_DROP_WATTS
}

/// Applies the permanent stability guardband below the `knee_anchor_offset`:
/// `-30 MHz` on clean knee/ceiling termination, `-60 MHz` if the search exited on a fault,
/// clamped at `>= 0 MHz`.
pub fn apply_guardband_offset(best_passing_offset: i32, exited_on_fault: bool) -> i32 {
    let guardband = if exited_on_fault {
        VF_GUARDBAND_FAULT_MHZ
    } else {
        VF_GUARDBAND_NORMAL_MHZ
    };
    (best_passing_offset - guardband).max(0)
}

// ---- Widened SDC-gated band (R3-10 ranks 1-3; 2026-11-28) ----

/// Ladder step above +210 MHz.
pub const VF_WIDENED_STEP_MHZ: i32 = 25;
/// Widened band: the saved candidate is never closer than this to the first failing step.
pub const VF_WIDENED_STEPBACK_MHZ: i32 = 50;
/// Qualification soak size in checked MACs (R3-10 §4.1 gate 3: 4.0e16; the draft's
/// `40_000_000_000_000` = 4.0e13 is a 1,000x typo, auditor note).
pub const WIDENED_SOAK_MIN_MACS: f64 = 4.0e16;
/// Upper bound on a soak's wall time (about 110-150 s at the 4.0e16 MAC target).
pub const WIDENED_SOAK_MAX_SECS: f64 = 360.0;
/// Layer A iterations per widened ladder step (340 CTAs each, 2 per SM).
pub const WIDENED_STEP_LAYER_A_ITERS: u32 = 8;
/// Layer A iterations during the qualification soak, every
/// [`WIDENED_SOAK_LAYER_A_EVERY_SECS`].
pub const WIDENED_SOAK_LAYER_A_ITERS: u32 = 16;
pub const WIDENED_SOAK_LAYER_A_EVERY_SECS: f64 = 30.0;
/// Soak retries, each 25 MHz lower, before falling back to the base band.
pub const WIDENED_SOAK_RETRIES: u32 = 2;
/// A widened qualification expires after 30 days (aging, R3-10 §4.1 gate 4).
pub const WIDENED_QUAL_TTL_SECS: u64 = 30 * 24 * 3600;
/// ... or after this many SDC backoff events.
pub const WIDENED_MAX_BACKOFF_EVENTS: u32 = 3;
/// R3-08 stretch guard: reject a step whose TF/s per reported MHz falls more than this below
/// the +0 anchor.
pub const VF_STRETCH_MAX_LOSS_PCT: f64 = 0.5;
/// The stretch guard stops the ascent only above this loss. Between `VF_STRETCH_MAX_LOSS_PCT` and
/// this a step just counts as not improving: on the RTX 5090 the delivered SM clock under a locked
/// target moves by up to +-2.5 % with the core offset, non-monotonically (OQ-028, ncu
/// `sm__cycles_elapsed.avg.per_second` 1,835-1,890 MHz at a locked 1,942), which tripped the old
/// 0.5 % stop at +30 MHz on every Efficiency run (internal test notes).
pub const VF_STRETCH_HARD_STOP_PCT: f64 = 5.0;
/// The frontier stops after this many consecutive steps that do not beat the best J/TF so far
/// (was 2). The same delivered-clock wobble makes single steps noisy; the best step, not the
/// last, anchors the guardband.
pub const VF_KNEE_PATIENCE_STEPS: u32 = 6;
/// P3 must beat P1 at equal TH/s by this many watts (R3-07 1.5 W, R4-07 2.0 W).
pub const XBAR_ISO_MARGIN_W: f64 = 2.0;
/// Hard P3 throughput-loss guard at the knee.
pub const XBAR_HARD_MAX_LOSS_PCT: f64 = 2.0;
/// Fallback P1 slope (W per Pearl TH/s), measured 1,717 -> 1,942 MHz on the RTX 5090.
pub const XBAR_DEFAULT_P1_SLOPE_W_PER_THS: f64 = 1.95;

/// V/f frontier ceiling: the base ceiling, or with `widen` the GPU's widened band cap under
/// SM clock cap `target_lgc_mhz` (never above +210 MHz uncapped), clamped to the NVML range.
pub fn vf_frontier_offset_ceiling_widened(
    target_lgc_mhz: Option<u32>,
    nvml_max_offset: Option<i32>,
    widen: bool,
) -> i32 {
    if !widen {
        return vf_frontier_offset_ceiling(target_lgc_mhz, nvml_max_offset);
    }
    let cap = crate::config::autotune_core_offset_cap(target_lgc_mhz, true);
    match nvml_max_offset {
        Some(max_off) => cap.min(max_off).max(0),
        None => cap,
    }
}

/// Next ladder offset: +30 MHz up to +210 MHz (unchanged), then +25 MHz steps ending exactly on
/// `ceiling`. `None` once the ceiling is reached.
pub fn next_frontier_offset(cur_mhz: i32, ceiling_mhz: i32) -> Option<i32> {
    if cur_mhz < MAX_AUTOTUNE_CORE_OFFSET_MHZ {
        let next = cur_mhz + VF_FRONTIER_STEP_MHZ;
        return (next <= ceiling_mhz).then_some(next);
    }
    (cur_mhz < ceiling_mhz).then(|| (cur_mhz + VF_WIDENED_STEP_MHZ).min(ceiling_mhz))
}

/// R5b-03 (OQ-028): local `±15 MHz` fine-step offset candidates around `center_mhz` to escape
/// discrete V/f bin sawtooth troughs (e.g. +1000 vs +900 MHz at locked SM clock). Always clamped
/// within `[0, safe_ceiling_mhz]` and excludes already-tested offsets.
#[allow(dead_code)]
pub fn local_fine_offset_candidates(
    center_mhz: i32,
    safe_ceiling_mhz: i32,
    tested: &[i32],
) -> Vec<i32> {
    let mut out = Vec::new();
    for delta in [-15i32, 15] {
        let cand = center_mhz + delta;
        if cand >= 0 && cand <= safe_ceiling_mhz && !tested.contains(&cand) && !out.contains(&cand)
        {
            out.push(cand);
        }
    }
    out
}

/// R5b-02 / R5b-03 Tier-1 L2-starvation detector: warns when delivered throughput efficiency
/// (`% peak/MHz`) drops below 88% at high SM clock (`> 2,380 MHz`), signaling either L2/XBAR
/// collapse (OQ-027) or a VRAM-streaming shape under memory throttling.
pub fn detect_l2_starvation_warning(sm_clock_mhz: u32, peak_pct_at_clk: f64) -> Option<String> {
    if sm_clock_mhz > 2_380 && peak_pct_at_clk > 0.0 && peak_pct_at_clk < 88.0 {
        Some(format!(
            "Tier-1 L2-starvation warning: {peak_pct_at_clk:.1}% peak/MHz (< 88.0%) at SM {sm_clock_mhz} MHz (> 2,380 MHz) — check for OQ-027 L2/XBAR drop (missing full SM lock under memory lock) or VRAM-streaming shape"
        ))
    } else {
        None
    }
}

/// Widened V_min knee: the last two steps each saved less than [`VMIN_KNEE_MIN_DROP_WATTS`].
/// No longer used by the frontier (2026-11-30): watts rise and fall with the delivered clock
/// (OQ-028), so the J/TF patience rule ([`VF_KNEE_PATIENCE_STEPS`]) stops the ladder instead.
#[allow(dead_code)]
pub fn widened_vmin_knee(step_watts: &[f64]) -> bool {
    let n = step_watts.len();
    n >= 3
        && step_watts[n - 3] - step_watts[n - 2] < VMIN_KNEE_MIN_DROP_WATTS
        && step_watts[n - 2] - step_watts[n - 1] < VMIN_KNEE_MIN_DROP_WATTS
}

/// Widened candidate offset: the knee anchor, stepped back 50 MHz from the first failing step
/// (25 MHz until 2026-11-30; doubled for margin with the higher +800 band caps).
pub fn widened_candidate_offset(knee_anchor_mhz: i32, first_fail_mhz: Option<i32>) -> i32 {
    match first_fail_mhz {
        Some(fail) => knee_anchor_mhz.min(fail - VF_WIDENED_STEPBACK_MHZ),
        None => knee_anchor_mhz,
    }
}

/// MACs one Layer B call checks: 2+2 rounds of the live shape (a transient fault in either
/// burst breaks the DMR match, so all 4 rounds count, R3-10 §2.1).
pub fn layer_b_soak_macs_per_call(m: i32, n: i32, k: i32) -> f64 {
    4.0 * f64::from(m) * f64::from(n) * f64::from(k)
}

pub fn widened_soak_complete(checked_macs: f64) -> bool {
    checked_macs >= WIDENED_SOAK_MIN_MACS
}

/// Whether a saved profile entry may run its widened offset (> +210 MHz) in `mine --autotune`:
/// B200-verified, soaked >= 4.0e16 MACs, clock-capped at <= 2,550 MHz, same driver/VBIOS,
/// calibrated within 30 days, fewer than 3 backoff events. (`VfProfileV2::select_preset` stays
/// a pure lookup; the live identity checks are in `main.rs`.)
pub fn widened_qualification(
    entry: &VfPresetEntry,
    identity_changed: bool,
    now_unix_s: u64,
) -> std::result::Result<(), String> {
    if entry.core_offset_mhz <= MAX_AUTOTUNE_CORE_OFFSET_MHZ {
        return Err("not a widened entry".into());
    }
    if !entry.verified_b200_fulldie {
        return Err("it is not B200-verified".into());
    }
    if !widened_soak_complete(entry.widened_soak_macs) {
        return Err(format!(
            "its qualification soak checked {:.2e} MACs (< {WIDENED_SOAK_MIN_MACS:.1e})",
            entry.widened_soak_macs
        ));
    }
    match entry.core_clock_mhz {
        Some(c) if c <= crate::config::AUTOTUNE_WIDENED_MAX_CLOCK_CAP_MHZ => {}
        _ => return Err("it has no SM clock cap <= 2,550 MHz".into()),
    }
    if identity_changed {
        return Err("the driver or VBIOS changed since calibration".into());
    }
    match entry.calibrated_at_unix_s {
        Some(t) if now_unix_s.saturating_sub(t) <= WIDENED_QUAL_TTL_SECS => {}
        _ => return Err("its calibration is older than 30 days (or undated)".into()),
    }
    if entry.backoff_events >= WIDENED_MAX_BACKOFF_EVENTS {
        return Err(format!(
            "it has {} SDC backoff events",
            entry.backoff_events
        ));
    }
    Ok(())
}

pub fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Local P1 power slope (W per Pearl TH/s) from two P1 anchors `(TH/s, W)`, clamped to a sane
/// range; the measured RTX 5090 default when the anchors are degenerate.
pub fn p1_power_slope_w_per_ths(lo: (f64, f64), hi: (f64, f64)) -> f64 {
    let (dth, dw) = (hi.0 - lo.0, hi.1 - lo.1);
    if !(dth.is_finite() && dw.is_finite()) || dth <= 1.0 {
        return XBAR_DEFAULT_P1_SLOPE_W_PER_THS;
    }
    (dw / dth).clamp(0.5, 5.0)
}

/// P3 is accepted at a clock only when it beats P1 at equal TH/s by [`XBAR_ISO_MARGIN_W`]:
/// `W_P3 < W_P1 - slope * (TH_P1 - TH_P3) - margin`, and its XBAR loss is within `loss_budget`
/// (<= 2 %). Inputs are `(Pearl TH/s, W)`.
pub fn xbar_p3_accepted(
    p1: (f64, f64),
    p3: (f64, f64),
    slope_w_per_ths: f64,
    loss_pct: f64,
    loss_budget_pct: f64,
) -> bool {
    let iso_p1_w = p1.1 - slope_w_per_ths * (p1.0 - p3.0);
    p3.1.is_finite()
        && p3.1 > 0.0
        && p3.1 < iso_p1_w - XBAR_ISO_MARGIN_W
        && loss_pct <= loss_budget_pct.min(XBAR_HARD_MAX_LOSS_PCT)
}

/// A discovered P3 arm runs only under an SM clock cap at or below the measured knee (never
/// uncapped, never above the knee; R3-07 §5 step 3).
pub fn p3_arm_allowed(lgc_mhz: Option<u32>, knee_sm_clock_mhz: Option<u32>) -> bool {
    match (lgc_mhz, knee_sm_clock_mhz) {
        (Some(c), Some(k)) => c <= k,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// [`eval_vf_step_improvement`] with the R3-08 stretch guard against the +0 anchor
/// (`zero_anchor = (TF/s, mean reported SM MHz)` at the same shape / cap / memory clock). In the
/// widened band any J/TF drop advances the anchor (the watts knee stops the ladder instead).
pub fn eval_vf_step_improvement_with_anchor(
    target_lgc_mhz: Option<u32>,
    avg_sm_mhz: f64,
    avg_power_w: f64,
    effective_tflops: f64,
    anchor_j_per_tf: Option<f64>,
    zero_anchor: Option<(f64, f64)>,
    widened_step: bool,
) -> VfStepEvaluation {
    let mut eval = eval_vf_step_improvement(
        target_lgc_mhz,
        avg_sm_mhz,
        avg_power_w,
        effective_tflops,
        anchor_j_per_tf,
    );
    if widened_step && eval.clock_within_band && !eval.improved {
        eval.improved = matches!(
            (eval.j_per_tf, anchor_j_per_tf),
            (Some(j), Some(a)) if j < a
        );
    }
    if let Some((tf0, mhz0)) = zero_anchor
        && let Some(check) = crate::power_metrics::eval_clock_stretch_against_anchor(
            tf0,
            mhz0,
            effective_tflops,
            avg_sm_mhz,
            VF_STRETCH_MAX_LOSS_PCT,
        )
    {
        eval.stretch_loss_pct = Some(check.stretch_loss_pct);
        if check.stretched {
            eval.stretched = true;
            // Below the hard stop a stretched step still competes on J/TF: the delivered clock moves
            // with the offset (OQ-028), so per-MHz loss alone is not instability. The second
            // 2026-11-30 run anchored Efficiency at +360 although +485 had 3 % better J/TF.
            if check.stretch_loss_pct >= VF_STRETCH_HARD_STOP_PCT {
                eval.improved = false;
            }
        }
    }
    eval
}

// ---- Power-limit-aware knee (OQ-033) ----

/// Average power within this fraction of the enforced power limit counts as power-limited.
pub const VF_POWER_LIMITED_FRAC: f64 = 0.02;
/// [`VfKneeMetric::TfGain`]: a base-band step improves when TF/s beats the anchor by this much
/// (the 2026-11-30 Max ladder gained 0.12-0.25 % per 30 MHz step at a flat 600 W).
pub const VF_TF_MIN_GAIN_FRAC: f64 = 0.001;
/// R5b-09 (B §C2): Stage-1 iso-TH/s screening band (`-0.35 %`) when Max drops below the 600 W TGP
/// wall into the on-die activity-limited regime, so real watt drops are not rejected by unlocked
/// Max's ~0.142 % per-pair noise.
pub const VF_TF_HELD_TOLERANCE_FRAC: f64 = 0.0035;
/// R5b-09 (B §C2): minimum J/TF improvement (`0.40 %`, ~2.1 W at 530 W) required to advance the
/// anchor in the below-TGP activity-limited Max regime while TH/s holds within
/// [`VF_TF_HELD_TOLERANCE_FRAC`].
pub const VF_MAX_ACTIVITY_J_PER_TF_MIN_FRAC: f64 = 0.004;
/// R5b-09 (B §C2): `ε`-Pareto throughput band (`0.30 %` TH/s) for `--objective throughput` finalist
/// selection — among B200-verified finalists within 0.30 % of best TH/s, prefer higher TH/W
/// (lower watts) instead of burning +20 W for noise-level +0.1 % TH/s.
pub const MAX_EPSILON_PARETO_TH_FRAC: f64 = 0.003;
/// R5b-09 (B §C1/C2): headroom (MHz) above the measured natural memory-free SM clock when setting
/// a non-binding full SM lock for memory-locked Max (`snap_15mhz(f_nat + 45)`), avoiding both
/// lock clipping (`2,310 -> 2,302 MHz`, -0.78 % TH/s) and oversized `2,550` full-lock `0x4d`
/// XBAR/NVVDD inflation (~+12 W / +60 MHz reported clock for 0 TH/s).
pub const MAX_NON_BINDING_LOCK_HEADROOM_MHZ: u32 = 45;

/// R5b-09 (B §C1/C2): tight non-binding full SM lock (`snap_15mhz(f_nat + 45)`) clamped to
/// `requested_cap_mhz`. Used when locking memory under `--objective throughput`.
pub fn non_binding_max_full_lock_mhz(natural_sm_mhz: f64, requested_cap_mhz: u32) -> u32 {
    if !natural_sm_mhz.is_finite() || natural_sm_mhz <= 210.0 {
        return requested_cap_mhz;
    }
    let target = (natural_sm_mhz.round() as u32).saturating_add(MAX_NON_BINDING_LOCK_HEADROOM_MHZ);
    snap_15mhz(target).min(requested_cap_mhz)
}

/// R5b-09 (B §C3): 3-point post-guardband local offset search `[off_gb, off_gb - 15, off_gb - 30]`
/// (all `>= 0` and `<= off_gb`, preserving or increasing voltage margin) to prevent guardbanding
/// from landing in an OQ-028 NAFLL sawtooth trough.
pub fn post_guardband_local_offsets(off_gb: i32) -> Vec<i32> {
    let mut out = Vec::with_capacity(3);
    for delta in [0i32, 15, 30] {
        let cand = off_gb - delta;
        if cand >= 0 && !out.contains(&cand) {
            out.push(cand);
        }
    }
    out
}

/// R5b-09 (B §C2): `ε`-Pareto finalist selector for `--objective throughput`.
/// Computes `r_max` across all B200-verified entries and returns the index with highest `TF/W`
/// (tie-breaking on higher `TF/s`, then lower `W`) within `MAX_EPSILON_PARETO_TH_FRAC` (`0.30 %`)
/// of `r_max`.
pub fn select_max_epsilon_pareto(entries: &[VfPresetEntry]) -> Option<usize> {
    let r_max = entries
        .iter()
        .filter(|e| {
            e.verified_b200_fulldie && e.measured_tflops.is_finite() && e.measured_tflops > 0.0
        })
        .map(|e| e.measured_tflops)
        .fold(0.0f64, f64::max);
    if r_max <= 0.0 {
        return None;
    }
    let floor = r_max * (1.0 - MAX_EPSILON_PARETO_TH_FRAC);
    let mut best: Option<usize> = None;
    for (idx, e) in entries.iter().enumerate() {
        if !e.verified_b200_fulldie || !e.measured_tflops.is_finite() || e.measured_tflops < floor {
            continue;
        }
        let replace = match best {
            None => true,
            Some(bi) => {
                let b = &entries[bi];
                if (e.measured_tf_per_w - b.measured_tf_per_w).abs() > 1e-9 {
                    e.measured_tf_per_w > b.measured_tf_per_w
                } else if (e.measured_tflops - b.measured_tflops).abs() > 1e-9 {
                    e.measured_tflops > b.measured_tflops
                } else {
                    e.measured_watts < b.measured_watts
                }
            }
        };
        if replace {
            best = Some(idx);
        }
    }
    best
}

/// What a V/f frontier step is judged on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfKneeMetric {
    /// Energy per TFLOP must drop (>= 0.5 % in the base band), with the SM clock within +-30 MHz
    /// of the target: the efficiency objective below the power limit.
    JPerTf,
    /// TF/s must rise (>= 0.1 % in the base band), or hold within 0.1 % while J/TF drops >= 0.5 %.
    /// The throughput objective, and any step at the power limit: there an undervolt turns into
    /// clock, not watts, so watts and J/TF stay nearly flat while TF/s climbs (OQ-033).
    TfGain,
}

/// Whether a step ran at the power limit: the NVML `SW_POWER_CAP` clock-event reason was seen in
/// the window, or the average power is within [`VF_POWER_LIMITED_FRAC`] of `power_limit_w`.
pub fn vf_step_power_limited(
    avg_power_w: f64,
    power_limit_w: Option<f64>,
    throttle_mask_or: Option<u64>,
) -> bool {
    let cap_bit = crate::nvml::NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP;
    if throttle_mask_or.is_some_and(|m| m & cap_bit != 0) {
        return true;
    }
    match power_limit_w {
        Some(limit) if limit.is_finite() && limit > 0.0 && avg_power_w.is_finite() => {
            avg_power_w >= limit * (1.0 - VF_POWER_LIMITED_FRAC)
        }
        _ => false,
    }
}

/// Which guardbanded frontier point the run keeps across arms: under `Throughput`, uses the
/// R5b-09 `ε`-Pareto rule (within [`MAX_EPSILON_PARETO_TH_FRAC`] = 0.30 % of best TF/s, prefer
/// higher TF/W / lower watts; otherwise higher TF/s); under `Efficiency`, higher TF/W.
pub fn vf_entry_beats(
    objective: AutotuneObjective,
    cand: &VfPresetEntry,
    cur: &VfPresetEntry,
) -> bool {
    match objective {
        AutotuneObjective::Throughput => {
            let max_tf = cand.measured_tflops.max(cur.measured_tflops);
            if max_tf > 0.0
                && (cand.measured_tflops - cur.measured_tflops).abs()
                    <= max_tf * MAX_EPSILON_PARETO_TH_FRAC
            {
                cand.measured_tf_per_w > cur.measured_tf_per_w
            } else {
                cand.measured_tflops > cur.measured_tflops
            }
        }
        AutotuneObjective::Efficiency => cand.measured_tf_per_w > cur.measured_tf_per_w,
    }
}

pub fn vf_knee_metric(objective: AutotuneObjective, power_limited: bool) -> VfKneeMetric {
    if objective == AutotuneObjective::Throughput || power_limited {
        VfKneeMetric::TfGain
    } else {
        VfKneeMetric::JPerTf
    }
}

/// [`eval_vf_step_improvement_with_anchor`] judged on `metric` (OQ-033). Under
/// [`VfKneeMetric::JPerTf`] it is unchanged. Under [`VfKneeMetric::TfGain`]:
/// - the SM clock only fails the check above `target + 30 MHz` (a cap that does not hold). Below
///   the target it is the power limit or the activity limiter holding the clock under a lock it
///   cannot reach, not a throttle artifact: a throttle lowers TF/s, so it cannot fake a TF/s gain;
/// - a step improves when TF/s beats `anchor_tflops` by [`VF_TF_MIN_GAIN_FRAC`] (any gain in the
///   widened band), or holds within that while J/TF drops by the base-band 0.5 %;
/// - the stretch guard's 5 % hard stop still applies.
#[allow(clippy::too_many_arguments)]
pub fn eval_vf_step_power_aware(
    metric: VfKneeMetric,
    target_lgc_mhz: Option<u32>,
    avg_sm_mhz: f64,
    avg_power_w: f64,
    effective_tflops: f64,
    anchor_j_per_tf: Option<f64>,
    anchor_tflops: Option<f64>,
    zero_anchor: Option<(f64, f64)>,
    widened_step: bool,
) -> VfStepEvaluation {
    let mut eval = eval_vf_step_improvement_with_anchor(
        target_lgc_mhz,
        avg_sm_mhz,
        avg_power_w,
        effective_tflops,
        anchor_j_per_tf,
        zero_anchor,
        widened_step,
    );
    if metric == VfKneeMetric::JPerTf {
        return eval;
    }
    eval.clock_within_band = match target_lgc_mhz {
        Some(t) if avg_sm_mhz.is_finite() && avg_sm_mhz > 0.0 => {
            avg_sm_mhz <= f64::from(t) + VF_SM_CLOCK_TOLERANCE_MHZ
        }
        _ => true,
    };
    let tf_ok = effective_tflops.is_finite() && effective_tflops > 0.0;
    let (gain, held) = match anchor_tflops {
        Some(a) if a.is_finite() && a > 0.0 => {
            let gain = if widened_step {
                effective_tflops > a
            } else {
                effective_tflops >= a * (1.0 + VF_TF_MIN_GAIN_FRAC)
            };
            (
                gain,
                effective_tflops >= a * (1.0 - VF_TF_HELD_TOLERANCE_FRAC),
            )
        }
        _ => (true, true),
    };
    let cheaper = matches!(
        (eval.j_per_tf, anchor_j_per_tf),
        (Some(j), Some(a)) if a.is_finite() && a > 0.0 && j <= a * (1.0 - VF_MAX_ACTIVITY_J_PER_TF_MIN_FRAC)
    );
    let hard_stretch = eval
        .stretch_loss_pct
        .is_some_and(|l| eval.stretched && l >= VF_STRETCH_HARD_STOP_PCT);
    eval.improved = eval.clock_within_band && tf_ok && !hard_stretch && (gain || (held && cheaper));
    eval
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AutotuneResult {
    pub sku: String,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub tile: String,
    pub block_k: i32,
    pub stages: i32,
    pub swizzle: i32,
    pub blocks_per_sm: i32,
    pub power_limit_w: Option<u32>,
    pub core_clock_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_clock_mhz: Option<u32>,
    pub static_vram_mib: f64,
    pub rounds: u32,
    pub ms_per_round: f64,
    pub effective_tflops: f64,
    pub tiles_per_sec: f64,
    pub nvml_samples: usize,
    pub avg_power_w: f64,
    pub max_temp_c: f64,
    pub avg_sm_mhz: f64,
    pub avg_mem_mhz: f64,
    pub tflops_per_watt: f64,
    pub tiles_per_watt: f64,
    pub verified_b200: bool,
    pub canary_checksum: String,
    pub notes: String,
}

/// Returns the SM-exact, dual-pool L2-safe `--preset efficiency` `(M, N, K)` geometry for a GPU
/// dispatched on `(sm_count, l2_cache_bytes)` covering all 6 Blackwell consumer SKUs.
/// All geometries satisfy `M % 256 == 0`, `N % 128 == 0`, `K % 128 == 0`, and exact integer waves
/// on `frag256x128_v2 @ BPS=1`, maximizing `N` (cutting `1/(2N)` prep traffic) while keeping `B`
/// inside persisting L2 and `2*A + 640 KiB <= L_non` (Tier-S):
/// - RTX 5090 (170 SMs, 96 MiB L2): `3840x13056x4096` (9.00 waves, swz=6, Tier-S, 81.6 MiB with
///   pads). Post-R2 silicon A/B against the previous `K=4608` (91.8 MiB): +1.18 % TH/s and
///   +0.63 % TH/W at P3 7,001 MHz, -0.26 % TH/s and +0.07 % TH/W at P1; DRAM reads per launch
///   drop from 20 MB to 4 MB (internal test notes).
/// - RTX 5080 (84 SMs, 64 MiB L2): `2048x8064x4608` (6.00 waves, swz=9, Tier-S).
/// - RTX 5070 Ti (70 SMs, 48 MiB L2): `1792x6400x4608` (5.00 waves, swz=10, Tier-S by the
///   classifier but 92.7 % of L2 with pads, above the ~86 % band measured on the RTX 5090).
/// - RTX 5070 (48 SMs, 48 MiB L2): `1536x6144x4608` (6.00 waves, swz=8, Tier-S).
/// - RTX 5060 Ti 8 GB / 16 GB (36 SMs, 32 MiB L2): `1536x4608x4096` (6.00 waves, swz=6, Tier-A:
///   95.7 % of L2, both `A` slots do not fit beside the persisting `B`).
///
/// The RTX 5070 Ti and RTX 5060 Ti 8 GB shapes were picked by `autotune --efficiency` on
/// a test rig (2026-12-01, internal test notes, memory free, VERIFIED): 5070 Ti
/// 161.07 TH/s at its 250 W cap vs 158.98 on the config default (+1.3 % TH/s); 5060 Ti 0.684 vs
/// 0.668 TH/W (+2.4 %, -0.5 % TH/s). Their config defaults (used by Balanced / Max) and their
/// memory rules are unchanged. The RTX 5080 and RTX 5070 shapes are unmeasured on silicon;
/// `autotune --quick` carries the wave-exact Tier-S `K <= 4096` alternatives
/// (internal test notes).
pub fn efficiency_geometry_for_device(sm_count: i32, l2_cache_bytes: usize) -> (i32, i32, i32) {
    const MIB: usize = 1024 * 1024;
    if sm_count >= 128 || l2_cache_bytes >= 80 * MIB {
        (3840, 13056, 4096)
    } else if sm_count >= 76 || l2_cache_bytes >= 60 * MIB {
        (2048, 8064, 4608)
    } else if sm_count >= 56 {
        (1792, 6400, 4608)
    } else if sm_count >= 40 {
        (1536, 6144, 4608)
    } else {
        (1536, 4608, 4096)
    }
}

/// [`efficiency_geometry_for_device`] plus the matching efficiency `swizzle_group`, as
/// `(M, N, K, swz)`: the full `--preset efficiency` operating point for one SKU tier.
pub fn efficiency_geometry_and_swizzle_for_device(
    sm_count: i32,
    l2_cache_bytes: usize,
) -> (i32, i32, i32, i32) {
    let (m, n, k) = efficiency_geometry_for_device(sm_count, l2_cache_bytes);
    let swz = default_swizzle_for_device(sm_count, l2_cache_bytes);
    (m, n, k, swz)
}

fn default_swizzle_for_device(sm_count: i32, l2_cache_bytes: usize) -> i32 {
    const MIB: usize = 1024 * 1024;
    if sm_count >= 128 || l2_cache_bytes >= 80 * MIB {
        6
    } else if sm_count >= 76 || l2_cache_bytes >= 60 * MIB {
        9
    } else if sm_count >= 56 {
        10
    } else if sm_count >= 40 {
        8
    } else {
        6
    }
}

/// Fail-closed display-active guard: ONLY allows `-lmc` memory clock lock when NVML
/// explicitly reports `display_active == Some(false)` (headless compute GPU).
pub fn is_mem_clock_lock_allowed(display_active: Option<bool>) -> bool {
    matches!(display_active, Some(false))
}

/// Fail-closed power-limit guard: ONLY allows modifying NVML power limit when the original
/// limit was queried successfully so RAII Drop can reliably restore it (M11).
pub fn can_safely_apply_power_limit(orig_power_limit_mw: Option<u32>) -> bool {
    orig_power_limit_mw.is_some()
}

/// Fail-closed core-offset guard: ONLY allows modifying NVML core V/f offset when the original
/// offset was queried successfully so RAII Drop can reliably restore it.
pub fn can_safely_apply_core_offset(orig_core_offset_mhz: Option<i32>) -> bool {
    orig_core_offset_mhz.is_some()
}

/// Steps down an unstable positive core clock offset by `-30 MHz` (clamped at `0`).
/// Returns `None` once already at or below `0 MHz`.
pub fn next_backoff_core_offset(current_offset_mhz: i32) -> Option<i32> {
    if current_offset_mhz > 0 {
        Some((current_offset_mhz - CORE_OFFSET_BACKOFF_STEP_MHZ).max(0))
    } else {
        None
    }
}

/// Actuator-level autotune offset cap (tune policy): no autotune path
/// (manual `--core-offsets-mhz` sweep, V/f frontier, guardband, probes, backoff) applies a core
/// offset above +210 MHz, with or without an `lgc` cap. Outside autotune the user's offset is
/// applied as configured.
#[derive(Debug, Clone, Copy, Default)]
struct BoostGuard;

impl BoostGuard {
    /// Widened-band actuator check: the cap of SM clock cap `lgc` (`widen` off or no cap: +210).
    fn check_offset_under(&self, offset_mhz: i32, lgc: Option<u32>, widen: bool) -> Result<()> {
        if offset_mhz <= MAX_AUTOTUNE_CORE_OFFSET_MHZ {
            return Ok(());
        }
        let cap = crate::config::autotune_core_offset_cap(lgc, widen);
        ensure!(
            widen && offset_mhz <= cap,
            "autotune never applies a core offset above {cap:+} MHz here (got {offset_mhz:+} MHz, SM clock cap {lgc:?}); above +{MAX_AUTOTUNE_CORE_OFFSET_MHZ} MHz needs --widen and an SM clock cap <= 2,550 MHz"
        );
        Ok(())
    }

    #[allow(dead_code)] // base-cap check; the actuator uses `check_offset_under`
    fn check_offset(&self, offset_mhz: i32) -> Result<()> {
        ensure!(
            crate::config::is_autotune_core_offset_allowed(offset_mhz),
            "autotune never applies a core offset above +{MAX_AUTOTUNE_CORE_OFFSET_MHZ} MHz (got {offset_mhz:+} MHz); \
             set higher offsets yourself in the mining config (autotune off applies them as-is)"
        );
        Ok(())
    }
}

/// Largest core offset (MHz) autotune applies.
const MAX_AUTOTUNE_CORE_OFFSET_MHZ: i32 = crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ;

/// D12 preflight (R3-09 §3): refuse, before any NVML write, an autotune run that would write a
/// core offset over an external (LACT) curve or lock memory over a LACT memory offset, unless
/// `--override-external-vf`. Only flags that actually write count (`--apply-clocks` gates them),
/// so a run that applies nothing is never refused.
pub fn validate_external_vf_autotune_plan(
    external_vf: &crate::lact::ExternalVfState,
    writes_core_offsets: bool,
    writes_mem_locks: bool,
    override_external_vf: bool,
) -> Result<()> {
    if writes_core_offsets {
        crate::lact::check_core_offset_write(external_vf, override_external_vf, 0)
            .map_err(anyhow::Error::msg)?;
    }
    if writes_mem_locks {
        crate::lact::check_mem_lock_write(external_vf, override_external_vf, 0)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Up-front check of a manual `--core-offsets-mhz` x `--core-clocks-mhz` sweep plan: every offset the
/// sweep will actuate must be within autotune's +210 MHz cap, so an out-of-scope plan is
/// rejected before any NVML state is touched. `ClockGuard` re-checks at the actuator.
fn validate_offset_sweep_plan(offsets: &[Option<i32>]) -> Result<()> {
    for &off in offsets.iter().flatten() {
        ensure!(
            crate::config::is_autotune_core_offset_allowed(off),
            "--core-offsets-mhz {off:+} exceeds autotune's +{MAX_AUTOTUNE_CORE_OFFSET_MHZ} MHz cap; \
             higher offsets are a mining-config setting (applied as-is without autotune)"
        );
    }
    Ok(())
}

/// RAII hardware clock/power guard that unconditionally restores stock limits & unlocked clocks
/// on drop (normal completion, error, panic, or `SIGINT`).
struct ClockGuard<'a> {
    session: &'a NvmlSession,
    handle: NvmlGpuHandle,
    orig_power_limit_mw: Option<u32>,
    orig_core_offset_mhz: Option<i32>,
    touched_power: bool,
    touched_gpu_clock: bool,
    touched_mem_clock: bool,
    touched_offset: bool,
    boost_guard: BoostGuard,
    /// Core offset currently in effect (original until this guard applies one).
    applied_offset_mhz: Option<i32>,
    /// SM clock cap this guard has in effect (`None` = released).
    applied_lgc_mhz: Option<u32>,
    /// The SM clock is written as a full lock (min = max = `applied_lgc_mhz`) instead of a cap,
    /// because this guard also holds a memory lock: memory locked without a full SM lock drops
    /// the L2 clock (internal test notes section A, OQ-027).
    gpu_lock_full: bool,
    /// Memory clock lock this guard has in effect (`None` = not locked by this guard).
    applied_lmc_mhz: Option<u32>,
    /// The shape being tuned is L2-resident (Tier-S): with a full SM lock, memory may then be
    /// locked down to 810 MHz ([`crate::config::autotune_mem_lock_floor_mhz`]). Set per shape.
    l2_resident_shape: bool,
    /// `--widen`: the widened band caps apply (always under an SM clock cap).
    widen: bool,
    /// D12 external (LACT) state and `--override-external-vf`.
    external_vf: crate::lact::ExternalVfState,
    override_external_vf: bool,
    pci_bus_id: String,
}

/// Actuator-level memory-lock guard (R2 W1-c6): the memory floor
/// ([`crate::config::autotune_mem_lock_floor_mhz`]: 2,500 MHz, or 810 MHz for an L2-resident
/// shape under a full SM lock) and the fail-closed display guard, evaluated on a fresh
/// `display_active` poll at every `-lmc`.
fn check_mem_lock_allowed(
    mhz: u32,
    display_active: Option<bool>,
    full_sm_lock: bool,
    l2_resident_shape: bool,
) -> Result<()> {
    let floor = crate::config::autotune_mem_lock_floor_mhz(full_sm_lock, l2_resident_shape);
    ensure!(
        mhz >= floor,
        "refusing memory clock lock {mhz} MHz (< {floor} MHz; below 2,500 MHz only an L2-resident shape under a full SM lock may go, down to 810: full_sm_lock={full_sm_lock}, l2_resident_shape={l2_resident_shape})"
    );
    ensure!(
        is_mem_clock_lock_allowed(display_active),
        "refusing memory clock lock {mhz} MHz: display_active={display_active:?} (fail-closed display guard)"
    );
    Ok(())
}

/// Order of a combined (lgc, offset) transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActuationOrder {
    /// Lower the offset first, then move the clock cap (never runs the old, higher offset at a
    /// new, higher clock).
    OffsetThenClock,
    /// Move the clock cap first, then raise the offset (the new offset only ever runs under the
    /// new cap).
    ClockThenOffset,
}

/// R2 W1-c6 monotone actuation: an offset decrease is applied before the clock change.
fn actuation_order(current_offset: Option<i32>, new_offset: Option<i32>) -> ActuationOrder {
    match (current_offset, new_offset) {
        (Some(cur), Some(new)) if new < cur => ActuationOrder::OffsetThenClock,
        _ => ActuationOrder::ClockThenOffset,
    }
}

/// One NVML write of a full operating point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClockOp {
    PowerLimitW(u32),
    Clock(MemSwitchOp),
}

/// The SM lock of an operating point: a full lock (min = max) while memory is locked, because
/// memory locked without one drops the L2 clock (OQ-027, internal test notes
/// section A); a cap otherwise.
fn point_sm_lock(lgc: Option<u32>, lmc: Option<u32>) -> SmLock {
    match (lgc, lmc) {
        (None, _) => SmLock::Released,
        (Some(c), Some(_)) => SmLock::Full(c),
        (Some(c), None) => SmLock::Cap(c),
    }
}

fn sm_lock_op(sm: SmLock) -> MemSwitchOp {
    match sm {
        SmLock::Released => MemSwitchOp::SmRelease,
        SmLock::Cap(c) => MemSwitchOp::SmCap(c),
        SmLock::Full(c) => MemSwitchOp::SmFull(c),
    }
}

/// NVML writes for one (power limit, lgc, lmc, offset) operating point, starting from `cur`.
/// `lgc` / `lmc` `None` release that lock, so a point without a lock never inherits the previous
/// point's (L1). When the memory clock changes, the order is OQ-032's
/// ([`crate::mem_switch::mem_switch_ops`]): offset 0, SM full lock -> cap, the memory switch, the
/// point's SM lock, the point's offset last. Otherwise it is monotone (see [`actuation_order`]):
/// the offset is written exactly once, before the SM lock when it decreases and after it when it
/// increases.
fn operating_point_ops(
    cur: ClockState,
    offset_writable: bool,
    pl: Option<u32>,
    lgc: Option<u32>,
    lmc: Option<u32>,
    offset_mhz: i32,
) -> Vec<ClockOp> {
    let mut ops = Vec::new();
    if let Some(w) = pl {
        ops.push(ClockOp::PowerLimitW(w));
    }
    let sm = point_sm_lock(lgc, lmc);
    let switch = crate::mem_switch::mem_switch_ops(cur, lmc, sm, Some(offset_mhz), offset_writable);
    if !switch.ops.is_empty() {
        ops.extend(switch.ops.into_iter().map(ClockOp::Clock));
        // An offset this guard may not write is still requested last, so it is refused exactly
        // as before (D12 / unknown original).
        if !offset_writable {
            ops.push(ClockOp::Clock(MemSwitchOp::CoreOffset(offset_mhz)));
        }
        return ops;
    }
    let offset_first =
        actuation_order(cur.offset_mhz, Some(offset_mhz)) == ActuationOrder::OffsetThenClock;
    if offset_first {
        ops.push(ClockOp::Clock(MemSwitchOp::CoreOffset(offset_mhz)));
    }
    ops.push(ClockOp::Clock(sm_lock_op(sm)));
    if !offset_first {
        ops.push(ClockOp::Clock(MemSwitchOp::CoreOffset(offset_mhz)));
    }
    ops
}

/// The guard's own NVML writes, in the order [`crate::mem_switch`] plans them.
impl ClockWriter for ClockGuard<'_> {
    type Error = anyhow::Error;
    fn core_offset(&mut self, mhz: i32) -> Result<()> {
        self.apply_core_offset_mhz(mhz)
    }
    fn sm_cap(&mut self, max_mhz: u32) -> Result<()> {
        self.write_gpu_lock(max_mhz, false)
    }
    fn sm_full(&mut self, mhz: u32) -> Result<()> {
        self.write_gpu_lock(mhz, true)
    }
    fn sm_release(&mut self) -> Result<()> {
        self.reset_gpu_clock();
        Ok(())
    }
    fn mem_lock(&mut self, mhz: u32) -> Result<()> {
        self.write_mem_lock(mhz)
    }
    fn mem_reset(&mut self) -> Result<()> {
        self.write_mem_reset()
    }
}

impl<'a> ClockGuard<'a> {
    /// Applies one full operating point (see [`operating_point_ops`]). The outer error is a
    /// failed power-limit or clock-lock write (or a memory switch refused before it started);
    /// the inner one means NVML rejected the offset.
    fn apply_operating_point(
        &mut self,
        pl: Option<u32>,
        lgc: Option<u32>,
        lmc: Option<u32>,
        offset_mhz: i32,
    ) -> Result<Result<()>> {
        // The whole target point is checked before any write (a widened offset only under its
        // cap; the memory-lock guards).
        self.boost_guard
            .check_offset_under(offset_mhz, lgc, self.widen)?;
        if let Some(m) = lmc {
            // The point's SM clock is a full lock whenever it locks memory (point_sm_lock).
            self.check_mem_lock(m, lgc.is_some())?;
        }
        let cur = self.clock_state();
        let ops = operating_point_ops(cur, self.offset_writable(), pl, lgc, lmc, offset_mhz);
        let switches = ops
            .iter()
            .any(|op| matches!(op, ClockOp::Clock(o) if o.is_mem()));
        if switches {
            for op in &ops {
                if let ClockOp::PowerLimitW(w) = *op {
                    self.apply_power_limit_w(w)?;
                }
            }
            if lgc.is_none() && lmc.is_some() {
                warn!(
                    "[autotune] warning: locking memory without an SM clock lock; the L2 clock may drop (OQ-027)"
                );
            }
            self.warn_mem_switch(cur);
            let clock: Vec<MemSwitchOp> = ops
                .iter()
                .filter_map(|op| match op {
                    ClockOp::Clock(o) => Some(*o),
                    ClockOp::PowerLimitW(_) => None,
                })
                .collect();
            return self.run_mem_switch(cur, &clock);
        }
        for op in ops {
            match op {
                ClockOp::PowerLimitW(w) => self.apply_power_limit_w(w)?,
                ClockOp::Clock(MemSwitchOp::CoreOffset(off)) => {
                    if let Err(e) = self.apply_core_offset_mhz(off) {
                        return Ok(Err(e));
                    }
                }
                ClockOp::Clock(o) => crate::mem_switch::write_op(self, o)?,
            }
        }
        Ok(Ok(()))
    }

    /// What this guard has in effect, for [`crate::mem_switch`].
    fn clock_state(&self) -> ClockState {
        ClockState {
            offset_mhz: self.applied_offset_mhz,
            sm: match self.applied_lgc_mhz {
                None => SmLock::Released,
                Some(c) if self.gpu_lock_full => SmLock::Full(c),
                Some(c) => SmLock::Cap(c),
            },
            mem_mhz: self.applied_lmc_mhz,
        }
    }

    /// Whether the guard may write the NVML offset (also to set it to 0 for a memory switch):
    /// no D12 external curve (or `--override-external-vf`) and a known original to restore.
    fn offset_writable(&self) -> bool {
        self.may_write_offset() && can_safely_apply_core_offset(self.orig_core_offset_mhz)
    }

    /// OQ-032 warnings for a memory switch the guard cannot make at offset 0.
    fn warn_mem_switch(&self, cur: ClockState) {
        if self.external_vf.blocks_core_offset_writes() && !self.override_external_vf {
            warn!(
                "[autotune] warning: switching the memory clock under an external (LACT) V/f curve; NVML cannot see or remove its offset without replacing the curve (OQ-032)"
            );
        } else if !self.offset_writable() && cur.offset_mhz != Some(0) {
            warn!(
                "[autotune] warning: switching the memory clock with core offset {:?} MHz applied: the original offset is unknown, so it is not set to 0 first (OQ-032)",
                cur.offset_mhz
            );
        }
    }

    /// Runs a memory switch planned by [`crate::mem_switch`] (see `apply_operating_point` for
    /// the two error levels). A failure before or at the switch puts the steps already done back.
    fn run_mem_switch(&mut self, cur: ClockState, ops: &[MemSwitchOp]) -> Result<Result<()>> {
        let after = crate::mem_switch::apply_ops(self, cur, ops)
            .map_err(|f| anyhow::anyhow!("memory clock switch: {f}"))?;
        let mut offset_err = None;
        for (op, e) in after {
            match op {
                MemSwitchOp::CoreOffset(_) => {
                    offset_err.get_or_insert(e);
                }
                _ => return Err(e.context(format!("{op:?} after the memory clock switch"))),
            }
        }
        Ok(offset_err.map_or(Ok(()), Err))
    }

    /// Display guard, memory floor and LACT memory-offset guard, before any write of a point.
    fn check_mem_lock(&self, mhz: u32, full_sm_lock: bool) -> Result<()> {
        let display_active = self
            .session
            .poll_device_slow(&self.handle, false)
            .display_active;
        check_mem_lock_allowed(mhz, display_active, full_sm_lock, self.l2_resident_shape)?;
        crate::lact::check_mem_lock_write(&self.external_vf, self.override_external_vf, mhz)
            .map_err(anyhow::Error::msg)
    }

    fn new(
        session: &'a NvmlSession,
        handle: NvmlGpuHandle,
        widen: bool,
        external_vf: crate::lact::ExternalVfState,
        override_external_vf: bool,
    ) -> Self {
        let pci_bus_id = handle.pci_bus_id().to_string();
        let orig_power_limit_mw = session
            .get_power_limit_mw(&handle)
            .ok()
            .or_else(|| session.get_default_power_limit_mw(&handle).ok());
        let orig_core_offset_mhz = session.get_core_clock_offset_mhz(&handle).ok();
        Self {
            session,
            handle,
            orig_power_limit_mw,
            orig_core_offset_mhz,
            touched_power: false,
            touched_gpu_clock: false,
            touched_mem_clock: false,
            touched_offset: false,
            boost_guard: BoostGuard,
            applied_offset_mhz: orig_core_offset_mhz,
            applied_lgc_mhz: None,
            gpu_lock_full: false,
            applied_lmc_mhz: None,
            l2_resident_shape: false,
            widen,
            external_vf,
            override_external_vf,
            pci_bus_id,
        }
    }

    /// D12: whether this guard may write an NVML core offset at all.
    fn may_write_offset(&self) -> bool {
        !self.external_vf.blocks_core_offset_writes() || self.override_external_vf
    }

    /// LACT profile to re-apply on restore (an NVML offset replaced its curve).
    fn lact_profile_to_restore(&self) -> Option<String> {
        (self.touched_offset && self.external_vf.blocks_core_offset_writes())
            .then(|| self.external_vf.profile.clone())
            .flatten()
    }

    /// Applies an (lgc cap, core offset) pair in monotone order: see [`actuation_order`].
    /// `lgc = None` resets the cap; `offset = None` leaves the offset as is.
    fn apply_clocks_monotone(&mut self, lgc: Option<u32>, offset: Option<i32>) -> Result<()> {
        if let Some(off) = offset.or(self.applied_offset_mhz.filter(|_| self.touched_offset)) {
            self.boost_guard.check_offset_under(off, lgc, self.widen)?;
        }
        let order = actuation_order(self.applied_offset_mhz, offset);
        if order == ActuationOrder::OffsetThenClock
            && let Some(off) = offset
        {
            self.apply_core_offset_mhz(off)?;
        }
        match lgc {
            Some(c) => self.apply_gpu_clock_mhz(c)?,
            None => self.reset_gpu_clock(),
        }
        if order == ActuationOrder::ClockThenOffset
            && let Some(off) = offset
        {
            self.apply_core_offset_mhz(off)?;
        }
        Ok(())
    }

    fn apply_power_limit_w(&mut self, watts: u32) -> Result<()> {
        ensure!(
            can_safely_apply_power_limit(self.orig_power_limit_mw),
            "refusing to apply power limit {watts}W: unable to query original NVML power limit for safe restoration"
        );
        let mut mw = watts.saturating_mul(1000);
        if let Ok((min_mw, max_mw)) = self.session.get_power_limit_constraints_mw(&self.handle) {
            mw = mw.clamp(min_mw, max_mw);
        }
        self.session
            .set_power_limit_mw(&self.handle, mw)
            .map_err(|rc| anyhow::anyhow!("nvmlDeviceSetPowerManagementLimit({mw} mW) failed (rc={rc}; requires root/CAP_SYS_ADMIN)"))?;
        self.touched_power = true;
        self.publish_restore();
        Ok(())
    }

    fn apply_gpu_clock_mhz(&mut self, max_mhz: u32) -> Result<()> {
        // A cap, or a full lock while this guard holds a memory lock (see `gpu_lock_full`).
        self.write_gpu_lock(max_mhz, self.applied_lmc_mhz.is_some())
    }

    /// Writes the SM clock as a cap (`0..=c`) or a full lock (`c..=c`).
    fn write_gpu_lock(&mut self, max_mhz: u32, full: bool) -> Result<()> {
        let min_mhz = if full { max_mhz } else { 0 };
        self.session
            .set_gpu_locked_clocks(&self.handle, min_mhz, max_mhz)
            .map_err(|rc| anyhow::anyhow!("nvmlDeviceSetGpuLockedClocks({min_mhz}..={max_mhz}) failed (rc={rc}; requires root/CAP_SYS_ADMIN)"))?;
        self.touched_gpu_clock = true;
        self.applied_lgc_mhz = Some(max_mhz);
        self.gpu_lock_full = full;
        self.publish_restore();
        Ok(())
    }

    fn reset_gpu_clock(&mut self) {
        // Never release the clock cap under a widened offset: drop to the base cap first.
        if self.touched_offset
            && self
                .applied_offset_mhz
                .is_some_and(|o| o > MAX_AUTOTUNE_CORE_OFFSET_MHZ)
            && self
                .apply_core_offset_mhz(MAX_AUTOTUNE_CORE_OFFSET_MHZ)
                .is_err()
        {
            warn!(
                "[autotune] warning: could not lower the widened offset before releasing the clock cap; keeping the cap"
            );
            return;
        }
        self.applied_lgc_mhz = None;
        self.gpu_lock_full = false;
        if self.touched_gpu_clock {
            let _ = self.session.reset_gpu_locked_clocks(&self.handle);
            self.touched_gpu_clock = false;
            self.publish_restore();
        }
    }

    /// Locks memory at `mhz`, keeping the current SM clock and offset (xbar probe, sweep). The
    /// switch follows OQ-032 ([`crate::mem_switch::mem_switch_ops`]): offset 0, SM full lock ->
    /// cap, memory, a full SM lock (OQ-027), the offset back last. No-op when memory is already
    /// locked at `mhz` (the guards still run).
    fn apply_mem_clock_mhz(&mut self, mhz: u32) -> Result<()> {
        // The switch ends in a full lock when an SM clock is applied (OQ-027).
        self.check_mem_lock(mhz, self.applied_lgc_mhz.is_some())?;
        if self.applied_lgc_mhz.is_none() {
            warn!(
                "[autotune] warning: locking memory at {mhz} MHz without an SM clock lock; the L2 clock may drop (OQ-027)"
            );
        }
        self.switch_mem(Some(mhz))
    }

    /// Releases this guard's memory lock (same OQ-032 order; the SM clock goes back to a cap).
    fn reset_mem_clock(&mut self) {
        if let Err(e) = self.switch_mem(None) {
            warn!("[autotune] warning: memory clock reset: {e:#}");
        }
    }

    fn switch_mem(&mut self, target: Option<u32>) -> Result<()> {
        let cur = self.clock_state();
        let final_sm = match self.applied_lgc_mhz {
            None => SmLock::Released,
            Some(c) if target.is_some() => SmLock::Full(c),
            Some(c) => SmLock::Cap(c),
        };
        let plan =
            crate::mem_switch::mem_switch_ops(cur, target, final_sm, None, self.offset_writable());
        if plan.ops.is_empty() {
            return Ok(());
        }
        self.warn_mem_switch(cur);
        self.run_mem_switch(cur, &plan.ops)?
            .context("restoring the core offset after the memory clock switch")
    }

    fn write_mem_lock(&mut self, mhz: u32) -> Result<()> {
        self.session
            .set_mem_locked_clocks(&self.handle, mhz, mhz)
            .map_err(|rc| anyhow::anyhow!("nvmlDeviceSetMemoryLockedClocks({mhz}) failed (rc={rc}; requires root/CAP_SYS_ADMIN)"))?;
        self.touched_mem_clock = true;
        self.applied_lmc_mhz = Some(mhz);
        self.publish_restore();
        Ok(())
    }

    fn write_mem_reset(&mut self) -> Result<()> {
        if self.touched_mem_clock {
            self.session
                .reset_mem_locked_clocks(&self.handle)
                .map_err(|rc| {
                    anyhow::anyhow!("nvmlDeviceResetMemoryLockedClocks failed (rc={rc})")
                })?;
        }
        self.touched_mem_clock = false;
        self.applied_lmc_mhz = None;
        self.publish_restore();
        Ok(())
    }

    fn apply_core_offset_mhz(&mut self, offset_mhz: i32) -> Result<()> {
        self.boost_guard
            .check_offset_under(offset_mhz, self.applied_lgc_mhz, self.widen)?;
        // D12: never replace an external (LACT) curve unless overridden.
        crate::lact::check_core_offset_write(
            &self.external_vf,
            self.override_external_vf,
            offset_mhz,
        )
        .map_err(anyhow::Error::msg)?;
        ensure!(
            can_safely_apply_core_offset(self.orig_core_offset_mhz),
            "refusing to apply core offset {offset_mhz:+} MHz: unable to query original NVML core offset for safe restoration"
        );
        self.session
            .set_core_clock_offset_mhz(&self.handle, offset_mhz)
            .map_err(|rc| anyhow::anyhow!("nvmlDeviceSetClockOffsets({offset_mhz} MHz) failed (rc={rc}; requires root/CAP_SYS_ADMIN)"))?;
        self.touched_offset = true;
        self.applied_offset_mhz = Some(offset_mhz);
        self.publish_restore();
        Ok(())
    }

    /// What this guard changed so far, for [`restore_steps`].
    fn restore_snapshot(&self) -> TuneRestore {
        let bit = |on: bool, b: u8| if on { b } else { 0 };
        TuneRestore {
            touched: bit(self.touched_power, TOUCHED_POWER)
                | bit(self.touched_gpu_clock, TOUCHED_GPU_CLOCK)
                | bit(self.touched_mem_clock, TOUCHED_MEM_CLOCK)
                | bit(self.touched_offset, TOUCHED_OFFSET),
            orig_core_offset_mhz: self.orig_core_offset_mhz,
            applied_offset_mhz: self.applied_offset_mhz,
            orig_power_limit_mw: self.orig_power_limit_mw,
            sm: self.clock_state().sm,
            offset_writable: self.offset_writable(),
        }
    }

    /// Tells the hang watchdog what it would have to restore if a GPU call never returns.
    fn publish_restore(&self) {
        let snap = self.restore_snapshot();
        let lact_profile = self.lact_profile_to_restore();
        if let Some(watch) = HANG_WATCH.get() {
            *watch.restore.lock().unwrap() = snap;
            *watch.lact_profile.lock().unwrap() = lact_profile.clone();
        }
        // Crash-recovery journal (SIGKILL / OOM): what `fp8-miner restore-state` undoes.
        crate::restore_journal::record(&crate::restore_journal::RestoreJournal {
            pid: std::process::id(),
            pci_bus_id: self.pci_bus_id.clone(),
            owner: "autotune".into(),
            orig_core_offset_mhz: snap
                .orig_core_offset_mhz
                .filter(|_| snap.touched & TOUCHED_OFFSET != 0),
            reset_gpu_clock: snap.touched & TOUCHED_GPU_CLOCK != 0,
            reset_mem_clock: snap.touched & TOUCHED_MEM_CLOCK != 0,
            gpu_lock_mhz: self.applied_lgc_mhz,
            orig_power_limit_mw: snap
                .orig_power_limit_mw
                .filter(|_| snap.touched & TOUCHED_POWER != 0),
            lact_profile,
            ..Default::default()
        });
    }

    fn restore_all(&mut self) {
        let snapshot = self.restore_snapshot();
        let lact_profile = self.lact_profile_to_restore();
        if self.touched_power && self.orig_power_limit_mw.is_none() {
            warn!(
                "[autotune] WARNING: power limit was modified but original limit was unknown; manual restore may be required!"
            );
        }
        for (step, rc) in run_restore_steps(self.session, &self.handle, &restore_steps(snapshot)) {
            warn!(
                "[autotune] warning: restore step {step:?} {}",
                restore_failure_text(rc)
            );
        }
        self.touched_offset = false;
        self.touched_gpu_clock = false;
        self.touched_mem_clock = false;
        self.touched_power = false;
        self.applied_offset_mhz = self.orig_core_offset_mhz;
        self.applied_lgc_mhz = None;
        self.gpu_lock_full = false;
        self.applied_lmc_mhz = None;
        if let Some(profile) = lact_profile {
            match crate::lact::restore_lact_profile(&profile) {
                Ok(()) => warn!(
                    "[autotune] re-applied LACT profile \"{profile}\" (its curve was replaced under --override-external-vf)"
                ),
                Err(e) => warn!(
                    "[autotune] warning: re-applying LACT profile \"{profile}\" failed ({e}); run `lact cli profile set \"{profile}\"`"
                ),
            }
        }
        self.publish_restore();
        crate::restore_journal::clear(&self.pci_bus_id);
    }
}

impl Drop for ClockGuard<'_> {
    fn drop(&mut self) {
        if self.touched_power
            || self.touched_gpu_clock
            || self.touched_mem_clock
            || self.touched_offset
        {
            info!("[autotune] RAII ClockGuard: restoring stock GPU power limit & clocks...");
            self.restore_all();
        }
    }
}

#[derive(Debug, Clone, Default)]
struct RawSample {
    power_w: Option<f64>,
    temp_c: Option<f64>,
    sm_mhz: Option<u32>,
    mem_mhz: Option<u32>,
    /// NVML clocks-event reason mask of this 5 Hz poll (R2 W0 0d; `None` via nvidia-smi).
    throttle_reasons: Option<u64>,
    /// NVML 20 ms power-buffer samples (W) drained at this poll (`nvmlDeviceGetSamples`).
    buf_powers_w: Vec<f64>,
}

#[derive(Debug, Clone, Default)]
struct ActiveSampleSummary {
    count: usize,
    avg_power_w: f64,
    max_temp_c: f64,
    avg_sm_mhz: f64,
    avg_mem_mhz: f64,
    /// Bitwise OR of every sampled throttle mask (`None` when no sample carried one).
    throttle_mask_or: Option<u64>,
    /// Mean of the NVML 20 ms power buffer over the window (preferred over 5 Hz polls).
    buf_avg_w: Option<f64>,
    /// 5 Hz poll average power (W), kept for reference when `avg_power_w` is `buf_avg_w`.
    poll_avg_w: f64,
    sm_clock_stats: Option<crate::power_metrics::SmClockStats>,
}

fn summarize_samples(samples: &[RawSample]) -> ActiveSampleSummary {
    if samples.is_empty() {
        return ActiveSampleSummary::default();
    }
    let mut p_sum = 0.0;
    let mut p_cnt = 0usize;
    let mut t_max = 0.0f64;
    let mut sm_sum = 0.0;
    let mut sm_cnt = 0usize;
    let mut mem_sum = 0.0;
    let mut mem_cnt = 0usize;
    let mut throttle_mask_or: Option<u64> = None;
    let mut buf: Vec<f64> = Vec::new();
    let mut sm_all: Vec<u32> = Vec::new();
    for s in samples {
        buf.extend(
            s.buf_powers_w
                .iter()
                .copied()
                .filter(|w| w.is_finite() && *w > 0.0),
        );
        if let Some(sm) = s.sm_mhz {
            sm_all.push(sm);
        }
        if let Some(m) = s.throttle_reasons {
            throttle_mask_or = Some(throttle_mask_or.unwrap_or(0) | m);
        }
        if let Some(p) = s.power_w {
            p_sum += p;
            p_cnt += 1;
        }
        if let Some(t) = s.temp_c {
            t_max = t_max.max(t);
        }
        if let Some(sm) = s.sm_mhz {
            sm_sum += f64::from(sm);
            sm_cnt += 1;
        }
        if let Some(m) = s.mem_mhz {
            mem_sum += f64::from(m);
            mem_cnt += 1;
        }
    }
    let poll_avg_w = if p_cnt > 0 { p_sum / p_cnt as f64 } else { 0.0 };
    // R3-08: the 20 ms buffer (never TotalEnergyConsumption / SwPowerCap) when it has enough
    // samples, else the 5 Hz polls.
    let buf_avg_w = (buf.len() >= 10).then(|| buf.iter().sum::<f64>() / buf.len() as f64);
    ActiveSampleSummary {
        count: samples.len(),
        avg_power_w: buf_avg_w.unwrap_or(poll_avg_w),
        buf_avg_w,
        poll_avg_w,
        sm_clock_stats: crate::power_metrics::SmClockStats::from_samples(&sm_all),
        max_temp_c: t_max,
        avg_sm_mhz: if sm_cnt > 0 {
            sm_sum / sm_cnt as f64
        } else {
            0.0
        },
        avg_mem_mhz: if mem_cnt > 0 {
            mem_sum / mem_cnt as f64
        } else {
            0.0
        },
        throttle_mask_or,
    }
}

/// Spawns a 5 Hz (`200 ms`) active telemetry sampler that records samples ONLY while `active` is true.
fn spawn_active_sampler(
    pci_bus_id: String,
    active: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<RawSample>>>,
) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("fp8-autotune-nvml".into())
        .spawn(move || {
            let nvml = NvmlSession::shared();
            let handle = nvml
                .as_ref()
                .and_then(|s| s.device_by_pci_bus_id(&pci_bus_id).ok());

            // 20 ms power-buffer high-water mark; reset on every window start so samples that
            // predate the window are skipped (same scheme as bench_power.rs).
            let mut buf_ts: Option<u64> = None;
            while !stop.load(Ordering::Relaxed) {
                if !active.load(Ordering::Acquire) {
                    buf_ts = None;
                }
                if active.load(Ordering::Acquire) {
                    let sample = if let (Some(s), Some(h)) = (&nvml, &handle) {
                        let d = s.poll_device(h);
                        let mut buf_powers_w = Vec::new();
                        if let Some(batch) = s.power_samples_since(h, buf_ts.unwrap_or(0)) {
                            if buf_ts.is_some() {
                                buf_powers_w.extend(batch.iter().map(|b| b.power_w));
                            }
                            if let Some(hw) = batch.iter().map(|b| b.time_stamp_us).max() {
                                buf_ts = Some(buf_ts.map_or(hw, |cur| cur.max(hw)));
                            }
                        } else if buf_ts.is_none() {
                            buf_ts = Some(0);
                        }
                        RawSample {
                            power_w: d.power_w,
                            temp_c: d.temp_c,
                            sm_mhz: d.sm_clock_mhz,
                            mem_mhz: d.mem_clock_mhz,
                            throttle_reasons: d.throttle_reasons,
                            buf_powers_w,
                        }
                    } else {
                        let smi = poll_nvidia_smi_stats();
                        smi.into_iter()
                            .find(|x| x.pci_bus_id == pci_bus_id)
                            .map(|x| RawSample {
                                power_w: Some(x.power_w),
                                temp_c: Some(x.temp_c),
                                sm_mhz: Some(x.sm_clock_mhz),
                                mem_mhz: Some(x.mem_clock_mhz),
                                throttle_reasons: None,
                                buf_powers_w: Vec::new(),
                            })
                            .unwrap_or_default()
                    };
                    if sample.power_w.is_some() || sample.temp_c.is_some() {
                        samples.lock().unwrap().push(sample);
                    }
                }
                thread::sleep(NVML_SAMPLE_INTERVAL);
            }
        })
        .expect("spawn autotune 5 Hz sampler")
}

#[derive(Debug, Clone, Copy)]
struct ShapeCandidate {
    m: i32,
    n: i32,
    k: i32,
    block_k: i32,
    stages: i32,
    swizzle: i32,
    bps: i32,
}

/// Default-pipeline candidate (`BK=64`, `STAGES=3`, `bps=1`) for autotune sweeps.
const fn shape_candidate(m: i32, n: i32, k: i32, swizzle: i32) -> ShapeCandidate {
    ShapeCandidate {
        m,
        n,
        k,
        block_k: 64,
        stages: 3,
        swizzle,
        bps: 1,
    }
}

/// R5b-08 Tier-S (<= 84% L2 residency) wave-exact serpentine shapes for RTX 5070 Ti (GB203,
/// 48 MiB L2, 70 SMs) and RTX 5060 Ti (GB206, 32 MiB L2, 36 SMs).
const R5B_08_RTX5070TI_CANDIDATES: [(i32, i32, i32, i32); 2] =
    [(1792, 6400, 4096, 10), (2560, 5376, 4096, 14)];
const R5B_08_RTX5060TI_CANDIDATES: [(i32, i32, i32, i32); 2] =
    [(1536, 4608, 3584, 12), (1280, 4608, 3584, 9)];

/// R5b-08: GB206 (RTX 5060 Ti, 32 MiB L2) P3 XBAR SM clock lock ceiling (MHz).
pub const RTX5060TI_P3_SM_CEILING_MHZ: u32 = 2_625;

/// R4-07 / R3 QW8 wave-exact RTX 5090 geometries `(m, n, k, swizzle_group)` for the full sweep
/// only (`--quick`, the TOML defaults and the `sku.rs` swizzle pins are unchanged). `swz = 17`
/// divides `tiles_n` = 85 and 102 and sits next to the perimeter-optimal group width
/// `sqrt(2 * 170) ~ 18.4`; `4352x14080` has `tiles_n` = 110, hence 11.
/// `6144x10880x5120` (12 waves, `2A` = 60 MiB in a 40 MiB pool) is a session ceiling probe only.
const R4_07_RTX5090_CANDIDATES: [(i32, i32, i32, i32); 6] = [
    // Efficiency P3: Tier S, same K as the live Efficiency shape, 11 waves (+22 % per round).
    (4352, 14080, 4096, 11),
    // Max / Balanced TH/s (QW8): Tier A, 10 waves, per-round fixed cost spread over 1.25x MACs.
    (5120, 10880, 5120, 17),
    // Balanced watts: Tier S at K = 5120, 7 waves.
    (3584, 10880, 5120, 17),
    // Largest 4x128-plain-safe round (K = 4608): Tier A, 12 waves.
    (5120, 13056, 4608, 17),
    // Live Max/Balanced and Efficiency shapes at the perimeter-optimal swizzle.
    (4096, 10880, 5120, 17),
    (3840, 13056, 4096, 17),
];

/// Track 1 (post-R2): geometries whose whole working set stays L2-resident. The default
/// shapes are Tier A (`B` persisting, one `A` slot resident, the other spilling to GDDR7);
/// these are the largest wave-exact shapes that classify as Tier S with `B + 2A` (+ pads)
/// inside 87.5 % of L2 (84 of 96 MiB on an RTX 5090), plus the largest all-persisting
/// (`FullAb`) shape. Candidates for the full autotune sweep and the A/B session only: no
/// default changes.
fn l2_resident_shape_candidates(sm_count: i32, l2_cache_bytes: usize) -> Vec<ShapeCandidate> {
    use fp8_protocol::sku::{L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES, L2ResidencyTier, SkuProfile};
    /// Tier S shapes kept per SKU (largest MAC volume first, one per (M, N) grid).
    const TIER_S_KEEP: usize = 4;
    if sm_count <= 0 {
        return Vec::new();
    }
    let swizzle = default_swizzle_for_device(sm_count, l2_cache_bytes);
    // (MACs per round, m, n, k, tier), enumerated over the 256x128 tile grid.
    let mut found: Vec<(u64, i32, i32, i32, L2ResidencyTier)> = Vec::new();
    for tiles_m in 4..=20i32 {
        for tiles_n in 8..200i32 {
            let (m, n) = (256 * tiles_m, 128 * tiles_n);
            // Wave-exact: every SM's persistent CTA gets the same number of tiles.
            if (tiles_m * tiles_n) % sm_count != 0 || n < m {
                continue;
            }
            for &k in &[5120i32, 4608, 4096] {
                let (mu, nu, ku) = (m as usize, n as usize, k as usize);
                let working_set = nu * ku + 2 * mu * ku + L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES;
                if working_set * 8 > l2_cache_bytes * 7 {
                    continue;
                }
                let tier = SkuProfile::classify_l2_residency(mu, nu, ku, l2_cache_bytes);
                if matches!(tier, L2ResidencyTier::FullAb | L2ResidencyTier::TierS) {
                    found.push(((mu * nu * ku) as u64, m, n, k, tier));
                }
            }
        }
    }
    // Largest first; ties broken towards the larger K, then the smaller M (less prep work).
    found.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.3.cmp(&a.3))
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let mut picked: Vec<(i32, i32, i32)> = Vec::new();
    for &(_, m, n, k, tier) in &found {
        if tier == L2ResidencyTier::TierS
            && picked.len() < TIER_S_KEEP
            && !picked.iter().any(|&(pm, pn, _)| (pm, pn) == (m, n))
        {
            picked.push((m, n, k));
        }
    }
    if let Some(&(_, m, n, k, _)) = found.iter().find(|c| c.4 == L2ResidencyTier::FullAb) {
        picked.push((m, n, k));
    }
    picked
        .into_iter()
        .map(|(m, n, k)| shape_candidate(m, n, k, swizzle))
        .collect()
}

fn build_shape_candidates(
    sm_count: i32,
    l2_cache_bytes: usize,
    quick: bool,
    efficiency_only: bool,
) -> Vec<ShapeCandidate> {
    let mut shapes = build_base_shape_candidates(sm_count, l2_cache_bytes, quick, efficiency_only);
    if !quick && !efficiency_only {
        for cand in l2_resident_shape_candidates(sm_count, l2_cache_bytes) {
            if !shapes
                .iter()
                .any(|s| (s.m, s.n, s.k) == (cand.m, cand.n, cand.k))
            {
                shapes.push(cand);
            }
        }
        // After the L2-resident merge (which dedupes on (m, n, k)), so the swz=17 variants of
        // the live shapes are added next to, not instead of, the existing entries.
        const MIB: usize = 1024 * 1024;
        if sm_count >= 128 || l2_cache_bytes >= 80 * MIB {
            for &(m, n, k, swz) in &R4_07_RTX5090_CANDIDATES {
                if !shapes
                    .iter()
                    .any(|s| (s.m, s.n, s.k, s.swizzle) == (m, n, k, swz))
                {
                    shapes.push(shape_candidate(m, n, k, swz));
                }
            }
        } else if sm_count == 70 && (44 * MIB..=56 * MIB).contains(&l2_cache_bytes) {
            for &(m, n, k, swz) in &R5B_08_RTX5070TI_CANDIDATES {
                if !shapes
                    .iter()
                    .any(|s| (s.m, s.n, s.k, s.swizzle) == (m, n, k, swz))
                {
                    shapes.push(shape_candidate(m, n, k, swz));
                }
            }
        } else if sm_count == 36 && l2_cache_bytes <= 36 * MIB {
            for &(m, n, k, swz) in &R5B_08_RTX5060TI_CANDIDATES {
                if !shapes
                    .iter()
                    .any(|s| (s.m, s.n, s.k, s.swizzle) == (m, n, k, swz))
                {
                    shapes.push(shape_candidate(m, n, k, swz));
                }
            }
        }
    }
    shapes
}

fn build_base_shape_candidates(
    sm_count: i32,
    l2_cache_bytes: usize,
    quick: bool,
    efficiency_only: bool,
) -> Vec<ShapeCandidate> {
    const MIB: usize = 1024 * 1024;
    let (em, en, ek) = efficiency_geometry_for_device(sm_count, l2_cache_bytes);
    let eswz = default_swizzle_for_device(sm_count, l2_cache_bytes);
    if efficiency_only {
        return vec![ShapeCandidate {
            m: em,
            n: en,
            k: ek,
            block_k: 64,
            stages: 3,
            swizzle: eswz,
            bps: 1,
        }];
    }
    if sm_count >= 128 || l2_cache_bytes >= 80 * MIB {
        // RTX 5090 (170 SMs, 96 MiB L2, 60 MiB persisting L2 cap)
        if quick {
            vec![
                ShapeCandidate {
                    m: 4096,
                    n: 10880,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 5,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 4352,
                    n: 10240,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 8,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 3840,
                    n: 13056,
                    k: 4096,
                    block_k: 64,
                    stages: 3,
                    swizzle: 6,
                    bps: 1,
                },
            ]
        } else {
            vec![
                ShapeCandidate {
                    m: 4096,
                    n: 10880,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 5,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 4352,
                    n: 10240,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 8,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2560,
                    n: 13056,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 6,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 3840,
                    n: 13056,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 6,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 4096,
                    n: 10880,
                    k: 4096,
                    block_k: 64,
                    stages: 3,
                    swizzle: 5,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 3584,
                    n: 10880,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 5,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 4352,
                    n: 10240,
                    k: 6144,
                    block_k: 64,
                    stages: 3,
                    swizzle: 8,
                    bps: 1,
                },
                // R2 W1-c4 (T2-D) candidates only; TOML defaults and sku.rs swizzle pins unchanged.
                shape_candidate(4352, 10240, 5120, 5),
                shape_candidate(4352, 10240, 5120, 10),
                shape_candidate(4352, 10240, 5120, 20),
                shape_candidate(3840, 13056, 4608, 5),
                // swizzle 17 stays out of every other SKU's list (Commit 3.4 retired it there;
                // efficiency_geometry_fits_within_l2_budget_for_all_skus pins that). The R4-07
                // geometries (R4_07_RTX5090_CANDIDATES, appended in build_shape_candidates) are
                // the only swz=17 entries.
            ]
        }
    } else if sm_count >= 76 || l2_cache_bytes >= 60 * MIB {
        // RTX 5080 (84 SMs, 64 MiB L2, 40 MiB persisting L2 cap)
        if quick {
            vec![
                ShapeCandidate {
                    m: 3072,
                    n: 7168,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2304,
                    n: 7168,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2048,
                    n: 8064,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 9,
                    bps: 1,
                },
                // Task 1D: wave-exact Tier-S K=4096 candidate (82.2 % of L2).
                shape_candidate(3072, 7168, 4096, 7),
            ]
        } else {
            vec![
                ShapeCandidate {
                    m: 3072,
                    n: 7168,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2304,
                    n: 7168,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2048,
                    n: 8064,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 9,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 3072,
                    n: 7168,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 3072,
                    n: 6272,
                    k: 6144,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                // R2 W1-c4 (T2-D) candidate only.
                shape_candidate(3072, 6272, 5120, 7),
                // Task 1D: wave-exact Tier-S K=4096 candidate (82.2 % of L2).
                shape_candidate(3072, 7168, 4096, 7),
            ]
        }
    } else if sm_count >= 56 {
        // RTX 5070 Ti (70 SMs, 48 MiB L2, 30 MiB persisting L2 cap)
        if quick {
            vec![
                ShapeCandidate {
                    m: 2560,
                    n: 5376,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 1792,
                    n: 6400,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 10,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 1792,
                    n: 5120,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 10,
                    bps: 1,
                },
                // Task 1D: wave-exact Tier-S K=4096 candidates (82.6 % and 86.7 % of L2).
                shape_candidate(1792, 6400, 4096, 10),
                shape_candidate(2560, 5376, 4096, 7),
            ]
        } else {
            vec![
                ShapeCandidate {
                    m: 2560,
                    n: 5376,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 1792,
                    n: 6400,
                    k: 4608,
                    block_k: 64,
                    stages: 3,
                    swizzle: 10,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 1792,
                    n: 5120,
                    k: 5120,
                    block_k: 64,
                    stages: 3,
                    swizzle: 10,
                    bps: 1,
                },
                ShapeCandidate {
                    m: 2560,
                    n: 4480,
                    k: 6144,
                    block_k: 64,
                    stages: 3,
                    swizzle: 7,
                    bps: 1,
                },
                // Task 1D: wave-exact Tier-S K=4096 candidates (82.6 % and 86.7 % of L2).
                shape_candidate(1792, 6400, 4096, 10),
                shape_candidate(2560, 5376, 4096, 7),
            ]
        }
    } else if sm_count >= 40 {
        // RTX 5070 (48 SMs, 48 MiB L2, 30 MiB persisting L2 cap)
        vec![
            ShapeCandidate {
                m: 2048,
                n: 5376,
                k: 5120,
                block_k: 64,
                stages: 3,
                swizzle: 6,
                bps: 1,
            },
            ShapeCandidate {
                m: 1536,
                n: 6144,
                k: 4608,
                block_k: 64,
                stages: 3,
                swizzle: 8,
                bps: 1,
            },
            ShapeCandidate {
                m: 1536,
                n: 6144,
                k: 5120,
                block_k: 64,
                stages: 3,
                swizzle: 8,
                bps: 1,
            },
            ShapeCandidate {
                m: 2048,
                n: 4608,
                k: 6144,
                block_k: 64,
                stages: 3,
                swizzle: 6,
                bps: 1,
            },
            // R2 W1-c4 (T2-D) Efficiency candidate only.
            shape_candidate(2048, 6144, 4608, 6),
            // Task 1D: wave-exact Tier-S K=4096 candidate (84.6 % of L2).
            shape_candidate(2048, 6144, 4096, 6),
        ]
    } else {
        // RTX 5060 Ti 8 GB / 16 GB (36 SMs, 32 MiB L2, 20 MiB persisting L2 cap)
        vec![
            ShapeCandidate {
                m: 1536,
                n: 3840,
                k: 5120,
                block_k: 64,
                stages: 3,
                swizzle: 6,
                bps: 1,
            },
            ShapeCandidate {
                m: 1536,
                n: 4608,
                k: 4096,
                block_k: 64,
                stages: 3,
                swizzle: 6,
                bps: 1,
            },
            ShapeCandidate {
                m: 2304,
                n: 4096,
                k: 4608,
                block_k: 64,
                stages: 3,
                swizzle: 4,
                bps: 1,
            },
            ShapeCandidate {
                m: 1536,
                n: 3072,
                k: 6144,
                block_k: 64,
                stages: 3,
                swizzle: 6,
                bps: 1,
            },
            // Task 1D: wave-exact Tier-S candidates (84.0 % and 86.3 % of L2).
            shape_candidate(1536, 4608, 3584, 6),
            shape_candidate(1536, 3840, 4096, 6),
        ]
    }
}

fn synthetic_bench_headers() -> (BlockHeader, IncompleteBlockHeader) {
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
    (parent, proposed)
}

fn verify_live_pipeline_hit(
    pipe: &mut GpuPipeline,
    cfg: &Fp8PipelineConfig,
    parent: &BlockHeader,
    proposed: &IncompleteBlockHeader,
) -> Result<()> {
    let verify_nbits = 0x1e00_0200u32;
    let mut prop_v = *proposed;
    prop_v.nbits = verify_nbits;
    watched_update_job(
        pipe,
        2,
        &prop_v,
        parent,
        0xA070_701E_0001,
        verify_nbits,
        false,
    )?;
    watched_run_rounds(pipe, 5000, 16, true)?;
    let openings = watched_pipe_call(pipe, HANG_AUX_EXPECTED, "hit extraction", |p| {
        let (hits, _ovf) = p.poll_hits(64)?;
        ensure!(
            !hits.is_empty(),
            "autotune bit-exactness gate found no winning tile in 16 rounds"
        );
        p.extract_opening_for_hit(&hits[0])
    })?;
    let hash_id = HashId::from_chunk_len(cfg.chunk_len as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid chunk_len {}", cfg.chunk_len))?;
    let proof = build_dense_plain_proof_v4(
        *parent,
        vec![],
        cfg.m as u32,
        cfg.n as u32,
        cfg.k as u32,
        cfg.lottery_h as u32,
        cfg.lottery_w as u32,
        hash_id,
        openings.a_values,
        openings.a_scales,
        openings.b_values,
        openings.b_scales,
    );
    verify_plain_proof_v4(&prop_v, &proof, Some(verify_nbits))
        .context("live verify_plain_proof_v4 failed under candidate clock/geometry")?;
    Ok(())
}

fn run_thermal_soak(
    pipe: &mut GpuPipeline,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    nvml: &Option<Arc<NvmlSession>>,
    nvml_handle: &Option<NvmlGpuHandle>,
    soak_secs: f64,
    stop: &AtomicBool,
    json: bool,
) -> Result<()> {
    if soak_secs <= 0.0 || stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    if !json {
        println!(
            "  [autotune] Pre-sweep thermal soak (up to {soak_secs:.0}s, early exit if dT/dt < 0.5 C / 10s)..."
        );
    }
    watched_update_job(
        pipe,
        1,
        proposed,
        parent,
        0xA070_701E_0001,
        0x0300_0001,
        true,
    )?;
    let target = Duration::from_secs_f64(soak_secs);
    let t0 = Instant::now();
    let mut nonce = 1u64;
    let mut temp_history: Vec<(Instant, f64)> = Vec::new();
    let mut last_poll = Instant::now() - Duration::from_secs(2);
    while t0.elapsed() < target && !stop.load(Ordering::Relaxed) {
        let ex = watched_run_rounds(pipe, nonce, AUTOTUNE_BURST_ROUNDS * 2, false)?;
        nonce = nonce.wrapping_add(u64::from(ex));
        let now = Instant::now();
        if now.saturating_duration_since(last_poll) >= Duration::from_secs(1) {
            last_poll = now;
            if let (Some(s), Some(h)) = (nvml, nvml_handle)
                && let Some(tc) = s.poll_device_fast(h).temp_c
            {
                temp_history.push((now, tc));
                if t0.elapsed() >= Duration::from_secs(10)
                    && let Some((_, old_tc)) = temp_history.iter().rev().find(|(ts, _)| {
                        now.saturating_duration_since(*ts) >= Duration::from_secs(10)
                    })
                    && (tc - *old_tc) < 0.5
                {
                    if !json {
                        println!(
                            "  [autotune] Thermal equilibrium reached at {:.1}s (T={tc:.1}C, dT/10s={:+.2}C)",
                            t0.elapsed().as_secs_f64(),
                            tc - *old_tc
                        );
                    }
                    break;
                }
            }
        }
    }
    Ok(())
}

/// Runs a continuous 2-deep double-buffered burst loop across warmup and measurement windows
/// with zero GPU drains between bursts or across the warmup -> measurement transition (B6-M5).
///
/// The measurement timer and `on_measure_start` begin immediately after the last warmup burst
/// completes, while the first measured burst is already in flight on the GPU. At window end,
/// `on_measure_end` fires before collecting the trailing speculative burst so the NVML sampler
/// and `elapsed_s` only observe continuous 100%-loaded GPU execution.
#[allow(clippy::too_many_arguments)]
fn run_two_deep_burst_window<C, T, FSub, FCol, FDrain, FStart, FEnd>(
    ctx: &mut C,
    burst_rounds: u32,
    warmup_secs: f64,
    sample_secs: f64,
    start_nonce: u64,
    stop: &AtomicBool,
    mut submit: FSub,
    mut collect: FCol,
    mut drain: FDrain,
    mut on_measure_start: FStart,
    mut on_measure_end: FEnd,
) -> Result<(u32, f64)>
where
    FSub: FnMut(&mut C, u64, u32) -> Result<T>,
    FCol: FnMut(&mut C, T, u32) -> Result<u32>,
    FDrain: FnMut(&mut C),
    FStart: FnMut(),
    FEnd: FnMut(),
{
    if stop.load(Ordering::Relaxed) {
        return Ok((0, 0.0));
    }
    let mut nonce = start_nonce;
    let mut in_flight: Option<T> = Some(submit(ctx, nonce, burst_rounds)?);
    nonce = nonce.wrapping_add(u64::from(burst_rounds));

    if warmup_secs > 0.0 {
        let warmup_target = Duration::from_secs_f64(warmup_secs);
        let t_warm = Instant::now();
        while t_warm.elapsed() < warmup_target && !stop.load(Ordering::Relaxed) {
            let next = match submit(ctx, nonce, burst_rounds) {
                Ok(t) => t,
                Err(e) => {
                    drain(ctx);
                    return Err(e);
                }
            };
            nonce = nonce.wrapping_add(u64::from(burst_rounds));
            let active = in_flight.take().unwrap();
            if let Err(e) = collect(ctx, active, burst_rounds) {
                drain(ctx);
                return Err(e);
            }
            in_flight = Some(next);
        }
    }

    if stop.load(Ordering::Relaxed) {
        if let Some(active) = in_flight.take() {
            let _ = collect(ctx, active, burst_rounds);
        }
        return Ok((0, 0.0));
    }

    on_measure_start();
    let sample_target = Duration::from_secs_f64(sample_secs);
    let t_meas = Instant::now();
    let mut total_rounds = 0u32;
    while t_meas.elapsed() < sample_target && !stop.load(Ordering::Relaxed) {
        let next = match submit(ctx, nonce, burst_rounds) {
            Ok(t) => t,
            Err(e) => {
                on_measure_end();
                drain(ctx);
                return Err(e);
            }
        };
        nonce = nonce.wrapping_add(u64::from(burst_rounds));
        let active = in_flight.take().unwrap();
        let ex = match collect(ctx, active, burst_rounds) {
            Ok(ex) => ex,
            Err(e) => {
                on_measure_end();
                drain(ctx);
                return Err(e);
            }
        };
        total_rounds = total_rounds.saturating_add(ex);
        in_flight = Some(next);
    }
    let elapsed_s = t_meas.elapsed().as_secs_f64();
    on_measure_end();

    // Drain the one trailing speculative burst outside the timed & sampled window.
    if let Some(active) = in_flight.take()
        && let Err(e) = collect(ctx, active, burst_rounds)
    {
        drain(ctx);
        return Err(e);
    }
    Ok((total_rounds, elapsed_s))
}

#[allow(clippy::too_many_arguments)]
fn measure_active_window(
    pipe: &mut GpuPipeline,
    shape: ShapeCandidate,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    sample_buf: &Arc<Mutex<Vec<RawSample>>>,
    sampling_active: &Arc<AtomicBool>,
    warmup_secs: f64,
    sample_secs: f64,
    start_nonce: u64,
    stop: &AtomicBool,
) -> Result<(u32, f64, f64, ActiveSampleSummary)> {
    watched_update_job(
        pipe,
        1,
        proposed,
        parent,
        0xA070_701E_0001,
        0x0300_0001,
        true,
    )?;
    let (total_rounds, elapsed_s) = run_two_deep_burst_window(
        pipe,
        AUTOTUNE_BURST_ROUNDS,
        warmup_secs,
        sample_secs,
        start_nonce,
        stop,
        |p, nonce, rounds| watched_submit_burst(p, nonce, rounds, false),
        |p, ticket, rounds| watched_collect_burst(p, ticket, rounds),
        |p| {
            let _ = p.drain();
        },
        || {
            sample_buf.lock().unwrap().clear();
            sampling_active.store(true, Ordering::Release);
        },
        || {
            sampling_active.store(false, Ordering::Release);
        },
    )?;
    let snap_samples = sample_buf.lock().unwrap().clone();
    let summary = summarize_samples(&snap_samples);
    let ops_per_round = 2.0 * (shape.m as f64) * (shape.n as f64) * (shape.k as f64);
    let eff_tf = if elapsed_s > 0.0 && total_rounds > 0 {
        (ops_per_round * total_rounds as f64) / elapsed_s / 1e12
    } else {
        0.0
    };
    Ok((total_rounds, elapsed_s, eff_tf, summary))
}

/// One XBAR probe: SM clock cap `sm`, memory clock `mem` (`None` = P1, unlocked), offset 0
/// unless an external curve owns the offset (D12: then the offset is left untouched).
#[allow(clippy::too_many_arguments)]
fn xbar_probe(
    pipe: &mut GpuPipeline,
    clock_guard: &mut ClockGuard<'_>,
    shape: ShapeCandidate,
    sm: u32,
    mem: Option<u32>,
    probe: (f64, f64, u64),
    headers: (&IncompleteBlockHeader, &BlockHeader),
    sampling: (&Arc<Mutex<Vec<RawSample>>>, &Arc<AtomicBool>),
    stop: &AtomicBool,
) -> Result<(f64, ActiveSampleSummary)> {
    let (warmup, sample, nonce) = probe;
    let off0 = (can_safely_apply_core_offset(clock_guard.orig_core_offset_mhz)
        && clock_guard.may_write_offset())
    .then_some(0);
    clock_guard.apply_clocks_monotone(Some(sm), off0)?;
    // R5b-06 (OQ-032): 200 ms quiesce before GDDR7 P-state switch, >= 500 ms post-switch settle.
    thread::sleep(Duration::from_millis(200));
    match mem {
        Some(m) => clock_guard.apply_mem_clock_mhz(m)?,
        None => clock_guard.reset_mem_clock(),
    }
    thread::sleep(Duration::from_millis(500));
    let (_, _, tf, sum) = measure_active_window(
        pipe, shape, headers.0, headers.1, sampling.0, sampling.1, warmup, sample, nonce, stop,
    )?;
    Ok((tf, sum))
}

/// P3-vs-P1 iso-throughput knee (R3-07 §5, R4-07 §5) on the SKU's Tier-S Efficiency geometry:
/// two P1 anchors (bracket low and high) give the local P1 power slope, and P3 is accepted at
/// an SM clock only when it beats P1 at equal TH/s by [`XBAR_ISO_MARGIN_W`] and loses at most
/// [`XBAR_HARD_MAX_LOSS_PCT`] (and `max_loss_pct`). The knee is the highest accepted clock.
#[allow(clippy::too_many_arguments)]
fn run_xbar_crossover_bisection(
    pipe: &mut GpuPipeline,
    shape: ShapeCandidate,
    sm_count: i32,
    l2_cache_bytes: usize,
    pair: MemPstatePair,
    max_loss_pct: f64,
    warmup_secs: f64,
    sample_secs: f64,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    sample_buf: &Arc<Mutex<Vec<RawSample>>>,
    sampling_active: &Arc<AtomicBool>,
    clock_guard: &mut ClockGuard<'_>,
    stop: &AtomicBool,
    json: bool,
) -> Result<XbarOutcome> {
    let Some(p3_mem_mhz) = pair.p3_mem_mhz else {
        return Ok(XbarOutcome::NoP3Clock);
    };
    let (em, en, ek) = efficiency_geometry_for_device(sm_count, l2_cache_bytes);
    if (shape.m, shape.n, shape.k) != (em, en, ek) {
        warn!(
            "[autotune][xbar-crossover] skipped: {}x{}x{} is not the Tier-S Efficiency geometry {em}x{en}x{ek} (a DRAM-spilling shape confounds the XBAR knee)",
            shape.m, shape.n, shape.k
        );
        return Ok(XbarOutcome::NoP3Clock);
    }
    let loss_budget = max_loss_pct.min(XBAR_HARD_MAX_LOSS_PCT);
    let (mut lo, mut hi) = xbar_bracket_for_sku(sm_count, l2_cache_bytes);
    if !json {
        println!(
            "  [xbar-crossover] Iso-throughput knee: P3 ({p3_mem_mhz} MHz) vs. P1 (unlocked, max={} MHz) over SM [{lo}..={hi}] MHz (margin {XBAR_ISO_MARGIN_W:.1} W, loss <= {loss_budget:.1}%)",
            pair.max_mem_mhz
        );
    }
    let probe_warmup = warmup_secs.min(1.5);
    let probe_sample = sample_secs.min(3.0);
    let headers = (proposed, parent);
    let sampling = (sample_buf, sampling_active);
    // Two P1 anchors give the card's local P1 power slope (W per Pearl TH/s).
    let (lo_tf, lo_sum) = xbar_probe(
        pipe,
        clock_guard,
        shape,
        lo,
        None,
        (probe_warmup, probe_sample, 1),
        headers,
        sampling,
        stop,
    )?;
    let (hi_tf, hi_sum) = xbar_probe(
        pipe,
        clock_guard,
        shape,
        hi,
        None,
        (probe_warmup, probe_sample, 2),
        headers,
        sampling,
        stop,
    )?;
    let slope = p1_power_slope_w_per_ths(
        (lo_tf * 0.5, lo_sum.avg_power_w),
        (hi_tf * 0.5, hi_sum.avg_power_w),
    );
    if !json {
        println!(
            "  [xbar-crossover] P1 anchors: {lo} MHz {:.2} TH/s {:.1} W | {hi} MHz {:.2} TH/s {:.1} W -> slope {slope:.2} W/(TH/s)",
            lo_tf * 0.5,
            lo_sum.avg_power_w,
            hi_tf * 0.5,
            hi_sum.avg_power_w
        );
    }
    let mut samples = Vec::new();
    let mut measured_loss_at_knee = 0.0f64;
    let mut iter = 0u64;

    while hi.saturating_sub(lo) > 30 && !stop.load(Ordering::Relaxed) {
        let mid = snap_15mhz((lo + hi) / 2);
        if mid <= lo || mid >= hi {
            break;
        }
        iter += 1;
        // Interleaved probes at SM = mid: A = P1, B = P3.
        let (p1_tf, p1_sum) = xbar_probe(
            pipe,
            clock_guard,
            shape,
            mid,
            None,
            (probe_warmup, probe_sample, iter * 10_000 + 1),
            headers,
            sampling,
            stop,
        )?;
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let (p3_tf, p3_sum) = xbar_probe(
            pipe,
            clock_guard,
            shape,
            mid,
            Some(p3_mem_mhz),
            (probe_warmup, probe_sample, iter * 10_000 + 5001),
            headers,
            sampling,
            stop,
        )?;
        let loss_pct = compute_xbar_loss_pct(p1_tf, p1_sum.avg_sm_mhz, p3_tf, p3_sum.avg_sm_mhz)
            .unwrap_or(100.0);
        let accepted = xbar_p3_accepted(
            (p1_tf * 0.5, p1_sum.avg_power_w),
            (p3_tf * 0.5, p3_sum.avg_power_w),
            slope,
            loss_pct,
            loss_budget,
        );
        if !json {
            println!(
                "  [xbar-crossover] SM={mid} MHz | P1: {:.2} TH/s ({:.1}W) | P3({p3_mem_mhz}): {:.2} TH/s ({:.1}W) | delta_XBAR={loss_pct:+.2}% | iso-TH/s P1 {:.1}W -> P3 {}",
                p1_tf * 0.5,
                p1_sum.avg_power_w,
                p3_tf * 0.5,
                p3_sum.avg_power_w,
                p1_sum.avg_power_w - slope * (p1_tf - p3_tf) * 0.5,
                if accepted { "wins" } else { "loses" }
            );
        }
        samples.push(PairedXbarSample {
            sm_clock_mhz: mid,
            p1_tflops: p1_tf,
            p1_watts: p1_sum.avg_power_w,
            p3_tflops: p3_tf,
            p3_watts: p3_sum.avg_power_w,
            loss_pct,
            accepted,
        });
        if accepted {
            lo = mid;
            measured_loss_at_knee = loss_pct;
        } else {
            hi = mid;
        }
    }

    let knee_valid = xbar_knee_valid(&samples, loss_budget);
    if !knee_valid {
        // Not a measurement: the caller drops the P3 arm and writes no [xbar] section instead
        // of reporting bracket.lo as a found knee.
        return Ok(XbarOutcome::Saturated {
            probes: samples.len(),
            bracket_floor_mhz: lo,
        });
    } else if !json {
        println!(
            "  [xbar-crossover] Iso-throughput knee at SM={lo} MHz (delta_XBAR={measured_loss_at_knee:+.2}%); P3 is never armed above it or uncapped"
        );
    }
    Ok(XbarOutcome::Knee(XbarCrossoverResult {
        p3_mem_clock_mhz: p3_mem_mhz,
        max_mem_clock_mhz: pair.max_mem_mhz,
        knee_sm_clock_mhz: lo,
        max_loss_pct: loss_budget,
        measured_loss_pct_at_knee: measured_loss_at_knee,
        samples,
        knee_valid,
    }))
}

/// Layer B DMR on the live arena, `calls` back-to-back 2+2-round runs (16+16 for 8 calls); the
/// first call's extracted hits are CPU-verified. Errors on any DMR mismatch or verify failure.
fn run_widened_layer_b_dmr(
    pipe: &mut GpuPipeline,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    calls: u32,
) -> Result<()> {
    for i in 0..calls {
        let nonce = crate::canary::CANARY_B_DEFAULT_NONCE.wrapping_add(u64::from(i));
        let (_, proofs) = watched_pipe_call(pipe, HANG_AUX_EXPECTED, "Layer B DMR", |p| {
            crate::canary::run_canary_layer_b_extract(p, proposed, parent, &[], nonce)
        })?;
        if i == 0 {
            for proof in &proofs {
                proof.verify()?;
            }
        }
    }
    Ok(())
}

/// Widened-band qualification soak: back-to-back Layer B DMR until [`WIDENED_SOAK_MIN_MACS`]
/// checked MACs (4.0e16; the research draft's 4.0e13 is a typo), Layer A (16 iters, 340 CTAs)
/// every 30 s, CPU-verified hits along the way and a live `verify_plain_proof_v4` at the end.
/// Returns the checked MACs; any fault, a stop or the time cap is an error.
fn run_widened_qualification_soak(
    pipe: &mut GpuPipeline,
    shape: ShapeCandidate,
    proposed: &IncompleteBlockHeader,
    parent: &BlockHeader,
    stop: &AtomicBool,
    json: bool,
) -> Result<f64> {
    watched_update_job(
        pipe,
        1,
        proposed,
        parent,
        0xA070_701E_0001,
        0x0300_0001,
        true,
    )?;
    let per_call = layer_b_soak_macs_per_call(shape.m, shape.n, shape.k);
    let t0 = Instant::now();
    let mut last_a = t0;
    let mut macs = 0.0f64;
    let mut calls = 0u64;
    while !widened_soak_complete(macs) {
        ensure!(!stop.load(Ordering::Relaxed), "qualification soak stopped");
        ensure!(
            t0.elapsed().as_secs_f64() < WIDENED_SOAK_MAX_SECS,
            "qualification soak reached only {macs:.2e} of {WIDENED_SOAK_MIN_MACS:.1e} MACs in {WIDENED_SOAK_MAX_SECS:.0} s"
        );
        let nonce = crate::canary::CANARY_B_DEFAULT_NONCE.wrapping_add(calls);
        let (_, proofs) = watched_pipe_call(pipe, HANG_AUX_EXPECTED, "Layer B DMR soak", |p| {
            crate::canary::run_canary_layer_b_extract(p, proposed, parent, &[], nonce)
        })?;
        if calls.is_multiple_of(1024) {
            for proof in &proofs {
                proof.verify()?;
            }
        }
        calls += 1;
        macs += per_call;
        if last_a.elapsed().as_secs_f64() >= WIDENED_SOAK_LAYER_A_EVERY_SECS {
            last_a = Instant::now();
            watched_canary_layer_a(pipe, WIDENED_SOAK_LAYER_A_ITERS)?;
        }
    }
    watched_canary_layer_a(pipe, WIDENED_SOAK_LAYER_A_ITERS)?;
    if !json {
        println!(
            "  [vf-frontier][SOAK] {calls} Layer B DMR runs ({macs:.2e} MACs) + Layer A every {WIDENED_SOAK_LAYER_A_EVERY_SECS:.0} s: PASS in {:.0} s",
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(macs)
}

pub fn run_autotune(cfg: AutotuneConfig) -> Result<Vec<AutotuneResult>> {
    ensure!(cfg.warmup_secs >= 0.0, "--warmup-secs must be >= 0");
    ensure!(cfg.sample_secs >= 0.5, "--sample-secs must be >= 0.5");
    ensure!(
        cfg.thermal_soak_secs >= 0.0,
        "--thermal-soak-secs must be >= 0"
    );
    ensure!(
        cfg.xbar_max_loss_pct.is_finite()
            && cfg.xbar_max_loss_pct > 0.0
            && cfg.xbar_max_loss_pct < 50.0,
        "--xbar-max-loss-pct must be in (0, 50)"
    );

    let stop = Arc::new(AtomicBool::new(false));
    let stop_sig = Arc::clone(&stop);
    let _ = ctrlc::set_handler(move || {
        stop_sig.store(true, Ordering::SeqCst);
        warn!("\n[autotune] Signal received — stopping sweep cleanly and restoring clocks...");
    });

    let info = get_device_info(cfg.device_idx)?;
    ensure!(
        info.cc_major >= 12,
        "GPU [{}] {} (cc={}.{}) requires sm_120+",
        cfg.device_idx,
        info.name,
        info.cc_major,
        info.cc_minor
    );
    let canonical_pci = normalize_pci_bus_id(&info.pci_bus_id);
    let sku = resolve_sku_for_device(&info, cfg.config_path.as_ref())?;
    let (lh, lw) = cfg
        .tile_override
        .unwrap_or((sku.lottery_h as i32, sku.lottery_w as i32));

    let nvml = NvmlSession::shared();
    let nvml_handle = nvml
        .as_ref()
        .and_then(|s| s.device_by_pci_bus_id(&canonical_pci).ok());

    let display_active = match (&nvml, &nvml_handle) {
        (Some(s), Some(h)) => s.poll_device(h).display_active,
        _ => None,
    };
    let nvml_max_offset = match (&nvml, &nvml_handle) {
        (Some(s), Some(h)) => s.get_core_clock_offset_range_mhz(h).map(|(_, hi)| hi),
        _ => None,
    };
    let mem_pstate_pair = match (&nvml, &nvml_handle) {
        (Some(s), Some(h)) => s.discover_mem_pstate_pair(h, display_active),
        _ => None,
    };
    // Crash recovery: undo what a killed earlier run left on this GPU, then read LACT (D12).
    let _ = crate::restore_journal::replay_stale(Some(&canonical_pci));
    let external_vf = crate::lact::detect_external_vf(&canonical_pci);
    if external_vf.blocks_core_offset_writes() || external_vf.mem_offset_active {
        warn!(
            "[autotune] external V/f: {}{}",
            external_vf.describe(),
            if cfg.override_external_vf {
                " (--override-external-vf: NVML writes replace it; LACT's profile is re-applied on exit)"
            } else {
                ""
            }
        );
    }
    ensure!(
        !cfg.widen || cfg.vf_frontier,
        "--widen extends the V/f frontier; it requires --vf-frontier (and --apply-clocks)"
    );

    let has_clock_flags = !cfg.power_limits_w.is_empty()
        || !cfg.core_clocks_mhz.is_empty()
        || !cfg.core_offsets_mhz.is_empty()
        || !cfg.mem_clocks_mhz.is_empty()
        || cfg.vf_frontier
        || cfg.xbar_crossover;

    if (cfg.vf_frontier || cfg.xbar_crossover) && !cfg.apply_clocks {
        bail!("--vf-frontier / --xbar-crossover requires --apply-clocks (RAII-guarded NVML sweep)");
    }

    if has_clock_flags && !cfg.apply_clocks {
        info!(
            "[autotune] Note: clock/power sweep flags ignored without explicit --apply-clocks (safe no-op)."
        );
    }

    // Fail-closed display-active guard against DP 2.1 UHBR20 flicker + P5 810 MHz ban.
    let discovered_p3_mem_mhz = mem_pstate_pair.and_then(|p| p.p3_mem_mhz);
    let mut effective_mem_clocks: Vec<Option<u32>> = if cfg.apply_clocks
        && !cfg.mem_clocks_mhz.is_empty()
    {
        if is_mem_clock_lock_allowed(display_active) {
            let mut filtered = Vec::new();
            for &m in &cfg.mem_clocks_mhz {
                if m < crate::config::AUTOTUNE_MIN_MEM_LOCK_L2_RESIDENT_MHZ {
                    warn!(
                        "[autotune] SAFETY GUARD: skipping --mem-clocks-mhz {m} MHz (< 810 MHz is out of autotune's scope)"
                    );
                } else {
                    if m < crate::config::AUTOTUNE_MIN_MEM_LOCK_MHZ {
                        warn!(
                            "[autotune] --mem-clocks-mhz {m} MHz runs only on L2-resident shapes under a full SM lock (--core-clocks-mhz); other arms skip it"
                        );
                    }
                    filtered.push(Some(m));
                }
            }
            if filtered.is_empty() {
                vec![None]
            } else {
                filtered
            }
        } else {
            warn!(
                "[autotune] SAFETY GUARD: GPU [{}] (pci={canonical_pci}) reports display_active={display_active:?} — REFUSING -lmc memory clock lock to prevent DP 2.1 UHBR20 display flicker!",
                cfg.device_idx
            );
            vec![None]
        }
    } else if cfg.vf_frontier {
        if let Some(p3) = discovered_p3_mem_mhz {
            if !cfg.json {
                info!(
                    "[autotune] V/f frontier discovered safe P3 memory clock: {p3} MHz (display_active=Some(false))"
                );
            }
            if cfg.xbar_crossover {
                // Chain V/f frontier on BOTH P1 (unlocked) and P3 so post-undervolt picks the
                // real winner. Under Throughput (R5b-09), run memory-free first to observe the
                // natural activity-limited SM clock f_nat before arming a tight non-binding full
                // SM lock for the locked-memory arm.
                if cfg.objective == AutotuneObjective::Throughput {
                    vec![None, Some(p3)]
                } else {
                    vec![Some(p3), None]
                }
            } else {
                vec![Some(p3)]
            }
        } else {
            vec![None]
        }
    } else {
        vec![None]
    };

    let effective_pls: Vec<Option<u32>> = if cfg.apply_clocks && !cfg.power_limits_w.is_empty() {
        cfg.power_limits_w.iter().copied().map(Some).collect()
    } else {
        vec![None]
    };
    let mut effective_lgcs: Vec<Option<u32>> =
        if cfg.apply_clocks && !cfg.core_clocks_mhz.is_empty() {
            cfg.core_clocks_mhz.iter().copied().map(Some).collect()
        } else if cfg.vf_frontier {
            let fallback_clk = match (&nvml, &nvml_handle) {
                (Some(s), Some(h)) => s
                    .poll_device(h)
                    .sm_clock_mhz
                    .filter(|&c| c >= 1000)
                    .unwrap_or(2100),
                _ => 2100,
            };
            vec![Some(fallback_clk)]
        } else {
            vec![None]
        };
    let effective_offsets: Vec<Option<i32>> =
        if cfg.apply_clocks && !cfg.core_offsets_mhz.is_empty() {
            cfg.core_offsets_mhz.iter().copied().map(Some).collect()
        } else {
            vec![None]
        };
    // Autotune's +210 MHz cap holds with or without --core-clocks-mhz; the old opt-in no longer
    // lifts it (outside autotune, the mining config's offset is applied as-is).
    if cfg.allow_unlocked_high_offset && !cfg.json {
        info!(
            "[autotune] note: --allow-unlocked-high-offset has no effect; autotune caps every core offset at +{MAX_AUTOTUNE_CORE_OFFSET_MHZ} MHz"
        );
    }
    validate_offset_sweep_plan(&effective_offsets)?;
    validate_external_vf_autotune_plan(
        &external_vf,
        cfg.apply_clocks && (cfg.vf_frontier || !cfg.core_offsets_mhz.is_empty()),
        cfg.apply_clocks && !cfg.mem_clocks_mhz.is_empty(),
        cfg.override_external_vf,
    )?;
    // Discovered P3 arms and the XBAR bisection lock memory: dropped over a LACT memory offset.
    let lact_mem_blocks = external_vf.mem_offset_active && !cfg.override_external_vf;
    if lact_mem_blocks && cfg.mem_clocks_mhz.is_empty() && (cfg.vf_frontier || cfg.xbar_crossover) {
        warn!(
            "[autotune] LACT memory offset active: P3 arms and the XBAR crossover are skipped (LACT #1128; --override-external-vf to run them)"
        );
        effective_mem_clocks = vec![None];
    }

    // Armed for every run (hang detection does not need NVML). It restores only what this
    // run's ClockGuard changed, so a sweep without --apply-clocks never touches NVML.
    start_hang_watchdog(canonical_pci.clone());

    let mut clock_guard = if cfg.apply_clocks && has_clock_flags {
        match (&nvml, &nvml_handle) {
            (Some(s), Some(h)) => Some(ClockGuard::new(
                s,
                h.clone(),
                cfg.widen,
                external_vf.clone(),
                cfg.override_external_vf,
            )),
            _ => anyhow::bail!(
                "--apply-clocks requested, but NVML handle for {canonical_pci} is unavailable"
            ),
        }
    } else {
        None
    };

    let shapes = build_shape_candidates(
        info.sm_count,
        info.l2_cache_bytes,
        cfg.quick,
        cfg.efficiency_only || cfg.vf_frontier || cfg.xbar_crossover,
    );
    let (parent, proposed) = synthetic_bench_headers();

    if !cfg.json {
        println!(
            "FP8 Engine Autotune | GPU [{}] {} (pci={canonical_pci}, L2={:.0} MiB, display_active={display_active:?})",
            cfg.device_idx,
            info.name,
            info.l2_cache_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Warmup: {:.1}s | Active 5 Hz Sample Window: {:.1}s | Thermal Soak: {:.0}s | Tile: {lh}x{lw} | Objective: {:?}",
            cfg.warmup_secs, cfg.sample_secs, cfg.thermal_soak_secs, cfg.objective
        );
    }

    let sampling_active = Arc::new(AtomicBool::new(false));
    let sampler_stop = Arc::new(AtomicBool::new(false));
    let sample_buf = Arc::new(Mutex::new(Vec::<RawSample>::new()));
    let sampler_handle = spawn_active_sampler(
        canonical_pci.clone(),
        Arc::clone(&sampling_active),
        Arc::clone(&sampler_stop),
        Arc::clone(&sample_buf),
    );

    let mut results = Vec::new();
    let mut best_vf_entry: Option<VfPresetEntry> = None;
    let mut vf_finalists: Vec<VfPresetEntry> = Vec::new();
    let mut xbar_section: Option<VfXbarSection> = None;
    let mut xbar_attempted = false;
    let mut did_thermal_soak = false;

    // R2 W1-c7: an error inside the sweep (e.g. a sticky CUDA fault) no longer discards the
    // candidates that were already measured and B200-verified: the sweep runs in a closure,
    // the results gathered so far are still reported/saved below, and the error is returned last.
    let sweep_res: Result<()> = (|| -> Result<()> {
        'outer: for shape in &shapes {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let pipe_cfg = Fp8PipelineConfig {
                device_idx: cfg.device_idx,
                m: shape.m,
                n: shape.n,
                k: shape.k,
                lottery_h: lh,
                lottery_w: lw,
                chunk_len: 1024,
                gemm_cfg: Fp8GemmConfig {
                    mode: GemmMode::MxF8F6F4 as i32,
                    swizzle_group: shape.swizzle,
                    blocks_per_sm: shape.bps,
                    block_k: shape.block_k,
                    stages: shape.stages,
                },
                vram_budget_bytes: sku.vram_budget_mb * 1024 * 1024,
            };

            let mut pipe = match GpuPipeline::new(pipe_cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!(
                        "[autotune] skipping {}x{}x{} (allocation failed: {e:#})",
                        shape.m, shape.n, shape.k
                    );
                    continue;
                }
            };
            let static_vram_mib = pipe.vram_bytes() as f64 / (1024.0 * 1024.0);
            // Memory below 2,500 MHz only on an L2-resident shape under a full SM lock.
            let shape_l2_resident = fp8_protocol::sku::SkuProfile::classify_l2_residency(
                shape.m as usize,
                shape.n as usize,
                shape.k as usize,
                info.l2_cache_bytes,
            ) == fp8_protocol::sku::L2ResidencyTier::TierS;
            if let Some(ref mut g) = clock_guard {
                g.l2_resident_shape = shape_l2_resident;
            }
            let mem_arm_allowed = |lgc: Option<u32>, lmc: Option<u32>| {
                lmc.is_none_or(|m| {
                    m >= crate::config::autotune_mem_lock_floor_mhz(
                        lgc.is_some(),
                        shape_l2_resident,
                    )
                })
            };

            if (cfg.vf_frontier || cfg.xbar_crossover) && !did_thermal_soak {
                did_thermal_soak = true;
                run_thermal_soak(
                    &mut pipe,
                    &proposed,
                    &parent,
                    &nvml,
                    &nvml_handle,
                    cfg.thermal_soak_secs,
                    &stop,
                    cfg.json,
                )?;
                if stop.load(Ordering::Relaxed) {
                    break 'outer;
                }
            }

            // Once per autotune run, not once per shape, whatever the outcome (M2).
            if cfg.xbar_crossover && !xbar_attempted && !lact_mem_blocks {
                xbar_attempted = true;
                if let (Some(pair), Some(guard)) = (mem_pstate_pair, &mut clock_guard) {
                    let outcome = run_xbar_crossover_bisection(
                        &mut pipe,
                        *shape,
                        info.sm_count,
                        info.l2_cache_bytes,
                        pair,
                        cfg.xbar_max_loss_pct,
                        cfg.warmup_secs,
                        cfg.sample_secs,
                        &proposed,
                        &parent,
                        &sample_buf,
                        &sampling_active,
                        guard,
                        &stop,
                        cfg.json,
                    )?;
                    if cfg.vf_frontier {
                        effective_mem_clocks = mem_clock_arms_after_xbar(
                            std::mem::take(&mut effective_mem_clocks),
                            !cfg.mem_clocks_mhz.is_empty(),
                            &outcome,
                        );
                    }
                    match outcome {
                        XbarOutcome::Knee(xres) => {
                            if cfg.vf_frontier {
                                if cfg.core_clocks_mhz.is_empty() {
                                    effective_lgcs = vec![Some(xres.knee_sm_clock_mhz)];
                                } else if !effective_lgcs.contains(&Some(xres.knee_sm_clock_mhz)) {
                                    effective_lgcs.insert(0, Some(xres.knee_sm_clock_mhz));
                                }
                            }
                            xbar_section = Some(VfXbarSection {
                                p3_mem_clock_mhz: xres.p3_mem_clock_mhz,
                                max_mem_clock_mhz: xres.max_mem_clock_mhz,
                                knee_sm_clock_mhz: xres.knee_sm_clock_mhz,
                                max_loss_pct: xres.max_loss_pct,
                                measured_loss_pct_at_knee: xres.measured_loss_pct_at_knee,
                            });
                        }
                        XbarOutcome::Saturated {
                            probes,
                            bracket_floor_mhz,
                        } => warn!(
                            "[autotune][xbar-crossover] WARNING: no probe met delta_XBAR <= {:.1}% ({probes} probes, bracket floor SM={bracket_floor_mhz} MHz): no valid knee, so no [xbar] section is written and the V/f frontier runs without a P3 arm{}",
                            cfg.xbar_max_loss_pct,
                            if cfg.mem_clocks_mhz.is_empty() {
                                ""
                            } else {
                                " (your --mem-clocks-mhz arms are kept)"
                            }
                        ),
                        XbarOutcome::NoP3Clock => warn!(
                            "[autotune][xbar-crossover] P3 vs. P1 bisection not run: no safe P3 memory clock (display_active={display_active:?})"
                        ),
                    }
                } else {
                    warn!(
                        "[autotune][xbar-crossover] P3 vs. P1 bisection not run: memory P-states or the NVML clock guard are unavailable"
                    );
                }
                if !cfg.vf_frontier {
                    break 'outer;
                }
            }

            if cfg.vf_frontier {
                // Hardened closed-loop ascending +30 MHz V/f offset search:
                // - Clock-band ceiling (<=2000: +480, 2001..=2400: +390, >2400: +300), capped at
                //   autotune's +210 MHz limit and clamped to the NVML range
                // - J/TF improvement (>= 0.5%) + SM clock band (±30 MHz) anchor tracking (no plateau overshoot)
                // - Full-die Layer A all-SM canary + live verify_plain_proof_v4 at every step
                // - Permanent guardband (-30 MHz clean, -60 MHz fault) relative to knee_anchor_offset
                // - 1.5s active warmup before final guardband measurement
                for &pl in &effective_pls {
                    for &lgc in &effective_lgcs {
                        // R5b-09 (B §C1/C2): track the natural activity-limited SM clock under
                        // memory-free cap so memory-locked Throughput arms use a tight non-binding
                        // full SM lock `snap_15mhz(f_nat + 45)` instead of an oversized 2,550 lock.
                        let mut observed_free_mem_sm_mhz: Option<f64> = None;
                        let offset_ceiling =
                            vf_frontier_offset_ceiling_widened(lgc, nvml_max_offset, cfg.widen);
                        for &lmc in &effective_mem_clocks {
                            if stop.load(Ordering::Relaxed) {
                                break 'outer;
                            }
                            if !mem_arm_allowed(lgc, lmc) {
                                warn!(
                                    "[autotune][vf-frontier] skipping memory {lmc:?} MHz at lgc={lgc:?} on {}x{}x{}: below 2,500 MHz needs an L2-resident shape and a full SM lock",
                                    shape.m, shape.n, shape.k
                                );
                                continue;
                            }
                            // If a memory-locked Throughput arm runs without a preceding free-mem
                            // arm and the requested cap sits high (> 2,370 MHz), take one short
                            // free-mem reading first to discover f_nat (R5b-09).
                            if cfg.objective == AutotuneObjective::Throughput
                                && lmc.is_some()
                                && observed_free_mem_sm_mhz.is_none()
                                && let Some(cap) = lgc
                                && cap > 2_370
                                && let Some(ref mut g) = clock_guard
                                && g.apply_operating_point(pl, lgc, None, 0).is_ok()
                            {
                                thread::sleep(Duration::from_millis(150));
                                if let Ok((_, _, _, probe_sum)) = measure_active_window(
                                    &mut pipe,
                                    *shape,
                                    &proposed,
                                    &parent,
                                    &sample_buf,
                                    &sampling_active,
                                    1.0,
                                    2.0,
                                    0,
                                    &stop,
                                ) && probe_sum.avg_sm_mhz > 210.0
                                {
                                    observed_free_mem_sm_mhz = Some(probe_sum.avg_sm_mhz);
                                }
                            }
                            let arm_lgc = if cfg.objective == AutotuneObjective::Throughput
                                && lmc.is_some()
                            {
                                match (lgc, observed_free_mem_sm_mhz) {
                                    (Some(cap), Some(f_nat)) if f_nat + 60.0 < f64::from(cap) => {
                                        let tight = non_binding_max_full_lock_mhz(f_nat, cap);
                                        if tight < cap && !cfg.json {
                                            println!(
                                                "  [vf-frontier][R5b-09] tightening memory-locked full SM lock from {cap} MHz to {tight} MHz (f_nat={f_nat:.0} MHz + {MAX_NON_BINDING_LOCK_HEADROOM_MHZ} MHz)"
                                            );
                                        }
                                        Some(tight)
                                    }
                                    _ => lgc,
                                }
                            } else {
                                lgc
                            };
                            // A discovered P3 arm never runs above the knee or uncapped.
                            let knee = xbar_section.as_ref().map(|x| x.knee_sm_clock_mhz);
                            if lmc.is_some()
                                && lmc == discovered_p3_mem_mhz
                                && cfg.mem_clocks_mhz.is_empty()
                                && !p3_arm_allowed(arm_lgc, knee)
                            {
                                warn!(
                                    "[autotune][vf-frontier] skipping P3 arm at lgc={arm_lgc:?}: above the XBAR knee {knee:?} or uncapped"
                                );
                                continue;
                            }
                            let mut anchor_j_per_tf: Option<f64> = None;
                            // TF/s of the anchor step, for the power-limit-aware knee (OQ-033).
                            let mut anchor_tflops: Option<f64> = None;
                            let mut knee_anchor_offset: Option<i32> = None;
                            let mut consecutive_knee_steps = 0u32;
                            let mut exited_on_fault = false;
                            // Widened band bookkeeping: first failing step, per-step watts (V_min
                            // knee) and the +0 anchor of the stretch guard (R3-08).
                            let mut first_fail: Option<i32> = None;
                            let mut zero_anchor: Option<(f64, f64)> = None;

                            let mut offset_mhz = 0i32;
                            while offset_mhz <= offset_ceiling && !stop.load(Ordering::Relaxed) {
                                if let Some(ref mut g) = clock_guard {
                                    // Apply order: PL -> lgc -> lmc -> offset, except that an offset
                                    // decrease goes first (monotone actuation, R2 W1-c6).
                                    if let Err(e) =
                                        g.apply_operating_point(pl, arm_lgc, lmc, offset_mhz)?
                                    {
                                        error!(
                                            "[autotune][vf-frontier] core offset +{offset_mhz} MHz rejected by NVML: {e:#}"
                                        );
                                        exited_on_fault = true;
                                        first_fail.get_or_insert(offset_mhz);
                                        break;
                                    }
                                    thread::sleep(Duration::from_millis(150));
                                }

                                let run_res = (|| -> Result<(u32, f64, f64, ActiveSampleSummary, Result<String>)> {
                                    let (total_rounds, elapsed_s, eff_tf, summary) =
                                        measure_active_window(
                                            &mut pipe,
                                            *shape,
                                            &proposed,
                                            &parent,
                                            &sample_buf,
                                            &sampling_active,
                                            cfg.warmup_secs,
                                            cfg.sample_secs,
                                            1,
                                            &stop,
                                        )?;
                                    let gate_res = (|| -> Result<String> {
                                        // Widened band: Layer B DMR (16+16 rounds) on the live
                                        // arena and 8 Layer A iterations at every step.
                                        let widened_step = offset_mhz > MAX_AUTOTUNE_CORE_OFFSET_MHZ;
                                        if widened_step {
                                            run_widened_layer_b_dmr(
                                                &mut pipe,
                                                &proposed,
                                                &parent,
                                                crate::canary::VF_WIDENED_LAYER_B_CALLS,
                                            )?;
                                        }
                                        let la = watched_canary_layer_a(
                                            &mut pipe,
                                            if widened_step { WIDENED_STEP_LAYER_A_ITERS } else { 2 },
                                        )?;
                                        verify_live_pipeline_hit(&mut pipe, &pipe_cfg, &parent, &proposed)?;
                                        Ok(format!(
                                            "0x{:08x}{:08x}",
                                            la.raw.digest_xor[1], la.raw.digest_xor[0]
                                        ))
                                    })();
                                    Ok((total_rounds, elapsed_s, eff_tf, summary, gate_res))
                                })();

                                let (total_rounds, elapsed_s, eff_tf, summary, gate_res) =
                                    match run_res {
                                        Ok(v) => v,
                                        Err(e) => {
                                            sampling_active.store(false, Ordering::Release);
                                            warn!(
                                                "[autotune][vf-frontier] GPU execution fault at +{offset_mhz} MHz: {e:#}"
                                            );
                                            exited_on_fault = true;
                                            first_fail.get_or_insert(offset_mhz);
                                            break;
                                        }
                                    };

                                let (verified_b200, canary_checksum, notes) = match gate_res {
                                    Ok(ck) => (true, ck, VF_FRONTIER_STEP_NOTE.to_string()),
                                    Err(e) => {
                                        warn!(
                                            "[autotune][vf-frontier] Full-die Layer A / B200 gate FAILED at +{offset_mhz} MHz: {e:#}"
                                        );
                                        exited_on_fault = true;
                                        first_fail.get_or_insert(offset_mhz);
                                        (
                                            false,
                                            "0x0000000000000000".to_string(),
                                            format!("VF_FAULT: {e}"),
                                        )
                                    }
                                };

                                let tiles_per_round =
                                    ((shape.m / lh) as f64) * ((shape.n / lw) as f64);
                                let tiles_per_sec = if elapsed_s > 0.0 && total_rounds > 0 {
                                    (tiles_per_round * total_rounds as f64) / elapsed_s
                                } else {
                                    0.0
                                };
                                let ms_per_round = if total_rounds > 0 {
                                    (elapsed_s * 1000.0) / total_rounds as f64
                                } else {
                                    0.0
                                };
                                let tf_per_w = if summary.avg_power_w > 0.0 {
                                    eff_tf / summary.avg_power_w
                                } else {
                                    0.0
                                };
                                let tiles_per_w = if summary.avg_power_w > 0.0 {
                                    tiles_per_sec / summary.avg_power_w
                                } else {
                                    0.0
                                };

                                let rec = AutotuneResult {
                                    sku: sku.name.clone(),
                                    m: shape.m,
                                    n: shape.n,
                                    k: shape.k,
                                    tile: format!("{lh}x{lw}"),
                                    block_k: shape.block_k,
                                    stages: shape.stages,
                                    swizzle: shape.swizzle,
                                    blocks_per_sm: shape.bps,
                                    power_limit_w: pl,
                                    core_clock_mhz: lgc,
                                    core_offset_mhz: Some(offset_mhz),
                                    mem_clock_mhz: lmc,
                                    static_vram_mib,
                                    rounds: total_rounds,
                                    ms_per_round,
                                    effective_tflops: eff_tf,
                                    tiles_per_sec,
                                    nvml_samples: summary.count,
                                    avg_power_w: summary.avg_power_w,
                                    max_temp_c: summary.max_temp_c,
                                    avg_sm_mhz: summary.avg_sm_mhz,
                                    avg_mem_mhz: summary.avg_mem_mhz,
                                    tflops_per_watt: tf_per_w,
                                    tiles_per_watt: tiles_per_w,
                                    verified_b200,
                                    canary_checksum,
                                    notes,
                                };
                                if !cfg.json {
                                    println!(
                                        "  [vf-frontier] lgc={lgc:?} off=+{offset_mhz}MHz (ceil=+{offset_ceiling}) lmc={lmc:?} | {:.2} TF/s | {:.1}W | {:.4} TF/W | SM={:.0} | B200={}",
                                        rec.effective_tflops,
                                        rec.avg_power_w,
                                        rec.tflops_per_watt,
                                        rec.avg_sm_mhz,
                                        if rec.verified_b200 { "PASS" } else { "FAIL" }
                                    );
                                }
                                results.push(rec);

                                if !verified_b200 {
                                    break;
                                }

                                if offset_mhz == 0 {
                                    zero_anchor = Some((eff_tf, summary.avg_sm_mhz));
                                }
                                if lmc.is_none() && summary.avg_sm_mhz > 210.0 {
                                    observed_free_mem_sm_mhz = Some(
                                        observed_free_mem_sm_mhz
                                            .map_or(summary.avg_sm_mhz, |prev| {
                                                prev.max(summary.avg_sm_mhz)
                                            }),
                                    );
                                }
                                let widened_step = offset_mhz > MAX_AUTOTUNE_CORE_OFFSET_MHZ;
                                // OQ-033: at the power limit (or for the throughput objective)
                                // the step is judged on TF/s, not on watts / J/TF.
                                let power_limit_w = clock_guard
                                    .as_ref()
                                    .and_then(|g| g.session.get_power_limit_mw(&g.handle).ok())
                                    .map(|mw| f64::from(mw) / 1000.0)
                                    .or_else(|| pl.map(f64::from));
                                let power_limited = vf_step_power_limited(
                                    summary.avg_power_w,
                                    power_limit_w,
                                    summary.throttle_mask_or,
                                );
                                let metric = vf_knee_metric(cfg.objective, power_limited);
                                let eval = eval_vf_step_power_aware(
                                    metric,
                                    arm_lgc,
                                    summary.avg_sm_mhz,
                                    summary.avg_power_w,
                                    eff_tf,
                                    anchor_j_per_tf,
                                    anchor_tflops,
                                    zero_anchor,
                                    widened_step,
                                );
                                if !cfg.json
                                    && let Some(st) = summary.sm_clock_stats
                                {
                                    println!(
                                        "  [vf-frontier]   SM {} | W {:.1} (20 ms buffer {:?}, 5 Hz {:.1}, limit {:?}) | stretch vs +0 {:?} % | knee metric {metric:?} (power_limited={power_limited}, improved={})",
                                        st.describe(),
                                        summary.avg_power_w,
                                        summary.buf_avg_w.map(|w| (w * 10.0).round() / 10.0),
                                        summary.poll_avg_w,
                                        power_limit_w.map(|w| (w * 10.0).round() / 10.0),
                                        eval.stretch_loss_pct.map(|v| (v * 100.0).round() / 100.0),
                                        eval.improved
                                    );
                                }
                                if eval.stretched {
                                    let loss = eval.stretch_loss_pct.unwrap_or(0.0);
                                    if loss >= VF_STRETCH_HARD_STOP_PCT {
                                        warn!(
                                            "[autotune][vf-frontier] +{offset_mhz} MHz: TF/s per reported MHz is {loss:.2} % below the +0 anchor (clock stretching); stopping the ascent"
                                        );
                                        break;
                                    }
                                    warn!(
                                        "[autotune][vf-frontier] +{offset_mhz} MHz: TF/s per reported MHz is {loss:.2} % below the +0 anchor; counted as not improving (delivered clock moves with the offset, OQ-028)"
                                    );
                                }
                                if eval.improved {
                                    knee_anchor_offset = Some(offset_mhz);
                                    anchor_j_per_tf = eval.j_per_tf;
                                    anchor_tflops = Some(eff_tf);
                                    consecutive_knee_steps = 0;
                                } else {
                                    if knee_anchor_offset.is_none() {
                                        knee_anchor_offset = Some(offset_mhz);
                                    }
                                    consecutive_knee_steps += 1;
                                    if consecutive_knee_steps >= VF_KNEE_PATIENCE_STEPS {
                                        if !cfg.json {
                                            println!(
                                                "  [vf-frontier] V_min knee reached at +{offset_mhz} MHz (anchor=+{} MHz, {VF_KNEE_PATIENCE_STEPS} steps without improvement, metric={metric:?}, power_limited={power_limited}, clock_ok={})",
                                                knee_anchor_offset.unwrap_or(0),
                                                eval.clock_within_band
                                            );
                                        }
                                        break;
                                    }
                                }
                                match next_frontier_offset(offset_mhz, offset_ceiling) {
                                    Some(next) => offset_mhz = next,
                                    None => break,
                                }
                            }

                            // Apply permanent guardband (-30 MHz clean, -60 MHz fault) relative to knee_anchor_offset,
                            // run 1.5s active warmup, measure, and re-verify full-die Layer A + B200!
                            if let Some(anchor_off) = knee_anchor_offset
                                && !stop.load(Ordering::Relaxed)
                            {
                                let mut guarded = if anchor_off > MAX_AUTOTUNE_CORE_OFFSET_MHZ {
                                    widened_candidate_offset(anchor_off, first_fail)
                                } else {
                                    apply_guardband_offset(anchor_off, exited_on_fault)
                                };
                                // Widened candidate: 4.0e16-MAC qualification soak; each failure
                                // steps back 25 MHz (twice at most), then the base band.
                                let mut soak_macs = 0.0f64;
                                let mut soak_tries = 0u32;
                                while guarded > MAX_AUTOTUNE_CORE_OFFSET_MHZ
                                    && !stop.load(Ordering::Relaxed)
                                {
                                    if let Some(ref mut g) = clock_guard {
                                        g.apply_operating_point(pl, arm_lgc, lmc, guarded)??;
                                        thread::sleep(Duration::from_millis(150));
                                    }
                                    match run_widened_qualification_soak(
                                        &mut pipe, *shape, &proposed, &parent, &stop, cfg.json,
                                    ) {
                                        Ok(macs) => {
                                            soak_macs = macs;
                                            break;
                                        }
                                        Err(e) => {
                                            warn!(
                                                "[autotune][vf-frontier][SOAK] +{guarded} MHz FAILED: {e:#}"
                                            );
                                            soak_tries += 1;
                                            let next = guarded - VF_WIDENED_STEPBACK_MHZ;
                                            guarded = if soak_tries > WIDENED_SOAK_RETRIES
                                                || next <= MAX_AUTOTUNE_CORE_OFFSET_MHZ
                                            {
                                                apply_guardband_offset(
                                                    anchor_off.min(MAX_AUTOTUNE_CORE_OFFSET_MHZ),
                                                    true,
                                                )
                                            } else {
                                                next
                                            };
                                        }
                                    }
                                }
                                // R5b-09 (B §C3): 3-point post-guardband local OQ-028 peak search
                                // `[guarded, guarded - 15, guarded - 30]` (all `<= guarded` so
                                // voltage margin is strictly preserved or increased).
                                let local_offsets = if clock_guard.is_some() {
                                    post_guardband_local_offsets(guarded)
                                } else {
                                    vec![guarded]
                                };
                                let mut best_local_entry: Option<VfPresetEntry> = None;
                                for (loc_idx, &probe_off) in local_offsets.iter().enumerate() {
                                    if stop.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if let Some(ref mut g) = clock_guard {
                                        g.apply_operating_point(pl, arm_lgc, lmc, probe_off)??;
                                        thread::sleep(Duration::from_millis(150));
                                    }
                                    let (total_rounds, elapsed_s, eff_tf, summary) =
                                        measure_active_window(
                                            &mut pipe,
                                            *shape,
                                            &proposed,
                                            &parent,
                                            &sample_buf,
                                            &sampling_active,
                                            VF_GUARDBAND_WARMUP_SECS,
                                            cfg.sample_secs,
                                            9001 + loc_idx as u64,
                                            &stop,
                                        )?;
                                    let guard_gate = (|| -> Result<String> {
                                        let la = watched_canary_layer_a(&mut pipe, 2)?;
                                        verify_live_pipeline_hit(
                                            &mut pipe, &pipe_cfg, &parent, &proposed,
                                        )?;
                                        Ok(format!(
                                            "0x{:08x}{:08x}",
                                            la.raw.digest_xor[1], la.raw.digest_xor[0]
                                        ))
                                    })();
                                    let (verified_b200, canary_checksum) = match guard_gate {
                                        Ok(ck) => (true, ck),
                                        Err(_) => (false, "0x0000000000000000".to_string()),
                                    };
                                    let tiles_per_round =
                                        ((shape.m / lh) as f64) * ((shape.n / lw) as f64);
                                    let tiles_per_sec = if elapsed_s > 0.0 && total_rounds > 0 {
                                        (tiles_per_round * total_rounds as f64) / elapsed_s
                                    } else {
                                        0.0
                                    };
                                    let ms_per_round = if total_rounds > 0 {
                                        (elapsed_s * 1000.0) / total_rounds as f64
                                    } else {
                                        0.0
                                    };
                                    let tf_per_w = if summary.avg_power_w > 0.0 {
                                        eff_tf / summary.avg_power_w
                                    } else {
                                        0.0
                                    };
                                    let tiles_per_w = if summary.avg_power_w > 0.0 {
                                        tiles_per_sec / summary.avg_power_w
                                    } else {
                                        0.0
                                    };
                                    if !cfg.json {
                                        let tag = if loc_idx == 0 {
                                            "GUARDBAND"
                                        } else {
                                            "GUARDBAND-LOCAL"
                                        };
                                        println!(
                                            "  [vf-frontier][{tag}] off=+{probe_off}MHz (anchor=+{anchor_off}MHz, fault={exited_on_fault}) lgc={arm_lgc:?} lmc={lmc:?} | {:.2} TF/s | {:.1}W | {:.4} TF/W | T={:.1}C | B200={}",
                                            eff_tf,
                                            summary.avg_power_w,
                                            tf_per_w,
                                            summary.max_temp_c,
                                            if verified_b200 { "PASS" } else { "FAIL" }
                                        );
                                        if summary.avg_sm_mhz > 0.0 && sku.sm_count > 0 {
                                            let peak_tf = f64::from(sku.sm_count)
                                                * 0.002_048
                                                * summary.avg_sm_mhz;
                                            let peak_pct = if peak_tf > 0.0 {
                                                (eff_tf / peak_tf) * 100.0
                                            } else {
                                                0.0
                                            };
                                            if let Some(warn) = detect_l2_starvation_warning(
                                                summary.avg_sm_mhz.round() as u32,
                                                peak_pct,
                                            ) {
                                                eprintln!("  [vf-frontier][WARN] {warn}");
                                            }
                                        }
                                    }
                                    if verified_b200 {
                                        let cand_entry = VfPresetEntry {
                                            geometry: format!(
                                                "{}x{}x{}",
                                                shape.m, shape.n, shape.k
                                            ),
                                            stages: shape.stages,
                                            blocks_per_sm: shape.bps,
                                            power_limit_w: pl,
                                            core_clock_mhz: arm_lgc.or_else(|| {
                                                (summary.avg_sm_mhz > 0.0)
                                                    .then_some(summary.avg_sm_mhz.round() as u32)
                                            }),
                                            core_offset_mhz: probe_off,
                                            mem_clock_mhz: lmc,
                                            allow_unlocked_high_offset: false,
                                            calibrated_temp_c: (summary.max_temp_c > 0.0)
                                                .then_some(summary.max_temp_c),
                                            thermal_derate_mhz_per_c:
                                                default_thermal_derate_mhz_per_c(),
                                            measured_tflops: eff_tf,
                                            measured_watts: summary.avg_power_w,
                                            measured_tf_per_w: tf_per_w,
                                            verified_b200_fulldie: true,
                                            backoff_events: 0,
                                            last_fault_sm_mask: None,
                                            widened_soak_macs: soak_macs,
                                            calibrated_at_unix_s: Some(unix_now_secs()),
                                        };
                                        let replace = best_local_entry.as_ref().is_none_or(|cur| {
                                            vf_entry_beats(cfg.objective, &cand_entry, cur)
                                        });
                                        if replace {
                                            best_local_entry = Some(cand_entry);
                                        }
                                    }
                                    results.push(AutotuneResult {
                                        sku: sku.name.clone(),
                                        m: shape.m,
                                        n: shape.n,
                                        k: shape.k,
                                        tile: format!("{lh}x{lw}"),
                                        block_k: shape.block_k,
                                        stages: shape.stages,
                                        swizzle: shape.swizzle,
                                        blocks_per_sm: shape.bps,
                                        power_limit_w: pl,
                                        core_clock_mhz: arm_lgc,
                                        core_offset_mhz: Some(probe_off),
                                        mem_clock_mhz: lmc,
                                        static_vram_mib,
                                        rounds: total_rounds,
                                        ms_per_round,
                                        effective_tflops: eff_tf,
                                        tiles_per_sec,
                                        nvml_samples: summary.count,
                                        avg_power_w: summary.avg_power_w,
                                        max_temp_c: summary.max_temp_c,
                                        avg_sm_mhz: summary.avg_sm_mhz,
                                        avg_mem_mhz: summary.avg_mem_mhz,
                                        tflops_per_watt: tf_per_w,
                                        tiles_per_watt: tiles_per_w,
                                        verified_b200,
                                        canary_checksum,
                                        notes: format!(
                                            "vf_frontier_guardbanded_from_anchor_{anchor_off}MHz"
                                        ),
                                    });
                                }
                                if let Some(arm_winner) = best_local_entry {
                                    vf_finalists.push(arm_winner.clone());
                                    if cfg.objective == AutotuneObjective::Throughput {
                                        if let Some(best_i) =
                                            select_max_epsilon_pareto(&vf_finalists)
                                        {
                                            best_vf_entry = Some(vf_finalists[best_i].clone());
                                        }
                                    } else if best_vf_entry.as_ref().is_none_or(|cur| {
                                        vf_entry_beats(cfg.objective, &arm_winner, cur)
                                    }) {
                                        best_vf_entry = Some(arm_winner);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            for &pl in &effective_pls {
                for &lgc in &effective_lgcs {
                    for &lmc in &effective_mem_clocks {
                        if !mem_arm_allowed(lgc, lmc) {
                            warn!(
                                "[autotune] skipping memory {lmc:?} MHz at lgc={lgc:?} on {}x{}x{}: below 2,500 MHz needs an L2-resident shape and a full SM lock",
                                shape.m, shape.n, shape.k
                            );
                            continue;
                        }
                        for &orig_off in &effective_offsets {
                            if stop.load(Ordering::Relaxed) {
                                break 'outer;
                            }

                            let mut cur_off = orig_off;
                            let mut notes = String::new();

                            // Retry loop for automatic -30 MHz core-offset backoff on bit-exactness failure.
                            loop {
                                if let Some(ref mut g) = clock_guard {
                                    if let Some(w) = pl {
                                        g.apply_power_limit_w(w)?;
                                    }
                                    // Monotone (lgc, offset) transition, then the memory lock.
                                    g.apply_clocks_monotone(lgc, cur_off)?;
                                    if let Some(m) = lmc {
                                        g.apply_mem_clock_mhz(m)?;
                                    } else {
                                        g.reset_mem_clock();
                                    }
                                    thread::sleep(Duration::from_millis(150));
                                }

                                let (total_rounds, elapsed_s, eff_tf, summary) =
                                    measure_active_window(
                                        &mut pipe,
                                        *shape,
                                        &proposed,
                                        &parent,
                                        &sample_buf,
                                        &sampling_active,
                                        cfg.warmup_secs,
                                        cfg.sample_secs,
                                        1,
                                        &stop,
                                    )?;
                                if stop.load(Ordering::Relaxed) {
                                    break 'outer;
                                }

                                // Mandatory Full-Die Layer A + live verify_plain_proof_v4 bit-exactness gate.
                                let gate_res = (|| -> Result<String> {
                                    let la = watched_canary_layer_a(&mut pipe, 2)?;
                                    verify_live_pipeline_hit(
                                        &mut pipe, &pipe_cfg, &parent, &proposed,
                                    )?;
                                    Ok(format!(
                                        "0x{:08x}{:08x}",
                                        la.raw.digest_xor[1], la.raw.digest_xor[0]
                                    ))
                                })();

                                let (verified_b200, canary_checksum) = match gate_res {
                                    Ok(ck) => (true, ck),
                                    Err(e) => {
                                        warn!(
                                            "[autotune] DISQUALIFIED ({}x{}x{}, pl={pl:?}, lgc={lgc:?}, off={cur_off:?}, lmc={lmc:?}): full-die B200 gate FAILED: {e:#}",
                                            shape.m, shape.n, shape.k
                                        );
                                        if cfg.apply_clocks
                                            && let Some(off) = cur_off
                                            && let Some(next_off) = next_backoff_core_offset(off)
                                        {
                                            warn!(
                                                "[autotune] Backing off --core-offset-mhz {off} MHz -> {next_off} MHz (-{CORE_OFFSET_BACKOFF_STEP_MHZ} MHz) and re-verifying..."
                                            );
                                            notes = format!("backed_off_from_{off}MHz");
                                            cur_off = Some(next_off);
                                            continue;
                                        }
                                        notes = format!("FAILED_B200_GATE: {e}");
                                        (false, "0x0000000000000000".to_string())
                                    }
                                };

                                let tiles_per_round =
                                    ((shape.m / lh) as f64) * ((shape.n / lw) as f64);
                                let tiles_per_sec = if elapsed_s > 0.0 && total_rounds > 0 {
                                    (tiles_per_round * total_rounds as f64) / elapsed_s
                                } else {
                                    0.0
                                };
                                let ms_per_round = if total_rounds > 0 {
                                    (elapsed_s * 1000.0) / total_rounds as f64
                                } else {
                                    0.0
                                };
                                let tf_per_w = if summary.avg_power_w > 0.0 {
                                    eff_tf / summary.avg_power_w
                                } else {
                                    0.0
                                };
                                let tiles_per_w = if summary.avg_power_w > 0.0 {
                                    tiles_per_sec / summary.avg_power_w
                                } else {
                                    0.0
                                };

                                let rec = AutotuneResult {
                                    sku: sku.name.clone(),
                                    m: shape.m,
                                    n: shape.n,
                                    k: shape.k,
                                    tile: format!("{lh}x{lw}"),
                                    block_k: shape.block_k,
                                    stages: shape.stages,
                                    swizzle: shape.swizzle,
                                    blocks_per_sm: shape.bps,
                                    power_limit_w: pl,
                                    core_clock_mhz: lgc,
                                    core_offset_mhz: cur_off,
                                    mem_clock_mhz: lmc,
                                    static_vram_mib,
                                    rounds: total_rounds,
                                    ms_per_round,
                                    effective_tflops: eff_tf,
                                    tiles_per_sec,
                                    nvml_samples: summary.count,
                                    avg_power_w: summary.avg_power_w,
                                    max_temp_c: summary.max_temp_c,
                                    avg_sm_mhz: summary.avg_sm_mhz,
                                    avg_mem_mhz: summary.avg_mem_mhz,
                                    tflops_per_watt: tf_per_w,
                                    tiles_per_watt: tiles_per_w,
                                    verified_b200,
                                    canary_checksum,
                                    notes,
                                };
                                if !cfg.json {
                                    println!(
                                        "  {}x{}x{} (BK={}/S={}) | {:.2} TF/s | {:.1}W ({}x 5Hz) | {:.4} TF/W | {:.0}C | SM={:.0} MEM={:.0} MHz | throttle={} | B200={}",
                                        rec.m,
                                        rec.n,
                                        rec.k,
                                        rec.block_k,
                                        rec.stages,
                                        rec.effective_tflops,
                                        rec.avg_power_w,
                                        rec.nvml_samples,
                                        rec.tflops_per_watt,
                                        rec.max_temp_c,
                                        rec.avg_sm_mhz,
                                        rec.avg_mem_mhz,
                                        summary
                                            .throttle_mask_or
                                            .map(crate::power_metrics::decode_throttle_reasons)
                                            .unwrap_or_else(|| "N/A".into()),
                                        if rec.verified_b200 { "PASS" } else { "FAIL" }
                                    );
                                }
                                results.push(rec);
                                break;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = &sweep_res {
        warn!(
            "[autotune] sweep aborted: {e:#}; keeping {} measured candidate(s) ({} B200-verified)",
            results.len(),
            results.iter().filter(|r| r.verified_b200).count()
        );
    }

    // Stop 5 Hz sampler & explicitly restore stock clocks before returning.
    sampling_active.store(false, Ordering::SeqCst);
    sampler_stop.store(true, Ordering::SeqCst);
    let _ = sampler_handle.join();
    drop(clock_guard);

    // Sort verified candidates first by chosen objective.
    results.sort_by(|a, b| {
        b.verified_b200.cmp(&a.verified_b200).then_with(|| {
            let key = |r: &AutotuneResult| match cfg.objective {
                AutotuneObjective::Efficiency => {
                    if r.tflops_per_watt > 0.0 {
                        r.tflops_per_watt
                    } else {
                        r.effective_tflops
                    }
                }
                AutotuneObjective::Throughput => r.effective_tflops,
            };
            key(b)
                .partial_cmp(&key(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    if let Some(csv_path) = &cfg.csv_path {
        if let Some(parent_dir) = csv_path.parent()
            && !parent_dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent_dir)?;
        }
        let mut buf = String::from(
            "sku,m,n,k,tile,block_k,stages,swizzle,blocks_per_sm,power_limit_w,core_clock_mhz,core_offset_mhz,mem_clock_mhz,static_vram_mib,rounds,ms_per_round,effective_tflops,tiles_per_sec,nvml_samples,avg_power_w,max_temp_c,avg_sm_mhz,avg_mem_mhz,tflops_per_watt,tiles_per_watt,verified_b200,canary_checksum,notes\n",
        );
        for r in &results {
            let opt_u32 = |v: Option<u32>| v.map(|x| x.to_string()).unwrap_or_default();
            let opt_i32 = |v: Option<i32>| v.map(|x| x.to_string()).unwrap_or_default();
            buf.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{},{:.4},{:.4},{:.1},{},{:.2},{:.1},{:.0},{:.0},{:.5},{:.1},{},{},\"{}\"\n",
                r.sku,
                r.m,
                r.n,
                r.k,
                r.tile,
                r.block_k,
                r.stages,
                r.swizzle,
                r.blocks_per_sm,
                opt_u32(r.power_limit_w),
                opt_u32(r.core_clock_mhz),
                opt_i32(r.core_offset_mhz),
                opt_u32(r.mem_clock_mhz),
                r.static_vram_mib,
                r.rounds,
                r.ms_per_round,
                r.effective_tflops,
                r.tiles_per_sec,
                r.nvml_samples,
                r.avg_power_w,
                r.max_temp_c,
                r.avg_sm_mhz,
                r.avg_mem_mhz,
                r.tflops_per_watt,
                r.tiles_per_watt,
                r.verified_b200,
                r.canary_checksum,
                r.notes.replace('"', "'")
            ));
        }
        std::fs::write(csv_path, buf)?;
        if !cfg.json {
            println!("Wrote autotune CSV to {}", csv_path.display());
        }
    }

    // The point the run keeps (and saves with --save-vf-profile): the guardbanded frontier
    // point, else the best verified non-ladder result; never a raw ladder row.
    let kept_entry = best_vf_entry.or_else(|| fallback_vf_entry(&results));
    if cfg.save_vf_profile {
        if let Some(entry) = kept_entry.clone() {
            let gpu_uuid = match (&nvml, &nvml_handle) {
                (Some(s), Some(h)) => s.get_uuid(h),
                _ => None,
            };
            let vbios_version = match (&nvml, &nvml_handle) {
                (Some(s), Some(h)) => s.get_vbios_version(h),
                _ => None,
            };
            let driver_version = nvml.as_ref().and_then(|s| s.get_driver_version());
            let mut v2 = VfProfileV2::load_for_pci(&canonical_pci)
                .ok()
                .flatten()
                .unwrap_or(VfProfileV2 {
                    schema_version: VF_PROFILE_SCHEMA_VERSION,
                    gpu: VfGpuIdentity {
                        pci_bus_id: canonical_pci.clone(),
                        gpu_uuid: gpu_uuid.clone(),
                        gpu_name: info.name.clone(),
                        vbios_version: vbios_version.clone(),
                        driver_version: driver_version.clone(),
                    },
                    xbar: None,
                    profiles: VfProfilesMap::default(),
                });
            v2.schema_version = VF_PROFILE_SCHEMA_VERSION;
            v2.gpu = VfGpuIdentity {
                pci_bus_id: canonical_pci.clone(),
                gpu_uuid,
                gpu_name: info.name.clone(),
                vbios_version,
                driver_version,
            };
            if xbar_section.is_some() {
                v2.xbar = xbar_section;
            }
            // A throughput run fills the max slot, with or without --vf-frontier (a Max frontier run
            // used to overwrite the efficiency profile; OQ-033 follow-up 2026-12-01).
            let target_slot =
                if cfg.objective == AutotuneObjective::Throughput && !cfg.efficiency_only {
                    v2.profiles.max = Some(entry.clone());
                    "max"
                } else {
                    v2.profiles.efficiency = Some(entry.clone());
                    "efficiency"
                };
            let saved_path = v2.save_default()?;
            if !cfg.json {
                println!(
                    "Saved full-die B200-verified V/f profile v2 [{target_slot}] to {} (core={:?} MHz, offset={:+} MHz, mem={:?} MHz, cal_temp={:?} C, {:.4} TF/W)",
                    saved_path.display(),
                    entry.core_clock_mhz,
                    entry.core_offset_mhz,
                    entry.mem_clock_mhz,
                    entry.calibrated_temp_c,
                    entry.measured_tf_per_w
                );
            }
        } else if results
            .iter()
            .any(|r| r.verified_b200 && r.notes == VF_FRONTIER_STEP_NOTE)
        {
            warn!(
                "[autotune] WARNING: --save-vf-profile: the V/f frontier stopped before its guardbanded point was measured and verified; the raw frontier steps carry no guardband and are not saved. Re-run `autotune --vf-frontier --save-vf-profile`."
            );
        } else {
            warn!(
                "[autotune] WARNING: --save-vf-profile requested, but no B200-verified result was produced."
            );
        }
    }

    if cfg.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else if let Some(entry) = &kept_entry {
        println!(
            "\n{}",
            best_verified_line(cfg.objective, entry, cfg.save_vf_profile)
        );
        if let Some(raw) = best_raw_frontier_step(&results) {
            println!(
                "  (best raw ladder step, no guardband, not kept: off={:+} MHz | {:.2} TF/s | {:.1} W | {:.4} TF/W)",
                raw.core_offset_mhz.unwrap_or(0),
                raw.effective_tflops,
                raw.avg_power_w,
                raw.tflops_per_watt
            );
        }
    } else if results.iter().any(|r| r.verified_b200) {
        warn!(
            "\n[autotune] WARNING: only raw V/f ladder steps were verified; no guardbanded point was measured, so nothing is kept."
        );
    } else {
        warn!("\n[autotune] WARNING: No candidate passed the mandatory B200 bit-exactness gate!");
    }

    sweep_res.map(|()| results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_active_guard_is_fail_closed_for_mem_clock_lock() {
        assert!(!is_mem_clock_lock_allowed(Some(true)));
        assert!(!is_mem_clock_lock_allowed(None));
        assert!(is_mem_clock_lock_allowed(Some(false)));
    }

    #[test]
    fn core_offset_backoff_steps_down_by_30_mhz_to_zero() {
        assert_eq!(next_backoff_core_offset(210), Some(180));
        assert_eq!(next_backoff_core_offset(45), Some(15));
        assert_eq!(next_backoff_core_offset(15), Some(0));
        assert_eq!(next_backoff_core_offset(0), None);
        assert_eq!(next_backoff_core_offset(-30), None);
    }

    #[test]
    fn efficiency_preset_matches_readme_hardware_profiles_for_all_skus() {
        const MIB: usize = 1024 * 1024;
        let readme = include_str!("../../../README.md");
        // (README profile, SMs, L2 MiB, expected (M, N, K, swz)); 5060 Ti 8/16 GB share a tier.
        for (profile, sms, l2_mb, expected) in [
            ("rtx5090.toml", 170, 96, (3840, 13056, 4096, 6)),
            ("rtx5080.toml", 84, 64, (2048, 8064, 4608, 9)),
            ("rtx5070ti.toml", 70, 48, (1792, 6400, 4608, 10)),
            ("rtx5070.toml", 48, 48, (1536, 6144, 4608, 8)),
            ("rtx5060ti_16gb.toml", 36, 32, (1536, 4608, 4096, 6)),
            ("rtx5060ti_8gb.toml", 36, 32, (1536, 4608, 4096, 6)),
        ] {
            let got = efficiency_geometry_and_swizzle_for_device(sms, l2_mb * MIB);
            assert_eq!(got, expected, "{profile}");
            let row = readme
                .lines()
                .find(|l| l.starts_with(&format!("| `{profile}`")))
                .unwrap_or_else(|| panic!("README row for {profile}"));
            let (m, n, k, swz) = got;
            let cell = format!("`{m}x{n}x{k}` (`swz={swz}`)");
            assert!(row.contains(&cell), "{profile} README row lacks {cell}");
        }
    }

    #[test]
    fn efficiency_geometry_fits_within_l2_budget_for_all_skus() {
        use fp8_protocol::sku::{L2ResidencyTier, SkuProfile};
        const MIB: usize = 1024 * 1024;
        for (sms, l2_mb, expected) in [
            (170i32, 96usize, (3840i32, 13056i32, 4096i32)),
            (84, 64, (2048, 8064, 4608)),
            (70, 48, (1792, 6400, 4608)),
            (48, 48, (1536, 6144, 4608)),
            (36, 32, (1536, 4608, 4096)),
        ] {
            let (m, n, k) = efficiency_geometry_for_device(sms, l2_mb * MIB);
            assert_eq!((m, n, k), expected);
            assert_eq!(m % 256, 0);
            assert_eq!(n % 128, 0);
            assert_eq!(k % 128, 0);
            assert_eq!(((m / 256) * (n / 128)) % sms, 0);
            let tier =
                SkuProfile::classify_l2_residency(m as usize, n as usize, k as usize, l2_mb * MIB);
            assert!(
                matches!(
                    tier,
                    L2ResidencyTier::FullAb | L2ResidencyTier::TierS | L2ResidencyTier::TierA
                ),
                "efficiency geometry {m}x{n}x{k} on {sms} SMs / {l2_mb} MiB fell into {tier:?}"
            );
        }

        // Verify A/B shape candidate sets cover all 5 SM tiers cleanly with zero K=2048 entries and
        // no swz=17 outside the RTX 5090 R4-07 geometries (K=3584 is the RTX 5060 Ti Tier-S
        // candidate, Task 1D).
        for (sms, l2_mb) in [(170, 96), (84, 64), (70, 48), (48, 48), (36, 32)] {
            let cands = build_shape_candidates(sms, l2_mb * MIB, false, false);
            assert!(cands.iter().all(|c| c.k >= 3584
                && (c.swizzle != 17
                    || (sms == 170
                        && R4_07_RTX5090_CANDIDATES.contains(&(c.m, c.n, c.k, c.swizzle))))));
            assert!(cands.iter().all(|c| ((c.m / 256) * (c.n / 128)) % sms == 0));
        }
        assert!(
            build_shape_candidates(170, 96 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (4096, 10880, 5120, 5))
        );
        assert!(
            build_shape_candidates(170, 96 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (4352, 10240, 5120, 8))
        );
        assert!(
            build_shape_candidates(170, 96 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (2560, 13056, 4608, 6))
        );
        assert!(
            build_shape_candidates(84, 64 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (3072, 7168, 5120, 7))
        );
        assert!(
            build_shape_candidates(70, 48 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (2560, 5376, 5120, 7))
        );
        assert!(
            build_shape_candidates(48, 48 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (2048, 5376, 5120, 6))
        );
        assert!(
            build_shape_candidates(36, 32 * MIB, false, false)
                .iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (1536, 3840, 5120, 6))
        );
    }

    #[test]
    fn vmin_knee_detection_and_guardband_offset_behave_as_specified() {
        // Power drop >= 1.5W -> still descending V/f curve (not knee yet).
        assert!(!detect_vmin_knee(320.0, 315.0));
        assert!(!detect_vmin_knee(320.0, 318.5));
        // Power drop < 1.5W or flat/rising -> hit V_min knee.
        assert!(detect_vmin_knee(320.0, 318.6));
        assert!(detect_vmin_knee(320.0, 320.0));
        assert!(detect_vmin_knee(320.0, 321.0));
        // Invalid/zero readings -> false.
        assert!(!detect_vmin_knee(0.0, 300.0));
        assert!(!detect_vmin_knee(f64::NAN, 300.0));

        // Permanent guardband: -30 MHz normal, -60 MHz fault, clamped >= 0.
        assert_eq!(apply_guardband_offset(240, false), 210);
        assert_eq!(apply_guardband_offset(240, true), 180);
        assert_eq!(apply_guardband_offset(30, false), 0);
        assert_eq!(apply_guardband_offset(45, true), 0);
        assert_eq!(apply_guardband_offset(0, true), 0);
    }

    #[test]
    fn vf_frontier_ceiling_anchor_tracking_and_xbar_crossover_helpers_behave_as_specified() {
        // Clock-band V/f offset ceilings + NVML max clamp.
        // Every clock band (+480 / +390 / +300) is capped at autotune's +210 MHz.
        assert_eq!(vf_frontier_offset_ceiling(Some(1725), None), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(2000), None), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(2100), None), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(2400), None), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(2600), None), 210);
        assert_eq!(vf_frontier_offset_ceiling(None, None), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(1725), Some(420)), 210);
        assert_eq!(vf_frontier_offset_ceiling(Some(1725), Some(120)), 120);

        // Anchor tracking: genuine >= 0.5% J/TF drop with SM clock in ±30 MHz band advances anchor;
        // plateau (< 0.5% drop) or throttled SM clock (> 30 MHz drop) does NOT advance anchor.
        let e0 = eval_vf_step_improvement(Some(1950), 1945.0, 460.0, 600.0, None);
        assert!(e0.improved && e0.clock_within_band);
        let anchor0 = e0.j_per_tf.unwrap();
        // -2% J/TF drop -> improved
        let e1 = eval_vf_step_improvement(Some(1950), 1940.0, 450.0, 600.0, Some(anchor0));
        assert!(e1.improved);
        // Only -0.2% J/TF drop -> plateau (no overshoot!)
        let e_flat = eval_vf_step_improvement(Some(1950), 1940.0, 449.1, 600.0, e1.j_per_tf);
        assert!(!e_flat.improved);
        // Throttled SM clock (-60 MHz below target) -> rejected even if power dropped
        let e_throt = eval_vf_step_improvement(Some(1950), 1890.0, 410.0, 580.0, e1.j_per_tf);
        assert!(!e_throt.clock_within_band && !e_throt.improved);

        // XBAR brackets & 15 MHz snap & loss calculation across all 5 SKU tiers.
        const MIB: usize = 1024 * 1024;
        assert_eq!(xbar_bracket_for_sku(170, 96 * MIB), (1350, 2160));
        assert_eq!(xbar_bracket_for_sku(84, 64 * MIB), (1500, 2400));
        assert_eq!(xbar_bracket_for_sku(70, 48 * MIB), (1500, 2340));
        assert_eq!(xbar_bracket_for_sku(48, 48 * MIB), (1500, 2460));
        assert_eq!(
            xbar_bracket_for_sku(36, 32 * MIB),
            (1500, RTX5060TI_P3_SM_CEILING_MHZ)
        );
        assert_eq!(snap_15mhz(1755), 1755);
        assert_eq!(snap_15mhz(1750), 1755);
        assert_eq!(snap_15mhz(1747), 1740);
        let loss = compute_xbar_loss_pct(600.0, 1950.0, 585.0, 1950.0).unwrap();
        assert!((loss - 2.5).abs() < 1e-6);

        // Fail-closed core-offset restoration guard.
        assert!(!can_safely_apply_core_offset(None));
        assert!(can_safely_apply_core_offset(Some(0)));
    }

    #[test]
    fn vf_profile_v2_roundtrips_loads_v1_compat_and_persists_stepdown() {
        let tmp_v2 =
            std::env::temp_dir().join(format!("fp8_vf_v2_test_{}.toml", std::process::id()));
        let v2 = VfProfileV2 {
            schema_version: VF_PROFILE_SCHEMA_VERSION,
            gpu: VfGpuIdentity {
                pci_bus_id: "00000000:01:00.0".into(),
                gpu_uuid: Some("GPU-11112222-3333-4444-5555-666677778888".into()),
                gpu_name: "NVIDIA GeForce RTX 5090".into(),
                vbios_version: Some("98.02.2E.00.01".into()),
                driver_version: Some("595.45.04".into()),
            },
            xbar: Some(VfXbarSection {
                p3_mem_clock_mhz: 7001,
                max_mem_clock_mhz: 14001,
                knee_sm_clock_mhz: 1725,
                max_loss_pct: 3.0,
                measured_loss_pct_at_knee: 1.85,
            }),
            profiles: VfProfilesMap {
                efficiency: Some(VfPresetEntry {
                    geometry: "3840x13056x4608".into(),
                    stages: 3,
                    blocks_per_sm: 1,
                    power_limit_w: Some(400),
                    core_clock_mhz: Some(1725),
                    core_offset_mhz: 360,
                    mem_clock_mhz: Some(7001),
                    allow_unlocked_high_offset: false,
                    calibrated_temp_c: Some(58.0),
                    thermal_derate_mhz_per_c: 1.5,
                    measured_tflops: 532.0,
                    measured_watts: 340.0,
                    measured_tf_per_w: 1.5647,
                    verified_b200_fulldie: true,
                    backoff_events: 0,
                    last_fault_sm_mask: None,
                    widened_soak_macs: 0.0,
                    calibrated_at_unix_s: None,
                }),
                balanced: None,
                max: None,
            },
        };
        v2.save_to_path(&tmp_v2).unwrap();
        let loaded = VfProfileV2::load_from_path(&tmp_v2).unwrap();
        assert_eq!(loaded, v2);
        let (slot, eff) = loaded.select_preset("efficiency").unwrap();
        assert_eq!(slot, "efficiency");
        assert_eq!(eff.core_offset_mhz, 360);

        // Runtime SDC backoff stepdown transparently updates v2 in place!
        VfProfile::persist_stepdown_at_path(
            &tmp_v2,
            Some("efficiency"),
            345,
            None,
            Some("0x40".into()),
        )
        .unwrap();
        let after = VfProfileV2::load_from_path(&tmp_v2).unwrap();

        // R2 W1-c5: a step-down only touches the running slot.
        let mut dual = after.clone();
        let mut bal = after.profiles.efficiency.clone().unwrap();
        bal.geometry = "4096x10880x5120".into();
        bal.core_clock_mhz = Some(1950);
        bal.core_offset_mhz = 300;
        bal.mem_clock_mhz = None;
        bal.backoff_events = 0;
        bal.last_fault_sm_mask = None;
        dual.profiles.balanced = Some(bal);
        dual.save_to_path(&tmp_v2).unwrap();
        let r =
            VfProfile::persist_stepdown_at_path(&tmp_v2, Some("balanced"), 285, Some(1935), None)
                .unwrap();
        assert!(r.is_some());
        let iso = VfProfileV2::load_from_path(&tmp_v2).unwrap();
        let (e, b) = (
            iso.profiles.efficiency.as_ref().unwrap(),
            iso.profiles.balanced.as_ref().unwrap(),
        );
        assert_eq!(
            (b.core_offset_mhz, b.core_clock_mhz, b.backoff_events),
            (285, Some(1935), 1)
        );
        // Efficiency keeps its own offset, clock and fault history.
        assert_eq!(
            (e.core_offset_mhz, e.core_clock_mhz, e.backoff_events),
            (345, Some(1725), 1)
        );
        assert_eq!(e.last_fault_sm_mask.as_deref(), Some("0x40"));
        // Unknown or missing slot: nothing is written.
        assert!(
            VfProfile::persist_stepdown_at_path(&tmp_v2, None, 0, Some(1200), None)
                .unwrap()
                .is_none()
        );
        assert!(
            VfProfile::persist_stepdown_at_path(&tmp_v2, Some("max"), 0, Some(1200), None)
                .unwrap()
                .is_none()
        );
        assert_eq!(VfProfileV2::load_from_path(&tmp_v2).unwrap(), iso);
        let _ = std::fs::remove_file(&tmp_v2);
        assert_eq!(after.schema_version, 2);
        let eff_after = after.profiles.efficiency.as_ref().unwrap();
        assert_eq!(eff_after.core_offset_mhz, 345);
        assert_eq!(eff_after.backoff_events, 1);
        assert_eq!(eff_after.last_fault_sm_mask.as_deref(), Some("0x40"));

        // Legacy v1 file transparently lifts into v2.
        let tmp_v1 =
            std::env::temp_dir().join(format!("fp8_vf_v1_compat_{}.toml", std::process::id()));
        let v1 = VfProfile {
            pci_bus_id: "00000000:01:00.0".into(),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            core_clock_mhz: 1950,
            core_offset_mhz: 240,
            mem_clock_mhz: Some(7001),
            measured_tflops: 520.0,
            measured_watts: 340.0,
            measured_tf_per_w: 1.529,
            verified_b200: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
        };
        v1.save_to_path(&tmp_v1).unwrap();
        let lifted = VfProfileV2::load_from_path(&tmp_v1).unwrap();
        let _ = std::fs::remove_file(&tmp_v1);
        assert_eq!(lifted.schema_version, 2);
        let (_, e) = lifted.select_preset("efficiency").unwrap();
        assert_eq!(e.core_offset_mhz, 240);
        assert!(e.verified_b200_fulldie);
    }

    #[test]
    fn vf_profile_roundtrips_toml_and_sanitizes_pci_filename() {
        assert_eq!(
            VfProfile::sanitize_pci_for_filename("0000:01:00.0"),
            "00000000_01_00_0"
        );
        let prof = VfProfile {
            pci_bus_id: "00000000:01:00.0".into(),
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            core_clock_mhz: 2100,
            core_offset_mhz: 180,
            mem_clock_mhz: Some(7001),
            measured_tflops: 398.5,
            measured_watts: 285.2,
            measured_tf_per_w: 1.3973,
            verified_b200: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
        };
        let tmp = std::env::temp_dir().join(format!("fp8_vf_test_{}.toml", std::process::id()));
        prof.save_to_path(&tmp).unwrap();
        let loaded = VfProfile::load_from_path(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded, prof);
    }

    #[test]
    fn m11_power_limit_modification_refused_when_original_unknown() {
        assert!(!can_safely_apply_power_limit(None));
        assert!(can_safely_apply_power_limit(Some(450_000)));

        if let Some(session) = NvmlSession::try_open()
            && let Ok(info) = get_device_info(0)
            && let Ok(handle) =
                session.device_by_pci_bus_id(&normalize_pci_bus_id(&info.pci_bus_id))
        {
            let mut guard = ClockGuard {
                session: &session,
                handle,
                orig_power_limit_mw: None,
                orig_core_offset_mhz: None,
                touched_power: false,
                touched_gpu_clock: false,
                touched_mem_clock: false,
                touched_offset: false,
                boost_guard: BoostGuard,
                applied_offset_mhz: None,
                applied_lgc_mhz: None,
                gpu_lock_full: false,
                applied_lmc_mhz: None,
                l2_resident_shape: false,
                widen: false,
                external_vf: crate::lact::ExternalVfState::default(),
                override_external_vf: false,
                pci_bus_id: String::new(),
            };
            assert!(guard.apply_power_limit_w(450).is_err());
            assert!(!guard.touched_power);
            // The actuator refuses +300 MHz (above autotune's cap) before any NVML call.
            let err = guard.apply_core_offset_mhz(300).unwrap_err();
            assert!(format!("{err:#}").contains("+210 MHz"), "{err:#}");
            assert!(!guard.touched_offset);
        }
    }

    /// Tune policy (2026-11-27): no autotune path applies a core offset above +210 MHz,
    /// with or without an lgc cap, and the old opt-in no longer lifts the cap: the sweep plan,
    /// the ClockGuard actuator and the V/f frontier ceiling all hold it.
    #[test]
    fn autotune_never_applies_core_offset_above_210() {
        // Sweep plan (`--core-offsets-mhz`), whatever `--core-clocks-mhz` says.
        assert!(validate_offset_sweep_plan(&[Some(300)]).is_err());
        assert!(validate_offset_sweep_plan(&[Some(211)]).is_err());
        assert!(validate_offset_sweep_plan(&[Some(0), Some(150), Some(330)]).is_err());
        let probe_c: Vec<Option<i32>> = [0, 90, 150, 180, 210].into_iter().map(Some).collect();
        assert!(validate_offset_sweep_plan(&probe_c).is_ok());
        assert!(validate_offset_sweep_plan(&[None]).is_ok());
        assert!(validate_offset_sweep_plan(&[Some(-60)]).is_ok());
        // Actuator.
        let g = BoostGuard;
        for off in [211, 300, 330, 390, 450, 480, 600] {
            assert!(g.check_offset(off).is_err(), "{off}");
        }
        for off in [-90, 0, 180, 210] {
            assert!(g.check_offset(off).is_ok(), "{off}");
        }
        // V/f frontier search ceilings: every clock band, with and without an NVML range.
        for lgc in [
            None,
            Some(1500),
            Some(1725),
            Some(2000),
            Some(2100),
            Some(2400),
            Some(2950),
        ] {
            for nvml_max in [None, Some(150), Some(420), Some(1000)] {
                let ceil = vf_frontier_offset_ceiling(lgc, nvml_max);
                assert!(ceil <= 210, "lgc={lgc:?} nvml_max={nvml_max:?} ceil={ceil}");
            }
        }
        assert_eq!(vf_frontier_offset_ceiling(Some(1725), Some(150)), 150);
        assert_eq!(vf_frontier_offset_ceiling(None, None), 210);
    }

    /// Widened ladder (2026-11-28): +30 MHz to +210, then +25 MHz steps ending on the band
    /// cap; band caps only with --widen AND an SM clock cap <= 2,550 MHz.
    #[test]
    fn widened_ladder_steps_ceilings_knee_and_stepback() {
        let mut ladder = vec![0];
        while let Some(n) = next_frontier_offset(*ladder.last().unwrap(), 540) {
            ladder.push(n);
        }
        assert_eq!(&ladder[..9], &[0, 30, 60, 90, 120, 150, 180, 210, 235]);
        assert_eq!(*ladder.last().unwrap(), 540);
        assert_eq!(ladder[ladder.len() - 2], 535);
        // Base ceiling: unchanged behaviour (no partial step past a non-multiple ceiling).
        assert_eq!(next_frontier_offset(180, 200), None);
        assert_eq!(next_frontier_offset(210, 210), None);
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(1717), None, true),
            800
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(1942), None, true),
            800
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(2400), None, true),
            800
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(None, None, true),
            210,
            "never uncapped"
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(2877), None, true),
            210
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(1717), Some(450), true),
            450
        );
        assert_eq!(
            vf_frontier_offset_ceiling_widened(Some(1717), None, false),
            210
        );
        // V_min knee: < 1.5 W saved on each of the last two steps.
        assert!(!widened_vmin_knee(&[450.0, 447.0]));
        assert!(!widened_vmin_knee(&[450.0, 447.0, 446.0]));
        assert!(widened_vmin_knee(&[450.0, 447.0, 446.0, 445.2]));
        assert!(!widened_vmin_knee(&[450.0, 449.0, 447.0]));
        // Step back 50 MHz from the first failure.
        assert_eq!(widened_candidate_offset(510, Some(535)), 485);
        assert_eq!(widened_candidate_offset(480, Some(535)), 480);
        assert_eq!(widened_candidate_offset(535, Some(535)), 485);
        assert_eq!(widened_candidate_offset(485, None), 485);
        // Soak size: 4.0e16 MACs (not the draft's 4.0e13).
        assert_eq!(WIDENED_SOAK_MIN_MACS, 4.0e16);
        let per_call = layer_b_soak_macs_per_call(4096, 10880, 5120);
        assert!(
            (per_call - 9.1268e11).abs() / 9.1268e11 < 1e-3,
            "{per_call}"
        );
        assert!(!widened_soak_complete(4.0e13));
        assert!(widened_soak_complete(per_call * 43_828.0));
    }

    /// Actuator: a widened offset needs --widen and the SM clock cap in effect; the cap can
    /// never be released under it.
    #[test]
    fn boost_guard_allows_widened_offsets_only_under_a_clock_cap() {
        let g = BoostGuard;
        assert!(g.check_offset_under(530, Some(2400), true).is_ok());
        assert!(g.check_offset_under(800, Some(2400), true).is_ok());
        assert!(g.check_offset_under(801, Some(2400), true).is_err());
        assert!(g.check_offset_under(600, Some(1725), true).is_ok());
        assert!(g.check_offset_under(530, None, true).is_err(), "uncapped");
        assert!(g.check_offset_under(530, Some(2877), true).is_err());
        assert!(
            g.check_offset_under(530, Some(2400), false).is_err(),
            "no --widen"
        );
        assert!(g.check_offset_under(210, None, false).is_ok());
        assert!(
            validate_offset_sweep_plan(&[Some(330)]).is_err(),
            "manual sweeps stay at +210"
        );
    }

    fn widened_entry(offset: i32, clk: Option<u32>, macs: f64, cal: Option<u64>) -> VfPresetEntry {
        VfPresetEntry {
            geometry: "3840x13056x4096".into(),
            stages: 3,
            blocks_per_sm: 1,
            power_limit_w: None,
            core_clock_mhz: clk,
            core_offset_mhz: offset,
            mem_clock_mhz: None,
            allow_unlocked_high_offset: false,
            calibrated_temp_c: Some(60.0),
            thermal_derate_mhz_per_c: 1.5,
            measured_tflops: 547.0,
            measured_watts: 350.0,
            measured_tf_per_w: 1.56,
            verified_b200_fulldie: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
            widened_soak_macs: macs,
            calibrated_at_unix_s: cal,
        }
    }

    #[test]
    fn widened_qualification_gates_soak_cap_identity_and_age() {
        let now = 1_800_000_000u64;
        let ok = widened_entry(510, Some(1717), 4.1e16, Some(now - 3600));
        assert!(widened_qualification(&ok, false, now).is_ok());
        assert!(
            widened_qualification(&ok, true, now).is_err(),
            "driver/VBIOS change"
        );
        let short = widened_entry(510, Some(1717), 4.0e13, Some(now));
        assert!(
            widened_qualification(&short, false, now)
                .unwrap_err()
                .contains("MACs")
        );
        let uncapped = widened_entry(510, None, 4.1e16, Some(now));
        assert!(widened_qualification(&uncapped, false, now).is_err());
        let old = widened_entry(
            510,
            Some(1717),
            4.1e16,
            Some(now - WIDENED_QUAL_TTL_SECS - 1),
        );
        assert!(widened_qualification(&old, false, now).is_err());
        let mut faulty = ok.clone();
        faulty.backoff_events = 3;
        assert!(widened_qualification(&faulty, false, now).is_err());
        let base = widened_entry(180, Some(1717), 0.0, None);
        assert!(
            widened_qualification(&base, false, now).is_err(),
            "not a widened entry"
        );
        // Old TOML without the new keys still loads (serde defaults).
        let toml_old = "geometry = \"a\"\ncore_offset_mhz = 180\nmeasured_tflops = 1.0\nmeasured_watts = 1.0\nmeasured_tf_per_w = 1.0\nverified_b200_fulldie = true\n";
        let e: VfPresetEntry = toml::from_str(toml_old).unwrap();
        assert_eq!((e.widened_soak_macs, e.calibrated_at_unix_s), (0.0, None));
    }

    /// R3-07 §5 / R4-07 §5 with the measured P0 points (Tier-S 3840x13056x4096): P3 wins at
    /// 1,717 MHz and loses at 1,942 MHz at equal TH/s; P3 is never armed above the knee or
    /// uncapped.
    #[test]
    fn xbar_iso_throughput_knee_rule_matches_measured_p1_p3_points() {
        let slope = p1_power_slope_w_per_ths((274.73, 363.6), (314.07, 440.4));
        assert!((slope - 1.952).abs() < 0.01, "{slope}");
        // 1,717 MHz: P1 274.73 TH/s 363.6 W vs P3 273.44 TH/s 354.2 W, loss 0.47 %.
        assert!(xbar_p3_accepted(
            (274.73, 363.6),
            (273.44, 354.2),
            slope,
            0.47,
            3.0
        ));
        // 1,942 MHz: P1 314.07 / 440.4 vs P3 286.49 / 395.2 (equal-clock TH/W looks better).
        assert!(!xbar_p3_accepted(
            (314.07, 440.4),
            (286.49, 395.2),
            slope,
            8.78,
            3.0
        ));
        // Margin and the 2 % loss guard.
        assert!(!xbar_p3_accepted(
            (300.0, 400.0),
            (300.0, 398.5),
            slope,
            0.0,
            3.0
        ));
        assert!(!xbar_p3_accepted(
            (300.0, 400.0),
            (294.0, 380.0),
            slope,
            2.1,
            3.0
        ));
        assert_eq!(
            p1_power_slope_w_per_ths((300.0, 400.0), (300.5, 450.0)),
            XBAR_DEFAULT_P1_SLOPE_W_PER_THS
        );
        assert!(p3_arm_allowed(Some(1710), Some(1785)));
        assert!(!p3_arm_allowed(Some(1942), Some(1785)));
        assert!(!p3_arm_allowed(None, Some(1785)));
        assert!(!p3_arm_allowed(None, None));
        assert!(p3_arm_allowed(Some(1717), None));
    }

    /// The frontier loop's anchor / patience bookkeeping over measured steps
    /// `(offset, TF/s, W, mean SM MHz)`: returns (knee anchor, per-step improved).
    fn ladder_anchor(
        objective: AutotuneObjective,
        lgc: Option<u32>,
        limit_w: Option<f64>,
        steps: &[(i32, f64, f64, f64)],
        power_aware: bool,
    ) -> (Option<i32>, Vec<bool>) {
        let (mut anchor_j, mut anchor_tf, mut anchor_off) = (None, None, None);
        let mut zero = None;
        let mut misses = 0;
        let mut improved = Vec::new();
        for &(off, tf, w, sm) in steps {
            if off == 0 {
                zero = Some((tf, sm));
            }
            let widened = off > MAX_AUTOTUNE_CORE_OFFSET_MHZ;
            let e = if power_aware {
                let metric = vf_knee_metric(objective, vf_step_power_limited(w, limit_w, None));
                eval_vf_step_power_aware(metric, lgc, sm, w, tf, anchor_j, anchor_tf, zero, widened)
            } else {
                eval_vf_step_improvement_with_anchor(lgc, sm, w, tf, anchor_j, zero, widened)
            };
            improved.push(e.improved);
            if e.improved {
                anchor_off = Some(off);
                anchor_j = e.j_per_tf;
                anchor_tf = Some(tf);
                misses = 0;
            } else {
                anchor_off.get_or_insert(off);
                misses += 1;
                if misses >= VF_KNEE_PATIENCE_STEPS {
                    break;
                }
            }
        }
        (anchor_off, improved)
    }

    /// The 2026-11-30 Max run (OQ-033): `--objective throughput --core-clocks-mhz 2550`, memory
    /// locked at 7,001 (so the SM clock is a full lock at 2,550 it cannot reach), 600 W limit.
    const OQ033_MAX_LADDER: [(i32, f64, f64, f64); 6] = [
        (0, 730.69, 600.6, 2320.5),
        (30, 731.54, 600.2, 2331.4),
        (60, 732.67, 599.9, 2329.5),
        (90, 733.97, 600.2, 2332.0),
        (120, 735.82, 600.4, 2341.2),
        (150, 737.48, 600.4, 2340.1),
    ];

    /// OQ-033: the old rule never counts a step as improving at the power limit (the clock sits
    /// 210-230 MHz under the 2,550 target, clock_ok=false), so the anchor stays at +0 and the
    /// guardband lands on +0. The power-aware rule takes every step and anchors at +150.
    #[test]
    fn power_limited_max_ladder_is_judged_on_tf_gain() {
        let ladder = &OQ033_MAX_LADDER;
        let run =
            |objective, aware| ladder_anchor(objective, Some(2550), Some(600.0), ladder, aware);
        let (old_anchor, old) = run(AutotuneObjective::Throughput, false);
        assert_eq!(old_anchor, Some(0));
        assert!(old.iter().all(|i| !i), "{old:?}");
        assert_eq!(apply_guardband_offset(old_anchor.unwrap(), false), 0);

        let (anchor, new) = run(AutotuneObjective::Throughput, true);
        assert!(new.iter().all(|i| *i), "{new:?}");
        assert_eq!(anchor, Some(150));
        // Same with the efficiency objective: the steps are at the power limit.
        let (anchor, _) = run(AutotuneObjective::Efficiency, true);
        assert_eq!(anchor, Some(150));
        // Each step's J/TF dropped only 0.1-0.25 %: the J/TF rule alone would not move either.
        let e = eval_vf_step_power_aware(
            VfKneeMetric::JPerTf,
            None,
            2331.4,
            600.2,
            731.54,
            Some(600.6 / 730.69),
            Some(730.69),
            None,
            false,
        );
        assert!(!e.improved);
    }

    #[test]
    fn power_limited_detection_uses_the_limit_and_the_power_cap_reason() {
        let cap = crate::nvml::NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP;
        assert!(vf_step_power_limited(600.4, Some(600.0), None));
        assert!(vf_step_power_limited(588.5, Some(600.0), None));
        assert!(!vf_step_power_limited(587.0, Some(600.0), None));
        assert!(!vf_step_power_limited(420.7, Some(500.0), None));
        assert!(vf_step_power_limited(420.7, Some(500.0), Some(cap)));
        assert!(!vf_step_power_limited(420.7, None, Some(0x1)));
        assert!(!vf_step_power_limited(f64::NAN, Some(600.0), None));
        assert_eq!(
            vf_knee_metric(AutotuneObjective::Efficiency, false),
            VfKneeMetric::JPerTf
        );
        assert_eq!(
            vf_knee_metric(AutotuneObjective::Efficiency, true),
            VfKneeMetric::TfGain
        );
        assert_eq!(
            vf_knee_metric(AutotuneObjective::Throughput, false),
            VfKneeMetric::TfGain
        );
    }

    /// Below the power limit with the efficiency objective nothing changes: J/TF with the
    /// +-30 MHz clock band (a throttled clock is still rejected).
    #[test]
    fn below_the_power_limit_efficiency_keeps_the_j_per_tf_rule() {
        let lgc = Some(1942);
        let a = 420.0 / 640.0;
        let metric = vf_knee_metric(
            AutotuneObjective::Efficiency,
            vf_step_power_limited(410.0, Some(500.0), None),
        );
        assert_eq!(metric, VfKneeMetric::JPerTf);
        let step = |sm, w, tf| {
            eval_vf_step_power_aware(metric, lgc, sm, w, tf, Some(a), Some(640.0), None, false)
        };
        let e = step(1940.0, 410.0, 640.0);
        assert!(e.improved && e.clock_within_band);
        let e = step(1880.0, 400.0, 630.0);
        assert!(!e.clock_within_band && !e.improved);
        let e = step(1940.0, 419.5, 641.0);
        assert!(!e.improved, "0.5 % J/TF threshold");
    }

    #[test]
    fn tf_gain_rule_edges() {
        let m = VfKneeMetric::TfGain;
        let lgc = Some(2550);
        let (aj, at) = (Some(600.0 / 737.0), Some(737.0));
        // A clock above the cap fails the check (the cap does not hold).
        let e = eval_vf_step_power_aware(m, lgc, 2600.0, 600.0, 745.0, aj, at, None, false);
        assert!(!e.clock_within_band && !e.improved);
        // Flat TF/s at flat watts: no improvement (the patience counter runs).
        let e = eval_vf_step_power_aware(m, lgc, 2340.0, 600.0, 737.3, aj, at, None, false);
        assert!(!e.improved);
        // Off the power limit: TF/s held, watts down 2 %: improved (the undervolt now saves power).
        let e = eval_vf_step_power_aware(m, lgc, 2290.0, 588.0, 736.6, aj, at, None, false);
        assert!(e.improved, "{e:?}");
        // TF/s down 0.5 % even with fewer watts: not improved under TfGain.
        let e = eval_vf_step_power_aware(m, lgc, 2290.0, 560.0, 733.3, aj, at, None, false);
        assert!(!e.improved);
        // Widened band: any TF/s gain advances.
        let e = eval_vf_step_power_aware(m, lgc, 2345.0, 600.0, 737.2, aj, at, None, true);
        assert!(e.improved);
        let e = eval_vf_step_power_aware(m, lgc, 2345.0, 600.0, 737.2, aj, at, None, false);
        assert!(!e.improved, "base band needs 0.1 %");
        // The 5 % stretch hard stop still wins.
        let e = eval_vf_step_power_aware(
            m,
            lgc,
            2340.0,
            600.0,
            745.0,
            aj,
            at,
            Some((800.0, 2340.0)),
            true,
        );
        assert!(e.stretched && !e.improved, "{e:?}");
        // First step (no anchor) always anchors.
        let e = eval_vf_step_power_aware(m, lgc, 2320.0, 600.6, 730.69, None, None, None, false);
        assert!(e.improved);
    }

    /// The summary reports the kept (guardbanded) point, not the best raw ladder row: the
    /// 2026-11-30 Max log printed +150 / 737.48 TF/s while the run kept +0 / 727.59 TF/s.
    #[test]
    fn best_verified_summary_reports_the_kept_point() {
        let row = |off: i32, tf: f64, notes: &str| AutotuneResult {
            m: 3840,
            n: 13056,
            k: 4096,
            core_clock_mhz: Some(2550),
            core_offset_mhz: Some(off),
            mem_clock_mhz: Some(7001),
            effective_tflops: tf,
            avg_power_w: 600.5,
            tflops_per_watt: tf / 600.5,
            verified_b200: true,
            notes: notes.into(),
            ..Default::default()
        };
        // Sorted by the throughput objective: the raw step comes first.
        let results = vec![
            row(150, 737.48, VF_FRONTIER_STEP_NOTE),
            row(0, 727.59, "vf_frontier_guardbanded_from_anchor_0MHz"),
        ];
        let kept = fallback_vf_entry(&results).unwrap();
        assert_eq!(kept.core_offset_mhz, 0);
        let line = best_verified_line(AutotuneObjective::Throughput, &kept, false);
        assert!(
            line.contains("727.59 TF/s") && line.contains("offset=+0 MHz"),
            "{line}"
        );
        assert!(line.contains("kept, not saved"), "{line}");
        assert!(!line.contains("737.48"), "{line}");
        assert_eq!(
            best_raw_frontier_step(&results).map(|r| r.core_offset_mhz),
            Some(Some(150))
        );
        // Only raw steps verified: nothing is kept.
        assert!(fallback_vf_entry(&results[..1]).is_none());
    }

    #[test]
    fn throughput_runs_keep_the_faster_guardband_point() {
        let mut slow = widened_entry(150, Some(2550), 0.0, None);
        slow.measured_tflops = 730.0;
        slow.measured_tf_per_w = 1.25;
        let mut fast = slow.clone();
        fast.measured_tflops = 748.0;
        fast.measured_tf_per_w = 1.24;
        assert!(vf_entry_beats(AutotuneObjective::Throughput, &fast, &slow));
        assert!(!vf_entry_beats(AutotuneObjective::Efficiency, &fast, &slow));
    }

    #[test]
    fn stretch_guard_rejects_a_stretched_step_and_widened_steps_accept_small_gains() {
        let anchor0 = Some((547.0, 1717.0));
        let e = eval_vf_step_improvement_with_anchor(
            Some(1725),
            1717.0,
            340.0,
            538.0,
            Some(0.64),
            anchor0,
            false,
        );
        // 1.6 % per-MHz loss with a better J/TF: flagged, but it still improves (OQ-028).
        assert!(e.stretched && e.improved, "{e:?}");
        // Past the 5 % hard stop it never improves.
        let e = eval_vf_step_improvement_with_anchor(
            Some(1725),
            1717.0,
            300.0,
            515.0,
            Some(0.64),
            anchor0,
            false,
        );
        assert!(e.stretched && !e.improved, "{e:?}");
        // Widened: a 0.2 % J/TF gain advances the anchor (the watts knee stops the ladder).
        let a = 350.0 / 547.0;
        let e = eval_vf_step_improvement_with_anchor(
            Some(1725),
            1717.0,
            349.3,
            547.0,
            Some(a),
            anchor0,
            true,
        );
        assert!(e.improved && !e.stretched, "{e:?}");
        let e = eval_vf_step_improvement_with_anchor(
            Some(1725),
            1717.0,
            349.3,
            547.0,
            Some(a),
            anchor0,
            false,
        );
        assert!(!e.improved, "base band keeps the 0.5 % threshold");
    }

    /// D12 preflight: only runs that write are refused; overrides pass.
    #[test]
    fn d12_preflight_refuses_offset_and_mem_writes_over_lact_unless_overridden() {
        let curve = crate::lact::ExternalVfState {
            curve: crate::lact::CurveState::Active { nonzero_points: 91 },
            mem_offset_active: true,
            profile: Some("FP8 Max".into()),
            ..Default::default()
        };
        assert!(validate_external_vf_autotune_plan(&curve, true, false, false).is_err());
        assert!(validate_external_vf_autotune_plan(&curve, false, true, false).is_err());
        assert!(
            validate_external_vf_autotune_plan(&curve, false, false, false).is_ok(),
            "applies nothing"
        );
        assert!(validate_external_vf_autotune_plan(&curve, true, true, true).is_ok());
        let none = crate::lact::ExternalVfState::default();
        assert!(validate_external_vf_autotune_plan(&none, true, true, false).is_ok());
    }

    /// R2 W1-c6: monotone actuation and the actuator-level memory-lock guard.
    #[test]
    fn monotone_actuation_and_mem_lock_guard() {
        use ActuationOrder::*;
        // (1545 MHz, +420) -> (1905 MHz, 0): the offset drops first, so +420 never runs at 1905.
        assert_eq!(actuation_order(Some(420), Some(0)), OffsetThenClock);
        // Raising the offset (or keeping it): move the cap first.
        assert_eq!(actuation_order(Some(0), Some(420)), ClockThenOffset);
        assert_eq!(actuation_order(Some(150), Some(150)), ClockThenOffset);
        // No offset change requested, or unknown current offset.
        assert_eq!(actuation_order(Some(300), None), ClockThenOffset);
        assert_eq!(actuation_order(None, Some(0)), ClockThenOffset);

        // The < 2,500 MHz ban and the fail-closed display guard, at the actuator.
        let ok = |mhz, disp| check_mem_lock_allowed(mhz, disp, false, false);
        assert!(ok(7001, Some(false)).is_ok());
        assert!(ok(14001, Some(false)).is_ok());
        assert!(ok(810, Some(false)).is_err());
        assert!(ok(2499, Some(false)).is_err());
        assert!(ok(7001, Some(true)).is_err());
        assert!(ok(7001, None).is_err());
        // M3 (2026-12-01): 810 only on an L2-resident shape under a full SM lock; never 405,
        // never with a display.
        assert!(check_mem_lock_allowed(810, Some(false), true, true).is_ok());
        assert!(check_mem_lock_allowed(810, Some(false), true, false).is_err());
        assert!(check_mem_lock_allowed(810, Some(false), false, true).is_err());
        assert!(check_mem_lock_allowed(405, Some(false), true, true).is_err());
        assert!(check_mem_lock_allowed(810, Some(true), true, true).is_err());
        let msg = format!(
            "{:#}",
            check_mem_lock_allowed(7001, Some(true), false, false).unwrap_err()
        );
        assert!(msg.contains("display"), "{msg}");

        // NVML offset rc fallthrough: report the real failure.
        use crate::nvml::{NVML_ERROR_NOT_SUPPORTED, NVML_SUCCESS, combine_offset_rcs};
        const NO_PERMISSION: u32 = 4;
        assert_eq!(combine_offset_rcs(Some(NVML_SUCCESS), None), Ok(()));
        assert_eq!(
            combine_offset_rcs(Some(NO_PERMISSION), Some(NVML_SUCCESS)),
            Ok(())
        );
        assert_eq!(
            combine_offset_rcs(Some(NO_PERMISSION), None),
            Err(NO_PERMISSION)
        );
        assert_eq!(
            combine_offset_rcs(Some(NO_PERMISSION), Some(NVML_ERROR_NOT_SUPPORTED)),
            Err(NO_PERMISSION)
        );
        assert_eq!(
            combine_offset_rcs(None, Some(NO_PERMISSION)),
            Err(NO_PERMISSION)
        );
        assert_eq!(
            combine_offset_rcs(None, None),
            Err(NVML_ERROR_NOT_SUPPORTED)
        );
    }

    /// M4: the hang watchdog (and ClockGuard) restore only what the run changed, never write
    /// a guessed offset or power limit, and move the offset in monotone order. OQ-032: a memory
    /// reset runs at offset 0 under an SM cap, the original offset last.
    #[test]
    fn restore_steps_cover_only_touched_settings_in_monotone_order() {
        use MemSwitchOp::*;
        use RestoreStep::{Clock as C, PowerLimitMw};
        let all = TOUCHED_POWER | TOUCHED_GPU_CLOCK | TOUCHED_MEM_CLOCK | TOUCHED_OFFSET;
        let tr = |touched, orig, applied, pl, sm, offset_writable| TuneRestore {
            touched,
            orig_core_offset_mhz: orig,
            applied_offset_mhz: applied,
            orig_power_limit_mw: pl,
            sm,
            offset_writable,
        };
        // A sweep without --apply-clocks changes nothing, so nothing is restored: an external
        // LACT profile stays as it is.
        assert_eq!(
            restore_steps(tr(
                0,
                Some(200),
                Some(200),
                Some(600_000),
                SmLock::Released,
                true
            )),
            vec![]
        );
        // Autotune raised the offset 0 -> +180 under a full lock with memory locked: offset 0
        // first, the lock becomes a cap, memory reset, SM release.
        assert_eq!(
            restore_steps(tr(
                all,
                Some(0),
                Some(180),
                Some(600_000),
                SmLock::Full(1950),
                true
            )),
            vec![
                C(CoreOffset(0)),
                C(SmCap(1950)),
                C(MemReset),
                C(SmRelease),
                PowerLimitMw(600_000)
            ]
        );
        // The user ran +200 and autotune lowered it to 0: memory and SM first, then back up, so
        // +200 never runs under autotune's clock state.
        assert_eq!(
            restore_steps(tr(
                all,
                Some(200),
                Some(0),
                Some(600_000),
                SmLock::Full(1950),
                true
            )),
            vec![
                C(SmCap(1950)),
                C(MemReset),
                C(SmRelease),
                C(CoreOffset(200)),
                PowerLimitMw(600_000)
            ]
        );
        // Unknown originals are never replaced by a guess (no offset 0, no power write).
        assert_eq!(
            restore_steps(tr(all, None, None, None, SmLock::Cap(1950), false)),
            vec![C(MemReset), C(SmRelease)]
        );
        // Only the clock lock was touched.
        assert_eq!(
            restore_steps(tr(
                TOUCHED_GPU_CLOCK,
                Some(200),
                Some(200),
                Some(600_000),
                SmLock::Cap(1950),
                true
            )),
            vec![C(SmRelease)]
        );
        // OQ-032: the user's own +150 (never touched) is set to 0 around the memory reset and
        // put back; under a D12 external curve it is left alone.
        let mem_and_sm = TOUCHED_GPU_CLOCK | TOUCHED_MEM_CLOCK;
        assert_eq!(
            restore_steps(tr(
                mem_and_sm,
                Some(150),
                Some(150),
                None,
                SmLock::Full(2310),
                true
            )),
            vec![
                C(CoreOffset(0)),
                C(SmCap(2310)),
                C(MemReset),
                C(SmRelease),
                C(CoreOffset(150))
            ]
        );
        assert_eq!(
            restore_steps(tr(
                mem_and_sm,
                Some(0),
                Some(0),
                None,
                SmLock::Full(2310),
                false
            )),
            vec![C(SmCap(2310)), C(MemReset), C(SmRelease)]
        );
    }

    /// M4: one watchdog thread per process, and every watched call (not only `run_rounds`) is
    /// the watchdog's call in flight while it runs.
    #[test]
    fn hang_watchdog_is_a_process_singleton_and_sees_every_watched_call() {
        start_hang_watchdog("0000:01:00.0".into());
        start_hang_watchdog("0000:01:00.0".into());
        start_hang_watchdog("0000:02:00.0".into());
        assert_eq!(HANG_WATCHDOG_SPAWNS.load(Ordering::SeqCst), 1);
        assert_eq!(*hang_watch().pci_bus_id.lock().unwrap(), "00000000:02:00.0");

        // A private watch, so GPU tests sharing the process-wide one cannot interfere.
        let watch = HangWatch {
            inflight: Mutex::new(None),
            per_round_ns: AtomicU64::new(0),
            fired: AtomicBool::new(false),
            pci_bus_id: Mutex::new(String::new()),
            restore: Mutex::new(TuneRestore::default()),
            lact_profile: Mutex::new(None),
        };
        let seen = watched_scope(
            &watch,
            HANG_AUX_EXPECTED,
            "Layer A canary",
            Box::new(|| {}),
            || {
                let g = watch.inflight.lock().unwrap();
                Ok(g.as_ref().map(|c| (c.what, c.expected)))
            },
        )
        .unwrap();
        assert_eq!(seen, Some(("Layer A canary", HANG_AUX_EXPECTED)));
        assert!(watch.inflight.lock().unwrap().is_none());

        // A call the watchdog aborted is an error even when the call itself returned Ok.
        let aborted = watched_scope(
            &watch,
            HANG_AUX_EXPECTED,
            "job update",
            Box::new(|| {}),
            || {
                watch.fired.store(true, Ordering::SeqCst);
                Ok(())
            },
        );
        let msg = format!("{:#}", aborted.unwrap_err());
        assert!(msg.contains("hang watchdog aborted job update"), "{msg}");
        assert!(!watch.fired.load(Ordering::SeqCst));
    }

    /// L1: a V/f frontier or guardband operating point writes the offset on the monotone side of
    /// the clock locks and releases a lock the point does not use. OQ-032: when the point changes
    /// the memory clock, memory switches at offset 0 under a cap and the offset is written last.
    #[test]
    fn operating_point_writes_the_offset_once_and_releases_unused_locks() {
        use ClockOp::{Clock as C, PowerLimitW};
        use MemSwitchOp::*;
        let st = |off: Option<i32>, sm, mem| ClockState {
            offset_mhz: off,
            sm,
            mem_mhz: mem,
        };
        // Step down +180 -> 0 and P1 -> P3: offset 0 first, cap, memory, full lock.
        assert_eq!(
            operating_point_ops(
                st(Some(180), SmLock::Full(1950), Some(14001)),
                true,
                Some(450),
                Some(1950),
                Some(7001),
                0
            ),
            vec![
                PowerLimitW(450),
                C(CoreOffset(0)),
                C(SmCap(1950)),
                C(MemLock(7001)),
                C(SmFull(1950))
            ]
        );
        // Step up 0 -> +30 and release memory: cap, memory reset, offset last.
        assert_eq!(
            operating_point_ops(
                st(Some(0), SmLock::Full(1950), Some(7001)),
                true,
                None,
                Some(1950),
                None,
                30
            ),
            vec![C(SmCap(1950)), C(MemReset), C(CoreOffset(30))]
        );
        // The OQ-032 incident point: +1000 under a full 2,310 MHz lock, P1 -> P3.
        assert_eq!(
            operating_point_ops(
                st(Some(1000), SmLock::Full(2310), None),
                true,
                None,
                Some(2310),
                Some(7001),
                1000
            ),
            vec![
                C(CoreOffset(0)),
                C(SmCap(2310)),
                C(MemLock(7001)),
                C(SmFull(2310)),
                C(CoreOffset(1000))
            ]
        );
        // Memory unchanged: monotone, the offset written once. An arm without an lgc cap
        // releases the previous arm's cap.
        assert_eq!(
            operating_point_ops(
                st(Some(210), SmLock::Cap(1950), None),
                true,
                None,
                None,
                None,
                150
            ),
            vec![C(CoreOffset(150)), C(SmRelease)]
        );
        assert_eq!(
            operating_point_ops(
                st(Some(0), SmLock::Full(1950), Some(7001)),
                true,
                None,
                Some(1942),
                Some(7001),
                900
            ),
            vec![C(SmFull(1942)), C(CoreOffset(900))]
        );
        // Unknown current offset: set to 0 before the switch (the point's offset is known).
        assert_eq!(
            operating_point_ops(
                st(None, SmLock::Released, None),
                true,
                None,
                None,
                Some(14001),
                0
            ),
            vec![C(CoreOffset(0)), C(MemLock(14001))]
        );
        // D12 / unknown original: no offset write before the switch; the point's offset is
        // still requested last, so it is refused as before.
        assert_eq!(
            operating_point_ops(
                st(Some(0), SmLock::Cap(1950), None),
                false,
                None,
                Some(1950),
                Some(7001),
                0
            ),
            vec![C(MemLock(7001)), C(SmFull(1950)), C(CoreOffset(0))]
        );
        // Every switch: the memory write sees offset 0 and no full SM lock, and the point's
        // offset is the last write.
        for (cur, new) in [(Some(180), 0), (Some(0), 180), (Some(90), 90), (None, 60)] {
            for (cur_sm, cur_mem, lmc) in [
                (SmLock::Full(1725), Some(14001), Some(7001)),
                (SmLock::Cap(1725), None, Some(7001)),
                (SmLock::Full(1725), Some(7001), None),
            ] {
                let ops = operating_point_ops(
                    st(cur, cur_sm, cur_mem),
                    true,
                    Some(400),
                    Some(1725),
                    lmc,
                    new,
                );
                let at = ops
                    .iter()
                    .position(|o| matches!(o, C(op) if op.is_mem()))
                    .unwrap();
                let offset_before = ops[..at]
                    .iter()
                    .rev()
                    .find_map(|o| match o {
                        C(CoreOffset(v)) => Some(Some(*v)),
                        _ => None,
                    })
                    .unwrap_or(cur);
                assert_eq!(offset_before, Some(0), "{cur:?} -> {new}: {ops:?}");
                let sm_before = ops[..at]
                    .iter()
                    .rev()
                    .find_map(|o| match o {
                        C(SmCap(c)) => Some(SmLock::Cap(*c)),
                        C(SmFull(c)) => Some(SmLock::Full(*c)),
                        _ => None,
                    })
                    .unwrap_or(cur_sm);
                assert!(!matches!(sm_before, SmLock::Full(_)), "{ops:?}");
                if new != 0 {
                    assert_eq!(ops.last(), Some(&C(CoreOffset(new))), "{ops:?}");
                }
            }
        }
    }

    /// M3: when the frontier faults and the guardbanded point is never verified, the raw
    /// frontier steps (no guardband) must not be saved as a verified profile.
    #[test]
    fn partial_save_never_persists_an_unguardbanded_frontier_step() {
        let step = |offset: i32, tf_per_w: f64| AutotuneResult {
            m: 4096,
            n: 10880,
            k: 5120,
            core_offset_mhz: Some(offset),
            tflops_per_watt: tf_per_w,
            verified_b200: true,
            notes: VF_FRONTIER_STEP_NOTE.to_string(),
            ..Default::default()
        };
        // +150 and +180 passed, +210 faulted and the guardband measurement never ran.
        let frontier_only = vec![step(180, 1.45), step(150, 1.42)];
        assert!(fallback_vf_entry(&frontier_only).is_none());

        // A plain sweep result (not a frontier step) is still saved as before.
        let mut swept = step(120, 1.40);
        swept.notes = String::new();
        let mixed = vec![step(180, 1.45), swept, step(150, 1.42)];
        let entry = fallback_vf_entry(&mixed).expect("non-frontier result");
        assert_eq!(entry.core_offset_mhz, 120);
        assert!(entry.verified_b200_fulldie);

        // Unverified results are never a fallback.
        let mut failed = step(90, 1.50);
        failed.notes = String::new();
        failed.verified_b200 = false;
        assert!(fallback_vf_entry(&[failed]).is_none());
    }

    /// M2: a saturated XBAR crossover has no knee, so the V/f frontier must not run a P3 arm
    /// (unless the user asked for memory clocks explicitly).
    #[test]
    fn saturated_xbar_crossover_drops_the_p3_arm_from_the_frontier() {
        let p3 = 7001u32;
        let default_arms = vec![Some(p3), None];
        let saturated = XbarOutcome::Saturated {
            probes: 4,
            bracket_floor_mhz: 1500,
        };
        assert_eq!(
            mem_clock_arms_after_xbar(default_arms.clone(), false, &saturated),
            vec![None]
        );
        let knee = XbarOutcome::Knee(XbarCrossoverResult {
            p3_mem_clock_mhz: p3,
            max_mem_clock_mhz: 14001,
            knee_sm_clock_mhz: 1725,
            max_loss_pct: 3.0,
            measured_loss_pct_at_knee: 2.1,
            samples: Vec::new(),
            knee_valid: true,
        });
        assert_eq!(
            mem_clock_arms_after_xbar(vec![None], false, &knee),
            vec![Some(p3), None]
        );
        // --mem-clocks-mhz arms are the user's choice either way.
        let user = vec![Some(9001), Some(14001)];
        assert_eq!(
            mem_clock_arms_after_xbar(user.clone(), true, &saturated),
            user
        );
        assert_eq!(mem_clock_arms_after_xbar(user.clone(), true, &knee), user);
        // No P3 clock at all: nothing ran, nothing changes.
        assert_eq!(
            mem_clock_arms_after_xbar(vec![None], false, &XbarOutcome::NoP3Clock),
            vec![None]
        );
    }

    /// R2 W1-c7: hang deadlines, the abort-then-restore ladder, and knee saturation.
    #[test]
    fn hang_watchdog_ladder_and_knee_valid() {
        use HangVerdict::*;
        let ms = Duration::from_millis;
        // The 2 s floor dominates for short batches; 50x for long ones.
        assert_eq!(hang_timeout(ms(10)), ms(2000));
        assert_eq!(hang_timeout(ms(100)), ms(5000));
        assert_eq!(hang_verdict(ms(1900), ms(10), None), Ok);
        assert_eq!(hang_verdict(ms(2100), ms(10), None), Abort);
        assert_eq!(hang_verdict(ms(4000), ms(100), None), Ok);
        assert_eq!(hang_verdict(ms(5100), ms(100), None), Abort);
        // After the abort: wait the 5 s grace, then restore NVML and exit.
        assert_eq!(hang_verdict(ms(9000), ms(10), Some(ms(4900))), Ok);
        assert_eq!(
            hang_verdict(ms(9000), ms(10), Some(ms(5000))),
            RestoreAndExit
        );

        let s = |loss: f64| PairedXbarSample {
            sm_clock_mhz: 1500,
            p1_tflops: 500.0,
            p1_watts: 300.0,
            p3_tflops: 490.0,
            p3_watts: 290.0,
            loss_pct: loss,
            accepted: true,
        };
        assert!(!xbar_knee_valid(&[], 3.0));
        assert!(!xbar_knee_valid(&[s(3.5), s(4.0), s(9.0)], 3.0)); // saturated at bracket.lo
        assert!(xbar_knee_valid(&[s(3.5), s(2.9)], 3.0));
        assert!(xbar_knee_valid(&[s(3.0)], 3.0));
    }

    /// R2 W1-c8: no silent cross-slot preset fallback; `desktop` still maps to efficiency.
    #[test]
    fn select_preset_has_no_cross_slot_fallback() {
        let entry = |clk: u32| VfPresetEntry {
            geometry: "3840x13056x4608".into(),
            stages: 3,
            blocks_per_sm: 1,
            power_limit_w: None,
            core_clock_mhz: Some(clk),
            core_offset_mhz: 420,
            mem_clock_mhz: Some(7001),
            allow_unlocked_high_offset: false,
            calibrated_temp_c: None,
            thermal_derate_mhz_per_c: default_thermal_derate_mhz_per_c(),
            measured_tflops: 485.0,
            measured_watts: 314.0,
            measured_tf_per_w: 1.545,
            verified_b200_fulldie: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
            widened_soak_macs: 0.0,
            calibrated_at_unix_s: None,
        };
        let mut v2 = VfProfileV2 {
            schema_version: VF_PROFILE_SCHEMA_VERSION,
            gpu: VfGpuIdentity {
                pci_bus_id: "00000000:01:00.0".into(),
                gpu_uuid: None,
                gpu_name: "NVIDIA GeForce RTX 5090".into(),
                vbios_version: None,
                driver_version: None,
            },
            xbar: None,
            profiles: VfProfilesMap {
                efficiency: Some(entry(1545)),
                balanced: None,
                max: None,
            },
        };
        // Only an efficiency slot: max / balanced / unknown names get nothing (run stock).
        assert!(v2.select_preset("max").is_none());
        assert!(v2.select_preset("balanced").is_none());
        assert!(v2.select_preset("auto").is_none());
        assert_eq!(v2.select_preset("efficiency").unwrap().0, "efficiency");
        assert_eq!(v2.select_preset(" Desktop ").unwrap().0, "efficiency");
        // Each slot resolves only to itself.
        v2.profiles.max = Some(entry(2280));
        v2.profiles.balanced = Some(entry(1950));
        assert_eq!(
            v2.select_preset("max").unwrap().1.core_clock_mhz,
            Some(2280)
        );
        assert_eq!(
            v2.select_preset("balanced").unwrap().1.core_clock_mhz,
            Some(1950)
        );
        v2.profiles.efficiency = None;
        assert!(v2.select_preset("desktop").is_none());
    }

    /// Track 1: every SKU gets L2-resident candidates that are wave-exact, legal under
    /// Protocol v4, fit the proof-size cap as 16x32 on every encoding, and really are Tier S
    /// or all-persisting, with the working set inside 87.5 % of L2.
    #[test]
    fn l2_resident_candidates_are_wave_exact_legal_and_resident_on_all_skus() {
        use fp8_net_stratum::ResolvedProofEncoding::{Gzip, Plain, Zstd};
        use fp8_protocol::sku::{L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES, L2ResidencyTier, SkuProfile};
        const MIB: usize = 1024 * 1024;
        let policy = fp8_protocol::policy::ProtocolPolicy::v4_b200_default();
        for (sms, l2_mb) in [(170i32, 96usize), (84, 64), (70, 48), (48, 48), (36, 32)] {
            let l2 = l2_mb * MIB;
            let cands = l2_resident_shape_candidates(sms, l2);
            assert!(cands.len() >= 3, "{sms} SMs: {cands:?}");
            let mut full_ab = 0;
            for c in &cands {
                let (m, n, k) = (c.m as usize, c.n as usize, c.k as usize);
                assert!(
                    m % 256 == 0 && n % 128 == 0 && k % 512 == 0 && k >= 4096,
                    "{c:?}"
                );
                assert_eq!(((c.m / 256) * (c.n / 128)) % sms, 0, "wave-exact {c:?}");
                assert!(policy.validate_dense_geometry(m, n, k).is_ok(), "{c:?}");
                for enc in [Plain, Gzip, Zstd] {
                    assert_eq!(
                        fp8_net_stratum::proof_size::select_k_for_encoding(enc, 16, 32, k),
                        Some(k),
                        "{c:?}"
                    );
                }
                let working_set = n * k + 2 * m * k + L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES;
                assert!(
                    working_set * 8 <= l2 * 7,
                    "{c:?} uses {working_set} of {l2}"
                );
                match SkuProfile::classify_l2_residency(m, n, k, l2) {
                    L2ResidencyTier::FullAb => full_ab += 1,
                    L2ResidencyTier::TierS => {}
                    tier => panic!("{c:?} is {tier:?}"),
                }
            }
            assert!(
                full_ab >= 1,
                "{sms} SMs: no all-persisting candidate in {cands:?}"
            );
            // In the full sweep, not in --quick, and the SKU default stays first.
            let full = build_shape_candidates(sms, l2, false, false);
            assert!(
                cands
                    .iter()
                    .all(|c| full.iter().any(|f| (f.m, f.n, f.k) == (c.m, c.n, c.k)))
            );
            assert_eq!(
                build_shape_candidates(sms, l2, true, false).len(),
                build_base_shape_candidates(sms, l2, true, false).len()
            );
            assert_eq!((full[0].m, full[0].n, full[0].k), {
                let b = build_base_shape_candidates(sms, l2, false, false);
                (b[0].m, b[0].n, b[0].k)
            });
        }
        // RTX 5090: the largest resident shape keeps the default A and B tile grid at K=4096.
        let c5090 = l2_resident_shape_candidates(170, 96 * MIB);
        assert_eq!((c5090[0].m, c5090[0].n, c5090[0].k), (5120, 10880, 4096));
    }

    /// S4 (R4-07, R3 QW8): the new RTX 5090 geometries are in the full sweep only, wave-exact,
    /// Protocol v4 legal, have a non-degenerate bijective swizzle, land in the L2 tier the research
    /// expects per the repo's own classifier, and fit the proof-size cap per tile and encoding
    /// (`select_k_for_encoding`; 4x128 plain lowers K = 5120 to 4608, as for the live default).
    #[test]
    fn r4_07_geometry_candidates_are_tiered_wave_exact_and_proof_fit() {
        use L2ResidencyTier::{TierA, TierS};
        use fp8_net_stratum::ResolvedProofEncoding::{Gzip, Plain, Zstd};
        use fp8_net_stratum::proof_size::select_k_for_encoding;
        use fp8_protocol::sku::{L2ResidencyTier, SkuProfile};
        const MIB: usize = 1024 * 1024;
        let (sms, l2) = (170usize, 96 * MIB);
        let policy = fp8_protocol::policy::ProtocolPolicy::v4_b200_default();
        let full = build_shape_candidates(170, l2, false, false);
        let quick = build_shape_candidates(170, l2, true, false);
        let sku = SkuProfile::from_toml_str(include_str!("../../../configs/rtx5090.toml")).unwrap();
        // (m, n, k, swz, expected tier, waves). 4352x10240x5120 (D3 grid corner) is Tier S per
        // the R3-03 auditor, not Tier A.
        let expected = [
            (4352, 14080, 4096, 11, TierS, 11),
            (5120, 10880, 5120, 17, TierA, 10),
            (3584, 10880, 5120, 17, TierS, 7),
            (5120, 13056, 4608, 17, TierA, 12),
            (4096, 10880, 5120, 17, TierA, 8),
            (3840, 13056, 4096, 17, TierS, 9),
        ];
        assert_eq!(expected.len(), R4_07_RTX5090_CANDIDATES.len());
        assert_eq!(
            SkuProfile::classify_l2_residency(4352, 10240, 5120, l2),
            TierS
        );
        for (m, n, k, swz, tier, waves) in expected {
            let q = (m, n, k, swz);
            assert!(R4_07_RTX5090_CANDIDATES.contains(&q), "{q:?}");
            assert!(
                full.iter().any(|c| (c.m, c.n, c.k, c.swizzle) == q),
                "{q:?} not in the full sweep"
            );
            assert!(
                !quick.iter().any(|c| (c.m, c.n, c.k, c.swizzle) == q),
                "{q:?} must stay out of --quick"
            );
            let (mu, nu, ku, sw) = (m as usize, n as usize, k as usize, swz as usize);
            assert!(mu % 256 == 0 && nu % 128 == 0 && ku % 512 == 0, "{q:?}");
            assert!(policy.validate_dense_geometry(mu, nu, ku).is_ok(), "{q:?}");
            let (tiles_m, tiles_n) = (mu / 256, nu / 128);
            assert_eq!(tiles_m * tiles_n, waves * sms, "{q:?}: waves");
            assert!(
                tiles_n % sw == 0 && tiles_n / sw >= 2,
                "{q:?}: swizzle groups"
            );
            let mut seen = vec![false; tiles_m * tiles_n];
            for lt in 0..tiles_m * tiles_n {
                let (tm, tn) = decode_swizzled_tile(lt, tiles_m, tiles_n, sw);
                assert!(
                    tm < tiles_m && tn < tiles_n && !seen[tm * tiles_n + tn],
                    "{q:?}: tile {lt}"
                );
                seen[tm * tiles_n + tn] = true;
            }
            assert_eq!(
                SkuProfile::classify_l2_residency(mu, nu, ku, l2),
                tier,
                "{q:?}"
            );
            assert!(nu * ku <= l2 * 5 / 8, "{q:?}: B over the persisting cap");
            for enc in [Plain, Gzip, Zstd] {
                assert_eq!(
                    select_k_for_encoding(enc, 16, 32, ku),
                    Some(ku),
                    "{q:?} 16x32 {enc:?}"
                );
            }
            for enc in [Gzip, Zstd] {
                assert_eq!(
                    select_k_for_encoding(enc, 4, 128, ku),
                    Some(ku),
                    "{q:?} 4x128 {enc:?}"
                );
            }
            assert_eq!(
                select_k_for_encoding(Plain, 4, 128, ku),
                Some(ku.min(4608)),
                "{q:?} 4x128 plain"
            );
            // Static double-buffer footprint inside the RTX 5090 VRAM budget.
            let mut p = sku.clone();
            (p.default_m, p.default_n, p.default_k) = (mu, nu, ku);
            assert!(
                p.estimated_double_buffer_bytes().div_ceil(MIB) <= sku.vram_budget_mb,
                "{q:?}: VRAM"
            );
        }
        // The session-only ceiling probe stays out of the autotune list.
        assert!(!full.iter().any(|c| (c.m, c.n, c.k) == (6144, 10880, 5120)));
        assert_eq!(
            SkuProfile::classify_l2_residency(6144, 10880, 5120, l2),
            TierA
        );
    }

    /// R2 W1-c4: the B2 geometry candidates are present (full sweep only) and legal.
    #[test]
    fn b2_geometry_candidates_are_present_and_legal() {
        const MIB: usize = 1024 * 1024;
        let has = |v: &[ShapeCandidate], m: i32, n: i32, k: i32, swz: i32| {
            v.iter()
                .any(|c| (c.m, c.n, c.k, c.swizzle) == (m, n, k, swz))
        };
        let full_5090 = build_shape_candidates(170, 96 * MIB, false, false);
        for swz in [5, 8, 10, 20] {
            assert!(
                has(&full_5090, 4352, 10240, 5120, swz),
                "4352x10240x5120 swz={swz}"
            );
        }
        for swz in [5, 6] {
            assert!(
                has(&full_5090, 3840, 13056, 4608, swz),
                "3840x13056x4608 swz={swz}"
            );
        }
        // --quick is unchanged (3 shapes).
        assert_eq!(build_shape_candidates(170, 96 * MIB, true, false).len(), 3);
        assert!(has(
            &build_shape_candidates(84, 64 * MIB, false, false),
            3072,
            6272,
            5120,
            7
        ));
        assert!(has(
            &build_shape_candidates(48, 48 * MIB, false, false),
            2048,
            6144,
            4608,
            6
        ));
        let policy = fp8_protocol::policy::ProtocolPolicy::v4_b200_default();
        for (sms, l2) in [(170, 96), (84, 64), (70, 48), (48, 48), (36, 32)] {
            for c in build_shape_candidates(sms, l2 * MIB, false, false) {
                assert!(c.m % 256 == 0 && c.n % 128 == 0 && c.k % 128 == 0, "{c:?}");
                assert!(
                    policy
                        .validate_dense_geometry(c.m as usize, c.n as usize, c.k as usize)
                        .is_ok()
                );
            }
        }
    }

    /// Host mirror of `decode_l2_swizzled_tile_fast` plus its host meta
    /// (the kernel tile scheduler): column strips of width `min(swz, tiles_n)` spanning
    /// every `tiles_m` row, serpentine (`tile_m` flipped) on odd strips, ragged last strip. The
    /// fp8-cuda-sys copy is test-private to that crate, hence this one.
    fn decode_swizzled_tile(
        linear: usize,
        tiles_m: usize,
        tiles_n: usize,
        swz: usize,
    ) -> (usize, usize) {
        let group_w = swz.min(tiles_n);
        let last_col_start = ((tiles_n - 1) / group_w) * group_w;
        let group_idx = linear / (tiles_m * group_w);
        let in_group = linear - group_idx * tiles_m * group_w;
        let col_start = group_idx * group_w;
        let actual_w = if col_start >= last_col_start {
            tiles_n - last_col_start
        } else {
            group_w
        };
        let mut tile_m = in_group / actual_w;
        let tile_n = col_start + (in_group - tile_m * actual_w);
        if group_idx & 1 == 1 {
            tile_m = tiles_m - 1 - tile_m;
        }
        (tile_m, tile_n)
    }

    /// Task 1D: analytical audit of every SKU's default (TOML), `--preset efficiency` and
    /// `--quick` geometries. Wave-exact on `frag256x128_v2` (BPS=1) and `128x128` (BPS=2),
    /// Protocol v4 legal, `B` inside the conservative 5/8 persisting cap, non-degenerate
    /// column-strip swizzle (divides `tiles_n`, >= 2 serpentine groups, decode is a bijection),
    /// repo L2 tier, proof-size fit per tile and encoding, 8 GB VRAM headroom, and the XBAR
    /// bracket. Each non-5090 `--quick` sweep carries wave-exact Tier-S `K <= 4096` candidates
    /// (82-87 % of L2); the RTX 5090 `--quick` list is unchanged.
    #[test]
    fn multi_sku_geometries_are_wave_exact_l2_resident_and_proof_fit() {
        use L2ResidencyTier::{TierA, TierS};
        use fp8_net_stratum::ResolvedProofEncoding::{Gzip, Plain, Zstd};
        use fp8_net_stratum::proof_size::{proof_fits, select_k_for_encoding};
        use fp8_protocol::sku::{
            L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES, L2ResidencyTier, PROFILE_8GB_MAX_VRAM_MB,
            SkuProfile,
        };
        const MIB: usize = 1024 * 1024;
        let policy = fp8_protocol::policy::ProtocolPolicy::v4_b200_default();

        // (profile, SMs, L2 MiB, default tier, efficiency tier, new --quick candidates (M, N, K, swz)).
        // New candidates reuse the swizzle of the existing candidate on the same (M, N) grid, so
        // each one differs from a known shape only in K.
        type Quad = (i32, i32, i32, i32);
        type Tiers = (L2ResidencyTier, L2ResidencyTier);
        type SkuRow = (
            &'static str,
            &'static str,
            i32,
            usize,
            Tiers,
            &'static [Quad],
        );
        let skus: [SkuRow; 6] = [
            (
                "rtx5090",
                include_str!("../../../configs/rtx5090.toml"),
                170,
                96,
                (TierA, TierS),
                &[],
            ),
            (
                "rtx5080",
                include_str!("../../../configs/rtx5080.toml"),
                84,
                64,
                (TierA, TierS),
                &[(3072, 7168, 4096, 7)],
            ),
            (
                "rtx5070ti",
                include_str!("../../../configs/rtx5070ti.toml"),
                70,
                48,
                (TierA, TierS),
                &[(1792, 6400, 4096, 10), (2560, 5376, 4096, 7)],
            ),
            (
                "rtx5070",
                include_str!("../../../configs/rtx5070.toml"),
                48,
                48,
                (TierA, TierS),
                &[(2048, 6144, 4096, 6)],
            ),
            (
                "rtx5060ti_16gb",
                include_str!("../../../configs/rtx5060ti_16gb.toml"),
                36,
                32,
                (TierA, TierA),
                &[(1536, 4608, 3584, 6), (1536, 3840, 4096, 6)],
            ),
            (
                "rtx5060ti_8gb",
                include_str!("../../../configs/rtx5060ti_8gb.toml"),
                36,
                32,
                (TierA, TierA),
                &[(1536, 4608, 3584, 6), (1536, 3840, 4096, 6)],
            ),
        ];

        let check =
            |what: &str, (m, n, k, swz): Quad, sms: i32, l2: usize| -> (usize, L2ResidencyTier) {
                let (mu, nu, ku) = (m as usize, n as usize, k as usize);
                assert!(
                    m % 256 == 0 && n % 128 == 0 && k % 512 == 0 && k >= 3584,
                    "{what}"
                );
                assert!(policy.validate_dense_geometry(mu, nu, ku).is_ok(), "{what}");
                let (tiles_m, tiles_n) = (mu / 256, nu / 128);
                assert_eq!(
                    (tiles_m * tiles_n) % sms as usize,
                    0,
                    "{what}: 256x128 BPS=1 waves"
                );
                assert_eq!(
                    ((mu / 128) * (nu / 128)) % (2 * sms as usize),
                    0,
                    "{what}: 128x128 BPS=2 waves"
                );
                // Column-strip swizzle: whole strips, serpentine active (>= 2 strips).
                let swz = swz as usize;
                assert!(
                    swz >= 1 && swz <= tiles_n && tiles_n % swz == 0,
                    "{what}: swz={swz} vs tiles_n={tiles_n}"
                );
                assert!(
                    tiles_n.div_ceil(swz.min(tiles_n)) >= 2,
                    "{what}: single swizzle group"
                );
                let mut seen = vec![false; tiles_m * tiles_n];
                for lt in 0..tiles_m * tiles_n {
                    let (tm, tn) = decode_swizzled_tile(lt, tiles_m, tiles_n, swz);
                    assert!(
                        tm < tiles_m && tn < tiles_n && !seen[tm * tiles_n + tn],
                        "{what}: tile {lt}"
                    );
                    seen[tm * tiles_n + tn] = true;
                }
                assert!(
                    nu * ku <= l2 * 5 / 8,
                    "{what}: B over the 5/8 persisting cap"
                );
                // Proof size: 16x32 fits every encoding, 4x128 fits gzip/zstd; 4x128 plain fits up to
                // K=4608 (1,047,008 B predicted line), above that the session guard lowers K to 4608.
                for enc in [Plain, Gzip, Zstd] {
                    assert!(proof_fits(enc, 16, 32, ku), "{what}: 16x32 {enc:?}");
                }
                assert!(
                    proof_fits(Gzip, 4, 128, ku) && proof_fits(Zstd, 4, 128, ku),
                    "{what}"
                );
                assert_eq!(
                    proof_fits(Plain, 4, 128, ku),
                    ku <= 4608,
                    "{what}: 4x128 plain"
                );
                assert_eq!(
                    select_k_for_encoding(Plain, 4, 128, ku),
                    Some(ku.min(4608)),
                    "{what}"
                );
                let pct = (nu * ku + 2 * mu * ku + L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES) * 1000 / l2;
                (pct, SkuProfile::classify_l2_residency(mu, nu, ku, l2))
            };

        for (name, toml, sms, l2_mb, (def_tier, eff_tier), new_quick) in skus {
            let l2 = l2_mb * MIB;
            let sku = SkuProfile::from_toml_str(toml).unwrap();
            assert_eq!(
                (sku.sm_count as i32, sku.l2_cache_mb as usize),
                (sms, l2_mb),
                "{name}"
            );
            let def = (
                sku.default_m as i32,
                sku.default_n as i32,
                sku.default_k as i32,
                sku.swizzle_group as i32,
            );
            let (def_pct, tier) = check(&format!("{name} default {def:?}"), def, sms, l2);
            assert_eq!(tier, def_tier, "{name} default");
            assert!(def_pct > 970, "{name} default is {def_pct} permille of L2");
            let eff = efficiency_geometry_and_swizzle_for_device(sms, l2);
            let (eff_pct, tier) = check(&format!("{name} efficiency {eff:?}"), eff, sms, l2);
            assert_eq!(tier, eff_tier, "{name} efficiency");
            assert!(
                eff_pct <= 957,
                "{name} efficiency is {eff_pct} permille of L2"
            );

            let quick = build_shape_candidates(sms, l2, true, false);
            let full = build_shape_candidates(sms, l2, false, false);
            for c in &quick {
                let q = (c.m, c.n, c.k, c.swizzle);
                check(&format!("{name} --quick {q:?}"), q, sms, l2);
                assert!(
                    full.iter().any(|f| (f.m, f.n, f.k, f.swizzle) == q),
                    "{name}: {q:?} not in full sweep"
                );
            }
            for &q in new_quick {
                assert!(
                    quick.iter().any(|c| (c.m, c.n, c.k, c.swizzle) == q),
                    "{name}: --quick lacks Tier-S candidate {q:?}"
                );
                let (pct, tier) = check(&format!("{name} new --quick {q:?}"), q, sms, l2);
                assert_eq!(tier, TierS, "{name} {q:?}");
                assert!(
                    (820..=870).contains(&pct),
                    "{name} {q:?} is {pct} permille of L2"
                );
                let ku = q.2 as usize;
                for enc in [Plain, Gzip, Zstd] {
                    for (h, w) in [(16, 32), (4, 128)] {
                        assert!(proof_fits(enc, h, w, ku), "{name} {q:?} {h}x{w} {enc:?}");
                    }
                }
            }

            // 8 GB card: every geometry's static double-buffer footprint stays far inside the
            // budget, and the budget leaves >= 2 GiB of the 8 GiB for the OS and compositor.
            if name == "rtx5060ti_8gb" {
                assert!(
                    sku.vram_budget_mb <= PROFILE_8GB_MAX_VRAM_MB
                        && sku.vram_budget_mb + 2048 <= 8192
                );
                for (m, n, k, _) in [def, eff]
                    .into_iter()
                    .chain(quick.iter().map(|c| (c.m, c.n, c.k, c.swizzle)))
                {
                    let mut p = sku.clone();
                    (p.default_m, p.default_n, p.default_k) = (m as usize, n as usize, k as usize);
                    let est_mb = p.estimated_double_buffer_bytes().div_ceil(MIB);
                    assert!(
                        est_mb * 8 <= sku.vram_budget_mb,
                        "{m}x{n}x{k}: {est_mb} MiB"
                    );
                }
            }
        }

        // RTX 5090 --quick is untouched.
        let q5090: Vec<_> = build_shape_candidates(170, 96 * MIB, true, false)
            .iter()
            .map(|c| (c.m, c.n, c.k, c.swizzle))
            .collect();
        assert_eq!(
            q5090,
            [
                (4096, 10880, 5120, 5),
                (4352, 10240, 5120, 8),
                (3840, 13056, 4096, 6)
            ]
        );

        // XBAR bracket: 15 MHz bins spanning the measured 5090 knee and the extrapolated
        // lower-bound (bus-per-SM proxy) P3 knees of the other SKUs.
        for (sms, l2_mb, knees) in [
            (170, 96, &[1700u32][..]),
            (84, 64, &[1720, 2190]),
            (70, 48, &[2064, 2150]),
            (48, 48, &[2258]),
            (36, 32, &[2007]),
        ] {
            let (lo, hi) = xbar_bracket_for_sku(sms, l2_mb * MIB);
            assert_eq!((snap_15mhz(lo), snap_15mhz(hi)), (lo, hi));
            assert!(
                knees.iter().all(|&kn| lo < kn && kn < hi),
                "{sms} SMs: [{lo}, {hi}]"
            );
        }
    }

    #[test]
    fn b5b_m2_and_m4_fine_offset_l2_warning_and_sku_candidates() {
        // R5b-03 local ±15 MHz fine-step candidates
        assert_eq!(local_fine_offset_candidates(195, 210, &[180]), vec![210]);
        assert_eq!(local_fine_offset_candidates(210, 210, &[]), vec![195]);
        assert_eq!(local_fine_offset_candidates(0, 210, &[]), vec![15]);

        // R5b-02 / R5b-03 Tier-1 L2-starvation detector
        assert!(detect_l2_starvation_warning(2450, 82.5).is_some());
        assert!(detect_l2_starvation_warning(2450, 91.0).is_none());
        assert!(detect_l2_starvation_warning(2340, 82.5).is_none());

        // R5b-08 5070 Ti and 5060 Ti candidates + 5060 Ti P3 ceiling
        const MIB: usize = 1024 * 1024;
        let c5070ti: Vec<(i32, i32, i32, i32)> = build_shape_candidates(70, 48 * MIB, false, false)
            .into_iter()
            .map(|c| (c.m, c.n, c.k, c.swizzle))
            .collect();
        assert!(c5070ti.contains(&(1792, 6400, 4096, 10)));
        assert!(c5070ti.contains(&(2560, 5376, 4096, 14)));

        let c5060ti: Vec<(i32, i32, i32, i32)> = build_shape_candidates(36, 32 * MIB, false, false)
            .into_iter()
            .map(|c| (c.m, c.n, c.k, c.swizzle))
            .collect();
        assert!(c5060ti.contains(&(1536, 4608, 3584, 12)));
        assert!(c5060ti.contains(&(1280, 4608, 3584, 9)));
        assert_eq!(
            xbar_bracket_for_sku(36, 32 * MIB).1,
            RTX5060TI_P3_SM_CEILING_MHZ
        );
    }

    #[test]
    fn b5b_m6_r5b09_non_binding_lock_epsilon_pareto_and_guardband_local_search() {
        // Non-binding full SM lock at Max: snap_15mhz(f_nat + 45) clamped to requested cap.
        assert_eq!(non_binding_max_full_lock_mhz(2312.0, 2550), 2355);
        assert_eq!(non_binding_max_full_lock_mhz(2300.0, 2550), 2340);
        assert_eq!(non_binding_max_full_lock_mhz(2530.0, 2550), 2550);
        assert_eq!(non_binding_max_full_lock_mhz(0.0, 2550), 2550);

        // Post-guardband 3-point local OQ-028 search stays <= off_gb and >= 0.
        assert_eq!(post_guardband_local_offsets(750), vec![750, 735, 720]);
        assert_eq!(post_guardband_local_offsets(15), vec![15, 0]);
        assert_eq!(post_guardband_local_offsets(0), vec![0]);

        // ε-Pareto Throughput finalist selection (R5b-09 B §C2):
        // Arm 0 (cap 2550 + free): 753.96 TF/s (376.98 TH/s), 530.6 W -> 1.4210 TF/W
        // Arm 1 (lock 2340 + 810): 753.38 TF/s (376.69 TH/s, -0.08% <= 0.30%), 523.0 W -> 1.4405 TF/W
        // Arm 2 (lock 2550 + P3):  750.80 TF/s (375.40 TH/s, -0.42% >  0.30%), 549.8 W -> 1.3656 TF/W
        // Arm 3 (lock 2310 + free):747.02 TF/s (373.51 TH/s, -0.92% >  0.30%), 513.0 W -> 1.4562 TF/W
        let mk = |tf: f64, w: f64| {
            let mut e = widened_entry(760, Some(2355), 4.0e16, None);
            e.measured_tflops = tf;
            e.measured_watts = w;
            e.measured_tf_per_w = tf / w;
            e.verified_b200_fulldie = true;
            e
        };
        let entries = vec![
            mk(753.96, 530.6),
            mk(753.38, 523.0),
            mk(750.80, 549.8),
            mk(747.02, 513.0),
        ];
        // Arm 1 wins: within 0.30% of Arm 0's 753.96 TF/s, and higher TF/W than Arm 0;
        // Arm 3 is rejected despite higher TF/W because it drops > 0.30% TH/s.
        assert_eq!(select_max_epsilon_pareto(&entries), Some(1));
        assert!(vf_entry_beats(
            AutotuneObjective::Throughput,
            &entries[1],
            &entries[0]
        ));
        assert!(!vf_entry_beats(
            AutotuneObjective::Throughput,
            &entries[3],
            &entries[0]
        ));

        // Dual-regime TfGain: below TGP, -0.25% TH/s with -1.5% J/TF advances (within -0.35% band),
        // while -0.50% TH/s is still rejected.
        let m = VfKneeMetric::TfGain;
        let (aj, at) = (Some(541.3 / 753.0), Some(753.0));
        let ok = eval_vf_step_power_aware(m, Some(2355), 2312.0, 531.0, 751.1, aj, at, None, false);
        assert!(ok.improved, "{ok:?}");
        let too_slow =
            eval_vf_step_power_aware(m, Some(2355), 2312.0, 520.0, 749.0, aj, at, None, false);
        assert!(!too_slow.improved, "{too_slow:?}");
    }

    #[test]
    fn b6_m5_two_deep_burst_window_never_drains_while_sampling() {
        let stop = AtomicBool::new(false);
        let sampling = std::cell::Cell::new(false);
        let in_flight = std::cell::Cell::new(0u32);
        let peak_in_flight = std::cell::Cell::new(0u32);
        let min_in_flight_while_sampling = std::cell::Cell::new(u32::MAX);
        let drains_while_sampling = std::cell::Cell::new(0u32);
        let submitted = std::cell::Cell::new(0u32);
        let collected = std::cell::Cell::new(0u32);
        let next_ticket = std::cell::Cell::new(0u32);

        let mut dummy = ();
        let (total_rounds, elapsed_s) = run_two_deep_burst_window(
            &mut dummy,
            AUTOTUNE_BURST_ROUNDS,
            0.015,
            0.030,
            100,
            &stop,
            |_, _nonce, _rounds| {
                let cur = in_flight.get() + 1;
                in_flight.set(cur);
                peak_in_flight.set(peak_in_flight.get().max(cur));
                submitted.set(submitted.get() + 1);
                let t = next_ticket.get();
                next_ticket.set(t + 1);
                Ok(t)
            },
            |_, _ticket, rounds| {
                thread::sleep(Duration::from_millis(4));
                let cur = in_flight.get() - 1;
                in_flight.set(cur);
                collected.set(collected.get() + 1);
                if sampling.get() {
                    min_in_flight_while_sampling.set(min_in_flight_while_sampling.get().min(cur));
                    if cur == 0 {
                        drains_while_sampling.set(drains_while_sampling.get() + 1);
                    }
                }
                Ok(rounds)
            },
            |_| {},
            || {
                // Warmup -> measurement transition must happen with 1 burst already running on GPU.
                assert_eq!(in_flight.get(), 1);
                sampling.set(true);
            },
            || {
                // Sampling stops BEFORE the trailing speculative burst is drained.
                assert_eq!(in_flight.get(), 1);
                sampling.set(false);
            },
        )
        .unwrap();

        assert_eq!(peak_in_flight.get(), 2, "must run 2-deep double-buffered");
        assert_eq!(
            drains_while_sampling.get(),
            0,
            "GPU must never drain to 0 in-flight bursts during active sampling"
        );
        assert_eq!(min_in_flight_while_sampling.get(), 1);
        assert_eq!(
            in_flight.get(),
            0,
            "trailing burst must be collected at exit"
        );
        assert_eq!(submitted.get(), collected.get());
        assert!(total_rounds >= AUTOTUNE_BURST_ROUNDS);
        assert_eq!(total_rounds % AUTOTUNE_BURST_ROUNDS, 0);
        assert!(elapsed_s > 0.0);
        assert!(!sampling.get());
    }
}

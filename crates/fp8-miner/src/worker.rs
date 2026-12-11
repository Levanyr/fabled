//! Multi-GPU orchestrator wiring `GpuPipeline`, `GatewayClient`, `StratumV4Client`, `TelemetryStore`, and `Watchdog`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use fp8_cuda_sys::{
    DeviceInfo, ExtractedHitOpenings, Fp8GemmConfig, Fp8PipelineConfig, GemmMode, GpuPipeline,
    cuda_error_code, device_count, get_device_info, is_sticky_cuda_error, is_vram_pressure_error,
};
use fp8_net_gateway::{GatewayClient, GatewayMiningJob};
use fp8_net_stratum::{
    ProofEncoder, ProofEncoding, ResolvedProofEncoding, StratumActorEvent, StratumActorHandle,
    StratumClientConfig, StratumEndpointSettings, StratumJob, StratumSubmitRequest,
    StratumSubmitSender, spawn_stratum_actor,
};
use fp8_protocol::{
    SkuProfile,
    b200_ref::{cpu_verify_pool, lower_current_thread_priority, recommended_cpu_verify_threads},
    v4_bridge::{VerifiedPlainProofV4, build_dense_plain_proof_v4},
};
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::HashId,
};

use crate::autotune::efficiency_geometry_and_swizzle_for_device;
use crate::canary::{
    CANARY_B_DEFAULT_NONCE, CanaryRun, CanarySchedule, NvmlVfActuator, ObservedCanaryStreak,
    SdcFaultContext, SdcTriggerLayer, VfBackoffController, VfBackoffOutcome, VfBackoffState,
    run_canary_layer_a_checked, run_canary_layer_b_extract, run_canary_layer_b_sync,
    run_sdc_canary,
};
use crate::config::{GpuFaultPolicy, PerGpuOverride, plan_mine_tune};
use crate::core_voltage::CoreVoltagePreimage;
use crate::dev_fee::{
    DevFeeAction, DevFeeAudit, DevFeeScheduler, format_dev_fee_banner,
    is_dev_fee_effectively_enabled, set_unsafe_dev_fee_override,
};
use crate::nvml::{NvmlGpuHandle, NvmlSession, normalize_pci_bus_id};
use crate::oq043_guard::{OQ043_IDLE_GAP, Oq043Guard, needs_offset_zero_before_drain};
use crate::power_save::{PowerSaveExit, PowerSaveMemLock, PowerSaveState};
use crate::telemetry::{GpuTelemetrySnapshot, TelemetryStore, spawn_metrics_server, unix_now_s};
use crate::watchdog::{
    AutoYieldMode, FatalExitSignal, GpuWatchdogControls, Oq043TightenSink, ThermalVfDerater,
    WatchdogConfig, spawn_watchdog,
};

const EMBED_RTX5090_TOML: &str = include_str!("../../../configs/rtx5090.toml");
const EMBED_RTX5080_TOML: &str = include_str!("../../../configs/rtx5080.toml");
const EMBED_RTX5070TI_TOML: &str = include_str!("../../../configs/rtx5070ti.toml");
const EMBED_RTX5070_TOML: &str = include_str!("../../../configs/rtx5070.toml");
const EMBED_RTX5060TI_16GB_TOML: &str = include_str!("../../../configs/rtx5060ti_16gb.toml");
const EMBED_RTX5060TI_8GB_TOML: &str = include_str!("../../../configs/rtx5060ti_8gb.toml");

/// Process exit code emitted on Tier-2 fatal GPU faults (sticky CUDA 700/719/46,
/// `NVML_ERROR_GPU_IS_LOST`, or deadlocked heartbeat past Stage-1 reset) for clean `systemd` restart.
pub const EX_GPU_FATAL: i32 = 42;

const EMA_ALPHA: f64 = 0.15;
const VERIFY_CHANNEL_CAP: usize = 64;
const FATAL_DRAIN_SECS: u64 = 5;
const MULTI_GPU_FAULT_BURST_WINDOW_SECS: u64 = 60;
const CUDA_ERROR_DEVICES_UNAVAILABLE: i32 = 46;

/// Monotonic VRAM step-down geometry ladder for automatic recovery on `rc == -3` / OOM.
pub const VRAM_SHAPE_LADDER: &[(i32, i32, i32)] = &[
    (4096, 16384, 4096),
    (4096, 12288, 4096),
    (4096, 8192, 4096),
    (2048, 8192, 4096),
    (2048, 8192, 2048),
    (1024, 4096, 2048),
    (1024, 1024, 1024),
];

static GLOBAL_STOP: AtomicBool = AtomicBool::new(false);
static SIGNAL_COUNT: AtomicU32 = AtomicU32::new(0);
static SIGNAL_HANDLER_ONCE: Once = Once::new();
static ACTIVE_ABORT_HANDLES: OnceLock<
    Mutex<Option<Arc<Mutex<Vec<Option<fp8_cuda_sys::PipelineAbortHandle>>>>>>,
> = OnceLock::new();

fn trigger_global_abort_handles() {
    if let Some(cell) = ACTIVE_ABORT_HANDLES.get()
        && let Ok(guard) = cell.lock()
        && let Some(ref handles) = *guard
    {
        trigger_all_abort_handles(handles);
    }
}

pub(crate) struct SignalAbortHandlesGuard;

impl SignalAbortHandlesGuard {
    pub(crate) fn register(
        handles: Arc<Mutex<Vec<Option<fp8_cuda_sys::PipelineAbortHandle>>>>,
    ) -> Self {
        let cell = ACTIVE_ABORT_HANDLES.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(handles);
        }
        Self
    }
}

impl Drop for SignalAbortHandlesGuard {
    fn drop(&mut self) {
        if let Some(cell) = ACTIVE_ABORT_HANDLES.get()
            && let Ok(mut guard) = cell.lock()
        {
            *guard = None;
        }
    }
}

#[derive(Clone)]
struct PendingClockRestore {
    dev_idx: i32,
    pci_bus_id: String,
    orig_pl_mw: Option<u32>,
    orig_core_offset_mhz: Option<i32>,
    /// The SM clock the miner capped or locked (`--core-clock`).
    core_lock_mhz: Option<u32>,
    /// `true` when `core_lock_mhz` is a full SM lock (min = max), not a cap.
    full_core_lock: bool,
    /// Core offset (MHz) applied by the miner (if any).
    applied_core_offset_mhz: Option<i32>,
    /// OQ-043: `true` once offset 0 has already been written before drain.
    oq043_offset_zeroed: bool,
    /// A memory clock lock the user configured (`--mem-clock` / `mem_clock_mhz`).
    static_locked_mem: bool,
    /// `--power-save` on this GPU: released on exit only if the miner holds the lock.
    power_save: Option<PowerSaveExit>,
    /// D12: LACT profile re-applied last (an NVML offset replaced its curve).
    lact_profile: Option<String>,
    /// Opt-in `--core-voltage` preimage for the voltage restore (`rail cap -> curve shift -> rail floor`).
    core_voltage_preimage: Option<CoreVoltagePreimage>,
}

static PENDING_CLOCK_RESTORES: OnceLock<Mutex<Vec<PendingClockRestore>>> = OnceLock::new();

fn pending_clock_restores() -> &'static Mutex<Vec<PendingClockRestore>> {
    PENDING_CLOCK_RESTORES.get_or_init(|| Mutex::new(Vec::new()))
}

/// OQ-043 belt-and-braces signal/exit hook: writes NVML core offset `0` on every GPU that holds
/// an owned full SM lock and a high core offset (`> +210 MHz`), while the lock and GPU launches
/// are STILL in flight (BEFORE signaling abort or draining).
pub(crate) fn best_effort_zero_offsets_before_drain() {
    let mut guard = match pending_clock_restores().lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let any_needed = guard.iter().any(|e| {
        needs_offset_zero_before_drain(e.full_core_lock, e.applied_core_offset_mhz)
            && !e.oq043_offset_zeroed
    });
    if !any_needed {
        return;
    }
    let Some(session) = NvmlSession::shared() else {
        return;
    };
    for e in guard.iter_mut() {
        if needs_offset_zero_before_drain(e.full_core_lock, e.applied_core_offset_mhz)
            && !e.oq043_offset_zeroed
            && let Ok(handle) = session.device_by_pci_bus_id(&e.pci_bus_id)
        {
            match session.set_core_clock_offset_mhz(&handle, 0) {
                Ok(()) => {
                    e.oq043_offset_zeroed = true;
                    warn!(
                        "[OQ-043][gpu={} pci={}] set core offset -> 0 MHz before drain (signal)",
                        e.dev_idx, e.pci_bus_id
                    );
                }
                Err(rc) => {
                    warn!(
                        "[OQ-043][gpu={} pci={}] warning: pre-drain offset 0 failed (NVML rc={rc})",
                        e.dev_idx, e.pci_bus_id
                    );
                }
            }
        }
    }
}

pub(crate) fn global_stop_requested() -> bool {
    GLOBAL_STOP.load(Ordering::Acquire)
}

fn best_effort_restore_pending_clocks() {
    let entries: Vec<PendingClockRestore> = match pending_clock_restores().lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(_) => return,
    };
    if entries.is_empty() {
        return;
    }
    let Some(session) = NvmlSession::shared() else {
        warn!(
            "[fp8-miner] WARNING: unable to open NVML during forced exit to restore {} modified GPU(s)",
            entries.len()
        );
        return;
    };
    for e in entries {
        if let Ok(handle) = session.device_by_pci_bus_id(&e.pci_bus_id) {
            let (restored, voltage_verified) = restore_nvml_on_exit(
                &session,
                &handle,
                &ExitRestore {
                    dev_idx: e.dev_idx,
                    orig_pl_mw: e.orig_pl_mw,
                    orig_core_offset_mhz: e.orig_core_offset_mhz,
                    core_lock_mhz: e.core_lock_mhz,
                    static_locked_mem: e.static_locked_mem,
                    power_save: e.power_save.as_ref(),
                    lact_profile: e.lact_profile.as_deref(),
                    core_voltage_preimage: e.core_voltage_preimage.as_ref(),
                },
            );
            if voltage_verified {
                crate::restore_journal::clear(&e.pci_bus_id);
            }
            if !restored.is_empty() {
                warn!(
                    "[fp8-miner][gpu={}] emergency-restored NVML settings before forced exit: {}",
                    e.dev_idx,
                    restored.join(", ")
                );
            }
        }
    }
}

pub(crate) fn install_signal_handlers() {
    GLOBAL_STOP.store(false, Ordering::SeqCst);
    SIGNAL_COUNT.store(0, Ordering::SeqCst);
    SIGNAL_HANDLER_ONCE.call_once(|| {
        let _ = ctrlc::set_handler(|| {
            let count = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst).saturating_add(1);
            // OQ-043: write core offset 0 BEFORE aborting GPU launches so load-release cannot
            // snap the SM clock up to a full lock at an undervolted offset.
            best_effort_zero_offsets_before_drain();
            GLOBAL_STOP.store(true, Ordering::SeqCst);
            trigger_global_abort_handles();
            if count == 1 {
                warn!(
                    "\n[fp8-miner] Signal received — draining GPU streams and freeing VRAM arena cleanly... (press Ctrl-C again to force exit)"
                );
            } else {
                warn!("\n[fp8-miner] Second signal received — restoring clocks and forcing immediate exit.");
                best_effort_restore_pending_clocks();
                std::process::exit(130);
            }
        });
    });
}

fn should_stop(local_stop: &AtomicBool) -> bool {
    if local_stop.load(Ordering::Relaxed) {
        return true;
    }
    if GLOBAL_STOP.load(Ordering::Relaxed) {
        local_stop.store(true, Ordering::Relaxed);
        return true;
    }
    false
}

fn sleep_interruptible(total: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + total;
    while Instant::now() < deadline && !should_stop(stop) {
        let rem = deadline.saturating_duration_since(Instant::now());
        thread::sleep(rem.min(Duration::from_millis(50)));
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MinerExitStatus {
    Ok,
    GpuFatal(String),
}

#[derive(Debug, Clone)]
pub enum MineSourceKind {
    Sim {
        sim_nbits: u32,
    },
    Gateway {
        endpoint: String,
    },
    Stratum {
        endpoints: Vec<String>,
        endpoint_overrides: Vec<StratumEndpointSettings>,
        wallet: String,
        worker: String,
        password: String,
        proof_encoding: ProofEncoding,
        tls_spki_pin: Option<String>,
        tls_insecure: bool,
        stratum_stall_secs: u64,
    },
}

#[derive(Debug, Clone)]
pub struct MineConfig {
    pub source: MineSourceKind,
    pub config_path: Option<PathBuf>,
    pub devices: Option<Vec<i32>>,
    pub tile_override: Option<(i32, i32)>,
    pub batch_rounds: u32,
    pub max_rounds: Option<u64>,
    pub poll_interval_ms: u64,
    pub metrics_bind: Option<String>,
    pub max_temp_c: f64,
    pub stale_heartbeat_secs: u64,
    pub blocks_per_sm: Option<i32>,
    pub yield_ms: u64,
    /// QW1 `--yield-on-load` (default off): keep the 2-deep burst queue and apply `yield_ms`
    /// only while the watchdog sees other GPU load (see `effective_yield_ms`).
    pub yield_on_load: bool,
    pub gpu_share: u32,
    pub ramp_secs: u64,
    pub log_interval_secs: u64,
    pub efficiency_preset: bool,
    pub auto_yield: AutoYieldMode,
    pub yield_share: u32,
    pub yield_resume_secs: u64,
    pub vram_reserve_mb: u64,
    pub sdc_canary_mins: u64,
    /// Autotune scope while mining (opt-in): saved V/f profiles, closed-loop V/f backoff,
    /// autotune limits. Off: the configured tune is applied as-is and never changed.
    pub autotune: bool,
    pub vf_backoff_floor: i32,
    pub dev_fee_pct: f64,
    pub unsafe_dev_fee_override: bool,
    pub gpu_fault_policy: GpuFaultPolicy,
    pub min_healthy_gpus: usize,
    pub per_gpu_overrides: HashMap<i32, PerGpuOverride>,
    /// `--power-save` command hooks from the local TOML (`[miner].power_save_on_cmd` /
    /// `power_save_off_cmd`); `None` uses direct NVML memory locks.
    pub power_save_hooks: Option<crate::config::PowerSaveHooks>,
    /// Operand mode (`Stock` default, `Eco` opt-in low-toggle clean operands).
    pub operand_mode: fp8_protocol::OperandMode,
}

#[derive(Clone)]
enum ActiveUpstreamJob {
    Sim,
    Gateway(GatewayMiningJob),
    Stratum(StratumJob),
    DevStratum {
        job: StratumJob,
        submit_tx: StratumSubmitSender,
        encoding: ResolvedProofEncoding,
    },
}

#[derive(Clone)]
struct ActiveJob {
    seq: u64,
    /// Incremented ONLY when `clean_jobs == true` or `proposed_header.prev_block` changes.
    /// VarDiff bumps with `clean_jobs == false` preserve `job_epoch` so in-flight shares are not falsely dropped.
    job_epoch: u64,
    proposed_header: IncompleteBlockHeader,
    ancestor_header: BlockHeader,
    ancestor_chain: Vec<BlockHeader>,
    nbits: u32,
    b_seed: u64,
    is_dev_fee: bool,
    upstream: ActiveUpstreamJob,
}

struct DeferredCoreVoltagePlan {
    target_mv: u32,
    lock_mhz: u32,
    autotune: bool,
    configured_offset_mhz: i32,
    base_journal: crate::restore_journal::RestoreJournal,
}

struct GpuClockRestoreEntry {
    dev_idx: i32,
    handle: NvmlGpuHandle,
    orig_pl_mw: Option<u32>,
    orig_core_offset_mhz: Option<i32>,
    core_lock_mhz: Option<u32>,
    full_core_lock: bool,
    applied_core_offset_mhz: Option<i32>,
    oq043_offset_zeroed: bool,
    /// The core offset NVML reported just before an OQ-043 pre-drain write of 0, so an idle gap
    /// puts back what was live (an SDC backoff or thermal derate may have lowered it since start).
    offset_before_zero: Option<i32>,
    static_locked_mem: bool,
    power_save: Option<PowerSaveExit>,
    pci_bus_id: String,
    lact_profile: Option<String>,
    owner: String,
    core_voltage_preimage: Option<CoreVoltagePreimage>,
    /// True whenever `--core-voltage` is active (applied or pending deferred apply) on this GPU.
    /// Blocks any runtime positive core-offset write (Batch 9 Step 1, OQ-054).
    core_voltage_active: bool,
    /// True when this GPU is a low-floor die (stock rail floor < 800 mV, e.g. GB206 / RTX 5060 Ti).
    core_voltage_low_floor: bool,
    /// Pending deferred loaded-reference apply on low-floor dies (Batch 9 Step 2).
    deferred_core_voltage: Option<DeferredCoreVoltagePlan>,
}

impl GpuClockRestoreEntry {
    fn check_runtime_offset_write(&self, offset_mhz: i32) -> Result<()> {
        crate::core_voltage::guard_runtime_core_offset_write(
            self.core_voltage_active,
            offset_mhz,
            &self.pci_bus_id,
        )
    }
}

/// Releases a GPU's memory clock lock on exit, quarantine or a forced exit, but only one the
/// miner set (Audit M2): the user's own `--mem-clock` lock, or the `--power-save` lock while the
/// miner holds it (on the hook route by running `power_save_off_cmd`, never an NVML reset). A
/// power-save GPU is retired first, so the watchdog cannot lock it again after this. `before`
/// runs first, only when there is a lock to release (the OQ-032 steps; a failure there leaves the
/// lock in place). `None` when nothing was touched (for example the display stayed on all run,
/// or NVML refused the lock): another tool's lock is left as it is.
fn release_mem_lock_on_exit(
    static_locked_mem: bool,
    power_save: Option<&PowerSaveExit>,
    before: &mut dyn FnMut() -> Result<(), String>,
    release: &mut dyn FnMut() -> Result<(), String>,
) -> Option<Result<(), String>> {
    let power_save_release =
        power_save.and_then(|ps| ps.release_on_exit(&mut *before, &mut *release));
    match power_save_release {
        Some(res) => Some(res),
        None if static_locked_mem => Some(before().and_then(|()| release())),
        None => None,
    }
}

/// What the exit paths undo on one GPU: only what the miner changed.
/// The offset an OQ-043 idle-gap resume writes back: the live value read before zeroing, never
/// above the configured offset (`None` = leave the offset at 0).
fn idle_resume_offset(live_before_zero: Option<i32>, configured: Option<i32>) -> Option<i32> {
    let live = live_before_zero?;
    let off = configured.map_or(live, |c| live.min(c));
    (off != 0).then_some(off)
}

struct ExitRestore<'a> {
    dev_idx: i32,
    orig_pl_mw: Option<u32>,
    orig_core_offset_mhz: Option<i32>,
    /// The SM clock the miner capped or locked (`--core-clock`).
    core_lock_mhz: Option<u32>,
    static_locked_mem: bool,
    power_save: Option<&'a PowerSaveExit>,
    lact_profile: Option<&'a str>,
    core_voltage_preimage: Option<&'a CoreVoltagePreimage>,
}

/// Exit, quarantine and forced-exit restore of one GPU; returns `(restored_items, voltage_verified)`.
/// When `--core-voltage` was applied, strictly follows design §2.2 step 4:
/// 1. OQ-043: ensure NVML core offset is 0 while the SM lock is still held.
/// 2. Restore voltage (rail cap -> curve shift -> rail floor) + readback check.
/// 3. Run existing `release_ops` (`SmCap -> MemReset -> SmRelease -> orig_offset`), PL, LACT.
///
/// Only returns `voltage_verified = true` when voltage readback passed (callers retain the
/// restore journal otherwise).
fn restore_nvml_on_exit(
    session: &NvmlSession,
    handle: &NvmlGpuHandle,
    r: &ExitRestore<'_>,
) -> (Vec<&'static str>, bool) {
    use crate::mem_switch::{
        MemSwitchOp, NvmlClockWriter, SM_CAP_MIN_MHZ, SmLock, release_ops, write_op,
    };
    let dev = r.dev_idx;
    let writer = || NvmlClockWriter {
        session,
        handle,
        sm_cap_min_mhz: SM_CAP_MIN_MHZ,
    };
    let mut restored = Vec::new();
    let mut voltage_verified = true;

    // Design §2.2 step 4: when core voltage is active, drop NVML core offset to 0 FIRST
    // (OQ-043 while lock is held), then restore rail cap -> curve shift -> rail floor + readback, BEFORE
    // running release_ops.
    if let Some(pre) = r.core_voltage_preimage {
        let cur = session.get_core_clock_offset_mhz(handle).ok();
        if cur != Some(0)
            && let Err(rc) = session.set_core_clock_offset_mhz(handle, 0)
        {
            warn!(
                "[fp8-miner][gpu={dev}] warning: OQ-043 core offset 0 before voltage restore failed (NVML rc={rc})"
            );
        }
        match crate::core_voltage::restore_live(pre) {
            Ok(()) => restored.push("core voltage (rail cap/curve shift/rail floor)"),
            Err(e) => {
                voltage_verified = false;
                warn!("[fp8-miner][gpu={dev}] WARN: core voltage restore failed ({e:#})");
            }
        }
    }

    let cur_off = session.get_core_clock_offset_mhz(handle).ok();
    // Whether the lock is full right now (power-save holds it full) is not tracked here: a cap
    // is written as the same cap, which is harmless.
    let sm = r.core_lock_mhz.map_or(SmLock::Released, SmLock::Full);
    let switch = release_ops(cur_off, r.orig_core_offset_mhz.or(cur_off), true, sm);
    let at = switch
        .ops
        .iter()
        .position(|op| op.is_mem())
        .unwrap_or(switch.ops.len());
    let before_ops = &switch.ops[..at];
    let after_ops = switch.ops.get(at + 1..).unwrap_or(&[]);
    let mut before = || -> Result<(), String> {
        if switch.offset_kept {
            return Err(
                "the core offset could not be read, so it was not set to 0 first (OQ-032)".into(),
            );
        }
        let mut w = writer();
        for &op in before_ops {
            write_op(&mut w, op).map_err(|rc| {
                format!("{op:?} before the memory release failed (NVML rc={rc}; OQ-032)")
            })?;
        }
        Ok(())
    };
    let mut reset_mem = || {
        session
            .reset_mem_locked_clocks(handle)
            .map_err(|rc| format!("NVML rc={rc}"))
    };
    let released = release_mem_lock_on_exit(
        r.static_locked_mem,
        r.power_save,
        &mut before,
        &mut reset_mem,
    );
    if let Some(ref res) = released {
        let (what, fix) = mem_release_wording(r.static_locked_mem, r.power_save);
        restored.push(what);
        if let Err(err) = res {
            warn!(
                "[fp8-miner][gpu={dev}] warning: {what} failed ({err}); {fix} (with the core offset at 0)"
            );
        }
    }
    let rest: Vec<MemSwitchOp> = match &released {
        Some(_) => after_ops.to_vec(),
        None => release_ops(cur_off, r.orig_core_offset_mhz, false, sm).ops,
    };
    let mut w = writer();
    for op in rest {
        if let Err(rc) = write_op(&mut w, op) {
            warn!("[fp8-miner][gpu={dev}] warning: restoring {op:?} failed (NVML rc={rc})");
        }
    }
    if r.orig_core_offset_mhz.is_some() {
        restored.push("core offset");
    }
    if r.core_lock_mhz.is_some() {
        restored.push("core clock lock");
    }
    if let Some(pl_mw) = r.orig_pl_mw {
        let _ = session.set_power_limit_mw(handle, pl_mw);
        restored.push("power limit");
    }
    if let Some(profile) = r.lact_profile {
        match crate::lact::restore_lact_profile(profile) {
            Ok(()) => restored.push("LACT profile"),
            Err(err) => warn!(
                "[fp8-miner][gpu={dev}] warning: re-applying LACT profile \"{profile}\" failed ({err}); run `lact cli profile set \"{profile}\"`"
            ),
        }
    }
    (restored, voltage_verified)
}

/// How the exit paths name a memory-lock release, and what to do by hand if it failed.
fn mem_release_wording(
    static_locked_mem: bool,
    power_save: Option<&PowerSaveExit>,
) -> (&'static str, &'static str) {
    if !static_locked_mem && power_save.is_some_and(|p| p.off_cmd.is_some()) {
        ("power-save off hook", "run your power_save_off_cmd by hand")
    } else {
        ("memory clock lock", "run `nvidia-smi -rmc` as root")
    }
}

/// RAII guard restoring any explicitly requested per-GPU NVML power/clock/VF-offset overrides on exit
/// or immediately when a single GPU is quarantined on a multi-GPU rig.
pub(crate) struct MinerClockGuards {
    session: Option<Arc<NvmlSession>>,
    restores: Mutex<Vec<GpuClockRestoreEntry>>,
}

impl MinerClockGuards {
    fn restore_entry(session: &NvmlSession, entry: &GpuClockRestoreEntry) {
        let (restored, voltage_verified) = restore_nvml_on_exit(
            session,
            &entry.handle,
            &ExitRestore {
                dev_idx: entry.dev_idx,
                orig_pl_mw: entry.orig_pl_mw,
                orig_core_offset_mhz: entry.orig_core_offset_mhz,
                core_lock_mhz: entry.core_lock_mhz,
                static_locked_mem: entry.static_locked_mem,
                power_save: entry.power_save.as_ref(),
                lact_profile: entry.lact_profile.as_deref(),
                core_voltage_preimage: entry.core_voltage_preimage.as_ref(),
            },
        );
        if voltage_verified {
            crate::restore_journal::clear(&entry.pci_bus_id);
        } else {
            warn!(
                "[fp8-miner][gpu={}] WARN: keeping pending_restore journal for pci={} because core-voltage restore did not verify — reboot recommended",
                entry.dev_idx, entry.pci_bus_id
            );
        }
        // Only GPUs the miner actually changed get a line (Audit M2).
        if !restored.is_empty() {
            ok!(
                "[fp8-miner][gpu={}] restored stock NVML settings: {}",
                entry.dev_idx,
                restored.join(", ")
            );
        }
    }

    pub(crate) fn apply_checked(
        entries: &[(i32, String)],
        overrides: &HashMap<i32, PerGpuOverride>,
        power_save: &HashMap<i32, PowerSaveExit>,
        autotune: bool,
        owner: &str,
    ) -> Result<Self> {
        // Pre-flight fail-closed policy + GB206 offset guard check for any GPU requesting
        // `--core-voltage` BEFORE writing any NVML clock, offset, power limit, or voltage control.
        let is_root = crate::core_voltage::is_effective_root();
        let mut prechecked_probes: HashMap<i32, crate::core_voltage::CoreVoltageProbe> =
            HashMap::new();
        for (dev_idx, pci) in entries {
            if let Some(ov) = overrides.get(dev_idx)
                && let Some(target_mv) = ov.core_voltage_mv
            {
                let has_full_lock = ov.core_clock_mhz.is_some() && ov.core_clock_lock;
                crate::core_voltage::validate_write_policy(
                    target_mv,
                    autotune,
                    has_full_lock,
                    is_root,
                    false,
                )
                .with_context(|| {
                    format!("GPU [{dev_idx}] (pci={pci}) --core-voltage {target_mv} mV")
                })?;
                if let Some(probe) = crate::core_voltage::precheck_offset_guard_live(
                    pci,
                    target_mv,
                    ov.core_offset_mhz.unwrap_or(0),
                    true,
                )
                .with_context(|| {
                    format!("GPU [{dev_idx}] (pci={pci}) --core-voltage {target_mv} mV")
                })? {
                    crate::core_voltage::resolve_voff_mode(ov.voff_mode, &probe).with_context(
                        || format!("GPU [{dev_idx}] (pci={pci}) --core-voltage {target_mv} mV"),
                    )?;
                    prechecked_probes.insert(*dev_idx, probe);
                }
            }
        }

        let any_requested = entries.iter().any(|(dev, _)| {
            overrides.get(dev).is_some_and(|ov| {
                ov.power_limit_w.is_some()
                    || ov.core_clock_mhz.is_some()
                    || ov.core_offset_mhz.is_some()
                    || ov.mem_clock_mhz.is_some()
                    || ov.power_save_mem_mhz.is_some()
                    || ov.core_voltage_mv.is_some()
            })
        });
        if !any_requested {
            return Ok(Self {
                session: None,
                restores: Mutex::new(Vec::new()),
            });
        }

        let Some(session) = NvmlSession::shared() else {
            let any_cv = entries.iter().any(|(dev, _)| {
                overrides
                    .get(dev)
                    .is_some_and(|ov| ov.core_voltage_mv.is_some())
            });
            if any_cv {
                anyhow::bail!("NVML unavailable; refusing --core-voltage");
            }
            warn!(
                "[fp8-miner] warning: NVML unavailable; cannot apply per-GPU clock/power overrides"
            );
            return Ok(Self {
                session: None,
                restores: Mutex::new(Vec::new()),
            });
        };

        let guard_out = Self {
            session: Some(Arc::clone(&session)),
            restores: Mutex::new(Vec::new()),
        };

        for (dev_idx, pci) in entries {
            let Some(ov) = overrides.get(dev_idx) else {
                continue;
            };
            if ov.power_limit_w.is_none()
                && ov.core_clock_mhz.is_none()
                && ov.core_offset_mhz.is_none()
                && ov.mem_clock_mhz.is_none()
                && ov.power_save_mem_mhz.is_none()
                && ov.core_voltage_mv.is_none()
            {
                continue;
            }
            let Ok(handle) = session.device_by_pci_bus_id(pci) else {
                if ov.core_voltage_mv.is_some() {
                    anyhow::bail!("failed to bind NVML handle for GPU [{dev_idx}] pci={pci}");
                }
                warn!(
                    "[fp8-miner] warning: failed to bind NVML handle for GPU [{dev_idx}] pci={pci}"
                );
                continue;
            };
            let sample = session.poll_device(&handle);
            // Tune policy: autotune off applies the configured tune unchanged; autotune on caps
            // the offset (+210 MHz, or the widened band cap when SDC-qualified and clock-capped),
            // keeps the memory-lock guards and never writes an offset over a LACT curve (D12).
            let plan = plan_mine_tune(
                ov.core_offset_mhz,
                ov.core_clock_mhz,
                ov.mem_clock_mhz,
                sample.display_active,
                autotune,
                &ov.tune_context(),
            );
            for adj in &plan.adjustments {
                warn!("[fp8-miner][gpu={dev_idx} pci={pci}] autotune: {adj}");
            }
            for warn in &plan.warnings {
                warn!("[fp8-miner][gpu={dev_idx} pci={pci}] WARNING: {warn}");
            }
            if !plan.outside_autotune_scope.is_empty() {
                info!(
                    "[fp8-miner][gpu={dev_idx} pci={pci}] info: autotune off, applying your tune as configured: {}",
                    plan.outside_autotune_scope.join("; ")
                );
            }
            let mut orig_pl_mw = None;
            let mut orig_core_offset_mhz = None;
            let mut applied_core_offset_mhz = None;
            let mut core_lock_mhz = None;
            let mut applied_full_core_lock = false;
            let mut static_locked_mem = false;
            // `--power-save`: the watchdog takes and drops this GPU's memory lock with the
            // display; exit releases it only while the miner holds it (Audit M2).
            let power_save_own = power_save.get(dev_idx).cloned();

            if let Some(pl_w) = ov.power_limit_w {
                match session.get_power_limit_mw(&handle) {
                    Ok(cur_mw) => {
                        if let Err(e) =
                            session.set_power_limit_mw(&handle, pl_w.saturating_mul(1000))
                        {
                            warn!(
                                "[fp8-miner] warning: GPU [{dev_idx}] --power-limit {pl_w}W failed: {e}"
                            );
                        } else {
                            orig_pl_mw = Some(cur_mw);
                            ok!(
                                "[fp8-miner][gpu={dev_idx} pci={pci}] applied NVML power limit: {pl_w} W"
                            );
                        }
                    }
                    Err(e) => {
                        warn!(
                            "[fp8-miner] warning: GPU [{dev_idx}] REFUSED --power-limit {pl_w}W: unable to read original NVML power limit for safe restoration (rc={e})"
                        );
                    }
                }
            }

            // Memory locked without a full SM lock drops the L2 clock (OQ-027,
            // internal test notes): under autotune a core clock that comes
            // with a memory lock is applied as a full lock (min = max); without autotune the tune
            // is applied as configured and the miner warns.
            // `core_clock_lock` (as configured, with or without autotune) also locks it fully.
            let full_core_lock = (autotune && plan.mem_clock_mhz.is_some()) || ov.core_clock_lock;
            let core_kind = |full: bool| {
                if full { "lock (min = max)" } else { "cap" }
            };
            // Apply order: PL -> memory lock -> SM clock -> offset (teardown: offset 0 -> SM cap
            // -> memory -> SM release -> offset). OQ-032: the memory lock is written at core
            // offset 0 (an offset already on the GPU is set to 0 and put back after it) and
            // before the SM clock is locked ([`crate::mem_switch::mem_switch_ops`]).
            if let Some(mem_mhz) = plan.mem_clock_mhz {
                use crate::mem_switch::{
                    ClockState, MemSwitchOp, NvmlClockWriter, SM_CAP_MIN_MHZ, SmLock, apply_ops,
                    mem_switch_ops,
                };
                let cur_off = session.get_core_clock_offset_mhz(&handle).ok();
                // D12: an NVML offset write replaces an external curve; that only happens here
                // when the tune writes an offset anyway.
                let offset_writable =
                    !ov.external_vf.blocks_core_offset_writes() || plan.core_offset_mhz.is_some();
                let final_sm = match ov.core_clock_mhz {
                    None => SmLock::Released,
                    Some(c) if full_core_lock => SmLock::Full(c),
                    Some(c) => SmLock::Cap(c),
                };
                let cur = ClockState {
                    offset_mhz: cur_off,
                    sm: SmLock::Released,
                    mem_mhz: None,
                };
                let switch = mem_switch_ops(cur, Some(mem_mhz), final_sm, None, offset_writable);
                if switch.offset_kept {
                    warn!(
                        "[fp8-miner] WARNING: GPU [{dev_idx}] --mem-clock {mem_mhz} MHz not applied: the NVML core offset ({cur_off:?} MHz) could not be read or may not be set to 0 first (OQ-032: a memory clock switch under a core offset halted the GPU once)"
                    );
                } else {
                    let mut w = NvmlClockWriter {
                        session: &session,
                        handle: &handle,
                        sm_cap_min_mhz: SM_CAP_MIN_MHZ,
                    };
                    match apply_ops(&mut w, cur, &switch.ops) {
                        Err(f) => warn!(
                            "[fp8-miner] warning: GPU [{dev_idx}] --mem-clock {mem_mhz} MHz failed: {f}"
                        ),
                        Ok(after) => {
                            static_locked_mem = true;
                            ok!(
                                "[fp8-miner][gpu={dev_idx} pci={pci}] applied NVML memory clock lock: {mem_mhz} MHz"
                            );
                            let sm_failed = after.iter().any(|(op, _)| {
                                matches!(op, MemSwitchOp::SmCap(_) | MemSwitchOp::SmFull(_))
                            });
                            if let Some(c) = ov.core_clock_mhz
                                && !sm_failed
                            {
                                core_lock_mhz = Some(c);
                                applied_full_core_lock = full_core_lock;
                                ok!(
                                    "[fp8-miner][gpu={dev_idx} pci={pci}] applied NVML core clock {}: {c} MHz",
                                    core_kind(full_core_lock)
                                );
                            }
                            for (op, rc) in after {
                                warn!(
                                    "[fp8-miner] warning: GPU [{dev_idx}] {op:?} after the memory clock lock failed (rc={rc})"
                                );
                            }
                        }
                    }
                }
            }
            // No memory lock: the SM clock is a cap, or a full lock with `core_clock_lock`.
            if !static_locked_mem && let Some(core_mhz) = ov.core_clock_mhz {
                let min_mhz = if ov.core_clock_lock { core_mhz } else { 210 };
                if let Err(e) = session.set_gpu_locked_clocks(&handle, min_mhz, core_mhz) {
                    warn!(
                        "[fp8-miner] warning: GPU [{dev_idx}] --core-clock {core_mhz} MHz failed: {e}"
                    );
                } else {
                    core_lock_mhz = Some(core_mhz);
                    applied_full_core_lock = ov.core_clock_lock;
                    ok!(
                        "[fp8-miner][gpu={dev_idx} pci={pci}] applied NVML core clock {}: {core_mhz} MHz",
                        core_kind(ov.core_clock_lock)
                    );
                }
            }
            if !full_core_lock && static_locked_mem {
                warn!(
                    "[fp8-miner][gpu={dev_idx} pci={pci}] WARNING: the memory clock is locked without a full SM clock lock{}; on this GPU that can drop the L2 clock and cost TH/s (up to 30 % at 810 MHz). Set --core-clock with --core-clock-lock (TOML core_clock_lock = true) or use --autotune",
                    if ov.core_clock_mhz.is_some() {
                        " (--core-clock is applied as a cap)"
                    } else {
                        ""
                    }
                );
            }

            // A widened offset (> +210 MHz) only ever runs under its SM clock cap: if the cap
            // could not be applied, autotune falls back to the base cap.
            let planned_offset = plan.core_offset_mhz.map(|off| {
                if autotune && core_lock_mhz.is_none() {
                    off.min(crate::config::autotune_core_offset_cap(None, false))
                } else {
                    off
                }
            });
            if planned_offset != plan.core_offset_mhz {
                warn!(
                    "[fp8-miner][gpu={dev_idx} pci={pci}] autotune: core clock cap not applied; core offset limited to {planned_offset:?} MHz (widened offsets never run uncapped)"
                );
            }
            let mut lact_profile = None;
            if let Some(core_off) = planned_offset {
                match session.get_core_clock_offset_mhz(&handle) {
                    Ok(cur_off) => {
                        if let Err(e) = session.set_core_clock_offset_mhz(&handle, core_off) {
                            warn!(
                                "[fp8-miner] warning: GPU [{dev_idx}] core offset {core_off:+} MHz failed: {e}"
                            );
                        } else {
                            orig_core_offset_mhz = Some(cur_off);
                            applied_core_offset_mhz = Some(core_off);
                            // The NVML write replaced an external curve: re-apply LACT's
                            // profile on exit (journaled for crash recovery).
                            if ov.external_vf.blocks_core_offset_writes() {
                                lact_profile = ov.external_vf.profile.clone();
                            }
                            ok!(
                                "[fp8-miner][gpu={dev_idx} pci={pci}] applied NVML core VF offset: {core_off:+} MHz"
                            );
                        }
                    }
                    Err(e) => {
                        warn!(
                            "[fp8-miner] warning: GPU [{dev_idx}] REFUSED core offset {core_off:+} MHz: unable to read original NVML offset for safe restoration (rc={e})"
                        );
                    }
                }
            }

            if orig_pl_mw.is_some()
                || orig_core_offset_mhz.is_some()
                || core_lock_mhz.is_some()
                || static_locked_mem
                || power_save_own.is_some()
                || ov.core_voltage_mv.is_some()
            {
                let base_journal = crate::restore_journal::RestoreJournal {
                    pid: std::process::id(),
                    pci_bus_id: pci.clone(),
                    owner: owner.to_string(),
                    orig_core_offset_mhz,
                    reset_gpu_clock: core_lock_mhz.is_some(),
                    gpu_lock_mhz: core_lock_mhz,
                    reset_mem_clock: static_locked_mem,
                    orig_power_limit_mw: orig_pl_mw,
                    lact_profile: lact_profile.clone(),
                    ..Default::default()
                };
                // Register clocks immediately so if --core-voltage fails below, dropping `guard_out`
                // cleanly restores all NVML clocks already applied on this GPU.
                if let Ok(mut pending) = pending_clock_restores().lock() {
                    pending.push(PendingClockRestore {
                        dev_idx: *dev_idx,
                        pci_bus_id: pci.clone(),
                        orig_pl_mw,
                        orig_core_offset_mhz,
                        core_lock_mhz,
                        full_core_lock: applied_full_core_lock,
                        applied_core_offset_mhz,
                        oq043_offset_zeroed: false,
                        static_locked_mem,
                        power_save: power_save_own.clone(),
                        lact_profile: lact_profile.clone(),
                        core_voltage_preimage: None,
                    });
                }
                crate::restore_journal::record(&base_journal);
                let is_low_floor = prechecked_probes
                    .get(dev_idx)
                    .is_some_and(crate::core_voltage::is_low_floor_die);
                {
                    let mut restores = guard_out.restores.lock().unwrap_or_else(|e| e.into_inner());
                    restores.push(GpuClockRestoreEntry {
                        dev_idx: *dev_idx,
                        handle,
                        orig_pl_mw,
                        orig_core_offset_mhz,
                        core_lock_mhz,
                        full_core_lock: applied_full_core_lock,
                        applied_core_offset_mhz,
                        oq043_offset_zeroed: false,
                        offset_before_zero: None,
                        static_locked_mem,
                        power_save: power_save_own,
                        pci_bus_id: pci.clone(),
                        lact_profile,
                        owner: owner.to_string(),
                        core_voltage_preimage: None,
                        core_voltage_active: ov.core_voltage_mv.is_some(),
                        core_voltage_low_floor: is_low_floor,
                        deferred_core_voltage: None,
                    });
                }

                if let Some(target_mv) = ov.core_voltage_mv {
                    // Confirm the full SM lock actually succeeded before applying voltage.
                    let Some(lock_mhz) = core_lock_mhz.filter(|_| applied_full_core_lock) else {
                        anyhow::bail!(
                            "GPU [{dev_idx}] (pci={pci}): REFUSED --core-voltage {target_mv} mV because the full SM clock lock was not applied"
                        );
                    };
                    let floor_mv = prechecked_probes.get(dev_idx).map_or(0.0, |p| {
                        crate::core_voltage::stock_floor_uv(p) as f64 / 1000.0
                    });
                    let die_kind = if is_low_floor {
                        "low-floor die"
                    } else {
                        "high-floor die"
                    };

                    let effective_voff = match prechecked_probes.get(dev_idx) {
                        Some(probe) => crate::core_voltage::resolve_voff_mode(ov.voff_mode, probe)?,
                        None => crate::core_voltage::resolve_voff_mode_for_die(
                            ov.voff_mode,
                            is_low_floor,
                        )?,
                    };

                    if effective_voff == crate::core_voltage::EffectiveVoffMode::Curve {
                        info!(
                            "[core-voltage][gpu={dev_idx} pci={pci}] curve-mode immediate apply ({die_kind}, voff-mode={}->{effective_voff}, stock rail floor={floor_mv:.1} mV): reading the runtime V/f curve after offset+lock before applying {target_mv} mV at lock {lock_mhz} MHz",
                            ov.voff_mode
                        );
                        let res = crate::core_voltage::apply_live_curve(
                            pci,
                            target_mv,
                            lock_mhz,
                            autotune,
                            true,
                            applied_core_offset_mhz.unwrap_or(0),
                            |pre| {
                                let dir = crate::restore_journal::journal_dir().ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "no writable restore journal directory ($FP8_RUNTIME_DIR, /run/fp8-miner, $XDG_RUNTIME_DIR) — refusing voltage write without durable preimage"
                                    )
                                })?;
                                let mut j = base_journal.clone();
                                j.orig_volt_floor_off_uv = Some(pre.orig_floor_off_uv);
                                j.orig_volt_cap_off_uv = Some(pre.orig_cap_off_uv);
                                j.orig_curve_shift_uv = Some(pre.orig_curve_shift_uv);
                                j.rm_voltage_driver = Some(pre.driver_version.clone());
                                crate::restore_journal::write_in(&dir, &j)?;
                                Ok(())
                            },
                        );
                        match res {
                            Ok((pre, plan, f_at_cap)) => {
                                ok!(
                                    "[core-voltage][gpu={dev_idx} pci={pci}] curve-mode applied {target_mv} mV: V_status={:.1} mV, shift={} uV ({:.2} mV, capped={}), post-readback F(cap)={} MHz >= lock {} MHz",
                                    f64::from(plan.v_status_uv) / 1000.0,
                                    plan.shift_uv,
                                    f64::from(plan.shift_uv) / 1000.0,
                                    plan.capped,
                                    f_at_cap,
                                    lock_mhz
                                );
                                if let Ok(mut pending) = pending_clock_restores().lock()
                                    && let Some(p) =
                                        pending.iter_mut().find(|p| p.dev_idx == *dev_idx)
                                {
                                    p.core_voltage_preimage = Some(pre.clone());
                                }
                                {
                                    let mut restores = guard_out
                                        .restores
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if let Some(e) =
                                        restores.iter_mut().find(|e| e.dev_idx == *dev_idx)
                                    {
                                        e.core_voltage_preimage = Some(pre);
                                        e.deferred_core_voltage = None;
                                    }
                                }
                            }
                            Err(err) => {
                                let msg = format!("{err:#}");
                                if msg.contains("low-floor") {
                                    return Err(err);
                                }
                                warn!(
                                    "WARN: [core-voltage][gpu={dev_idx} pci={pci}] curve-mode undervolt refused ({msg}); fail-closed, continuing at stock voltage"
                                );
                                let mut restores =
                                    guard_out.restores.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(e) = restores.iter_mut().find(|e| e.dev_idx == *dev_idx)
                                {
                                    e.core_voltage_active = false;
                                    e.core_voltage_preimage = None;
                                    e.deferred_core_voltage = None;
                                }
                            }
                        }
                    } else {
                        // Batch 9 Step 2 + Batch 11 Q61 (OQ-061): defer the voltage apply on
                        // ALL dies until after 15 s warm-up + 5 s 5 Hz loaded sampling so the
                        // curve shift always uses the true loaded rail voltage rather than an idle P8
                        // reading (which fell back to 820 mV on cold RTX 5090 balanced-uv and
                        // clipped SM clock by 135 MHz). Zero voltage writes / journal voltage fields
                        // until the loaded sample completes.
                        ok!(
                            "[core-voltage][gpu={dev_idx} pci={pci}] deferred loaded-ref apply ({die_kind}, voff-mode={}->{effective_voff}, stock rail floor={floor_mv:.1} mV): mining at stock voltage for 15 s warm-up + 5 s loaded sample before applying {target_mv} mV at lock {lock_mhz} MHz",
                            ov.voff_mode
                        );
                        let mut restores =
                            guard_out.restores.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(e) = restores.iter_mut().find(|e| e.dev_idx == *dev_idx) {
                            e.deferred_core_voltage = Some(DeferredCoreVoltagePlan {
                                target_mv,
                                lock_mhz,
                                autotune,
                                configured_offset_mhz: applied_core_offset_mhz.unwrap_or(0),
                                base_journal: base_journal.clone(),
                            });
                        }
                    }
                }
            }
        }

        Ok(guard_out)
    }

    /// Builds the per-GPU OQ-043 load-release guard state from the clocks actually applied.
    pub(crate) fn oq043_guard_for(&self, dev_idx: i32) -> Oq043Guard {
        use crate::mem_switch::SmLock;
        let guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.iter().find(|e| e.dev_idx == dev_idx) else {
            return Oq043Guard::new(SmLock::Released, None);
        };
        let sm = match (entry.core_lock_mhz, entry.full_core_lock) {
            (Some(c), true) => SmLock::Full(c),
            (Some(c), false) => SmLock::Cap(c),
            (None, _) => SmLock::Released,
        };
        Oq043Guard::new(sm, entry.applied_core_offset_mhz)
    }

    /// Updates restore state + `RestoreJournal` after the OQ-043 tightener lowers a full SM lock.
    pub(crate) fn update_tightened_lock(&self, dev_idx: i32, new_lock_mhz: u32) {
        let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.iter_mut().find(|e| e.dev_idx == dev_idx) {
            entry.core_lock_mhz = Some(new_lock_mhz);
            crate::restore_journal::record(&crate::restore_journal::RestoreJournal {
                pid: std::process::id(),
                pci_bus_id: entry.pci_bus_id.clone(),
                owner: entry.owner.clone(),
                orig_core_offset_mhz: entry.orig_core_offset_mhz,
                reset_gpu_clock: true,
                gpu_lock_mhz: Some(new_lock_mhz),
                reset_mem_clock: entry.static_locked_mem,
                orig_power_limit_mw: entry.orig_pl_mw,
                lact_profile: entry.lact_profile.clone(),
                orig_volt_floor_off_uv: entry
                    .core_voltage_preimage
                    .as_ref()
                    .map(|p| p.orig_floor_off_uv),
                orig_volt_cap_off_uv: entry
                    .core_voltage_preimage
                    .as_ref()
                    .map(|p| p.orig_cap_off_uv),
                orig_curve_shift_uv: entry
                    .core_voltage_preimage
                    .as_ref()
                    .map(|p| p.orig_curve_shift_uv),
                rm_voltage_driver: entry
                    .core_voltage_preimage
                    .as_ref()
                    .map(|p| p.driver_version.clone()),
            });
        }
        if let Ok(mut pending) = pending_clock_restores().lock()
            && let Some(p) = pending.iter_mut().find(|p| p.dev_idx == dev_idx)
        {
            p.core_lock_mhz = Some(new_lock_mhz);
        }
    }

    /// OQ-043 belt-and-braces: writes core offset `0` while the SM lock and last GPU launches are
    /// still in flight (before draining load on shutdown, quarantine, or an idle gap). Returns
    /// `true` if offset `0` was actively written (so an idle gap knows to restore it on resume).
    pub(crate) fn zero_offset_before_drain(&self, dev_idx: i32) -> bool {
        let Some(ref session) = self.session else {
            return false;
        };
        let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.iter_mut().find(|e| e.dev_idx == dev_idx) else {
            return false;
        };
        if !needs_offset_zero_before_drain(entry.full_core_lock, entry.applied_core_offset_mhz)
            || entry.oq043_offset_zeroed
        {
            return false;
        }
        // What is live now, not the configured offset: an SDC backoff or thermal derate may have
        // lowered it, and an idle-gap resume must not raise it back (`restore_offset_after_idle`).
        let live_before = session.get_core_clock_offset_mhz(&entry.handle).ok();
        match session.set_core_clock_offset_mhz(&entry.handle, 0) {
            Ok(()) => {
                entry.oq043_offset_zeroed = true;
                entry.offset_before_zero = live_before;
                if let Ok(mut pending) = pending_clock_restores().lock()
                    && let Some(p) = pending.iter_mut().find(|p| p.dev_idx == dev_idx)
                {
                    p.oq043_offset_zeroed = true;
                }
                warn!(
                    "[OQ-043][gpu={dev_idx} pci={}] set core offset -> 0 MHz before drain (was {:+} MHz, lock={:?} MHz)",
                    entry.pci_bus_id,
                    entry.applied_core_offset_mhz.unwrap_or(0),
                    entry.core_lock_mhz
                );
                true
            }
            Err(rc) => {
                warn!(
                    "[OQ-043][gpu={dev_idx} pci={}] warning: pre-drain offset 0 failed (NVML rc={rc})",
                    entry.pci_bus_id
                );
                false
            }
        }
    }

    /// Re-applies the core offset that was live before the idle-gap zeroing (`no job > 2 s`,
    /// pause, or auto-yield) once mining resumes under the held full SM lock. Never above the
    /// configured offset; if the live offset could not be read, it stays at 0 (fail-safe).
    pub(crate) fn restore_offset_after_idle(&self, dev_idx: i32) {
        let Some(ref session) = self.session else {
            return;
        };
        let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.iter_mut().find(|e| e.dev_idx == dev_idx) else {
            return;
        };
        if !entry.oq043_offset_zeroed {
            return;
        }
        let Some(off) = idle_resume_offset(entry.offset_before_zero, entry.applied_core_offset_mhz)
        else {
            if entry.oq043_offset_zeroed && entry.offset_before_zero.is_none() {
                warn!(
                    "[OQ-043][gpu={dev_idx} pci={}] core offset left at 0 after idle gap: the live offset could not be read before zeroing",
                    entry.pci_bus_id
                );
                entry.oq043_offset_zeroed = false;
            }
            return;
        };
        if entry.core_voltage_active && entry.core_voltage_low_floor && off > 0 {
            warn!(
                "[core-voltage][gpu={dev_idx} pci={}] REFUSED idle-resume core offset {off:+} MHz on low-floor die while --core-voltage is active (OQ-054)",
                entry.pci_bus_id
            );
            entry.oq043_offset_zeroed = false;
            return;
        }
        match session.set_core_clock_offset_mhz(&entry.handle, off) {
            Ok(()) => {
                entry.oq043_offset_zeroed = false;
                if let Ok(mut pending) = pending_clock_restores().lock()
                    && let Some(p) = pending.iter_mut().find(|p| p.dev_idx == dev_idx)
                {
                    p.oq043_offset_zeroed = false;
                }
            }
            Err(rc) => {
                warn!(
                    "[OQ-043][gpu={dev_idx} pci={}] warning: failed to restore core offset {off:+} MHz after idle gap (NVML rc={rc})",
                    entry.pci_bus_id
                );
            }
        }
    }

    /// Returns `true` when `--core-voltage` has already been written on `dev_idx` (immediate apply
    /// on GB202/GB203, or after deferred loaded-reference apply completes on GB206).
    pub(crate) fn is_core_voltage_applied(&self, dev_idx: i32) -> bool {
        let guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .find(|e| e.dev_idx == dev_idx)
            .is_some_and(|e| e.core_voltage_preimage.is_some())
    }

    /// Creates a [`crate::core_voltage::DeferredCoreVoltageSampler`] when `dev_idx` is
    /// awaiting deferred loaded-reference voltage apply (all dies, B9 Step 2 + B11 Q61).
    pub(crate) fn deferred_core_voltage_sampler(
        &self,
        dev_idx: i32,
    ) -> Option<crate::core_voltage::DeferredCoreVoltageSampler> {
        let guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.iter().find(|e| e.dev_idx == dev_idx)?;
        let plan = entry.deferred_core_voltage.as_ref()?;
        let tol = if entry.core_voltage_low_floor {
            crate::core_voltage::DEFERRED_CLOCK_TOLERANCE_MHZ
        } else {
            crate::core_voltage::DEFERRED_CLOCK_TOLERANCE_HIGH_FLOOR_MHZ
        };
        Some(
            crate::core_voltage::DeferredCoreVoltageSampler::with_clock_tolerance(
                entry.pci_bus_id.clone(),
                plan.target_mv,
                plan.lock_mhz,
                tol,
            ),
        )
    }

    /// Marks deferred `--core-voltage` as skipped on `dev_idx` (stock clock gate did not pass;
    /// zero voltage writes performed, mining continues at stock voltage).
    pub(crate) fn mark_deferred_core_voltage_skipped(&self, dev_idx: i32) {
        let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.iter_mut().find(|e| e.dev_idx == dev_idx) {
            entry.deferred_core_voltage = None;
            entry.core_voltage_active = false;
        }
    }

    /// Applies the deferred loaded-reference `--core-voltage` on a low-floor die (Batch 9 Step 2).
    /// Caller MUST have drained the GPU burst queue first. Persists `RestoreJournal` with RM
    /// voltage preimage BEFORE the first hardware write.
    pub(crate) fn apply_deferred_core_voltage(
        &self,
        dev_idx: i32,
        loaded_volt_uv: u32,
        median_sm_mhz: u32,
    ) -> Result<CoreVoltagePreimage> {
        let (pci, plan) = {
            let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard
                .iter_mut()
                .find(|e| e.dev_idx == dev_idx)
                .ok_or_else(|| anyhow::anyhow!("GPU [{dev_idx}] has no clock restore entry"))?;
            let plan = entry.deferred_core_voltage.take().ok_or_else(|| {
                anyhow::anyhow!("GPU [{dev_idx}] has no deferred core-voltage plan")
            })?;
            (entry.pci_bus_id.clone(), plan)
        };
        let pre = crate::core_voltage::apply_live_with_loaded_ref(
            &pci,
            plan.target_mv,
            plan.autotune,
            true,
            plan.configured_offset_mhz,
            Some(loaded_volt_uv),
            |pre| {
                let dir = crate::restore_journal::journal_dir().ok_or_else(|| {
                    anyhow::anyhow!(
                        "no writable restore journal directory ($FP8_RUNTIME_DIR, /run/fp8-miner, $XDG_RUNTIME_DIR) — refusing voltage write without durable preimage"
                    )
                })?;
                let mut j = plan.base_journal.clone();
                j.orig_volt_floor_off_uv = Some(pre.orig_floor_off_uv);
                j.orig_volt_cap_off_uv = Some(pre.orig_cap_off_uv);
                j.orig_curve_shift_uv = Some(pre.orig_curve_shift_uv);
                j.rm_voltage_driver = Some(pre.driver_version.clone());
                crate::restore_journal::write_in(&dir, &j)?;
                Ok(())
            },
        )
        .with_context(|| {
            format!(
                "GPU [{dev_idx}] (pci={pci}) deferred --core-voltage {} mV failed",
                plan.target_mv
            )
        })?;
        ok!(
            "[fp8-miner][gpu={dev_idx} pci={pci}] applied deferred NVVDD core voltage target: {} mV (driver {}, loaded_sm={median_sm_mhz} MHz / lock {} MHz, loaded_volt={:.1} mV, VFE untouched)",
            plan.target_mv,
            pre.driver_version,
            plan.lock_mhz,
            f64::from(loaded_volt_uv) / 1000.0
        );
        if let Ok(mut pending) = pending_clock_restores().lock()
            && let Some(p) = pending.iter_mut().find(|p| p.dev_idx == dev_idx)
        {
            p.core_voltage_preimage = Some(pre.clone());
        }
        let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.iter_mut().find(|e| e.dev_idx == dev_idx) {
            entry.core_voltage_preimage = Some(pre.clone());
        }
        Ok(pre)
    }

    /// Runtime-guarded core offset write (Batch 9 Step 1): blocks any positive offset write while
    /// `--core-voltage` is active on this GPU so no future runtime path can break OQ-054 silently.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn set_runtime_core_offset_mhz(&self, dev_idx: i32, offset_mhz: i32) -> Result<()> {
        let guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard
            .iter()
            .find(|e| e.dev_idx == dev_idx)
            .ok_or_else(|| anyhow::anyhow!("GPU [{dev_idx}] has no active clock restore entry"))?;
        entry.check_runtime_offset_write(offset_mhz)?;
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("NVML session unavailable for GPU [{dev_idx}]"))?;
        session
            .set_core_clock_offset_mhz(&entry.handle, offset_mhz)
            .map_err(|rc| {
                anyhow::anyhow!(
                    "GPU [{dev_idx}] NVML set_core_clock_offset_mhz({offset_mhz:+} MHz) failed (rc={rc})"
                )
            })
    }

    /// Explicitly restores one GPU's NVML core offset, locked clocks, and power limit back to
    /// stock (called BEFORE parking/leaking a poisoned handle during single-GPU quarantine).
    pub(crate) fn restore_gpu(&self, dev_idx: i32) -> bool {
        let Some(ref session) = self.session else {
            return false;
        };
        let entry = {
            let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pos) = guard.iter().position(|e| e.dev_idx == dev_idx) else {
                return false;
            };
            guard.swap_remove(pos)
        };
        Self::restore_entry(session, &entry);
        if let Ok(mut pending) = pending_clock_restores().lock() {
            pending.retain(|p| p.dev_idx != dev_idx);
        }
        true
    }
}

impl Drop for MinerClockGuards {
    fn drop(&mut self) {
        let Some(ref session) = self.session else {
            return;
        };
        let entries = {
            let mut guard = self.restores.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for entry in &entries {
            Self::restore_entry(session, entry);
        }
        // Clear the emergency-restore list only now: a second signal arriving while the loop
        // above is still running must still find the entries (a duplicate restore is harmless).
        if let Ok(mut pending) = pending_clock_restores().lock() {
            pending.clear();
        }
    }
}

/// Runs the Batch 9 Step 2 deferred loaded-reference `--core-voltage` warm-up + 5 Hz sampling
/// + apply + post-apply selftest loop on a synchronous `GpuPipeline` (`bench-pipeline` / `bench`).
///
/// No-op on high-floor dies (GB202/GB203, which already applied at startup) or when `--core-voltage`
/// is not active. If `stop_requested()` becomes true during warm-up or sampling (e.g. SIGINT),
/// returns immediately with ZERO voltage writes and ZERO journal voltage fields.
pub(crate) fn run_deferred_core_voltage_for_pipeline<F>(
    device: i32,
    canonical_pci: &str,
    pipe: &mut GpuPipeline,
    clock_guard: &MinerClockGuards,
    mut stop_requested: F,
) -> Result<()>
where
    F: FnMut() -> bool,
{
    let Some(mut sampler) = clock_guard.deferred_core_voltage_sampler(device) else {
        return Ok(());
    };
    let nvml = NvmlSession::shared().and_then(|s| {
        let h = s.device_by_pci_bus_id(canonical_pci).ok()?;
        Some((s, h))
    });
    // Calibrate chunk size to ~150 ms so we sample smoothly at 5 Hz without long blocking stalls.
    let probe_rounds = 32u32;
    let t_cal = Instant::now();
    pipe.run_rounds(0, probe_rounds, false)?;
    let cal_ms = (t_cal.elapsed().as_secs_f64() * 1000.0).max(1.0);
    let chunk_rounds = ((150.0 / (cal_ms / f64::from(probe_rounds))).round() as u32).clamp(4, 512);

    let mut nonce = u64::from(probe_rounds);
    let mut cv_backend: Option<crate::core_voltage::LiveCoreVoltageBackend> = None;

    while !stop_requested() && !sampler.is_completed() {
        let executed = pipe.run_rounds(nonce, chunk_rounds, false)?;
        nonce = nonce.wrapping_add(u64::from(executed));
        if stop_requested() || executed == 0 {
            return Ok(());
        }
        let now = Instant::now();
        let decision = if sampler.sample_due(now) {
            if cv_backend.is_none() {
                cv_backend = crate::core_voltage::LiveCoreVoltageBackend::open(canonical_pci).ok();
            }
            let sm_clk = nvml
                .as_ref()
                .and_then(|(s, h)| s.poll_device_fast(h).sm_clock_mhz);
            let meas_uv = cv_backend.as_ref().and_then(|b| b.read_meas_volt_uv());
            sampler.observe(now, true, sm_clk, meas_uv)
        } else {
            sampler.observe(now, true, None, None)
        };
        if let Some(dec) = decision {
            cv_backend = None;
            match dec {
                crate::core_voltage::DeferredVoltageDecision::Skip { reason } => {
                    warn!("{reason}");
                    clock_guard.mark_deferred_core_voltage_skipped(device);
                }
                crate::core_voltage::DeferredVoltageDecision::Apply {
                    median_sm_mhz,
                    median_loaded_volt_uv,
                    ..
                } => {
                    // `pipe.run_rounds` completed synchronously so the GPU burst queue is drained.
                    let apply_and_verify = clock_guard
                        .apply_deferred_core_voltage(device, median_loaded_volt_uv, median_sm_mhz)
                        .and_then(|_| crate::canary::run_selftest(device));
                    match apply_and_verify {
                        Ok(rep) => {
                            warn!(
                                "[core-voltage][gpu={device} pci={canonical_pci}] post-apply selftest PASS (B200 0-ULP + Layer A {}/{} SMs + Layer B DMR)",
                                rep.layer_a_canary.raw.sms_tested, rep.layer_a_canary.raw.sm_count
                            );
                        }
                        Err(e) => {
                            clock_guard.zero_offset_before_drain(device);
                            clock_guard.restore_gpu(device);
                            return Err(e);
                        }
                    }
                }
            }
        }
    }
    pipe.clear_hits()?;
    Ok(())
}

/// Bounded concurrency semaphore for multi-GPU `B`-matrix rebuilds (`2` on `>= 4`-GPU rigs,
/// `1` on `2..=3`-GPU rigs) smoothing 12V PSU rail transients and host CUDA lock contention.
pub(crate) struct RebuildSemaphore {
    state: Mutex<usize>,
    cvar: Condvar,
}

pub(crate) struct RebuildPermit<'a> {
    sem: &'a RebuildSemaphore,
}

impl Drop for RebuildPermit<'_> {
    fn drop(&mut self) {
        let mut avail = self.sem.state.lock().unwrap_or_else(|e| e.into_inner());
        *avail += 1;
        self.sem.cvar.notify_one();
    }
}

impl RebuildSemaphore {
    pub(crate) fn for_gpu_count(gpu_count: usize) -> Self {
        let max_concurrent = if gpu_count >= 4 { 2 } else { 1 };
        Self {
            state: Mutex::new(max_concurrent),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn acquire(&self, stop: &AtomicBool) -> Option<RebuildPermit<'_>> {
        let mut avail = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while *avail == 0 {
            if should_stop(stop) {
                return None;
            }
            let (guard, _) = self
                .cvar
                .wait_timeout(avail, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner());
            avail = guard;
        }
        *avail -= 1;
        Some(RebuildPermit { sem: self })
    }
}

/// Computes per-GPU periodic SDC canary phase stagger so multi-GPU rigs never stall all GPUs
/// simultaneously on the periodic canary timer.
pub(crate) fn canary_phase_offset_secs(
    gpu_ordinal: usize,
    gpu_count: usize,
    sdc_canary_secs: u64,
) -> u64 {
    if gpu_count <= 1 || sdc_canary_secs == 0 {
        return 0;
    }
    (gpu_ordinal as u64).saturating_mul(sdc_canary_secs / (gpu_count as u64))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FaultDecision {
    Quarantine { remaining_healthy: usize },
    EscalateFatal { reason: String },
}

/// Fleet-wide fault policy coordinator implementing tiered isolation vs. `EX_GPU_FATAL (42)`:
/// - Bus/driver-wide (`code == 46` or `>= 2` GPUs faulting within 60 s) -> `EscalateFatal`.
/// - Single-GPU sticky fault under `Isolate` -> `Quarantine` while healthy count >= `min_healthy_gpus`.
/// - Single-GPU sticky fault under `ExitFatal` or below `min_healthy_gpus` -> `EscalateFatal`.
pub(crate) struct FleetFaultTracker {
    total_gpus: usize,
    policy: GpuFaultPolicy,
    min_healthy_gpus: usize,
    faulted_gpus: HashMap<i32, Instant>,
}

impl FleetFaultTracker {
    pub(crate) fn new(total_gpus: usize, policy: GpuFaultPolicy, min_healthy_gpus: usize) -> Self {
        Self {
            total_gpus,
            policy,
            min_healthy_gpus: min_healthy_gpus.max(1),
            faulted_gpus: HashMap::new(),
        }
    }

    pub(crate) fn record_gpu_fault(
        &mut self,
        dev_idx: i32,
        is_bus_wide: bool,
        detail: &str,
        now: Instant,
    ) -> FaultDecision {
        self.faulted_gpus.insert(dev_idx, now);

        if is_bus_wide {
            return FaultDecision::EscalateFatal {
                reason: format!("bus/driver-wide GPU fault on GPU [{dev_idx}]: {detail}"),
            };
        }
        if self.policy == GpuFaultPolicy::ExitFatal {
            return FaultDecision::EscalateFatal {
                reason: detail.to_string(),
            };
        }

        let recent_window = Duration::from_secs(MULTI_GPU_FAULT_BURST_WINDOW_SECS);
        let recent_fault_count = self
            .faulted_gpus
            .values()
            .filter(|&&ts| now.saturating_duration_since(ts) <= recent_window)
            .count();
        if recent_fault_count >= 2 {
            return FaultDecision::EscalateFatal {
                reason: format!(
                    "{recent_fault_count} GPUs faulted within {MULTI_GPU_FAULT_BURST_WINDOW_SECS}s (latest GPU [{dev_idx}]: {detail})"
                ),
            };
        }

        let remaining_healthy = self.total_gpus.saturating_sub(self.faulted_gpus.len());
        if remaining_healthy < self.min_healthy_gpus {
            return FaultDecision::EscalateFatal {
                reason: format!(
                    "healthy GPUs dropped to {remaining_healthy} < min_healthy_gpus {} after GPU [{dev_idx}] fault: {detail}",
                    self.min_healthy_gpus
                ),
            };
        }

        FaultDecision::Quarantine { remaining_healthy }
    }
}

/// Consecutive paused or failed `getMiningInfo` polls after which the gateway job is retired
/// (Pearl reference miner: `async_loop_manager._MAX_STALE_JOB_POLLS`).
const GATEWAY_MAX_FAILED_POLLS: u32 = 3;

fn trigger_all_abort_handles(
    abort_handles: &Mutex<Vec<Option<fp8_cuda_sys::PipelineAbortHandle>>>,
) {
    if let Ok(handles) = abort_handles.lock() {
        for h in handles.iter().flatten() {
            h.trigger();
        }
    }
}

/// Joins `handle` up to `deadline` during Tier-2 fatal exit so a wedged background thread can
/// never block `exit(EX_GPU_FATAL)`.
fn join_handle_bounded(handle: thread::JoinHandle<()>, deadline: Instant, label: &str) {
    while !handle.is_finished() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    if handle.is_finished() {
        let _ = handle.join();
    } else {
        fatal!(
            "[fp8-miner] Tier-2 fatal drain timeout: abandoning unresponsive '{label}' thread for clean exit {EX_GPU_FATAL}"
        );
    }
}

struct SubmitTask {
    device_idx: i32,
    job: ActiveJob,
    pipe_cfg: Fp8PipelineConfig,
    openings: ExtractedHitOpenings,
}

struct GatewaySubmitTask {
    device_idx: i32,
    job: ActiveJob,
    wire: GatewayMiningJob,
    verified: VerifiedPlainProofV4,
}

struct WorkerExitGuard {
    exited: Arc<AtomicBool>,
    fatal: FatalExitSignal,
    stop: Arc<AtomicBool>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.fatal
                .trigger(&self.stop, "GPU worker thread panicked".to_string());
        }
        self.exited.store(true, Ordering::Release);
        self.fatal.notify_all();
    }
}

/// Whether a GPU of this class mines the L2-resident `--preset efficiency` shape with every
/// preset (no explicit config file). RTX 5090 only, from the M3 measurements of 2026-12-01
/// (internal test notes F1/F3, all VERIFIED): with memory free the
/// L2-resident `3840x13056x4096` matches the old `4096x10880x5120` (Max -0.17 % / +0.1 % TH/s
/// across two sessions, Balanced -0.35 % TH/s and +1.1 % TH/W), and it is the shape every
/// measured M3 point (memory 810 under a full SM lock) uses: the old shape streams B from VRAM
/// and loses 10-15 % TH/s with memory locked below P1. Other SKUs keep their config default
/// shape for Balanced / Max (their L2 shapes are measured on a test rig only with memory free).
pub(crate) fn l2_shape_for_every_preset(sm_count: i32, l2_cache_bytes: usize) -> bool {
    const MIB: usize = 1024 * 1024;
    sm_count >= 128 || l2_cache_bytes >= 80 * MIB
}

/// `mine` launch geometry and swizzle group: the per-SKU `--preset efficiency` operating point
/// when the preset applies (on the RTX 5090: any preset, [`l2_shape_for_every_preset`]) without
/// an explicit config file, else the SKU profile defaults.
pub(crate) fn mine_shape_and_swizzle(
    efficiency_preset: bool,
    sm_count: i32,
    l2_cache_bytes: usize,
    sku: &SkuProfile,
) -> (i32, i32, i32, i32) {
    if efficiency_preset {
        efficiency_geometry_and_swizzle_for_device(sm_count, l2_cache_bytes)
    } else {
        (
            sku.default_m as i32,
            sku.default_n as i32,
            sku.default_k as i32,
            sku.swizzle_group as i32,
        )
    }
}

/// Resolves the `(M, N, K, swizzle)` launch shape for a SKU + optional `--profile` geometry and
/// memory clock (Batch 9 Step 3):
/// - Memory clock `<= LOW_MEM_SHAPE_MAX_MHZ` (e.g. 810 MHz) starts on the card's L2-fit shape
///   when one exists (s11: 5090 `3840x13056x4096`, 5070 Ti `2048x8960x3072`, 5060 Ti `1536x8448x2304`).
/// - Otherwise `profile_geometry == Some("efficiency")` (or RTX 5090 with `l2_shape_for_every_preset`)
///   uses the per-SKU efficiency shape (`1792x6400x4608` swz 10 on 5070 Ti, `1536x4608x4096` swz 6 on 5060 Ti).
/// - Otherwise returns the SKU default shape.
pub(crate) fn resolve_profile_shape_for_sku(
    sku: &SkuProfile,
    profile_geometry: Option<&str>,
    mem_clock_mhz: Option<u32>,
) -> (i32, i32, i32, i32) {
    let sm_count = sku.sm_count as i32;
    let l2_bytes = (sku.l2_cache_mb as usize) * 1024 * 1024;
    if mem_clock_is_low(mem_clock_mhz) == Some(true)
        && let Some(low) = low_mem_shape_for_device(sm_count, l2_bytes)
    {
        return (low.m, low.n, low.k, low.swz);
    }
    let use_eff = match profile_geometry {
        Some("efficiency") => true,
        Some(_) => l2_shape_for_every_preset(sm_count, l2_bytes),
        None => false,
    };
    mine_shape_and_swizzle(use_eff, sm_count, l2_bytes, sku)
}

/// The `(M, N, K, swizzle)` `mine` launches on one GPU (before any proof-size K change): the
/// SKU file when one is given, else the efficiency shape with `efficiency_geometry` or on the
/// RTX 5090 ([`l2_shape_for_every_preset`]), else the embedded SKU default.
pub(crate) fn mine_launch_shape(
    info: &DeviceInfo,
    config_path: Option<&PathBuf>,
    efficiency_geometry: bool,
) -> Result<(SkuProfile, (i32, i32, i32, i32))> {
    let sku = resolve_sku_for_device(info, config_path)?;
    let shape = mine_shape_and_swizzle(
        (efficiency_geometry || l2_shape_for_every_preset(info.sm_count, info.l2_cache_bytes))
            && config_path.is_none(),
        info.sm_count,
        info.l2_cache_bytes,
        &sku,
    );
    Ok((sku, shape))
}

/// A `mine` launch geometry: `(M, N, K)` and the swizzle group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MineShape {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub swz: i32,
}

impl MineShape {
    pub(crate) const fn new(m: i32, n: i32, k: i32, swz: i32) -> Self {
        Self { m, n, k, swz }
    }
}

impl std::fmt::Display for MineShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}x{} swz {}", self.m, self.n, self.k, self.swz)
    }
}

/// Memory clock (MHz) at or below which a GPU runs at low memory (P5 810, P8 405): the L2-fit
/// shape of [`low_mem_shape_for_device`] applies. P3 (7,001) and above count as full memory
/// ([`FULL_MEM_SHAPE_MIN_MHZ`]); in between the current shape is kept.
pub(crate) const LOW_MEM_SHAPE_MAX_MHZ: u32 = 2_000;
/// Memory clock (MHz) at or above which a GPU runs at full memory: the default shape applies.
pub(crate) const FULL_MEM_SHAPE_MIN_MHZ: u32 = 2_500;

/// The round shape for a GPU whose memory runs at ~810 MHz: the whole working set
/// (`B + 2A`, <= 82 % of L2) stays in L2, so the low memory clock costs no TH/s under a full SM
/// lock. Only the cards measured on silicon have one (2026-12-05, option 1: memory 810
/// only; Max / Balanced at full memory keep their shapes; internal test notes):
/// - RTX 5090 (170 SMs, 96 MiB): `3840x13056x4096` swz 6, the shape it already mines at (M3).
/// - RTX 5070 Ti (70 SMs, 48 MiB): `2048x8960x3072` swz 10. s11 at 2392 MHz + 740 mV, memory
///   810, vs `1792x6400x4096`: +0.16 % TH/s, +0.29 % TH/W (0.876), abort 1.07 ms.
/// - RTX 5060 Ti (36 SMs, 32 MiB): `1536x8448x2304` swz 6. s11 at 2000 MHz, memory 810, vs the
///   Eco shape `2304x7680x2048`: -0.04 % TH/s (flat), +0.52 % TH/W, abort 1.73 -> 1.13 ms.
///
/// RTX 5080, RTX 5070 and anything else: `None` (keep the default until measured).
pub(crate) fn low_mem_shape_for_device(sm_count: i32, l2_cache_bytes: usize) -> Option<MineShape> {
    const MIB: usize = 1024 * 1024;
    if l2_shape_for_every_preset(sm_count, l2_cache_bytes) {
        Some(MineShape::new(3840, 13056, 4096, 6))
    } else if (56..76).contains(&sm_count) && (44 * MIB..60 * MIB).contains(&l2_cache_bytes) {
        Some(MineShape::new(2048, 8960, 3072, 10))
    } else if (32..40).contains(&sm_count) && (28 * MIB..44 * MIB).contains(&l2_cache_bytes) {
        Some(MineShape::new(1536, 8448, 2304, 6))
    } else {
        None
    }
}

/// Memory regime of a sampled memory clock: `Some(true)` low (<= [`LOW_MEM_SHAPE_MAX_MHZ`]),
/// `Some(false)` full (>= [`FULL_MEM_SHAPE_MIN_MHZ`]), `None` in between or unknown.
pub(crate) fn mem_clock_is_low(mem_mhz: Option<u32>) -> Option<bool> {
    match mem_mhz? {
        m if m <= LOW_MEM_SHAPE_MAX_MHZ => Some(true),
        m if m >= FULL_MEM_SHAPE_MIN_MHZ => Some(false),
        _ => None,
    }
}

/// Picks the round shape from the memory clock the GPU actually runs, whoever set it (our
/// profiles, `--mem-clock`, autotune, LACT, Afterburner, HiveOS). It never changes a clock.
/// The memory clock is sampled while the GPU mines (idle reads P8 and says nothing); a switch
/// needs [`Self::STREAK`] samples in a row of the other regime, [`Self::POLL`] apart, and at
/// least [`Self::SETTLE`] after the last switch, so a dev-fee or job switch never flaps it.
#[derive(Debug, Clone)]
pub(crate) struct MemShapeSwitch {
    base: MineShape,
    low: MineShape,
    on_low: bool,
    streak: u8,
    last_poll: Option<Instant>,
    last_change: Instant,
}

impl MemShapeSwitch {
    pub(crate) const POLL: Duration = Duration::from_secs(15);
    pub(crate) const SETTLE: Duration = Duration::from_secs(60);
    pub(crate) const STREAK: u8 = 2;

    /// `None` when there is nothing to switch between (no low-memory shape, an explicit SKU
    /// config file, or the default already is the low-memory shape).
    pub(crate) fn new(
        base: MineShape,
        low: Option<MineShape>,
        start_low: bool,
        now: Instant,
    ) -> Option<Self> {
        let low = low.filter(|l| *l != base)?;
        Some(Self {
            base,
            low,
            on_low: start_low,
            streak: 0,
            last_poll: None,
            last_change: now,
        })
    }

    pub(crate) fn current(&self) -> MineShape {
        if self.on_low { self.low } else { self.base }
    }

    pub(crate) fn on_low(&self) -> bool {
        self.on_low
    }

    /// Feeds one memory clock sample; returns the shape to rebuild at when it should change.
    pub(crate) fn observe(
        &mut self,
        mem_mhz: Option<u32>,
        mining: bool,
        now: Instant,
    ) -> Option<MineShape> {
        if !mining {
            self.streak = 0;
            return None;
        }
        if self
            .last_poll
            .is_some_and(|t| now.saturating_duration_since(t) < Self::POLL)
        {
            return None;
        }
        self.last_poll = Some(now);
        match mem_clock_is_low(mem_mhz) {
            Some(want_low) if want_low != self.on_low => {
                self.streak = self.streak.saturating_add(1);
                if self.streak >= Self::STREAK
                    && now.saturating_duration_since(self.last_change) >= Self::SETTLE
                {
                    self.on_low = want_low;
                    self.streak = 0;
                    self.last_change = now;
                    return Some(self.current());
                }
                None
            }
            _ => {
                self.streak = 0;
                None
            }
        }
    }
}

/// Log line for a memory-clock shape choice (startup or a runtime switch).
pub(crate) fn mem_shape_message(mem_mhz: Option<u32>, to_low: bool, shape: MineShape) -> String {
    let mem = mem_mhz.map_or_else(|| "unknown".to_string(), |m| format!("{m} MHz"));
    if to_low {
        format!(
            "Shape: memory at {mem} (<= {LOW_MEM_SHAPE_MAX_MHZ} MHz) -> L2-fit shape {shape} (whole working set in L2)"
        )
    } else {
        format!("Shape: memory at {mem} (>= {FULL_MEM_SHAPE_MIN_MHZ} MHz) -> default shape {shape}")
    }
}

/// Whether `m x n x k` keeps `B` resident in an L2 of `l2_cache_bytes` (Tier-S): the shapes on
/// which a memory clock below P1 costs no TH/s under a full SM lock (M3).
pub(crate) fn shape_is_l2_resident(m: i32, n: i32, k: i32, l2_cache_bytes: usize) -> bool {
    fp8_protocol::sku::SkuProfile::classify_l2_residency(
        m as usize,
        n as usize,
        k as usize,
        l2_cache_bytes,
    ) == fp8_protocol::sku::L2ResidencyTier::TierS
}

/// Dispatches embedded SKU defaults cleanly on `(sm_count, l2_cache_bytes, total_vram_bytes)`
/// covering all 6 Blackwell consumer SKUs (`5090`, `5080`, `5070ti`, `5070`, `5060ti_16gb`, `5060ti_8gb`).
pub(crate) fn resolve_sku_for_device(
    dev: &DeviceInfo,
    config_path: Option<&PathBuf>,
) -> Result<SkuProfile> {
    if let Some(p) = config_path {
        return SkuProfile::from_toml_file(p);
    }
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;
    let embedded = if dev.sm_count >= 128 || dev.l2_cache_bytes >= 80 * MIB {
        EMBED_RTX5090_TOML
    } else if dev.sm_count >= 76 || dev.l2_cache_bytes >= 60 * MIB {
        EMBED_RTX5080_TOML
    } else if dev.sm_count >= 56 {
        EMBED_RTX5070TI_TOML
    } else if dev.sm_count >= 40 {
        EMBED_RTX5070_TOML
    } else if dev.total_vram_bytes >= 12 * GIB {
        EMBED_RTX5060TI_16GB_TOML
    } else {
        EMBED_RTX5060TI_8GB_TOML
    };
    SkuProfile::from_toml_str(embedded)
}

/// Computes the per-burst round cap combining `batch_rounds`, duty-cycle throttling (`<= 8 ms`),
/// and adaptive desktop frame-aware `burst_cap_ms` (`0` = uncapped).
pub(crate) fn compute_rounds_cap(
    batch_rounds: u32,
    throttled: bool,
    burst_cap_ms: u32,
    last_round_ms: f64,
) -> u32 {
    let limit_ms = match (throttled, burst_cap_ms) {
        (true, 0) => Some(8.0f64),
        (true, cap) => Some(8.0f64.min(f64::from(cap))),
        (false, 0) => None,
        (false, cap) => Some(f64::from(cap)),
    };
    let Some(limit) = limit_ms else {
        return batch_rounds;
    };
    if last_round_ms > 0.0 {
        batch_rounds.min(((limit / last_round_ms).floor() as u32).max(1))
    } else {
        1
    }
}

/// QW1 `--yield-on-load` (default off): the inter-burst sleep actually applied this burst. With
/// the option off it is `yield_ms` as configured; with it on, `yield_ms` applies only while the
/// watchdog reports other GPU load (or cannot rule it out), otherwise 0.
pub(crate) fn effective_yield_ms(yield_ms: u64, yield_on_load: bool, ext_gpu_load: bool) -> u64 {
    if yield_on_load && !ext_gpu_load {
        0
    } else {
        yield_ms
    }
}

/// The 2-deep zero-bubble burst queue is used only with no throttle, no inter-burst sleep and
/// no desktop burst cap; otherwise the worker runs one burst at a time so pacing is exact.
pub(crate) fn use_double_buffer_for(throttled: bool, yield_ms: u64, burst_cap_ms: u32) -> bool {
    !throttled && yield_ms == 0 && burst_cap_ms == 0
}

/// Quantizes a requested burst size into `{1, 2, 4, 8, 16, 32, 64}` capped by `max_chunk` (and 64)
/// so CUDA graph cache keys stay bounded inside the 24-entry LRU table with zero steady-state misses.
pub(crate) fn quantize_chunk_pow2(raw: u32, max_chunk: u32) -> u32 {
    let cap = raw.min(max_chunk).min(64);
    if cap <= 1 {
        return cap;
    }
    1u32 << (31 - cap.leading_zeros())
}

/// `K` for the pipeline under a session encoding: the configured `K` when the proof fits the
/// line cap, else the largest smaller legal `K` that does (see `fp8_net_stratum::proof_size`).
pub(crate) fn select_pipeline_k_for_encoding(
    enc: ResolvedProofEncoding,
    h: usize,
    w: usize,
    configured_k: i32,
) -> Option<i32> {
    let k = usize::try_from(configured_k).ok()?;
    fp8_net_stratum::proof_size::select_k_for_encoding(enc, h, w, k)
        .and_then(|k| i32::try_from(k).ok())
}

/// The largest pipeline `K` one GPU worker may build: the configured `K`, lowered for the rest
/// of the run whenever the VRAM fallback ladder steps `K` down. The proof-size guard selects the
/// session `K` under this ceiling, so it can restore `K` after a pool failover but can never
/// undo a VRAM step-down (H3).
#[derive(Debug)]
pub(crate) struct PipelineKCeiling {
    vram_capped_k: std::cell::Cell<i32>,
}

impl PipelineKCeiling {
    pub(crate) fn new(configured_k: i32) -> Self {
        Self {
            vram_capped_k: std::cell::Cell::new(configured_k),
        }
    }

    pub(crate) fn get(&self) -> i32 {
        self.vram_capped_k.get()
    }

    /// Starts over at `k` for a new round shape (memory-clock shape switch): the VRAM ladder
    /// lowers it again if the new shape needs that.
    pub(crate) fn reset(&self, k: i32) {
        self.vram_capped_k.set(k);
    }

    /// Records a VRAM-pressure step-down to `new_k`.
    pub(crate) fn on_vram_fallback(&self, new_k: i32) {
        self.vram_capped_k.set(self.get().min(new_k));
    }

    /// `K` the proof-size guard wants for this session encoding and tile (`None`: nothing fits).
    pub(crate) fn session_k(&self, enc: ResolvedProofEncoding, h: usize, w: usize) -> Option<i32> {
        select_pipeline_k_for_encoding(enc, h, w, self.get())
    }
}

/// Log line for a proof-size guard rebuild from `cur_k` to `new_k`: lowering K because the
/// proof line would exceed the session's cap, or restoring it once it fits again (L2).
pub(crate) fn proof_size_guard_message(
    enc: ResolvedProofEncoding,
    h: usize,
    w: usize,
    cur_k: i32,
    new_k: i32,
    configured_k: i32,
) -> String {
    if new_k > cur_k {
        format!(
            "Proof-size guard: tile {h}x{w} at K={new_k} fits the {} proof line cap ({} B) again; restoring K={new_k} (was K={cur_k}, configured K={configured_k})",
            enc.as_str(),
            enc.max_line_bytes()
        )
    } else {
        format!(
            "Proof-size guard: tile {h}x{w} at K={cur_k} gives a {} proof line over the {} B cap; rebuilding at K={new_k} (configured K={configured_k})",
            enc.as_str(),
            enc.max_line_bytes()
        )
    }
}

/// K the worker allocates first: with a pinned Stratum encoding the session K is known before
/// the pool connects, so the arena is built once at that K instead of at the configured K and
/// then rebuilt (L2). `None`: no legal K fits the pinned encoding.
pub(crate) fn startup_pipeline_k(
    pinned: Option<ResolvedProofEncoding>,
    h: usize,
    w: usize,
    configured_k: i32,
) -> Option<i32> {
    match pinned {
        Some(enc) => select_pipeline_k_for_encoding(enc, h, w, configured_k),
        None => Some(configured_k),
    }
}

/// Which per-GPU share counter a submitted share lands in (Q8): a stale-job rejection is counted
/// in `stale_jobs`, not `hits_rejected`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShareTally {
    Accepted,
    Rejected,
    Stale,
    /// The upstream refused the share for lack of room (pearl-gateway `proof submission queue
    /// full`): backpressure, not a verdict on the share.
    Backpressure,
}

/// Tally of one Stratum pool share outcome (`accepted`, pool `reason`).
pub(crate) fn tally_pool_share(accepted: bool, reason: Option<&str>) -> ShareTally {
    match reason {
        _ if accepted => ShareTally::Accepted,
        // A frame this miner refused itself (e.g. over the line cap) is not a pool verdict.
        Some(r)
            if r.trim_start()
                .starts_with(fp8_net_stratum::LOCAL_REJECT_TAG) =>
        {
            ShareTally::Rejected
        }
        Some(r) if fp8_net_gateway::is_stale_job_rejection(r) => ShareTally::Stale,
        _ => ShareTally::Rejected,
    }
}

/// Whether a `submitPlainProof` error is the gateway's full proof queue (`MINER_RPC_MAX_PENDING`),
/// i.e. ZK proving falling behind the share rate.
pub(crate) fn is_gateway_queue_full(message: &str) -> bool {
    message.to_ascii_lowercase().contains("queue full")
}

/// Tally of one pearl-gateway `submitPlainProof` result.
///
/// `Ok(true)` means the gateway QUEUED the proof (`"submitted"`); in gateway pool mode the pool's
/// own verdict never reaches the miner (OQ-024), so the console labels this count `queued`.
pub(crate) fn tally_gateway_submit(res: &Result<bool>) -> ShareTally {
    match res {
        Ok(true) => ShareTally::Accepted,
        Err(e) if is_gateway_queue_full(&format!("{e:#}")) => ShareTally::Backpressure,
        Err(e) if fp8_net_gateway::is_stale_job_rejection(&format!("{e:#}")) => ShareTally::Stale,
        Ok(false) | Err(_) => ShareTally::Rejected,
    }
}

/// R5b-05 (OQ-024): compact `nbits` threshold (`D_BTC < 5.2M`) above which an RTX 5090 in
/// `pearl-gateway` mode will generate shares faster than the gateway's ZK prover can prove them.
pub(crate) const GATEWAY_LOW_DIFF_NBITS_THRESHOLD: u32 = 0x1a03_3eef;

/// Returns a warning if `share_nbits` is easier (higher target) than [`GATEWAY_LOW_DIFF_NBITS_THRESHOLD`].
pub(crate) fn gateway_low_diff_warning(share_nbits: u32) -> Option<String> {
    let cur = zk_pow::v2::api::proof_utils::nbits_to_difficulty(share_nbits);
    let thr = zk_pow::v2::api::proof_utils::nbits_to_difficulty(GATEWAY_LOW_DIFF_NBITS_THRESHOLD);
    if cur > thr {
        Some(format!(
            "[gateway] WARNING: share_nbits=0x{share_nbits:08x} is below the ~5.2M D_BTC gateway proving floor (0x{GATEWAY_LOW_DIFF_NBITS_THRESHOLD:08x}); raise POOL_DIFFICULTY on pearl-gateway to avoid proof-queue backlog (R5b-05)"
        ))
    } else {
        None
    }
}

/// Counts one submitted share in `g` per its [`ShareTally`].
pub(crate) fn count_submitted_share(g: &mut GpuTelemetrySnapshot, tally: ShareTally) {
    g.hits_submitted += 1;
    match tally {
        ShareTally::Accepted => g.hits_accepted += 1,
        ShareTally::Rejected => g.hits_rejected += 1,
        ShareTally::Stale => g.stale_jobs += 1,
        ShareTally::Backpressure => g.hits_dropped_backpressure += 1,
    }
}

/// Classifies whether a pool share rejection `reason` indicates an unsupported tile/shape/proof
/// layout (eligible for automatic `16x32 -> 4x128` fallback), explicitly excluding normal
/// operational rejections (`stale`, `job not found`, `low diff`, `timeout`).
pub(crate) fn is_tile_rejection_reason(reason: Option<&str>) -> bool {
    let Some(raw) = reason else {
        return false;
    };
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    // Rejections produced locally (e.g. an over-cap proof frame) say nothing about the pool.
    if lower.starts_with(fp8_net_stratum::LOCAL_REJECT_TAG) {
        return false;
    }
    for exclude in [
        "stale",
        "job not found",
        "job_not_found",
        "unknown job",
        "low diff",
        "low difficulty",
        "difficulty",
        "above target",
        "duplicate",
        "timeout",
        "timed out",
        "expired",
        "unauthorized",
        "not authorized",
        "rate limit",
    ] {
        if lower.contains(exclude) {
            return false;
        }
    }
    for include in [
        "tile",
        "shape",
        "layout",
        "proof",
        "invalid",
        "lottery",
        "dimension",
        "unsupported",
        "verify",
        "verification",
        "malformed",
    ] {
        if lower.contains(include) {
            return true;
        }
    }
    false
}

/// Computes effective GPU duty-cycle share during soft-start ramp.
/// Never bypassed at `gpu_share == 100`; gated strictly on `ramp_secs == 0 || gpu_share <= 25`.
pub(crate) fn compute_effective_share(gpu_share: u32, ramp_secs: u64, elapsed_s: f64) -> f64 {
    let target = gpu_share.clamp(1, 100) as f64;
    if ramp_secs == 0 || gpu_share <= 25 {
        target
    } else {
        let t = (elapsed_s.max(0.0) / ramp_secs as f64).min(1.0);
        (25.0 + (target - 25.0) * t).min(target)
    }
}

/// Seeds a per-GPU starting nonce with OS CSPRNG entropy in bits `[0..55]` and
/// `dev_idx & 0xFF` in bits `[56..63]` so restarts and cloned rigs never duplicate work.
pub(crate) fn seed_gpu_nonce(dev_idx: i32) -> Result<u64> {
    let mut buf = [0u8; 8];
    getrandom::getrandom(&mut buf)
        .map_err(|e| anyhow::anyhow!("OS CSPRNG failed seeding GPU {dev_idx} nonce: {e}"))?;
    let rand_u64 = u64::from_le_bytes(buf);
    Ok((((dev_idx as u64) & 0xFF) << 56) | (rand_u64 & 0x00FF_FFFF_FFFF_FFFF))
}

/// Atomically reserves up to `want` rounds against a shared `limit` across all GPUs.
#[allow(deprecated)]
pub(crate) fn try_reserve_rounds(counter: &AtomicU64, limit: u64, want: u32) -> u32 {
    let want_u64 = u64::from(want.max(1));
    let mut reserved = 0u32;
    let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur >= limit {
            reserved = 0;
            None
        } else {
            let take = want_u64.min(limit - cur);
            reserved = take as u32;
            Some(cur + take)
        }
    });
    reserved
}

/// Returns the next strictly smaller `(m, n, k)` shape in [`VRAM_SHAPE_LADDER`] compatible with
/// `(lottery_h, lottery_w)`, ordered by double-buffered footprint proxy `(2*m + n) * k`.
pub(crate) fn next_vram_fallback_shape(
    cur_m: i32,
    cur_n: i32,
    cur_k: i32,
    lottery_h: i32,
    lottery_w: i32,
) -> Option<(i32, i32, i32)> {
    let footprint = |m: i32, n: i32, k: i32| -> u64 {
        (2u64 * (m as u64) + (n as u64)).saturating_mul(k as u64)
    };
    let cur_fp = footprint(cur_m, cur_n, cur_k);
    VRAM_SHAPE_LADDER
        .iter()
        .copied()
        .find(|&(m, n, k)| footprint(m, n, k) < cur_fp && m % lottery_h == 0 && n % lottery_w == 0)
}

pub(crate) fn tier1_next_backoff(cur: Duration) -> Duration {
    match cur.as_secs() {
        0..=1 => Duration::from_secs(2),
        2..=3 => Duration::from_secs(4),
        4..=7 => Duration::from_secs(8),
        _ => Duration::from_secs(30),
    }
}

pub(crate) fn ema_update(prev: Option<f64>, sample: f64) -> f64 {
    match prev {
        None => sample,
        Some(p) => EMA_ALPHA * sample + (1.0 - EMA_ALPHA) * p,
    }
}

struct ThreadPanicGuard {
    label: &'static str,
    fatal: FatalExitSignal,
    stop: Arc<AtomicBool>,
}

impl Drop for ThreadPanicGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.fatal
                .trigger(&self.stop, format!("{} thread panicked", self.label));
        }
    }
}

/// Ties `guard` to the lifetime of a Stratum actor callback. The callback is owned by the
/// `fp8-stratum-io` thread, so if that thread unwinds from a panic the guard is dropped while
/// panicking and escalates, instead of the miner running on with no job updates.
fn escalate_actor_panics<F>(
    guard: ThreadPanicGuard,
    mut on_event: F,
) -> impl FnMut(StratumActorEvent) + Send + 'static
where
    F: FnMut(StratumActorEvent) + Send + 'static,
{
    move |ev| {
        let _escalate_on_unwind = &guard;
        on_event(ev)
    }
}

fn mask_wallet_for_log(wallet: &str) -> String {
    let chars: Vec<char> = wallet.chars().collect();
    if chars.len() <= 12 {
        wallet.to_string()
    } else {
        let head: String = chars[..8].iter().collect();
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{head}...{tail}")
    }
}

/// Returns true ONLY when the same upstream (`is_dev_fee` matches) advanced its job epoch
/// (`clean_jobs == true`) or `proposed_header.prev_block` changed — never on VarDiff bumps
/// and never across a dev-fee window boundary.
///
/// pearl-gateway is stricter: it refuses any proof whose header is not its current header, and in
/// pool mode every new pool job id gets a fresh extranonce2 (so a new merkle root) even on the
/// same block. For gateway jobs a changed `proposed_header` is therefore stale too; a VarDiff bump
/// keeps the header and stays fresh.
fn is_share_stale(task_job: &ActiveJob, current_job: Option<&ActiveJob>) -> bool {
    if matches!(task_job.upstream, ActiveUpstreamJob::Sim) {
        return false;
    }
    current_job.is_some_and(|cur| {
        cur.is_dev_fee == task_job.is_dev_fee
            && (cur.job_epoch != task_job.job_epoch
                || cur.proposed_header.prev_block != task_job.proposed_header.prev_block
                || (matches!(task_job.upstream, ActiveUpstreamJob::Gateway(_))
                    && matches!(cur.upstream, ActiveUpstreamJob::Gateway(_))
                    && cur.proposed_header.to_bytes() != task_job.proposed_header.to_bytes()))
    })
}

fn build_sim_job(nbits: u32) -> ActiveJob {
    let grandparent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x11u8; 32],
            merkle_root: [0x22u8; 32],
            timestamp: 1_770_000_000,
            nbits,
        },
        proof_commitment: [0x33u8; 32],
    };
    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: grandparent.block_hash(),
            merkle_root: [0x44u8; 32],
            timestamp: 1_770_000_194,
            nbits,
        },
        proof_commitment: [0x55u8; 32],
    };
    let proposed = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x66u8; 32],
        timestamp: 1_770_000_388,
        nbits,
    };
    ActiveJob {
        seq: 1,
        job_epoch: 1,
        proposed_header: proposed,
        ancestor_header: parent,
        ancestor_chain: Vec::new(),
        nbits,
        b_seed: 0x5090_120A_CAFE_0001,
        is_dev_fee: false,
        upstream: ActiveUpstreamJob::Sim,
    }
}

/// Thermal V/f derating is part of autotune's scope (the calibration temperature comes from a
/// saved V/f profile); without autotune the offset is never changed at runtime. `gpu_ov` must be
/// the effective (autotune-capped) override. No derater on a GPU whose runtime offset writes
/// are blocked (D12: heating would write an NVML offset and replace the LACT curve).
fn thermal_vf_derater_for(
    gpu_ov: Option<&PerGpuOverride>,
    autotune: bool,
    vf_backoff_floor: i32,
) -> Option<ThermalVfDerater> {
    let ov = gpu_ov.filter(|o| autotune && !o.offset_writes_blocked)?;
    let (off, cal_t) = (ov.core_offset_mhz?, ov.calibrated_temp_c?);
    Some(ThermalVfDerater::new(
        off,
        cal_t,
        vf_backoff_floor,
        ov.autotune_offset_cap_mhz(),
    ))
}

/// Refuses to mine on a diagnostic `FP8_EP_ABLATE_HASH=1` build (L4): its hot kernel finds no
/// hits, so it would run forever with zero shares.
/// Also refuses the R3/R4 S3 D4 `FP8_DIAG_PREP_ABLATE_BUILD=1` build, whose prep graph nodes can
/// be disabled at runtime (stale A every round).
pub(crate) fn ensure_mining_build(hash_ablated: bool, prep_ablate_build: bool) -> Result<()> {
    ensure!(
        !hash_ablated,
        "this binary is a diagnostic FP8_EP_ABLATE_HASH=1 build: its mining kernel hashes nothing and can never find a share. Rebuild without FP8_EP_ABLATE_HASH to mine."
    );
    ensure!(
        !prep_ablate_build,
        "this binary is a diagnostic FP8_DIAG_PREP_ABLATE_BUILD=1 build: FP8_DIAG_PREP_ABLATE can skip the per-round A preparation, so its shares would not be valid. Rebuild without FP8_DIAG_PREP_ABLATE_BUILD to mine."
    );
    Ok(())
}

/// R3/R4 S1: refuses to mine on a build with a forced diagnostic kernel macro
/// (`fp8_cuda_sys::DIAG_MACROS`, e.g. `FP8_DIAG_SKIP_B=1`): its results are perturbed or invalid.
pub(crate) fn ensure_not_diag_build(diag_macros: &str) -> Result<()> {
    ensure!(
        diag_macros.is_empty(),
        "this binary is a diagnostic build ({diag_macros}): its kernel results are perturbed or invalid. Rebuild without these macros to mine."
    );
    Ok(())
}

pub fn run_miner(cfg: MineConfig) -> Result<MinerExitStatus> {
    ensure_mining_build(fp8_cuda_sys::HASH_ABLATED, fp8_cuda_sys::PREP_ABLATE_BUILD)?;
    ensure_not_diag_build(fp8_cuda_sys::DIAG_MACROS)?;
    install_signal_handlers();

    set_unsafe_dev_fee_override(cfg.unsafe_dev_fee_override);
    crate::ui::print_banner();
    if cfg.operand_mode.is_eco() {
        info!("operands: eco (opt-in)");
    }
    let (configured_dev_fee_pct, fee_lock_reason) = match cfg.source {
        MineSourceKind::Sim { .. } => (0.0, Some("locked to 0% in simulation mode")),
        _ if cfg.dev_fee_pct <= 0.0 => (0.0, None),
        _ => (cfg.dev_fee_pct.clamp(0.0, 5.0), None),
    };
    info!(
        "{}",
        format_dev_fee_banner(configured_dev_fee_pct, fee_lock_reason)
    );
    // Transition directly to disabled (0.0% effective, no `fp8-devfee` thread) when no dev wallet
    // or valid TLS dev pool is configured.
    let effective_dev_fee_pct = if is_dev_fee_effectively_enabled(configured_dev_fee_pct) {
        configured_dev_fee_pct
    } else {
        0.0
    };

    let total_gpus = device_count()?;
    ensure!(total_gpus > 0, "no CUDA devices detected");

    let target_devices: Vec<i32> = match &cfg.devices {
        Some(list) => {
            ensure!(!list.is_empty(), "--devices list cannot be empty");
            for &id in list {
                ensure!(
                    id >= 0 && id < total_gpus,
                    "device index {id} out of 0..{total_gpus}"
                );
            }
            list.clone()
        }
        None => (0..total_gpus).collect(),
    };

    // The tune every runtime path works from (H1): planned once per GPU, autotune-capped.
    let (mut gpu_overrides, tune_notes) =
        crate::config::effective_mine_overrides(&cfg.per_gpu_overrides, cfg.autotune);
    for note in &tune_notes {
        warn!("{note}");
    }

    let clamped_share = cfg.gpu_share.clamp(1, 100);
    let mut gpu_entries = Vec::with_capacity(target_devices.len());
    let mut initial_telemetry = Vec::with_capacity(target_devices.len());
    let mut controls_map = HashMap::new();
    let mut per_gpu_max_temp_c = HashMap::new();
    let mut per_gpu_thermal_vf = HashMap::new();
    let mut per_gpu_power_save = HashMap::new();
    let mut pci_pairs = Vec::with_capacity(target_devices.len());
    let mut l2_resident_devs: HashMap<i32, bool> = HashMap::new();

    for &dev_idx in &target_devices {
        let info = get_device_info(dev_idx)?;
        ensure!(
            info.cc_major >= 12,
            "GPU [{dev_idx}] {} (pci={}) has compute capability {}.{}, requires sm_120+",
            info.name,
            info.pci_bus_id,
            info.cc_major,
            info.cc_minor
        );
        let canonical_pci = normalize_pci_bus_id(&info.pci_bus_id);
        pci_pairs.push((dev_idx, canonical_pci.clone()));
        let gpu_ov = gpu_overrides.get(&dev_idx);
        let gpu_share = gpu_ov
            .and_then(|o| o.gpu_share)
            .unwrap_or(clamped_share)
            .clamp(1, 100);
        let gpu_yield_ms = gpu_ov.and_then(|o| o.yield_ms).unwrap_or(cfg.yield_ms);
        if let Some(t) = gpu_ov.and_then(|o| o.max_temp_c) {
            per_gpu_max_temp_c.insert(dev_idx, t);
        }
        if let Some(derater) = thermal_vf_derater_for(gpu_ov, cfg.autotune, cfg.vf_backoff_floor) {
            per_gpu_thermal_vf.insert(dev_idx, derater);
        }
        if let Some(mut ps) = gpu_ov
            .and_then(|o| o.power_save_mem_mhz)
            .and_then(PowerSaveMemLock::new)
            .map(|ps| {
                ps.with_hooks(cfg.power_save_hooks.is_some())
                    .with_xbar_knee(gpu_ov.and_then(|o| o.power_save_xbar_knee_mhz))
                    .with_sm_full_lock(gpu_ov.and_then(|o| o.core_clock_mhz))
                    .with_sm_always_full(gpu_ov.is_some_and(|o| o.core_clock_lock))
                    .with_override_external_vf(gpu_ov.is_some_and(|o| o.override_external_vf))
                    .with_full_lock_ceiling(gpu_ov.and_then(|o| o.power_save_full_lock_mhz))
            })
        {
            if let Some(reason) = gpu_ov.and_then(|o| o.power_save_refused.clone()) {
                ps = ps.refused_at_startup(reason);
            }
            per_gpu_power_save.insert(dev_idx, ps);
        }
        let profile_geom = gpu_ov.and_then(|o| o.profile_geometry.as_deref());
        let (sku, (eff_m, eff_n, eff_k, eff_swz)) = if let Some(pg) = profile_geom {
            let sku = resolve_sku_for_device(&info, cfg.config_path.as_ref())?;
            let use_eff =
                pg == "efficiency" || l2_shape_for_every_preset(info.sm_count, info.l2_cache_bytes);
            let shape = mine_shape_and_swizzle(use_eff, info.sm_count, info.l2_cache_bytes, &sku);
            (sku, shape)
        } else {
            mine_launch_shape(&info, cfg.config_path.as_ref(), cfg.efficiency_preset)?
        };
        // Autotune's memory floor depends on it (810 only on an L2-resident shape, full lock).
        l2_resident_devs.insert(
            dev_idx,
            shape_is_l2_resident(eff_m, eff_n, eff_k, info.l2_cache_bytes),
        );
        // Memory-clock shape choice (option 1, s11): the L2-fit shape while the memory runs at
        // ~810 MHz, the default otherwise. Startup follows a memory lock the user configured; at
        // runtime the GPU loop follows the sampled clock. An explicit SKU file pins the shape
        // unless `--profile` is active (e.g. 5060 Ti `eco` has memory 810 -> L2-fit shape).
        let configured_mem = gpu_ov.and_then(|o| o.mem_clock_mhz);
        let shape_switch = MemShapeSwitch::new(
            MineShape::new(eff_m, eff_n, eff_k, eff_swz),
            low_mem_shape_for_device(info.sm_count, info.l2_cache_bytes)
                .filter(|_| cfg.config_path.is_none() || profile_geom.is_some()),
            mem_clock_is_low(configured_mem) == Some(true),
            Instant::now(),
        );
        let (eff_m, eff_n, eff_k, eff_swz) = match &shape_switch {
            Some(sw) => {
                if sw.on_low() {
                    warn!(
                        "[gpu={dev_idx}] {}",
                        mem_shape_message(configured_mem, true, sw.current())
                    );
                }
                let c = sw.current();
                (c.m, c.n, c.k, c.swz)
            }
            None => (eff_m, eff_n, eff_k, eff_swz),
        };
        let (lottery_h, lottery_w) = cfg
            .tile_override
            .unwrap_or((sku.lottery_h as i32, sku.lottery_w as i32));
        ensure!(
            eff_m % lottery_h == 0 && eff_n % lottery_w == 0,
            "SKU shape {eff_m}x{eff_n} is not divisible by lottery tile {lottery_h}x{lottery_w}"
        );
        let bps = cfg.blocks_per_sm.unwrap_or(sku.blocks_per_sm as i32);
        let mut pipe_cfg = Fp8PipelineConfig {
            device_idx: dev_idx,
            m: eff_m,
            n: eff_n,
            k: eff_k,
            lottery_h,
            lottery_w,
            chunk_len: 1024,
            gemm_cfg: Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: eff_swz,
                blocks_per_sm: bps,
                block_k: 64,
                stages: 3,
            },
            vram_budget_bytes: sku
                .vram_budget_mb
                .checked_mul(1024 * 1024)
                .unwrap_or(usize::MAX),
        };
        // Config-time proof-size check when the Stratum encoding is pinned (auto is resolved per
        // session and handled by the runtime guard in the GPU loop).
        if let MineSourceKind::Stratum { proof_encoding, .. } = &cfg.source {
            let pinned = match proof_encoding {
                ProofEncoding::Plain => Some(ResolvedProofEncoding::Plain),
                ProofEncoding::Gzip => Some(ResolvedProofEncoding::Gzip),
                ProofEncoding::Zstd => Some(ResolvedProofEncoding::Zstd),
                ProofEncoding::Auto => None,
            };
            if let Some(enc) = pinned {
                let (h, w) = (lottery_h as usize, lottery_w as usize);
                match startup_pipeline_k(pinned, h, w, eff_k) {
                    Some(k) if k != eff_k => {
                        warn!(
                            "[gpu={dev_idx}] Proof-size guard: tile {h}x{w} at K={eff_k} exceeds the {} line cap ({} B); this GPU will mine at K={k}",
                            enc.as_str(),
                            enc.max_line_bytes()
                        );
                        // Build the first arena at the session K (the ceiling stays `eff_k`).
                        pipe_cfg.k = k;
                    }
                    None => anyhow::bail!(
                        "GPU [{dev_idx}]: tile {h}x{w} cannot fit the {} proof line cap ({} B) at any K >= {}; use a compressed --proof-encoding or the 16x32 tile",
                        enc.as_str(),
                        enc.max_line_bytes(),
                        fp8_net_stratum::proof_size::K_FIT_MIN
                    ),
                    _ => {}
                }
            }
        }
        let static_vram_mib = sku.estimated_double_buffer_bytes() as f64 / (1024.0 * 1024.0);
        initial_telemetry.push(GpuTelemetrySnapshot {
            device_idx: dev_idx,
            pci_bus_id: canonical_pci.clone(),
            gpu_name: info.name.clone(),
            sku_name: sku.name.clone(),
            m: eff_m as usize,
            n: eff_n as usize,
            k: pipe_cfg.k as usize,
            static_vram_mib,
            rounds_completed: 0,
            effective_tflops: 0.0,
            burst_tflops: 0.0,
            gpu_share_pct: gpu_share as f64,
            tiles_per_sec: 0.0,
            hits_found: 0,
            hits_verified: 0,
            hits_submitted: 0,
            hits_accepted: 0,
            hits_queued_gateway: 0,
            hits_rejected: 0,
            hits_dropped_backpressure: 0,
            hits_ring_overflow: 0,
            stale_jobs: 0,
            watchdog_restarts: 0,
            sdc_canaries_passed: 0,
            sdc_canaries_failed: 0,
            vf_backoff_steps: 0,
            core_offset_mhz: gpu_ov.and_then(|o| o.core_offset_mhz),
            canary_failures_golden: 0,
            canary_failures_dmr: 0,
            canary_failures_local_verify: 0,
            last_fault_smid: None,
            vf_state: VfBackoffState::Mining.as_str().into(),
            thermal_cap_pct: 100,
            auto_yield_state: if cfg.auto_yield == AutoYieldMode::Off {
                "off".into()
            } else {
                "active".into()
            },
            last_round_ms: 0.0,
            last_heartbeat_unix_s: unix_now_s(),
            status: "initializing".into(),
            power_w: None,
            temp_c: None,
            sm_clock_mhz: None,
            mem_clock_mhz: None,
            fan_pct: None,
            vram_used_mib: None,
            vram_free_mib: None,
            display_active: None,
            throttle_reasons: None,
            ecc_uncorrected: None,
            tflops_per_watt: None,
            sm_count: info.sm_count,
            throttle_decoded: None,
            pj_per_mac: None,
            peak_pct_at_clk: None,
            power_save_state: per_gpu_power_save
                .get(&dev_idx)
                .map_or(PowerSaveState::Off, |ps| ps.state().0)
                .as_str()
                .into(),
            power_save_reason: None,
            operands: cfg.operand_mode.as_str().into(),
            median_sm_clock_mhz: None,
            last_active_burst_tflops: 0.0,
        });
        let ctrl = GpuWatchdogControls::new(canonical_pci.clone());
        controls_map.insert(dev_idx, ctrl.clone());
        gpu_entries.push((
            dev_idx,
            info,
            canonical_pci,
            sku,
            (pipe_cfg, eff_k),
            ctrl,
            gpu_share,
            gpu_yield_ms,
            shape_switch,
        ));
    }

    let power_save_exit: HashMap<i32, PowerSaveExit> = per_gpu_power_save
        .iter()
        .map(|(&dev, ps): (&i32, &PowerSaveMemLock)| {
            let pci = pci_pairs
                .iter()
                .find(|(d, _)| *d == dev)
                .map(|(_, p)| p.as_str())
                .unwrap_or_default();
            let exit = PowerSaveExit {
                ownership: ps.ownership().clone(),
                off_cmd: cfg.power_save_hooks.as_ref().map(|h| h.off_cmd.clone()),
                env: crate::power_save::hook_env(
                    dev,
                    pci,
                    ps.target_mhz(),
                    crate::power_save::PowerSaveAction::Release,
                ),
            };
            (dev, exit)
        })
        .collect();
    for (dev, l2_resident) in l2_resident_devs {
        if let Some(ov) = gpu_overrides.get_mut(&dev) {
            ov.l2_resident_shape = l2_resident;
        }
    }
    let clock_guards = Arc::new(MinerClockGuards::apply_checked(
        &pci_pairs,
        &gpu_overrides,
        &power_save_exit,
        cfg.autotune,
        "mine",
    )?);
    let mut per_gpu_oq043 = HashMap::new();
    for (dev_idx, _) in &pci_pairs {
        let mut g = clock_guards.oq043_guard_for(*dev_idx);
        if let Some(msg) = g.take_startup_inactive_log() {
            warn!("{msg}");
        }
        per_gpu_oq043.insert(*dev_idx, g);
    }
    let clock_guards_for_oq043 = Arc::clone(&clock_guards);
    let oq043_tighten_sink = Oq043TightenSink::new(move |dev_idx, new_lock_mhz| {
        clock_guards_for_oq043.update_tightened_lock(dev_idx, new_lock_mhz);
    });
    let dev_fee_audit = DevFeeAudit::new(effective_dev_fee_pct);
    let store = TelemetryStore::new_with_dev_fee(initial_telemetry, dev_fee_audit.clone());
    let stop = Arc::new(AtomicBool::new(false));
    let fatal = FatalExitSignal::new();

    let metrics_handle = if let Some(bind) = &cfg.metrics_bind {
        let (addr, h) = spawn_metrics_server(bind, store.clone(), Arc::clone(&stop))?;
        info!("Metrics HTTP server listening on http://{addr}/metrics");
        Some(h)
    } else {
        None
    };

    let controls_for_verify = Arc::new(controls_map.clone());
    let watchdog_handle = spawn_watchdog(
        WatchdogConfig {
            max_temp_c: cfg.max_temp_c,
            per_gpu_max_temp_c,
            per_gpu_thermal_vf,
            per_gpu_power_save,
            per_gpu_oq043,
            oq043_tighten_sink: Some(oq043_tighten_sink),
            power_save_hooks: cfg.power_save_hooks.clone(),
            stale_heartbeat_secs: cfg.stale_heartbeat_secs,
            check_interval_ms: 2000,
            auto_yield: cfg.auto_yield,
            yield_share: cfg.yield_share,
            yield_resume_secs: cfg.yield_resume_secs,
            vram_reserve_mb: cfg.vram_reserve_mb,
            yield_on_load: cfg.yield_on_load,
        },
        store.clone(),
        controls_map,
        Arc::clone(&stop),
        fatal.clone(),
    );

    let shared_job: Arc<RwLock<Option<ActiveJob>>> = Arc::new(RwLock::new(None));
    let user_latest_job: Arc<RwLock<Option<ActiveJob>>> = Arc::new(RwLock::new(None));
    // Serializes all writes to `(user_latest_job, shared_job)` across upstream callbacks and dev-fee transitions (L17).
    let job_switch_mu: Arc<Mutex<()>> = Arc::new(Mutex::new(()));
    let user_connected_flag = Arc::new(AtomicBool::new(false));
    let fallback_tile_4x128 = Arc::new(AtomicBool::new(false));
    let abort_handles: Arc<Mutex<Vec<Option<fp8_cuda_sys::PipelineAbortHandle>>>> =
        Arc::new(Mutex::new(vec![None; gpu_entries.len()]));
    let _signal_abort_guard = SignalAbortHandlesGuard::register(Arc::clone(&abort_handles));
    let tile_autofallback_eligible = cfg.tile_override.is_none();
    let mut gateway_client: Option<Arc<Mutex<GatewayClient>>> = None;
    let mut stratum_actor: Option<StratumActorHandle> = None;

    match &cfg.source {
        MineSourceKind::Sim { sim_nbits } => {
            *shared_job.write().unwrap() = Some(build_sim_job(*sim_nbits));
            info!("Source: synthetic simulation mode (sim_nbits={sim_nbits:#010x})");
        }
        MineSourceKind::Gateway { endpoint } => {
            let client = GatewayClient::from_endpoint_str(endpoint)?;
            info!(
                "Source: pearl-gateway RPC at {}",
                client.endpoint().display_str()
            );
            gateway_client = Some(Arc::new(Mutex::new(client)));
        }
        MineSourceKind::Stratum {
            endpoints,
            endpoint_overrides,
            wallet,
            worker,
            password,
            proof_encoding,
            tls_spki_pin,
            tls_insecure,
            stratum_stall_secs,
        } => {
            let s_cfg = StratumClientConfig {
                endpoints: endpoints.clone(),
                endpoint_overrides: endpoint_overrides.clone(),
                wallet: wallet.clone(),
                worker: worker.clone(),
                password: password.clone(),
                proof_encoding: *proof_encoding,
                tls_spki_pin: tls_spki_pin.clone(),
                tls_insecure: *tls_insecure,
                stall_timeout: Duration::from_secs((*stratum_stall_secs).max(30)),
                ..Default::default()
            };
            info!(
                "Source: Stratum v4 full-duplex actor ({} endpoint(s), worker={}.{}, encoding={:?}, stall={}s)",
                endpoints.len(),
                mask_wallet_for_log(wallet),
                worker,
                proof_encoding,
                s_cfg.stall_timeout.as_secs()
            );

            let job_slot_ev = Arc::clone(&shared_job);
            let user_job_ev = Arc::clone(&user_latest_job);
            let switch_mu_ev = Arc::clone(&job_switch_mu);
            let user_conn_ev = Arc::clone(&user_connected_flag);
            let fee_audit_ev = dev_fee_audit.clone();
            let store_ev = store.clone();
            let fallback_tile_ev = Arc::clone(&fallback_tile_4x128);
            let abort_handles_ev = Arc::clone(&abort_handles);
            let mut seq = 0u64;
            let mut job_epoch = 0u64;
            let mut last_prev_block: Option<[u8; 32]> = None;
            let mut last_session_id: Option<u64> = None;
            let mut total_accepted_this_session = 0u64;
            let mut consec_tile_rejects = 0u32;

            let on_stratum_event = move |ev: StratumActorEvent| match ev {
                StratumActorEvent::Connected {
                    session_id,
                    endpoint,
                    encoding,
                    is_primary,
                } => {
                    user_conn_ev.store(true, Ordering::Release);
                    total_accepted_this_session = 0;
                    consec_tile_rejects = 0;
                    ok!(
                        "[stratum] connected session={session_id} endpoint={endpoint} encoding={} primary={is_primary}",
                        encoding.as_str()
                    );
                }
                StratumActorEvent::Disconnected { endpoint, reason } => {
                    user_conn_ev.store(false, Ordering::Release);
                    warn!("[stratum] disconnected from {endpoint}: {reason}");
                    let _g = switch_mu_ev.lock().unwrap();
                    *user_job_ev.write().unwrap() = None;
                    if !fee_audit_ev.is_active() {
                        *job_slot_ev.write().unwrap() = None;
                        if let Ok(handles) = abort_handles_ev.lock() {
                            for h in handles.iter().flatten() {
                                h.trigger();
                            }
                        }
                    }
                }
                StratumActorEvent::NewJob(sjob) => {
                    user_conn_ev.store(true, Ordering::Release);
                    seq += 1;
                    let epoch_changed = job_epoch == 0
                        || sjob.notify.clean_jobs
                        || last_prev_block.as_ref() != Some(&sjob.proposed_header.prev_block)
                        || last_session_id != Some(sjob.session_id);
                    if epoch_changed {
                        job_epoch += 1;
                        last_prev_block = Some(sjob.proposed_header.prev_block);
                        last_session_id = Some(sjob.session_id);
                    }
                    let active = ActiveJob {
                        seq,
                        job_epoch,
                        proposed_header: sjob.proposed_header,
                        ancestor_header: sjob.ancestor_header,
                        ancestor_chain: sjob.ancestor_chain.clone(),
                        nbits: sjob.share_nbits,
                        b_seed: sjob.b_seed,
                        is_dev_fee: false,
                        upstream: ActiveUpstreamJob::Stratum(sjob),
                    };
                    let _g = switch_mu_ev.lock().unwrap();
                    *user_job_ev.write().unwrap() = Some(active.clone());
                    if !fee_audit_ev.is_active() {
                        *job_slot_ev.write().unwrap() = Some(active);
                        if epoch_changed {
                            if let Ok(handles) = abort_handles_ev.lock() {
                                for h in handles.iter().flatten() {
                                    h.trigger();
                                }
                            }
                        }
                    }
                }
                StratumActorEvent::ShareOutcome {
                    device_idx,
                    accepted,
                    stale_session,
                    reason,
                } => {
                    if stale_session {
                        if let Some(r) = reason {
                            warn!("[stratum][gpu={device_idx}] {r}");
                        }
                        store_ev.update_gpu(device_idx, |g| g.stale_jobs += 1);
                        return;
                    }
                    if accepted {
                        total_accepted_this_session = total_accepted_this_session.saturating_add(1);
                        consec_tile_rejects = 0;
                    } else {
                        if let Some(ref r) = reason {
                            warn!("[stratum][gpu={device_idx}] share rejected: {r}");
                        }
                        if tile_autofallback_eligible
                            && total_accepted_this_session == 0
                            && !fallback_tile_ev.load(Ordering::Acquire)
                        {
                            if is_tile_rejection_reason(reason.as_deref()) {
                                consec_tile_rejects = consec_tile_rejects.saturating_add(1);
                                if consec_tile_rejects >= 2 {
                                    fallback_tile_ev.store(true, Ordering::SeqCst);
                                    trigger_all_abort_handles(&abort_handles_ev);
                                    warn!(
                                        "[stratum] {consec_tile_rejects} consecutive non-stale tile/proof rejections with 0 accepted shares — triggering automatic 16x32 -> 4x128 lottery tile fallback!"
                                    );
                                }
                            } else {
                                consec_tile_rejects = 0;
                            }
                        }
                    }
                    let tally = tally_pool_share(accepted, reason.as_deref());
                    store_ev.update_gpu(device_idx, |g| count_submitted_share(g, tally));
                }
            };
            let actor_panic_guard = ThreadPanicGuard {
                label: "fp8-stratum-io",
                fatal: fatal.clone(),
                stop: Arc::clone(&stop),
            };
            let actor = spawn_stratum_actor(
                s_cfg,
                Arc::clone(&stop),
                escalate_actor_panics(actor_panic_guard, on_stratum_event),
            )?;
            stratum_actor = Some(actor);
        }
    }

    let poller_handle = if let Some(ref client_arc) = gateway_client {
        let client_poll = Arc::clone(client_arc);
        let job_slot = Arc::clone(&shared_job);
        let user_job_slot = Arc::clone(&user_latest_job);
        let switch_mu_poll = Arc::clone(&job_switch_mu);
        let user_conn_poll = Arc::clone(&user_connected_flag);
        let fee_audit_poll = dev_fee_audit.clone();
        let abort_handles_poll = Arc::clone(&abort_handles);
        let stop_poll = Arc::clone(&stop);
        let fatal_poll = fatal.clone();
        let poll_ms = cfg.poll_interval_ms;
        Some(
            thread::Builder::new()
                .name("fp8-gateway-poll".into())
                .spawn(move || {
                    let _panic_guard = ThreadPanicGuard {
                        label: "fp8-gateway-poll",
                        fatal: fatal_poll,
                        stop: Arc::clone(&stop_poll),
                    };
                    let mut seq = 0u64;
                    let mut job_epoch = 0u64;
                    let mut cached_ancestor: Option<BlockHeader> = None;
                    let mut last_job_key: Option<([u8; 76], u32)> = None;
                    let mut last_prev_block: Option<[u8; 32]> = None;
                    let mut failed_polls = 0u32;
                    let mut retired = false;

                    while !should_stop(&stop_poll) {
                        let polled = {
                            let mut cli = client_poll.lock().unwrap();
                            cli.get_mining_info()
                        };
                        match polled {
                            Ok(Some(wire)) => {
                                user_conn_poll.store(true, Ordering::Release);
                                if retired {
                                    warn!("[gateway-poll] gateway has work again; resuming");
                                    retired = false;
                                }
                                failed_polls = 0;
                                if let (Ok(proposed), Ok(share_nbits), Ok((ancestor, chain, _reused))) = (
                                    wire.proposed_header(),
                                    wire.effective_share_nbits(),
                                    wire.select_ancestor(cached_ancestor.as_ref()),
                                ) {
                                    let p_bytes = proposed.to_bytes();
                                    let key = (p_bytes, share_nbits);
                                    let changed = last_job_key.as_ref() != Some(&key);
                                    if changed {
                                        if let Some(warn) = gateway_low_diff_warning(share_nbits) {
                                            warn!("{warn}");
                                        }
                                        seq += 1;
                                        if last_prev_block.as_ref() != Some(&proposed.prev_block) {
                                            job_epoch += 1;
                                            last_prev_block = Some(proposed.prev_block);
                                        }
                                        cached_ancestor = Some(ancestor);
                                        last_job_key = Some(key);
                                        let seed = u64::from_le_bytes(
                                            ancestor.proof_commitment[..8].try_into().unwrap(),
                                        );
                                        let active = ActiveJob {
                                            seq,
                                            job_epoch,
                                            proposed_header: proposed,
                                            ancestor_header: ancestor,
                                            ancestor_chain: chain,
                                            nbits: share_nbits,
                                            b_seed: seed,
                                            is_dev_fee: false,
                                            upstream: ActiveUpstreamJob::Gateway(wire),
                                        };
                                        let _g = switch_mu_poll.lock().unwrap();
                                        *user_job_slot.write().unwrap() = Some(active.clone());
                                        if !fee_audit_poll.is_active() {
                                            *job_slot.write().unwrap() = Some(active);
                                            trigger_all_abort_handles(&abort_handles_poll);
                                        }
                                    }
                                }
                            }
                            Ok(None) => {
                                failed_polls = failed_polls.saturating_add(1);
                            }
                            Err(e) => {
                                failed_polls = failed_polls.saturating_add(1);
                                user_conn_poll.store(false, Ordering::Release);
                                warn!("[gateway-poll] warning: {e:#}");
                            }
                        }
                        // Like Pearl's reference miner (`_MAX_STALE_JOB_POLLS = 3`): after repeated
                        // paused (-32001) or failed polls the job is dead (in pool mode the gateway
                        // drops it on every pool disconnect), so park the GPUs instead of grinding
                        // proofs the gateway can only refuse as stale.
                        if !retired && failed_polls >= GATEWAY_MAX_FAILED_POLLS {
                            retired = true;
                            warn!(
                                "[gateway-poll] no gateway job for {failed_polls} polls; pausing GPUs until work returns"
                            );
                            user_conn_poll.store(false, Ordering::Release);
                            last_job_key = None;
                            let _g = switch_mu_poll.lock().unwrap();
                            *user_job_slot.write().unwrap() = None;
                            if !fee_audit_poll.is_active() {
                                *job_slot.write().unwrap() = None;
                                trigger_all_abort_handles(&abort_handles_poll);
                            }
                        }

                        sleep_interruptible(Duration::from_millis(poll_ms), &stop_poll);
                    }
                })
                .context("spawn gateway poll thread")?,
        )
    } else {
        None
    };

    let devfee_handle = if effective_dev_fee_pct > 0.0 {
        let stop_df = Arc::clone(&stop);
        let shared_job_df = Arc::clone(&shared_job);
        let user_job_df = Arc::clone(&user_latest_job);
        let switch_mu_df = Arc::clone(&job_switch_mu);
        let user_conn_df = Arc::clone(&user_connected_flag);
        let audit_df = dev_fee_audit.clone();
        let abort_handles_df = Arc::clone(&abort_handles);
        let fatal_df = fatal.clone();
        Some(
            thread::Builder::new()
                .name("fp8-devfee".into())
                .spawn(move || {
                    let _panic_guard = ThreadPanicGuard {
                        label: "fp8-devfee",
                        fatal: fatal_df,
                        stop: Arc::clone(&stop_df),
                    };
                    let mut sched = DevFeeScheduler::new(effective_dev_fee_pct, audit_df);
                    let mut dev_seq = 1u64 << 60;
                    let mut dev_epoch = 1u64 << 60;
                    // A disabled scheduler (no wallet / no TLS pool) never changes state: stop polling.
                    while !should_stop(&stop_df) && !sched.is_disabled() {
                        let user_conn = user_conn_df.load(Ordering::Acquire);
                        let user_snap = user_job_df.read().unwrap().clone();
                        let cached_anc = user_snap.as_ref().map(|j| j.ancestor_header);
                        match sched.poll(Instant::now(), user_conn, cached_anc.as_ref()) {
                            DevFeeAction::KeepUser => {}
                            DevFeeAction::ActivateDevJob {
                                job,
                                shared_ancestor,
                                shared_chain,
                                submit_tx,
                                encoding,
                            } => {
                                dev_seq = dev_seq.wrapping_add(1);
                                dev_epoch = dev_epoch.wrapping_add(1);
                                // Reuse user's exact cached b_seed + shared_ancestor => ZERO B rebuild!
                                let shared_b_seed =
                                    user_snap.as_ref().map(|u| u.b_seed).unwrap_or(job.b_seed);
                                let _g = switch_mu_df.lock().unwrap();
                                *shared_job_df.write().unwrap() = Some(ActiveJob {
                                    seq: dev_seq,
                                    job_epoch: dev_epoch,
                                    proposed_header: job.proposed_header,
                                    ancestor_header: shared_ancestor,
                                    ancestor_chain: shared_chain,
                                    nbits: job.share_nbits,
                                    b_seed: shared_b_seed,
                                    is_dev_fee: true,
                                    upstream: ActiveUpstreamJob::DevStratum {
                                        job,
                                        submit_tx,
                                        encoding,
                                    },
                                });
                                trigger_all_abort_handles(&abort_handles_df);
                            }
                            DevFeeAction::RestoreUser => {
                                let _g = switch_mu_df.lock().unwrap();
                                let restored = user_job_df.read().unwrap().clone();
                                *shared_job_df.write().unwrap() = restored;
                                trigger_all_abort_handles(&abort_handles_df);
                            }
                        }
                        // Wake on the next window deadline (not up to one 500 ms tick late) so
                        // windows open and close on time and the fee stays at the configured %.
                        let wait = crate::dev_fee::poll_sleep(
                            Instant::now(),
                            sched.next_deadline(),
                            Duration::from_millis(500),
                        );
                        sleep_interruptible(wait, &stop_df);
                    }
                    sched.shutdown();
                })
                .context("spawn dev-fee scheduler thread")?,
        )
    } else {
        None
    };

    // 2-thread off-lock proof verifier & compressor pool feeding either `fp8-stratum-io` (lock-free)
    // or the solo `pearl-gateway` submitter. Verifies each PlainProofV4 ONCE via `VerifiedPlainProofV4`.
    let (verify_tx, verify_rx) = mpsc::sync_channel::<SubmitTask>(VERIFY_CHANNEL_CAP);
    let verify_rx = Arc::new(Mutex::new(verify_rx));
    let (gw_net_tx, gw_net_rx) = mpsc::sync_channel::<GatewaySubmitTask>(VERIFY_CHANNEL_CAP);
    let stratum_submit_tx = stratum_actor
        .as_ref()
        .map(StratumActorHandle::submit_sender);
    let stratum_submit_present = stratum_actor.is_some();
    let stratum_enc_atomic: Arc<AtomicU8> = stratum_actor
        .as_ref()
        .map(StratumActorHandle::current_encoding_atomic)
        .unwrap_or_else(|| Arc::new(AtomicU8::new(ResolvedProofEncoding::Plain as u8)));
    let stratum_sess_atomic: Arc<AtomicU64> = stratum_actor
        .as_ref()
        .map(StratumActorHandle::current_session_id_atomic)
        .unwrap_or_else(|| Arc::new(AtomicU64::new(0)));

    let verifier_thread_count = recommended_cpu_verify_threads();
    let mut verifier_handles = Vec::with_capacity(verifier_thread_count);
    for v_idx in 0..verifier_thread_count {
        let rx_v = Arc::clone(&verify_rx);
        let tx_gw = gw_net_tx.clone();
        let tx_st = stratum_submit_tx.clone();
        let store_v = store.clone();
        let job_slot_v = Arc::clone(&shared_job);
        let user_job_v = Arc::clone(&user_latest_job);
        let enc_v = Arc::clone(&stratum_enc_atomic);
        let sess_v = Arc::clone(&stratum_sess_atomic);
        let ctrls_v = Arc::clone(&controls_for_verify);
        let fatal_v = fatal.clone();
        let stop_v = Arc::clone(&stop);
        let h = thread::Builder::new()
            .name(format!("fp8-verify-{v_idx}"))
            .spawn(move || {
                lower_current_thread_priority();
                let _panic_guard = ThreadPanicGuard {
                    label: "fp8-verify",
                    fatal: fatal_v,
                    stop: stop_v,
                };
                let mut proof_encoder = ProofEncoder::from_env_or_default();
                loop {
                    let task = {
                        let guard = rx_v.lock().unwrap();
                        guard.recv()
                    };
                    let Ok(task) = task else {
                        break;
                    };

                    let Some(hash_id) = HashId::from_chunk_len(task.pipe_cfg.chunk_len as usize)
                    else {
                        warn!(
                            "[verifier][gpu={}] unsupported chunk_len {}",
                            task.device_idx, task.pipe_cfg.chunk_len
                        );
                        continue;
                    };

                    let proof = build_dense_plain_proof_v4(
                        task.job.ancestor_header,
                        task.job.ancestor_chain.clone(),
                        task.pipe_cfg.m as u32,
                        task.pipe_cfg.n as u32,
                        task.pipe_cfg.k as u32,
                        task.pipe_cfg.lottery_h as u32,
                        task.pipe_cfg.lottery_w as u32,
                        hash_id,
                        task.openings.a_values,
                        task.openings.a_scales,
                        task.openings.b_values,
                        task.openings.b_scales,
                    );

                    let verified = match cpu_verify_pool().install(|| {
                        VerifiedPlainProofV4::verify(
                            &task.job.proposed_header,
                            proof,
                            Some(task.job.nbits),
                        )
                    }) {
                        Ok(v) => {
                            if !task.job.is_dev_fee
                                && let Some(c) = ctrls_v.get(&task.device_idx)
                            {
                                c.consecutive_verify_failures.store(0, Ordering::Release);
                            }
                            v
                        }
                        Err(e) => {
                            error!(
                                "[verifier][gpu={}] local verify_plain_proof failed (dev_fee={}): {e:#}",
                                task.device_idx, task.job.is_dev_fee
                            );
                            if !task.job.is_dev_fee
                                && let Some(c) = ctrls_v.get(&task.device_idx)
                            {
                                let consec =
                                    c.consecutive_verify_failures.fetch_add(1, Ordering::AcqRel)
                                        + 1;
                                c.local_verify_failed_events.fetch_add(1, Ordering::AcqRel);
                                store_v.update_gpu(task.device_idx, |g| {
                                    g.canary_failures_local_verify += 1;
                                });
                                warn!(
                                    "[verifier][gpu={}] WARNING: local verify_plain_proof_v4 failed (consec={consec}) — requesting immediate Layer A SDC canary",
                                    task.device_idx
                                );
                                c.canary_requested.store(true, Ordering::Release);
                            }
                            continue;
                        }
                    };
                    store_v.update_gpu(task.device_idx, |g| g.hits_verified += 1);

                    #[cfg(feature = "dev-build")]
                    if matches!(task.job.upstream, ActiveUpstreamJob::Sim)
                        && let Ok(dump_dir) = std::env::var("FP8_DUMP_PROOFS_DIR")
                        && !dump_dir.trim().is_empty()
                    {
                        static DUMP_SEQ: std::sync::atomic::AtomicU64 =
                            std::sync::atomic::AtomicU64::new(0);
                        let seq = DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
                        if seq < 64 {
                            let _ = std::fs::create_dir_all(&dump_dir);
                            let fname = format!(
                                "gpu{}_k{}_j{}_s{:03}.proof",
                                task.device_idx,
                                task.pipe_cfg.k,
                                task.job.seq,
                                seq
                            );
                            let mut blob = Vec::with_capacity(
                                76 + 4 + verified.serialized_bytes().len(),
                            );
                            blob.extend_from_slice(verified.proposed_header_bytes());
                            blob.extend_from_slice(&task.job.nbits.to_le_bytes());
                            blob.extend_from_slice(verified.serialized_bytes());
                            let _ = std::fs::write(std::path::Path::new(&dump_dir).join(fname), blob);
                        }
                    }

                    // Compare user shares against `user_latest_job` so dev-fee transitions never drop valid user shares (M3).
                    let stale = if task.job.is_dev_fee {
                        let cur = job_slot_v.read().unwrap();
                        is_share_stale(&task.job, cur.as_ref())
                    } else {
                        let cur = user_job_v.read().unwrap();
                        is_share_stale(&task.job, cur.as_ref())
                    };
                    if stale {
                        store_v.update_gpu(task.device_idx, |g| g.stale_jobs += 1);
                        warn!(
                            "[verifier][gpu={}] skipping stale proof for superseded epoch={} (seq={})",
                            task.device_idx, task.job.job_epoch, task.job.seq
                        );
                        continue;
                    }

                    match task.job.upstream.clone() {
                        ActiveUpstreamJob::Sim => {}
                        ActiveUpstreamJob::Gateway(wire) => {
                            if let Err(e) = tx_gw.try_send(GatewaySubmitTask {
                                device_idx: task.device_idx,
                                job: task.job,
                                wire,
                                verified,
                            }) {
                                store_v.update_gpu(task.device_idx, |g| {
                                    g.hits_dropped_backpressure += 1;
                                });
                                error!(
                                    "[verifier][gpu={}] failed to enqueue verified gateway share: {e}",
                                    task.device_idx
                                );
                            }
                        }
                        ActiveUpstreamJob::Stratum(sjob) => {
                            let active_sess = sess_v.load(Ordering::Acquire);
                            if sjob.session_id != active_sess {
                                warn!(
                                    "[verifier][gpu={}] dropping stale-session share (job session {} != active {})",
                                    task.device_idx, sjob.session_id, active_sess
                                );
                                continue;
                            }
                            let Some(ref st_tx) = tx_st else {
                                continue;
                            };
                            let enc = ResolvedProofEncoding::from_u8(enc_v.load(Ordering::Acquire));
                            let preencoded = match proof_encoder.encode(verified.serialized_bytes(), enc) {
                                Ok(b64) => Some((b64, enc)),
                                Err(e) => {
                                    error!(
                                        "[verifier][gpu={}] proof compression ({}) failed: {e:#}",
                                        task.device_idx,
                                        enc.as_str()
                                    );
                                    continue;
                                }
                            };
                            if let Err(e) = st_tx.try_send(StratumSubmitRequest {
                                device_idx: task.device_idx,
                                job: sjob,
                                verified,
                                preencoded,
                            }) {
                                store_v.update_gpu(task.device_idx, |g| {
                                    g.hits_dropped_backpressure += 1;
                                });
                                error!(
                                    "[verifier][gpu={}] failed to enqueue verified Stratum share to fp8-stratum-io: {e}",
                                    task.device_idx
                                );
                            }
                        }
                        ActiveUpstreamJob::DevStratum {
                            job: sjob,
                            submit_tx: dev_tx,
                            encoding: enc,
                        } => {
                            let preencoded = match proof_encoder.encode(verified.serialized_bytes(), enc) {
                                Ok(b64) => Some((b64, enc)),
                                Err(_) => continue,
                            };
                            let _ = dev_tx.try_send(StratumSubmitRequest {
                                device_idx: task.device_idx,
                                job: sjob,
                                verified,
                                preencoded,
                            });
                        }
                    }
                }
            })
            .with_context(|| format!("spawn verifier thread {v_idx}"))?;
        verifier_handles.push(h);
    }
    drop(gw_net_tx);
    drop(stratum_submit_tx);

    let submit_handle = if let Some(gw_s) = gateway_client.clone() {
        let store_s = store.clone();
        let user_job_s = Arc::clone(&user_latest_job);
        let fatal_s = fatal.clone();
        let stop_s = Arc::clone(&stop);
        Some(
            thread::Builder::new()
                .name("fp8-submitter".into())
                .spawn(move || {
                    let _panic_guard = ThreadPanicGuard {
                        label: "fp8-submitter",
                        fatal: fatal_s,
                        stop: stop_s,
                    };
                    while let Ok(task) = gw_net_rx.recv() {
                        let stale = {
                            let cur = user_job_s.read().unwrap();
                            is_share_stale(&task.job, cur.as_ref())
                        };
                        if stale {
                            store_s.update_gpu(task.device_idx, |g| g.stale_jobs += 1);
                            warn!(
                                "[submitter][gpu={}] skipping stale proof for superseded epoch={} (seq={})",
                                task.device_idx, task.job.job_epoch, task.job.seq
                            );
                            continue;
                        }

                        let res = {
                            let mut cli = gw_s.lock().unwrap();
                            cli.submit_verified_plain_proof_v4(&task.verified, &task.wire)
                        };
                        let tally = tally_gateway_submit(&res);
                        if let Err(e) = &res {
                            let kind = match tally {
                                ShareTally::Stale => "stale job",
                                ShareTally::Backpressure => "gateway queue full (ZK proving behind; raise POOL_DIFFICULTY)",
                                _ => "submit error",
                            };
                            warn!("[submitter][gateway] {kind}: {e:#}");
                        }
                        store_s.update_gpu(task.device_idx, |g| {
                            count_submitted_share(g, tally);
                            if matches!(tally, ShareTally::Accepted) {
                                g.hits_queued_gateway += 1;
                            }
                        });
                    }
                })
                .context("spawn gateway proof submitter thread")?,
        )
    } else {
        drop(gw_net_rx);
        None
    };

    let ticker_handle = if cfg.log_interval_secs > 0 {
        let store_t = store.clone();
        let stop_t = Arc::clone(&stop);
        let interval_ms = cfg.log_interval_secs.saturating_mul(1000);
        // Through pearl-gateway an "accepted" share is only queued by the gateway (OQ-024).
        let acc_label = if gateway_client.is_some() {
            "queued"
        } else {
            "acc"
        };
        Some(
            thread::Builder::new()
                .name("fp8-console-tick".into())
                .spawn(move || {
                    let mut history = crate::stats_view::HashrateHistory::default();
                    while !stop_t.load(Ordering::Relaxed) {
                        sleep_interruptible(Duration::from_millis(interval_ms), &stop_t);
                        if stop_t.load(Ordering::Relaxed) {
                            break;
                        }
                        let snap = store_t.snapshot();
                        history.push(snap.uptime_s, snap.total_effective_tflops * 0.5);
                        crate::stats_view::print(&crate::telemetry::stats_view(&snap, &history));
                        // The table has no dev-fee / power-save / gateway columns: one line below it.
                        let mut extras = crate::dev_fee::format_dev_fee_stats_tag(
                            snap.dev_fee_pct,
                            snap.dev_fee_active,
                        );
                        if let Some(ps) = crate::telemetry::format_power_save_status(&snap.gpus) {
                            extras.push_str(&format!(" | {ps}"));
                        }
                        if acc_label == "queued" {
                            extras.push_str(" | A = queued by pearl-gateway (OQ-024)");
                        }
                        info!("{extras}");
                    }
                })
                .context("spawn console ticker thread")?,
        )
    } else {
        None
    };

    let global_rounds = Arc::new(AtomicU64::new(0));
    let gpu_count = gpu_entries.len();
    let rebuild_sem = Arc::new(RebuildSemaphore::for_gpu_count(gpu_count));
    let fault_tracker = Arc::new(Mutex::new(FleetFaultTracker::new(
        gpu_count,
        cfg.gpu_fault_policy,
        cfg.min_healthy_gpus,
    )));
    let mut worker_slots: Vec<(i32, Arc<AtomicBool>, thread::JoinHandle<()>)> =
        Vec::with_capacity(gpu_count);

    for (
        gpu_ordinal,
        (
            dev_idx,
            info,
            canonical_pci,
            sku,
            (initial_pipe_cfg, configured_k),
            ctrl,
            gpu_share,
            yield_ms,
            mut shape_switch,
        ),
    ) in gpu_entries.into_iter().enumerate()
    {
        let store_w = store.clone();
        let stop_w = Arc::clone(&stop);
        let fatal_w = fatal.clone();
        let job_w = Arc::clone(&shared_job);
        let submit_w = verify_tx.clone();
        let total_rounds_w = Arc::clone(&global_rounds);
        let fallback_tile_w = Arc::clone(&fallback_tile_4x128);
        let enc_w = Arc::clone(&stratum_enc_atomic);
        let sess_w = Arc::clone(&stratum_sess_atomic);
        let stratum_mode_w = stratum_submit_present;
        let abort_handles_w = Arc::clone(&abort_handles);
        let rebuild_sem_w = Arc::clone(&rebuild_sem);
        let fault_tracker_w = Arc::clone(&fault_tracker);
        let clock_guards_w = Arc::clone(&clock_guards);
        let exited_w = Arc::new(AtomicBool::new(false));
        let exited_flag = Arc::clone(&exited_w);
        let batch_rounds = cfg.batch_rounds;
        let max_rounds = cfg.max_rounds;
        let ramp_secs = cfg.ramp_secs;
        let sdc_canary_mins = cfg.sdc_canary_mins;
        let autotune = cfg.autotune;
        let vf_backoff_floor = cfg.vf_backoff_floor;
        let yield_on_load = cfg.yield_on_load;
        let operand_mode_w = cfg.operand_mode;
        let gpu_ov_for_vf = gpu_overrides.get(&dev_idx).cloned();

        let handle = thread::Builder::new()
            .name(format!("fp8-gpu-{dev_idx}"))
            .spawn(move || {
                let _exit_guard = WorkerExitGuard {
                    exited: exited_flag,
                    fatal: fatal_w.clone(),
                    stop: Arc::clone(&stop_w),
                };

                // Multi-GPU PSU transient smoothing: stagger initial worker launch by 200 ms/GPU.
                if gpu_count > 1 && gpu_ordinal > 0 {
                    sleep_interruptible(
                        Duration::from_millis((gpu_ordinal as u64).saturating_mul(200)),
                        &stop_w,
                    );
                    if should_stop(&stop_w) {
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "stopped".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        return;
                    }
                }

                #[derive(Clone, Copy, Debug)]
                struct InFlightBurst {
                    ticket: fp8_cuda_sys::BurstTicket,
                    start_nonce: u64,
                    submitted_rounds: u32,
                    is_dev_fee: bool,
                }

                let mut pipe_cfg = initial_pipe_cfg;
                // `configured_k` is the K chosen by the SKU/config (`pipe_cfg.k` may already be
                // the lower session K of a pinned encoding). The VRAM ladder may lower this
                // ceiling for good; the proof-size guard picks the session K under it.
                let k_ceiling = PipelineKCeiling::new(configured_k);
                let mut configured_k = configured_k;
                let mut proof_size_unfit_logged = false;
                let mut pipe: Option<GpuPipeline> = None;
                let mut in_flight: Option<InFlightBurst> = None;
                let mut need_clear_abort = false;
                let mut burst_clock = Instant::now();
                let mut active_seq = 0u64;
                let mut last_b_seed: Option<u64> = None;
                let mut ramp_origin: Option<Instant> = None;
                let canary_period_secs = sdc_canary_mins.saturating_mul(60);
                let canary_phase_secs =
                    canary_phase_offset_secs(gpu_ordinal, gpu_count, canary_period_secs);
                let mut vf_ctrl = VfBackoffController::new(
                    canonical_pci.clone(),
                    vf_backoff_floor,
                    gpu_ov_for_vf.as_ref().and_then(|o| o.core_offset_mhz),
                    gpu_ov_for_vf.as_ref().and_then(|o| o.core_clock_mhz),
                    autotune,
                )
                .with_profile_slot(gpu_ov_for_vf.as_ref().and_then(|o| o.vf_profile_slot.clone()))
                .with_autotune(autotune)
                .with_offset_writes(!gpu_ov_for_vf.as_ref().is_some_and(|o| o.offset_writes_blocked))
                .with_offset_cap(
                    gpu_ov_for_vf
                        .as_ref()
                        .map_or(crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ, |o| {
                            o.autotune_offset_cap_mhz()
                        }),
                );
                let mut vf_actuator = NvmlVfActuator::try_for_pci(&canonical_pci).map(|act| {
                    let ext = gpu_ov_for_vf
                        .as_ref()
                        .map(|o| o.external_vf.clone())
                        .unwrap_or_default();
                    let ov_ext = gpu_ov_for_vf
                        .as_ref()
                        .is_some_and(|o| o.override_external_vf);
                    let sm_full = gpu_ov_for_vf
                        .as_ref()
                        .is_some_and(|o| o.core_clock_lock || (autotune && o.mem_clock_mhz.is_some()));
                    act.with_guards(ext, ov_ext, sm_full)
                });
                if let Some(ref mut act) = vf_actuator
                    && let Ok(live_off) = crate::canary::VfClockActuator::get_core_offset_mhz(act)
                {
                    store_w.update_gpu(dev_idx, |g| g.core_offset_mhz = Some(live_off));
                }
                let layer_a_phase_secs = canary_phase_offset_secs(
                    gpu_ordinal,
                    gpu_count,
                    crate::canary::VF_LAYER_A_DEFAULT_SECS,
                );
                let mut canary_sched = CanarySchedule::new(
                    Instant::now(),
                    crate::canary::layer_b_cadence(
                        canary_period_secs,
                        vf_ctrl.current_core_offset_mhz(),
                    )
                    .0,
                    layer_a_phase_secs,
                    canary_phase_secs,
                );
                // Autotune-off canary failure streak: escalated warning every 5 (Q2).
                let mut observed_canary_streak = ObservedCanaryStreak::default();
                let mut last_round_ms = 0.0f64;
                let mut ema_wall_tf: Option<f64> = None;
                let mut ema_burst_tf: Option<f64> = None;
                let mut ema_tps: Option<f64> = None;
                let mut backoff = Duration::from_secs(2);
                let mut quarantined_this_gpu = false;
                let mut no_job_since: Option<Instant> = None;
                let mut idle_offset_zeroed = false;
                let core_voltage_active = gpu_ov_for_vf
                    .as_ref()
                    .is_some_and(|o| o.core_voltage_mv.is_some());
                let mut startup_canary_pending = autotune
                    || core_voltage_active
                    || gpu_ov_for_vf
                        .as_ref()
                        .is_some_and(|o| o.require_startup_canary);
                // Mandatory post-apply Layer A + 0-ULP selftest gate when --core-voltage was
                // applied at startup (GB202/GB203, design §3): runs BEFORE any share can be
                // produced or submitted. Low-floor dies (GB206) run this gate immediately after
                // their deferred loaded-reference apply completes.
                if clock_guards_w.is_core_voltage_applied(dev_idx) {
                    match crate::canary::run_selftest(dev_idx) {
                        Ok(rep) => {
                            info!(
                                "[core-voltage][gpu={dev_idx} pci={canonical_pci}] post-apply selftest PASS (B200 0-ULP + Layer A {}/{} SMs + Layer B DMR)",
                                rep.layer_a_canary.raw.sms_tested,
                                rep.layer_a_canary.raw.sm_count
                            );
                        }
                        Err(e) => {
                            clock_guards_w.zero_offset_before_drain(dev_idx);
                            clock_guards_w.restore_gpu(dev_idx);
                            let msg = format!(
                                "GPU [{dev_idx}] (pci={canonical_pci}) post-apply --core-voltage selftest FAILED: {e:#}"
                            );
                            let decision = fault_tracker_w
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .record_gpu_fault(dev_idx, false, &msg, Instant::now());
                            match decision {
                                FaultDecision::Quarantine { remaining_healthy } => {
                                    ctrl.quarantined.store(true, Ordering::Release);
                                    warn!(
                                        "[gpu={dev_idx} pci={canonical_pci}] QUARANTINED (post-apply voltage selftest fault; {remaining_healthy} healthy GPU(s) continue): {msg}"
                                    );
                                    store_w.update_gpu(dev_idx, |g| {
                                        g.status = "faulted".into();
                                        g.zero_instantaneous_rates();
                                        g.last_heartbeat_unix_s = unix_now_s();
                                    });
                                }
                                FaultDecision::EscalateFatal { reason } => {
                                    fatal!("[gpu={dev_idx} pci={canonical_pci}] FATAL (voltage selftest): {reason}");
                                    trigger_all_abort_handles(&abort_handles_w);
                                    fatal_w.trigger(&stop_w, reason);
                                }
                            }
                            return;
                        }
                    }
                }
                let mut nonce = match seed_gpu_nonce(dev_idx) {
                    Ok(n) => n,
                    Err(e) => {
                        let msg = format!(
                            "GPU [{dev_idx}] (pci={canonical_pci}) CSPRNG nonce seed failed: {e:#}"
                        );
                        fatal!("[gpu={dev_idx} pci={canonical_pci}] FATAL: {msg}");
                        fatal_w.trigger(&stop_w, msg);
                        return;
                    }
                };

                let clear_gpu_abort_slots = || {
                    ctrl.set_abort_handle(None);
                    if let Ok(mut handles) = abort_handles_w.lock()
                        && let Some(slot) = handles.get_mut(gpu_ordinal)
                    {
                        *slot = None;
                    }
                };

                let reserve_quantized_rounds = |want_raw: u32| -> u32 {
                    let cap = quantize_chunk_pow2(want_raw, 64);
                    if cap == 0 {
                        return 0;
                    }
                    match max_rounds {
                        Some(limit) => {
                            let reserved = try_reserve_rounds(&total_rounds_w, limit, cap);
                            if reserved == 0 {
                                return 0;
                            }
                            let q = quantize_chunk_pow2(reserved, 64);
                            if q < reserved {
                                total_rounds_w
                                    .fetch_sub(u64::from(reserved - q), Ordering::AcqRel);
                            }
                            q
                        }
                        None => cap,
                    }
                };

                let reconcile_rounds = |submitted: u32, executed: u32| {
                    if max_rounds.is_some() {
                        if executed < submitted {
                            total_rounds_w
                                .fetch_sub(u64::from(submitted - executed), Ordering::AcqRel);
                        } else if executed > submitted {
                            total_rounds_w
                                .fetch_add(u64::from(executed - submitted), Ordering::AcqRel);
                        }
                    } else {
                        total_rounds_w.fetch_add(u64::from(executed), Ordering::Relaxed);
                    }
                };

                let handle_gpu_error = |err: anyhow::Error,
                                        pipe: &mut Option<GpuPipeline>,
                                        in_flight: &mut Option<InFlightBurst>,
                                        pipe_cfg: &mut Fp8PipelineConfig,
                                        active_seq: &mut u64,
                                        ramp_origin: &mut Option<Instant>,
                                        ema_wall_tf: &mut Option<f64>,
                                        ema_burst_tf: &mut Option<f64>,
                                        ema_tps: &mut Option<f64>,
                                        backoff: &mut Duration,
                                        quarantined_this_gpu: &mut bool|
                 -> bool {
                    if let Some(pending) = in_flight.take()
                        && max_rounds.is_some()
                    {
                        total_rounds_w
                            .fetch_sub(u64::from(pending.submitted_rounds), Ordering::AcqRel);
                    }
                    *active_seq = 0;
                    *ramp_origin = None;
                    *ema_wall_tf = None;
                    *ema_burst_tf = None;
                    *ema_tps = None;

                    if is_sticky_cuda_error(&err) {
                        ctrl.mining_active.store(false, Ordering::Release);
                        clock_guards_w.zero_offset_before_drain(dev_idx);
                        // Clear abort handle slots first so no external thread touches a poisoned context.
                        clear_gpu_abort_slots();
                        // Break boot-loops on unstable saved V/f profiles BEFORE restoring stock clocks / exiting 42.
                        // D12: under an external curve NVML reads 0 and the saved offset is not
                        // what runs, so no offset step-down is persisted.
                        let offsets_blocked =
                            gpu_ov_for_vf.as_ref().is_some_and(|o| o.offset_writes_blocked);
                        if autotune && offsets_blocked {
                            warn!(
                                "[gpu={dev_idx} pci={canonical_pci}] sticky fault under an external (LACT) V/f curve: no V/f profile step-down persisted (D12); relax the LACT curve"
                            );
                        } else if autotune {
                            let live_off = NvmlSession::shared()
                                .and_then(|s| {
                                    s.device_by_pci_bus_id(&canonical_pci)
                                        .ok()
                                        .and_then(|h| s.get_core_clock_offset_mhz(&h).ok())
                                })
                                .or_else(|| gpu_ov_for_vf.as_ref().and_then(|o| o.core_offset_mhz))
                                .unwrap_or(0);
                            let next_off = crate::canary::autotune_stepdown_target_mhz(
                                live_off,
                                vf_backoff_floor,
                                gpu_ov_for_vf
                                    .as_ref()
                                    .map_or(crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ, |o| {
                                        o.autotune_offset_cap_mhz()
                                    }),
                            );
                            if let Ok(Some(saved_p)) = crate::autotune::VfProfile::persist_stepdown_for_pci(
                                &canonical_pci,
                                gpu_ov_for_vf.as_ref().and_then(|o| o.vf_profile_slot.as_deref()),
                                next_off,
                                gpu_ov_for_vf.as_ref().and_then(|o| o.core_clock_mhz),
                                None,
                            ) {
                                warn!(
                                    "[gpu={dev_idx} pci={canonical_pci}] persisted -15 MHz V/f step-down ({next_off:+} MHz) to {} before sticky-fault exit",
                                    saved_p.display()
                                );
                            }
                        }
                        store_w.update_gpu(dev_idx, |g| {
                            g.vf_state = VfBackoffState::Fatal.as_str().into();
                        });
                        // CRITICAL: Explicitly restore NVML core offset, locked clocks, and power
                        // limit back to stock BEFORE parking/leaking a poisoned pipeline handle!
                        clock_guards_w.restore_gpu(dev_idx);

                        let is_bus_wide =
                            cuda_error_code(&err) == Some(CUDA_ERROR_DEVICES_UNAVAILABLE);
                        let msg = format!(
                            "GPU [{dev_idx}] (pci={canonical_pci}) sticky CUDA fault: {err:#}"
                        );
                        let decision = fault_tracker_w
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .record_gpu_fault(dev_idx, is_bus_wide, &msg, Instant::now());

                        match decision {
                            FaultDecision::Quarantine { remaining_healthy } => {
                                // Park/leak the poisoned handle instead of calling fp8_pipeline_destroy
                                // on a faulted CUDA context so healthy GPUs cannot deadlock in driver teardown.
                                if let Some(poisoned_pipe) = pipe.take() {
                                    std::mem::forget(poisoned_pipe);
                                }
                                *quarantined_this_gpu = true;
                                ctrl.quarantined.store(true, Ordering::Release);
                                warn!(
                                    "[gpu={dev_idx} pci={canonical_pci}] QUARANTINED (isolated single-GPU sticky fault; {remaining_healthy} healthy GPU(s) continue mining): {msg}"
                                );
                                store_w.update_gpu(dev_idx, |g| {
                                    g.status = "faulted".into();
                                    g.zero_instantaneous_rates();
                                    g.last_heartbeat_unix_s = unix_now_s();
                                });
                                return true;
                            }
                            FaultDecision::EscalateFatal { reason } => {
                                clear_gpu_abort_slots();
                                pipe.take();
                                fatal!("[gpu={dev_idx} pci={canonical_pci}] FATAL (Tier-2): {reason}");
                                store_w.update_gpu(dev_idx, |g| {
                                    g.status = "fatal_error".into();
                                    g.zero_instantaneous_rates();
                                });
                                trigger_all_abort_handles(&abort_handles_w);
                                fatal_w.trigger(&stop_w, reason);
                                return true;
                            }
                        }
                    }

                    // Always drop the existing pipeline FIRST to free d_arena before any Tier-1 retry.
                    clear_gpu_abort_slots();
                    pipe.take();

                    // Tier-1 recoverable error: step down VRAM shape on rc==-3/OOM or backoff.
                    if is_vram_pressure_error(&err)
                        && let Some((nm, nn, nk)) = next_vram_fallback_shape(
                            pipe_cfg.m,
                            pipe_cfg.n,
                            pipe_cfg.k,
                            pipe_cfg.lottery_h,
                            pipe_cfg.lottery_w,
                        )
                    {
                        warn!(
                            "[gpu={dev_idx} pci={canonical_pci}] VRAM pressure ({err:#}); stepping down {}x{}x{} -> {nm}x{nn}x{nk}",
                            pipe_cfg.m, pipe_cfg.n, pipe_cfg.k
                        );
                        pipe_cfg.m = nm;
                        pipe_cfg.n = nn;
                        pipe_cfg.k = nk;
                        k_ceiling.on_vram_fallback(nk);
                        store_w.update_gpu(dev_idx, |g| {
                            g.m = nm as usize;
                            g.n = nn as usize;
                            g.k = nk as usize;
                            g.status = "recovering".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        sleep_interruptible(Duration::from_millis(500), &stop_w);
                        return false;
                    }

                    error!(
                        "[gpu={dev_idx} pci={canonical_pci}] recoverable Tier-1 error ({err:#}); backing off {}s",
                        backoff.as_secs()
                    );
                    store_w.update_gpu(dev_idx, |g| {
                        g.status = "recovering".into();
                        g.zero_instantaneous_rates();
                        g.last_heartbeat_unix_s = unix_now_s();
                    });
                    sleep_interruptible(*backoff, &stop_w);
                    *backoff = tier1_next_backoff(*backoff);
                    false
                };

                let drain_in_flight = |pipe: &mut Option<GpuPipeline>,
                                       in_flight: &mut Option<InFlightBurst>,
                                       nonce: &mut u64|
                 -> Result<()> {
                    if let Some(pending) = in_flight.take() {
                        if let Some(p) = pipe.as_mut() {
                            match p.collect_burst(pending.ticket, 64) {
                                Ok(res) => {
                                    reconcile_rounds(
                                        pending.submitted_rounds,
                                        res.rounds_executed,
                                    );
                                    *nonce = pending
                                        .start_nonce
                                        .wrapping_add(u64::from(res.rounds_executed));
                                    if res.rounds_executed > 0 {
                                        store_w.dev_fee_audit().record_rounds(
                                            u64::from(res.rounds_executed),
                                            pending.is_dev_fee,
                                        );
                                        store_w.update_gpu(dev_idx, |g| {
                                            g.rounds_completed += u64::from(res.rounds_executed);
                                            g.last_heartbeat_unix_s = unix_now_s();
                                        });
                                    }
                                    if res.overflow > 0 {
                                        store_w.update_gpu(dev_idx, |g| {
                                            g.hits_ring_overflow += u64::from(res.overflow);
                                        });
                                    }
                                }
                                Err(e) => {
                                    if max_rounds.is_some() {
                                        total_rounds_w.fetch_sub(
                                            u64::from(pending.submitted_rounds),
                                            Ordering::AcqRel,
                                        );
                                    }
                                    return Err(e);
                                }
                            }
                        } else if max_rounds.is_some() {
                            total_rounds_w.fetch_sub(
                                u64::from(pending.submitted_rounds),
                                Ordering::AcqRel,
                            );
                        }
                    }
                    Ok(())
                };

                let mut deferred_cv = clock_guards_w.deferred_core_voltage_sampler(dev_idx);
                let mut deferred_cv_backend: Option<crate::core_voltage::LiveCoreVoltageBackend> =
                    None;
                let deferred_nvml = if deferred_cv.is_some() {
                    NvmlSession::shared().and_then(|s| {
                        let h = s.device_by_pci_bus_id(&canonical_pci).ok()?;
                        Some((s, h))
                    })
                } else {
                    None
                };

                while !should_stop(&stop_w) {
                    // Batch 9 Step 2: deferred loaded-reference `--core-voltage` on low-floor dies
                    // (GB206, stock rail floor < 800 mV). Warm up 15 s under load, sample SM clock + rail
                    // voltage at 5 Hz for 5 s, then drain -> apply A->B->C -> post-apply selftest.
                    if let Some(sampler) = deferred_cv.as_mut() {
                        let is_loaded =
                            pipe.is_some() && ctrl.mining_active.load(Ordering::Acquire);
                        let now = Instant::now();
                        let decision = if !is_loaded {
                            sampler.observe(now, false, None, None)
                        } else if sampler.sample_due(now) {
                            if deferred_cv_backend.is_none() {
                                deferred_cv_backend =
                                    crate::core_voltage::LiveCoreVoltageBackend::open(
                                        &canonical_pci,
                                    )
                                    .ok();
                            }
                            let sm_clk = deferred_nvml
                                .as_ref()
                                .and_then(|(s, h)| s.poll_device_fast(h).sm_clock_mhz);
                            let meas_uv = deferred_cv_backend
                                .as_ref()
                                .and_then(|b| b.read_meas_volt_uv());
                            sampler.observe(now, true, sm_clk, meas_uv)
                        } else {
                            sampler.observe(now, true, None, None)
                        };
                        if let Some(dec) = decision {
                            deferred_cv_backend = None;
                            deferred_cv = None;
                            match dec {
                                crate::core_voltage::DeferredVoltageDecision::Skip { reason } => {
                                    warn!("{reason}");
                                    clock_guards_w.mark_deferred_core_voltage_skipped(dev_idx);
                                }
                                crate::core_voltage::DeferredVoltageDecision::Apply {
                                    median_sm_mhz,
                                    median_loaded_volt_uv,
                                    ..
                                } => {
                                    let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                                    let apply_and_verify = clock_guards_w
                                        .apply_deferred_core_voltage(
                                            dev_idx,
                                            median_loaded_volt_uv,
                                            median_sm_mhz,
                                        )
                                        .and_then(|_| crate::canary::run_selftest(dev_idx));
                                    match apply_and_verify {
                                        Ok(rep) => {
                                            info!(
                                                "[core-voltage][gpu={dev_idx} pci={canonical_pci}] post-apply selftest PASS (B200 0-ULP + Layer A {}/{} SMs + Layer B DMR)",
                                                rep.layer_a_canary.raw.sms_tested,
                                                rep.layer_a_canary.raw.sm_count
                                            );
                                        }
                                        Err(e) => {
                                            clock_guards_w.zero_offset_before_drain(dev_idx);
                                            clock_guards_w.restore_gpu(dev_idx);
                                            let msg = format!(
                                                "GPU [{dev_idx}] (pci={canonical_pci}) deferred --core-voltage apply/selftest FAILED: {e:#}"
                                            );
                                            let decision = fault_tracker_w
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .record_gpu_fault(
                                                    dev_idx,
                                                    false,
                                                    &msg,
                                                    Instant::now(),
                                                );
                                            match decision {
                                                FaultDecision::Quarantine { remaining_healthy } => {
                                                    ctrl.quarantined.store(true, Ordering::Release);
                                                    warn!(
                                                        "[gpu={dev_idx} pci={canonical_pci}] QUARANTINED (deferred voltage fault; {remaining_healthy} healthy GPU(s) continue): {msg}"
                                                    );
                                                    store_w.update_gpu(dev_idx, |g| {
                                                        g.status = "faulted".into();
                                                        g.zero_instantaneous_rates();
                                                        g.last_heartbeat_unix_s = unix_now_s();
                                                    });
                                                }
                                                FaultDecision::EscalateFatal { reason } => {
                                                    fatal!(
                                                        "[gpu={dev_idx} pci={canonical_pci}] FATAL (deferred voltage): {reason}"
                                                    );
                                                    trigger_all_abort_handles(&abort_handles_w);
                                                    fatal_w.trigger(&stop_w, reason);
                                                }
                                            }
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Memory-clock shape switch: follow the memory clock the GPU actually mines at
                    // (whoever set it); never changes a clock. Same rebuild path as the K guard.
                    if let Some(sw) = shape_switch.as_mut() {
                        let mining = pipe.is_some() && ctrl.mining_active.load(Ordering::Acquire);
                        let now = Instant::now();
                        let mem = if mining {
                            store_w
                                .read_gpus()
                                .into_iter()
                                .find(|g| g.device_idx == dev_idx)
                                .and_then(|g| g.mem_clock_mhz)
                        } else {
                            None
                        };
                        if let Some(next) = sw.observe(mem, mining, now) {
                            let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                            warn!(
                                "[gpu={dev_idx} pci={canonical_pci}] {}; rebuilding pipeline (was {}x{}x{} swz {})",
                                mem_shape_message(mem, sw.on_low(), next),
                                pipe_cfg.m,
                                pipe_cfg.n,
                                pipe_cfg.k,
                                pipe_cfg.gemm_cfg.swizzle_group
                            );
                            clear_gpu_abort_slots();
                            pipe.take();
                            pipe_cfg.m = next.m;
                            pipe_cfg.n = next.n;
                            pipe_cfg.k = next.k;
                            pipe_cfg.gemm_cfg.swizzle_group = next.swz;
                            // The proof-size guard below lowers K for the session if it must.
                            configured_k = next.k;
                            k_ceiling.reset(next.k);
                            proof_size_unfit_logged = false;
                            active_seq = 0;
                            last_b_seed = None;
                            ramp_origin = None;
                            ema_wall_tf = None;
                            ema_burst_tf = None;
                            ema_tps = None;
                            store_w.update_gpu(dev_idx, |g| {
                                g.status = "reconfiguring_shape".into();
                                g.m = next.m as usize;
                                g.n = next.n as usize;
                                g.k = next.k as usize;
                                g.zero_instantaneous_rates();
                                g.last_heartbeat_unix_s = unix_now_s();
                            });
                            continue;
                        }
                    }

                    // Pool auto-fallback: rebuild 16x32 pipeline to 4x128 if pool rejected consecutive tiles.
                    if fallback_tile_w.load(Ordering::Acquire)
                        && pipe_cfg.lottery_h == 16
                        && pipe_cfg.lottery_w == 32
                        && pipe_cfg.m % 4 == 0
                        && pipe_cfg.n % 128 == 0
                    {
                        let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                        warn!(
                            "[gpu={dev_idx} pci={canonical_pci}] Pool auto-fallback: rebuilding pipeline tile 16x32 -> 4x128"
                        );
                        clear_gpu_abort_slots();
                        pipe.take();
                        pipe_cfg.lottery_h = 4;
                        pipe_cfg.lottery_w = 128;
                        // The proof-size guard below lowers K at once if 4x128 does not fit
                        // the session's line cap (4x128 at K=5120 is 1.15 MB of plain base64).
                        active_seq = 0;
                        last_b_seed = None;
                        ramp_origin = None;
                        ema_wall_tf = None;
                        ema_burst_tf = None;
                        ema_tps = None;
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "reconfiguring_tile".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        continue;
                    }

                    // Proof-size guard: keep (tile, K) inside the active Stratum session's line
                    // cap (1 MiB plain, 256 KiB gzip/zstd). Re-evaluated every iteration, so a
                    // failover to a pool with another encoding re-selects K (and restores the
                    // configured K when it fits again). K follows the user pool's encoding only:
                    // a dev-fee pool that resolves to a looser-capped encoding than the user
                    // pool can see its 4x128 dev-fee shares refused locally (user shares are
                    // never affected); rebuilding the arena per dev-fee window would cost more.
                    if stratum_mode_w && sess_w.load(Ordering::Acquire) != 0 {
                        let enc = ResolvedProofEncoding::from_u8(enc_w.load(Ordering::Acquire));
                        let (h, w) = (pipe_cfg.lottery_h as usize, pipe_cfg.lottery_w as usize);
                        match k_ceiling.session_k(enc, h, w) {
                            Some(k) if k != pipe_cfg.k => {
                                let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                                warn!(
                                    "[gpu={dev_idx} pci={canonical_pci}] {}",
                                    proof_size_guard_message(
                                        enc,
                                        h,
                                        w,
                                        pipe_cfg.k,
                                        k,
                                        configured_k
                                    )
                                );
                                clear_gpu_abort_slots();
                                pipe.take();
                                pipe_cfg.k = k;
                                proof_size_unfit_logged = false;
                                active_seq = 0;
                                last_b_seed = None;
                                ramp_origin = None;
                                ema_wall_tf = None;
                                ema_burst_tf = None;
                                ema_tps = None;
                                store_w.update_gpu(dev_idx, |g| {
                                    g.status = "reconfiguring_k".into();
                                    g.k = k as usize;
                                    g.zero_instantaneous_rates();
                                    g.last_heartbeat_unix_s = unix_now_s();
                                });
                                continue;
                            }
                            None if !proof_size_unfit_logged => {
                                proof_size_unfit_logged = true;
                                warn!(
                                    "[gpu={dev_idx} pci={canonical_pci}] Proof-size guard: no K >= {} fits tile {h}x{w} under the {} cap; shares will be refused locally ([local]) until the encoding or tile changes",
                                    fp8_net_stratum::proof_size::K_FIT_MIN,
                                    enc.as_str()
                                );
                            }
                            _ => {}
                        }
                    }

                    // Watchdog Stage-1 reset: drop `pipe` FIRST to free `d_arena` before reallocating.
                    if ctrl.reset_requested.swap(false, Ordering::SeqCst) {
                        ctrl.mining_active.store(false, Ordering::Release);
                        if clock_guards_w.zero_offset_before_drain(dev_idx) {
                            idle_offset_zeroed = true;
                        }
                        let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                        warn!(
                            "[gpu={dev_idx} pci={canonical_pci}] Watchdog reset: freeing VRAM arena before recreate"
                        );
                        clear_gpu_abort_slots();
                        pipe.take();
                        active_seq = 0;
                        last_b_seed = None;
                        ramp_origin = None;
                        ema_wall_tf = None;
                        ema_burst_tf = None;
                        ema_tps = None;
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "resetting".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        sleep_interruptible(Duration::from_millis(500), &stop_w);
                        continue;
                    }

                    // Desktop auto-yield release: drop `pipe` immediately to return 100% VRAM.
                    if ctrl.yield_released.load(Ordering::Acquire) {
                        ctrl.mining_active.store(false, Ordering::Release);
                        if clock_guards_w.zero_offset_before_drain(dev_idx) {
                            idle_offset_zeroed = true;
                        }
                        let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                        if pipe.take().is_some() {
                            clear_gpu_abort_slots();
                            active_seq = 0;
                            last_b_seed = None;
                        }
                        ramp_origin = None;
                        ema_wall_tf = None;
                        ema_burst_tf = None;
                        ema_tps = None;
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "auto_yield_released".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        sleep_interruptible(Duration::from_millis(100), &stop_w);
                        continue;
                    }

                    if ctrl.thermal_pause.load(Ordering::Acquire) {
                        ctrl.mining_active.store(false, Ordering::Release);
                        if clock_guards_w.zero_offset_before_drain(dev_idx) {
                            idle_offset_zeroed = true;
                        }
                        if let Err(e) = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce) {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }
                        need_clear_abort = true;
                        ramp_origin = None;
                        ema_wall_tf = None;
                        ema_burst_tf = None;
                        ema_tps = None;
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "thermal_pause".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        sleep_interruptible(Duration::from_millis(100), &stop_w);
                        continue;
                    }

                    // Dual-layer SDC canaries (Layer A: 90s / 2m-probation All-SM golden mirror;
                    // Layer B: sdc_canary_mins zero-rebuild live-arena DMR + async CPU check)
                    // wired to per-GPU closed-loop VfBackoffController (-15 MHz ratchet before EX_GPU_FATAL 42).
                    let now_canary = Instant::now();
                    if vf_ctrl.tick_probation(now_canary) {
                        ok!(
                            "[gpu={dev_idx} pci={canonical_pci}] V/f backoff probation completed cleanly (10m) — returning to mining state"
                        );
                        store_w.update_gpu(dev_idx, |g| {
                            g.vf_state = VfBackoffState::Mining.as_str().into();
                        });
                    }
                    let local_verify_ev =
                        ctrl.local_verify_failed_events.swap(0, Ordering::AcqRel);
                    let mut local_verify_window_hits = 0usize;
                    for _ in 0..local_verify_ev {
                        local_verify_window_hits = vf_ctrl.record_local_verify_failure(now_canary);
                    }
                    let async_layer_b_failed =
                        ctrl.layer_b_verify_failed.swap(false, Ordering::AcqRel);
                    let canary_fault_req = ctrl.canary_requested.swap(false, Ordering::AcqRel);
                    let layer_a_due = canary_sched.layer_a_due(now_canary);
                    let layer_b_due = canary_sched.layer_b_due(now_canary, vf_ctrl.is_probation());

                    if async_layer_b_failed || canary_fault_req || layer_a_due || layer_b_due {
                        if let Err(e) = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce) {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }

                        let mut detected_fault: Option<SdcFaultContext> = None;
                        let mut cuda_err: Option<anyhow::Error> = None;
                        let mut canary_passed = false;

                        if async_layer_b_failed {
                            detected_fault = Some(SdcFaultContext {
                                layer: SdcTriggerLayer::Dmr,
                                detail: "async Layer B extracted proof failed CPU verify_plain_proof_v4".into(),
                                fault_smid: None,
                                fault_sm_mask: None,
                            });
                        } else if let Some(p) = pipe.as_mut() {
                            // 1. Layer A (All-SM Hot-Die Golden Mirror, < 0.3 ms)
                            if canary_fault_req || layer_a_due {
                                match run_canary_layer_a_checked(p, 1) {
                                    Ok(Ok(rep)) => {
                                        canary_passed = true;
                                        canary_sched.record_layer_a(
                                            Instant::now(),
                                            vf_ctrl.layer_a_cadence(),
                                            CanaryRun::Passed,
                                        );
                                        store_w.update_gpu(dev_idx, |g| {
                                            g.sdc_canaries_passed += 1;
                                            g.last_heartbeat_unix_s = unix_now_s();
                                        });
                                        if canary_fault_req {
                                            ok!(
                                                "[gpu={dev_idx} pci={canonical_pci}] Layer A SDC canary PASSED ({}/{} SMs, {:.2} ms)",
                                                rep.raw.sms_tested, rep.raw.sm_count, rep.elapsed_ms
                                            );
                                        }
                                        // 2nd local verify failure within 30m triggers backoff even if Layer A passed.
                                        if local_verify_window_hits >= 2 {
                                            detected_fault = Some(SdcFaultContext {
                                                layer: SdcTriggerLayer::LocalVerify,
                                                detail: format!(
                                                    "{local_verify_window_hits} local verify_plain_proof_v4 failures within 30m window"
                                                ),
                                                fault_smid: None,
                                                fault_sm_mask: None,
                                            });
                                        }
                                    }
                                    Ok(Err(fault)) => {
                                        canary_sched.record_layer_a(
                                            Instant::now(),
                                            vf_ctrl.layer_a_cadence(),
                                            CanaryRun::Faulted,
                                        );
                                        detected_fault = Some(fault);
                                    }
                                    Err(e) => {
                                        cuda_err = Some(e);
                                    }
                                }
                            }

                            // 2. Layer B (Zero-Rebuild Live-Arena DMR + Async CPU proof check)
                            if detected_fault.is_none()
                                && cuda_err.is_none()
                                && layer_b_due
                                && active_seq != 0
                                && let Some(cur_job) = job_w.read().unwrap().clone()
                                && cur_job.seq == active_seq
                            {
                                // Widened band (> +210 MHz): 16+16 rounds (8 x 2+2 DMR calls)
                                // every 30 s; otherwise one 2+2 call at the configured cadence.
                                let (lb_period, lb_calls) = crate::canary::layer_b_cadence(
                                    canary_period_secs,
                                    vf_ctrl.current_core_offset_mhz(),
                                );
                                let mut lb_res = Ok((None, Vec::new()));
                                for _ in 0..lb_calls {
                                    match run_canary_layer_b_extract(
                                        p,
                                        &cur_job.proposed_header,
                                        &cur_job.ancestor_header,
                                        &cur_job.ancestor_chain,
                                        CANARY_B_DEFAULT_NONCE,
                                    ) {
                                        Ok((b_sum, proofs)) => {
                                            if let Ok((first, kept)) = &mut lb_res
                                                && first.is_none()
                                            {
                                                // CPU-verify the first call's hits only.
                                                *first = Some(b_sum);
                                                kept.extend(proofs);
                                            }
                                        }
                                        Err(e) => {
                                            lb_res = Err(e);
                                            break;
                                        }
                                    }
                                }
                                match lb_res {
                                    Ok((_b_sum, pending_proofs)) => {
                                        canary_passed = true;
                                        canary_sched.record_layer_b_every(
                                            Instant::now(),
                                            CanaryRun::Passed,
                                            lb_period,
                                        );
                                        store_w.update_gpu(dev_idx, |g| {
                                            g.sdc_canaries_passed += 1;
                                            g.last_heartbeat_unix_s = unix_now_s();
                                        });
                                        if !pending_proofs.is_empty() {
                                            let ctrl_b = ctrl.clone();
                                            let store_b = store_w.clone();
                                            let pci_b = canonical_pci.clone();
                                            cpu_verify_pool().spawn(move || {
                                                for proof in pending_proofs {
                                                    if let Err(e) = proof.verify() {
                                                        error!(
                                                            "[canary-layer-b][gpu={dev_idx} pci={pci_b}] async CPU verify_plain_proof_v4 FAILED: {e:#}"
                                                        );
                                                        store_b.update_gpu(dev_idx, |g| {
                                                            g.canary_failures_dmr += 1;
                                                            g.sdc_canaries_failed += 1;
                                                        });
                                                        ctrl_b
                                                            .layer_b_verify_failed
                                                            .store(true, Ordering::Release);
                                                        break;
                                                    }
                                                }
                                            });
                                        }
                                    }
                                    Err(e) => {
                                        if is_sticky_cuda_error(&e) {
                                            cuda_err = Some(e);
                                        } else {
                                            canary_sched.record_layer_b_every(
                                                Instant::now(),
                                                CanaryRun::Faulted,
                                                lb_period,
                                            );
                                            detected_fault = Some(SdcFaultContext {
                                                layer: SdcTriggerLayer::Dmr,
                                                detail: format!("{e:#}"),
                                                fault_smid: None,
                                                fault_sm_mask: None,
                                            });
                                        }
                                    }
                                }
                            }
                        } else if canary_fault_req || layer_a_due {
                            // Pipeline not yet allocated: fallback to standalone 0-ULP B200 GEMM canary.
                            match run_sdc_canary(dev_idx, GemmMode::MxF8F6F4) {
                                Ok(_) => {
                                    canary_passed = true;
                                    canary_sched.record_layer_a(
                                        Instant::now(),
                                        vf_ctrl.layer_a_cadence(),
                                        CanaryRun::Passed,
                                    );
                                    store_w.update_gpu(dev_idx, |g| {
                                        g.sdc_canaries_passed += 1;
                                        g.last_heartbeat_unix_s = unix_now_s();
                                    });
                                }
                                Err(e) => {
                                    if is_sticky_cuda_error(&e) {
                                        cuda_err = Some(e);
                                    } else {
                                        canary_sched.record_layer_a(
                                            Instant::now(),
                                            vf_ctrl.layer_a_cadence(),
                                            CanaryRun::Faulted,
                                        );
                                        detected_fault = Some(SdcFaultContext {
                                            layer: SdcTriggerLayer::Golden,
                                            detail: format!("{e:#}"),
                                            fault_smid: None,
                                            fault_sm_mask: None,
                                        });
                                    }
                                }
                            }
                        }

                        if let Some(e) = cuda_err {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }

                        if let Some(fault) = detected_fault {
                            // `--power-save`: undo a P3 lock held at the time (proposal P3.2).
                            ctrl.power_save_canary_fault.store(true, Ordering::Release);
                            store_w.update_gpu(dev_idx, |g| {
                                g.sdc_canaries_failed += 1;
                                match fault.layer {
                                    SdcTriggerLayer::Golden => g.canary_failures_golden += 1,
                                    SdcTriggerLayer::Dmr => g.canary_failures_dmr += 1,
                                    SdcTriggerLayer::LocalVerify => {
                                        g.canary_failures_local_verify += 1;
                                    }
                                }
                                if let Some(smid) = fault.fault_smid {
                                    g.last_fault_smid = Some(smid);
                                }
                                g.vf_state = VfBackoffState::Validating.as_str().into();
                                g.last_heartbeat_unix_s = unix_now_s();
                            });

                            // Autotune off: observed only, with or without NVML. Autotune on:
                            // closed-loop backoff, which escalates when NVML is unavailable.
                            let outcome = {
                                let requal_job = job_w.read().unwrap().clone();
                                vf_ctrl.handle_recoverable_sdc(
                                    &fault,
                                    vf_actuator.as_mut(),
                                    || {
                                        let Some(p) = pipe.as_mut() else {
                                            return run_sdc_canary(dev_idx, GemmMode::MxF8F6F4)
                                                .map(|_| ())
                                                .map_err(|e| SdcFaultContext {
                                                    layer: SdcTriggerLayer::Golden,
                                                    detail: format!("{e:#}"),
                                                    fault_smid: None,
                                                    fault_sm_mask: None,
                                                });
                                        };
                                        // 3x Layer A All-SM Golden Mirror
                                        match run_canary_layer_a_checked(p, 3) {
                                            Ok(Ok(_)) => {}
                                            Ok(Err(f)) => return Err(f),
                                            Err(e) => {
                                                return Err(SdcFaultContext {
                                                    layer: SdcTriggerLayer::Golden,
                                                    detail: format!("{e:#}"),
                                                    fault_smid: None,
                                                    fault_sm_mask: None,
                                                });
                                            }
                                        }
                                        // 1x Layer B Live-Arena DMR + synchronous CPU proof check
                                        if active_seq != 0
                                            && let Some(ref rj) = requal_job
                                            && rj.seq == active_seq
                                        {
                                            run_canary_layer_b_sync(
                                                p,
                                                &rj.proposed_header,
                                                &rj.ancestor_header,
                                                &rj.ancestor_chain,
                                                CANARY_B_DEFAULT_NONCE,
                                            )
                                            .map_err(|e| SdcFaultContext {
                                                layer: SdcTriggerLayer::Dmr,
                                                detail: format!("{e:#}"),
                                                fault_smid: None,
                                                fault_sm_mask: None,
                                            })?;
                                        }
                                        Ok(())
                                    },
                                    Instant::now(),
                                )
                            };

                            // Design §3: when --core-voltage is active, ANY SDC canary fault
                            // immediately escalates to quarantine + full OQ-043 + voltage restore
                            // (never keep hashing undervolted after a fault).
                            let outcome = match outcome {
                                VfBackoffOutcome::ObservedOnly { detail } if core_voltage_active => {
                                    VfBackoffOutcome::EscalateFatal {
                                        reason: format!(
                                            "--core-voltage active: SDC canary fault ({detail}); refusing to continue hashing undervolted"
                                        ),
                                    }
                                }
                                other => other,
                            };
                            match outcome {
                                VfBackoffOutcome::RecoveredProbation {
                                    new_offset_mhz,
                                    new_core_clock_mhz,
                                    steps_taken,
                                    persisted_path,
                                } => {
                                    let persisted_str = persisted_path
                                        .as_ref()
                                        .map(|p| format!(" | saved {}", p.display()))
                                        .unwrap_or_default();
                                    warn!(
                                        "[gpu={dev_idx} pci={canonical_pci}] V/f SDC BACKOFF RECOVERED (steps={steps_taken}, offset={new_offset_mhz:?} MHz, clock={new_core_clock_mhz:?} MHz{persisted_str}) — entering 10m probation (2m canary)"
                                    );
                                    canary_sched
                                        .enter_probation(Instant::now(), vf_ctrl.layer_a_cadence());
                                    ctrl.consecutive_verify_failures.store(0, Ordering::Release);
                                    if let Some(off) = new_offset_mhz {
                                        // Keep the thermal derater at or below this offset.
                                        ctrl.vf_backed_off_offset_mhz.store(off, Ordering::Release);
                                    }
                                    if let Some(clk) = new_core_clock_mhz {
                                        // The OQ-043 guard must never tighten back above this.
                                        ctrl.vf_backed_off_clock_mhz.store(clk, Ordering::Release);
                                    }
                                    store_w.update_gpu(dev_idx, |g| {
                                        g.vf_backoff_steps = u64::from(steps_taken);
                                        g.core_offset_mhz = new_offset_mhz;
                                        g.last_fault_smid = vf_ctrl.last_fault_smid();
                                        g.vf_state = VfBackoffState::Probation.as_str().into();
                                        g.last_heartbeat_unix_s = unix_now_s();
                                    });
                                }
                                VfBackoffOutcome::ObservedOnly { detail } => {
                                    warn!(
                                        "[gpu={dev_idx} pci={canonical_pci}] SDC canary FAULT ({:?}): {detail} | autotune off: tune left as configured, mining continues",
                                        fault.layer
                                    );
                                    if let Some(warning) =
                                        observed_canary_streak.record_failure(&canonical_pci)
                                    {
                                        warn!("[gpu={dev_idx} pci={canonical_pci}] {warning}");
                                    }
                                    ctrl.consecutive_verify_failures.store(0, Ordering::Release);
                                    store_w.update_gpu(dev_idx, |g| {
                                        g.last_fault_smid = vf_ctrl.last_fault_smid();
                                        g.vf_state = VfBackoffState::Mining.as_str().into();
                                        g.last_heartbeat_unix_s = unix_now_s();
                                    });
                                }
                                VfBackoffOutcome::EscalateFatal { reason } => {
                                    ctrl.mining_active.store(false, Ordering::Release);
                                    clock_guards_w.zero_offset_before_drain(dev_idx);
                                    clear_gpu_abort_slots();
                                    pipe.take();
                                    clock_guards_w.restore_gpu(dev_idx);
                                    let msg = format!(
                                        "GPU [{dev_idx}] (pci={canonical_pci}) SDC backoff escalated: {reason}"
                                    );
                                    let decision = fault_tracker_w
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .record_gpu_fault(dev_idx, false, &msg, Instant::now());
                                    match decision {
                                        FaultDecision::Quarantine { remaining_healthy } => {
                                            quarantined_this_gpu = true;
                                            ctrl.quarantined.store(true, Ordering::Release);
                                            warn!(
                                                "[gpu={dev_idx} pci={canonical_pci}] QUARANTINED (SDC fault; {remaining_healthy} healthy GPU(s) continue mining): {msg}"
                                            );
                                            store_w.update_gpu(dev_idx, |g| {
                                                g.vf_backoff_steps = u64::from(vf_ctrl.steps_taken());
                                                g.last_fault_smid = vf_ctrl.last_fault_smid();
                                                g.vf_state = VfBackoffState::Fatal.as_str().into();
                                                g.status = "faulted".into();
                                                g.zero_instantaneous_rates();
                                                g.last_heartbeat_unix_s = unix_now_s();
                                            });
                                            break;
                                        }
                                        FaultDecision::EscalateFatal { reason } => {
                                            fatal!(
                                                "[gpu={dev_idx} pci={canonical_pci}] FATAL (SDC): {reason}"
                                            );
                                            store_w.update_gpu(dev_idx, |g| {
                                                g.vf_backoff_steps = u64::from(vf_ctrl.steps_taken());
                                                g.last_fault_smid = vf_ctrl.last_fault_smid();
                                                g.vf_state = VfBackoffState::Fatal.as_str().into();
                                                g.status = "sdc_fault".into();
                                                g.zero_instantaneous_rates();
                                            });
                                            trigger_all_abort_handles(&abort_handles_w);
                                            fatal_w.trigger(&stop_w, reason);
                                            break;
                                        }
                                    }
                                }
                            }
                        } else if canary_passed {
                            observed_canary_streak.record_pass();
                        }
                    }

                    // Ensure GPU pipeline arena is allocated (with Tier-1 retry & VRAM ladder).
                    if pipe.is_none() {
                        match GpuPipeline::new(pipe_cfg) {
                            Ok(mut new_pipe) => {
                                if let Err(e) = new_pipe
                                    .set_operand_mode(operand_mode_w, nonce)
                                    .and_then(|()| new_pipe.clear_hits())
                                {
                                    drop(new_pipe);
                                    if handle_gpu_error(
                                        e,
                                        &mut pipe,
                                        &mut in_flight,
                                        &mut pipe_cfg,
                                        &mut active_seq,
                                        &mut ramp_origin,
                                        &mut ema_wall_tf,
                                        &mut ema_burst_tf,
                                        &mut ema_tps,
                                        &mut backoff,
                                        &mut quarantined_this_gpu,
                                    ) {
                                        break;
                                    }
                                    continue;
                                }
                                let actual_vram_mib =
                                    new_pipe.vram_bytes() as f64 / (1024.0 * 1024.0);
                                store_w.update_gpu(dev_idx, |g| {
                                    g.static_vram_mib = actual_vram_mib;
                                    g.operands = operand_mode_w.as_str().into();
                                    g.status = "waiting_job".into();
                                    g.zero_instantaneous_rates();
                                    g.last_heartbeat_unix_s = unix_now_s();
                                });
                                let while_str = if new_pipe.while_graph_enabled() {
                                    "while"
                                } else {
                                    "flat-2buf"
                                };
                                let l2_str = new_pipe
                                    .l2_info()
                                    .map(|l| {
                                        format!(
                                            " | l2_persist={:.1}/{:.1}MiB({})",
                                            l.persist_bytes as f64 / (1024.0 * 1024.0),
                                            l.persist_max_bytes as f64 / (1024.0 * 1024.0),
                                            if l.covers_a_and_b != 0 { "A+B" } else { "B" }
                                        )
                                    })
                                    .unwrap_or_default();
                                let sidecar_str = if new_pipe.cu13_sidecar_active() {
                                    " | v2=cu13-sidecar"
                                } else {
                                    ""
                                };
                                info!(
                                    "[gpu={dev_idx} pci={canonical_pci}] {} | sku={} | {}x{}x{} | tile {}x{} swz={} | graph={while_str} | static_vram={:.2} MiB{l2_str}{sidecar_str}",
                                    info.name,
                                    sku.name,
                                    pipe_cfg.m,
                                    pipe_cfg.n,
                                    pipe_cfg.k,
                                    pipe_cfg.lottery_h,
                                    pipe_cfg.lottery_w,
                                    pipe_cfg.gemm_cfg.swizzle_group,
                                    actual_vram_mib
                                );
                                let ah = new_pipe.abort_handle();
                                ctrl.set_abort_handle(Some(ah.clone()));
                                if let Ok(mut handles) = abort_handles_w.lock()
                                    && let Some(slot) = handles.get_mut(gpu_ordinal)
                                {
                                    *slot = Some(ah);
                                }
                                pipe = Some(new_pipe);
                                need_clear_abort = true;
                                active_seq = 0;
                                last_b_seed = None;
                                if startup_canary_pending {
                                    startup_canary_pending = false;
                                    ctrl.canary_requested.store(true, Ordering::Release);
                                    continue;
                                }
                            }
                            Err(e) => {
                                if handle_gpu_error(
                                    e,
                                    &mut pipe,
                                    &mut in_flight,
                                    &mut pipe_cfg,
                                    &mut active_seq,
                                    &mut ramp_origin,
                                    &mut ema_wall_tf,
                                    &mut ema_burst_tf,
                                    &mut ema_tps,
                                    &mut backoff,
                                    &mut quarantined_this_gpu,
                                ) {
                                    break;
                                }
                                continue;
                            }
                        }
                    }

                    let maybe_job = job_w.read().unwrap().clone();
                    let Some(job) = maybe_job else {
                        ctrl.mining_active.store(false, Ordering::Release);
                        let gap_start = *no_job_since.get_or_insert_with(Instant::now);
                        if (in_flight.is_some() || gap_start.elapsed() >= OQ043_IDLE_GAP)
                            && clock_guards_w.zero_offset_before_drain(dev_idx)
                        {
                            idle_offset_zeroed = true;
                        }
                        if let Err(e) = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce) {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }
                        need_clear_abort = true;
                        ramp_origin = None;
                        ema_wall_tf = None;
                        ema_burst_tf = None;
                        ema_tps = None;
                        store_w.update_gpu(dev_idx, |g| {
                            g.status = "paused".into();
                            g.zero_instantaneous_rates();
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                        sleep_interruptible(Duration::from_millis(100), &stop_w);
                        continue;
                    };

                    if job.seq != active_seq {
                        if let Err(e) = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce) {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }
                        let needs_b_rebuild = active_seq == 0 || last_b_seed != Some(job.b_seed);
                        // Multi-GPU PSU & CUDA driver smoothing: bound concurrent B-matrix rebuilds
                        // via semaphore (max 2 on >=4-GPU rigs, 1 on 2-3-GPU rigs).
                        let _rebuild_permit = if gpu_count > 1 && needs_b_rebuild {
                            let Some(permit) = rebuild_sem_w.acquire(&stop_w) else {
                                break;
                            };
                            Some(permit)
                        } else {
                            None
                        };
                        let upd_res = {
                            let p = pipe.as_mut().unwrap();
                            p.drain().and_then(|()| {
                                p.update_job_from_headers(
                                    job.seq as u32,
                                    &job.proposed_header,
                                    &job.ancestor_header,
                                    job.b_seed,
                                    job.nbits,
                                    active_seq == 0,
                                )
                            })
                        };
                        drop(_rebuild_permit);
                        if let Err(e) = upd_res {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            last_b_seed = None;
                            continue;
                        }
                        active_seq = job.seq;
                        last_b_seed = Some(job.b_seed);
                        need_clear_abort = true;
                        burst_clock = Instant::now();
                    }

                    // Dekker-ordered abort flag clear: clear abort BEFORE re-checking all preemption
                    // flags so a concurrent NewJob / stop / thermal_pause / yield_released / reset
                    // that raced right before `set_abort(false)` is never lost.
                    if need_clear_abort && in_flight.is_none() {
                        if let Err(e) = pipe.as_mut().unwrap().set_abort(false) {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }
                        need_clear_abort = false;
                        let current_seq = job_w.read().unwrap().as_ref().map(|j| j.seq);
                        if current_seq != Some(job.seq)
                            || should_stop(&stop_w)
                            || ctrl.thermal_pause.load(Ordering::Acquire)
                            || ctrl.yield_released.load(Ordering::Acquire)
                            || ctrl.reset_requested.load(Ordering::Acquire)
                            || fallback_tile_w.load(Ordering::Acquire)
                        {
                            continue;
                        }
                        burst_clock = Instant::now();
                    }

                    // Initialize ramp origin on the first active burst (never during waiting_job/pause).
                    // Combine user --gpu-share with proportional thermal governor cap and NVML --auto-yield cap.
                    no_job_since = None;
                    if idle_offset_zeroed {
                        clock_guards_w.restore_offset_after_idle(dev_idx);
                        idle_offset_zeroed = false;
                    }
                    ctrl.mining_active.store(true, Ordering::Release);
                    let thermal_cap = ctrl.thermal_cap_pct.load(Ordering::Acquire).clamp(1, 100);
                    let yield_cap = ctrl.yield_cap_pct.load(Ordering::Acquire).clamp(1, 100);
                    let target_share = gpu_share.min(thermal_cap).min(yield_cap);
                    let origin = *ramp_origin.get_or_insert_with(Instant::now);
                    let eff_share = compute_effective_share(
                        target_share,
                        ramp_secs,
                        origin.elapsed().as_secs_f64(),
                    );
                    let throttled = eff_share < 99.5;
                    let burst_cap_ms = ctrl.burst_cap_ms.load(Ordering::Acquire);
                    let rounds_cap =
                        compute_rounds_cap(batch_rounds, throttled, burst_cap_ms, last_round_ms);
                    let yield_ms = effective_yield_ms(
                        yield_ms,
                        yield_on_load,
                        ctrl.ext_gpu_load.load(Ordering::Acquire),
                    );
                    let use_double_buffer = use_double_buffer_for(throttled, yield_ms, burst_cap_ms);

                    let t0 = Instant::now();
                    let burst_res: Result<(u32, Vec<fp8_cuda_sys::Fp8HitRecord>, u32, bool, f64)> = (|| {
                        let p = pipe.as_mut().unwrap();
                        if use_double_buffer {
                            // 2-in-flight zero-bubble cross-burst loop: submit Burst N+1 before
                            // blocking on collect_burst(Burst N).
                            let active = match in_flight.take() {
                                Some(b) => b,
                                None => {
                                    let r0 = reserve_quantized_rounds(rounds_cap);
                                    if r0 == 0 {
                                        stop_w.store(true, Ordering::Relaxed);
                                        return Ok((0, Vec::new(), 0, false, 0.0));
                                    }
                                    burst_clock = Instant::now();
                                    let ticket = match p.submit_burst(nonce, r0, true) {
                                        Ok(t) => t,
                                        Err(e) => {
                                            if max_rounds.is_some() {
                                                total_rounds_w.fetch_sub(u64::from(r0), Ordering::AcqRel);
                                            }
                                            return Err(e);
                                        }
                                    };
                                    InFlightBurst {
                                        ticket,
                                        start_nonce: nonce,
                                        submitted_rounds: r0,
                                        is_dev_fee: job.is_dev_fee,
                                    }
                                }
                            };

                            // Speculatively enqueue Burst N+1 while Burst N executes on GPU.
                            let can_speculate = !should_stop(&stop_w)
                                && !ctrl.thermal_pause.load(Ordering::Acquire)
                                && !ctrl.yield_released.load(Ordering::Acquire)
                                && !ctrl.reset_requested.load(Ordering::Acquire)
                                && job_w.read().unwrap().as_ref().map(|j| j.seq) == Some(job.seq);
                            if can_speculate {
                                let r_next = reserve_quantized_rounds(rounds_cap);
                                if r_next > 0 {
                                    let next_nonce = active
                                        .start_nonce
                                        .wrapping_add(u64::from(active.submitted_rounds));
                                    match p.submit_burst(next_nonce, r_next, true) {
                                        Ok(t_next) => {
                                            in_flight = Some(InFlightBurst {
                                                ticket: t_next,
                                                start_nonce: next_nonce,
                                                submitted_rounds: r_next,
                                                is_dev_fee: job.is_dev_fee,
                                            });
                                        }
                                        Err(e) => {
                                            if max_rounds.is_some() {
                                                total_rounds_w
                                                    .fetch_sub(u64::from(r_next), Ordering::AcqRel);
                                            }
                                            // Keep active accounted so handle_gpu_error refunds it cleanly.
                                            in_flight = Some(active);
                                            return Err(e);
                                        }
                                    }
                                }
                            }

                            let mut res = match p.collect_burst(active.ticket, 64) {
                                Ok(r) => r,
                                Err(e) => {
                                    if max_rounds.is_some() {
                                        total_rounds_w.fetch_sub(
                                            u64::from(active.submitted_rounds),
                                            Ordering::AcqRel,
                                        );
                                    }
                                    return Err(e);
                                }
                            };
                            let elapsed_s = burst_clock.elapsed().as_secs_f64();
                            burst_clock = Instant::now();

                            reconcile_rounds(active.submitted_rounds, res.rounds_executed);
                            nonce = active
                                .start_nonce
                                .wrapping_add(u64::from(res.rounds_executed));
                            let mut total_exec = res.rounds_executed;
                            let mut total_ovf = res.overflow;
                            let mut latched = res.stop_latched;

                            // On hit, overflow, or stop_latch (abort): collect queued Burst N+1
                            // immediately (it already early-exited in microseconds via propagate_prev_stop)
                            // so GPU is completely drained before extract_opening_for_hit or job switch.
                            if latched || !res.hits.is_empty() || total_ovf > 0 {
                                if let Some(queued) = in_flight.take() {
                                    let qres = match p.collect_burst(queued.ticket, 64) {
                                        Ok(r) => r,
                                        Err(e) => {
                                            if max_rounds.is_some() {
                                                total_rounds_w.fetch_sub(
                                                    u64::from(queued.submitted_rounds),
                                                    Ordering::AcqRel,
                                                );
                                            }
                                            return Err(e);
                                        }
                                    };
                                    reconcile_rounds(
                                        queued.submitted_rounds,
                                        qres.rounds_executed,
                                    );
                                    if qres.rounds_executed > 0 {
                                        nonce = queued
                                            .start_nonce
                                            .wrapping_add(u64::from(qres.rounds_executed));
                                        total_exec += qres.rounds_executed;
                                    }
                                    total_ovf += qres.overflow;
                                    latched |= qres.stop_latched;
                                    res.hits.extend(qres.hits);
                                }
                            }
                            Ok((total_exec, res.hits, total_ovf, latched, elapsed_s))
                        } else {
                            // Throttled / desktop / yield_ms path: drain any previous speculative burst
                            // first, then run a single bounded burst so sleep pacing is exact.
                            if let Some(pending) = in_flight.take() {
                                let pres = match p.collect_burst(pending.ticket, 64) {
                                    Ok(r) => r,
                                    Err(e) => {
                                        if max_rounds.is_some() {
                                            total_rounds_w.fetch_sub(
                                                u64::from(pending.submitted_rounds),
                                                Ordering::AcqRel,
                                            );
                                        }
                                        return Err(e);
                                    }
                                };
                                reconcile_rounds(pending.submitted_rounds, pres.rounds_executed);
                                nonce = pending
                                    .start_nonce
                                    .wrapping_add(u64::from(pres.rounds_executed));
                                return Ok((
                                    pres.rounds_executed,
                                    pres.hits,
                                    pres.overflow,
                                    pres.stop_latched,
                                    t0.elapsed().as_secs_f64(),
                                ));
                            }

                            let rounds_this = reserve_quantized_rounds(rounds_cap);
                            if rounds_this == 0 {
                                stop_w.store(true, Ordering::Relaxed);
                                return Ok((0, Vec::new(), 0, false, 0.0));
                            }
                            let ticket = match p.submit_burst(nonce, rounds_this, true) {
                                Ok(t) => t,
                                Err(e) => {
                                    if max_rounds.is_some() {
                                        total_rounds_w
                                            .fetch_sub(u64::from(rounds_this), Ordering::AcqRel);
                                    }
                                    return Err(e);
                                }
                            };
                            let res = match p.collect_burst(ticket, 64) {
                                Ok(r) => r,
                                Err(e) => {
                                    if max_rounds.is_some() {
                                        total_rounds_w
                                            .fetch_sub(u64::from(rounds_this), Ordering::AcqRel);
                                    }
                                    return Err(e);
                                }
                            };
                            let elapsed_s = t0.elapsed().as_secs_f64();
                            reconcile_rounds(rounds_this, res.rounds_executed);
                            nonce = nonce.wrapping_add(u64::from(res.rounds_executed));
                            Ok((
                                res.rounds_executed,
                                res.hits,
                                res.overflow,
                                res.stop_latched,
                                elapsed_s,
                            ))
                        }
                    })();

                    let (executed, hits, ovf, stop_latched, burst_elapsed_s) = match burst_res {
                        Ok(res) => res,
                        Err(e) => {
                            if handle_gpu_error(
                                e,
                                &mut pipe,
                                &mut in_flight,
                                &mut pipe_cfg,
                                &mut active_seq,
                                &mut ramp_origin,
                                &mut ema_wall_tf,
                                &mut ema_burst_tf,
                                &mut ema_tps,
                                &mut backoff,
                                &mut quarantined_this_gpu,
                            ) {
                                break;
                            }
                            continue;
                        }
                    };

                    if stop_latched {
                        need_clear_abort = true;
                    }
                    if executed == 0 && hits.is_empty() && ovf == 0 && should_stop(&stop_w) {
                        break;
                    }

                    store_w
                        .dev_fee_audit()
                        .record_rounds(u64::from(executed), job.is_dev_fee);
                    backoff = Duration::from_secs(2);

                    if ovf > 0 {
                        store_w.update_gpu(dev_idx, |g| g.hits_ring_overflow += u64::from(ovf));
                    }

                    let mut extract_err: Option<anyhow::Error> = None;
                    let mut burst_drops_full = 0u64;
                    let mut burst_drops_disc = 0u64;
                    if !hits.is_empty() {
                        let p = pipe.as_mut().unwrap();
                        for hit in &hits {
                            if should_stop(&stop_w) {
                                break;
                            }
                            store_w.update_gpu(dev_idx, |g| g.hits_found += 1);
                            match p.extract_opening_for_hit(hit) {
                                Ok(openings) => {
                                    match submit_w.try_send(SubmitTask {
                                        device_idx: dev_idx,
                                        job: job.clone(),
                                        pipe_cfg,
                                        openings,
                                    }) {
                                        Ok(()) => {}
                                        Err(mpsc::TrySendError::Full(_)) => {
                                            burst_drops_full += 1;
                                        }
                                        Err(mpsc::TrySendError::Disconnected(_)) => {
                                            burst_drops_disc += 1;
                                        }
                                    }
                                }
                                Err(e) => {
                                    extract_err = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    if burst_drops_full > 0 {
                        store_w.update_gpu(dev_idx, |g| {
                            g.hits_dropped_backpressure += burst_drops_full;
                        });
                        warn!(
                            "[gpu={dev_idx} pci={canonical_pci}] WARNING: verifier channel full ({VERIFY_CHANNEL_CAP}); dropped {burst_drops_full} hit(s) in burst"
                        );
                    }
                    if burst_drops_disc > 0 {
                        store_w.update_gpu(dev_idx, |g| {
                            g.hits_dropped_backpressure += burst_drops_disc;
                        });
                        error!(
                            "[gpu={dev_idx} pci={canonical_pci}] ERROR: proof verifier channel disconnected ({burst_drops_disc} hit(s) dropped)!"
                        );
                    }

                    if let Some(e) = extract_err {
                        if handle_gpu_error(
                            e,
                            &mut pipe,
                            &mut in_flight,
                            &mut pipe_cfg,
                            &mut active_seq,
                            &mut ramp_origin,
                            &mut ema_wall_tf,
                            &mut ema_burst_tf,
                            &mut ema_tps,
                            &mut backoff,
                            &mut quarantined_this_gpu,
                        ) {
                            break;
                        }
                        continue;
                    }

                    let tiles_per_round = ((pipe_cfg.m / pipe_cfg.lottery_h)
                        * (pipe_cfg.n / pipe_cfg.lottery_w))
                        as f64;
                    let ops_per_round =
                        2.0 * (pipe_cfg.m as f64) * (pipe_cfg.n as f64) * (pipe_cfg.k as f64);

                    let round_ms = if executed > 0 {
                        (burst_elapsed_s * 1000.0) / (executed as f64)
                    } else {
                        0.0
                    };
                    if executed > 0 {
                        last_round_ms = round_ms;
                    }
                    let burst_tf = if burst_elapsed_s > 0.0 && executed > 0 {
                        (ops_per_round * executed as f64) / burst_elapsed_s / 1e12
                    } else {
                        0.0
                    };

                    if throttled && executed > 0 {
                        let s = (eff_share / 100.0).max(0.01);
                        let idle_ms = (((burst_elapsed_s * 1000.0) * (1.0 - s) / s)
                            .max(yield_ms as f64))
                        .min(1000.0);
                        let mut slept = 0.0;
                        while slept < idle_ms && !should_stop(&stop_w) {
                            let chunk = (idle_ms - slept).min(20.0);
                            thread::sleep(Duration::from_micros((chunk * 1000.0) as u64));
                            slept += chunk;
                        }
                    } else if yield_ms > 0 && !should_stop(&stop_w) {
                        thread::sleep(Duration::from_millis(yield_ms));
                    }

                    let wall_elapsed_s = if use_double_buffer {
                        burst_elapsed_s
                    } else {
                        t0.elapsed().as_secs_f64()
                    };
                    let wall_tf = if wall_elapsed_s > 0.0 && executed > 0 {
                        (ops_per_round * executed as f64) / wall_elapsed_s / 1e12
                    } else {
                        0.0
                    };
                    let tps = if wall_elapsed_s > 0.0 && executed > 0 {
                        (tiles_per_round * executed as f64) / wall_elapsed_s
                    } else {
                        0.0
                    };

                    if executed > 0 {
                        let smooth_wall = ema_update(ema_wall_tf, wall_tf);
                        let smooth_burst = ema_update(ema_burst_tf, burst_tf);
                        let smooth_tps = ema_update(ema_tps, tps);
                        ema_wall_tf = Some(smooth_wall);
                        ema_burst_tf = Some(smooth_burst);
                        ema_tps = Some(smooth_tps);

                        store_w.update_gpu(dev_idx, |g| {
                            g.rounds_completed += u64::from(executed);
                            g.effective_tflops = smooth_wall;
                            g.burst_tflops = smooth_burst;
                            g.last_active_burst_tflops = smooth_burst;
                            g.gpu_share_pct = eff_share;
                            g.tiles_per_sec = smooth_tps;
                            g.last_round_ms = round_ms;
                            g.last_heartbeat_unix_s = unix_now_s();
                            g.status = "mining".into();
                        });
                    } else {
                        store_w.update_gpu(dev_idx, |g| {
                            g.last_heartbeat_unix_s = unix_now_s();
                        });
                    }
                }

                ctrl.mining_active.store(false, Ordering::Release);
                if !quarantined_this_gpu {
                    // OQ-043: write core offset 0 while the lock and last launches are still in
                    // flight, before draining in-flight bursts and running `release_ops`.
                    clock_guards_w.zero_offset_before_drain(dev_idx);
                    let _ = drain_in_flight(&mut pipe, &mut in_flight, &mut nonce);
                    clear_gpu_abort_slots();
                    pipe.take();
                    store_w.update_gpu(dev_idx, |g| {
                        g.status = "stopped".into();
                        g.zero_instantaneous_rates();
                        g.last_heartbeat_unix_s = unix_now_s();
                    });
                }
            })
            .with_context(|| format!("spawn gpu worker thread {dev_idx}"))?;
        worker_slots.push((dev_idx, exited_w, handle));
    }

    // Wait for all workers cleanly, or bound draining to 5 seconds if a Tier-2 fatal fault
    // occurred (preventing a deadlocked GPU thread from hanging fleet shutdown).
    let mut fatal_drain_started: Option<Instant> = None;
    let mut aborted_all_on_fatal = false;
    loop {
        let all_exited = worker_slots
            .iter()
            .all(|(_, exited, _)| exited.load(Ordering::Acquire));
        if all_exited {
            break;
        }
        if fatal.is_fatal() {
            if !aborted_all_on_fatal {
                aborted_all_on_fatal = true;
                trigger_all_abort_handles(&abort_handles);
            }
            let started = *fatal_drain_started.get_or_insert_with(Instant::now);
            if started.elapsed() >= Duration::from_secs(FATAL_DRAIN_SECS) {
                fatal!(
                    "[fp8-miner] Tier-2 fatal drain timeout ({FATAL_DRAIN_SECS}s) reached; abandoning deadlocked worker thread(s) for clean exit {EX_GPU_FATAL}"
                );
                break;
            }
        }
        let guard = fatal.notify.0.lock().unwrap();
        let _ = fatal
            .notify
            .1
            .wait_timeout(guard, Duration::from_millis(100))
            .unwrap();
    }

    // Join all workers that exited cleanly so healthy GPUs finish tearing down their arenas.
    for (dev_idx, exited, handle) in worker_slots {
        if exited.load(Ordering::Acquire) {
            if handle.join().is_err() {
                error!("[fp8-miner] GPU [{dev_idx}] worker thread panicked during shutdown");
            }
        }
    }

    drop(verify_tx);
    stop.store(true, Ordering::Relaxed);
    if !fatal.is_fatal() {
        for h in verifier_handles {
            let _ = h.join();
        }
        if let Some(h) = submit_handle {
            let _ = h.join();
        }
        if let Some(h) = devfee_handle {
            let _ = h.join();
        }
        if let Some(actor) = stratum_actor {
            actor.join();
        }
        if let Some(h) = ticker_handle {
            let _ = h.join();
        }
        if let Some(h) = poller_handle {
            let _ = h.join();
        }
        let _ = watchdog_handle.join();
        if let Some(h) = metrics_handle {
            let _ = h.join();
        }
    } else {
        // Bound ALL background thread joins to FATAL_DRAIN_SECS so a stuck socket/NVML call
        // can never hang process teardown before `exit(EX_GPU_FATAL)`.
        let bg_deadline = Instant::now() + Duration::from_secs(FATAL_DRAIN_SECS);
        if let Some(h) = devfee_handle {
            join_handle_bounded(h, bg_deadline, "fp8-devfee");
        }
        if let Some(actor) = stratum_actor {
            actor.wake();
            let joiner = thread::Builder::new()
                .name("fp8-stratum-reap".into())
                .spawn(move || actor.join());
            if let Ok(jh) = joiner {
                join_handle_bounded(jh, bg_deadline, "fp8-stratum-io");
            }
        }
        if let Some(h) = ticker_handle {
            join_handle_bounded(h, bg_deadline, "fp8-console-tick");
        }
        if let Some(h) = poller_handle {
            join_handle_bounded(h, bg_deadline, "fp8-gateway-poll");
        }
        join_handle_bounded(watchdog_handle, bg_deadline, "fp8-watchdog");
        if let Some(h) = metrics_handle {
            join_handle_bounded(h, bg_deadline, "fp8-metrics-http");
        }
    }

    let final_snap = store.snapshot();
    let total_rounds: u64 = final_snap.gpus.iter().map(|g| g.rounds_completed).sum();
    info!(
        "Fleet summary: uptime={}s | rounds={} | verified_hits={} | submitted={} | {}={} | rejected={} | dropped={} | ovf={}",
        final_snap.uptime_s,
        total_rounds,
        final_snap.total_hits_verified,
        final_snap.total_hits_submitted,
        if gateway_client.is_some() {
            "queued"
        } else {
            "accepted"
        },
        final_snap.total_hits_accepted,
        final_snap.total_hits_rejected,
        final_snap.total_hits_dropped_backpressure,
        final_snap.total_hits_ring_overflow
    );
    for g in &final_snap.gpus {
        if let Some(med_sm) = g.median_sm_clock_mhz
            && let Some(peak_tmacs) =
                crate::power_metrics::compute_fp8_tensor_peak_tmacs(g.sm_count, med_sm)
        {
            let kernel_tmacs =
                (g.last_active_burst_tflops > 0.0).then_some(g.last_active_burst_tflops * 0.5);
            let kernel_pct = kernel_tmacs.and_then(|k| {
                crate::power_metrics::compute_fp8_peak_pct_tmacs(g.sm_count, med_sm, k)
            });
            let wall_ths = if final_snap.uptime_s > 0 && g.rounds_completed > 0 {
                let macs = (g.m as f64) * (g.n as f64) * (g.k as f64) * (g.rounds_completed as f64);
                Some(macs / (final_snap.uptime_s as f64) / 1e12)
            } else {
                None
            };
            let wall_pct = wall_ths.and_then(|w| {
                crate::power_metrics::compute_fp8_peak_pct_tmacs(g.sm_count, med_sm, w)
            });
            let k_str = match (kernel_tmacs, kernel_pct) {
                (Some(k), Some(p)) => format!("{k:.2} TMAC/s ({p:.2}% peak)"),
                _ => "N/A".into(),
            };
            let w_str = match (wall_ths, wall_pct) {
                (Some(w), Some(p)) => format!("{w:.2} TH/s ({p:.2}% peak)"),
                (Some(w), None) => format!("{w:.2} TH/s"),
                _ => "N/A".into(),
            };
            info!(
                "  gpu={} tensor peak ({} SMs x 1024 MAC/clk @ {:.0} MHz med = {:.2} TMAC/s): kernel {} | full-wall {}",
                g.device_idx, g.sm_count, med_sm, peak_tmacs, k_str, w_str
            );
        }
    }

    if fatal.is_fatal() {
        let reason = fatal
            .take_reason()
            .unwrap_or_else(|| "fatal GPU fault".to_string());
        Ok(MinerExitStatus::GpuFatal(reason))
    } else {
        Ok(MinerExitStatus::Ok)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn oq043_idle_resume_puts_back_the_live_offset_never_the_configured_one() {
        use super::idle_resume_offset;
        // SDC backoff / thermal derate lowered +800 to +650: resume writes +650, not +800.
        assert_eq!(idle_resume_offset(Some(650), Some(800)), Some(650));
        // Never above the configured offset.
        assert_eq!(idle_resume_offset(Some(900), Some(800)), Some(800));
        // Unreadable before zeroing: stay at 0 (fail-safe).
        assert_eq!(idle_resume_offset(None, Some(800)), None);
        // Already 0 live: nothing to write.
        assert_eq!(idle_resume_offset(Some(0), Some(800)), None);
    }

    #[test]
    fn efficiency_preset_uses_efficiency_swizzle_on_rtx5090() {
        let sku = fp8_protocol::sku::SkuProfile::from_toml_str(include_str!(
            "../../../configs/rtx5090.toml"
        ))
        .unwrap();
        let mib = 1024 * 1024;
        assert_eq!(
            super::mine_shape_and_swizzle(true, 170, 96 * mib, &sku),
            (3840, 13056, 4096, 6)
        );
        assert_eq!(
            super::mine_shape_and_swizzle(false, 170, 96 * mib, &sku),
            (4096, 10880, 5120, 5)
        );
    }

    /// M3 (2026-12-01): every preset on the RTX 5090 mines the L2-resident shape (the measured
    /// Balanced / Max / Efficiency points); other SKUs keep their config default for Balanced /
    /// Max. The L2-resident shape is Tier-S, so autotune's 810 floor can apply; the old default
    /// streams B from VRAM and is not.
    #[test]
    fn rtx5090_mines_the_l2_resident_shape_with_every_preset() {
        use fp8_protocol::sku::{L2ResidencyTier, SkuProfile};
        let mib = 1024 * 1024;
        assert!(super::l2_shape_for_every_preset(170, 96 * mib));
        for (sms, l2) in [(84, 64), (70, 48), (48, 48), (36, 32)] {
            assert!(
                !super::l2_shape_for_every_preset(sms, l2 * mib),
                "{sms} SMs"
            );
        }
        let tier = |m, n, k| SkuProfile::classify_l2_residency(m, n, k, 96 * mib);
        assert_eq!(tier(3840, 13056, 4096), L2ResidencyTier::TierS);
        assert_ne!(tier(4096, 10880, 5120), L2ResidencyTier::TierS);
    }

    /// Option 1 (s11): the memory-810 shape per measured card; untested cards keep the default.
    #[test]
    fn low_mem_shape_table_is_per_card_wave_exact_and_l2_resident() {
        use super::{MineShape, low_mem_shape_for_device};
        use fp8_protocol::sku::{L2ResidencyTier, SkuProfile};
        let mib = 1024 * 1024;
        let cases = [
            (170, 96, Some(MineShape::new(3840, 13056, 4096, 6))),
            (70, 48, Some(MineShape::new(2048, 8960, 3072, 10))),
            (36, 32, Some(MineShape::new(1536, 8448, 2304, 6))),
            (84, 64, None), // RTX 5080: never measured
            (48, 48, None), // RTX 5070: never measured
            (30, 32, None), // RTX 5060 (non-Ti): never measured
        ];
        for (sms, l2, want) in cases {
            let got = low_mem_shape_for_device(sms, l2 * mib);
            assert_eq!(got, want, "{sms} SMs / {l2} MiB");
            let Some(s) = got else { continue };
            let tiles = (s.m / 256) * (s.n / 128);
            assert_eq!(s.m % 256, 0);
            assert_eq!(s.n % 128, 0);
            assert_eq!(tiles % sms, 0, "{s} not wave-exact on {sms} SMs");
            assert!(s.k >= 1024 && s.k % 128 == 0, "{s}");
            assert_eq!(
                (s.m % 16, s.n % 32, s.m % 4, s.n % 128),
                (0, 0, 0, 0),
                "16x32 / 4x128 tiles"
            );
            assert_eq!(
                tiles_n_mod(s.n, s.swz),
                0,
                "{s}: swizzle must divide tiles_n"
            );
            let (m, n, k) = (s.m as usize, s.n as usize, s.k as usize);
            assert_eq!(
                SkuProfile::classify_l2_residency(m, n, k, l2 * mib),
                L2ResidencyTier::TierS,
                "{s}"
            );
            assert!(
                k * (n + 2 * m) * 100 <= 85 * l2 * mib,
                "{s}: B + 2A above 85 % of L2"
            );
        }
        // The RTX 5090 row equals its every-preset shape, so it never switches.
        assert_eq!(
            super::mine_shape_and_swizzle(
                true,
                170,
                96 * mib,
                &SkuProfile::from_toml_str(EMBED_RTX5090_TOML).unwrap()
            ),
            (3840, 13056, 4096, 6)
        );
    }

    fn tiles_n_mod(n: i32, swz: i32) -> i32 {
        (n / 128) % swz
    }

    #[test]
    fn mem_shape_switch_follows_the_sampled_memory_clock_with_hysteresis() {
        use super::{MemShapeSwitch, MineShape, mem_clock_is_low};
        assert_eq!(mem_clock_is_low(Some(810)), Some(true));
        assert_eq!(mem_clock_is_low(Some(405)), Some(true));
        assert_eq!(mem_clock_is_low(Some(2_000)), Some(true));
        assert_eq!(mem_clock_is_low(Some(2_200)), None);
        assert_eq!(mem_clock_is_low(Some(7_001)), Some(false));
        assert_eq!(mem_clock_is_low(Some(13_801)), Some(false));
        assert_eq!(mem_clock_is_low(None), None);

        let base = MineShape::new(2560, 5376, 5120, 7);
        let low = MineShape::new(2048, 8960, 3072, 10);
        let t0 = Instant::now();
        assert!(MemShapeSwitch::new(base, None, false, t0).is_none());
        assert!(MemShapeSwitch::new(base, Some(base), true, t0).is_none());
        // A memory lock configured at startup starts on the low shape.
        assert_eq!(
            MemShapeSwitch::new(base, Some(low), true, t0)
                .unwrap()
                .current(),
            low
        );

        let mut sw = MemShapeSwitch::new(base, Some(low), false, t0).unwrap();
        let at = |s: u64| t0 + Duration::from_secs(s);
        // Idle samples (P8 405 MHz while not mining) never switch.
        for s in (0..300).step_by(15) {
            assert_eq!(sw.observe(Some(405), false, at(s)), None);
        }
        // One low sample is not enough; samples closer than POLL are ignored.
        assert_eq!(sw.observe(Some(810), true, at(300)), None);
        assert_eq!(sw.observe(Some(810), true, at(305)), None);
        assert_eq!(sw.observe(Some(810), true, at(315)), Some(low));
        assert_eq!(sw.current(), low);
        // Back to full memory: needs two samples AND the settle time since the last switch.
        assert_eq!(sw.observe(Some(14_001), true, at(330)), None);
        assert_eq!(
            sw.observe(Some(14_001), true, at(345)),
            None,
            "within SETTLE"
        );
        assert_eq!(sw.observe(Some(14_001), true, at(375)), Some(base));
        // A sample in between (or unknown) resets the streak.
        assert_eq!(sw.observe(Some(810), true, at(450)), None);
        assert_eq!(sw.observe(Some(2_200), true, at(465)), None);
        assert_eq!(sw.observe(Some(810), true, at(480)), None);
        assert_eq!(sw.observe(Some(810), true, at(495)), Some(low));
        // Stopping mining resets the streak too.
        assert_eq!(sw.observe(Some(7_001), true, at(600)), None);
        assert_eq!(sw.observe(Some(7_001), false, at(615)), None);
        assert_eq!(sw.observe(Some(7_001), true, at(630)), None);
        assert_eq!(sw.observe(Some(7_001), true, at(645)), Some(base));
    }

    use super::*;

    /// Q8: a gateway or pool stale-job rejection counts as `stale_jobs`, not `hits_rejected`;
    /// real rejections and locally refused frames stay rejected.
    #[test]
    fn stale_job_rejections_are_counted_as_stale_not_rejected() {
        let gw_stale: Result<bool> = Err(anyhow::anyhow!(
            "submitPlainProof error -32000: stale job (None)"
        ));
        let gw_bad: Result<bool> = Err(anyhow::anyhow!(
            "submitPlainProof error -32602: Invalid params (None)"
        ));
        assert_eq!(tally_gateway_submit(&Ok(true)), ShareTally::Accepted);
        assert_eq!(tally_gateway_submit(&Ok(false)), ShareTally::Rejected);
        assert_eq!(tally_gateway_submit(&gw_stale), ShareTally::Stale);
        assert_eq!(tally_gateway_submit(&gw_bad), ShareTally::Rejected);
        let gw_full: Result<bool> = Err(anyhow::anyhow!(
            "submitPlainProof error -32000: proof submission queue full (None)"
        ));
        assert_eq!(tally_gateway_submit(&gw_full), ShareTally::Backpressure);

        assert_eq!(tally_pool_share(true, None), ShareTally::Accepted);
        assert_eq!(
            tally_pool_share(false, Some("{\"code\":21,\"message\":\"Stale job\"}")),
            ShareTally::Stale
        );
        assert_eq!(
            tally_pool_share(false, Some("low difficulty share")),
            ShareTally::Rejected
        );
        assert_eq!(tally_pool_share(false, None), ShareTally::Rejected);
        let local = format!("{} stale proof frame", fp8_net_stratum::LOCAL_REJECT_TAG);
        assert_eq!(tally_pool_share(false, Some(&local)), ShareTally::Rejected);

        let mut g = GpuTelemetrySnapshot::default();
        for t in [
            ShareTally::Accepted,
            ShareTally::Stale,
            ShareTally::Rejected,
            ShareTally::Stale,
        ] {
            count_submitted_share(&mut g, t);
        }
        assert_eq!(
            (
                g.hits_submitted,
                g.hits_accepted,
                g.hits_rejected,
                g.stale_jobs
            ),
            (4, 1, 1, 2)
        );
    }

    fn fake_dev(name: &str, sm_count: i32, vram_gib: usize, l2_mib: usize) -> DeviceInfo {
        DeviceInfo {
            name: name.to_string(),
            pci_bus_id: "0000:01:00.0".to_string(),
            cc_major: 12,
            cc_minor: 0,
            sm_count,
            total_vram_bytes: vram_gib * 1024 * 1024 * 1024,
            l2_cache_bytes: l2_mib * 1024 * 1024,
            max_smem_per_block: 101_376,
        }
    }

    #[test]
    fn resolve_sku_dispatches_on_l2_cache_not_vram() {
        let rtx5090 = fake_dev("NVIDIA GeForce RTX 5090", 170, 32, 96);
        let sku_5090 = resolve_sku_for_device(&rtx5090, None).unwrap();
        assert_eq!(sku_5090.name, "rtx5090");
        assert_eq!(sku_5090.l2_cache_mb, 96);
        assert_eq!(sku_5090.swizzle_group, 5);

        let rtx5080 = fake_dev("NVIDIA GeForce RTX 5080", 84, 16, 64);
        let sku_5080 = resolve_sku_for_device(&rtx5080, None).unwrap();
        assert_eq!(sku_5080.name, "rtx5080");
        assert_eq!(sku_5080.l2_cache_mb, 64);
        assert_eq!(sku_5080.swizzle_group, 7);

        let rtx5070ti = fake_dev("NVIDIA GeForce RTX 5070 Ti", 70, 16, 48);
        let sku_5070ti = resolve_sku_for_device(&rtx5070ti, None).unwrap();
        assert_eq!(sku_5070ti.name, "rtx5070ti");
        assert_eq!(sku_5070ti.l2_cache_mb, 48);
        assert_eq!(sku_5070ti.swizzle_group, 7);

        let rtx5070 = fake_dev("NVIDIA GeForce RTX 5070", 48, 12, 48);
        let sku_5070 = resolve_sku_for_device(&rtx5070, None).unwrap();
        assert_eq!(sku_5070.name, "rtx5070");
        assert_eq!(sku_5070.l2_cache_mb, 48);
        assert_eq!(sku_5070.swizzle_group, 6);
        assert_eq!(
            (sku_5070.default_m, sku_5070.default_n, sku_5070.default_k),
            (2048, 5376, 5120)
        );

        // RTX 5060 Ti 16 GB has 16 GiB VRAM but 32 MiB L2 -> rtx5060ti_16gb (not 5070 Ti).
        let rtx5060ti_16 = fake_dev("NVIDIA GeForce RTX 5060 Ti", 36, 16, 32);
        let sku_5060_16 = resolve_sku_for_device(&rtx5060ti_16, None).unwrap();
        assert_eq!(sku_5060_16.name, "rtx5060ti_16gb");
        assert_eq!(sku_5060_16.l2_cache_mb, 32);
        assert_eq!(sku_5060_16.vram_budget_mb, 12288);

        let rtx5060ti_8 = fake_dev("NVIDIA GeForce RTX 5060 Ti", 36, 8, 32);
        let sku_5060_8 = resolve_sku_for_device(&rtx5060ti_8, None).unwrap();
        assert_eq!(sku_5060_8.name, "rtx5060ti_8gb");
        assert_eq!(sku_5060_8.l2_cache_mb, 32);
        assert_eq!(sku_5060_8.vram_budget_mb, 6144);
    }

    #[test]
    fn proof_size_guard_selects_k_per_session_encoding() {
        use fp8_net_stratum::ResolvedProofEncoding::{Gzip, Plain, Zstd};
        // Default tile: untouched on every encoding.
        for enc in [Plain, Gzip, Zstd] {
            assert_eq!(
                select_pipeline_k_for_encoding(enc, 16, 32, 5120),
                Some(5120)
            );
            assert_eq!(
                select_pipeline_k_for_encoding(enc, 16, 32, 4608),
                Some(4608)
            );
        }
        // The bug: 4x128 fallback at K=5120 on a plain pool. K drops to 4608; compressed keeps 5120.
        assert_eq!(
            select_pipeline_k_for_encoding(Plain, 4, 128, 5120),
            Some(4608)
        );
        assert_eq!(
            select_pipeline_k_for_encoding(Zstd, 4, 128, 5120),
            Some(5120)
        );
        assert_eq!(
            select_pipeline_k_for_encoding(Gzip, 4, 128, 5120),
            Some(5120)
        );
        // Efficiency geometry (K=4608) already fits plain as 4x128.
        assert_eq!(
            select_pipeline_k_for_encoding(Plain, 4, 128, 4608),
            Some(4608)
        );
        // Every chosen K is legal for the pipeline (>= 1024, multiple of 128) and Protocol v4.
        let policy = fp8_protocol::policy::ProtocolPolicy::v4_b200_default();
        for k in [5120, 6144, 8192] {
            let got = select_pipeline_k_for_encoding(Plain, 4, 128, k).unwrap();
            assert!(got >= 1024 && got % 128 == 0);
            assert!(
                policy
                    .validate_dense_geometry(4096, 10880, got as usize)
                    .is_ok()
            );
        }
        assert_eq!(select_pipeline_k_for_encoding(Plain, 4, 128, -1), None);
    }

    #[test]
    fn tile_rejection_classifier_matches_layout_errors_and_ignores_transient_rejects() {
        assert!(is_tile_rejection_reason(Some("invalid tile layout 16x32")));
        assert!(is_tile_rejection_reason(Some("unsupported lottery shape")));
        assert!(is_tile_rejection_reason(Some("proof verification failed")));
        assert!(is_tile_rejection_reason(Some("Invalid matrix dimension")));

        assert!(!is_tile_rejection_reason(None));
        assert!(!is_tile_rejection_reason(Some("")));
        assert!(!is_tile_rejection_reason(Some("stale share")));
        assert!(!is_tile_rejection_reason(Some("Job not found")));
        assert!(!is_tile_rejection_reason(Some("low diff share rejected")));
        assert!(!is_tile_rejection_reason(Some("share submission timeout")));
        assert!(!is_tile_rejection_reason(Some("duplicate share")));
        // A local over-cap refusal mentions "proof" but must never trigger the tile fallback.
        assert!(!is_tile_rejection_reason(Some(
            "[local] proof frame 1149400 B exceeds the plain cap of 1048576 B"
        )));
    }

    /// QW1: pins which presets get the 2-deep zero-bubble burst queue in live `mine`, with
    /// `--yield-on-load` off (today: auto -> balanced with the display on or unknown sleeps
    /// `yield_ms = 1` every burst and runs one burst at a time) and on (the queue stays unless the
    /// watchdog reports other GPU load). Steady state after the soft-start ramp, no auto-yield cap.
    #[test]
    fn use_double_buffer_per_preset_with_and_without_yield_on_load() {
        use crate::config::MinerPreset::{Auto, Balanced, Desktop, Efficiency, Max};
        use crate::config::resolve_preset_defaults;
        // (preset, GPU 0 display, effective preset, yield_ms,
        //  2-deep queue: option off, option on + GPU free, option on + other GPU load)
        let cases = [
            (Auto, Some(true), Balanced, 1, false, true, false),
            (Auto, None, Balanced, 1, false, true, false),
            (Auto, Some(false), Max, 0, true, true, true),
            (Balanced, Some(false), Balanced, 1, false, true, false),
            (Max, Some(true), Max, 0, true, true, true),
            (Efficiency, None, Efficiency, 0, true, true, true),
            // Desktop: gpu_share 75 throttles, so one burst at a time either way.
            (Desktop, Some(true), Desktop, 2, false, false, false),
        ];
        for (preset, display, effective, yield_ms, off, on_free, on_loaded) in cases {
            let d = resolve_preset_defaults(preset, display);
            assert_eq!(
                (d.effective_preset, d.yield_ms),
                (effective, yield_ms),
                "{preset:?}"
            );
            let throttled = compute_effective_share(d.gpu_share, 3, 1.0e6) < 99.5;
            let queue = |on: bool, load: bool| {
                use_double_buffer_for(throttled, effective_yield_ms(d.yield_ms, on, load), 0)
            };
            assert_eq!(
                (queue(false, false), queue(false, true)),
                (off, off),
                "{preset:?} off"
            );
            assert_eq!(queue(true, false), on_free, "{preset:?} on, GPU free");
            assert_eq!(
                queue(true, true),
                on_loaded,
                "{preset:?} on, other GPU load"
            );
        }
        // A desktop burst cap (auto-yield) still forces one burst at a time.
        assert!(!use_double_buffer_for(
            false,
            effective_yield_ms(1, true, false),
            4
        ));
        assert_eq!(effective_yield_ms(3, false, false), 3);
        assert_eq!(effective_yield_ms(3, true, true), 3);
        assert_eq!(effective_yield_ms(3, true, false), 0);
    }

    #[test]
    fn compute_rounds_cap_honors_desktop_burst_cap_and_throttle_cap() {
        // Headless uncapped: full batch_rounds.
        assert_eq!(compute_rounds_cap(16, false, 0, 1.5), 16);
        // Idle desktop frame-aware pacing (burst_cap_ms=4, 1.5 ms/round -> floor(4/1.5)=2 rounds).
        assert_eq!(compute_rounds_cap(16, false, 4, 1.5), 2);
        // Throttled without explicit burst_cap_ms -> <= 8 ms (floor(8/1.5)=5).
        assert_eq!(compute_rounds_cap(16, true, 0, 1.5), 5);
        // Throttled with 4 ms desktop burst cap -> min(8, 4) = 4 ms -> 2 rounds.
        assert_eq!(compute_rounds_cap(16, true, 4, 1.5), 2);
        // Unknown last_round_ms while capped -> 1 round probe.
        assert_eq!(compute_rounds_cap(16, false, 4, 0.0), 1);
    }

    #[test]
    fn soft_start_ramp_applies_at_100_percent_and_respects_gates() {
        assert!((compute_effective_share(100, 3, 0.0) - 25.0).abs() < 1e-6);
        assert!((compute_effective_share(100, 3, 1.5) - 62.5).abs() < 1e-6);
        assert!((compute_effective_share(100, 3, 3.0) - 100.0).abs() < 1e-6);
        assert!((compute_effective_share(100, 3, 10.0) - 100.0).abs() < 1e-6);
        assert!((compute_effective_share(100, 0, 0.0) - 100.0).abs() < 1e-6);
        assert!((compute_effective_share(20, 3, 0.0) - 20.0).abs() < 1e-6);
        assert!((compute_effective_share(25, 3, 0.0) - 25.0).abs() < 1e-6);
    }

    #[test]
    fn seed_gpu_nonce_encodes_device_id_and_varies_across_calls() {
        let a = seed_gpu_nonce(0).unwrap();
        let b = seed_gpu_nonce(0).unwrap();
        let c = seed_gpu_nonce(3).unwrap();
        assert_eq!(a >> 56, 0);
        assert_eq!(c >> 56, 3);
        assert_ne!(a, b);
    }

    #[test]
    fn try_reserve_rounds_never_overshoots_under_multi_thread_contention() {
        let counter = Arc::new(AtomicU64::new(0));
        let executed_total = Arc::new(AtomicU64::new(0));
        let limit = 1_000u64;

        let mut handles = Vec::new();
        for tid in 0..8u32 {
            let c = Arc::clone(&counter);
            let ex = Arc::clone(&executed_total);
            handles.push(thread::spawn(move || {
                let mut iter = 0u32;
                loop {
                    let want = ((tid + iter) % 16) + 1;
                    let reserved = try_reserve_rounds(&c, limit, want);
                    if reserved == 0 {
                        break;
                    }
                    // Simulate occasional stop_on_hit early exit with exact refund.
                    let actual = if reserved > 2 && iter % 5 == 0 {
                        1
                    } else {
                        reserved
                    };
                    if actual < reserved {
                        c.fetch_sub(u64::from(reserved - actual), Ordering::AcqRel);
                    }
                    ex.fetch_add(u64::from(actual), Ordering::Relaxed);
                    iter += 1;
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::Acquire), limit);
        assert_eq!(executed_total.load(Ordering::Acquire), limit);
    }

    #[test]
    fn false_stale_drop_keeps_vardiff_shares_and_drops_clean_jobs_or_new_block() {
        let mut job_a = build_sim_job(0x1e020000);
        job_a.upstream = ActiveUpstreamJob::Gateway(GatewayMiningJob {
            incomplete_header_bytes: String::new(),
            target: serde_json::Number::from(1u64),
            cert_version: 4,
            ancestor_headers: Vec::new(),
        });
        job_a.seq = 1;
        job_a.job_epoch = 1;

        // VarDiff bump: seq incremented, clean_jobs == false, prev_block unchanged -> NOT stale.
        let mut vardiff_job = job_a.clone();
        vardiff_job.seq = 2;
        vardiff_job.nbits = 0x1d00ffff;
        assert!(!is_share_stale(&job_a, Some(&vardiff_job)));

        // clean_jobs == true -> job_epoch incremented -> STALE.
        let mut clean_job = vardiff_job.clone();
        clean_job.seq = 3;
        clean_job.job_epoch = 2;
        assert!(is_share_stale(&job_a, Some(&clean_job)));

        // New block prev_block changed -> STALE even if epoch weren't bumped.
        let mut new_block = vardiff_job.clone();
        new_block.proposed_header.prev_block[0] ^= 0xFF;
        assert!(is_share_stale(&job_a, Some(&new_block)));

        // Gateway pool mode: a new pool job on the same block has a new header (fresh
        // extranonce2 -> merkle root); the gateway refuses the old header, so it is STALE.
        let mut same_block_new_job = vardiff_job.clone();
        same_block_new_job.seq = 4;
        same_block_new_job.proposed_header.merkle_root[0] ^= 0xFF;
        assert!(is_share_stale(&job_a, Some(&same_block_new_job)));
    }

    #[test]
    fn vram_fallback_ladder_steps_down_monotonically() {
        let mut cur = (4096, 16384, 4096);
        let mut steps = vec![cur];
        while let Some(next) = next_vram_fallback_shape(cur.0, cur.1, cur.2, 16, 32) {
            steps.push(next);
            cur = next;
        }
        assert_eq!(
            steps,
            vec![
                (4096, 16384, 4096),
                (4096, 12288, 4096),
                (4096, 8192, 4096),
                (2048, 8192, 4096),
                (2048, 8192, 2048),
                (1024, 4096, 2048),
                (1024, 1024, 1024),
            ]
        );
    }

    #[test]
    fn ema_and_tier1_backoff_behave_as_specified() {
        let s1 = ema_update(None, 300.0);
        assert!((s1 - 300.0).abs() < 1e-9);
        // Single-burst 50% jitter drops smoothed telemetry by only 7.5% (alpha=0.15).
        let s2 = ema_update(Some(s1), 150.0);
        assert!((s2 - 277.5).abs() < 1e-9);

        assert_eq!(
            tier1_next_backoff(Duration::from_secs(2)),
            Duration::from_secs(4)
        );
        assert_eq!(
            tier1_next_backoff(Duration::from_secs(4)),
            Duration::from_secs(8)
        );
        assert_eq!(
            tier1_next_backoff(Duration::from_secs(8)),
            Duration::from_secs(30)
        );
        assert_eq!(
            tier1_next_backoff(Duration::from_secs(30)),
            Duration::from_secs(30)
        );
    }

    #[test]
    fn m3_user_share_not_marked_stale_during_dev_fee_window() {
        let mut user_job = build_sim_job(0x1e020000);
        user_job.upstream = ActiveUpstreamJob::Gateway(GatewayMiningJob {
            incomplete_header_bytes: String::new(),
            target: serde_json::Number::from(1u64),
            cert_version: 4,
            ancestor_headers: Vec::new(),
        });
        user_job.seq = 10;
        user_job.job_epoch = 4;
        user_job.is_dev_fee = false;

        let mut dev_job = user_job.clone();
        dev_job.seq = 11;
        dev_job.job_epoch = 99;
        dev_job.proposed_header.prev_block[0] ^= 0xAA;
        dev_job.is_dev_fee = true;

        // Switching the shared GPU slot to a dev-fee job must NOT drop in-flight user shares,
        // and returning to a user job must NOT falsely mark a dev-fee share stale.
        assert!(!is_share_stale(&user_job, Some(&dev_job)));
        assert!(!is_share_stale(&dev_job, Some(&user_job)));
    }

    #[test]
    fn r8_fault_tracker_quarantines_single_gpu_and_escalates_bus_burst_or_threshold() {
        let t0 = Instant::now();

        // 1. Single-GPU exit-fatal policy escalates immediately.
        let mut single = FleetFaultTracker::new(1, GpuFaultPolicy::ExitFatal, 1);
        assert!(matches!(
            single.record_gpu_fault(0, false, "cuda 700", t0),
            FaultDecision::EscalateFatal { .. }
        ));

        // 2. 4-GPU isolate policy (min_healthy = 2): 1st fault quarantines cleanly.
        let mut rig4 = FleetFaultTracker::new(4, GpuFaultPolicy::Isolate, 2);
        assert_eq!(
            rig4.record_gpu_fault(2, false, "cuda 719", t0),
            FaultDecision::Quarantine {
                remaining_healthy: 3
            }
        );

        // 3. 2nd GPU faulting > 60s later still quarantines (2 >= min_healthy 2).
        let t_later = t0 + Duration::from_secs(65);
        assert_eq!(
            rig4.record_gpu_fault(3, false, "cuda 700", t_later),
            FaultDecision::Quarantine {
                remaining_healthy: 2
            }
        );

        // 4. 3rd GPU faulting drops healthy count below min_healthy=2 -> EscalateFatal!
        let t_later2 = t_later + Duration::from_secs(65);
        assert!(matches!(
            rig4.record_gpu_fault(1, false, "sdc fault", t_later2),
            FaultDecision::EscalateFatal { .. }
        ));

        // 5. >= 2 GPUs faulting within 60s -> EscalateFatal (bus/PSU-wide burst)!
        let mut burst = FleetFaultTracker::new(8, GpuFaultPolicy::Isolate, 4);
        assert_eq!(
            burst.record_gpu_fault(0, false, "cuda 700", t0),
            FaultDecision::Quarantine {
                remaining_healthy: 7
            }
        );
        assert!(matches!(
            burst.record_gpu_fault(1, false, "cuda 700", t0 + Duration::from_secs(12)),
            FaultDecision::EscalateFatal { .. }
        ));

        // 6. Bus-wide fault (code == 46) always escalates even on 8-GPU isolate rig!
        let mut bus = FleetFaultTracker::new(8, GpuFaultPolicy::Isolate, 4);
        assert!(matches!(
            bus.record_gpu_fault(0, true, "cuda 46", t0),
            FaultDecision::EscalateFatal { .. }
        ));
    }

    #[test]
    fn r8_rebuild_semaphore_and_canary_phase_stagger_bound_multi_gpu_spikes() {
        let stop = AtomicBool::new(false);
        let sem4 = Arc::new(RebuildSemaphore::for_gpu_count(4));
        let active = Arc::new(AtomicU32::new(0));
        let peak = Arc::new(AtomicU32::new(0));

        let mut threads = Vec::new();
        for _ in 0..6 {
            let s = Arc::clone(&sem4);
            let a = Arc::clone(&active);
            let p = Arc::clone(&peak);
            threads.push(thread::spawn(move || {
                let stop_local = AtomicBool::new(false);
                let _permit = s.acquire(&stop_local).unwrap();
                let cur = a.fetch_add(1, Ordering::AcqRel) + 1;
                p.fetch_max(cur, Ordering::AcqRel);
                thread::sleep(Duration::from_millis(20));
                a.fetch_sub(1, Ordering::AcqRel);
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        assert!(
            peak.load(Ordering::Acquire) <= 2,
            "4-GPU rig must cap concurrent B rebuilds to <= 2"
        );
        let _ = stop;

        // 8-GPU 20-min (1200s) canary phases: 0, 150, 300, ..., 1050s.
        let phases: Vec<u64> = (0..8)
            .map(|i| canary_phase_offset_secs(i, 8, 1200))
            .collect();
        assert_eq!(phases, vec![0, 150, 300, 450, 600, 750, 900, 1050]);
    }

    #[test]
    fn w3_c35_quantize_chunk_pow2_bounds_graph_cache_keys() {
        assert_eq!(quantize_chunk_pow2(0, 64), 0);
        assert_eq!(quantize_chunk_pow2(1, 64), 1);
        assert_eq!(quantize_chunk_pow2(2, 64), 2);
        assert_eq!(quantize_chunk_pow2(3, 64), 2);
        assert_eq!(quantize_chunk_pow2(5, 64), 4);
        assert_eq!(quantize_chunk_pow2(12, 64), 8);
        assert_eq!(quantize_chunk_pow2(16, 64), 16);
        assert_eq!(quantize_chunk_pow2(32, 64), 32);
        assert_eq!(quantize_chunk_pow2(63, 64), 32);
        assert_eq!(quantize_chunk_pow2(64, 64), 64);
        assert_eq!(quantize_chunk_pow2(128, 64), 64);
        assert_eq!(quantize_chunk_pow2(64, 32), 32);
    }

    /// Records every offset an autotune path writes through NVML.
    struct RecordingActuator {
        offset_mhz: i32,
        writes: Vec<i32>,
    }

    impl crate::canary::VfClockActuator for RecordingActuator {
        fn get_core_offset_mhz(&mut self) -> std::result::Result<i32, String> {
            Ok(self.offset_mhz)
        }
        fn set_core_offset_mhz(&mut self, offset_mhz: i32) -> std::result::Result<(), String> {
            self.offset_mhz = offset_mhz;
            self.writes.push(offset_mhz);
            Ok(())
        }
        fn set_gpu_locked_clock_mhz(&mut self, _mhz: u32) -> std::result::Result<(), String> {
            Ok(())
        }
        fn settle(&mut self, _dur: Duration) {}
    }

    fn golden_fault() -> SdcFaultContext {
        SdcFaultContext {
            layer: SdcTriggerLayer::Golden,
            detail: "synthetic".into(),
            fault_smid: None,
            fault_sm_mask: None,
        }
    }

    /// H1: a pre-R2 saved profile at +360 MHz with a calibration temperature, run with
    /// autotune, never leads to an NVML offset write above +210 MHz: not at startup, not on any
    /// thermal derate step up or down, not on an SDC backoff step.
    #[test]
    fn old_profile_at_360_never_writes_above_210_on_thermal_or_sdc_steps() {
        let cap = crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ;
        let mut raw = HashMap::new();
        raw.insert(
            0,
            PerGpuOverride {
                core_offset_mhz: Some(360),
                calibrated_temp_c: Some(55.0),
                ..Default::default()
            },
        );
        let (eff, notes) = crate::config::effective_mine_overrides(&raw, true);
        assert_eq!(eff[&0].core_offset_mhz, Some(cap));
        assert_eq!(notes.len(), 1, "{notes:?}");

        // Thermal derater: warm up to 110 C and cool back down in 0.5 C ticks.
        let mut derater = thermal_vf_derater_for(eff.get(&0), true, 0).expect("derater");
        let mut thermal_writes = Vec::new();
        let ramp = (80..=220).chain((80..=220).rev());
        for half_c in ramp {
            if let Some(target) = derater.update(f64::from(half_c) * 0.5) {
                thermal_writes.push(target);
            }
        }
        assert!(!thermal_writes.is_empty());
        assert!(
            thermal_writes.iter().all(|&t| t <= cap),
            "{thermal_writes:?}"
        );
        assert_eq!(thermal_writes.last(), Some(&cap));

        // SDC backoff: NVML still holds +360 (external tool), so the first step must land at
        // or below the cap, and every later step below that.
        let mut act = RecordingActuator {
            offset_mhz: 360,
            writes: Vec::new(),
        };
        let mut ctl =
            VfBackoffController::new("0000:01:00.0", 0, eff[&0].core_offset_mhz, None, false)
                .with_autotune(true);
        for _ in 0..3 {
            let out = ctl.handle_recoverable_sdc(
                &golden_fault(),
                Some(&mut act),
                || Ok(()),
                Instant::now(),
            );
            assert!(
                matches!(out, VfBackoffOutcome::RecoveredProbation { .. }),
                "{out:?}"
            );
        }
        assert_eq!(act.writes, vec![cap, cap - 15, cap - 30]);
    }

    /// Tune policy: without autotune the offset is passed through and no derater exists.
    #[test]
    fn autotune_off_keeps_the_configured_offset_and_has_no_thermal_derater() {
        let mut raw = HashMap::new();
        raw.insert(
            0,
            PerGpuOverride {
                core_offset_mhz: Some(360),
                calibrated_temp_c: Some(55.0),
                ..Default::default()
            },
        );
        let (eff, notes) = crate::config::effective_mine_overrides(&raw, false);
        assert_eq!(eff[&0].core_offset_mhz, Some(360));
        assert!(notes.is_empty());
        assert!(thermal_vf_derater_for(eff.get(&0), false, 0).is_none());
    }

    /// H1: after an SDC backoff step the thermal derater must not raise the offset back above
    /// the backed-off value when the card cools.
    #[test]
    fn thermal_derater_stays_at_or_below_the_sdc_backed_off_offset() {
        let mut d =
            ThermalVfDerater::new(210, 55.0, 0, crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(d.update(65.0), Some(195));
        // SDC backoff stepped the live offset 195 -> 180.
        d.rebase(180);
        let mut writes = Vec::new();
        for half_c in (80..=180).rev().chain(80..=180) {
            if let Some(t) = d.update(f64::from(half_c) * 0.5) {
                writes.push(t);
            }
        }
        assert!(!writes.is_empty());
        assert!(writes.iter().all(|&t| t <= 180), "{writes:?}");
        // A later, higher value never raises the ceiling again.
        d.rebase(210);
        assert_eq!(d.ceiling_offset_mhz, 180);
    }

    /// H3: the proof-size guard must not undo a VRAM-pressure step-down. A card that only fits
    /// 1024x1024x1024 has to reach it through the ladder and stay there, on a session whose
    /// encoding would otherwise allow the configured K=5120.
    #[test]
    fn proof_size_guard_never_raises_k_above_the_vram_fallback_ceiling() {
        let (h, w) = (16usize, 32usize);
        let enc = ResolvedProofEncoding::Zstd;
        let fits_vram = |m: i32, n: i32, k: i32| (m, n, k) == (1024, 1024, 1024);
        let (mut m, mut n, mut k) = (1536, 3840, 5120);
        let ceiling = PipelineKCeiling::new(k);
        let mut built = None;
        for _iteration in 0..32 {
            // Top of the worker loop: proof-size guard.
            if let Some(want) = ceiling.session_k(enc, h, w)
                && want != k
            {
                k = want;
                continue;
            }
            // GpuPipeline::new, then the VRAM ladder on OOM.
            if fits_vram(m, n, k) {
                built = Some((m, n, k));
                break;
            }
            let (nm, nn, nk) =
                next_vram_fallback_shape(m, n, k, h as i32, w as i32).expect("ladder step");
            (m, n, k) = (nm, nn, nk);
            ceiling.on_vram_fallback(nk);
        }
        assert_eq!(built, Some((1024, 1024, 1024)));
        assert_eq!(ceiling.get(), 1024);
        // Later sessions keep the VRAM ceiling, whatever the encoding allows.
        assert_eq!(
            ceiling.session_k(ResolvedProofEncoding::Plain, h, w),
            Some(1024)
        );
    }

    /// The guard still lowers K for a session and restores the configured K after a failover
    /// when no VRAM step-down happened; a step-down below the session K wins.
    #[test]
    fn proof_size_guard_restores_configured_k_only_up_to_the_ceiling() {
        let ceiling = PipelineKCeiling::new(5120);
        let plain_k = ceiling
            .session_k(ResolvedProofEncoding::Plain, 4, 128)
            .expect("plain fits");
        assert!(plain_k < 5120, "{plain_k}");
        assert_eq!(
            ceiling.session_k(ResolvedProofEncoding::Zstd, 4, 128),
            Some(5120)
        );
        // A ceiling can only go down.
        ceiling.on_vram_fallback(4096);
        ceiling.on_vram_fallback(8192);
        assert_eq!(ceiling.get(), 4096);
        assert_eq!(
            ceiling.session_k(ResolvedProofEncoding::Zstd, 4, 128),
            Some(4096)
        );
        assert_eq!(
            ceiling.session_k(ResolvedProofEncoding::Plain, 4, 128),
            Some(4096)
        );
    }

    /// L2: the guard log says what actually happens. Lowering K names the cap; restoring K
    /// after a failover to a compressed pool must not claim the proof is over the cap.
    #[test]
    fn proof_size_guard_message_distinguishes_lowering_from_restoring() {
        use fp8_net_stratum::ResolvedProofEncoding::{Plain, Zstd};
        let lower = proof_size_guard_message(Plain, 4, 128, 5120, 4608, 5120);
        assert!(lower.contains("over the 1048576 B cap"), "{lower}");
        assert!(lower.contains("rebuilding at K=4608"), "{lower}");
        let restore = proof_size_guard_message(Zstd, 4, 128, 4608, 5120, 5120);
        assert!(restore.contains("restoring K=5120"), "{restore}");
        assert!(restore.contains("fits the zstd"), "{restore}");
        assert!(!restore.contains("over the"), "{restore}");
    }

    /// L2: a pinned encoding fixes the session K before the pool connects, so the first arena
    /// is already built at that K. Auto keeps the configured K until a session resolves.
    #[test]
    fn startup_k_follows_a_pinned_encoding() {
        use fp8_net_stratum::ResolvedProofEncoding::{Plain, Zstd};
        assert_eq!(startup_pipeline_k(Some(Plain), 4, 128, 5120), Some(4608));
        assert_eq!(startup_pipeline_k(Some(Zstd), 4, 128, 5120), Some(5120));
        assert_eq!(startup_pipeline_k(Some(Plain), 16, 32, 5120), Some(5120));
        assert_eq!(startup_pipeline_k(None, 4, 128, 5120), Some(5120));
        // The ceiling stays the configured K, so the guard can still restore it.
        let ceiling = PipelineKCeiling::new(5120);
        assert_eq!(ceiling.session_k(Zstd, 4, 128), Some(5120));
    }

    /// L4: a diagnostic hash-ablated build must refuse to mine (it can never find a hit).
    #[test]
    fn mining_is_refused_on_a_hash_ablated_diagnostic_build() {
        assert!(ensure_mining_build(false, false).is_ok());
        let err = format!("{:#}", ensure_mining_build(true, false).unwrap_err());
        assert!(err.contains("FP8_EP_ABLATE_HASH"), "{err}");
        // R3/R4 S3 D4: the prep-ablation diagnostic build is refused too.
        let err = format!("{:#}", ensure_mining_build(false, true).unwrap_err());
        assert!(err.contains("FP8_DIAG_PREP_ABLATE_BUILD"), "{err}");
        // This test binary is a normal build, so `run_miner` gets past the check.
        assert!(
            ensure_mining_build(fp8_cuda_sys::HASH_ABLATED, fp8_cuda_sys::PREP_ABLATE_BUILD)
                .is_ok()
        );
    }

    /// R3/R4 S1: a build with a forced diagnostic kernel macro must refuse to mine.
    #[test]
    fn mining_is_refused_on_a_diagnostic_macro_build() {
        assert!(ensure_not_diag_build("").is_ok());
        let err = format!(
            "{:#}",
            ensure_not_diag_build("FP8_DIAG_SKIP_B=1").unwrap_err()
        );
        assert!(err.contains("FP8_DIAG_SKIP_B=1"), "{err}");
    }

    /// Audit M2: with `--power-save` on but the display on for the whole run (or NVML refused
    /// the lock), exit leaves the memory clock alone, so a lock set by LACT or `nvidia-smi`
    /// survives. Once the miner holds the lock, exit releases it and retires the GPU.
    #[test]
    fn exit_releases_only_memory_locks_the_miner_set() {
        let calls = std::cell::Cell::new(0u32);
        let mut reset = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let steps = std::cell::Cell::new(0u32);
        let mut no_steps = || {
            steps.set(steps.get() + 1);
            Ok(())
        };
        let nvml_route = || PowerSaveExit {
            ownership: crate::power_save::PowerSaveOwnership::default(),
            off_cmd: None,
            env: Vec::new(),
        };
        let untouched = nvml_route();
        assert_eq!(
            release_mem_lock_on_exit(false, Some(&untouched), &mut no_steps, &mut reset),
            None
        );
        assert_eq!(
            release_mem_lock_on_exit(false, None, &mut no_steps, &mut reset),
            None
        );
        assert_eq!(
            calls.get(),
            0,
            "display-on exit must not reset another tool's lock"
        );

        let stop = AtomicBool::new(false);
        let locked = nvml_route();
        locked.ownership.lock_with(&stop, || Ok(())).unwrap();
        assert_eq!(
            release_mem_lock_on_exit(false, Some(&locked), &mut no_steps, &mut reset),
            Some(Ok(()))
        );
        assert_eq!(calls.get(), 1);
        assert!(!locked.ownership.is_owned());
        // Retired: the watchdog cannot lock it again after the exit release.
        assert!(locked.ownership.lock_with(&stop, || Ok(())).is_err());
        assert!(!locked.ownership.is_owned());

        // The user's own `--mem-clock` lock is always restored.
        assert_eq!(
            release_mem_lock_on_exit(true, None, &mut no_steps, &mut reset),
            Some(Ok(()))
        );
        assert_eq!(calls.get(), 2);

        // A failed release is reported, and the lock stays owned.
        let held = nvml_route();
        held.ownership.lock_with(&stop, || Ok(())).unwrap();
        let mut failing = || Err("NVML rc=999".to_string());
        assert_eq!(
            release_mem_lock_on_exit(false, Some(&held), &mut no_steps, &mut failing),
            Some(Err("NVML rc=999".to_string()))
        );
        assert!(held.ownership.is_owned());
        // OQ-032: the steps before the release (offset 0, SM cap) ran once per release, never
        // when there was nothing to release.
        assert_eq!(steps.get(), 3);
        // A failed step keeps the memory lock: no reset is written.
        let mut refused = || Err("offset 0 refused".to_string());
        assert_eq!(
            release_mem_lock_on_exit(true, None, &mut refused, &mut reset),
            Some(Err("offset 0 refused".to_string()))
        );
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn b5b_m3_gateway_low_diff_warning_triggers_when_target_easier_than_threshold() {
        // Harder target (smaller value than 0x1a033eef) -> no warning
        assert!(gateway_low_diff_warning(0x1901_0000).is_none());

        // Exact threshold -> no warning
        assert!(gateway_low_diff_warning(GATEWAY_LOW_DIFF_NBITS_THRESHOLD).is_none());

        // Easier target (larger value than 0x1a033eef) -> warning mentions queue / R5b-05
        let warn = gateway_low_diff_warning(0x1d00_ffff).expect("should warn on easy target");
        assert!(warn.contains("queue") && warn.contains("R5b-05"), "{warn}");
    }

    #[test]
    fn step1_restore_entry_blocks_runtime_positive_offset_while_core_voltage_active() {
        let entry = GpuClockRestoreEntry {
            dev_idx: 1,
            handle: crate::nvml::NvmlGpuHandle::null_for_test(),
            orig_pl_mw: None,
            orig_core_offset_mhz: Some(0),
            core_lock_mhz: Some(2300),
            full_core_lock: true,
            applied_core_offset_mhz: Some(0),
            oq043_offset_zeroed: false,
            offset_before_zero: None,
            static_locked_mem: true,
            power_save: None,
            pci_bus_id: "00000000:02:00.0".into(),
            lact_profile: None,
            owner: "mine".into(),
            core_voltage_preimage: None,
            core_voltage_active: true,
            core_voltage_low_floor: true,
            deferred_core_voltage: None,
        };
        assert!(entry.check_runtime_offset_write(100).is_err());
        assert!(entry.check_runtime_offset_write(1).is_err());
        assert!(entry.check_runtime_offset_write(0).is_ok());

        // MinerClockGuards::set_runtime_core_offset_mhz refuses positive offsets BEFORE touching NVML.
        let guards = MinerClockGuards {
            session: None,
            restores: Mutex::new(vec![entry]),
        };
        let err = format!(
            "{:#}",
            guards.set_runtime_core_offset_mhz(1, 100).unwrap_err()
        );
        assert!(
            err.contains("REFUSED") && err.contains("core-voltage"),
            "{err}"
        );

        // Without core_voltage_active, the check itself allows positive offsets (only fails on missing NVML).
        {
            let mut g = guards.restores.lock().unwrap();
            g[0].core_voltage_active = false;
            assert!(g[0].check_runtime_offset_write(100).is_ok());
        }
        let err_nvml = format!(
            "{:#}",
            guards.set_runtime_core_offset_mhz(1, 100).unwrap_err()
        );
        assert!(err_nvml.contains("NVML session unavailable"), "{err_nvml}");
    }

    #[test]
    fn step3_profile_shape_uses_efficiency_geometry_and_l2_fit_at_mem_810() {
        let sku70 = SkuProfile::from_toml_str(EMBED_RTX5070TI_TOML).unwrap();
        let sku60 = SkuProfile::from_toml_str(EMBED_RTX5060TI_8GB_TOML).unwrap();
        let sku90 = SkuProfile::from_toml_str(EMBED_RTX5090_TOML).unwrap();

        // geometry = "efficiency" gives 1792x6400x4608 swz 10 on RTX 5070 Ti (mem 7001 / 14001).
        assert_eq!(
            resolve_profile_shape_for_sku(&sku70, Some("efficiency"), Some(7001)),
            (1792, 6400, 4608, 10)
        );
        // Memory 810 still starts on the L2-fit shape (5070 Ti: 2048x8960x3072 swz 10).
        assert_eq!(
            resolve_profile_shape_for_sku(&sku70, Some("efficiency"), Some(810)),
            (2048, 8960, 3072, 10)
        );

        // RTX 5060 Ti: efficiency geometry -> 1536x4608x4096 swz 6; mem 810 (balanced/balanced-uv/eco) -> L2-fit 1536x8448x2304 swz 6.
        assert_eq!(
            resolve_profile_shape_for_sku(&sku60, Some("efficiency"), Some(14001)),
            (1536, 4608, 4096, 6)
        );
        assert_eq!(
            resolve_profile_shape_for_sku(&sku60, Some("efficiency"), Some(810)),
            (1536, 8448, 2304, 6)
        );
        assert_eq!(
            resolve_profile_shape_for_sku(&sku60, Some("default"), Some(810)),
            (1536, 8448, 2304, 6)
        );

        // B12b end-to-end profile -> shape verification for every changed profile.
        let bal60 = crate::config::resolve_profile_overrides(
            &sku60,
            "balanced-uv",
            &crate::config::PerGpuOverride::default(),
        )
        .unwrap();
        assert_eq!(
            resolve_profile_shape_for_sku(
                &sku60,
                bal60.geometry.as_deref(),
                bal60.overrides.mem_clock_mhz
            ),
            (1536, 8448, 2304, 6)
        );
        let max70 = crate::config::resolve_profile_overrides(
            &sku70,
            "max-uv",
            &crate::config::PerGpuOverride::default(),
        )
        .unwrap();
        assert_eq!(
            resolve_profile_shape_for_sku(
                &sku70,
                max70.geometry.as_deref(),
                max70.overrides.mem_clock_mhz
            ),
            (2048, 8960, 3072, 10)
        );

        // RTX 5090: every profile -> 3840x13056x4096 swz 6.
        assert_eq!(
            resolve_profile_shape_for_sku(&sku90, Some("efficiency"), Some(810)),
            (3840, 13056, 4096, 6)
        );
    }
}

//! Hardware watchdog monitoring GPU thermals (proportional governor), NVML health,
//! desktop process-aware `--auto-yield`, and two-stage worker heartbeats.
//!
//! Uses in-process NVML bound strictly by PCI Bus ID (`nvmlDeviceGetHandleByPciBusId_v2`)
//! with `nvidia-smi` (matched on `pci.bus_id` + 3s timeout) strictly as a fallback.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::config::{AUTOTUNE_MAX_CORE_OFFSET_MHZ, PowerSaveHooks};
use crate::mem_switch::{ClockState, MemSwitchOp, SmLock, SwitchFailure};
use crate::nvml::{
    NVML_ERROR_GPU_IS_LOST, NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_RESET_REQUIRED, NvmlGpuHandle,
    NvmlProcessEntry, NvmlSession, normalize_pci_bus_id, process_name_for_pid,
    should_query_nvml_processes,
};
use crate::oq043_guard::{Oq043Action, Oq043Guard};
use crate::power_save::{
    HookExecutor, POWER_SAVE_HOOK_TIMEOUT, PowerSaveAction, PowerSaveActuator, PowerSaveError,
    PowerSaveEvent, PowerSaveMemLock, run_hook,
};
use crate::telemetry::{TelemetryStore, poll_nvidia_smi_stats};

const STAGE2_DEADLOCK_GRACE_SECS: u64 = 15;
const THERMAL_DERATE_BAND_C: f64 = 8.0;
const THERMAL_RESUME_HYSTERESIS_C: f64 = 6.0;
const THERMAL_MIN_CAP_PCT: u32 = 30;
const NVML_FAST_POLL_NORMAL_MS: u64 = 1000;
const NVML_FAST_POLL_HOT_MS: u64 = 500;
const NVML_SLOW_POLL_MS: u64 = 4000;
const NVML_HOT_TEMP_MARGIN_C: f64 = 5.0;
pub const DESKTOP_IDLE_BURST_CAP_MS: u32 = 4;
pub const DESKTOP_IDLE_UTIL_THRESHOLD_PCT: u32 = 2;
pub const THERMAL_VF_DERATE_STEP_C: f64 = 10.0;
pub const THERMAL_VF_DERATE_STEP_MHZ: i32 = 15;
pub const THERMAL_VF_DERATE_HYSTERESIS_C: f64 = 3.0;
/// Widened band (base offset above +210 MHz, R3-10 §3.1): -15 MHz per +6 °C, 2.5 °C hysteresis.
pub const THERMAL_VF_WIDENED_STEP_C: f64 = 6.0;
pub const THERMAL_VF_WIDENED_HYSTERESIS_C: f64 = 2.5;

/// Per-GPU runtime thermal V/f derating controller: steps `core_offset_mhz` down by `-15 MHz`
/// for every `+10 °C` above `calibrated_temp_c` with `3 °C` hysteresis before stepping back up.
/// Autotune scope only, so the base and every target are held at or below the GPU's autotune
/// cap (+210 MHz, or its widened band cap), and at or below the last SDC backed-off offset
/// (`rebase`). A widened base (above +210 MHz) derates every +6 °C instead of every +10 °C.
#[derive(Debug, Clone)]
pub struct ThermalVfDerater {
    /// Offset at zero thermal steps (each step subtracts 15 MHz from it).
    pub base_offset_mhz: i32,
    pub calibrated_temp_c: f64,
    pub floor_offset_mhz: i32,
    pub active_steps: u32,
    /// Hard ceiling for every target: the lowest SDC backed-off offset seen (Audit L3).
    pub ceiling_offset_mhz: i32,
    /// The GPU's autotune offset cap (`PerGpuOverride::autotune_offset_cap_mhz`).
    pub cap_offset_mhz: i32,
}

impl ThermalVfDerater {
    pub fn new(
        base_offset_mhz: i32,
        calibrated_temp_c: f64,
        floor_offset_mhz: i32,
        cap_offset_mhz: i32,
    ) -> Self {
        let base = base_offset_mhz.min(cap_offset_mhz);
        Self {
            base_offset_mhz: base,
            calibrated_temp_c,
            floor_offset_mhz,
            active_steps: 0,
            ceiling_offset_mhz: base,
            cap_offset_mhz,
        }
    }

    /// (step °C, hysteresis °C) for the current base: tighter in the widened band.
    fn step_and_hysteresis_c(&self) -> (f64, f64) {
        if self.base_offset_mhz > AUTOTUNE_MAX_CORE_OFFSET_MHZ {
            (THERMAL_VF_WIDENED_STEP_C, THERMAL_VF_WIDENED_HYSTERESIS_C)
        } else {
            (THERMAL_VF_DERATE_STEP_C, THERMAL_VF_DERATE_HYSTERESIS_C)
        }
    }

    /// Applies an SDC backoff step-down that happened at the current thermal step (Audit L3).
    /// The backed-off value becomes a hard ceiling, so cooling never raises the offset above
    /// it, and it is taken as the offset of the current step, so further heating subtracts
    /// 15 MHz per step from it rather than from a base that already had the steps taken off
    /// (no double dip). Idempotent (the watchdog calls it every fast poll with the last
    /// backed-off value, `i32::MAX` before any backoff); never raises the base or the ceiling.
    pub fn rebase(&mut self, backed_off_offset_mhz: i32) {
        if backed_off_offset_mhz >= self.ceiling_offset_mhz {
            return;
        }
        self.ceiling_offset_mhz = backed_off_offset_mhz;
        let at_zero_steps = backed_off_offset_mhz
            .saturating_add((self.active_steps as i32).saturating_mul(THERMAL_VF_DERATE_STEP_MHZ));
        self.base_offset_mhz = self
            .base_offset_mhz
            .min(at_zero_steps)
            .min(self.cap_offset_mhz);
    }

    /// Evaluates current GPU temperature `temp_c` and returns `Some(target_offset_mhz)` whenever
    /// the derated core offset should change.
    pub fn update(&mut self, temp_c: f64) -> Option<i32> {
        if !temp_c.is_finite() || !self.calibrated_temp_c.is_finite() {
            return None;
        }
        let prev_steps = self.active_steps;
        let (step_c, hysteresis_c) = self.step_and_hysteresis_c();
        let delta = temp_c - self.calibrated_temp_c;
        if delta >= step_c {
            let needed = (delta / step_c).floor() as u32;
            if needed > self.active_steps {
                self.active_steps = needed;
            }
        }
        while self.active_steps > 0 {
            let release_thresh =
                self.calibrated_temp_c + (f64::from(self.active_steps) * step_c) - hysteresis_c;
            if temp_c <= release_thresh {
                self.active_steps -= 1;
            } else {
                break;
            }
        }
        if self.active_steps != prev_steps {
            let target = (self.base_offset_mhz
                - (self.active_steps as i32).saturating_mul(THERMAL_VF_DERATE_STEP_MHZ))
            .max(self.floor_offset_mhz)
            .min(self.base_offset_mhz)
            .min(self.ceiling_offset_mhz);
            Some(target)
        } else {
            None
        }
    }
}

/// Computes the split-cadence NVML fast-tier poll interval (`0.5 s` when within `5 °C` of
/// `max_temp_c`, otherwise `1.0 s`).
pub fn fast_tier_poll_interval(temp_c: Option<f64>, max_temp_c: f64) -> Duration {
    if temp_c.is_some_and(|t| t >= max_temp_c - NVML_HOT_TEMP_MARGIN_C) {
        Duration::from_millis(NVML_FAST_POLL_HOT_MS)
    } else {
        Duration::from_millis(NVML_FAST_POLL_NORMAL_MS)
    }
}

/// Desktop compositors ignored by NVML `--auto-yield` process detection.
pub const DEFAULT_COMPOSITOR_ALLOWLIST: &[&str] = &[
    "kwin_wayland",
    "kwin_x11",
    "xorg",
    "xwayland",
    "gnome-shell",
    "dwm.exe",
    "plasmashell",
    "sway",
    "hyprland",
    "mutter",
    "weston",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoYieldMode {
    Off,
    Throttle,
    Release,
}

/// Callback notified when the watchdog's OQ-043 guard tightens a GPU's full SM clock lock.
#[derive(Clone)]
pub struct Oq043TightenSink(Arc<dyn Fn(i32, u32) + Send + Sync>);

impl Oq043TightenSink {
    pub fn new(f: impl Fn(i32, u32) + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    pub fn notify(&self, dev_idx: i32, new_lock_mhz: u32) {
        (self.0)(dev_idx, new_lock_mhz);
    }
}

impl std::fmt::Debug for Oq043TightenSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Oq043TightenSink(..)")
    }
}

#[derive(Debug, Clone)]
pub struct WatchdogConfig {
    pub max_temp_c: f64,
    pub per_gpu_max_temp_c: HashMap<i32, f64>,
    pub per_gpu_thermal_vf: HashMap<i32, ThermalVfDerater>,
    /// `--power-save` GPUs and their P3 memory clock controller.
    pub per_gpu_power_save: HashMap<i32, PowerSaveMemLock>,
    /// OQ-043 runtime full-SM-lock tighteners per GPU.
    pub per_gpu_oq043: HashMap<i32, Oq043Guard>,
    /// Notified when `per_gpu_oq043` tightens a GPU's full SM lock so restore state & journal update.
    pub oq043_tighten_sink: Option<Oq043TightenSink>,
    /// `--power-save` command hooks; `None` = direct NVML memory locks.
    pub power_save_hooks: Option<PowerSaveHooks>,
    pub stale_heartbeat_secs: u64,
    pub check_interval_ms: u64,
    pub auto_yield: AutoYieldMode,
    pub yield_share: u32,
    pub yield_resume_secs: u64,
    pub vram_reserve_mb: u64,
    /// QW1 `--yield-on-load` (default off): evaluate other GPU load every poll and publish it in
    /// `GpuWatchdogControls::ext_gpu_load` for the worker's inter-burst yield.
    pub yield_on_load: bool,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            max_temp_c: 84.0,
            per_gpu_max_temp_c: HashMap::new(),
            per_gpu_thermal_vf: HashMap::new(),
            per_gpu_power_save: HashMap::new(),
            per_gpu_oq043: HashMap::new(),
            oq043_tighten_sink: None,
            power_save_hooks: None,
            stale_heartbeat_secs: 30,
            check_interval_ms: 2000,
            auto_yield: AutoYieldMode::Off,
            yield_share: 10,
            yield_resume_secs: 15,
            vram_reserve_mb: 512,
            yield_on_load: false,
        }
    }
}

#[derive(Clone)]
pub struct GpuWatchdogControls {
    pub pci_bus_id: String,
    pub thermal_pause: Arc<AtomicBool>,
    pub thermal_cap_pct: Arc<AtomicU32>,
    pub yield_cap_pct: Arc<AtomicU32>,
    pub yield_released: Arc<AtomicBool>,
    /// Optional inter-burst cap in milliseconds (`0` = uncapped). Set to `4 ms` on
    /// display-active desktop GPUs under `--auto-yield` so compositor frames slip cleanly
    /// between bursts with zero idle sleep when external utilization is idle.
    pub burst_cap_ms: Arc<AtomicU32>,
    /// QW1 `--yield-on-load`: `true` while the watchdog sees other GPU load or cannot rule it out.
    /// Starts `true` (fail safe: the configured yield applies until a poll shows the GPU free) and
    /// is only written when `WatchdogConfig::yield_on_load` is set.
    pub ext_gpu_load: Arc<AtomicBool>,
    pub reset_requested: Arc<AtomicBool>,
    pub canary_requested: Arc<AtomicBool>,
    /// Set by the worker on every detected SDC canary fault; the watchdog consumes it to undo a
    /// `--power-save` lock held at the time (proposal P3.2).
    pub power_save_canary_fault: Arc<AtomicBool>,
    pub layer_b_verify_failed: Arc<AtomicBool>,
    pub local_verify_failed_events: Arc<AtomicU32>,
    pub consecutive_verify_failures: Arc<AtomicU32>,
    /// Set to `true` when this GPU has been isolated/quarantined on a multi-GPU rig so the
    /// watchdog excludes it from stale-heartbeat checks while healthy GPUs continue mining.
    pub quarantined: Arc<AtomicBool>,
    /// `true` while the GPU worker is actively executing mining bursts (false when paused,
    /// waiting for a job, yielding, or draining), so the OQ-043 guard only samples loaded clocks.
    pub mining_active: Arc<AtomicBool>,
    /// Core offset (MHz) the SDC backoff controller last stepped down to (`i32::MAX` = none).
    /// The watchdog rebases this GPU's `ThermalVfDerater` on it so a thermal step can never
    /// raise the offset above the backed-off value.
    pub vf_backed_off_offset_mhz: Arc<AtomicI32>,
    /// SM clock lock (MHz) the SDC backoff controller last stepped down to (`0` = none). The
    /// OQ-043 guard lowers its tracked lock to it so a later tighten can never raise the lock.
    pub vf_backed_off_clock_mhz: Arc<AtomicU32>,
    /// Optional zero-copy GPU abort handle invoked immediately on thermal pause, auto-yield
    /// VRAM release, or Stage-1 stale heartbeat reset.
    pub abort_handle: Arc<Mutex<Option<fp8_cuda_sys::PipelineAbortHandle>>>,
}

impl GpuWatchdogControls {
    pub fn new(pci_bus_id: impl Into<String>) -> Self {
        Self {
            pci_bus_id: normalize_pci_bus_id(&pci_bus_id.into()),
            thermal_pause: Arc::new(AtomicBool::new(false)),
            thermal_cap_pct: Arc::new(AtomicU32::new(100)),
            yield_cap_pct: Arc::new(AtomicU32::new(100)),
            yield_released: Arc::new(AtomicBool::new(false)),
            burst_cap_ms: Arc::new(AtomicU32::new(0)),
            ext_gpu_load: Arc::new(AtomicBool::new(true)),
            reset_requested: Arc::new(AtomicBool::new(false)),
            canary_requested: Arc::new(AtomicBool::new(false)),
            power_save_canary_fault: Arc::new(AtomicBool::new(false)),
            layer_b_verify_failed: Arc::new(AtomicBool::new(false)),
            local_verify_failed_events: Arc::new(AtomicU32::new(0)),
            consecutive_verify_failures: Arc::new(AtomicU32::new(0)),
            quarantined: Arc::new(AtomicBool::new(false)),
            mining_active: Arc::new(AtomicBool::new(false)),
            vf_backed_off_offset_mhz: Arc::new(AtomicI32::new(i32::MAX)),
            vf_backed_off_clock_mhz: Arc::new(AtomicU32::new(0)),
            abort_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_abort_handle(&self, handle: Option<fp8_cuda_sys::PipelineAbortHandle>) {
        if let Ok(mut guard) = self.abort_handle.lock() {
            *guard = handle;
        }
    }

    pub fn trigger_abort(&self) {
        if let Ok(guard) = self.abort_handle.lock()
            && let Some(ref h) = *guard
        {
            h.trigger();
        }
    }
}

/// Shared fatal-exit latch allowing workers or the watchdog to trigger a bounded
/// Tier-2 shutdown (exit code 42) without hanging on deadlocked CUDA threads.
#[derive(Clone)]
pub struct FatalExitSignal {
    pub fatal_flag: Arc<AtomicBool>,
    pub reason: Arc<Mutex<Option<String>>>,
    pub notify: Arc<(Mutex<()>, Condvar)>,
}

impl FatalExitSignal {
    pub fn new() -> Self {
        Self {
            fatal_flag: Arc::new(AtomicBool::new(false)),
            reason: Arc::new(Mutex::new(None)),
            notify: Arc::new((Mutex::new(()), Condvar::new())),
        }
    }

    pub fn trigger(&self, stop: &AtomicBool, msg: String) {
        {
            let mut r = self.reason.lock().unwrap();
            if r.is_none() {
                *r = Some(msg);
            }
        }
        self.fatal_flag.store(true, Ordering::SeqCst);
        stop.store(true, Ordering::SeqCst);
        self.notify_all();
    }

    pub fn notify_all(&self) {
        let _guard = self.notify.0.lock().unwrap();
        self.notify.1.notify_all();
    }

    pub fn is_fatal(&self) -> bool {
        self.fatal_flag.load(Ordering::Acquire)
    }

    pub fn take_reason(&self) -> Option<String> {
        self.reason.lock().unwrap().clone()
    }
}

/// Proportional thermal governor state transition:
/// - Below `max_temp_c - 8C`: full `100%` duty-cycle cap.
/// - Within `[max_temp_c - 8C, max_temp_c)`: linear derating from `100%` down to `30%`.
/// - At or above `max_temp_c`: hard thermal pause (`paused = true, cap = 0`).
/// - While paused: resumes once `temp_c <= max_temp_c - 6C` (with fresh soft-start ramp in worker).
pub fn compute_thermal_governor(
    temp_c: f64,
    max_temp_c: f64,
    currently_paused: bool,
) -> (bool, u32) {
    if currently_paused {
        if temp_c > max_temp_c - THERMAL_RESUME_HYSTERESIS_C {
            return (true, 0);
        }
        // Resuming from pause: compute proportional cap at current temp.
        return compute_thermal_governor(temp_c, max_temp_c, false);
    }

    if temp_c >= max_temp_c {
        return (true, 0);
    }

    let derate_start = max_temp_c - THERMAL_DERATE_BAND_C;
    if temp_c <= derate_start {
        return (false, 100);
    }

    let frac = ((temp_c - derate_start) / THERMAL_DERATE_BAND_C).clamp(0.0, 1.0);
    let span = (100 - THERMAL_MIN_CAP_PCT) as f64;
    let cap = (100.0 - span * frac)
        .round()
        .clamp(THERMAL_MIN_CAP_PCT as f64, 100.0) as u32;
    (false, cap)
}

fn apply_thermal_governor(
    dev_idx: i32,
    ctrl: &GpuWatchdogControls,
    temp_c: f64,
    max_temp_c: f64,
) -> u32 {
    let was_paused = ctrl.thermal_pause.load(Ordering::Relaxed);
    let prev_cap = ctrl.thermal_cap_pct.load(Ordering::Relaxed);
    let (now_paused, now_cap) = compute_thermal_governor(temp_c, max_temp_c, was_paused);

    ctrl.thermal_pause.store(now_paused, Ordering::Release);
    ctrl.thermal_cap_pct.store(now_cap, Ordering::Release);

    if !was_paused && now_paused {
        ctrl.trigger_abort();
        warn!(
            "[watchdog][gpu={dev_idx} pci={}] THERMAL PAUSE: temp={temp_c:.1}C >= limit {max_temp_c:.1}C",
            ctrl.pci_bus_id
        );
    } else if was_paused && !now_paused {
        warn!(
            "[watchdog][gpu={dev_idx} pci={}] THERMAL RESUME: temp={temp_c:.1}C (cap={now_cap}%, soft-ramp active)",
            ctrl.pci_bus_id
        );
    } else if !now_paused && prev_cap == 100 && now_cap < 100 {
        warn!(
            "[watchdog][gpu={dev_idx} pci={}] THERMAL DERATE: temp={temp_c:.1}C -> duty cap {now_cap}% (limit {max_temp_c:.1}C)",
            ctrl.pci_bus_id
        );
    } else if !now_paused && prev_cap < 100 && now_cap == 100 {
        warn!(
            "[watchdog][gpu={dev_idx} pci={}] THERMAL CLEAR: temp={temp_c:.1}C -> duty cap restored to 100%",
            ctrl.pci_bus_id
        );
    }
    now_cap
}

pub fn is_allowlisted_compositor(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    DEFAULT_COMPOSITOR_ALLOWLIST
        .iter()
        .any(|&allowed| lower == allowed)
}

/// Checks whether any non-self, non-allowlisted GPU process or low-VRAM condition is present.
pub fn detect_external_gpu_busy(
    own_pid: u32,
    graphics_procs: &[NvmlProcessEntry],
    compute_procs: &[NvmlProcessEntry],
    vram_free_bytes: Option<u64>,
    vram_reserve_mb: u64,
    resolve_name: impl Fn(u32) -> Option<String>,
) -> Option<String> {
    for proc_entry in graphics_procs.iter().chain(compute_procs.iter()) {
        if proc_entry.pid == 0 || proc_entry.pid == own_pid {
            continue;
        }
        let pname = resolve_name(proc_entry.pid);
        if let Some(ref name) = pname
            && is_allowlisted_compositor(name)
        {
            continue;
        }
        let label = pname.unwrap_or_else(|| format!("pid:{}", proc_entry.pid));
        return Some(format!(
            "external GPU app '{label}' (pid={})",
            proc_entry.pid
        ));
    }

    if vram_reserve_mb > 0
        && let Some(free_b) = vram_free_bytes
    {
        let reserve_b = vram_reserve_mb.saturating_mul(1024 * 1024);
        if free_b < reserve_b {
            return Some(format!(
                "free VRAM {:.0} MiB < reserve {} MiB",
                free_b as f64 / (1024.0 * 1024.0),
                vram_reserve_mb
            ));
        }
    }

    None
}

/// QW1 `--yield-on-load`: why the GPU counts as loaded by something other than this miner, or
/// `None` when it is free. A blocking external process or VRAM pressure
/// (`detect_external_gpu_busy`) counts, so does any other process above the desktop idle
/// utilization threshold (this includes a compositor that is drawing). Unknown utilization
/// (NVML process utilization unavailable) counts as loaded, so the yield stays on.
pub fn external_load_reason(busy: Option<String>, ext_util_pct: Option<u32>) -> Option<String> {
    if busy.is_some() {
        return busy;
    }
    match ext_util_pct {
        None => Some("external GPU utilization unknown".to_string()),
        Some(u) if u > DESKTOP_IDLE_UTIL_THRESHOLD_PCT => {
            Some(format!("external GPU utilization {u}%"))
        }
        Some(_) => None,
    }
}

/// Computes adaptive frame-aware desktop pacing `(next_yield_cap_pct, burst_cap_ms)`
/// for a display-active GPU when no blocking external process triggered full pause/throttle.
///
/// - When `ext_util_pct <= 2%`: keeps `burst_cap_ms = 4` so Wayland/WDDM frames slip cleanly
///   into inter-burst boundaries, and decays `yield_cap` smoothly back up to `100%` (zero idle sleep!).
/// - When `ext_util_pct > 2%`: scales `yield_cap` down proportionally to
///   `100 - min(80, ext_util_pct * 2)` (`20%..=94%`) with `burst_cap_ms = 4`.
pub fn compute_frame_aware_pacing(ext_util_pct: u32, prev_yield_cap_pct: u32) -> (u32, u32) {
    let prev = prev_yield_cap_pct.clamp(20, 100);
    if ext_util_pct <= DESKTOP_IDLE_UTIL_THRESHOLD_PCT {
        let next_cap = if prev >= 100 {
            100
        } else {
            prev.saturating_add(20).min(100)
        };
        (next_cap, DESKTOP_IDLE_BURST_CAP_MS)
    } else {
        let reduction = ext_util_pct.saturating_mul(2).min(80);
        let target = 100u32.saturating_sub(reduction).max(20);
        let next_cap = if target <= prev {
            target
        } else {
            prev.saturating_add(15).min(target)
        };
        (next_cap, DESKTOP_IDLE_BURST_CAP_MS)
    }
}

#[derive(Debug, Clone, Default)]
pub struct AutoYieldTracker {
    pub active: bool,
    pub last_busy_at: Option<Instant>,
    pub last_reason: Option<String>,
}

impl AutoYieldTracker {
    /// Updates yield state with `yield_resume_secs` cooldown hysteresis.
    /// Returns `(is_yielded, transitioned)`.
    pub fn update(
        &mut self,
        busy_reason: Option<String>,
        now: Instant,
        resume_cooldown: Duration,
    ) -> (bool, bool) {
        let was_active = self.active;
        if let Some(reason) = busy_reason {
            self.active = true;
            self.last_busy_at = Some(now);
            self.last_reason = Some(reason);
        } else if self.active {
            let cooled_down = self
                .last_busy_at
                .is_none_or(|t| now.saturating_duration_since(t) >= resume_cooldown);
            if cooled_down {
                self.active = false;
                self.last_busy_at = None;
                self.last_reason = None;
            }
        }
        (self.active, self.active != was_active)
    }
}

/// `NVML_ERROR_NO_PERMISSION`: the process is not root. On driver 620.70.06 a non-root process
/// with ambient `CAP_SYS_ADMIN` gets it too (Task 2B probe), so root is what counts.
const NVML_ERROR_NO_PERMISSION: u32 = 4;

/// How a failed direct NVML memory lock is treated: no permission or not supported is final
/// (`refused`, power-save off for the run); anything else is retried after a backoff.
fn nvml_power_save_lock_error(rc: u32) -> PowerSaveError {
    match rc {
        NVML_ERROR_NO_PERMISSION => PowerSaveError::Refused(
            "NVML refused the memory clock lock (rc=4): needs root (CAP_SYS_ADMIN alone is not enough), or use power_save_on_cmd / power_save_off_cmd".into(),
        ),
        NVML_ERROR_NOT_SUPPORTED => PowerSaveError::Refused(
            "NVML memory clock locks are not supported on this GPU (rc=3)".into(),
        ),
        rc => PowerSaveError::Failed {
            detail: format!("NVML memory clock lock failed (rc={rc})"),
            maybe_applied: false,
        },
    }
}

/// The direct NVML route of `--power-save` (no hooks configured). Runs inline: the NVML calls
/// return in microseconds. Ownership is taken only for a lock actually written and never once
/// the miner is stopping (Audit M2).
struct NvmlPowerSave<'a> {
    session: &'a NvmlSession,
    handle: &'a NvmlGpuHandle,
    stop: &'a AtomicBool,
    /// The miner's core clock cap, held as a full lock while P3 is held (OQ-027).
    sm_full_lock_mhz: Option<u32>,
    /// The power-save memory lock (MHz).
    target_mhz: u32,
    /// `core_clock_lock`: the SM clock is a full lock outside P3 too.
    sm_always_full: bool,
    /// Canonical PCI Bus ID for live LACT re-check before direct-NVML memory switches (R5b-06).
    pci_bus_id: &'a str,
    /// `--override-external-vf` passed by the user.
    override_external_vf: bool,
}

/// The NVML writes of one direct `--power-save` transition (OQ-032,
/// [`crate::mem_switch::mem_switch_ops`]): the core offset read just before (`cur_offset_mhz`:
/// the tune's, or the user's own) goes to 0, a full SM lock becomes the miner's cap, memory
/// switches, the SM clock goes to its new state (full lock while P3 is held, OQ-027; the cap
/// again after the release), the offset comes back last. Returns the state the writes start from
/// (for a rollback) and the writes.
fn power_save_switch_ops(
    action: PowerSaveAction,
    cur_offset_mhz: i32,
    sm_cap_mhz: Option<u32>,
    target_mhz: u32,
    sm_always_full: bool,
) -> (ClockState, Vec<MemSwitchOp>) {
    let full = sm_cap_mhz.map_or(SmLock::Released, SmLock::Full);
    // Outside P3 the SM clock is the miner's cap, or the user's full lock (`core_clock_lock`).
    let cap = if sm_always_full {
        full
    } else {
        sm_cap_mhz.map_or(SmLock::Released, SmLock::Cap)
    };
    let (sm, mem_mhz, target, final_sm) = match action {
        PowerSaveAction::Lock(m) => (cap, None, Some(m), full),
        // A full lock that failed earlier left the cap: turning the cap into the same cap is
        // harmless.
        PowerSaveAction::Release => (full, Some(target_mhz), None, cap),
    };
    let cur = ClockState {
        offset_mhz: Some(cur_offset_mhz),
        sm,
        mem_mhz,
    };
    let plan = crate::mem_switch::mem_switch_ops(cur, target, final_sm, None, true);
    (cur, plan.ops)
}

impl NvmlPowerSave<'_> {
    /// Runs one transition; `Err` only when the memory clock did not change.
    fn switch(&self, action: PowerSaveAction) -> Result<(), PowerSaveError> {
        let verb = match action {
            PowerSaveAction::Lock(_) => "lock",
            PowerSaveAction::Release => "reset",
        };
        // R5b-06 (OQ-032): re-check live LACT state before every direct-NVML memory switch so a
        // runtime LACT profile auto-switch to a > +420 MHz curve cannot collide with -lmc/-rmc.
        let ext_vf = crate::lact::detect_external_vf(self.pci_bus_id);
        if matches!(action, PowerSaveAction::Lock(_))
            && let Err(reason) =
                crate::lact::check_direct_power_save_mem_switch(&ext_vf, self.override_external_vf)
        {
            return Err(PowerSaveError::Refused(reason));
        }
        // The current offset (an NVML offset; a LACT curve reads 0 unless overridden).
        let cur_offset = self
            .session
            .get_core_clock_offset_mhz(self.handle)
            .map_err(|rc| PowerSaveError::Failed {
                detail: format!(
                    "could not read the core offset before the memory clock {verb} (rc={rc}); memory clock not changed (OQ-032)"
                ),
                maybe_applied: false,
            })?;
        let (cur, mut ops) = power_save_switch_ops(
            action,
            cur_offset,
            self.sm_full_lock_mhz,
            self.target_mhz,
            self.sm_always_full,
        );
        // Under --override-external-vf with a LACT curve live, NVML reads 0 even when LACT's curve
        // is active: prepend CoreOffset(0) so NVML replaces the hidden curve with 0 before -lmc/-rmc.
        if self.override_external_vf
            && ext_vf.blocks_core_offset_writes()
            && !ops
                .first()
                .is_some_and(|op| matches!(op, MemSwitchOp::CoreOffset(0)))
        {
            ops.insert(0, MemSwitchOp::CoreOffset(0));
        }
        // R5b-06: 200 ms quiesce settle before live GDDR7 P-state / MCLK switch.
        std::thread::sleep(Duration::from_millis(200));
        let mut writer = crate::mem_switch::NvmlClockWriter {
            session: self.session,
            handle: self.handle,
            sm_cap_min_mhz: crate::mem_switch::SM_CAP_MIN_MHZ,
        };
        match crate::mem_switch::apply_ops(&mut writer, cur, &ops) {
            Err(SwitchFailure::Before { op, err }) => Err(PowerSaveError::Failed {
                detail: format!(
                    "{op:?} before the memory clock {verb} failed (rc={err}); memory clock not changed (OQ-032)"
                ),
                maybe_applied: false,
            }),
            Err(SwitchFailure::Switch { err, .. }) => Err(match action {
                PowerSaveAction::Lock(_) => nvml_power_save_lock_error(err),
                PowerSaveAction::Release => PowerSaveError::Failed {
                    detail: format!("NVML memory clock reset failed (rc={err})"),
                    maybe_applied: false,
                },
            }),
            Ok(after) => {
                // R5b-06: >= 500 ms post-switch PLL/P-state settle.
                std::thread::sleep(Duration::from_millis(500));
                for (op, rc) in after {
                    let what = match op {
                        MemSwitchOp::CoreOffset(o) => format!(
                            "could not put the core offset back to {o:+} MHz (rc={rc}); it stays at 0"
                        ),
                        MemSwitchOp::SmFull(c) => {
                            format!(
                                "could not lock the SM clock at {c} MHz (rc={rc}); keeping the cap"
                            )
                        }
                        op => format!("{op:?} failed (rc={rc})"),
                    };
                    warn!("[watchdog] power-save: after the memory clock {verb}: {what}");
                }
                Ok(())
            }
        }
    }
}

impl PowerSaveActuator for NvmlPowerSave<'_> {
    fn start(
        &mut self,
        _dev_idx: i32,
        action: PowerSaveAction,
        ownership: &crate::power_save::PowerSaveOwnership,
    ) -> Option<Result<(), PowerSaveError>> {
        Some(match action {
            PowerSaveAction::Lock(_) => ownership.lock_with(self.stop, || self.switch(action)),
            PowerSaveAction::Release => ownership.release_with(|| self.switch(action)),
        })
    }

    fn poll(&mut self, _dev_idx: i32) -> Option<(PowerSaveAction, Result<(), PowerSaveError>)> {
        None
    }
}

/// Logs one `--power-save` transition. Repeated release failures are logged on the first and
/// then every 30th in a row (the release is retried every poll).
fn report_power_save_event(dev_idx: i32, pci: &str, hooks: bool, ev: &PowerSaveEvent) {
    let tag = format!("[watchdog][gpu={dev_idx} pci={pci}] power-save:");
    match ev {
        PowerSaveEvent::Started(PowerSaveAction::Lock(mhz)) => println!(
            "{tag} display off for 8 s, running power_save_on_cmd (expects about {mhz} MHz memory)"
        ),
        PowerSaveEvent::Started(PowerSaveAction::Release) => {
            println!("{tag} display on or unknown, running power_save_off_cmd")
        }
        PowerSaveEvent::Locked(mhz) if hooks => {
            println!("{tag} power_save_on_cmd done (P3 target {mhz} MHz)")
        }
        PowerSaveEvent::Locked(mhz) => {
            println!("{tag} display is off, memory clock locked at {mhz} MHz (P3)")
        }
        PowerSaveEvent::LockFailed { error, retry_in } => match retry_in {
            None => eprintln!("{tag} {error}; power-save is off for this GPU"),
            Some(d) => {
                let undo = if error.may_have_applied() {
                    " (running power_save_off_cmd first, in case it half-applied)"
                } else {
                    ""
                };
                eprintln!(
                    "{tag} lock failed ({error}); retrying in {} s{undo}",
                    d.as_secs()
                )
            }
        },
        PowerSaveEvent::Released if hooks => println!("{tag} power_save_off_cmd done"),
        PowerSaveEvent::Released => println!("{tag} memory clock lock released"),
        PowerSaveEvent::ReleaseFailed { error, consecutive } => {
            if *consecutive == 1 || consecutive % 30 == 0 {
                eprintln!(
                    "{tag} release failed ({error}); still held, retrying every poll ({consecutive} in a row)"
                );
            }
        }
        PowerSaveEvent::SmClockAboveCeiling {
            released: true,
            detail,
        } => eprintln!(
            "{tag} {detail}; releasing the P3 memory lock, power-save is refused for this GPU for the rest of the run (your own tune is not changed)"
        ),
        PowerSaveEvent::SmClockAboveCeiling {
            released: false,
            detail,
        } => eprintln!("{tag} warning: {detail}"),
        PowerSaveEvent::Readback { mismatch, detail } => {
            if *mismatch {
                eprintln!("{tag} warning: {detail}");
            } else {
                println!("{tag} {detail}");
            }
        }
    }
}

pub fn spawn_watchdog(
    cfg: WatchdogConfig,
    store: TelemetryStore,
    controls: HashMap<i32, GpuWatchdogControls>,
    stop: Arc<AtomicBool>,
    fatal: FatalExitSignal,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("fp8-watchdog".into())
        .spawn(move || {
            let nvml = NvmlSession::shared();
            let mut nvml_handles: HashMap<i32, NvmlGpuHandle> = HashMap::new();
            if let Some(ref session) = nvml {
                for (&dev_idx, ctrl) in &controls {
                    if ctrl.pci_bus_id.is_empty() {
                        continue;
                    }
                    match session.device_by_pci_bus_id(&ctrl.pci_bus_id) {
                        Ok(h) => {
                            nvml_handles.insert(dev_idx, h);
                        }
                        Err(rc) if rc == NVML_ERROR_GPU_IS_LOST || rc == NVML_ERROR_RESET_REQUIRED => {
                            let msg = format!(
                                "GPU [{dev_idx}] (pci={}) reported NVML_ERROR_GPU_IS_LOST (rc={rc}) during watchdog bind",
                                ctrl.pci_bus_id
                            );
                            fatal!("[watchdog] FATAL: {msg}");
                            fatal.trigger(&stop, msg);
                            return;
                        }
                        Err(_) => {}
                    }
                }
            }

            let own_pid = std::process::id();
            let base_tick_ms = cfg.check_interval_ms.clamp(100, NVML_FAST_POLL_HOT_MS);
            let slow_interval = Duration::from_millis(NVML_SLOW_POLL_MS);
            let resume_cooldown = Duration::from_secs(cfg.yield_resume_secs);
            let yield_share_clamped = cfg.yield_share.clamp(1, 100);
            let mut yield_trackers: HashMap<i32, AutoYieldTracker> = HashMap::new();
            let mut proc_util_last_ts: HashMap<i32, u64> = HashMap::new();
            // QW1 --yield-on-load: own trackers and NVML sample cursors, independent of auto-yield.
            let mut load_trackers: HashMap<i32, AutoYieldTracker> = HashMap::new();
            let mut load_util_last_ts: HashMap<i32, u64> = HashMap::new();
            let mut pacing_caps: HashMap<i32, u32> = HashMap::new();
            let mut thermal_vf_deraters = cfg.per_gpu_thermal_vf.clone();
            let mut power_save = cfg.per_gpu_power_save.clone();
            let mut oq043_guards = cfg.per_gpu_oq043.clone();
            // Hook route: one background thread runs the hooks (5 s timeout each), so a stalled
            // `lact` can never hold up this loop. If it cannot start, power-save stays off: the
            // hooks are never replaced by direct NVML writes (single writer).
            let mut hook_executor = match &cfg.power_save_hooks {
                Some(hooks) if !power_save.is_empty() => {
                    let gpus = power_save
                        .iter()
                        .filter_map(|(&dev, ps)| {
                            controls
                                .get(&dev)
                                .map(|c| (dev, (c.pci_bus_id.clone(), ps.target_mhz())))
                        })
                        .collect();
                    match HookExecutor::spawn(
                        hooks.clone(),
                        gpus,
                        Arc::clone(&stop),
                        run_hook,
                        POWER_SAVE_HOOK_TIMEOUT,
                    ) {
                        Ok(ex) => Some(ex),
                        Err(e) => {
                            warn!(
                                "[watchdog] power-save: cannot start the hook thread ({e}); power-save is off"
                            );
                            power_save.clear();
                            None
                        }
                    }
                }
                _ => None,
            };
            // Split-cadence NVML tracking per GPU.
            let mut last_fast_poll: HashMap<i32, Instant> = HashMap::new();
            let mut last_slow_poll: HashMap<i32, Instant> = HashMap::new();
            let mut cached_temp_c: HashMap<i32, f64> = HashMap::new();
            let mut cached_display_active: HashMap<i32, Option<bool>> = HashMap::new();
            let mut cached_vram_free: HashMap<i32, Option<u64>> = HashMap::new();
            let mut cached_graphics_procs: HashMap<i32, Vec<NvmlProcessEntry>> = HashMap::new();
            let mut cached_compute_procs: HashMap<i32, Vec<NvmlProcessEntry>> = HashMap::new();
            // Tracks consecutive missed temperature polls per GPU for fail-safe thermal derating (L5).
            let mut missed_temp_polls: HashMap<i32, u32> = HashMap::new();
            // Tracks monotonic progress per GPU: (last_seen_heartbeat_unix_s, last_progress_instant) (L19).
            let mut hb_progress: HashMap<i32, (u64, Instant)> = HashMap::new();

            // Tracks Stage-1 reset state per GPU: (heartbeat_unix_s_at_reset, triggered_instant).
            let mut stage1_resets: HashMap<i32, (u64, Instant)> = HashMap::new();
            let step = Duration::from_millis(100);

            while !stop.load(Ordering::Relaxed) {
                // Defer initial poll slightly so startup never contends with CUDA init.
                let mut waited = 0u64;
                while waited < base_tick_ms && !stop.load(Ordering::Relaxed) {
                    thread::sleep(step);
                    waited += 100;
                }
                if stop.load(Ordering::Relaxed) {
                    break;
                }

                let tick_now = Instant::now();

                // 1. Split-cadence telemetry via shared NVML singleton bound by PCI Bus ID:
                //    - Fast tier (1.0s; 0.5s when temp >= max_temp - 5C): temp, power, SM clk, throttle, fan
                //    - Slow tier (4.0s; 1.0s while `--power-save` holds a lock): display_active, VRAM,
                //      mem clk, ECC, and (ONLY if auto_yield != Off and display_active != Some(false))
                //      running process tables.
                let mut polled_via_nvml = HashMap::new();
                if let Some(ref session) = nvml {
                    for (&dev_idx, handle) in &nvml_handles {
                        let Some(ctrl) = controls.get(&dev_idx) else {
                            continue;
                        };
                        if ctrl.quarantined.load(Ordering::Acquire) {
                            polled_via_nvml.insert(dev_idx, true);
                            continue;
                        }
                        let gpu_max_temp = cfg
                            .per_gpu_max_temp_c
                            .get(&dev_idx)
                            .copied()
                            .unwrap_or(cfg.max_temp_c);
                        let fast_due = last_fast_poll
                            .get(&dev_idx)
                            .is_none_or(|t| {
                                tick_now.saturating_duration_since(*t)
                                    >= fast_tier_poll_interval(cached_temp_c.get(&dev_idx).copied(), gpu_max_temp)
                            });
                        if !fast_due {
                            polled_via_nvml.insert(dev_idx, true);
                            continue;
                        }

                        last_fast_poll.insert(dev_idx, tick_now);
                        let fast = session.poll_device_fast(handle);
                        if fast.gpu_lost {
                            let msg = format!(
                                "GPU [{dev_idx}] (pci={}) reported NVML_ERROR_GPU_IS_LOST",
                                fast.pci_bus_id
                            );
                            fatal!("[watchdog] FATAL: {msg}");
                            fatal.trigger(&stop, msg);
                            return;
                        }
                        if let Some(t) = fast.temp_c {
                            cached_temp_c.insert(dev_idx, t);
                            if let Some(derater) = thermal_vf_deraters.get_mut(&dev_idx)
                                && let Some(target_off) = {
                                    derater.rebase(
                                        ctrl.vf_backed_off_offset_mhz.load(Ordering::Acquire),
                                    );
                                    derater.update(t)
                                }
                            {
                                match session.set_core_clock_offset_mhz(handle, target_off) {
                                    Ok(()) => {
                                        warn!(
                                            "[watchdog][gpu={dev_idx} pci={}] THERMAL V/F DERATE: temp={t:.1}C (cal={:.1}C, steps={}) -> core_offset={target_off:+} MHz",
                                            ctrl.pci_bus_id,
                                            derater.calibrated_temp_c,
                                            derater.active_steps
                                        );
                                        store.update_gpu(dev_idx, |g| {
                                            g.core_offset_mhz = Some(target_off);
                                        });
                                        if let Some(oq) = oq043_guards.get_mut(&dev_idx) {
                                            oq.update_applied_offset(target_off);
                                        }
                                    }
                                    Err(rc) => {
                                        warn!(
                                            "[watchdog][gpu={dev_idx} pci={}] warning: thermal V/f derate to {target_off:+} MHz failed (rc={rc})",
                                            ctrl.pci_bus_id
                                        );
                                    }
                                }
                            }
                        }

                        // OQ-043 runtime full-SM-lock tightener: reuses the fast-poll SM clock
                        // sample (zero extra NVML reads) and tightens only when loaded median
                        // falls > 45 MHz below an owned full lock under offset > +210 MHz.
                        if let Some(oq) = oq043_guards.get_mut(&dev_idx) {
                            let backed_off = ctrl.vf_backed_off_offset_mhz.load(Ordering::Acquire);
                            if backed_off != i32::MAX {
                                oq.update_applied_offset(backed_off);
                            }
                            let backed_off_clk =
                                ctrl.vf_backed_off_clock_mhz.load(Ordering::Acquire);
                            if backed_off_clk != 0 {
                                oq.lower_active_lock(backed_off_clk);
                            }
                            let is_loaded = ctrl.mining_active.load(Ordering::Acquire);
                            if let Some(action) =
                                oq.observe_sm_clock(tick_now, is_loaded, fast.sm_clock_mhz)
                            {
                                match action {
                                    Oq043Action::TightenLock { new_lock_mhz, .. } => {
                                        match session.set_gpu_locked_clocks(
                                            handle,
                                            new_lock_mhz,
                                            new_lock_mhz,
                                        ) {
                                            Ok(()) => {
                                                oq.confirm_tightened(new_lock_mhz);
                                                if let Some(ref sink) = cfg.oq043_tighten_sink {
                                                    sink.notify(dev_idx, new_lock_mhz);
                                                }
                                                eprintln!("{}", action.format_log_line());
                                            }
                                            Err(rc) => {
                                                warn!(
                                                    "[OQ-043][gpu={dev_idx} pci={}] warning: failed to tighten full SM lock to {new_lock_mhz} MHz (NVML rc={rc})",
                                                    ctrl.pci_bus_id
                                                );
                                            }
                                        }
                                    }
                                    Oq043Action::LogInactiveOnce(_) => {
                                        eprintln!("{}", action.format_log_line());
                                    }
                                }
                            }
                        }

                        // `--power-save` holding a lock: display on the 1 s fast tier (P3.3).
                        let gpu_slow_interval = if power_save
                            .get(&dev_idx)
                            .is_some_and(PowerSaveMemLock::wants_fast_display_poll)
                        {
                            Duration::from_millis(NVML_FAST_POLL_NORMAL_MS)
                        } else {
                            slow_interval
                        };
                        let slow_due = last_slow_poll.get(&dev_idx).is_none_or(|t| {
                            tick_now.saturating_duration_since(*t) >= gpu_slow_interval
                        });
                        let slow_opt = if slow_due {
                            last_slow_poll.insert(dev_idx, tick_now);
                            let known_disp = cached_display_active.get(&dev_idx).copied().flatten();
                            let query_procs = should_query_nvml_processes(
                                known_disp,
                                cfg.auto_yield != AutoYieldMode::Off,
                            ) || cfg.yield_on_load;
                            let slow = session.poll_device_slow(handle, query_procs);
                            if slow.gpu_lost {
                                let msg = format!(
                                    "GPU [{dev_idx}] (pci={}) reported NVML_ERROR_GPU_IS_LOST",
                                    fast.pci_bus_id
                                );
                                fatal!("[watchdog] FATAL: {msg}");
                                fatal.trigger(&stop, msg);
                                return;
                            }
                            cached_display_active.insert(dev_idx, slow.display_active);
                            cached_vram_free.insert(dev_idx, slow.vram_free_bytes);
                            if query_procs {
                                cached_graphics_procs.insert(dev_idx, slow.graphics_processes.clone());
                                cached_compute_procs.insert(dev_idx, slow.compute_processes.clone());
                            } else {
                                cached_graphics_procs.remove(&dev_idx);
                                cached_compute_procs.remove(&dev_idx);
                            }
                            Some(slow)
                        } else {
                            None
                        };

                        // `--power-save`: collect a finished hook, start the next lock or
                        // release on a display sample, read the clocks back after a transition.
                        if let Some(ps) = power_save.get_mut(&dev_idx) {
                            if ctrl.power_save_canary_fault.swap(false, Ordering::AcqRel)
                                && ps.on_canary_fault()
                            {
                                warn!(
                                    "[watchdog][gpu={dev_idx} pci={}] power-save: SDC canary fault while P3 is held; releasing it and turning power-save off for this run (your own tune is not changed)",
                                    ctrl.pci_bus_id
                                );
                            }
                            let mut nvml_route = NvmlPowerSave {
                                session,
                                handle,
                                stop: &stop,
                                sm_full_lock_mhz: ps.sm_full_lock_mhz(),
                                sm_always_full: ps.sm_always_full(),
                                target_mhz: ps.target_mhz(),
                                pci_bus_id: &ctrl.pci_bus_id,
                                override_external_vf: ps.override_external_vf(),
                            };
                            let actuator: &mut dyn PowerSaveActuator = match hook_executor.as_mut() {
                                Some(hooks) => hooks,
                                None => &mut nvml_route,
                            };
                            let display = slow_opt.as_ref().map(|s| s.display_active);
                            let mut events = ps.step(dev_idx, display, tick_now, actuator);
                            if let Some(ref slow) = slow_opt {
                                events.extend(ps.observe_clocks(
                                    tick_now,
                                    slow.mem_clock_mhz,
                                    fast.sm_clock_mhz,
                                ));
                            }
                            // Read-back SM-clock guard: P3 above the ceiling loses TH/s and TH/W.
                            events.extend(ps.observe_sm_clock(tick_now, fast.sm_clock_mhz));
                            for ev in &events {
                                report_power_save_event(dev_idx, &ctrl.pci_bus_id, ps.uses_hooks(), ev);
                                // Layer A all-SM canary within one burst of the memory retrain.
                                if ev.wants_canary() {
                                    ctrl.canary_requested.store(true, Ordering::Release);
                                }
                            }
                            let (ps_state, ps_reason) = ps.state();
                            store.update_gpu(dev_idx, |g| {
                                g.power_save_state = ps_state.as_str().into();
                                g.power_save_reason = ps_reason;
                            });
                        }

                        let mut thermal_cap = 100u32;
                        let mut auto_yield_state = if cfg.auto_yield == AutoYieldMode::Off {
                            "off".to_string()
                        } else {
                            "active".to_string()
                        };

                        if let Some(temp_c) = fast.temp_c {
                            missed_temp_polls.insert(dev_idx, 0);
                            thermal_cap =
                                apply_thermal_governor(dev_idx, ctrl, temp_c, gpu_max_temp);
                        } else {
                            let misses = missed_temp_polls.entry(dev_idx).or_insert(0);
                            *misses = misses.saturating_add(1);
                            if *misses >= 3 {
                                if *misses == 3 {
                                    warn!(
                                        "[watchdog][gpu={dev_idx} pci={}] WARNING: temperature sensor unavailable for {} polls — fail-safe derate to 50%",
                                        ctrl.pci_bus_id, *misses
                                    );
                                }
                                ctrl.thermal_cap_pct.store(50, Ordering::Release);
                                thermal_cap = 50;
                            }
                        }

                        // NVML process-aware desktop auto-yield + frame-aware pacing (display-active GPUs only).
                        let cur_display_active = cached_display_active.get(&dev_idx).copied().flatten();
                        if cfg.auto_yield != AutoYieldMode::Off
                            && cur_display_active == Some(true)
                        {
                            // Strictly skipped on headless GPUs (`display_active != Some(true)` -> 0 overhead).
                            let last_ts = proc_util_last_ts.entry(dev_idx).or_insert(0);
                            let ext_util = session.external_process_max_util(handle, own_pid, last_ts);

                            let gprocs = cached_graphics_procs
                                .get(&dev_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let cprocs = cached_compute_procs
                                .get(&dev_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let vram_free = cached_vram_free.get(&dev_idx).copied().flatten();
                            let busy = detect_external_gpu_busy(
                                own_pid,
                                gprocs,
                                cprocs,
                                vram_free,
                                cfg.vram_reserve_mb,
                                process_name_for_pid,
                            );
                            let tracker = yield_trackers.entry(dev_idx).or_default();
                            let (yielded, changed) =
                                tracker.update(busy, tick_now, resume_cooldown);

                            if yielded {
                                match cfg.auto_yield {
                                    AutoYieldMode::Throttle => {
                                        ctrl.yield_released.store(false, Ordering::Release);
                                        ctrl.yield_cap_pct
                                            .store(yield_share_clamped, Ordering::Release);
                                        ctrl.burst_cap_ms
                                            .store(DESKTOP_IDLE_BURST_CAP_MS, Ordering::Release);
                                        pacing_caps.insert(dev_idx, yield_share_clamped);
                                        auto_yield_state = "throttled".to_string();
                                        if changed {
                                            warn!(
                                                "[watchdog][gpu={dev_idx} pci={}] AUTO-YIELD THROTTLE -> {}% ({})",
                                                ctrl.pci_bus_id,
                                                yield_share_clamped,
                                                tracker.last_reason.as_deref().unwrap_or("busy")
                                            );
                                        }
                                    }
                                    AutoYieldMode::Release => {
                                        ctrl.yield_cap_pct.store(100, Ordering::Release);
                                        ctrl.yield_released.store(true, Ordering::Release);
                                        ctrl.burst_cap_ms.store(0, Ordering::Release);
                                        ctrl.trigger_abort();
                                        auto_yield_state = "released".to_string();
                                        if changed {
                                            warn!(
                                                "[watchdog][gpu={dev_idx} pci={}] AUTO-YIELD RELEASE -> freeing 100% VRAM ({})",
                                                ctrl.pci_bus_id,
                                                tracker.last_reason.as_deref().unwrap_or("busy")
                                            );
                                        }
                                    }
                                    AutoYieldMode::Off => {}
                                }
                            } else {
                                ctrl.yield_released.store(false, Ordering::Release);
                                if changed {
                                    match cfg.auto_yield {
                                        AutoYieldMode::Throttle => warn!(
                                            "[watchdog][gpu={dev_idx} pci={}] AUTO-YIELD RESUME -> frame-aware pacing (after {}s cooldown)",
                                            ctrl.pci_bus_id, cfg.yield_resume_secs
                                        ),
                                        AutoYieldMode::Release => warn!(
                                            "[watchdog][gpu={dev_idx} pci={}] AUTO-YIELD RESUME -> reallocating VRAM with soft-ramp (after {}s cooldown)",
                                            ctrl.pci_bus_id, cfg.yield_resume_secs
                                        ),
                                        AutoYieldMode::Off => {}
                                    }
                                }
                                let prev_cap = pacing_caps.get(&dev_idx).copied().unwrap_or(100);
                                let (next_cap, burst_ms) = match ext_util {
                                    Some(u) => compute_frame_aware_pacing(u, prev_cap),
                                    None => (100, DESKTOP_IDLE_BURST_CAP_MS),
                                };
                                pacing_caps.insert(dev_idx, next_cap);
                                ctrl.yield_cap_pct.store(next_cap, Ordering::Release);
                                ctrl.burst_cap_ms.store(burst_ms, Ordering::Release);
                                auto_yield_state = if next_cap < 100 {
                                    format!("pacing({next_cap}%)")
                                } else {
                                    "active".to_string()
                                };
                            }
                        } else if cfg.auto_yield != AutoYieldMode::Off {
                            // Clear any stale yield throttle/release/burst cap if display turned off (L6).
                            ctrl.yield_cap_pct.store(100, Ordering::Release);
                            ctrl.yield_released.store(false, Ordering::Release);
                            ctrl.burst_cap_ms.store(0, Ordering::Release);
                            yield_trackers.remove(&dev_idx);
                            pacing_caps.remove(&dev_idx);
                            proc_util_last_ts.remove(&dev_idx);
                            auto_yield_state = "active".to_string();
                        }

                        // QW1 --yield-on-load: publish whether something else uses this GPU, with
                        // the same yield_resume_secs cooldown as auto-yield before it counts as free.
                        if cfg.yield_on_load {
                            let last_ts = load_util_last_ts.entry(dev_idx).or_insert(0);
                            let ext_util = session.external_process_max_util(handle, own_pid, last_ts);
                            let gprocs = cached_graphics_procs
                                .get(&dev_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let cprocs = cached_compute_procs
                                .get(&dev_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let vram_free = cached_vram_free.get(&dev_idx).copied().flatten();
                            let busy = detect_external_gpu_busy(
                                own_pid,
                                gprocs,
                                cprocs,
                                vram_free,
                                cfg.vram_reserve_mb,
                                process_name_for_pid,
                            );
                            let first = !load_trackers.contains_key(&dev_idx);
                            let tracker = load_trackers.entry(dev_idx).or_default();
                            let (loaded, changed) = tracker.update(
                                external_load_reason(busy, ext_util),
                                tick_now,
                                resume_cooldown,
                            );
                            ctrl.ext_gpu_load.store(loaded, Ordering::Release);
                            if changed || first {
                                warn!(
                                    "[watchdog][gpu={dev_idx} pci={}] yield-on-load: {} -> inter-burst yield {}",
                                    ctrl.pci_bus_id,
                                    tracker.last_reason.as_deref().unwrap_or("no other GPU load"),
                                    if loaded { "on" } else { "off (2-deep queue)" }
                                );
                            }
                        }

                        store.update_gpu(dev_idx, |g| {
                            g.power_w = fast.power_w;
                            g.temp_c = fast.temp_c;
                            g.sm_clock_mhz = fast.sm_clock_mhz;
                            g.fan_pct = fast.fan_pct;
                            g.throttle_reasons = fast.throttle_reasons;
                            g.throttle_decoded = fast
                                .throttle_reasons
                                .map(crate::power_metrics::decode_throttle_reasons);
                            if let Some(ref slow) = slow_opt {
                                g.mem_clock_mhz = slow.mem_clock_mhz;
                                g.vram_used_mib = slow
                                    .vram_used_bytes
                                    .map(|b| b as f64 / (1024.0 * 1024.0));
                                g.vram_free_mib = slow
                                    .vram_free_bytes
                                    .map(|b| b as f64 / (1024.0 * 1024.0));
                                g.display_active = slow.display_active;
                                g.ecc_uncorrected = slow.ecc_uncorrected;
                            }
                            g.thermal_cap_pct = thermal_cap;
                            g.auto_yield_state = auto_yield_state;
                            g.tflops_per_watt = match fast.power_w {
                                Some(p) if p > 0.0 && g.effective_tflops > 0.0 => {
                                    Some(g.effective_tflops / p)
                                }
                                _ => None,
                            };
                            g.pj_per_mac = fast.power_w.and_then(|p| {
                                crate::power_metrics::compute_pj_per_mac(p, g.effective_tflops)
                            });
                            g.peak_pct_at_clk = fast.sm_clock_mhz.and_then(|c| {
                                crate::power_metrics::compute_fp8_peak_pct_at_clk(
                                    g.sm_count,
                                    f64::from(c),
                                    g.effective_tflops,
                                )
                            });
                        });
                        polled_via_nvml.insert(dev_idx, true);
                    }
                }

                // 2. Fallback to `nvidia-smi` (throttled >= 5s inside `poll_nvidia_smi_stats`)
                //    matched strictly on PCI Bus ID only for non-quarantined GPUs lacking NVML.
                let need_smi = controls.iter().any(|(dev_idx, ctrl)| {
                    !ctrl.quarantined.load(Ordering::Acquire)
                        && !polled_via_nvml.contains_key(dev_idx)
                });
                if need_smi {
                    let samples = poll_nvidia_smi_stats();
                    let by_pci: HashMap<&str, _> = samples
                        .iter()
                        .map(|s| (s.pci_bus_id.as_str(), s))
                        .collect();
                    for (&dev_idx, ctrl) in &controls {
                        if polled_via_nvml.contains_key(&dev_idx)
                            || ctrl.quarantined.load(Ordering::Acquire)
                        {
                            continue;
                        }
                        if let Some(s) = by_pci.get(ctrl.pci_bus_id.as_str()) {
                            missed_temp_polls.insert(dev_idx, 0);
                            let gpu_max_temp = cfg
                                .per_gpu_max_temp_c
                                .get(&dev_idx)
                                .copied()
                                .unwrap_or(cfg.max_temp_c);
                            let thermal_cap =
                                apply_thermal_governor(dev_idx, ctrl, s.temp_c, gpu_max_temp);
                            store.update_gpu(dev_idx, |g| {
                                g.power_w = Some(s.power_w);
                                g.temp_c = Some(s.temp_c);
                                g.sm_clock_mhz = Some(s.sm_clock_mhz);
                                g.mem_clock_mhz = Some(s.mem_clock_mhz);
                                g.fan_pct = s.fan_pct;
                                g.thermal_cap_pct = thermal_cap;
                                g.tflops_per_watt = if s.power_w > 0.0 && g.effective_tflops > 0.0 {
                                    Some(g.effective_tflops / s.power_w)
                                } else {
                                    None
                                };
                            });
                        } else {
                            let misses = missed_temp_polls.entry(dev_idx).or_insert(0);
                            *misses = misses.saturating_add(1);
                            if *misses >= 3 {
                                if *misses == 3 {
                                    warn!(
                                        "[watchdog][gpu={dev_idx} pci={}] WARNING: no NVML or nvidia-smi thermal sample for {} polls — fail-safe derate to 50%",
                                        ctrl.pci_bus_id, *misses
                                    );
                                }
                                ctrl.thermal_cap_pct.store(50, Ordering::Release);
                                store.update_gpu(dev_idx, |g| g.thermal_cap_pct = 50);
                            }
                        }
                    }
                }

                // 3. Two-stage heartbeat watchdog (monotonic `Instant`, immune to NTP wall-clock jumps).
                let mono_now = Instant::now();
                for g in store.read_gpus() {
                    let Some(ctrl) = controls.get(&g.device_idx) else {
                        continue;
                    };
                    if g.status == "stopped"
                        || g.status == "faulted"
                        || ctrl.quarantined.load(Ordering::Acquire)
                    {
                        stage1_resets.remove(&g.device_idx);
                        hb_progress.remove(&g.device_idx);
                        continue;
                    }
                    let is_paused = ctrl.thermal_pause.load(Ordering::Relaxed)
                        || ctrl.yield_released.load(Ordering::Relaxed);
                    if is_paused || g.last_heartbeat_unix_s == 0 {
                        stage1_resets.remove(&g.device_idx);
                        hb_progress.insert(g.device_idx, (g.last_heartbeat_unix_s, mono_now));
                        continue;
                    }

                    let entry = hb_progress
                        .entry(g.device_idx)
                        .or_insert((g.last_heartbeat_unix_s, mono_now));
                    if g.last_heartbeat_unix_s != entry.0 {
                        *entry = (g.last_heartbeat_unix_s, mono_now);
                    }

                    // If heartbeat progressed after Stage-1 reset, clear deadlock timer.
                    if let Some(&(hb_at_reset, _)) = stage1_resets.get(&g.device_idx)
                        && g.last_heartbeat_unix_s != hb_at_reset
                    {
                        stage1_resets.remove(&g.device_idx);
                    }

                    let stale_s = mono_now.saturating_duration_since(entry.1).as_secs();

                    if let Some(&(_, triggered_at)) = stage1_resets.get(&g.device_idx) {
                        if triggered_at.elapsed() >= Duration::from_secs(STAGE2_DEADLOCK_GRACE_SECS)
                            || stale_s
                                >= cfg
                                    .stale_heartbeat_secs
                                    .saturating_add(STAGE2_DEADLOCK_GRACE_SECS)
                        {
                            let msg = format!(
                                "GPU [{}] (pci={}) deadlocked: heartbeat stale {}s (>= {}s + {}s past Stage-1 reset)",
                                g.device_idx,
                                ctrl.pci_bus_id,
                                stale_s,
                                cfg.stale_heartbeat_secs,
                                STAGE2_DEADLOCK_GRACE_SECS
                            );
                            fatal!("[watchdog] FATAL: {msg}");
                            fatal.trigger(&stop, msg);
                            return;
                        }
                    } else if stale_s > cfg.stale_heartbeat_secs {
                        ctrl.reset_requested.store(true, Ordering::SeqCst);
                        ctrl.trigger_abort();
                        stage1_resets
                            .insert(g.device_idx, (g.last_heartbeat_unix_s, Instant::now()));
                        warn!(
                            "[watchdog][gpu={} pci={}] STALE HEARTBEAT ({}s > {}s): triggering Stage-1 worker reset",
                            g.device_idx,
                            ctrl.pci_bus_id,
                            stale_s,
                            cfg.stale_heartbeat_secs
                        );
                        store.update_gpu(g.device_idx, |st| {
                            st.watchdog_restarts += 1;
                            st.status = "resetting".into();
                            st.zero_instantaneous_rates();
                        });
                    }
                }
            }
        })
        .expect("spawn watchdog thread")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proportional_thermal_governor_derates_linearly_and_pauses_with_hysteresis() {
        let max_t = 84.0;
        // Below max - 8C (<= 76C): full 100%
        assert_eq!(compute_thermal_governor(70.0, max_t, false), (false, 100));
        assert_eq!(compute_thermal_governor(76.0, max_t, false), (false, 100));
        // Midpoint of [76, 84) at 80C: 100 - 70 * 0.5 = 65%
        assert_eq!(compute_thermal_governor(80.0, max_t, false), (false, 65));
        // Near upper bound (83.9C): clamps near 30%
        let (paused_hi, cap_hi) = compute_thermal_governor(83.9, max_t, false);
        assert!(!paused_hi);
        assert!(cap_hi >= 30 && cap_hi <= 32, "got cap_hi={cap_hi}");
        // At/above 84C: hard pause
        assert_eq!(compute_thermal_governor(84.0, max_t, false), (true, 0));
        assert_eq!(compute_thermal_governor(86.0, max_t, false), (true, 0));
        // While paused: stays paused above max - 6C (78C), resumes at 78C with derated cap
        assert_eq!(compute_thermal_governor(79.0, max_t, true), (true, 0));
        let (paused_res, cap_res) = compute_thermal_governor(78.0, max_t, true);
        assert!(!paused_res);
        assert_eq!(cap_res, 83); // 100 - 70*(2/8) = 82.5 -> 83
        assert_eq!(compute_thermal_governor(75.0, max_t, true), (false, 100));
    }

    /// QW1 --yield-on-load: blocking processes and VRAM pressure count as load, so does any
    /// other process above the idle threshold; unknown utilization fails safe to "loaded".
    #[test]
    fn external_load_reason_fails_safe_and_uses_idle_threshold() {
        assert!(external_load_reason(Some("external GPU app 'x'".into()), Some(0)).is_some());
        assert!(external_load_reason(None, None).is_some());
        assert!(external_load_reason(None, Some(DESKTOP_IDLE_UTIL_THRESHOLD_PCT + 1)).is_some());
        assert_eq!(
            external_load_reason(None, Some(DESKTOP_IDLE_UTIL_THRESHOLD_PCT)),
            None
        );
        assert_eq!(external_load_reason(None, Some(0)), None);
        // The control starts as "loaded", so the configured yield applies until a poll.
        assert!(
            GpuWatchdogControls::new("0000:01:00.0")
                .ext_gpu_load
                .load(Ordering::Acquire)
        );
        assert!(!WatchdogConfig::default().yield_on_load);
    }

    #[test]
    fn auto_yield_ignores_own_pid_and_compositors_and_enforces_cooldown() {
        let own_pid = 4242;
        let procs = vec![
            NvmlProcessEntry {
                pid: own_pid,
                used_gpu_memory_bytes: 1024,
            },
            NvmlProcessEntry {
                pid: 100,
                used_gpu_memory_bytes: 512,
            },
            NvmlProcessEntry {
                pid: 101,
                used_gpu_memory_bytes: 256,
            },
        ];
        let resolver = |pid: u32| match pid {
            100 => Some("kwin_wayland".to_string()),
            101 => Some("Xwayland".to_string()),
            200 => Some("cyberpunk2077".to_string()),
            _ => None,
        };

        // Only self + compositors + plenty of VRAM -> not busy
        assert!(
            detect_external_gpu_busy(
                own_pid,
                &procs,
                &[],
                Some(2048 * 1024 * 1024),
                512,
                resolver
            )
            .is_none()
        );

        // Low VRAM reserve -> busy
        assert!(
            detect_external_gpu_busy(own_pid, &procs, &[], Some(256 * 1024 * 1024), 512, resolver)
                .is_some()
        );

        // External game process -> busy
        let game_procs = vec![NvmlProcessEntry {
            pid: 200,
            used_gpu_memory_bytes: 4096,
        }];
        let reason = detect_external_gpu_busy(
            own_pid,
            &procs,
            &game_procs,
            Some(4096 * 1024 * 1024),
            512,
            resolver,
        );
        assert!(
            reason
                .as_deref()
                .is_some_and(|r| r.contains("cyberpunk2077"))
        );

        // Cooldown hysteresis: stays yielded until yield_resume_secs elapses after busy clears.
        let mut tracker = AutoYieldTracker::default();
        let t0 = Instant::now();
        let cooldown = Duration::from_secs(15);
        assert_eq!(
            tracker.update(Some("game".into()), t0, cooldown),
            (true, true)
        );
        assert_eq!(
            tracker.update(None, t0 + Duration::from_secs(10), cooldown),
            (true, false)
        );
        assert_eq!(
            tracker.update(None, t0 + Duration::from_secs(15), cooldown),
            (false, true)
        );
    }

    #[test]
    fn frame_aware_desktop_pacing_caps_bursts_and_scales_proportionally_with_smooth_decay() {
        // Idle desktop (<= 2%): full 100% duty cycle (zero idle sleep) with 4 ms burst cap.
        assert_eq!(compute_frame_aware_pacing(0, 100), (100, 4));
        assert_eq!(compute_frame_aware_pacing(2, 100), (100, 4));

        // Active compositor/video (15% util -> 100 - 30 = 70%; 50% util -> 100 - 80 = 20%).
        assert_eq!(compute_frame_aware_pacing(15, 100), (70, 4));
        assert_eq!(compute_frame_aware_pacing(50, 70), (20, 4));
        assert_eq!(compute_frame_aware_pacing(90, 20), (20, 4));

        // Smooth decay back to 100% once idle.
        let mut cap = 20u32;
        let mut steps = Vec::new();
        while cap < 100 {
            let (next, burst) = compute_frame_aware_pacing(1, cap);
            assert_eq!(burst, 4);
            assert!(next > cap);
            cap = next;
            steps.push(cap);
        }
        assert_eq!(steps, vec![40, 60, 80, 100]);
    }

    #[test]
    fn fast_tier_poll_interval_speeds_up_within_5c_of_thermal_limit() {
        assert_eq!(
            fast_tier_poll_interval(None, 84.0),
            Duration::from_millis(1000)
        );
        assert_eq!(
            fast_tier_poll_interval(Some(78.9), 84.0),
            Duration::from_millis(1000)
        );
        assert_eq!(
            fast_tier_poll_interval(Some(79.0), 84.0),
            Duration::from_millis(500)
        );
        assert_eq!(
            fast_tier_poll_interval(Some(83.5), 84.0),
            Duration::from_millis(500)
        );
    }

    #[test]
    fn thermal_vf_derater_steps_down_15mhz_per_10c_with_3c_hysteresis() {
        let mut d = ThermalVfDerater::new(180, 60.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        // Below calibrated + 10C -> no change
        assert_eq!(d.update(65.0), None);
        assert_eq!(d.update(69.9), None);
        // +10C -> step 1 (-15 MHz = +165 MHz)
        assert_eq!(d.update(70.0), Some(165));
        assert_eq!(d.active_steps, 1);
        // Still above release threshold (70 - 3 = 67C) -> stays at step 1
        assert_eq!(d.update(68.0), None);
        assert_eq!(d.update(67.1), None);
        // +21C -> step 2 (-30 MHz = +150 MHz)
        assert_eq!(d.update(81.0), Some(150));
        assert_eq!(d.active_steps, 2);
        // Drops to 77C (<= 80 - 3) -> steps back to 1 (+165 MHz)
        assert_eq!(d.update(77.0), Some(165));
        assert_eq!(d.active_steps, 1);
        // Drops to 67C (<= 70 - 3) -> steps back to 0 (+180 MHz)
        assert_eq!(d.update(67.0), Some(180));
        assert_eq!(d.active_steps, 0);

        // Autotune scope: a base above the +210 MHz cap is held at the cap (H1).
        let mut capped = ThermalVfDerater::new(360, 60.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(capped.base_offset_mhz, 210);
        assert_eq!(capped.update(70.0), Some(195));
        assert_eq!(capped.update(60.0), Some(210));

        // Floor clamping
        let mut low = ThermalVfDerater::new(15, 50.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(low.update(80.0), Some(0));
    }

    /// Audit L3: an SDC backoff while already thermally derated (base 210, one step -> 195,
    /// backoff to 180) must not raise the offset above 180 on cooling, and must not take an
    /// extra -15 MHz on further heating (one more step is 165, not 150). The watchdog calls
    /// `rebase` on every fast poll, so it must be idempotent.
    /// Widened band: the derater keeps a +480 base under a +600 cap (never collapses to +210),
    /// steps -15 MHz per +6 °C with 2.5 °C hysteresis, and still never exceeds the cap.
    #[test]
    fn thermal_derater_widened_band_uses_6c_steps_and_the_gpu_cap() {
        let mut d = ThermalVfDerater::new(480, 50.0, 0, 600);
        assert_eq!(d.base_offset_mhz, 480);
        assert_eq!(d.update(55.9), None);
        assert_eq!(d.update(56.0), Some(465));
        assert_eq!(d.update(62.0), Some(450));
        // Release below 50 + 2*6 - 2.5 = 59.5.
        assert_eq!(d.update(59.6), None);
        assert_eq!(d.update(59.5), Some(465));
        let capped = ThermalVfDerater::new(700, 50.0, 0, 540);
        assert_eq!(capped.base_offset_mhz, 540);
        let base = ThermalVfDerater::new(480, 50.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(base.base_offset_mhz, 210, "no widened cap -> +210");
    }

    #[test]
    fn thermal_derater_rebase_while_derated_neither_raises_nor_double_dips() {
        // Heating after the backoff.
        let mut d = ThermalVfDerater::new(210, 55.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        d.rebase(i32::MAX); // no backoff yet
        assert_eq!(d.update(65.0), Some(195));
        for _ in 0..3 {
            d.rebase(180);
        }
        assert_eq!(d.update(75.0), Some(165));
        assert_eq!(d.update(85.0), Some(150));
        // Cooling all the way back never exceeds the backed-off 180.
        let mut writes = Vec::new();
        for half_c in (80..=170).rev() {
            d.rebase(180);
            if let Some(t) = d.update(f64::from(half_c) * 0.5) {
                writes.push(t);
            }
        }
        assert_eq!(writes.last(), Some(&180), "{writes:?}");
        assert!(writes.iter().all(|&t| t <= 180), "{writes:?}");
        // Re-heating from the cool state: one step stays at the 180 ceiling, two steps is 165.
        assert_eq!(d.update(65.0), Some(180));
        assert_eq!(d.update(75.0), Some(165));

        // Cooling directly after the backoff.
        let mut c = ThermalVfDerater::new(210, 55.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(c.update(65.0), Some(195));
        c.rebase(180);
        let t = c.update(50.0).expect("cooling releases the step");
        assert!(t <= 180, "{t}");

        // A later, higher value never raises anything; nothing ever exceeds the +210 cap.
        c.rebase(210);
        c.rebase(i32::MAX);
        for half_c in (80..=200).chain((80..=200).rev()) {
            if let Some(t) = c.update(f64::from(half_c) * 0.5) {
                assert!(t <= 180, "{t}");
            }
        }
        let mut hi = ThermalVfDerater::new(360, 55.0, 0, AUTOTUNE_MAX_CORE_OFFSET_MHZ);
        assert_eq!(hi.update(65.0), Some(195));
        hi.rebase(180);
        assert_eq!(hi.update(75.0), Some(165));
        assert_eq!(hi.update(50.0), Some(180));
        assert!(hi.base_offset_mhz <= AUTOTUNE_MAX_CORE_OFFSET_MHZ);
    }

    /// The direct NVML route keeps the privilege rule: no permission (rc=4) or not supported
    /// (rc=3) is final, anything else is a transient failure that never half-applied.
    #[test]
    fn nvml_power_save_lock_errors_are_refused_or_retried() {
        assert!(matches!(
            nvml_power_save_lock_error(4),
            PowerSaveError::Refused(_)
        ));
        assert!(matches!(
            nvml_power_save_lock_error(3),
            PowerSaveError::Refused(_)
        ));
        let e = nvml_power_save_lock_error(999);
        assert!(matches!(e, PowerSaveError::Failed { .. }) && !e.may_have_applied());
    }

    /// Task 2B probe (driver 620.70.06): a non-root process with ambient `CAP_SYS_ADMIN` still
    /// gets rc=4, so the refusal names root and the hook route, not the capability.
    #[test]
    fn nvml_rc4_refusal_says_root_is_required() {
        let PowerSaveError::Refused(reason) = nvml_power_save_lock_error(4) else {
            panic!("rc=4 must be refused");
        };
        assert!(reason.contains("needs root"), "{reason}");
        assert!(reason.contains("power_save_on_cmd"), "{reason}");
        assert!(!reason.contains("or CAP_SYS_ADMIN"), "{reason}");
    }

    /// OQ-032: the direct `--power-save` route switches memory at core offset 0 with the SM
    /// clock capped, then locks the SM clock (OQ-027) and puts the offset back last.
    #[test]
    fn power_save_switches_memory_at_offset_zero_under_the_cap() {
        use MemSwitchOp::*;
        let (_, ops) =
            power_save_switch_ops(PowerSaveAction::Lock(7001), 1000, Some(2310), 7001, false);
        assert_eq!(
            ops,
            vec![CoreOffset(0), MemLock(7001), SmFull(2310), CoreOffset(1000)]
        );
        let (cur, ops) =
            power_save_switch_ops(PowerSaveAction::Release, 1000, Some(2310), 7001, false);
        assert_eq!(cur.sm, SmLock::Full(2310));
        assert_eq!(
            ops,
            vec![CoreOffset(0), SmCap(2310), MemReset, CoreOffset(1000)]
        );
        // Offset 0 and no SM cap: only the memory write.
        let (_, ops) = power_save_switch_ops(PowerSaveAction::Lock(7001), 0, None, 7001, false);
        assert_eq!(ops, vec![MemLock(7001)]);
        let (_, ops) = power_save_switch_ops(PowerSaveAction::Release, 0, None, 7001, false);
        assert_eq!(ops, vec![MemReset]);
        // `core_clock_lock`: the user's full lock is held outside P3 too, so the switch turns it
        // into a cap for the memory write and back into the full lock after (OQ-032).
        let (cur, ops) =
            power_save_switch_ops(PowerSaveAction::Lock(7001), 900, Some(1942), 7001, true);
        assert_eq!(cur.sm, SmLock::Full(1942));
        assert_eq!(
            ops,
            vec![
                CoreOffset(0),
                SmCap(1942),
                MemLock(7001),
                SmFull(1942),
                CoreOffset(900)
            ]
        );
        let (_, ops) = power_save_switch_ops(PowerSaveAction::Release, 900, Some(1942), 7001, true);
        assert_eq!(
            ops,
            vec![
                CoreOffset(0),
                SmCap(1942),
                MemReset,
                SmFull(1942),
                CoreOffset(900)
            ]
        );
    }
}

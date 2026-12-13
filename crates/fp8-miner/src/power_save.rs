//! `--power-save`: holds a GPU's GDDR7 clock at P3 while its display is known to be off.
//!
//! The state machine is pure (no NVML, no threads) so every transition is unit-tested; the
//! watchdog thread feeds it display samples and executes the actions it returns.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long the display must stay off (wall clock, continuously) before `--power-save` locks
/// the memory clock (Audit L2). Long enough to ride out a DisplayPort 2.1 / DSC connector
/// bounce (~1.7 s) and a display that is only blanking, and independent of the poll cadence.
pub const POWER_SAVE_DISPLAY_OFF_DEBOUNCE: Duration = Duration::from_secs(8);

/// What the watchdog must do to the memory clock lock of a `--power-save` GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerSaveAction {
    /// Lock the GDDR7 clock at this P3 frequency (MHz).
    Lock(u32),
    /// Release the lock (back to the driver's own P1).
    Release,
}

/// Why a power-save lock or release did not take effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PowerSaveError {
    /// Refused for good (no root / `CAP_SYS_ADMIN`, not supported): power-save turns itself off
    /// for this GPU and the reason is shown as `power_save_state = refused`.
    Refused(String),
    /// Failed this time. `maybe_applied` is true when the change may have partly taken effect
    /// (a hook that exited non-zero or timed out), so the miner must still undo it.
    Failed { detail: String, maybe_applied: bool },
    /// The miner is exiting (or the GPU was retired): nothing was written.
    Exiting,
}

impl PowerSaveError {
    /// True when the failed change may still have partly taken effect.
    pub fn may_have_applied(&self) -> bool {
        matches!(
            self,
            Self::Failed {
                maybe_applied: true,
                ..
            }
        )
    }
}

impl std::fmt::Display for PowerSaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(r) => write!(f, "refused: {r}"),
            Self::Failed { detail, .. } => f.write_str(detail),
            Self::Exiting => f.write_str("miner is exiting"),
        }
    }
}

/// Whether the miner itself currently holds a GPU's power-save memory clock lock (Audit M2).
///
/// Shared by the watchdog (which takes and drops the lock), the exit and quarantine restore in
/// `MinerClockGuards`, and the double-signal emergency restore. `owned` is set just before the
/// lock is written and cleared only when the write certainly did not happen or the release is
/// confirmed, so exit releases exactly the GPUs the miner touched and leaves a lock set by
/// another tool alone. Lock, release and the exit path run under one mutex, and the exit path
/// retires the GPU first, so the watchdog can never lock it again after (or during) the exit
/// release. Reads of `owned` never block.
#[derive(Debug, Clone, Default)]
pub struct PowerSaveOwnership {
    owned: Arc<AtomicBool>,
    retired: Arc<AtomicBool>,
    actuation: Arc<Mutex<()>>,
}

impl PowerSaveOwnership {
    pub fn is_owned(&self) -> bool {
        self.owned.load(Ordering::Acquire)
    }

    /// Runs `lock` unless the miner is stopping or this GPU was retired; marks the lock owned
    /// before it is written, and clears that again if the write certainly did not happen.
    pub fn lock_with(
        &self,
        stop: &AtomicBool,
        lock: impl FnOnce() -> Result<(), PowerSaveError>,
    ) -> Result<(), PowerSaveError> {
        let _guard = self.actuation.lock().unwrap_or_else(|e| e.into_inner());
        if self.retired.load(Ordering::Acquire) || stop.load(Ordering::Acquire) {
            return Err(PowerSaveError::Exiting);
        }
        self.owned.store(true, Ordering::Release);
        let res = lock();
        if let Err(e) = &res
            && !e.may_have_applied()
        {
            self.owned.store(false, Ordering::Release);
        }
        res
    }

    /// Runs `release` if the lock is owned; ownership ends only when it succeeds.
    pub fn release_with(
        &self,
        release: impl FnOnce() -> Result<(), PowerSaveError>,
    ) -> Result<(), PowerSaveError> {
        let _guard = self.actuation.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_owned() {
            return Ok(());
        }
        let res = release();
        if res.is_ok() {
            self.owned.store(false, Ordering::Release);
        }
        res
    }

    /// Exit / quarantine path: retires the GPU (no later lock can land), then runs `release`
    /// only if the miner holds the lock. `None` when it did not, so nothing was touched.
    pub fn retire_and_release<E>(
        &self,
        release: impl FnOnce() -> Result<(), E>,
    ) -> Option<Result<(), E>> {
        let _guard = self.actuation.lock().unwrap_or_else(|e| e.into_inner());
        self.retired.store(true, Ordering::Release);
        if !self.is_owned() {
            return None;
        }
        let res = release();
        if res.is_ok() {
            self.owned.store(false, Ordering::Release);
        }
        Some(res)
    }
}

/// Settle window before the memory / SM clocks are read back after a lock or release: a
/// LACT profile switch or NVML lock takes about 1-2 s to show in the clocks.
pub const POWER_SAVE_READBACK_SETTLE: Duration = Duration::from_millis(1500);
/// Read-back tolerance (MHz): LACT and NVML round some memory clocks by a few MHz.
pub const POWER_SAVE_READBACK_TOLERANCE_MHZ: u32 = 16;
/// First retry delay after a lock that failed (not refused); doubles up to the cap.
pub const POWER_SAVE_LOCK_RETRY_BASE: Duration = Duration::from_secs(30);
pub const POWER_SAVE_LOCK_RETRY_MAX: Duration = Duration::from_secs(600);
/// Strict timeout for one `power_save_on_cmd` / `power_save_off_cmd` run.
pub const POWER_SAVE_HOOK_TIMEOUT: Duration = Duration::from_secs(5);

/// `power_save_state`, as `/metrics`, Prometheus and the console show it (proposal P4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerSaveState {
    /// Not configured for this GPU, or turned off for the run.
    Off,
    /// Waiting for the display to be off for 8 s.
    Armed,
    /// The miner holds a direct NVML P3 memory lock.
    Locked,
    /// Refused (no privilege, not supported); the reason says why. Also where a future
    /// operating-point restriction (proposal P2) would park the GPU, with its own reason.
    Refused,
    /// `power_save_on_cmd` ran and `power_save_off_cmd` has not yet been confirmed.
    HookActive,
}

impl PowerSaveState {
    pub const ALL: [Self; 5] = [
        Self::Off,
        Self::Armed,
        Self::Locked,
        Self::Refused,
        Self::HookActive,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Armed => "armed",
            Self::Locked => "locked",
            Self::Refused => "refused",
            Self::HookActive => "hook_active",
        }
    }
}

/// Why the direct NVML route stays off where P3 does not pay (Q5), as measured on an RTX 5090.
/// The 2026-11-28 losses (-8.5 % TH/s at ~1,942 MHz, -18.6 % TH/s and -24 % TH/W uncapped) were
/// P3 under a max-clock cap, not a full SM lock: the L2 clock drops (OQ-027). Under a full lock
/// P3 costs nothing (2026-12-01 M3, internal test notes F1: lock
/// 1,942 0.00 % TH/s, +1.4 % TH/W; lock 2,310 -0.01 % TH/s, +1.3 % TH/W; on the L2-resident
/// shape even 810 costs -0.03..-0.38 % TH/s).
pub const DIRECT_POWER_SAVE_Q5_EVIDENCE: &str = "P3 under a max-clock cap loses 8.5 % TH/s at 1,942 MHz and 18.6 % TH/s / 24 % TH/W uncapped (the L2 clock drops without a full SM lock, OQ-027); under a full lock on an L2-resident shape it costs nothing (lock 1,942: 0.00 % TH/s, +1.4 % TH/W; M3 2026-12-01). Set --core-clock-mhz with the L2-resident shape (every preset on the RTX 5090, --preset efficiency elsewhere), or use --preset efficiency (docs/USER_GUIDE.md)";

/// Q5 gate for the miner's own automatic P3 switch on the direct NVML route (no hooks). It
/// arms with `--preset efficiency`; with the core clock locked at or below the GPU's saved
/// `[xbar].knee_sm_clock_mhz`; or, at any preset, with a core clock configured and an
/// L2-resident (Tier-S) shape (`full_lock_l2_resident`): the direct route holds that clock as a
/// full lock (min = max) while P3 is held, which is where P3 was measured free (M3). Refused
/// without a core clock (P3 under no lock drops the L2 clock, OQ-027) or on a shape that streams
/// B from VRAM. `Err` holds the one reason that is logged and shown with
/// `power_save_state = refused`. The hook route is never gated here: the user's on/off
/// profiles decide the clocks.
pub fn direct_power_save_arm_decision(
    uses_hooks: bool,
    efficiency_preset: bool,
    xbar_knee_sm_clock_mhz: Option<u32>,
    core_clock_lock_mhz: Option<u32>,
    full_lock_l2_resident: bool,
) -> Result<(), String> {
    if uses_hooks || efficiency_preset || (full_lock_l2_resident && core_clock_lock_mhz.is_some()) {
        return Ok(());
    }
    match (xbar_knee_sm_clock_mhz, core_clock_lock_mhz) {
        (Some(knee), Some(lock)) if lock <= knee => Ok(()),
        (Some(knee), lock) => Err(format!(
            "direct NVML power-save needs --preset efficiency or the core clock locked at or below the saved [xbar] knee ({knee} MHz; {}): {DIRECT_POWER_SAVE_Q5_EVIDENCE}",
            match lock {
                Some(l) => format!("core clock lock is {l} MHz"),
                None => "no core clock lock".to_string(),
            }
        )),
        (None, _) => Err(format!(
            "direct NVML power-save needs --preset efficiency, a saved [xbar] knee cap, or a core clock on an L2-resident shape ({}): {DIRECT_POWER_SAVE_Q5_EVIDENCE}",
            match core_clock_lock_mhz {
                None => "no core clock is set".to_string(),
                Some(l) => format!("core clock {l} MHz, but the shape streams B from VRAM"),
            }
        )),
    }
}

/// SM-clock ceiling (MHz) above which the miner's own P3 switch does not pay, when the GPU has
/// no saved `[xbar].knee_sm_clock_mhz`. Between the two measured RTX 5090 points (2026-11-28,
/// P3 vs. P1, `docs/USER_GUIDE.md`): ~1,717 MHz pays (-0.2..-0.5 % TH/s, +1.9..+2.2 % TH/W),
/// ~1,942 MHz loses (-8.5 % TH/s); uncapped (~2,975 MHz) loses 18.6 % TH/s and 24 % TH/W.
pub const POWER_SAVE_P3_DEFAULT_CEILING_MHZ: u32 = 1_800;
/// While P3 is held on the direct route, how long the SM clock must stay above the ceiling
/// (continuously) before the lock is released and power-save refused (e.g. a later LACT
/// profile switch raised the core clock). Shorter excursions (boost blips) are ignored.
pub const POWER_SAVE_SM_ABOVE_CEILING_HOLD: Duration = Duration::from_secs(10);

/// Read-back slack above a full SM lock (NVML reports the locked clock within a few MHz).
pub const POWER_SAVE_FULL_LOCK_SLACK_MHZ: u32 = 15;

/// The P3 SM-clock ceiling for one GPU: its saved `[xbar]` knee (the same source as the Q5
/// gate, `saved_xbar_knee_sm_clock_mhz`), else `POWER_SAVE_P3_DEFAULT_CEILING_MHZ`; raised to
/// a full SM lock armed on an L2-resident shape (`full_lock_mhz`, plus read-back slack), where
/// P3 costs nothing at that clock (M3).
pub fn power_save_p3_sm_ceiling_mhz(
    xbar_knee_sm_clock_mhz: Option<u32>,
    full_lock_mhz: Option<u32>,
) -> u32 {
    let base = xbar_knee_sm_clock_mhz.unwrap_or(POWER_SAVE_P3_DEFAULT_CEILING_MHZ);
    full_lock_mhz.map_or(base, |l| {
        base.max(l.saturating_add(POWER_SAVE_FULL_LOCK_SLACK_MHZ))
    })
}

/// What the read-back SM-clock guard does with one measured SM clock while P3 is held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum P3SmClockVerdict {
    /// At or below the ceiling: P3 pays, keep it.
    Within,
    /// Direct NVML route above the ceiling: release P3 and refuse for the run (the reason).
    Refuse(String),
    /// Hook route above the ceiling: warn only, the user's hook profile owns the clocks.
    Warn(String),
}

/// `1234` -> `"1,234"`.
fn mhz_grouped(v: u32) -> String {
    let digits = v.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Open question (a): the read-back SM-clock guard. `--preset efficiency` (and the Q5 gate)
/// cannot see a LACT or user core-clock cap up front, so the decision uses the measured SM
/// clock: above the ceiling P3 loses TH/s and TH/W. Governs only the miner's own optional P3
/// switch; no user-configured clock or memory setting is ever changed.
pub fn p3_sm_clock_verdict(
    uses_hooks: bool,
    sm_mhz: u32,
    xbar_knee_sm_clock_mhz: Option<u32>,
    full_lock_mhz: Option<u32>,
) -> P3SmClockVerdict {
    let ceiling = power_save_p3_sm_ceiling_mhz(xbar_knee_sm_clock_mhz, full_lock_mhz);
    if sm_mhz <= ceiling {
        return P3SmClockVerdict::Within;
    }
    let source = if ceiling > xbar_knee_sm_clock_mhz.unwrap_or(POWER_SAVE_P3_DEFAULT_CEILING_MHZ) {
        "full SM lock on an L2-resident shape"
    } else if xbar_knee_sm_clock_mhz.is_some() {
        "saved [xbar] knee"
    } else {
        "default"
    };
    let above = format!(
        "SM clock {} MHz is above the P3 ceiling of {} MHz ({source}): P3 there loses TH/s and TH/W (docs/USER_GUIDE.md)",
        mhz_grouped(sm_mhz),
        mhz_grouped(ceiling)
    );
    if uses_hooks {
        P3SmClockVerdict::Warn(format!(
            "{above}; have power_save_on_cmd cap the core clock (e.g. the FP8 Efficiency profile). Left as is: the hook profile owns the clocks"
        ))
    } else {
        P3SmClockVerdict::Refuse(format!(
            "{above}; cap the core clock (e.g. the FP8 Efficiency profile) or use hooks"
        ))
    }
}

/// Lower median of the samples (rounds toward keeping P3; the held check catches the rest).
fn lower_median(samples: &mut [u32]) -> Option<u32> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    Some(samples[(samples.len() - 1) / 2])
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PowerSaveDisabled {
    /// The lock was refused for good; the reason is shown with `refused`.
    Refused(String),
    /// An SDC canary failed while the lock was held: released and off for the run (P3.2).
    CanaryFault,
}

/// What one watchdog step did, for the log and telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PowerSaveEvent {
    /// A lock (or on-hook) was started and is still running (hooks only).
    Started(PowerSaveAction),
    Locked(u32),
    /// The lock did not take effect. `retry_in` is `None` when power-save is off for the run.
    LockFailed {
        error: PowerSaveError,
        retry_in: Option<Duration>,
    },
    Released,
    /// The release did not take effect; it is asked for again on the next poll.
    /// `consecutive` counts failures in a row, so the log can be rate-limited.
    ReleaseFailed {
        error: PowerSaveError,
        consecutive: u32,
    },
    /// Clock read-back after the settle window (`mismatch` = the clocks are not what the
    /// transition should have produced), or a drift of the memory clock while locked.
    Readback {
        mismatch: bool,
        detail: String,
    },
    /// The SM clock is above the P3 ceiling (`p3_sm_clock_verdict`). `released`: direct NVML
    /// route, the lock is being released and power-save is `refused` for the run; otherwise
    /// the hook route, a warning only.
    SmClockAboveCeiling {
        released: bool,
        detail: String,
    },
}

impl PowerSaveEvent {
    /// Whether the memory clock may just have changed, so a Layer A canary should run within
    /// one burst of the retrain (proposal P3.1).
    pub fn wants_canary(&self) -> bool {
        match self {
            Self::Locked(_) | Self::Released => true,
            Self::LockFailed { error, .. } => error.may_have_applied(),
            _ => false,
        }
    }
}

/// Executes power-save actions for the watchdog: a direct NVML lock (inline) or the command
/// hooks (on the hook thread, so a stalled `lact` can never hold up the thermal governor).
pub trait PowerSaveActuator {
    /// Starts `action`. `Some(result)` when it finished inline, `None` when it runs in the
    /// background and its result arrives through `poll`.
    fn start(
        &mut self,
        dev_idx: i32,
        action: PowerSaveAction,
        ownership: &PowerSaveOwnership,
    ) -> Option<Result<(), PowerSaveError>>;
    /// A finished background action for this GPU, if any. Never blocks.
    fn poll(&mut self, dev_idx: i32) -> Option<(PowerSaveAction, Result<(), PowerSaveError>)>;
}

/// `--power-save` for one GPU: holds the GDDR7 clock at P3 while the display is known to be off
/// and releases it as soon as it is not. An automatic tuning feature, so it keeps autotune's
/// memory rules whatever the autotune setting: never below 2,500 MHz, and fail-closed on the
/// display (`None`, an unknown display state, counts as active).
///
/// States: `armed` (unlocked, waiting for 8 s of display off) -> lock started -> `locked` /
/// `hook_active` -> release started (display on or unknown) -> `armed`. A failed release keeps
/// the lock and is retried on every poll; a failed lock backs off (30 s doubling to 10 min); a
/// refused lock ends in `refused` for the run. Every transition waits for the actuator's
/// outcome (`confirm_*` / `*_failed`), and at most one action is in flight.
#[derive(Debug, Clone)]
pub struct PowerSaveMemLock {
    target_mhz: u32,
    hooks: bool,
    locked: bool,
    /// The action the actuator is running (hooks run in the background).
    pending: Option<PowerSaveAction>,
    /// When the display was first seen off in the current unbroken off spell.
    display_off_since: Option<Instant>,
    /// Release even if the display is off: an on-hook that failed may have half-applied.
    force_release: bool,
    disabled: Option<PowerSaveDisabled>,
    lock_failures: u32,
    release_failures: u32,
    retry_after: Option<Instant>,
    last_error: Option<String>,
    readback: Option<(Instant, PowerSaveAction)>,
    drift_reported: bool,
    /// Saved `[xbar].knee_sm_clock_mhz`, the SM-clock ceiling when present.
    xbar_knee_sm_clock_mhz: Option<u32>,
    /// SM-clock guard read-back: due time and the SM samples seen since the lock.
    sm_readback: Option<(Instant, Vec<u32>)>,
    /// While held: when the SM clock was first seen above the ceiling in this spell.
    sm_above_since: Option<Instant>,
    /// The miner-applied core clock cap (MHz) that the direct NVML route turns into a full lock
    /// (min = max) while P3 is held, and back into a cap on release: memory locked without a
    /// full SM lock drops the L2 clock (OQ-027, internal test notes).
    sm_full_lock_mhz: Option<u32>,
    /// `full_clock_lock`: the SM clock is a full lock outside P3 too.
    sm_always_full: bool,
    /// `--override-external-vf`: caller explicitly authorized NVML offset/clock writes over LACT.
    override_external_vf: bool,
    /// Armed with a core clock on an L2-resident shape: that clock (held as a full lock while
    /// P3 is held) raises the read-back ceiling ([`power_save_p3_sm_ceiling_mhz`]).
    full_lock_ceiling_mhz: Option<u32>,
    ownership: PowerSaveOwnership,
}

impl PowerSaveMemLock {
    /// `None` when `target_mhz` is below autotune's 2,500 MHz memory floor.
    pub fn new(target_mhz: u32) -> Option<Self> {
        (target_mhz >= crate::config::AUTOTUNE_MIN_MEM_LOCK_MHZ).then_some(Self {
            target_mhz,
            hooks: false,
            locked: false,
            pending: None,
            display_off_since: None,
            force_release: false,
            disabled: None,
            lock_failures: 0,
            release_failures: 0,
            retry_after: None,
            last_error: None,
            readback: None,
            drift_reported: false,
            xbar_knee_sm_clock_mhz: None,
            sm_readback: None,
            sm_above_since: None,
            sm_full_lock_mhz: None,
            sm_always_full: false,
            override_external_vf: false,
            full_lock_ceiling_mhz: None,
            ownership: PowerSaveOwnership::default(),
        })
    }

    /// Uses `power_save_on_cmd` / `power_save_off_cmd` instead of a direct NVML lock (the
    /// miner then never writes the memory clock itself: one writer, LACT #1128).
    pub fn with_hooks(mut self, hooks: bool) -> Self {
        self.hooks = hooks;
        self
    }

    /// The GPU's saved `[xbar].knee_sm_clock_mhz`: the SM-clock guard's ceiling instead of
    /// `POWER_SAVE_P3_DEFAULT_CEILING_MHZ`.
    pub fn with_xbar_knee(mut self, xbar_knee_sm_clock_mhz: Option<u32>) -> Self {
        self.xbar_knee_sm_clock_mhz = xbar_knee_sm_clock_mhz;
        self
    }

    /// The core clock cap the miner applied for this GPU (`--core-clock-mhz`); the direct NVML route
    /// holds it as a full lock while P3 is held.
    pub fn with_sm_full_lock(mut self, core_clock_cap_mhz: Option<u32>) -> Self {
        self.sm_full_lock_mhz = core_clock_cap_mhz;
        self
    }

    pub fn sm_full_lock_mhz(&self) -> Option<u32> {
        self.sm_full_lock_mhz
    }

    /// The user's core clock is a full lock all the time (`full_clock_lock`): released P3 goes
    /// back to that full lock, not to a cap.
    pub fn with_sm_always_full(mut self, always_full: bool) -> Self {
        self.sm_always_full = always_full;
        self
    }

    pub fn sm_always_full(&self) -> bool {
        self.sm_always_full
    }

    pub fn with_override_external_vf(mut self, override_external_vf: bool) -> Self {
        self.override_external_vf = override_external_vf;
        self
    }

    pub fn override_external_vf(&self) -> bool {
        self.override_external_vf
    }

    /// Core clock (MHz) the GPU was armed with on an L2-resident shape: the read-back guard
    /// allows P3 up to that clock (plus slack) instead of the 1,800 MHz default.
    pub fn with_full_lock_ceiling(mut self, full_lock_mhz: Option<u32>) -> Self {
        self.full_lock_ceiling_mhz = full_lock_mhz;
        self
    }

    /// Parks the GPU in `refused` for the run before anything is locked (the Q5 gate,
    /// `direct_power_save_arm_decision`). The watchdog then never locks it.
    pub fn refused_at_startup(mut self, reason: String) -> Self {
        self.last_error = Some(reason.clone());
        self.disabled = Some(PowerSaveDisabled::Refused(reason));
        self
    }

    pub fn target_mhz(&self) -> u32 {
        self.target_mhz
    }

    pub fn uses_hooks(&self) -> bool {
        self.hooks
    }

    /// The ownership flag shared with the exit restore paths.
    pub fn ownership(&self) -> &PowerSaveOwnership {
        &self.ownership
    }

    #[cfg(test)]
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// Feeds one `display_active` sample; returns the action to start, if any. The state only
    /// changes when the caller reports the outcome (`confirm_*` / `*_failed`), so an action
    /// that did not take effect is asked for again on the next sample.
    pub fn on_display_sample(
        &mut self,
        display_active: Option<bool>,
        now: Instant,
    ) -> Option<PowerSaveAction> {
        let off = display_active == Some(false);
        if off {
            self.display_off_since.get_or_insert(now);
        } else {
            self.display_off_since = None;
        }
        if self.pending.is_some() {
            return None;
        }
        // On, or unknown (fail closed), or a release that must happen anyway: asked for on
        // every sample until it is confirmed (Audit M1).
        if !off || self.force_release || self.disabled.is_some() {
            if self.locked {
                self.pending = Some(PowerSaveAction::Release);
                return Some(PowerSaveAction::Release);
            }
            return None;
        }
        let debounced = self
            .display_off_since
            .is_some_and(|t| now.saturating_duration_since(t) >= POWER_SAVE_DISPLAY_OFF_DEBOUNCE);
        let backoff_over = self.retry_after.is_none_or(|t| now >= t);
        if !self.locked && debounced && backoff_over {
            let action = PowerSaveAction::Lock(self.target_mhz);
            self.pending = Some(action);
            return Some(action);
        }
        None
    }

    /// While the lock is held (or an action runs) the watchdog samples the display on the 1 s
    /// fast tier instead of the 4 s slow tier, so a waking monitor leaves P3 within about
    /// 1-2 s (proposal P3.3).
    pub fn wants_fast_display_poll(&self) -> bool {
        self.locked || self.pending.is_some()
    }

    /// The lock took effect.
    pub fn confirm_locked(&mut self, now: Instant) {
        self.pending = None;
        self.locked = true;
        self.lock_failures = 0;
        self.retry_after = None;
        self.last_error = None;
        self.drift_reported = false;
        self.readback = Some((
            now + POWER_SAVE_READBACK_SETTLE,
            PowerSaveAction::Lock(self.target_mhz),
        ));
        self.sm_readback = Some((now + POWER_SAVE_READBACK_SETTLE, Vec::new()));
        self.sm_above_since = None;
    }

    /// The lock did not take effect. Refused: power-save is off for the run (the NVML route
    /// without root / `CAP_SYS_ADMIN`). Failed: retried after a backoff, and if it may have
    /// half-applied (a hook that exited non-zero or timed out) it is released first. Returns
    /// the retry delay, `None` when there is no retry.
    pub fn lock_failed(&mut self, error: &PowerSaveError, now: Instant) -> Option<Duration> {
        self.pending = None;
        match error {
            PowerSaveError::Refused(reason) => {
                self.locked = false;
                self.disabled = Some(PowerSaveDisabled::Refused(reason.clone()));
                self.last_error = Some(reason.clone());
                None
            }
            PowerSaveError::Exiting => {
                self.locked = false;
                None
            }
            PowerSaveError::Failed {
                detail,
                maybe_applied,
            } => {
                self.lock_failures = self.lock_failures.saturating_add(1);
                let exp = self.lock_failures.saturating_sub(1).min(16);
                let delay = POWER_SAVE_LOCK_RETRY_BASE
                    .saturating_mul(1u32 << exp)
                    .min(POWER_SAVE_LOCK_RETRY_MAX);
                self.retry_after = Some(now + delay);
                self.last_error = Some(detail.clone());
                if *maybe_applied {
                    self.locked = true;
                    self.force_release = true;
                } else {
                    self.locked = false;
                }
                Some(delay)
            }
        }
    }

    /// The release took effect: the driver (or the off profile) manages the memory clock again.
    pub fn confirm_released(&mut self, now: Instant) {
        self.pending = None;
        self.locked = false;
        self.force_release = false;
        self.release_failures = 0;
        self.readback = Some((now + POWER_SAVE_READBACK_SETTLE, PowerSaveAction::Release));
        self.sm_readback = None;
        self.sm_above_since = None;
    }

    /// The release failed: the lock is still held, so the next sample asks for the release
    /// again (Audit M1). Returns how many releases failed in a row.
    pub fn release_failed(&mut self, error: &PowerSaveError) -> u32 {
        self.pending = None;
        self.locked = true;
        self.release_failures = self.release_failures.saturating_add(1);
        self.last_error = Some(error.to_string());
        self.release_failures
    }

    /// Feeds the outcome of `action` to the matching `confirm_*` / `*_failed`.
    pub fn on_outcome(
        &mut self,
        action: PowerSaveAction,
        result: Result<(), PowerSaveError>,
        now: Instant,
    ) -> Option<PowerSaveEvent> {
        match (action, result) {
            (PowerSaveAction::Lock(mhz), Ok(())) => {
                self.confirm_locked(now);
                Some(PowerSaveEvent::Locked(mhz))
            }
            (PowerSaveAction::Lock(_), Err(PowerSaveError::Exiting)) => {
                self.lock_failed(&PowerSaveError::Exiting, now);
                None
            }
            (PowerSaveAction::Lock(_), Err(error)) => {
                let retry_in = self.lock_failed(&error, now);
                Some(PowerSaveEvent::LockFailed { error, retry_in })
            }
            (PowerSaveAction::Release, Ok(())) => {
                self.confirm_released(now);
                Some(PowerSaveEvent::Released)
            }
            (PowerSaveAction::Release, Err(error)) => {
                let consecutive = self.release_failed(&error);
                Some(PowerSaveEvent::ReleaseFailed { error, consecutive })
            }
        }
    }

    /// One watchdog step for this GPU: collect a background action that finished, then, when
    /// the display was sampled this tick (`display_sample`), start the next action.
    pub fn step(
        &mut self,
        dev_idx: i32,
        display_sample: Option<Option<bool>>,
        now: Instant,
        actuator: &mut dyn PowerSaveActuator,
    ) -> Vec<PowerSaveEvent> {
        let mut events = Vec::new();
        if let Some(action) = self.pending
            && let Some((done_action, result)) = actuator.poll(dev_idx)
        {
            debug_assert_eq!(action, done_action);
            events.extend(self.on_outcome(done_action, result, now));
        }
        let next = match display_sample {
            Some(display) => self.on_display_sample(display, now),
            // A release that must happen whatever the display does (canary fault, half-applied
            // on-hook) does not wait for the next display sample.
            None if self.pending.is_none()
                && self.locked
                && (self.force_release || self.disabled.is_some()) =>
            {
                self.pending = Some(PowerSaveAction::Release);
                Some(PowerSaveAction::Release)
            }
            None => None,
        };
        if let Some(action) = next {
            match actuator.start(dev_idx, action, &self.ownership) {
                Some(result) => events.extend(self.on_outcome(action, result, now)),
                None => events.push(PowerSaveEvent::Started(action)),
            }
        }
        events
    }

    /// An SDC canary failed on this GPU (proposal P3.2). While power-save holds the lock (or
    /// is taking it), the lock is released and power-save turns itself off for the rest of the
    /// run, with or without autotune: the P3 lock is the miner's own automatic change, so
    /// undoing it does not break "no autotune = no limits", and the user's own tune is never
    /// touched. Ownership is only dropped once the release is confirmed (the Audit M1 retry
    /// path). Returns true when it reverted.
    pub fn on_canary_fault(&mut self) -> bool {
        if !(self.locked || self.pending.is_some()) || self.disabled.is_some() {
            return false;
        }
        self.disabled = Some(PowerSaveDisabled::CanaryFault);
        true
    }

    /// Checks the memory clock against the last transition once its settle window has passed,
    /// and while locked reports (once per episode) a clock that drifted away from P3, for
    /// example because lactd re-applied a profile on its own. `mem_mhz` / `sm_mhz` are the
    /// latest NVML samples.
    pub fn observe_clocks(
        &mut self,
        now: Instant,
        mem_mhz: Option<u32>,
        sm_mhz: Option<u32>,
    ) -> Option<PowerSaveEvent> {
        if self.pending.is_some() {
            return None;
        }
        let fmt = |v: Option<u32>| v.map_or_else(|| "?".to_string(), |m| m.to_string());
        let clocks = format!("mem={} MHz sm={} MHz", fmt(mem_mhz), fmt(sm_mhz));
        if let Some((due, action)) = self.readback {
            if now < due {
                return None;
            }
            self.readback = None;
            let label = match action {
                PowerSaveAction::Lock(_) => "lock",
                PowerSaveAction::Release => "release",
            };
            let mismatch = readback_mismatch(action, self.target_mhz, mem_mhz);
            return Some(PowerSaveEvent::Readback {
                mismatch: mismatch.is_some(),
                detail: match mismatch {
                    Some(m) => format!("read-back after {label}: {clocks}: {m}"),
                    None => format!("read-back after {label}: {clocks}"),
                },
            });
        }
        if self.locked && !self.force_release && self.disabled.is_none() {
            match readback_mismatch(
                PowerSaveAction::Lock(self.target_mhz),
                self.target_mhz,
                mem_mhz,
            ) {
                Some(m) if !self.drift_reported => {
                    self.drift_reported = true;
                    return Some(PowerSaveEvent::Readback {
                        mismatch: true,
                        detail: format!(
                            "memory clock changed while power-save holds it: {clocks}: {m} (another tool, e.g. lactd auto-switch, may have re-applied a profile)"
                        ),
                    });
                }
                None => self.drift_reported = false,
                Some(_) => {}
            }
        }
        None
    }

    /// The read-back SM-clock guard (open question (a)), fed the latest SM clock every tick.
    /// After a lock and the settle window, the lower median of the SM samples since the lock
    /// is checked against the ceiling (`p3_sm_clock_verdict`); while held on the direct route,
    /// an SM clock above it for `POWER_SAVE_SM_ABOVE_CEILING_HOLD` continuously is too. Direct
    /// route: releases P3 through the normal retry / ownership path (Audit M1) and parks the
    /// GPU in `refused` for the run, once. Hook route: one warning per lock, never a release.
    pub fn observe_sm_clock(
        &mut self,
        now: Instant,
        sm_mhz: Option<u32>,
    ) -> Option<PowerSaveEvent> {
        if self.pending.is_some() || !self.locked || self.force_release || self.disabled.is_some() {
            return None;
        }
        if let Some((due, samples)) = self.sm_readback.as_mut() {
            samples.extend(sm_mhz);
            if now < *due {
                return None;
            }
            let median = lower_median(samples);
            self.sm_readback = None;
            return median.and_then(|m| self.apply_sm_verdict(m, "read-back after lock"));
        }
        if self.hooks {
            return None;
        }
        match sm_mhz {
            Some(sm)
                if sm
                    > power_save_p3_sm_ceiling_mhz(
                        self.xbar_knee_sm_clock_mhz,
                        self.full_lock_ceiling_mhz,
                    ) =>
            {
                let since = *self.sm_above_since.get_or_insert(now);
                if now.saturating_duration_since(since) >= POWER_SAVE_SM_ABOVE_CEILING_HOLD {
                    self.sm_above_since = None;
                    return self.apply_sm_verdict(sm, "held above the ceiling for 10 s");
                }
            }
            Some(_) => self.sm_above_since = None,
            // No sample: no information either way.
            None => {}
        }
        None
    }

    fn apply_sm_verdict(&mut self, sm_mhz: u32, context: &str) -> Option<PowerSaveEvent> {
        match p3_sm_clock_verdict(
            self.hooks,
            sm_mhz,
            self.xbar_knee_sm_clock_mhz,
            self.full_lock_ceiling_mhz,
        ) {
            P3SmClockVerdict::Within => None,
            P3SmClockVerdict::Refuse(reason) => {
                self.last_error = Some(reason.clone());
                self.disabled = Some(PowerSaveDisabled::Refused(reason.clone()));
                Some(PowerSaveEvent::SmClockAboveCeiling {
                    released: true,
                    detail: format!("{context}: {reason}"),
                })
            }
            P3SmClockVerdict::Warn(detail) => Some(PowerSaveEvent::SmClockAboveCeiling {
                released: false,
                detail: format!("{context}: {detail}"),
            }),
        }
    }

    /// The state and an optional reason, for telemetry (proposal P4).
    pub fn state(&self) -> (PowerSaveState, Option<String>) {
        if self.locked {
            let state = if self.hooks {
                PowerSaveState::HookActive
            } else {
                PowerSaveState::Locked
            };
            let reason = (self.release_failures > 0
                || self.force_release
                || self.disabled.is_some())
            .then(|| {
                let why = if self.release_failures == 0
                    && self.disabled == Some(PowerSaveDisabled::CanaryFault)
                {
                    "SDC canary fault"
                } else {
                    self.last_error.as_deref().unwrap_or("retrying")
                };
                format!("release pending: {why}")
            });
            return (state, reason);
        }
        match &self.disabled {
            Some(PowerSaveDisabled::Refused(r)) => (PowerSaveState::Refused, Some(r.clone())),
            Some(PowerSaveDisabled::CanaryFault) => (
                PowerSaveState::Off,
                Some("turned off for this run after an SDC canary fault while locked".into()),
            ),
            None => (
                PowerSaveState::Armed,
                (self.lock_failures > 0).then(|| {
                    format!(
                        "last lock failed ({}); retrying after a backoff",
                        self.last_error.as_deref().unwrap_or("unknown")
                    )
                }),
            ),
        }
    }
}

/// Whether a clock read back after a transition contradicts it: after a lock the memory clock
/// should be the P3 target, after a release it should no longer be. A few MHz of rounding are
/// tolerated (LACT #1185). `None` when it matches or could not be read.
pub fn readback_mismatch(
    action: PowerSaveAction,
    target_mhz: u32,
    mem_mhz: Option<u32>,
) -> Option<String> {
    let mem = mem_mhz?;
    let near_target = mem.abs_diff(target_mhz) <= POWER_SAVE_READBACK_TOLERANCE_MHZ;
    match action {
        PowerSaveAction::Lock(_) if !near_target => {
            Some(format!("expected about {target_mhz} MHz (P3)"))
        }
        PowerSaveAction::Release if near_target => {
            Some(format!("memory clock is still at P3 ({target_mhz} MHz)"))
        }
        _ => None,
    }
}

/// A hook run that did not succeed. `started` is false when the program could not even be
/// started, so it certainly changed nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookFailure {
    pub detail: String,
    pub started: bool,
}

/// Runs one hook: `argv[0]` is executed directly with the rest as arguments (no shell), stdin
/// and stdout to /dev/null, in its own process group. Waits at most `timeout`; on timeout the
/// whole group is killed with SIGKILL and the child reaped. Non-zero exit and timeout are
/// failures; the first 2 KiB of stderr are kept for the log.
pub fn run_hook(
    argv: &[String],
    env: &[(String, String)],
    timeout: Duration,
) -> Result<(), HookFailure> {
    use std::io::Read as _;
    use std::os::unix::process::CommandExt as _;
    use std::process::{Command, Stdio};

    let Some((prog, args)) = argv.split_first().filter(|(p, _)| !p.is_empty()) else {
        return Err(HookFailure {
            detail: "empty hook command".into(),
            started: false,
        });
    };
    let mut cmd = Command::new(prog);
    cmd.args(args)
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .process_group(0);
    let mut child = cmd.spawn().map_err(|e| HookFailure {
        detail: format!("cannot start `{prog}`: {e}"),
        started: false,
    })?;
    let (err_tx, err_rx) = std::sync::mpsc::channel::<Vec<u8>>();
    if let Some(mut stderr) = child.stderr.take() {
        let _ = std::thread::Builder::new()
            .name("fp8-power-save-hook-stderr".into())
            .spawn(move || {
                let mut head = Vec::new();
                let _ = (&mut stderr).take(2048).read_to_end(&mut head);
                let _ = err_tx.send(head);
                let _ = std::io::copy(&mut stderr, &mut std::io::sink());
            });
    }
    let stderr_tail = |rx: &std::sync::mpsc::Receiver<Vec<u8>>| {
        rx.recv_timeout(Duration::from_millis(100))
            .ok()
            .map(|b| String::from_utf8_lossy(&b).trim().to_string())
            .filter(|s| !s.is_empty())
            .map(|s| format!(": {s}"))
            .unwrap_or_default()
    };
    let kill_group = |child: &mut std::process::Child| {
        if let Ok(pid) = libc::pid_t::try_from(child.id()) {
            // SAFETY: plain kill(2) on the process group this hook leads.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    };
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                return Err(HookFailure {
                    detail: format!("`{prog}` failed ({status}){}", stderr_tail(&err_rx)),
                    started: true,
                });
            }
            Ok(None) if Instant::now() >= deadline => {
                kill_group(&mut child);
                return Err(HookFailure {
                    detail: format!(
                        "`{prog}` timed out after {} ms and was killed",
                        timeout.as_millis()
                    ),
                    started: true,
                });
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                kill_group(&mut child);
                return Err(HookFailure {
                    detail: format!("waiting for `{prog}` failed: {e}"),
                    started: true,
                });
            }
        }
    }
}

/// The environment a hook runs with, so one script can serve several GPUs.
pub fn hook_env(
    dev_idx: i32,
    pci_bus_id: &str,
    target_mhz: u32,
    action: PowerSaveAction,
) -> Vec<(String, String)> {
    vec![
        (
            "FP8_POWER_SAVE_ACTION".into(),
            match action {
                PowerSaveAction::Lock(_) => "on".into(),
                PowerSaveAction::Release => "off".into(),
            },
        ),
        ("FP8_POWER_SAVE_GPU".into(), dev_idx.to_string()),
        ("FP8_POWER_SAVE_PCI_BUS_ID".into(), pci_bus_id.to_string()),
        ("FP8_POWER_SAVE_MEM_MHZ".into(), target_mhz.to_string()),
    ]
}

/// Runs a hook: the real `run_hook`, or a fake in tests.
pub type HookRunner = fn(&[String], &[(String, String)], Duration) -> Result<(), HookFailure>;

struct HookJob {
    dev_idx: i32,
    action: PowerSaveAction,
    ownership: PowerSaveOwnership,
    env: Vec<(String, String)>,
}

/// The hook route of `--power-save`: one background thread runs the hooks, one at a time, so a
/// hung `lact cli` (lactd stalls) costs at most the 5 s timeout and never blocks the watchdog
/// loop, which keeps running the thermal governor at its normal cadence and only collects the
/// result with a non-blocking `poll`. Serializing on one thread also means two GPUs never run
/// `lact` concurrently. The hook holds the GPU's ownership mutex while it runs, so the exit
/// release waits for an in-flight hook (at most 5 s) instead of racing it.
pub struct HookExecutor {
    jobs: std::sync::mpsc::Sender<HookJob>,
    done_rx: std::sync::mpsc::Receiver<(i32, PowerSaveAction, Result<(), PowerSaveError>)>,
    done: std::collections::HashMap<i32, (PowerSaveAction, Result<(), PowerSaveError>)>,
    pci: std::collections::HashMap<i32, (String, u32)>,
}

impl HookExecutor {
    /// `gpus` maps a device index to its PCI Bus ID and P3 target (for the hook environment).
    pub fn spawn(
        hooks: crate::config::PowerSaveHooks,
        gpus: std::collections::HashMap<i32, (String, u32)>,
        stop: Arc<AtomicBool>,
        runner: HookRunner,
        timeout: Duration,
    ) -> std::io::Result<Self> {
        let (jobs, jobs_rx) = std::sync::mpsc::channel::<HookJob>();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("fp8-power-save-hooks".into())
            .spawn(move || {
                for job in jobs_rx {
                    let result = match job.action {
                        PowerSaveAction::Lock(_) => job.ownership.lock_with(&stop, || {
                            runner(&hooks.on_cmd, &job.env, timeout).map_err(|f| {
                                PowerSaveError::Failed {
                                    detail: format!("power_save_on_cmd: {}", f.detail),
                                    maybe_applied: f.started,
                                }
                            })
                        }),
                        PowerSaveAction::Release => job.ownership.release_with(|| {
                            runner(&hooks.off_cmd, &job.env, timeout).map_err(|f| {
                                PowerSaveError::Failed {
                                    detail: format!("power_save_off_cmd: {}", f.detail),
                                    maybe_applied: false,
                                }
                            })
                        }),
                    };
                    if done_tx.send((job.dev_idx, job.action, result)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            jobs,
            done_rx,
            done: std::collections::HashMap::new(),
            pci: gpus,
        })
    }
}

impl PowerSaveActuator for HookExecutor {
    fn start(
        &mut self,
        dev_idx: i32,
        action: PowerSaveAction,
        ownership: &PowerSaveOwnership,
    ) -> Option<Result<(), PowerSaveError>> {
        let (pci, target) = self.pci.get(&dev_idx).cloned().unwrap_or_default();
        let job = HookJob {
            dev_idx,
            action,
            ownership: ownership.clone(),
            env: hook_env(dev_idx, &pci, target, action),
        };
        match self.jobs.send(job) {
            Ok(()) => None,
            Err(_) => Some(Err(PowerSaveError::Exiting)),
        }
    }

    fn poll(&mut self, dev_idx: i32) -> Option<(PowerSaveAction, Result<(), PowerSaveError>)> {
        while let Ok((dev, action, result)) = self.done_rx.try_recv() {
            self.done.insert(dev, (action, result));
        }
        self.done.remove(&dev_idx)
    }
}

/// What the exit, quarantine and forced-exit paths need to undo a GPU's power-save lock.
#[derive(Debug, Clone)]
pub struct PowerSaveExit {
    pub ownership: PowerSaveOwnership,
    /// Hook route: run this instead of an NVML reset (the miner never wrote the clock).
    pub off_cmd: Option<Vec<String>>,
    pub env: Vec<(String, String)>,
}

impl PowerSaveExit {
    /// Retires the GPU and, only if the miner holds the lock, undoes it: `before` first (the
    /// OQ-032 steps: core offset 0, SM full lock -> cap; a failure there leaves the lock held),
    /// then the off-hook on the hook route, `nvml_reset` otherwise. `None` when nothing was held
    /// (Audit M2).
    pub fn release_on_exit(
        &self,
        before: &mut dyn FnMut() -> Result<(), String>,
        nvml_reset: &mut dyn FnMut() -> Result<(), String>,
    ) -> Option<Result<(), String>> {
        self.ownership.retire_and_release(|| {
            before()?;
            match &self.off_cmd {
                Some(off) => run_hook(off, &self.env, POWER_SAVE_HOOK_TIMEOUT)
                    .map_err(|f| format!("power_save_off_cmd: {}", f.detail)),
                None => nvml_reset(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transient() -> PowerSaveError {
        PowerSaveError::Failed {
            detail: "NVML rc=999".into(),
            maybe_applied: false,
        }
    }

    /// `base + secs`, so every test runs on an injected clock.
    fn at(base: Instant, secs: f64) -> Instant {
        base + Duration::from_secs_f64(secs)
    }

    /// Q5 (2026-11-28 P0 session): the direct NVML route arms only with `--preset efficiency`
    /// or a core clock lock at or below the saved `[xbar]` knee; hooks are never gated.
    #[test]
    fn direct_power_save_arms_only_with_efficiency_preset_or_knee_cap() {
        // Hooks: the user's profiles decide the clocks, whatever the operating point.
        assert_eq!(
            direct_power_save_arm_decision(true, false, None, None, false),
            Ok(())
        );
        assert_eq!(
            direct_power_save_arm_decision(true, false, None, Some(2400), false),
            Ok(())
        );
        // `--preset efficiency`.
        assert_eq!(
            direct_power_save_arm_decision(false, true, None, None, false),
            Ok(())
        );
        // Core clock locked at / below the saved knee.
        assert_eq!(
            direct_power_save_arm_decision(false, false, Some(1725), Some(1725), false),
            Ok(())
        );
        assert_eq!(
            direct_power_save_arm_decision(false, false, Some(1725), Some(1600), false),
            Ok(())
        );

        // Uncapped Max / Balanced, no knee: refused with the measured reason.
        let no_knee = direct_power_save_arm_decision(false, false, None, None, false).unwrap_err();
        assert!(no_knee.contains("--preset efficiency"), "{no_knee}");
        assert!(no_knee.contains("[xbar] knee"), "{no_knee}");
        assert!(no_knee.contains(DIRECT_POWER_SAVE_Q5_EVIDENCE), "{no_knee}");
        // A core lock alone (1,942 MHz Balanced) is not a measured knee.
        assert!(direct_power_save_arm_decision(false, false, None, Some(1942), false).is_err());
        // A saved knee with no core lock, or a lock above it, is not a cap in effect.
        let unlocked =
            direct_power_save_arm_decision(false, false, Some(1725), None, false).unwrap_err();
        assert!(unlocked.contains("1725 MHz"), "{unlocked}");
        assert!(unlocked.contains("no core clock lock"), "{unlocked}");
        let above = direct_power_save_arm_decision(false, false, Some(1725), Some(1942), false)
            .unwrap_err();
        assert!(above.contains("1942 MHz"), "{above}");
        assert!(above.contains(DIRECT_POWER_SAVE_Q5_EVIDENCE), "{above}");
    }

    /// M3 (2026-12-01): with a core clock (a full lock while P3 is held) on an L2-resident
    /// shape the direct route arms at any preset, and the read-back guard allows P3 up to that
    /// clock. Without a core clock (OQ-027) or on a streaming shape it is still refused, with
    /// the updated evidence.
    #[test]
    fn direct_power_save_arms_with_a_core_clock_on_an_l2_resident_shape() {
        // Balanced on the RTX 5090: core clock 1,942, L2-resident shape, no knee, any preset.
        assert_eq!(
            direct_power_save_arm_decision(false, false, None, Some(1942), true),
            Ok(())
        );
        // No core clock: the L2 clock drops under P3 (OQ-027).
        let no_lock = direct_power_save_arm_decision(false, false, None, None, true).unwrap_err();
        assert!(no_lock.contains("no core clock is set"), "{no_lock}");
        assert!(no_lock.contains("OQ-027"), "{no_lock}");
        // Streaming shape.
        let streaming =
            direct_power_save_arm_decision(false, false, None, Some(1942), false).unwrap_err();
        assert!(streaming.contains("streams B from VRAM"), "{streaming}");
        assert!(streaming.contains("0.00 % TH/s"), "{streaming}");
        // The evidence cites both measurements and no longer blames P3 itself.
        assert!(DIRECT_POWER_SAVE_Q5_EVIDENCE.contains("max-clock cap"));
        assert!(DIRECT_POWER_SAVE_Q5_EVIDENCE.contains("M3 2026-12-01"));

        // Read-back ceiling: the lock plus slack, never below the default / knee.
        assert_eq!(power_save_p3_sm_ceiling_mhz(None, Some(1942)), 1957);
        assert_eq!(power_save_p3_sm_ceiling_mhz(None, Some(1717)), 1_800);
        assert_eq!(power_save_p3_sm_ceiling_mhz(Some(2000), Some(1942)), 2000);
        assert_eq!(
            p3_sm_clock_verdict(false, 1_942, None, Some(1942)),
            P3SmClockVerdict::Within
        );
        let P3SmClockVerdict::Refuse(r) = p3_sm_clock_verdict(false, 2_974, None, Some(1942))
        else {
            panic!("an SM clock above the lock must still refuse");
        };
        assert!(r.contains("full SM lock"), "{r}");
        // The armed lock reaches the lock state's guard.
        let ps = PowerSaveMemLock::new(7001)
            .unwrap()
            .with_sm_full_lock(Some(1942))
            .with_full_lock_ceiling(Some(1942));
        assert_eq!(ps.full_lock_ceiling_mhz, Some(1942));
    }

    /// A GPU refused at startup by the Q5 gate reports `refused` with its reason and never
    /// asks for a lock, however long the display stays off.
    #[test]
    fn power_save_refused_at_startup_never_locks() {
        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001)
            .unwrap()
            .refused_at_startup("needs --preset efficiency".into());
        for s in 0..60 {
            assert_eq!(ps.on_display_sample(Some(false), at(b, f64::from(s))), None);
        }
        assert_eq!(
            ps.state(),
            (
                PowerSaveState::Refused,
                Some("needs --preset efficiency".into())
            )
        );
        assert!(!ps.wants_fast_display_poll());
    }

    /// Track 2A: `--power-save` locks GDDR7 at P3 only while the display is known to be off,
    /// releases it the moment it is not (or unknown), and locks again after it stays off.
    #[test]
    fn power_save_mem_lock_follows_the_display_fail_closed() {
        use PowerSaveAction::{Lock, Release};
        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001).expect("P3 is above the memory floor");
        // Display on, or state unknown: never locked.
        assert_eq!(ps.on_display_sample(Some(true), at(b, 0.0)), None);
        assert_eq!(ps.on_display_sample(None, at(b, 4.0)), None);
        assert_eq!(ps.on_display_sample(None, at(b, 8.0)), None);
        assert_eq!(ps.on_display_sample(None, at(b, 12.0)), None);
        assert!(!ps.is_locked());
        // Off for 8 s locks (slow 4 s polls: the third off sample).
        assert_eq!(ps.on_display_sample(Some(false), at(b, 16.0)), None);
        assert_eq!(ps.on_display_sample(Some(false), at(b, 20.0)), None);
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 24.0)),
            Some(Lock(7001))
        );
        ps.confirm_locked(b);
        assert_eq!(ps.on_display_sample(Some(false), at(b, 25.0)), None);
        assert!(ps.is_locked());
        // The display wakes: released at once. An unknown state also releases.
        assert_eq!(ps.on_display_sample(Some(true), at(b, 26.0)), Some(Release));
        ps.confirm_released(b);
        assert_eq!(ps.on_display_sample(Some(false), at(b, 30.0)), None);
        assert_eq!(ps.on_display_sample(Some(false), at(b, 34.0)), None);
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 38.0)),
            Some(Lock(7001))
        );
        ps.confirm_locked(b);
        assert_eq!(ps.on_display_sample(None, at(b, 39.0)), Some(Release));
        ps.confirm_released(b);
        assert!(!ps.is_locked());
        // A short off spell between active polls never locks.
        assert_eq!(ps.on_display_sample(Some(false), at(b, 43.0)), None);
        assert_eq!(ps.on_display_sample(Some(true), at(b, 47.0)), None);
        assert_eq!(ps.on_display_sample(Some(false), at(b, 51.0)), None);
        assert!(!ps.is_locked());
    }

    /// Track 2A: no P5/P8 lock, and a refused NVML write turns power-save off for the run.
    #[test]
    fn power_save_mem_lock_keeps_the_memory_floor_and_stops_after_a_refused_write() {
        assert!(PowerSaveMemLock::new(810).is_none());
        assert!(PowerSaveMemLock::new(2499).is_none());
        assert!(PowerSaveMemLock::new(2500).is_some());
        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        ps.on_display_sample(Some(false), at(b, 0.0));
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 8.0)),
            Some(PowerSaveAction::Lock(7001))
        );
        ps.lock_failed(&PowerSaveError::Refused("NVML rc=4".into()), b);
        assert!(!ps.is_locked());
        for i in 0..8 {
            assert_eq!(
                ps.on_display_sample(Some(false), at(b, 12.0 + 4.0 * f64::from(i))),
                None
            );
        }
    }

    /// Audit M1: a release that fails (transient NVML error during a DP 2.1 link retrain) is
    /// retried on every later poll while the display is on or unknown, and the lock is only
    /// considered gone once the release is confirmed.
    #[test]
    fn power_save_retries_a_failed_release_until_it_is_confirmed() {
        use PowerSaveAction::{Lock, Release};
        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        assert_eq!(ps.on_display_sample(Some(false), at(b, 0.0)), None);
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 8.0)),
            Some(Lock(7001))
        );
        ps.confirm_locked(b);
        assert!(ps.is_locked());
        // The display wakes and the first release fails: still locked, retried next poll.
        assert_eq!(ps.on_display_sample(Some(true), at(b, 9.0)), Some(Release));
        ps.release_failed(&transient());
        assert!(ps.is_locked());
        assert_eq!(ps.on_display_sample(Some(true), at(b, 10.0)), Some(Release));
        ps.release_failed(&transient());
        assert_eq!(ps.on_display_sample(None, at(b, 11.0)), Some(Release));
        ps.confirm_released(b);
        assert!(!ps.is_locked());
        assert_eq!(ps.on_display_sample(Some(true), at(b, 12.0)), None);
        // A failed release followed by the display going off again: still held, no new lock.
        assert_eq!(ps.on_display_sample(Some(false), at(b, 13.0)), None);
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 21.0)),
            Some(Lock(7001))
        );
        ps.confirm_locked(b);
        assert_eq!(ps.on_display_sample(Some(true), at(b, 22.0)), Some(Release));
        ps.release_failed(&transient());
        assert_eq!(ps.on_display_sample(Some(false), at(b, 23.0)), None);
        assert!(ps.is_locked());
    }

    /// Audit L2 + P3.3: the debounce is 8 s of wall clock whatever the poll cadence (4 s slow
    /// tier, or 1 s fast tier), a ~1.7 s DP 2.1 connector bounce restarts it, and a held lock
    /// asks for the fast display poll so a waking monitor is released within about 1-2 s.
    #[test]
    fn power_save_debounce_is_eight_seconds_at_any_poll_cadence() {
        use PowerSaveAction::Lock;
        for step in [1.0f64, 4.0] {
            let b = Instant::now();
            let mut ps = PowerSaveMemLock::new(7001).unwrap();
            let mut t = 0.0;
            let mut locked_at = None;
            while t <= 20.0 {
                if ps.on_display_sample(Some(false), at(b, t)) == Some(Lock(7001)) {
                    locked_at = Some(t);
                    break;
                }
                t += step;
            }
            assert_eq!(locked_at, Some(8.0), "poll step {step} s");
        }
        // 1 s polling with a connector bounce at 5 s: the 8 s start again from 6 s.
        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        for t in 0..5 {
            assert_eq!(ps.on_display_sample(Some(false), at(b, f64::from(t))), None);
        }
        assert_eq!(ps.on_display_sample(None, at(b, 5.0)), None);
        for t in 6..14 {
            assert_eq!(
                ps.on_display_sample(Some(false), at(b, f64::from(t))),
                None,
                "t={t}"
            );
        }
        assert!(!ps.wants_fast_display_poll());
        assert_eq!(
            ps.on_display_sample(Some(false), at(b, 14.0)),
            Some(Lock(7001))
        );
        ps.confirm_locked(b);
        assert!(ps.wants_fast_display_poll());
        assert_eq!(
            ps.on_display_sample(Some(true), at(b, 15.0)),
            Some(PowerSaveAction::Release)
        );
        ps.confirm_released(b);
        assert!(!ps.wants_fast_display_poll());
    }

    /// Audit M2: ownership starts false, is taken only when a lock is written, is dropped on a
    /// failed write or a confirmed release, and the exit path touches nothing it does not own.
    #[test]
    fn power_save_ownership_tracks_only_locks_the_miner_wrote() {
        let stop = AtomicBool::new(false);
        let own = PowerSaveOwnership::default();
        assert!(!own.is_owned());
        // A refused NVML write never took effect.
        let r = own.lock_with(&stop, || Err(PowerSaveError::Refused("rc=4".into())));
        assert!(matches!(r, Err(PowerSaveError::Refused(_))));
        assert!(!own.is_owned());
        // A hook that timed out may have applied: still owned, so it gets undone.
        let r = own.lock_with(&stop, || {
            Err(PowerSaveError::Failed {
                detail: "timeout".into(),
                maybe_applied: true,
            })
        });
        assert!(r.is_err());
        assert!(own.is_owned());
        // A failed release keeps ownership; a confirmed one ends it.
        let fail = || {
            Err(PowerSaveError::Failed {
                detail: "rc=999".into(),
                maybe_applied: false,
            })
        };
        assert!(own.release_with(fail).is_err());
        assert!(own.is_owned());
        assert!(own.release_with(|| Ok(())).is_ok());
        assert!(!own.is_owned());
        // Releasing what is not owned runs nothing.
        assert!(own.release_with(|| panic!("must not run")).is_ok());
        // The watchdog never locks once the miner is stopping.
        stop.store(true, Ordering::Release);
        assert_eq!(
            own.lock_with(&stop, || panic!("must not run")),
            Err(PowerSaveError::Exiting)
        );
        assert!(!own.is_owned());
    }

    /// Audit M2: the exit path retires the GPU, so a lock attempt racing with exit is dropped.
    #[test]
    fn power_save_exit_retires_the_gpu_before_releasing() {
        let stop = AtomicBool::new(false);
        let own = PowerSaveOwnership::default();
        // Never locked (display stayed on): exit releases nothing.
        assert_eq!(
            own.retire_and_release(|| -> Result<(), ()> { panic!("must not run") }),
            None
        );
        // Retired: a later lock is refused without writing anything.
        assert_eq!(
            own.lock_with(&stop, || panic!("must not run")),
            Err(PowerSaveError::Exiting)
        );
        // Locked, then exit: released once.
        let own = PowerSaveOwnership::default();
        own.lock_with(&stop, || Ok(())).unwrap();
        let mut calls = 0;
        assert_eq!(
            own.retire_and_release(|| -> Result<(), ()> {
                calls += 1;
                Ok(())
            }),
            Some(Ok(()))
        );
        assert_eq!(calls, 1);
        assert!(!own.is_owned());
        assert_eq!(
            own.retire_and_release(|| -> Result<(), ()> { panic!("must not run") }),
            None
        );
    }

    /// Mock NVML route: finishes inline, scripted results, ownership handled like the real one.
    struct MockNvml {
        stop: AtomicBool,
        lock_results: std::collections::VecDeque<Result<(), PowerSaveError>>,
        release_results: std::collections::VecDeque<Result<(), PowerSaveError>>,
        locks: u32,
        releases: u32,
    }

    impl MockNvml {
        fn new() -> Self {
            Self {
                stop: AtomicBool::new(false),
                lock_results: Default::default(),
                release_results: Default::default(),
                locks: 0,
                releases: 0,
            }
        }
    }

    impl PowerSaveActuator for MockNvml {
        fn start(
            &mut self,
            _dev_idx: i32,
            action: PowerSaveAction,
            ownership: &PowerSaveOwnership,
        ) -> Option<Result<(), PowerSaveError>> {
            Some(match action {
                PowerSaveAction::Lock(_) => {
                    self.locks += 1;
                    let r = self.lock_results.pop_front().unwrap_or(Ok(()));
                    ownership.lock_with(&self.stop, || r)
                }
                PowerSaveAction::Release => {
                    self.releases += 1;
                    let r = self.release_results.pop_front().unwrap_or(Ok(()));
                    ownership.release_with(|| r)
                }
            })
        }

        fn poll(&mut self, _dev_idx: i32) -> Option<(PowerSaveAction, Result<(), PowerSaveError>)> {
            None
        }
    }

    /// Mock hook route: actions run "in the background" until the test finishes them.
    #[derive(Default)]
    struct MockHooks {
        started: Vec<PowerSaveAction>,
        finished: Option<(PowerSaveAction, Result<(), PowerSaveError>)>,
    }

    impl PowerSaveActuator for MockHooks {
        fn start(
            &mut self,
            _dev_idx: i32,
            action: PowerSaveAction,
            _ownership: &PowerSaveOwnership,
        ) -> Option<Result<(), PowerSaveError>> {
            self.started.push(action);
            None
        }

        fn poll(&mut self, _dev_idx: i32) -> Option<(PowerSaveAction, Result<(), PowerSaveError>)> {
            self.finished.take()
        }
    }

    /// Audit M1 through the watchdog step with a mock NVML: a transient release failure is
    /// retried on the next display sample, and the shared ownership flag only drops on success.
    #[test]
    fn power_save_step_retries_a_transient_nvml_release_failure() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        assert!(
            ps.step(0, Some(Some(false)), at(b, 0.0), &mut nvml)
                .is_empty()
        );
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 8.0), &mut nvml),
            vec![PowerSaveEvent::Locked(7001)]
        );
        assert!(ps.ownership().is_owned());
        nvml.release_results.push_back(Err(transient()));
        let ev = ps.step(0, Some(Some(true)), at(b, 9.0), &mut nvml);
        assert!(matches!(
            ev[..],
            [PowerSaveEvent::ReleaseFailed { consecutive: 1, .. }]
        ));
        assert!(ps.ownership().is_owned());
        assert!(ps.is_locked());
        // No display sample this tick: nothing happens.
        assert!(ps.step(0, None, at(b, 9.5), &mut nvml).is_empty());
        assert_eq!(
            ps.step(0, Some(Some(true)), at(b, 10.0), &mut nvml),
            vec![PowerSaveEvent::Released]
        );
        assert!(!ps.ownership().is_owned());
        assert_eq!((nvml.locks, nvml.releases), (1, 2));
        assert!(!ps.is_locked());
    }

    /// The direct NVML route keeps the current privilege handling: a refused lock (rc=4) turns
    /// power-save off for the run as `refused`; any other failure backs off and retries.
    #[test]
    fn power_save_refused_lock_is_final_and_a_failed_lock_backs_off() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        nvml.lock_results.push_back(Err(transient()));
        nvml.lock_results.push_back(Err(transient()));
        ps.step(0, Some(Some(false)), at(b, 0.0), &mut nvml);
        let ev = ps.step(0, Some(Some(false)), at(b, 8.0), &mut nvml);
        assert!(matches!(
            ev[..],
            [PowerSaveEvent::LockFailed { retry_in: Some(d), .. }] if d == Duration::from_secs(30)
        ));
        assert!(!ps.ownership().is_owned());
        assert!(!ps.is_locked());
        // Backoff: nothing until 38 s, then a retry that fails again doubles the delay.
        assert!(
            ps.step(0, Some(Some(false)), at(b, 37.0), &mut nvml)
                .is_empty()
        );
        let ev = ps.step(0, Some(Some(false)), at(b, 38.0), &mut nvml);
        assert!(matches!(
            ev[..],
            [PowerSaveEvent::LockFailed { retry_in: Some(d), .. }] if d == Duration::from_secs(60)
        ));
        nvml.lock_results
            .push_back(Err(PowerSaveError::Refused("NVML rc=4".into())));
        let ev = ps.step(0, Some(Some(false)), at(b, 98.0), &mut nvml);
        assert!(matches!(
            ev[..],
            [PowerSaveEvent::LockFailed { retry_in: None, .. }]
        ));
        assert!(!ps.is_locked());
        for t in 0..10 {
            assert!(
                ps.step(
                    0,
                    Some(Some(false)),
                    at(b, 100.0 + f64::from(t) * 4.0),
                    &mut nvml
                )
                .is_empty()
            );
        }
        assert_eq!(nvml.locks, 3);
    }

    /// Hook route: actions run in the background (the watchdog is never blocked), only one is
    /// in flight, an on-hook that failed after starting is undone with the off-hook even while
    /// the display is still off, and the retry waits for the backoff.
    #[test]
    fn power_save_hook_route_runs_in_background_and_undoes_a_failed_on_hook() {
        let b = Instant::now();
        let mut hooks = MockHooks::default();
        let mut ps = PowerSaveMemLock::new(7001).unwrap().with_hooks(true);
        ps.step(0, Some(Some(false)), at(b, 0.0), &mut hooks);
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 8.0), &mut hooks),
            vec![PowerSaveEvent::Started(PowerSaveAction::Lock(7001))]
        );
        assert!(ps.wants_fast_display_poll());
        // Still running: further samples start nothing.
        assert!(
            ps.step(0, Some(Some(false)), at(b, 9.0), &mut hooks)
                .is_empty()
        );
        assert!(
            ps.step(0, Some(Some(true)), at(b, 10.0), &mut hooks)
                .is_empty()
        );
        assert_eq!(hooks.started.len(), 1);
        // The on-hook timed out (may have half-applied): undone at the next sample.
        hooks.finished = Some((
            PowerSaveAction::Lock(7001),
            Err(PowerSaveError::Failed {
                detail: "timed out".into(),
                maybe_applied: true,
            }),
        ));
        let ev = ps.step(0, Some(Some(false)), at(b, 11.0), &mut hooks);
        assert!(matches!(
            ev[0],
            PowerSaveEvent::LockFailed {
                retry_in: Some(_),
                ..
            }
        ));
        assert_eq!(ev[1], PowerSaveEvent::Started(PowerSaveAction::Release));
        assert!(ps.is_locked());
        // The off-hook fails: retried on the next sample (Audit M1 for hooks).
        hooks.finished = Some((PowerSaveAction::Release, Err(transient())));
        let ev = ps.step(0, Some(Some(false)), at(b, 12.0), &mut hooks);
        assert!(matches!(ev[0], PowerSaveEvent::ReleaseFailed { .. }));
        assert_eq!(ev[1], PowerSaveEvent::Started(PowerSaveAction::Release));
        hooks.finished = Some((PowerSaveAction::Release, Ok(())));
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 13.0), &mut hooks),
            vec![PowerSaveEvent::Released]
        );
        // Backoff from the failed lock at 11 s: no new on-hook before 41 s.
        assert!(
            ps.step(0, Some(Some(false)), at(b, 40.0), &mut hooks)
                .is_empty()
        );
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 41.0), &mut hooks),
            vec![PowerSaveEvent::Started(PowerSaveAction::Lock(7001))]
        );
        hooks.finished = Some((PowerSaveAction::Lock(7001), Ok(())));
        assert_eq!(
            ps.step(0, None, at(b, 42.0), &mut hooks),
            vec![PowerSaveEvent::Locked(7001)]
        );
        assert!(ps.is_locked());
    }

    /// Clocks are read back after the settle window; a few MHz of rounding pass, a wrong clock
    /// is reported, and a drift while locked (lactd re-applying a profile) is reported once.
    #[test]
    fn power_save_reads_back_clocks_after_the_settle_window() {
        use PowerSaveAction::{Lock, Release};
        assert_eq!(readback_mismatch(Lock(7001), 7001, Some(7000)), None);
        assert_eq!(readback_mismatch(Lock(7001), 7001, None), None);
        assert!(readback_mismatch(Lock(7001), 7001, Some(14001)).is_some());
        assert!(readback_mismatch(Release, 7001, Some(7001)).is_some());
        assert_eq!(readback_mismatch(Release, 7001, Some(16801)), None);

        let b = Instant::now();
        let mut ps = PowerSaveMemLock::new(7001).unwrap().with_hooks(true);
        ps.confirm_locked(b);
        assert_eq!(ps.observe_clocks(at(b, 1.0), Some(14001), Some(2100)), None);
        assert!(matches!(
            ps.observe_clocks(at(b, 1.5), Some(7001), Some(1717)),
            Some(PowerSaveEvent::Readback {
                mismatch: false,
                ..
            })
        ));
        assert_eq!(ps.observe_clocks(at(b, 2.0), Some(7001), Some(1717)), None);
        let drift = ps.observe_clocks(at(b, 3.0), Some(16801), Some(2200));
        assert!(matches!(
            drift,
            Some(PowerSaveEvent::Readback { mismatch: true, .. })
        ));
        assert_eq!(ps.observe_clocks(at(b, 4.0), Some(16801), Some(2200)), None);
        assert_eq!(ps.observe_clocks(at(b, 5.0), Some(7001), Some(1717)), None);
        ps.confirm_released(at(b, 6.0));
        let after = ps.observe_clocks(at(b, 7.5), Some(7001), Some(1717));
        assert!(matches!(
            after,
            Some(PowerSaveEvent::Readback { mismatch: true, .. })
        ));
    }

    /// The hook thread with an injected runner: results come back through `poll`, ownership
    /// follows the outcome, and a hook that could not even start leaves nothing owned.
    #[test]
    fn power_save_hook_executor_reports_results_without_blocking() {
        fn fake(
            argv: &[String],
            env: &[(String, String)],
            _t: Duration,
        ) -> Result<(), HookFailure> {
            assert!(
                env.iter()
                    .any(|(k, v)| k == "FP8_POWER_SAVE_PCI_BUS_ID" && v == "00000000:01:00.0")
            );
            match argv[0].as_str() {
                "ok" => Ok(()),
                "nostart" => Err(HookFailure {
                    detail: "ENOENT".into(),
                    started: false,
                }),
                _ => Err(HookFailure {
                    detail: "exit 1".into(),
                    started: true,
                }),
            }
        }
        let wait = |ex: &mut HookExecutor| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(r) = ex.poll(0) {
                    return r;
                }
                assert!(Instant::now() < deadline, "hook result never arrived");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let gpus = std::collections::HashMap::from([(0, ("00000000:01:00.0".to_string(), 7001))]);
        let hooks = |on: &str, off: &str| crate::config::PowerSaveHooks {
            on_cmd: vec![on.into()],
            off_cmd: vec![off.into()],
        };
        let own = PowerSaveOwnership::default();
        let mut ex = HookExecutor::spawn(
            hooks("ok", "fail"),
            gpus.clone(),
            stop.clone(),
            fake,
            POWER_SAVE_HOOK_TIMEOUT,
        )
        .unwrap();
        assert_eq!(ex.start(0, PowerSaveAction::Lock(7001), &own), None);
        assert_eq!(wait(&mut ex), (PowerSaveAction::Lock(7001), Ok(())));
        assert!(own.is_owned());
        assert_eq!(ex.start(0, PowerSaveAction::Release, &own), None);
        assert!(wait(&mut ex).1.is_err());
        assert!(
            own.is_owned(),
            "a failed off-hook keeps the lock owned for the retry"
        );

        let own = PowerSaveOwnership::default();
        let mut ex = HookExecutor::spawn(
            hooks("nostart", "ok"),
            gpus,
            stop,
            fake,
            POWER_SAVE_HOOK_TIMEOUT,
        )
        .unwrap();
        ex.start(0, PowerSaveAction::Lock(7001), &own);
        assert!(matches!(
            wait(&mut ex).1,
            Err(PowerSaveError::Failed {
                maybe_applied: false,
                ..
            })
        ));
        assert!(!own.is_owned());
    }

    /// Hooks run as real processes: argv exec (no shell), success, non-zero exit with stderr,
    /// a missing program, and a hung command killed at the timeout with its process group.
    #[test]
    fn power_save_hook_runner_enforces_the_timeout() {
        let argv = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Generous for commands that finish, short for the hung ones.
        let quick = POWER_SAVE_HOOK_TIMEOUT;
        let short = Duration::from_millis(300);
        assert_eq!(run_hook(&argv(&["true"]), &[], quick), Ok(()));
        let err = run_hook(&argv(&["sh", "-c", "echo boom >&2; exit 3"]), &[], quick).unwrap_err();
        assert!(err.started && err.detail.contains("boom"), "{err:?}");
        let err = run_hook(&argv(&["/nonexistent/fp8-hook"]), &[], quick).unwrap_err();
        assert!(!err.started);
        assert!(!run_hook(&[], &[], quick).unwrap_err().started);
        // No shell: the argument is passed through literally, not word-split or expanded.
        assert_eq!(
            run_hook(&argv(&["test", "a b", "=", "a b"]), &[], quick),
            Ok(())
        );
        let env = vec![("FP8_POWER_SAVE_ACTION".to_string(), "on".to_string())];
        assert_eq!(
            run_hook(
                &argv(&["sh", "-c", "test \"$FP8_POWER_SAVE_ACTION\" = on"]),
                &env,
                quick
            ),
            Ok(())
        );
        for hung in [&["sleep", "30"][..], &["sh", "-c", "sleep 30 & wait"][..]] {
            let t0 = Instant::now();
            let err = run_hook(&argv(hung), &[], short).unwrap_err();
            assert!(err.started && err.detail.contains("timed out"), "{err:?}");
            assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
        }
    }

    /// Exit on the hook route runs the off-hook (never an NVML reset: single writer) and only
    /// when the miner holds the lock; a failing off-hook is reported and keeps ownership.
    #[test]
    fn power_save_exit_on_the_hook_route_runs_the_off_hook() {
        let stop = AtomicBool::new(false);
        let exit = |off: &str| PowerSaveExit {
            ownership: PowerSaveOwnership::default(),
            off_cmd: Some(vec![off.to_string()]),
            env: Vec::new(),
        };
        let mut nvml_reset = || -> Result<(), String> { panic!("hook route must not reset NVML") };
        let befores = std::cell::Cell::new(0u32);
        let mut before = || -> Result<(), String> {
            befores.set(befores.get() + 1);
            Ok(())
        };
        let untouched = exit("false");
        assert_eq!(
            untouched.release_on_exit(&mut before, &mut nvml_reset),
            None
        );
        assert_eq!(befores.get(), 0, "nothing held: no OQ-032 steps either");
        let held = exit("true");
        held.ownership.lock_with(&stop, || Ok(())).unwrap();
        assert_eq!(
            held.release_on_exit(&mut before, &mut nvml_reset),
            Some(Ok(()))
        );
        assert_eq!(befores.get(), 1, "OQ-032 steps run before the off-hook");
        assert!(!held.ownership.is_owned());
        let failing = exit("false");
        failing.ownership.lock_with(&stop, || Ok(())).unwrap();
        assert!(matches!(
            failing.release_on_exit(&mut before, &mut nvml_reset),
            Some(Err(_))
        ));
        assert!(failing.ownership.is_owned());
        // A failed OQ-032 step keeps the lock: the off-hook does not run.
        let refused = exit("true");
        refused.ownership.lock_with(&stop, || Ok(())).unwrap();
        let mut before_fails = || -> Result<(), String> { Err("offset 0 refused".into()) };
        assert_eq!(
            refused.release_on_exit(&mut before_fails, &mut nvml_reset),
            Some(Err("offset 0 refused".into()))
        );
        assert!(refused.ownership.is_owned());
    }

    /// Proposal P4: the per-GPU state the metrics and console show.
    #[test]
    fn power_save_state_follows_the_transitions() {
        let b = Instant::now();
        let names: Vec<&str> = PowerSaveState::ALL.iter().map(|s| s.as_str()).collect();
        assert_eq!(names, ["off", "armed", "locked", "refused", "hook_active"]);
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        assert_eq!(ps.state(), (PowerSaveState::Armed, None));
        ps.step(0, Some(Some(false)), at(b, 0.0), &mut nvml);
        ps.step(0, Some(Some(false)), at(b, 8.0), &mut nvml);
        assert_eq!(ps.state(), (PowerSaveState::Locked, None));
        nvml.release_results.push_back(Err(transient()));
        ps.step(0, Some(Some(true)), at(b, 9.0), &mut nvml);
        let (state, reason) = ps.state();
        assert_eq!(state, PowerSaveState::Locked);
        assert!(reason.is_some_and(|r| r.contains("release pending")));
        ps.step(0, Some(Some(true)), at(b, 10.0), &mut nvml);
        assert_eq!(ps.state(), (PowerSaveState::Armed, None));
        nvml.lock_results.push_back(Err(transient()));
        ps.step(0, Some(Some(false)), at(b, 11.0), &mut nvml);
        ps.step(0, Some(Some(false)), at(b, 19.0), &mut nvml);
        let (state, reason) = ps.state();
        assert_eq!(state, PowerSaveState::Armed);
        assert!(reason.is_some_and(|r| r.contains("retrying")));
        nvml.lock_results
            .push_back(Err(PowerSaveError::Refused("NVML rc=4".into())));
        ps.step(0, Some(Some(false)), at(b, 49.0), &mut nvml);
        assert_eq!(
            ps.state(),
            (PowerSaveState::Refused, Some("NVML rc=4".into()))
        );

        let mut hooks = MockHooks::default();
        let mut hp = PowerSaveMemLock::new(7001).unwrap().with_hooks(true);
        hp.step(0, Some(Some(false)), at(b, 0.0), &mut hooks);
        hp.step(0, Some(Some(false)), at(b, 8.0), &mut hooks);
        hooks.finished = Some((PowerSaveAction::Lock(7001), Ok(())));
        hp.step(0, None, at(b, 9.0), &mut hooks);
        assert_eq!(hp.state(), (PowerSaveState::HookActive, None));
    }

    /// Proposal P3.1: every transition that may have changed the memory clock asks for a
    /// Layer A canary; starting a hook, a refused lock and read-backs do not.
    #[test]
    fn power_save_requests_a_canary_after_each_switch() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        let mut canaries = 0;
        let mut feed = |ps: &mut PowerSaveMemLock, nvml: &mut MockNvml, disp, t| {
            for ev in ps.step(0, Some(disp), at(b, t), nvml) {
                canaries += u32::from(ev.wants_canary());
            }
        };
        for cycle in 0..3 {
            let t0 = f64::from(cycle) * 20.0;
            feed(&mut ps, &mut nvml, Some(false), t0);
            feed(&mut ps, &mut nvml, Some(false), t0 + 8.0);
            feed(&mut ps, &mut nvml, Some(true), t0 + 9.0);
        }
        assert_eq!(canaries, 6, "one canary per lock and per release");
        assert!(!PowerSaveEvent::Started(PowerSaveAction::Release).wants_canary());
        let refused = PowerSaveEvent::LockFailed {
            error: PowerSaveError::Refused("rc=4".into()),
            retry_in: None,
        };
        assert!(!refused.wants_canary());
        let half_applied = PowerSaveEvent::LockFailed {
            error: PowerSaveError::Failed {
                detail: "timeout".into(),
                maybe_applied: true,
            },
            retry_in: Some(Duration::from_secs(30)),
        };
        assert!(half_applied.wants_canary());
    }

    /// Proposal P3.2: a canary fault while the lock is held releases it at once (display still
    /// off), keeps ownership until the release is confirmed (a failed release is retried), and
    /// turns power-save off for the run. A fault with nothing held changes nothing.
    #[test]
    fn power_save_reverts_and_turns_off_after_a_canary_fault_while_locked() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        assert!(!ps.on_canary_fault(), "nothing held: no revert");
        ps.step(0, Some(Some(false)), at(b, 0.0), &mut nvml);
        ps.step(0, Some(Some(false)), at(b, 8.0), &mut nvml);
        assert!(ps.ownership().is_owned());
        assert!(ps.on_canary_fault());
        assert!(!ps.on_canary_fault(), "reported once");
        // The release does not wait for a display sample; the first attempt fails.
        nvml.release_results.push_back(Err(transient()));
        let ev = ps.step(0, None, at(b, 8.5), &mut nvml);
        assert!(matches!(ev[..], [PowerSaveEvent::ReleaseFailed { .. }]));
        assert!(ps.ownership().is_owned());
        assert_eq!(ps.state().0, PowerSaveState::Locked);
        let ev = ps.step(0, Some(Some(false)), at(b, 9.0), &mut nvml);
        assert_eq!(ev, vec![PowerSaveEvent::Released]);
        assert!(!ps.ownership().is_owned());
        let (state, reason) = ps.state();
        assert_eq!(state, PowerSaveState::Off);
        assert!(reason.is_some_and(|r| r.contains("canary")));
        // Off for the run: the display staying off never locks again.
        for t in 0..20 {
            assert!(
                ps.step(0, Some(Some(false)), at(b, 10.0 + f64::from(t)), &mut nvml)
                    .is_empty()
            );
        }
        assert_eq!(nvml.locks, 1);

        // A fault while an on-hook is still running reverts once it lands.
        let mut hooks = MockHooks::default();
        let mut hp = PowerSaveMemLock::new(7001).unwrap().with_hooks(true);
        hp.step(0, Some(Some(false)), at(b, 0.0), &mut hooks);
        hp.step(0, Some(Some(false)), at(b, 8.0), &mut hooks);
        assert!(hp.on_canary_fault());
        hooks.finished = Some((PowerSaveAction::Lock(7001), Ok(())));
        let ev = hp.step(0, None, at(b, 9.0), &mut hooks);
        assert_eq!(
            ev,
            vec![
                PowerSaveEvent::Locked(7001),
                PowerSaveEvent::Started(PowerSaveAction::Release)
            ]
        );
    }

    /// Locks a direct NVML GPU (display off for 8 s, from `b + 0` to `b + 8`).
    fn lock_direct(ps: &mut PowerSaveMemLock, nvml: &mut MockNvml, b: Instant) {
        ps.step(0, Some(Some(false)), at(b, 0.0), nvml);
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 8.0), nvml),
            vec![PowerSaveEvent::Locked(7001)]
        );
    }

    /// Open question (a): the P3 SM-clock ceiling is the saved `[xbar]` knee, else 1,800 MHz
    /// (between the measured paying 1,717 MHz and losing 1,942 MHz points); above it the
    /// direct route refuses and the hook route only warns.
    #[test]
    fn power_save_p3_sm_ceiling_is_the_saved_knee_or_1800_mhz() {
        assert_eq!(POWER_SAVE_P3_DEFAULT_CEILING_MHZ, 1_800);
        assert_eq!(power_save_p3_sm_ceiling_mhz(None, None), 1_800);
        assert_eq!(power_save_p3_sm_ceiling_mhz(Some(1_750), None), 1_750);
        assert_eq!(
            p3_sm_clock_verdict(false, 1_717, None, None),
            P3SmClockVerdict::Within
        );
        assert_eq!(
            p3_sm_clock_verdict(false, 1_800, None, None),
            P3SmClockVerdict::Within
        );
        let P3SmClockVerdict::Refuse(r) = p3_sm_clock_verdict(false, 2_974, None, None) else {
            panic!("uncapped 2,974 MHz must refuse");
        };
        assert!(r.contains("SM clock 2,974 MHz"), "{r}");
        assert!(r.contains("P3 ceiling of 1,800 MHz"), "{r}");
        assert!(r.contains("docs/USER_GUIDE.md"), "{r}");
        assert!(r.contains("FP8 Efficiency"), "{r}");
        let P3SmClockVerdict::Refuse(k) = p3_sm_clock_verdict(false, 1_780, Some(1_750), None)
        else {
            panic!("1,780 MHz above a 1,750 MHz knee must refuse");
        };
        assert!(k.contains("1,750 MHz") && k.contains("[xbar] knee"), "{k}");
        assert!(matches!(
            p3_sm_clock_verdict(true, 2_974, None, None),
            P3SmClockVerdict::Warn(_)
        ));
        assert_eq!(
            p3_sm_clock_verdict(true, 1_717, None, None),
            P3SmClockVerdict::Within
        );
    }

    /// `--preset efficiency` arms the direct route (Q5) but does not cap the SM clock: an
    /// uncapped read-back of 2,974 MHz releases P3 through the M1 path and parks the GPU in
    /// `refused` for the run.
    #[test]
    fn power_save_releases_and_refuses_when_the_read_back_sm_clock_is_uncapped() {
        assert_eq!(
            direct_power_save_arm_decision(false, true, None, None, false),
            Ok(())
        );
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        lock_direct(&mut ps, &mut nvml, b);
        // Inside the settle window: sampled, no decision yet.
        assert_eq!(ps.observe_sm_clock(at(b, 8.5), Some(2_975)), None);
        assert_eq!(ps.observe_sm_clock(at(b, 9.0), Some(2_960)), None);
        let ev = ps.observe_sm_clock(at(b, 9.5), Some(2_974));
        let Some(PowerSaveEvent::SmClockAboveCeiling {
            released: true,
            detail,
        }) = ev
        else {
            panic!("expected a release, got {ev:?}");
        };
        assert!(detail.contains("SM clock 2,974 MHz"), "{detail}");
        // The release goes out on the next tick, display still off, and is retried until
        // confirmed (Audit M1): ownership only drops on success.
        nvml.release_results.push_back(Err(transient()));
        let ev = ps.step(0, None, at(b, 10.0), &mut nvml);
        assert!(matches!(ev[..], [PowerSaveEvent::ReleaseFailed { .. }]));
        assert!(ps.ownership().is_owned());
        assert_eq!(
            ps.step(0, Some(Some(false)), at(b, 11.0), &mut nvml),
            vec![PowerSaveEvent::Released]
        );
        assert!(!ps.ownership().is_owned());
        let (state, reason) = ps.state();
        assert_eq!(state, PowerSaveState::Refused);
        assert!(
            reason
                .as_deref()
                .is_some_and(|r| r.contains("2,974 MHz") && r.contains("P3 ceiling of 1,800 MHz")),
            "{reason:?}"
        );
        for t in 0..20 {
            assert!(
                ps.step(0, Some(Some(false)), at(b, 12.0 + f64::from(t)), &mut nvml)
                    .is_empty()
            );
        }
        assert_eq!((nvml.locks, nvml.releases), (1, 2));
    }

    /// The measured paying point (1,717 MHz at P3) stays locked; a saved knee of 1,750 MHz is
    /// the ceiling instead of 1,800 MHz, so 1,780 MHz is refused there.
    #[test]
    fn power_save_sm_guard_keeps_1717_and_uses_the_saved_knee() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        lock_direct(&mut ps, &mut nvml, b);
        assert_eq!(ps.observe_sm_clock(at(b, 9.0), Some(1_717)), None);
        assert_eq!(ps.observe_sm_clock(at(b, 9.5), Some(1_717)), None);
        for t in 0..30 {
            assert_eq!(
                ps.observe_sm_clock(at(b, 10.0 + f64::from(t)), Some(1_717)),
                None
            );
        }
        assert!(ps.step(0, None, at(b, 40.0), &mut nvml).is_empty());
        assert_eq!(ps.state(), (PowerSaveState::Locked, None));

        let mut nvml = MockNvml::new();
        let mut kp = PowerSaveMemLock::new(7001)
            .unwrap()
            .with_xbar_knee(Some(1_750));
        lock_direct(&mut kp, &mut nvml, b);
        assert!(matches!(
            kp.observe_sm_clock(at(b, 9.5), Some(1_780)),
            Some(PowerSaveEvent::SmClockAboveCeiling { released: true, .. })
        ));
        assert_eq!(
            kp.step(0, None, at(b, 10.0), &mut nvml),
            vec![PowerSaveEvent::Released]
        );
        let (state, reason) = kp.state();
        assert_eq!(state, PowerSaveState::Refused);
        assert!(reason.is_some_and(|r| r.contains("1,750 MHz")));
    }

    /// While held: an SM clock above the ceiling for 10 s continuously (a later LACT profile
    /// switch) releases and refuses once; a 5 s blip does not.
    #[test]
    fn power_save_sm_guard_refuses_after_10_s_above_the_ceiling_while_held() {
        let b = Instant::now();
        let mut nvml = MockNvml::new();
        let mut ps = PowerSaveMemLock::new(7001).unwrap();
        lock_direct(&mut ps, &mut nvml, b);
        assert_eq!(ps.observe_sm_clock(at(b, 9.5), Some(1_717)), None);
        // A 5 s blip, then back under the ceiling: stays locked.
        for t in 0..=5 {
            assert_eq!(
                ps.observe_sm_clock(at(b, 20.0 + f64::from(t)), Some(2_400)),
                None
            );
        }
        assert_eq!(ps.observe_sm_clock(at(b, 26.0), Some(1_717)), None);
        assert_eq!(ps.state(), (PowerSaveState::Locked, None));
        // 10 s above the ceiling continuously: released and refused, once.
        for t in 0..10 {
            assert_eq!(
                ps.observe_sm_clock(at(b, 30.0 + f64::from(t)), Some(2_400)),
                None,
                "t={t}"
            );
        }
        assert!(matches!(
            ps.observe_sm_clock(at(b, 40.0), Some(2_400)),
            Some(PowerSaveEvent::SmClockAboveCeiling { released: true, .. })
        ));
        assert_eq!(ps.observe_sm_clock(at(b, 41.0), Some(2_400)), None);
        assert_eq!(
            ps.step(0, None, at(b, 41.0), &mut nvml),
            vec![PowerSaveEvent::Released]
        );
        assert_eq!(ps.state().0, PowerSaveState::Refused);
        assert_eq!(ps.observe_sm_clock(at(b, 60.0), Some(2_400)), None);
    }

    /// Hook route: the user's hook profile owns the clocks, so an SM clock above the ceiling
    /// is one warning per lock and the GPU stays `hook_active`; nothing is released.
    #[test]
    fn power_save_sm_guard_only_warns_on_the_hook_route() {
        let b = Instant::now();
        let mut hooks = MockHooks::default();
        let mut hp = PowerSaveMemLock::new(7001).unwrap().with_hooks(true);
        hp.step(0, Some(Some(false)), at(b, 0.0), &mut hooks);
        hp.step(0, Some(Some(false)), at(b, 8.0), &mut hooks);
        hooks.finished = Some((PowerSaveAction::Lock(7001), Ok(())));
        assert_eq!(
            hp.step(0, None, at(b, 9.0), &mut hooks),
            vec![PowerSaveEvent::Locked(7001)]
        );
        let ev = hp.observe_sm_clock(at(b, 10.5), Some(2_974));
        assert!(
            matches!(
                ev,
                Some(PowerSaveEvent::SmClockAboveCeiling {
                    released: false,
                    ..
                })
            ),
            "{ev:?}"
        );
        // One warning per lock: held above the ceiling for a minute, nothing more.
        for t in 0..60 {
            assert_eq!(
                hp.observe_sm_clock(at(b, 11.0 + f64::from(t)), Some(2_974)),
                None
            );
            assert!(
                hp.step(0, None, at(b, 11.0 + f64::from(t)), &mut hooks)
                    .is_empty()
            );
        }
        assert_eq!(hp.state(), (PowerSaveState::HookActive, None));
        assert_eq!(hooks.started.len(), 1);
    }
}

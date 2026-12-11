//! OQ-043 load-release guard for `mine` and `bench` (`bench-pipeline` / `bench`).
//!
//! Under a power-capped full SM clock lock with a high core V/f offset (`> +210 MHz`),
//! releasing GPU load lets Blackwell snap the SM clock from the loaded power-capped
//! frequency (e.g. `~2,312 MHz`) up to the full lock (e.g. `2,550 MHz`) at a voltage
//! below the stability floor for that clock, causing `NVRM: Xid 62` -> `Xid 154` -> reboot
//! (see internal test notes, OQ-043).
//!
//! Two cooperating protections (active ONLY when the miner itself owns a full SM lock and
//! the applied core offset is strictly above `+210 MHz`):
//! 1. **Runtime lock tightener (primary):** after `>= 10 s` of active GPU load, compute the
//!    median loaded SM clock `f_loaded`. If `f_lock > snap_15mhz(f_loaded + 45)`, tighten the
//!    full SM lock to `non_binding_max_full_lock_mhz(f_loaded, f_lock)` (never raising above
//!    the user's requested lock) and re-check at most once per 60 s.
//! 2. **Offset-0-before-drain (belt and braces):** on clean shutdown, `SIGINT`/`SIGTERM`, GPU
//!    quarantine, and known idle gaps (`no job > 2 s`), write core offset `0` while the SM lock
//!    and last GPU launches are still in flight, then run the existing `release_ops` plan.

use std::time::{Duration, Instant};

use crate::autotune::{
    MAX_NON_BINDING_LOCK_HEADROOM_MHZ, non_binding_max_full_lock_mhz, snap_15mhz,
};
use crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ;
use crate::mem_switch::SmLock;

/// Core V/f offset threshold (MHz): guard activates only strictly above this value (`> +210 MHz`).
pub const OQ043_OFFSET_THRESHOLD_MHZ: i32 = AUTOTUNE_MAX_CORE_OFFSET_MHZ;
/// Minimum continuous active-load warm-up before the first lock-tightening evaluation.
pub const OQ043_WARMUP: Duration = Duration::from_secs(10);
/// Minimum interval between subsequent lock-tightening evaluations.
pub const OQ043_RECHECK_INTERVAL: Duration = Duration::from_secs(60);
/// Known idle-gap threshold (`no job > 2 s`) before proactively zeroing core offset.
pub const OQ043_IDLE_GAP: Duration = Duration::from_secs(2);
/// Maximum SM clock samples retained per window (5 Hz * 60 s = 300).
const MAX_WINDOW_SAMPLES: usize = 300;

/// Pure evaluation outcome for one loaded SM clock median.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TightenDecision {
    Tighten {
        old_lock_mhz: u32,
        new_lock_mhz: u32,
        f_loaded_mhz: u32,
        offset_mhz: i32,
    },
    WithinHeadroom {
        lock_mhz: u32,
        f_loaded_mhz: u32,
        threshold_mhz: u32,
    },
}

/// Computes the median of positive SM clock samples (rounded midpoint for even counts).
pub fn median_sm_clock_mhz(samples: &[u32]) -> Option<u32> {
    let mut vals: Vec<u32> = samples.iter().copied().filter(|&v| v > 0).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_unstable();
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((u64::from(vals[mid - 1]) + u64::from(vals[mid])).div_ceil(2) as u32)
    }
}

/// Pure OQ-043 lock-tightening decision reusing `autotune::{snap_15mhz, non_binding_max_full_lock_mhz}`.
///
/// Fires strictly when `active_lock > snap_15mhz(f_loaded + 45)` and `f_loaded > 210 MHz`.
/// Never raises the lock above `user_lock_mhz` or `active_lock_mhz`.
pub fn evaluate_tighten(
    user_lock_mhz: u32,
    active_lock_mhz: u32,
    f_loaded_mhz: u32,
    offset_mhz: i32,
) -> TightenDecision {
    let cur = active_lock_mhz.min(user_lock_mhz);
    let threshold = snap_15mhz(f_loaded_mhz.saturating_add(MAX_NON_BINDING_LOCK_HEADROOM_MHZ));
    if f_loaded_mhz > 210 && cur > threshold {
        let new_lock =
            non_binding_max_full_lock_mhz(f64::from(f_loaded_mhz), cur).min(user_lock_mhz);
        if new_lock < cur {
            return TightenDecision::Tighten {
                old_lock_mhz: cur,
                new_lock_mhz: new_lock,
                f_loaded_mhz,
                offset_mhz,
            };
        }
    }
    TightenDecision::WithinHeadroom {
        lock_mhz: cur,
        f_loaded_mhz,
        threshold_mhz: threshold,
    }
}

/// Action returned by [`Oq043Guard::observe_sm_clock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Oq043Action {
    /// Rewrite the GPU's full SM clock lock to `new_lock_mhz`, then call [`Oq043Guard::confirm_tightened`].
    TightenLock {
        old_lock_mhz: u32,
        new_lock_mhz: u32,
        f_loaded_mhz: u32,
        offset_mhz: i32,
    },
    /// Guard is inactive; caller logs the formatted line once.
    LogInactiveOnce(String),
}

impl Oq043Action {
    pub fn format_log_line(&self) -> String {
        match self {
            Self::TightenLock {
                old_lock_mhz,
                new_lock_mhz,
                f_loaded_mhz,
                offset_mhz,
            } => format!(
                "[OQ-043] tightened full SM lock {old_lock_mhz} -> {new_lock_mhz} MHz (f_loaded={f_loaded_mhz}, offset=+{offset_mhz})"
            ),
            Self::LogInactiveOnce(reason) => format!("[OQ-043] inactive ({reason})"),
        }
    }
}

#[derive(Debug, Clone)]
enum GuardMode {
    Inactive {
        reason: String,
        logged: bool,
    },
    Armed {
        user_lock_mhz: u32,
        active_lock_mhz: u32,
        offset_mhz: i32,
        load_started_at: Option<Instant>,
        last_check_at: Option<Instant>,
        samples: Vec<u32>,
        has_tightened: bool,
        within_headroom_logged: bool,
    },
}

/// Per-GPU runtime OQ-043 load-release guard state machine.
#[derive(Debug, Clone)]
pub struct Oq043Guard {
    mode: GuardMode,
}

impl Oq043Guard {
    /// Constructs the guard from the miner's own SM lock state and applied core offset.
    pub fn new(owned_sm_lock: SmLock, applied_offset_mhz: Option<i32>) -> Self {
        let mode = match (owned_sm_lock, applied_offset_mhz) {
            (SmLock::Released, _) => GuardMode::Inactive {
                reason: "no full SM lock".into(),
                logged: false,
            },
            (SmLock::Cap(c), _) => GuardMode::Inactive {
                reason: format!("SM clock is a cap ({c} MHz), not a full lock"),
                logged: false,
            },
            (SmLock::Full(_), None) => GuardMode::Inactive {
                reason: "no core offset applied (<= +210 MHz)".into(),
                logged: false,
            },
            (SmLock::Full(_), Some(off)) if off <= OQ043_OFFSET_THRESHOLD_MHZ => {
                GuardMode::Inactive {
                    reason: format!("offset {off:+} MHz <= +{OQ043_OFFSET_THRESHOLD_MHZ} MHz"),
                    logged: false,
                }
            }
            (SmLock::Full(lock_mhz), Some(offset_mhz)) => GuardMode::Armed {
                user_lock_mhz: lock_mhz,
                active_lock_mhz: lock_mhz,
                offset_mhz,
                load_started_at: None,
                last_check_at: None,
                samples: Vec::with_capacity(64),
                has_tightened: false,
                within_headroom_logged: false,
            },
        };
        Self { mode }
    }

    /// Returns `true` when the guard is armed (miner owns a full SM lock and offset > +210 MHz).
    pub fn is_armed(&self) -> bool {
        matches!(self.mode, GuardMode::Armed { .. })
    }

    /// Returns the currently active full SM lock MHz if armed.
    #[cfg(test)]
    pub fn active_lock_mhz(&self) -> Option<u32> {
        match self.mode {
            GuardMode::Armed {
                active_lock_mhz, ..
            } => Some(active_lock_mhz),
            GuardMode::Inactive { .. } => None,
        }
    }

    /// Returns `[OQ-043] inactive (<reason>)` once if the guard is statically inactive at startup.
    pub fn take_startup_inactive_log(&mut self) -> Option<String> {
        if let GuardMode::Inactive { reason, logged } = &mut self.mode
            && !*logged
        {
            *logged = true;
            return Some(format!("[OQ-043] inactive ({reason})"));
        }
        None
    }

    /// Updates the tracked applied offset (for example after V/f backoff or thermal derating).
    /// If the offset drops to `<= +210 MHz`, the guard becomes inactive.
    pub fn update_applied_offset(&mut self, new_offset_mhz: i32) {
        if let GuardMode::Armed { offset_mhz, .. } = &mut self.mode {
            if new_offset_mhz <= OQ043_OFFSET_THRESHOLD_MHZ {
                self.mode = GuardMode::Inactive {
                    reason: format!(
                        "offset lowered to {new_offset_mhz:+} MHz <= +{OQ043_OFFSET_THRESHOLD_MHZ} MHz"
                    ),
                    logged: false,
                };
            } else {
                *offset_mhz = new_offset_mhz;
            }
        }
    }

    /// Feeds one SM clock observation at `now`.
    ///
    /// When `is_loaded` is false, the warm-up timer and sample buffer reset so idle clocks never
    /// skew `f_loaded`. When `is_loaded` is true, evaluates after `>= 10 s` warm-up and then at
    /// most once every `60 s`.
    pub fn observe_sm_clock(
        &mut self,
        now: Instant,
        is_loaded: bool,
        sm_clock_mhz: Option<u32>,
    ) -> Option<Oq043Action> {
        match &mut self.mode {
            GuardMode::Inactive { reason, logged } => {
                if !*logged {
                    *logged = true;
                    return Some(Oq043Action::LogInactiveOnce(reason.clone()));
                }
                None
            }
            GuardMode::Armed {
                user_lock_mhz,
                active_lock_mhz,
                offset_mhz,
                load_started_at,
                last_check_at,
                samples,
                has_tightened,
                within_headroom_logged,
            } => {
                if !is_loaded {
                    *load_started_at = None;
                    samples.clear();
                    return None;
                }
                let started = *load_started_at.get_or_insert(now);
                if let Some(clk) = sm_clock_mhz
                    && clk > 210
                {
                    if samples.len() >= MAX_WINDOW_SAMPLES {
                        samples.remove(0);
                    }
                    samples.push(clk);
                }
                let due = match *last_check_at {
                    None => now.saturating_duration_since(started) >= OQ043_WARMUP,
                    Some(prev) => now.saturating_duration_since(prev) >= OQ043_RECHECK_INTERVAL,
                };
                if !due {
                    return None;
                }
                let f_loaded = median_sm_clock_mhz(samples)?;
                samples.clear();
                *last_check_at = Some(now);
                match evaluate_tighten(*user_lock_mhz, *active_lock_mhz, f_loaded, *offset_mhz) {
                    TightenDecision::Tighten {
                        old_lock_mhz,
                        new_lock_mhz,
                        f_loaded_mhz,
                        offset_mhz,
                    } => Some(Oq043Action::TightenLock {
                        old_lock_mhz,
                        new_lock_mhz,
                        f_loaded_mhz,
                        offset_mhz,
                    }),
                    TightenDecision::WithinHeadroom {
                        lock_mhz,
                        f_loaded_mhz,
                        threshold_mhz,
                    } => {
                        if !*has_tightened && !*within_headroom_logged {
                            *within_headroom_logged = true;
                            Some(Oq043Action::LogInactiveOnce(format!(
                                "lock {lock_mhz} MHz within f_loaded={f_loaded_mhz} + 45 MHz ({threshold_mhz} MHz)"
                            )))
                        } else {
                            None
                        }
                    }
                }
            }
        }
    }

    /// Lowers the tracked lock after another writer (the SDC backoff controller) stepped the SM
    /// clock lock down, so a later [`Self::observe_sm_clock`] can never tighten to a value above
    /// it (which would raise the real lock). Never raises the tracked lock.
    pub fn lower_active_lock(&mut self, lock_mhz: u32) {
        if let GuardMode::Armed {
            user_lock_mhz,
            active_lock_mhz,
            ..
        } = &mut self.mode
        {
            *user_lock_mhz = (*user_lock_mhz).min(lock_mhz);
            *active_lock_mhz = (*active_lock_mhz).min(lock_mhz);
        }
    }

    /// Confirms that the NVML full-lock write succeeded, updating the active lock monotonically.
    pub fn confirm_tightened(&mut self, new_lock_mhz: u32) {
        if let GuardMode::Armed {
            user_lock_mhz,
            active_lock_mhz,
            has_tightened,
            ..
        } = &mut self.mode
        {
            *active_lock_mhz = new_lock_mhz.min(*user_lock_mhz).min(*active_lock_mhz);
            *has_tightened = true;
        }
    }
}

/// Returns `true` when an owned SM lock + applied core offset requires writing offset 0 before
/// draining GPU load (OQ-043 belt-and-braces).
pub fn needs_offset_zero_before_drain(
    full_core_lock: bool,
    applied_offset_mhz: Option<i32>,
) -> bool {
    full_core_lock && applied_offset_mhz.is_some_and(|off| off > OQ043_OFFSET_THRESHOLD_MHZ)
}

/// Abstract teardown target for testing and enforcing OQ-043 shutdown order:
/// offset `0` -> drain GPU load -> existing `release_ops`.
#[cfg_attr(not(test), allow(dead_code))]
pub trait LoadReleaseTarget {
    type Error;
    fn set_core_offset_zero(&mut self) -> Result<(), Self::Error>;
    fn drain_gpu_load(&mut self) -> Result<(), Self::Error>;
    fn run_release_ops(&mut self) -> Result<(), Self::Error>;
}

/// Executes the OQ-043 load-release sequence: when `needs_zero_before_drain` is true, writes core
/// offset `0` while GPU launches and the SM lock are still in flight, then drains GPU load, then
/// runs the existing `release_ops` plan. Best-effort: a failure in one step never skips later steps.
#[cfg_attr(not(test), allow(dead_code))]
pub fn execute_load_release<T: LoadReleaseTarget>(
    needs_zero_before_drain: bool,
    target: &mut T,
) -> Vec<T::Error> {
    let mut errs = Vec::new();
    if needs_zero_before_drain && let Err(e) = target.set_core_offset_zero() {
        errs.push(e);
    }
    if let Err(e) = target.drain_gpu_load() {
        errs.push(e);
    }
    if let Err(e) = target.run_release_ops() {
        errs.push(e);
    }
    errs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem_switch::{MemSwitchOp, release_ops};

    #[test]
    fn guard_math_fires_on_b6_hazard_and_snaps_to_15mhz() {
        // B6 crash point: lock 2550, f_loaded 2312, offset +760 -> snap_15mhz(2357) = 2355.
        let d = evaluate_tighten(2550, 2550, 2312, 760);
        assert_eq!(
            d,
            TightenDecision::Tighten {
                old_lock_mhz: 2550,
                new_lock_mhz: 2355,
                f_loaded_mhz: 2312,
                offset_mhz: 760,
            }
        );
        assert_eq!(2355 % 15, 0);

        // 15 MHz above threshold: f_loaded = 2300 -> threshold = snap_15mhz(2345) = 2340; lock 2355 fires.
        let d = evaluate_tighten(2355, 2355, 2300, 1000);
        assert_eq!(
            d,
            TightenDecision::Tighten {
                old_lock_mhz: 2355,
                new_lock_mhz: 2340,
                f_loaded_mhz: 2300,
                offset_mhz: 1000,
            }
        );
    }

    #[test]
    fn guard_math_does_not_fire_at_boundary_or_m3_points_and_never_raises_lock() {
        // Exact boundary: f_loaded = 2310 -> snap_15mhz(2355) = 2355; lock 2355 does NOT fire.
        assert_eq!(
            evaluate_tighten(2355, 2355, 2310, 1000),
            TightenDecision::WithinHeadroom {
                lock_mhz: 2355,
                f_loaded_mhz: 2310,
                threshold_mhz: 2355,
            }
        );

        // M3 points (Part 1a): Balanced 1942@1942, Efficiency 1717@1717, Max 2340@2315.
        for (lock, loaded, off) in [(1942, 1942, 900), (1717, 1717, 1000), (2340, 2315, 1000)] {
            assert!(
                matches!(
                    evaluate_tighten(lock, lock, loaded, off),
                    TightenDecision::WithinHeadroom { .. }
                ),
                "M3 point lock={lock} loaded={loaded} should stay inactive"
            );
        }

        // Never raises above user's value or above an already-tightened active lock.
        assert!(matches!(
            evaluate_tighten(2340, 2340, 2400, 1000),
            TightenDecision::WithinHeadroom { lock_mhz: 2340, .. }
        ));
        assert!(matches!(
            evaluate_tighten(2550, 2355, 2450, 760),
            TightenDecision::WithinHeadroom { lock_mhz: 2355, .. }
        ));
        // Invalid/idle SM reading (<= 210 MHz) never tightens.
        assert!(matches!(
            evaluate_tighten(2550, 2550, 210, 760),
            TightenDecision::WithinHeadroom { lock_mhz: 2550, .. }
        ));
    }

    #[test]
    fn inactive_cases_log_once_and_never_arm() {
        let cases = [
            (SmLock::Released, Some(1000)),
            (SmLock::Cap(2550), Some(1000)),
            (SmLock::Full(2550), None),
            (SmLock::Full(2550), Some(0)),
            (SmLock::Full(2550), Some(210)),
            (SmLock::Full(2550), Some(-60)),
        ];
        let t0 = Instant::now();
        for (sm, off) in cases {
            let mut g = Oq043Guard::new(sm, off);
            assert!(!g.is_armed(), "sm={sm:?} off={off:?} should be inactive");
            let first = g.take_startup_inactive_log();
            assert!(
                first
                    .as_deref()
                    .is_some_and(|s| s.starts_with("[OQ-043] inactive (")),
                "expected inactive log for sm={sm:?} off={off:?}, got {first:?}"
            );
            assert!(g.take_startup_inactive_log().is_none());
            assert!(
                g.observe_sm_clock(t0 + Duration::from_secs(30), true, Some(2312))
                    .is_none()
            );
        }
    }

    #[test]
    fn runtime_guard_warmup_median_recheck_and_idle_reset() {
        let mut g = Oq043Guard::new(SmLock::Full(2550), Some(760));
        assert!(g.is_armed());
        assert!(g.take_startup_inactive_log().is_none());

        let t0 = Instant::now();
        // Feed samples during 0..9 s warm-up: must NOT fire before 10 s.
        for s in 0..10u64 {
            assert!(
                g.observe_sm_clock(t0 + Duration::from_secs(s), true, Some(2312))
                    .is_none()
            );
        }
        // An idle gap resets the warm-up timer and discards old samples.
        assert!(
            g.observe_sm_clock(t0 + Duration::from_secs(10), false, Some(210))
                .is_none()
        );
        let t1 = t0 + Duration::from_secs(12);
        for s in 0..10u64 {
            let clk = if s == 0 { 2390 } else { 2312 };
            assert!(
                g.observe_sm_clock(t1 + Duration::from_secs(s), true, Some(clk))
                    .is_none()
            );
        }
        // At +10 s from t1, median is 2312 -> fires tighten 2550 -> 2355.
        let act = g
            .observe_sm_clock(t1 + Duration::from_secs(10), true, Some(2312))
            .expect("should tighten after 10 s warm-up");
        assert_eq!(
            act,
            Oq043Action::TightenLock {
                old_lock_mhz: 2550,
                new_lock_mhz: 2355,
                f_loaded_mhz: 2312,
                offset_mhz: 760,
            }
        );
        assert_eq!(
            act.format_log_line(),
            "[OQ-043] tightened full SM lock 2550 -> 2355 MHz (f_loaded=2312, offset=+760)"
        );
        g.confirm_tightened(2355);
        assert_eq!(g.active_lock_mhz(), Some(2355));

        // Re-check at most once per minute: 30 s later with lower clock must NOT fire yet.
        let t_check = t1 + Duration::from_secs(10);
        assert!(
            g.observe_sm_clock(t_check + Duration::from_secs(30), true, Some(2250))
                .is_none()
        );
        // At +60 s from last check, lower clock 2250 -> threshold 2295 < 2355 -> tightens again.
        let act2 = g
            .observe_sm_clock(t_check + Duration::from_secs(60), true, Some(2250))
            .expect("should re-check after 60 s");
        assert_eq!(
            act2,
            Oq043Action::TightenLock {
                old_lock_mhz: 2355,
                new_lock_mhz: 2295,
                f_loaded_mhz: 2250,
                offset_mhz: 760,
            }
        );
        g.confirm_tightened(2295);
        // Never raises lock even if clock rises later.
        assert!(
            g.observe_sm_clock(t_check + Duration::from_secs(125), true, Some(2450))
                .is_none()
        );
        assert_eq!(g.active_lock_mhz(), Some(2295));
    }

    #[test]
    fn backoff_clock_step_down_is_never_raised_by_a_later_tighten() {
        // Autotune: lock 2550, offset +800; SDC backoff steps the real full lock to 2200.
        let mut g = Oq043Guard::new(SmLock::Full(2550), Some(800));
        g.lower_active_lock(2200);
        assert_eq!(g.active_lock_mhz(), Some(2200));
        // f_loaded 2200 at the backed-off lock: 2200 <= snap(2245) -> no write (before the fix
        // this "tightened" 2550 -> 2245, raising the real 2200 lock).
        let t0 = Instant::now();
        let mut out = None;
        for s in 0..=10u64 {
            out = g.observe_sm_clock(t0 + Duration::from_secs(s), true, Some(2200));
        }
        assert!(
            !matches!(out, Some(Oq043Action::TightenLock { .. })),
            "got {out:?}"
        );
        // A real power-capped drop below the backed-off lock still tightens, below 2200.
        let act = g
            .observe_sm_clock(t0 + Duration::from_secs(70), true, Some(2100))
            .expect("re-check after 60 s");
        assert!(
            matches!(act, Oq043Action::TightenLock { new_lock_mhz, .. } if new_lock_mhz < 2200),
            "got {act:?}"
        );
        // lower_active_lock never raises.
        g.lower_active_lock(2400);
        assert!(g.active_lock_mhz().unwrap() <= 2200);
    }

    #[test]
    fn runtime_guard_logs_inactive_once_when_lock_within_headroom() {
        let mut g = Oq043Guard::new(SmLock::Full(2340), Some(1000));
        let t0 = Instant::now();
        for s in 0..10u64 {
            assert!(
                g.observe_sm_clock(t0 + Duration::from_secs(s), true, Some(2315))
                    .is_none()
            );
        }
        let act = g
            .observe_sm_clock(t0 + Duration::from_secs(10), true, Some(2315))
            .expect("first check within headroom should emit inactive log once");
        assert!(
            act.format_log_line().starts_with("[OQ-043] inactive ("),
            "got {}",
            act.format_log_line()
        );
        // Subsequent 60 s re-check within headroom stays silent.
        assert!(
            g.observe_sm_clock(t0 + Duration::from_secs(75), true, Some(2315))
                .is_none()
        );
    }

    #[test]
    fn shutdown_order_zeros_offset_before_drain_and_preserves_release_ops() {
        #[derive(Default)]
        struct MockTarget {
            events: Vec<String>,
            cur_offset: Option<i32>,
        }
        impl LoadReleaseTarget for MockTarget {
            type Error = &'static str;
            fn set_core_offset_zero(&mut self) -> Result<(), Self::Error> {
                self.events.push("offset_0".into());
                self.cur_offset = Some(0);
                Ok(())
            }
            fn drain_gpu_load(&mut self) -> Result<(), Self::Error> {
                self.events.push("drain_load".into());
                Ok(())
            }
            fn run_release_ops(&mut self) -> Result<(), Self::Error> {
                let plan = release_ops(self.cur_offset, Some(0), true, SmLock::Full(2355));
                for op in plan.ops {
                    self.events.push(format!("release:{op:?}"));
                }
                Ok(())
            }
        }

        // Armed (full lock + offset +760): offset 0 MUST precede drain_load, followed by release_ops.
        assert!(needs_offset_zero_before_drain(true, Some(760)));
        let mut t = MockTarget {
            events: Vec::new(),
            cur_offset: Some(760),
        };
        let errs = execute_load_release(true, &mut t);
        assert!(errs.is_empty());
        assert_eq!(
            t.events,
            vec![
                "offset_0".to_string(),
                "drain_load".to_string(),
                format!("release:{:?}", MemSwitchOp::SmCap(2355)),
                format!("release:{:?}", MemSwitchOp::MemReset),
                format!("release:{:?}", MemSwitchOp::SmRelease),
            ]
        );

        // Inactive (offset <= +210): no pre-drain offset write; existing release_ops runs unchanged.
        assert!(!needs_offset_zero_before_drain(true, Some(210)));
        assert!(!needs_offset_zero_before_drain(false, Some(760)));
        let mut t2 = MockTarget {
            events: Vec::new(),
            cur_offset: Some(150),
        };
        let errs2 = execute_load_release(false, &mut t2);
        assert!(errs2.is_empty());
        assert_eq!(
            t2.events,
            vec![
                "drain_load".to_string(),
                format!("release:{:?}", MemSwitchOp::CoreOffset(0)),
                format!("release:{:?}", MemSwitchOp::SmCap(2355)),
                format!("release:{:?}", MemSwitchOp::MemReset),
                format!("release:{:?}", MemSwitchOp::SmRelease),
            ]
        );
    }
}

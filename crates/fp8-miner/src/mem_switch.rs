//! OQ-032: the order of every NVML memory-clock switch.
//!
//! On 2026-11-30 `nvidia-smi -lmc 7001` on the RTX 5090, with an NVML core offset of +1000 MHz
//! applied and the SM clock fully locked at 2,310 MHz, halted the PMU (Xid 62, then Xid 154 and
//! 45) and the GPU needed a reboot. Memory locks set at offset 0, or under lower locked clocks,
//! worked. The trigger (the offset, the full SM lock at a high clock, or both) is not known, so
//! every memory-clock switch the miner makes (a lock to a new value, or a reset) runs with
//! neither:
//!
//! 1. NVML core offset -> 0 (when it is not 0 and the caller may write it),
//! 2. SM full lock -> cap `..=c` (a cap or no lock stays as it is),
//! 3. the memory switch,
//! 4. the SM clock to its final state (a full lock again when memory ends up locked, OQ-027),
//! 5. the core offset to its final value, last.
//!
//! The offset is 0 from step 1 to step 4, so the widened-offset rule (above +210 MHz only under
//! an SM clock cap) holds at every step whenever the final (SM, offset) pair satisfies it. A
//! switch to the memory state already in effect is no switch, and no step runs.
//! See internal test notes OQ-032.

use std::fmt;

use crate::nvml::{NvmlGpuHandle, NvmlSession};

/// Lowest SM clock of the cap the miner writes outside autotune (`-lgc 210,c`).
pub const SM_CAP_MIN_MHZ: u32 = 210;

/// SM clock lock state of one GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmLock {
    #[default]
    Released,
    /// A cap (`min..=c`). On the release paths a cap whose value is unknown is `Cap(0)`.
    Cap(u32),
    /// A full lock (`min = max = c`).
    Full(u32),
}

/// Clock state of one GPU as the caller knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockState {
    /// NVML core offset in effect; `None` when it is not known.
    pub offset_mhz: Option<i32>,
    pub sm: SmLock,
    /// Memory clock lock in effect (`None` = not locked).
    pub mem_mhz: Option<u32>,
}

/// One NVML write of a memory-clock switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSwitchOp {
    CoreOffset(i32),
    SmCap(u32),
    SmFull(u32),
    SmRelease,
    MemLock(u32),
    MemReset,
}

impl MemSwitchOp {
    pub fn is_mem(self) -> bool {
        matches!(self, Self::MemLock(_) | Self::MemReset)
    }
}

/// The writes of one switch, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemSwitchPlan {
    pub ops: Vec<MemSwitchOp>,
    /// The memory switch runs under a core offset that is not 0 (or not known) because the
    /// caller may not write it (D12 external curve, unknown original): callers warn.
    pub offset_kept: bool,
}

fn sm_op(to: SmLock) -> MemSwitchOp {
    match to {
        SmLock::Released => MemSwitchOp::SmRelease,
        SmLock::Cap(c) => MemSwitchOp::SmCap(c),
        SmLock::Full(c) => MemSwitchOp::SmFull(c),
    }
}

/// Steps 1-5 around `mem_op` (see the module docs).
fn dance(
    cur_offset: Option<i32>,
    offset_writable: bool,
    cur_sm: SmLock,
    mem_op: MemSwitchOp,
    final_sm: SmLock,
    final_offset: Option<i32>,
) -> MemSwitchPlan {
    let target_offset = final_offset.or(cur_offset);
    // An unknown offset is lowered when there is a known value to put back, OR unconditionally
    // before MemReset when the caller may write the offset (R5b-06 / OQ-032 crash-recovery safety:
    // never leave a stale unknown core offset active during a memory-clock reset).
    let lower = offset_writable
        && cur_offset != Some(0)
        && (target_offset.is_some() || matches!(mem_op, MemSwitchOp::MemReset));
    let mut ops = Vec::new();
    let mut offset = cur_offset;
    if lower {
        ops.push(MemSwitchOp::CoreOffset(0));
        offset = Some(0);
    }
    let mut sm = cur_sm;
    if let SmLock::Full(c) = sm {
        ops.push(MemSwitchOp::SmCap(c));
        sm = SmLock::Cap(c);
    }
    ops.push(mem_op);
    if final_sm != sm {
        ops.push(sm_op(final_sm));
    }
    if offset_writable
        && let Some(f) = target_offset
        && offset != Some(f)
    {
        ops.push(MemSwitchOp::CoreOffset(f));
    }
    MemSwitchPlan {
        ops,
        offset_kept: !lower && cur_offset != Some(0),
    }
}

/// The writes that move memory from `cur.mem_mhz` to `target_mem` (`None` = reset) and leave
/// the SM clock at `final_sm` and the offset at `final_offset_mhz` (`None` = as it is now).
/// Empty when memory is already at `target_mem`: the caller then has no memory switch to make.
/// `offset_writable = false` never writes the offset (the plan says so in `offset_kept`).
pub fn mem_switch_ops(
    cur: ClockState,
    target_mem: Option<u32>,
    final_sm: SmLock,
    final_offset_mhz: Option<i32>,
    offset_writable: bool,
) -> MemSwitchPlan {
    if cur.mem_mhz == target_mem {
        return MemSwitchPlan {
            ops: Vec::new(),
            offset_kept: false,
        };
    }
    let mem_op = target_mem.map_or(MemSwitchOp::MemReset, MemSwitchOp::MemLock);
    dance(
        cur.offset_mhz,
        offset_writable,
        cur.sm,
        mem_op,
        final_sm,
        final_offset_mhz,
    )
}

/// The writes that undo a tune on exit or restore: the memory lock (when `release_mem`) and the
/// SM lock `sm` (the caller's own; `Released` when it holds none) go back to stock and the offset
/// to `final_offset_mhz` (`None`: the caller may not write it). With a memory release the order
/// is the switch order above: offset 0, SM full lock -> cap, memory reset, SM release, offset
/// last. Without one, an offset decrease (or an offset whose current value is unknown) goes
/// before the SM release and an increase after it.
pub fn release_ops(
    cur_offset_mhz: Option<i32>,
    final_offset_mhz: Option<i32>,
    release_mem: bool,
    sm: SmLock,
) -> MemSwitchPlan {
    if release_mem {
        return dance(
            cur_offset_mhz,
            final_offset_mhz.is_some(),
            sm,
            MemSwitchOp::MemReset,
            SmLock::Released,
            final_offset_mhz,
        );
    }
    let offset_first = match (cur_offset_mhz, final_offset_mhz) {
        (_, None) => false,
        (Some(cur), Some(f)) => f < cur,
        (None, Some(_)) => true,
    };
    let mut ops = Vec::new();
    if offset_first && let Some(f) = final_offset_mhz {
        ops.push(MemSwitchOp::CoreOffset(f));
    }
    if sm != SmLock::Released {
        ops.push(MemSwitchOp::SmRelease);
    }
    if !offset_first && let Some(f) = final_offset_mhz {
        ops.push(MemSwitchOp::CoreOffset(f));
    }
    MemSwitchPlan {
        ops,
        offset_kept: false,
    }
}

/// The NVML writes of a switch, implemented by each caller's actuator.
pub trait ClockWriter {
    type Error;
    fn core_offset(&mut self, mhz: i32) -> Result<(), Self::Error>;
    fn sm_cap(&mut self, max_mhz: u32) -> Result<(), Self::Error>;
    fn sm_full(&mut self, mhz: u32) -> Result<(), Self::Error>;
    fn sm_release(&mut self) -> Result<(), Self::Error>;
    fn mem_lock(&mut self, mhz: u32) -> Result<(), Self::Error>;
    fn mem_reset(&mut self) -> Result<(), Self::Error>;
}

pub fn write_op<W: ClockWriter + ?Sized>(w: &mut W, op: MemSwitchOp) -> Result<(), W::Error> {
    match op {
        MemSwitchOp::CoreOffset(m) => w.core_offset(m),
        MemSwitchOp::SmCap(c) => w.sm_cap(c),
        MemSwitchOp::SmFull(c) => w.sm_full(c),
        MemSwitchOp::SmRelease => w.sm_release(),
        MemSwitchOp::MemLock(m) => w.mem_lock(m),
        MemSwitchOp::MemReset => w.mem_reset(),
    }
}

/// Why [`apply_ops`] did not switch the memory clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwitchFailure<E> {
    /// A step before the switch failed (the offset could not be set to 0, or the full SM lock
    /// could not be turned into a cap): the memory clock was not touched.
    Before { op: MemSwitchOp, err: E },
    /// The memory write itself failed.
    Switch { op: MemSwitchOp, err: E },
}

impl<E: fmt::Display> fmt::Display for SwitchFailure<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Before { op, err } => write!(
                f,
                "{op:?} before the memory switch failed ({err}); memory clock not changed (OQ-032)"
            ),
            Self::Switch { op, err } => write!(f, "{op:?} failed ({err})"),
        }
    }
}

/// The writes that put the steps done before the switch back (SM lock first, offset last).
fn rollback_ops(cur: ClockState, done: &[MemSwitchOp]) -> Vec<MemSwitchOp> {
    let mut ops = Vec::new();
    if done.iter().any(|op| matches!(op, MemSwitchOp::SmCap(_))) {
        ops.push(sm_op(cur.sm));
    }
    if done.contains(&MemSwitchOp::CoreOffset(0))
        && let Some(o) = cur.offset_mhz
    {
        ops.push(MemSwitchOp::CoreOffset(o));
    }
    ops
}

/// Steps after the memory switch that failed (the switch itself happened).
pub type AfterFailures<E> = Vec<(MemSwitchOp, E)>;

/// Runs a plan from [`mem_switch_ops`] while tuning. A failure before or at the memory switch
/// stops it and puts the steps already done back (best effort), so the GPU keeps its tune and
/// its old memory state. After the switch every remaining step runs; `Ok` lists those that
/// failed (the memory clock was switched).
pub fn apply_ops<W: ClockWriter + ?Sized>(
    w: &mut W,
    cur: ClockState,
    ops: &[MemSwitchOp],
) -> Result<AfterFailures<W::Error>, SwitchFailure<W::Error>> {
    let switch_at = ops.iter().position(|op| op.is_mem());
    let mut after_failures = Vec::new();
    for (i, &op) in ops.iter().enumerate() {
        if let Err(err) = write_op(w, op) {
            match switch_at {
                Some(s) if i <= s => {
                    for undo in rollback_ops(cur, &ops[..i]) {
                        let _ = write_op(w, undo);
                    }
                    return Err(if i == s {
                        SwitchFailure::Switch { op, err }
                    } else {
                        SwitchFailure::Before { op, err }
                    });
                }
                _ => after_failures.push((op, err)),
            }
        }
    }
    Ok(after_failures)
}

/// Steps of a release that failed (`Some(error)`) or were skipped (`None`).
pub type ReleaseFailures<E> = Vec<(MemSwitchOp, Option<E>)>;

/// Runs a plan from [`release_ops`] on an exit or restore path: every step runs, except that the
/// memory switch is skipped when a step before it failed (it would run under a core offset or a
/// full SM lock). Returns the steps that failed or were skipped.
pub fn run_release<W: ClockWriter + ?Sized>(
    w: &mut W,
    ops: &[MemSwitchOp],
) -> ReleaseFailures<W::Error> {
    let mut failed = Vec::new();
    let mut before_failed = false;
    let mut switched = false;
    for &op in ops {
        if op.is_mem() {
            switched = true;
            if before_failed {
                failed.push((op, None));
                continue;
            }
        }
        if let Err(err) = write_op(w, op) {
            before_failed |= !switched;
            failed.push((op, Some(err)));
        }
    }
    failed
}

/// [`ClockWriter`] over plain NVML calls (`mine`, `--power-save`, the restore journal). A cap is
/// written as `sm_cap_min_mhz..=c`.
pub struct NvmlClockWriter<'a> {
    pub session: &'a NvmlSession,
    pub handle: &'a NvmlGpuHandle,
    pub sm_cap_min_mhz: u32,
}

impl ClockWriter for NvmlClockWriter<'_> {
    type Error = u32;
    fn core_offset(&mut self, mhz: i32) -> Result<(), u32> {
        self.session.set_core_clock_offset_mhz(self.handle, mhz)
    }
    fn sm_cap(&mut self, max_mhz: u32) -> Result<(), u32> {
        self.session
            .set_gpu_locked_clocks(self.handle, self.sm_cap_min_mhz.min(max_mhz), max_mhz)
    }
    fn sm_full(&mut self, mhz: u32) -> Result<(), u32> {
        self.session.set_gpu_locked_clocks(self.handle, mhz, mhz)
    }
    fn sm_release(&mut self) -> Result<(), u32> {
        self.session.reset_gpu_locked_clocks(self.handle)
    }
    fn mem_lock(&mut self, mhz: u32) -> Result<(), u32> {
        self.session.set_mem_locked_clocks(self.handle, mhz, mhz)
    }
    fn mem_reset(&mut self) -> Result<(), u32> {
        self.session.reset_mem_locked_clocks(self.handle)
    }
}

#[cfg(test)]
mod tests {
    use super::MemSwitchOp::*;
    use super::*;

    const WIDE: i32 = 210;
    const WIDE_CAP: u32 = 2550;

    fn st(offset: i32, sm: SmLock, mem: Option<u32>) -> ClockState {
        ClockState {
            offset_mhz: Some(offset),
            sm,
            mem_mhz: mem,
        }
    }

    /// The state after each op, starting from `cur`.
    fn simulate(cur: ClockState, ops: &[MemSwitchOp]) -> Vec<(MemSwitchOp, ClockState)> {
        let mut s = cur;
        ops.iter()
            .map(|&op| {
                match op {
                    CoreOffset(o) => s.offset_mhz = Some(o),
                    SmCap(c) => s.sm = SmLock::Cap(c),
                    SmFull(c) => s.sm = SmLock::Full(c),
                    SmRelease => s.sm = SmLock::Released,
                    MemLock(m) => s.mem_mhz = Some(m),
                    MemReset => s.mem_mhz = None,
                }
                (op, s)
            })
            .collect()
    }

    /// Widened offsets only under an SM clock cap of at most 2,550 MHz.
    fn widened_ok(s: ClockState) -> bool {
        match s.offset_mhz {
            Some(o) if o > WIDE => {
                matches!(s.sm, SmLock::Cap(c) | SmLock::Full(c) if c <= WIDE_CAP)
            }
            _ => true,
        }
    }

    /// The state the memory write sees (the one before it).
    fn state_at_switch(cur: ClockState, ops: &[MemSwitchOp]) -> Option<ClockState> {
        let s = ops.iter().position(|op| op.is_mem())?;
        Some(if s == 0 {
            cur
        } else {
            simulate(cur, ops)[s - 1].1
        })
    }

    /// The 2026-11-30 incident: Max, +1000 MHz, SM locked 2,310, `-lmc 7001`.
    #[test]
    fn oq032_incident_switches_at_offset_zero_under_a_cap() {
        let cur = st(1000, SmLock::Full(2310), Some(14001));
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(2310), None, true);
        assert_eq!(
            plan.ops,
            vec![
                CoreOffset(0),
                SmCap(2310),
                MemLock(7001),
                SmFull(2310),
                CoreOffset(1000)
            ]
        );
        assert!(!plan.offset_kept);
        // From P1 unlocked (the reset in the incident) to the same end state.
        let cur = st(1000, SmLock::Full(2310), None);
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(2310), Some(1000), true);
        assert_eq!(plan.ops[..3], [CoreOffset(0), SmCap(2310), MemLock(7001)]);
    }

    #[test]
    fn no_switch_no_dance() {
        let cur = st(1000, SmLock::Full(2310), Some(7001));
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(1942), Some(900), true);
        assert!(plan.ops.is_empty());
        let cur = st(1000, SmLock::Cap(2310), None);
        assert!(
            mem_switch_ops(cur, None, SmLock::Released, Some(0), true)
                .ops
                .is_empty()
        );
    }

    #[test]
    fn release_reset_then_cap_then_offset() {
        // Power-save release: memory back to P1, SM back to the miner's cap, offset restored.
        let cur = st(1000, SmLock::Full(2310), Some(7001));
        let plan = mem_switch_ops(cur, None, SmLock::Cap(2310), None, true);
        assert_eq!(
            plan.ops,
            vec![CoreOffset(0), SmCap(2310), MemReset, CoreOffset(1000)]
        );
    }

    #[test]
    fn zero_offset_and_cap_need_no_extra_writes() {
        let cur = st(0, SmLock::Cap(1717), None);
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(1717), None, true);
        assert_eq!(plan.ops, vec![MemLock(7001), SmFull(1717)]);
        let cur = st(0, SmLock::Released, Some(7001));
        let plan = mem_switch_ops(cur, None, SmLock::Released, None, true);
        assert_eq!(plan.ops, vec![MemReset]);
    }

    #[test]
    fn unwritable_offset_is_kept_and_reported() {
        let cur = st(150, SmLock::Full(1942), None);
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(1942), Some(0), false);
        assert_eq!(plan.ops, vec![SmCap(1942), MemLock(7001), SmFull(1942)]);
        assert!(plan.offset_kept);
        // An offset of 0 (a LACT curve reads 0 through NVML) is not "kept".
        let cur = st(0, SmLock::Released, None);
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Released, None, false);
        assert!(!plan.offset_kept);
        // Unknown offset and nothing to put back: not lowered, reported.
        let cur = ClockState {
            offset_mhz: None,
            sm: SmLock::Released,
            mem_mhz: None,
        };
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Released, None, true);
        assert_eq!(plan.ops, vec![MemLock(7001)]);
        assert!(plan.offset_kept);
        // Unknown offset with a known final value: lowered, then set.
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Released, Some(120), true);
        assert_eq!(
            plan.ops,
            vec![CoreOffset(0), MemLock(7001), CoreOffset(120)]
        );
    }

    /// Every combination: the memory write sees offset 0 (when writable and known) and no full SM
    /// lock; the final state is the requested one; the widened rule holds at every step when the
    /// start and the end satisfy it; the offset is written last.
    #[test]
    fn invariants_hold_for_every_transition() {
        let offsets = [0, 120, 210, 800, 1000, -60];
        let sms = [
            SmLock::Released,
            SmLock::Cap(1942),
            SmLock::Full(1942),
            SmLock::Cap(2310),
            SmLock::Full(2310),
            SmLock::Full(2700),
        ];
        let mems = [None, Some(7001), Some(14001)];
        for &o in &offsets {
            for &sm in &sms {
                for &mem in &mems {
                    let cur = st(o, sm, mem);
                    for &fo in &offsets {
                        for &fsm in &sms {
                            for &tm in &mems {
                                let plan = mem_switch_ops(cur, tm, fsm, Some(fo), true);
                                if mem == tm {
                                    assert!(plan.ops.is_empty());
                                    continue;
                                }
                                let at = state_at_switch(cur, &plan.ops).unwrap();
                                assert_eq!(at.offset_mhz, Some(0), "{cur:?} -> {plan:?}");
                                assert!(!matches!(at.sm, SmLock::Full(_)), "{cur:?} -> {plan:?}");
                                let steps = simulate(cur, &plan.ops);
                                let end = steps.last().unwrap().1;
                                assert_eq!(end, st(fo, fsm, tm), "{cur:?} -> {plan:?}");
                                assert_eq!(plan.ops.iter().filter(|op| op.is_mem()).count(), 1);
                                if widened_ok(cur) && widened_ok(end) {
                                    for (op, s) in &steps {
                                        assert!(widened_ok(*s), "{cur:?} {op:?} -> {s:?}");
                                    }
                                }
                                // A non-zero final offset is the last write.
                                if fo != 0 {
                                    assert_eq!(plan.ops.last(), Some(&CoreOffset(fo)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn release_ops_order() {
        // Exit after mining at Max with memory locked: offset 0, cap, reset, release, original.
        let plan = release_ops(Some(1000), Some(0), true, SmLock::Full(2310));
        assert_eq!(
            plan.ops,
            vec![CoreOffset(0), SmCap(2310), MemReset, SmRelease]
        );
        let plan = release_ops(Some(1000), Some(150), true, SmLock::Full(2310));
        assert_eq!(
            plan.ops,
            vec![
                CoreOffset(0),
                SmCap(2310),
                MemReset,
                SmRelease,
                CoreOffset(150)
            ]
        );
        // Unknown current offset (journal replay): lowered to 0 first.
        let plan = release_ops(None, Some(0), true, SmLock::Cap(0));
        assert_eq!(plan.ops, vec![CoreOffset(0), MemReset, SmRelease]);
        // The offset is not ours: never written, reported.
        let plan = release_ops(Some(150), None, true, SmLock::Released);
        assert_eq!(plan.ops, vec![MemReset]);
        assert!(plan.offset_kept);
        // No memory lock: decrease before the SM release, increase after.
        assert_eq!(
            release_ops(Some(800), Some(0), false, SmLock::Cap(2310)).ops,
            vec![CoreOffset(0), SmRelease]
        );
        assert_eq!(
            release_ops(Some(0), Some(100), false, SmLock::Cap(2310)).ops,
            vec![SmRelease, CoreOffset(100)]
        );
        assert_eq!(
            release_ops(None, Some(0), false, SmLock::Released).ops,
            vec![CoreOffset(0)]
        );
        assert!(
            release_ops(Some(50), None, false, SmLock::Released)
                .ops
                .is_empty()
        );
    }

    #[derive(Default)]
    struct Mock {
        writes: Vec<MemSwitchOp>,
        fail: Vec<MemSwitchOp>,
    }

    impl Mock {
        fn w(&mut self, op: MemSwitchOp) -> Result<(), String> {
            self.writes.push(op);
            if self.fail.contains(&op) {
                Err(format!("{op:?} refused"))
            } else {
                Ok(())
            }
        }
    }

    impl ClockWriter for Mock {
        type Error = String;
        fn core_offset(&mut self, mhz: i32) -> Result<(), String> {
            self.w(CoreOffset(mhz))
        }
        fn sm_cap(&mut self, c: u32) -> Result<(), String> {
            self.w(SmCap(c))
        }
        fn sm_full(&mut self, c: u32) -> Result<(), String> {
            self.w(SmFull(c))
        }
        fn sm_release(&mut self) -> Result<(), String> {
            self.w(SmRelease)
        }
        fn mem_lock(&mut self, m: u32) -> Result<(), String> {
            self.w(MemLock(m))
        }
        fn mem_reset(&mut self) -> Result<(), String> {
            self.w(MemReset)
        }
    }

    #[test]
    fn apply_ops_rolls_back_and_never_switches_after_a_failed_step() {
        let cur = st(1000, SmLock::Full(2310), None);
        let plan = mem_switch_ops(cur, Some(7001), SmLock::Full(2310), None, true);
        // Offset 0 refused: nothing else is written.
        let mut m = Mock {
            fail: vec![CoreOffset(0)],
            ..Default::default()
        };
        let r = apply_ops(&mut m, cur, &plan.ops);
        assert!(matches!(
            r,
            Err(SwitchFailure::Before {
                op: CoreOffset(0),
                ..
            })
        ));
        assert_eq!(m.writes, vec![CoreOffset(0)]);
        // Cap refused: the offset goes back, memory untouched.
        let mut m = Mock {
            fail: vec![SmCap(2310)],
            ..Default::default()
        };
        let r = apply_ops(&mut m, cur, &plan.ops);
        assert!(matches!(
            r,
            Err(SwitchFailure::Before {
                op: SmCap(2310),
                ..
            })
        ));
        assert_eq!(m.writes, vec![CoreOffset(0), SmCap(2310), CoreOffset(1000)]);
        // Memory refused: SM lock first, then the offset.
        let mut m = Mock {
            fail: vec![MemLock(7001)],
            ..Default::default()
        };
        let r = apply_ops(&mut m, cur, &plan.ops);
        assert!(matches!(r, Err(SwitchFailure::Switch { .. })));
        assert_eq!(
            m.writes,
            vec![
                CoreOffset(0),
                SmCap(2310),
                MemLock(7001),
                SmFull(2310),
                CoreOffset(1000)
            ]
        );
        // A failed full lock after the switch: the offset is still restored, failure reported.
        let mut m = Mock {
            fail: vec![SmFull(2310)],
            ..Default::default()
        };
        let r = apply_ops(&mut m, cur, &plan.ops).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(m.writes, plan.ops);
    }

    #[test]
    fn run_release_skips_the_switch_after_a_failed_step() {
        let plan = release_ops(Some(1000), Some(0), true, SmLock::Full(2310));
        let mut m = Mock {
            fail: vec![CoreOffset(0)],
            ..Default::default()
        };
        let failed = run_release(&mut m, &plan.ops);
        assert_eq!(m.writes, vec![CoreOffset(0), SmCap(2310), SmRelease]);
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[1], (MemReset, None));
        // A failure after the switch does not stop the rest.
        let plan = release_ops(Some(1000), Some(150), true, SmLock::Full(2310));
        let mut m = Mock {
            fail: vec![SmRelease],
            ..Default::default()
        };
        let failed = run_release(&mut m, &plan.ops);
        assert_eq!(m.writes, plan.ops);
        assert_eq!(failed.len(), 1);
    }

    #[test]
    fn mem_reset_emits_core_offset_zero_even_when_current_offset_unknown_and_writable() {
        // B5b-M1 crash-recovery safety: if cur_offset is unknown (None) and final_offset is None
        // on a MemReset while offset_writable is true, still zero the core offset first.
        let cur = ClockState {
            mem_mhz: Some(810),
            sm: SmLock::Full(2310),
            offset_mhz: None,
        };
        let plan = mem_switch_ops(cur, None, SmLock::Released, None, true);
        assert_eq!(plan.ops.first(), Some(&CoreOffset(0)));
        assert!(plan.ops.contains(&MemReset));
    }
}

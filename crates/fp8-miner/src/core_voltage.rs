//! Opt-in experimental core-voltage control (`--core-voltage <mV>`).
//!
//! Policy lives here; the hardware access lives in the closed Fabled kernel library
//! (`fp8_vctl_*` in `fabled_kernels.h`), which reads and writes the GPU's rail floor limit, rail
//! cap limit and V/f curve shift through the NVIDIA driver:
//! - Strictly opt-in; v1 refuses `--core-voltage` together with `--autotune`.
//! - Root only (`geteuid() == 0`) for writes; strict driver allowlist (`["620.70.06"]`), fail-closed,
//!   no `--force` bypass.
//! - Hard range `650..=900` mV (`0` = unchanged); requires an explicit full SM clock lock
//!   (`--core-clock` + `--core-clock-lock`).
//! - Strict PCI BDF targeting.
//! - All read-only structural checks run before any write; `RestoreJournal` is persisted
//!   atomically before the first write.
//! - Apply order: A (rail floor) -> B (V/f curve shift) -> C (rail cap), each with readback.
//! - Restore order: core offset `0` (while lock held) -> cap -> curve shift -> floor -> readback
//!   verification (`WARN` + `"reboot recommended"` on mismatch) -> `release_ops`.

use std::ffi::{CStr, CString, c_char, c_void};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};

use crate::nvml::normalize_pci_bus_id;

/// Strict v1 driver allowlist (fail-closed; no `--force` bypass).
pub const ALLOWED_DRIVERS: &[&str] = &["620.70.06"];

/// Minimum allowed `--core-voltage` target (mV).
pub const MIN_CORE_VOLTAGE_MV: u32 = 650;
/// Maximum allowed `--core-voltage` target (mV).
pub const MAX_CORE_VOLTAGE_MV: u32 = 900;

/// Mandatory sticky-until-reboot warning banner printed before the first voltage write.
pub const STICKY_WARNING_BANNER: &str = "\
WARNING: --core-voltage uses undocumented NVIDIA driver controls.\n\
Treat voltage changes as STICKY UNTIL REBOOT if the process is killed abnormally.\n\
Fabled will attempt to restore the rail floor, rail cap and V/f curve shift on clean exit\n\
and via `fp8-miner restore-state`.";

/// Lowest and highest sane effective rail limit (uV) read back from the driver.
const LIMIT_EFF_MIN_UV: u32 = 600_000;
const LIMIT_EFF_MAX_UV: u32 = 1_300_000;

/// Validates a requested `--core-voltage` value (`0` = unchanged, else `650..=900` mV).
pub fn validate_core_voltage_mv(mv: u32) -> Result<Option<u32>> {
    if mv == 0 {
        return Ok(None);
    }
    ensure!(
        (MIN_CORE_VOLTAGE_MV..=MAX_CORE_VOLTAGE_MV).contains(&mv),
        "--core-voltage {mv} mV out of allowed range [{MIN_CORE_VOLTAGE_MV}..={MAX_CORE_VOLTAGE_MV}] mV (or 0 = unchanged)"
    );
    Ok(Some(mv))
}

/// Validates a comma-separated per-GPU `--core-voltage` CLI/TOML list.
pub fn validate_core_voltage_list(values: &[u32], gpu_count: usize) -> Result<Vec<Option<u32>>> {
    if values.is_empty() {
        return Ok(vec![None; gpu_count]);
    }
    let mut parsed = Vec::with_capacity(values.len());
    for &v in values {
        parsed.push(validate_core_voltage_mv(v)?);
    }
    if parsed.len() == 1 {
        return Ok(vec![parsed[0]; gpu_count]);
    }
    ensure!(
        parsed.len() == gpu_count,
        "--core-voltage has {} entries, expected 1 or {gpu_count} (matching selected GPUs)",
        parsed.len()
    );
    Ok(parsed)
}

/// Strict fail-closed driver allowlist check (no `--force` bypass in v1).
pub fn validate_driver_allowlist(driver: &str) -> Result<()> {
    let trimmed = driver.trim();
    ensure!(
        ALLOWED_DRIVERS.contains(&trimmed),
        "driver '{trimmed}' is not in the --core-voltage v1 allowlist ({ALLOWED_DRIVERS:?}); the driver control layouts are driver-coupled and unverified on this driver (fail-closed, no --force bypass)"
    );
    Ok(())
}

/// Validates all high-level policy gates before opening the voltage controls for writes.
pub fn validate_write_policy(
    target_mv: u32,
    autotune_enabled: bool,
    has_full_sm_lock: bool,
    is_root: bool,
    dry_run: bool,
) -> Result<()> {
    let parsed = validate_core_voltage_mv(target_mv)?;
    ensure!(
        parsed.is_some(),
        "--core-voltage target must be in {MIN_CORE_VOLTAGE_MV}..={MAX_CORE_VOLTAGE_MV} mV"
    );
    ensure!(
        !autotune_enabled,
        "REFUSED: --core-voltage cannot be used together with --autotune in v1 (autotune never touches voltage)"
    );
    ensure!(
        has_full_sm_lock,
        "REFUSED: --core-voltage requires an explicit full SM clock lock (--core-clock <MHz> --core-clock-lock / core_clock_lock = true) so the GPU cannot boost unbounded while undervolted"
    );
    if !dry_run {
        ensure!(
            is_root,
            "REFUSED: --core-voltage writes require root (geteuid() == 0); run with sudo or use --core-voltage-dry-run"
        );
    }
    Ok(())
}

/// Validates TOML opt-in acknowledgment when `[miner].core_voltage_mv` or `[[gpus]].core_voltage_mv`
/// is configured without an explicit CLI `--core-voltage` flag.
pub fn validate_toml_opt_in_ack(toml_core_voltage_present: bool, ack_sticky: bool) -> Result<()> {
    if toml_core_voltage_present {
        ensure!(
            ack_sticky,
            "REFUSED: TOML core_voltage_mv requires explicit opt-in acknowledgment `[miner] core_voltage_ack_sticky = true` (voltage writes may be sticky until reboot on abnormal kill)"
        );
    }
    Ok(())
}

/// Returns `true` when running as effective root (`geteuid() == 0`).
pub fn is_effective_root() -> bool {
    #[cfg(unix)]
    {
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Computes the V/f curve voltage shift (`uV`, clamped to `[-300_000, 0]`) so the
/// locked SM clock sits `<= target_mv` and `cap_limit` does not clip SM frequency.
///
/// Matches the original measurement tool (`(target_mv - 820) * 1000` on RTX 5070 Ti at `2392 + +1000`,
/// where `meas_volt_uv` is ~810-815 mV) while shifting further if the live voltage at the locked
/// clock exceeds `820 mV`.
///
/// Used unchanged for high-floor dies (GB202 / GB203, stock rail floor >= 800 mV).
pub fn compute_curve_shift_uv(target_mv: u32, meas_volt_uv: Option<u32>) -> i32 {
    let v_ref_mv = match meas_volt_uv {
        Some(uv) if (820_000..=1_100_000).contains(&uv) => (uv.div_ceil(1000) as i32) + 5,
        _ => 820,
    };
    (target_mv as i32 - v_ref_mv).clamp(-300, 0) * 1000
}

/// Computes `(v_ref_mv, shift_uv)` from a measured **loaded** rail voltage on low-floor dies
/// (Batch 9 Step 2, GB206 / RTX 5060 Ti).
///
/// Formula: `v_ref_mv = ceil(loaded_volt_uv / 1000) + 5`,
/// `shift_uv = clamp(target_mv - v_ref_mv, -300, 0) * 1000`.
pub fn compute_curve_shift_uv_from_loaded(target_mv: u32, loaded_volt_uv: u32) -> (i32, i32) {
    let v_ref_mv = (loaded_volt_uv.div_ceil(1000) as i32) + 5;
    let shift_uv = (target_mv as i32 - v_ref_mv).clamp(-300, 0) * 1000;
    (v_ref_mv, shift_uv)
}

/// Minimum continuous active-load warm-up before sampling loaded voltage on low-floor dies (Step 2).
pub const DEFERRED_VOLT_WARMUP: Duration = Duration::from_secs(15);
/// Duration of the 5 Hz loaded SM clock + rail voltage sampling window on low-floor dies (Step 2).
pub const DEFERRED_VOLT_SAMPLE_WINDOW: Duration = Duration::from_secs(5);
/// Target 5 Hz sample interval during the loaded reference window.
pub const DEFERRED_VOLT_SAMPLE_INTERVAL: Duration = Duration::from_millis(200);
/// Maximum allowed difference between median loaded stock SM clock and the full SM lock (MHz)
/// on low-floor dies (GB206 / RTX 5060 Ti).
pub const DEFERRED_CLOCK_TOLERANCE_MHZ: u32 = 15;
/// Maximum allowed difference between median loaded stock SM clock and the full SM lock (MHz)
/// on high-floor dies (GB202 / GB203, e.g. RTX 5090 `max-uv` 2340 MHz running ~2315 MHz at stock).
pub const DEFERRED_CLOCK_TOLERANCE_HIGH_FLOOR_MHZ: u32 = 45;
const LOADED_VOLT_MIN_UV: u32 = 600_000;
const LOADED_VOLT_MAX_UV: u32 = 1_250_000;

/// Computes the median of positive `u32` samples (rounded midpoint for even counts).
pub fn median_u32(samples: &[u32]) -> Option<u32> {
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

/// Outcome of the low-floor deferred warm-up + 5 Hz loaded sampling window (Batch 9 Step 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeferredVoltageDecision {
    /// Stock load held the SM lock within +/-15 MHz; apply A -> B -> C with this loaded reference.
    Apply {
        median_sm_mhz: u32,
        median_loaded_volt_uv: u32,
        v_ref_mv: i32,
        shift_uv: i32,
    },
    /// Do not apply voltage; log `reason` and keep mining at stock voltage.
    Skip { reason: String },
}

/// Pure, unit-testable state machine for low-floor deferred `--core-voltage` apply (Batch 9 Step 2).
///
/// Tracks 15 s of continuous GPU load, then collects SM clock + rail voltage samples at 5 Hz for
/// 5 s. Idle gaps (`is_loaded == false`) reset warm-up and discard samples so idle telemetry never
/// contaminates the loaded curve reference.
#[derive(Debug, Clone)]
pub struct DeferredCoreVoltageSampler {
    pci_bus_id: String,
    target_mv: u32,
    lock_mhz: u32,
    clock_tolerance_mhz: u32,
    load_started_at: Option<Instant>,
    sample_started_at: Option<Instant>,
    last_sample_at: Option<Instant>,
    sm_samples_mhz: Vec<u32>,
    volt_samples_uv: Vec<u32>,
    completed: bool,
}

impl DeferredCoreVoltageSampler {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(pci_bus_id: String, target_mv: u32, lock_mhz: u32) -> Self {
        Self::with_clock_tolerance(
            pci_bus_id,
            target_mv,
            lock_mhz,
            DEFERRED_CLOCK_TOLERANCE_MHZ,
        )
    }

    pub fn with_clock_tolerance(
        pci_bus_id: String,
        target_mv: u32,
        lock_mhz: u32,
        clock_tolerance_mhz: u32,
    ) -> Self {
        Self {
            pci_bus_id,
            target_mv,
            lock_mhz,
            clock_tolerance_mhz,
            load_started_at: None,
            sample_started_at: None,
            last_sample_at: None,
            sm_samples_mhz: Vec::with_capacity(32),
            volt_samples_uv: Vec::with_capacity(32),
            completed: false,
        }
    }

    pub fn is_completed(&self) -> bool {
        self.completed
    }

    /// Returns `true` once the 15 s continuous warm-up has elapsed and we are in the 5 s sample window.
    pub fn in_sample_window(&self, now: Instant) -> bool {
        !self.completed
            && self
                .load_started_at
                .is_some_and(|t| now.saturating_duration_since(t) >= DEFERRED_VOLT_WARMUP)
    }

    /// Returns `true` when it is time to poll SM clock + rail voltage (5 Hz inside the 5 s window).
    pub fn sample_due(&self, now: Instant) -> bool {
        self.in_sample_window(now)
            && self
                .last_sample_at
                .is_none_or(|t| now.saturating_duration_since(t) >= DEFERRED_VOLT_SAMPLE_INTERVAL)
    }

    /// Feeds one observation at `now`. Returns `Some(DeferredVoltageDecision)` once after the
    /// 15 s warm-up + 5 s loaded sample window completes.
    pub fn observe(
        &mut self,
        now: Instant,
        is_loaded: bool,
        sm_clock_mhz: Option<u32>,
        meas_volt_uv: Option<u32>,
    ) -> Option<DeferredVoltageDecision> {
        if self.completed {
            return None;
        }
        if !is_loaded {
            self.load_started_at = None;
            self.sample_started_at = None;
            self.last_sample_at = None;
            self.sm_samples_mhz.clear();
            self.volt_samples_uv.clear();
            return None;
        }
        let started = *self.load_started_at.get_or_insert(now);
        if now.saturating_duration_since(started) < DEFERRED_VOLT_WARMUP {
            return None;
        }
        let samp_start = *self.sample_started_at.get_or_insert(now);
        if self
            .last_sample_at
            .is_none_or(|t| now.saturating_duration_since(t) >= DEFERRED_VOLT_SAMPLE_INTERVAL)
        {
            self.last_sample_at = Some(now);
            if let Some(clk) = sm_clock_mhz
                && clk > 210
            {
                self.sm_samples_mhz.push(clk);
            }
            if let Some(uv) = meas_volt_uv
                && (LOADED_VOLT_MIN_UV..=LOADED_VOLT_MAX_UV).contains(&uv)
            {
                self.volt_samples_uv.push(uv);
            }
        }
        if now.saturating_duration_since(samp_start) < DEFERRED_VOLT_SAMPLE_WINDOW {
            return None;
        }
        self.completed = true;
        let Some(med_sm) = crate::oq043_guard::median_sm_clock_mhz(&self.sm_samples_mhz) else {
            return Some(DeferredVoltageDecision::Skip {
                reason: format!(
                    "[core-voltage] skipped on pci={}: no valid loaded SM clock samples at {} MHz lock, the curve shift would be unreliable",
                    self.pci_bus_id, self.lock_mhz
                ),
            });
        };
        if med_sm.abs_diff(self.lock_mhz) > self.clock_tolerance_mhz {
            return Some(DeferredVoltageDecision::Skip {
                reason: format!(
                    "[core-voltage] skipped on pci={}: the card does not hold the {} MHz lock at stock voltage (median {} MHz), the curve shift would be unreliable",
                    self.pci_bus_id, self.lock_mhz, med_sm
                ),
            });
        }
        let Some(med_volt_uv) = median_u32(&self.volt_samples_uv) else {
            return Some(DeferredVoltageDecision::Skip {
                reason: format!(
                    "[core-voltage] skipped on pci={}: no valid loaded rail voltage samples read at {} MHz lock, the curve shift would be unreliable",
                    self.pci_bus_id, self.lock_mhz
                ),
            });
        };
        let (v_ref_mv, shift_uv) = compute_curve_shift_uv_from_loaded(self.target_mv, med_volt_uv);
        Some(DeferredVoltageDecision::Apply {
            median_sm_mhz: med_sm,
            median_loaded_volt_uv: med_volt_uv,
            v_ref_mv,
            shift_uv,
        })
    }
}

/// Parses the hexadecimal bus number from a canonical PCI BDF (`00000000:BB:DD.F` or `0000:BB:DD.F`).
pub fn parse_pci_bus_number(pci_bus_id: &str) -> Result<u32> {
    let norm = normalize_pci_bus_id(pci_bus_id);
    let mut parts = norm.split(':');
    let (_dom, bus_hex, _dev_fn) = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(d), Some(b), Some(df), None) if df.contains('.') => (d, b, df),
        _ => bail!("invalid PCI Bus ID '{pci_bus_id}' (expected full BDF like 00000000:01:00.0)"),
    };
    u32::from_str_radix(bus_hex, 16)
        .with_context(|| format!("invalid hex PCI bus '{bus_hex}' in '{pci_bus_id}'"))
}

/// Formats current UTC time as `YYYY-MM-DDTHH:MM:SSZ` for audit logs.
fn utc_timestamp_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    #[cfg(unix)]
    {
        let mut tm = std::mem::MaybeUninit::<libc::tm>::zeroed();
        // SAFETY: `secs` and `tm` are valid pointers; `gmtime_r` is thread-safe.
        let ptr = unsafe { libc::gmtime_r(&secs, tm.as_mut_ptr()) };
        if !ptr.is_null() {
            // SAFETY: initialized by `gmtime_r`.
            let t = unsafe { tm.assume_init() };
            return format!(
                "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
                t.tm_year + 1900,
                t.tm_mon + 1,
                t.tm_mday,
                t.tm_hour,
                t.tm_min,
                t.tm_sec
            );
        }
    }
    format!("unix:{secs}")
}

/// Which rail limit a write targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoltLimit {
    /// Rail floor (the voltage the GPU may not go below).
    Floor,
    /// Rail cap (the voltage the GPU may not go above).
    Cap,
}

impl VoltLimit {
    fn name(self) -> &'static str {
        match self {
            Self::Floor => "floor",
            Self::Cap => "cap",
        }
    }
}

/// One rail limit as read back from the driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RailLimitRecord {
    pub vfe_idx: u32,
    pub eff_uv: u32,
    pub off_uv: i32,
}

impl RailLimitRecord {
    /// Builds a record and checks the effective voltage is within sanity bounds.
    pub fn new(which: VoltLimit, vfe_idx: u32, eff_uv: u32, off_uv: i32) -> Result<Self> {
        ensure!(
            (LIMIT_EFF_MIN_UV..=LIMIT_EFF_MAX_UV).contains(&eff_uv),
            "{} limit eff_uV={eff_uv} outside sanity bounds [{LIMIT_EFF_MIN_UV}, {LIMIT_EFF_MAX_UV}]",
            which.name()
        );
        Ok(Self {
            vfe_idx,
            eff_uv,
            off_uv,
        })
    }
}

/// Complete read-only structural probe snapshot for one GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreVoltageProbe {
    pub pci_bus_id: String,
    pub gpu_name: String,
    pub driver_version: String,
    pub driver_allowlisted: bool,
    pub ctrl_table_size: u64,
    pub floor_limit: RailLimitRecord,
    pub cap_limit: RailLimitRecord,
    pub curve_shift_uv: i32,
    pub meas_volt_uv: Option<u32>,
}

/// Planned A -> B -> C writes computed purely from a [`CoreVoltageProbe`] and `target_mv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedVoltageWrites {
    pub target_mv: u32,
    pub target_uv: u32,
    /// `Some(new_off_8e)` unless `floor_limit.eff_uv` already equals `target_uv`: the floor is always
    /// pinned to the target (lowered on GB202/GB203, raised on GB206 whose stock floor is 635-655 mV).
    pub step_a_floor_new_off_uv: Option<i32>,
    /// Step B: V/f curve shift in uV (`<= 0`).
    pub step_b_curve_shift_uv: i32,
    /// Step C: `cap_limit` cap offset in uV.
    pub step_c_cap_new_off_uv: i32,
}

/// Computes the exact A -> B -> C write plan from the captured preimage, optionally overriding
/// the Step B curve-shift reference with a measured loaded rail voltage (low-floor dies, Step 2).
///
/// Returns `(plan, v_ref_mv)`. When `loaded_volt_uv` is `None`, the plan is bit-identical to the
/// original GB202/GB203 idle-time formula (`compute_curve_shift_uv`).
pub fn plan_voltage_writes_with_loaded_ref(
    probe: &CoreVoltageProbe,
    target_mv: u32,
    loaded_volt_uv: Option<u32>,
) -> Result<(PlannedVoltageWrites, i32)> {
    validate_core_voltage_mv(target_mv)?.ok_or_else(|| {
        anyhow::anyhow!("target_mv must be in {MIN_CORE_VOLTAGE_MV}..={MAX_CORE_VOLTAGE_MV}")
    })?;
    let target_uv = target_mv.saturating_mul(1000);
    // Pin the NVVDD floor to the target in both directions. Step B shifts the V/f curve left by
    // up to 300 mV from the reference voltage; with only the rail cap at the target, a floor below
    // the target lets the loaded voltage fall far under it. On GB206 (RTX 5060 Ti, stock floor
    // 635-655 mV) that hung the card at a 2300 MHz lock with an 860 mV target (Xid 13/31/109,
    // internal test notes). GB202/GB203 floors (800 mV) sit above every target, so they were pinned.
    let step_a = if probe.floor_limit.eff_uv != target_uv {
        Some(probe.floor_limit.off_uv + (target_uv as i32 - probe.floor_limit.eff_uv as i32))
    } else {
        None
    };
    let (v_ref_mv, step_b) = match loaded_volt_uv {
        Some(uv) => compute_curve_shift_uv_from_loaded(target_mv, uv),
        None => {
            let v_ref = match probe.meas_volt_uv {
                Some(uv) if (820_000..=1_100_000).contains(&uv) => (uv.div_ceil(1000) as i32) + 5,
                _ => 820,
            };
            (v_ref, compute_curve_shift_uv(target_mv, probe.meas_volt_uv))
        }
    };
    let step_c = probe.cap_limit.off_uv + (target_uv as i32 - probe.cap_limit.eff_uv as i32);
    Ok((
        PlannedVoltageWrites {
            target_mv,
            target_uv,
            step_a_floor_new_off_uv: step_a,
            step_b_curve_shift_uv: step_b,
            step_c_cap_new_off_uv: step_c,
        },
        v_ref_mv,
    ))
}

/// Computes the exact A -> B -> C write plan from the captured preimage (GB202/GB203 path).
pub fn plan_voltage_writes(
    probe: &CoreVoltageProbe,
    target_mv: u32,
) -> Result<PlannedVoltageWrites> {
    plan_voltage_writes_with_loaded_ref(probe, target_mv, None).map(|(p, _)| p)
}

/// Lowest stock rail floor on which an NVML core offset is allowed with `--core-voltage`.
pub const OFFSET_SAFE_STOCK_FLOOR_UV: i64 = 800_000;

/// Returns the card's stock rail floor in uV (`eff_uv - off_uv`, clamped at 0).
pub fn stock_floor_uv(probe: &CoreVoltageProbe) -> i64 {
    (probe.floor_limit.eff_uv as i64 - probe.floor_limit.off_uv as i64).max(0)
}

/// Returns `true` for low-floor dies (e.g. GB206 / RTX 5060 Ti, stock rail floor < 800 mV)
/// where voltage limits do not hold the rail against a core offset and idle voltage sits below 820 mV.
pub fn is_low_floor_die(probe: &CoreVoltageProbe) -> bool {
    stock_floor_uv(probe) < OFFSET_SAFE_STOCK_FLOOR_UV
}

/// Reads the live NVML core clock offset (MHz) for `pci_bus_id` so offsets set outside the miner
/// (LACT, nvidia-smi, Afterburner, dead processes) are visible to the GB206 guard.
pub fn read_live_core_offset_mhz(pci_bus_id: &str) -> std::result::Result<i32, String> {
    let canonical = normalize_pci_bus_id(pci_bus_id);
    let session = crate::nvml::NvmlSession::shared()
        .ok_or_else(|| "NVML unavailable while reading live core clock offset".to_string())?;
    let handle = session
        .device_by_pci_bus_id(&canonical)
        .map_err(|rc| format!("NVML handle lookup failed for {canonical} (rc={rc})"))?;
    session
        .get_core_clock_offset_mhz(&handle)
        .map_err(|rc| format!("nvmlDeviceGetClockOffsets failed for {canonical} (rc={rc})"))
}

/// Hardened GB206 offset guard (Batch 9 Step 1, OQ-054).
///
/// On dies whose stock rail floor is `< 800 mV` (GB206 / RTX 5060 Ti), voltage limits
/// do not hold the rail against an NVML offset or a LACT per-point V/f curve (900 mV readback,
/// 745 mV measured, Xid 13/43; internal test notes). Refuses before any write if:
/// 1. A LACT per-point V/f curve is active or unreadable (`external_vf.blocks_core_offset_writes()`),
///    with or without `--override-external-vf`;
/// 2. Reading the live NVML core offset fails (fail-closed); or
/// 3. `max(configured_offset_mhz, live_offset_mhz) > 0`.
///
/// On dies with stock floor `>= 800 mV` (GB202 / GB203: RTX 5090, RTX 5070 Ti), always returns `Ok(())`.
pub fn validate_offset_guard(
    probe: &CoreVoltageProbe,
    target_mv: u32,
    configured_offset_mhz: i32,
    live_offset_mhz: std::result::Result<i32, String>,
    external_vf: &crate::lact::ExternalVfState,
) -> Result<()> {
    let floor_uv = stock_floor_uv(probe);
    if floor_uv >= OFFSET_SAFE_STOCK_FLOOR_UV {
        return Ok(());
    }
    let floor_mv = floor_uv as f64 / 1000.0;
    let die = &probe.gpu_name;
    let pci = &probe.pci_bus_id;

    if external_vf.blocks_core_offset_writes() {
        let curve_offset_note = if external_vf.max_curve_offset_mhz > 0 {
            format!(" (max +{} MHz)", external_vf.max_curve_offset_mhz)
        } else {
            String::new()
        };
        bail!(
            "REFUSED: --core-voltage {target_mv} mV on {die} (pci={pci}, stock NVVDD floor {floor_mv:.1} mV < 800.0 mV) with active/unknown external V/f offset from LACT curve ({}{curve_offset_note}); voltage limits do not hold the rail against an offset on this die (OQ-054, regardless of --override-external-vf) — use offset 0 on this card (switch LACT to Default / flat curve)",
            external_vf.describe()
        );
    }

    let live_off = match live_offset_mhz {
        Ok(v) => v,
        Err(read_err) => {
            if configured_offset_mhz > 0 {
                bail!(
                    "REFUSED: --core-voltage {target_mv} mV on {die} (pci={pci}, stock NVVDD floor {floor_mv:.1} mV < 800.0 mV) with core offset {configured_offset_mhz:+} MHz (source: config; live NVML offset read also failed: {read_err}); voltage limits do not hold the rail against an offset on this die (OQ-054) — use offset 0 on this card"
                );
            }
            bail!(
                "REFUSED: --core-voltage {target_mv} mV on {die} (pci={pci}, stock NVVDD floor {floor_mv:.1} mV < 800.0 mV): unable to verify live NVML core offset (source: live NVML read error: {read_err}; fail-closed on low-floor die, OQ-054) — use offset 0 on this card"
            );
        }
    };

    let effective_off = configured_offset_mhz.max(live_off);
    if effective_off > 0 {
        let source = match (configured_offset_mhz > 0, live_off > 0) {
            (true, true) => {
                format!("config ({configured_offset_mhz:+} MHz) and live NVML ({live_off:+} MHz)")
            }
            (true, false) => "config".to_string(),
            (false, true) => "live NVML".to_string(),
            (false, false) => unreachable!("effective_off > 0 implies at least one > 0"),
        };
        bail!(
            "REFUSED: --core-voltage {target_mv} mV on {die} (pci={pci}, stock NVVDD floor {floor_mv:.1} mV < 800.0 mV) with core offset {effective_off:+} MHz (source: {source}); voltage limits do not hold the rail against an offset on this die (OQ-054) — use offset 0 on this card"
        );
    }

    Ok(())
}

/// Refuses a positive NVML core offset together with `--core-voltage` on dies whose stock NVVDD
/// floor is below 800 mV. Convenience wrapper around [`validate_offset_guard`] for
/// callers checking configured offset alone.
#[cfg_attr(not(test), allow(dead_code))]
pub fn validate_offset_vs_floor(
    probe: &CoreVoltageProbe,
    target_mv: u32,
    core_offset_mhz: i32,
) -> Result<()> {
    validate_offset_guard(
        probe,
        target_mv,
        core_offset_mhz,
        Ok(0),
        &crate::lact::ExternalVfState::default(),
    )
}

/// Blocks any runtime positive core offset write while `--core-voltage` is active (Step 1).
pub fn guard_runtime_core_offset_write(
    core_voltage_active: bool,
    offset_mhz: i32,
    pci_bus_id: &str,
) -> Result<()> {
    ensure!(
        !core_voltage_active || offset_mhz <= 0,
        "REFUSED: runtime core offset write {offset_mhz:+} MHz blocked on pci={pci_bus_id} while --core-voltage is active (OQ-054); use offset 0 on this card"
    );
    Ok(())
}

/// Pure/mockable zero-write pre-check: probes the backend and validates the offset guard without
/// issuing any voltage write.
#[cfg_attr(not(test), allow(dead_code))]
pub fn precheck_offset_guard_with_backend<B: CoreVoltageBackend>(
    backend: &mut B,
    target_mv: u32,
    configured_offset_mhz: i32,
    live_offset_mhz: std::result::Result<i32, String>,
    external_vf: &crate::lact::ExternalVfState,
) -> Result<CoreVoltageProbe> {
    let probe = backend.probe()?;
    validate_offset_guard(
        &probe,
        target_mv,
        configured_offset_mhz,
        live_offset_mhz,
        external_vf,
    )?;
    Ok(probe)
}

/// Live zero-write pre-check for `main.rs` / `live_bench.rs` / `MinerClockGuards::apply_checked`.
///
/// Opens a read-only voltage probe, reads the live NVML core offset and LACT external V/f state, and
/// runs [`validate_offset_guard`]. If opening/probing the hardware fails and
/// `require_probe_readable` is `false`, returns `Ok(None)` so non-GPU unit tests or deferred paths
/// fall through to `apply_checked` / `apply_live` (which fail closed).
pub fn precheck_offset_guard_live(
    pci_bus_id: &str,
    target_mv: u32,
    configured_offset_mhz: i32,
    require_probe_readable: bool,
) -> Result<Option<CoreVoltageProbe>> {
    let mut backend = match LiveCoreVoltageBackend::open(pci_bus_id) {
        Ok(b) => b,
        Err(e) => {
            if require_probe_readable {
                return Err(e);
            }
            return Ok(None);
        }
    };
    let probe = match backend.probe() {
        Ok(p) => p,
        Err(e) => {
            if require_probe_readable {
                return Err(e);
            }
            return Ok(None);
        }
    };
    let live_off = read_live_core_offset_mhz(pci_bus_id);
    let external_vf = crate::lact::detect_external_vf(pci_bus_id);
    validate_offset_guard(
        &probe,
        target_mv,
        configured_offset_mhz,
        live_off,
        &external_vf,
    )?;
    Ok(Some(probe))
}

/// Saved original preimage required to undo `--core-voltage` cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreVoltagePreimage {
    pub pci_bus_id: String,
    pub driver_version: String,
    pub orig_floor_off_uv: i32,
    pub orig_cap_off_uv: i32,
    pub orig_curve_shift_uv: i32,
}

impl CoreVoltagePreimage {
    pub fn from_probe(p: &CoreVoltageProbe) -> Self {
        Self {
            pci_bus_id: p.pci_bus_id.clone(),
            driver_version: p.driver_version.clone(),
            orig_floor_off_uv: p.floor_limit.off_uv,
            orig_cap_off_uv: p.cap_limit.off_uv,
            orig_curve_shift_uv: p.curve_shift_uv,
        }
    }
}

/// Formats a complete human-readable probe & dry-run report.
pub fn format_probe_report(probe: &CoreVoltageProbe, target_mv: Option<u32>) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "core-voltage probe (zero-write): pci={} name=\"{}\" driver={} (allowlisted={}) ctrl_tbl_size=0x{:x} ctrl=OK\n",
        probe.pci_bus_id,
        probe.gpu_name,
        probe.driver_version,
        probe.driver_allowlisted,
        probe.ctrl_table_size
    ));
    out.push_str(&format!(
        "  rail floor limit: vfe_idx={} eff_uV={} ({:.1} mV) off_uV={}\n",
        probe.floor_limit.vfe_idx,
        probe.floor_limit.eff_uv,
        f64::from(probe.floor_limit.eff_uv) / 1000.0,
        probe.floor_limit.off_uv
    ));
    out.push_str(&format!(
        "  rail cap limit:   vfe_idx={} eff_uV={} ({:.1} mV) off_uV={}\n",
        probe.cap_limit.vfe_idx,
        probe.cap_limit.eff_uv,
        f64::from(probe.cap_limit.eff_uv) / 1000.0,
        probe.cap_limit.off_uv
    ));
    out.push_str(&format!(
        "  V/f curve shift:  shift_uV={} (structure checks OK) meas_volt_uV={}\n",
        probe.curve_shift_uv,
        probe.meas_volt_uv.map_or_else(
            || "N/A".to_string(),
            |v| format!("{v} ({:.1} mV)", f64::from(v) / 1000.0)
        )
    ));
    out.push_str("  VFE table writes:  FORBIDDEN (rail limit and curve shift writes only)\n");
    if let Some(mv) = target_mv {
        match plan_voltage_writes(probe, mv) {
            Ok(plan) => {
                out.push_str(&format!(
                    "  planned writes for --core-voltage {mv} mV (DRY RUN — ZERO WRITES PERFORMED):\n"
                ));
                match plan.step_a_floor_new_off_uv {
                    Some(off) => out.push_str(&format!(
                        "    Step A: rail floor off_uV {} -> {} (target eff={} uV)\n",
                        probe.floor_limit.off_uv, off, plan.target_uv
                    )),
                    None => out.push_str(&format!(
                        "    Step A: rail floor unchanged (eff={} uV == target {} uV)\n",
                        probe.floor_limit.eff_uv, plan.target_uv
                    )),
                }
                if is_low_floor_die(probe) {
                    out.push_str(
                        "    Step B: [deferred on low-floor die < 800 mV] V/f curve shift will be computed from loaded rail voltage after 15 s warm-up + 5 s 5 Hz sample (offset 0 required)\n",
                    );
                } else {
                    out.push_str(&format!(
                        "    Step B: [deferred loaded-ref in mine/bench] V/f curve shift will be computed from loaded rail voltage after 15 s warm-up + 5 s 5 Hz sample (idle probe preview: {} -> {} uV)\n",
                        probe.curve_shift_uv, plan.step_b_curve_shift_uv
                    ));
                }
                out.push_str(&format!(
                    "    Step C: rail cap off_uV {} -> {} (target eff={} uV)\n",
                    probe.cap_limit.off_uv, plan.step_c_cap_new_off_uv, plan.target_uv
                ));
            }
            Err(e) => {
                out.push_str(&format!("  planned writes error: {e:#}\n"));
            }
        }
    }
    out
}

/// Abstract hardware backend trait so the exact apply/journal/restore/readback state machine
/// can be exhaustively unit-tested with zero GPU/root access.
pub trait CoreVoltageBackend {
    fn probe(&mut self) -> Result<CoreVoltageProbe>;
    /// Writes the offset of one rail limit and returns the limit read back after the write.
    fn set_limit_off_uv(&mut self, which: VoltLimit, new_off_uv: i32) -> Result<RailLimitRecord>;
    /// Writes the V/f curve shift and returns the value read back after the write.
    fn set_curve_shift_uv(&mut self, new_shift_uv: i32) -> Result<i32>;
}

struct AuditWriteRecord<'a> {
    pci_bus_id: &'a str,
    driver: &'a str,
    record: &'a str,
    pre_eff_uv: Option<u32>,
    pre_off_uv: i32,
    written_off_uv: i32,
    post_eff_uv: Option<u32>,
    post_off_uv: i32,
}

/// Logs one audited voltage write line.
fn log_audit_write(rec: &AuditWriteRecord<'_>) {
    let ts = utc_timestamp_iso8601();
    eprintln!(
        "[core-voltage][AUDIT {ts}] pci={} driver={} target={} pre=(eff={:?}, off={}) wrote={} readback=(eff={:?}, off={})",
        rec.pci_bus_id,
        rec.driver,
        rec.record,
        rec.pre_eff_uv,
        rec.pre_off_uv,
        rec.written_off_uv,
        rec.post_eff_uv,
        rec.post_off_uv,
    );
}

/// Executes the full design §2.2 apply sequence on `backend`, optionally using a measured
/// loaded rail voltage (`loaded_volt_uv`) for Step B (low-floor deferred path, Batch 9 Step 2).
///
/// 1. Read-only structural probe + driver allowlist check.
/// 2. Persist preimage to `RestoreJournal` via `persist_journal` **BEFORE** the first write.
/// 3. Print sticky-until-reboot banner.
/// 4. Apply Step A (rail floor) -> Step B (V/f curve shift) -> Step C (rail cap), each with
///    verified readback and audit logging. No VFE writes ever.
/// 5. On ANY failure or readback mismatch, immediately run [`restore_with_backend`] and return Err.
pub fn apply_with_backend_loaded<B, F>(
    backend: &mut B,
    target_mv: u32,
    loaded_volt_uv: Option<u32>,
    mut persist_journal: F,
) -> Result<CoreVoltagePreimage>
where
    B: CoreVoltageBackend,
    F: FnMut(&CoreVoltagePreimage) -> Result<()>,
{
    validate_core_voltage_mv(target_mv)?.ok_or_else(|| {
        anyhow::anyhow!("target_mv must be in {MIN_CORE_VOLTAGE_MV}..={MAX_CORE_VOLTAGE_MV}")
    })?;
    let probe = backend.probe()?;
    validate_driver_allowlist(&probe.driver_version)?;
    let (plan, v_ref_mv) = plan_voltage_writes_with_loaded_ref(&probe, target_mv, loaded_volt_uv)?;
    let preimage = CoreVoltagePreimage::from_probe(&probe);

    if let Some(loaded_uv) = loaded_volt_uv {
        eprintln!(
            "[core-voltage][pci={}] loaded-ref plan: loaded={:.1} mV, v_ref={} mV, shift={} uV ({:.1} mV) | writes: floor_off={:?} uV, shift={} uV, cap_off={} uV (target {} mV)",
            probe.pci_bus_id,
            f64::from(loaded_uv) / 1000.0,
            v_ref_mv,
            plan.step_b_curve_shift_uv,
            f64::from(plan.step_b_curve_shift_uv) / 1000.0,
            plan.step_a_floor_new_off_uv,
            plan.step_b_curve_shift_uv,
            plan.step_c_cap_new_off_uv,
            plan.target_mv
        );
    }

    // Mandatory: persist preimage to RestoreJournal BEFORE issuing the first voltage write.
    persist_journal(&preimage)
        .context("failed to persist RestoreJournal before the voltage write")?;

    eprintln!("{STICKY_WARNING_BANNER}");

    // Step A: pin the rail floor to the target (no VFE fallback in v1).
    let mut step_a_written = false;
    let mut step_b_written = false;
    let mut step_c_written = false;

    let apply_res: Result<()> = (|| {
        if let Some(new_off_8e) = plan.step_a_floor_new_off_uv {
            let rb = backend
                .set_limit_off_uv(VoltLimit::Floor, new_off_8e)
                .context("Step A: rail floor write failed")?;
            step_a_written = true;
            log_audit_write(&AuditWriteRecord {
                pci_bus_id: &probe.pci_bus_id,
                driver: &probe.driver_version,
                record: "rail_floor",
                pre_eff_uv: Some(probe.floor_limit.eff_uv),
                pre_off_uv: probe.floor_limit.off_uv,
                written_off_uv: new_off_8e,
                post_eff_uv: Some(rb.eff_uv),
                post_off_uv: rb.off_uv,
            });
            ensure!(
                rb.eff_uv == plan.target_uv,
                "Step A readback mismatch on the rail floor: expected eff_uV={} got {} (VFE writes are forbidden in v1; restoring)",
                plan.target_uv,
                rb.eff_uv
            );
        }

        // Step B: shift the V/f curve left BEFORE capping the rail.
        let rb_voff = backend
            .set_curve_shift_uv(plan.step_b_curve_shift_uv)
            .context("Step B: V/f curve shift write failed")?;
        step_b_written = true;
        log_audit_write(&AuditWriteRecord {
            pci_bus_id: &probe.pci_bus_id,
            driver: &probe.driver_version,
            record: "curve_shift",
            pre_eff_uv: None,
            pre_off_uv: probe.curve_shift_uv,
            written_off_uv: plan.step_b_curve_shift_uv,
            post_eff_uv: None,
            post_off_uv: rb_voff,
        });
        ensure!(
            rb_voff == plan.step_b_curve_shift_uv,
            "Step B readback mismatch on the V/f curve shift: expected {} uV got {} uV",
            plan.step_b_curve_shift_uv,
            rb_voff
        );

        // Step C: cap the rail.
        let rb42 = backend
            .set_limit_off_uv(VoltLimit::Cap, plan.step_c_cap_new_off_uv)
            .context("Step C: rail cap write failed")?;
        step_c_written = true;
        log_audit_write(&AuditWriteRecord {
            pci_bus_id: &probe.pci_bus_id,
            driver: &probe.driver_version,
            record: "rail_cap",
            pre_eff_uv: Some(probe.cap_limit.eff_uv),
            pre_off_uv: probe.cap_limit.off_uv,
            written_off_uv: plan.step_c_cap_new_off_uv,
            post_eff_uv: Some(rb42.eff_uv),
            post_off_uv: rb42.off_uv,
        });
        ensure!(
            rb42.eff_uv == plan.target_uv,
            "Step C readback mismatch on the rail cap: expected eff_uV={} got {}",
            plan.target_uv,
            rb42.eff_uv
        );
        Ok(())
    })();

    if let Err(err) = apply_res {
        if step_a_written || step_b_written || step_c_written {
            eprintln!(
                "[core-voltage][pci={}] apply failed ({err:#}); executing immediate voltage restore",
                probe.pci_bus_id
            );
            let _ = restore_with_backend(backend, &preimage);
        }
        return Err(err);
    }

    Ok(preimage)
}

/// Executes the full design §2.2 apply sequence on `backend` using the standard (GB202/GB203)
/// idle-time Step B formula.
#[cfg_attr(not(test), allow(dead_code))]
pub fn apply_with_backend<B, F>(
    backend: &mut B,
    target_mv: u32,
    persist_journal: F,
) -> Result<CoreVoltagePreimage>
where
    B: CoreVoltageBackend,
    F: FnMut(&CoreVoltagePreimage) -> Result<()>,
{
    apply_with_backend_loaded(backend, target_mv, None, persist_journal)
}

/// Executes the restore order (rail cap -> V/f curve shift -> rail floor) +
/// readback verification. Caller MUST have already dropped core offset to `0` (OQ-043) while
/// holding the SM clock lock.
///
/// Returns `Ok(())` ONLY when all three values verify on readback; otherwise logs `WARN` with
/// `"reboot recommended"` and returns `Err` so callers retain `pending_restore_<pci>.json`.
pub fn restore_with_backend<B: CoreVoltageBackend>(
    backend: &mut B,
    pre: &CoreVoltagePreimage,
) -> Result<()> {
    let probe_before = backend.probe()?;
    validate_driver_allowlist(&probe_before.driver_version)?;
    let mut errors: Vec<String> = Vec::new();

    // 1. Restore the rail cap FIRST so voltage headroom returns immediately.
    match backend.set_limit_off_uv(VoltLimit::Cap, pre.orig_cap_off_uv) {
        Ok(rb) => {
            log_audit_write(&AuditWriteRecord {
                pci_bus_id: &pre.pci_bus_id,
                driver: &probe_before.driver_version,
                record: "rail_cap(restore)",
                pre_eff_uv: Some(probe_before.cap_limit.eff_uv),
                pre_off_uv: probe_before.cap_limit.off_uv,
                written_off_uv: pre.orig_cap_off_uv,
                post_eff_uv: Some(rb.eff_uv),
                post_off_uv: rb.off_uv,
            });
            if rb.off_uv != pre.orig_cap_off_uv {
                errors.push(format!(
                    "rail cap readback off_uV={} != expected {}",
                    rb.off_uv, pre.orig_cap_off_uv
                ));
            }
        }
        Err(e) => errors.push(format!("rail cap restore failed: {e:#}")),
    }

    // 2. Restore the V/f curve shift.
    match backend.set_curve_shift_uv(pre.orig_curve_shift_uv) {
        Ok(rb) => {
            log_audit_write(&AuditWriteRecord {
                pci_bus_id: &pre.pci_bus_id,
                driver: &probe_before.driver_version,
                record: "curve_shift(restore)",
                pre_eff_uv: None,
                pre_off_uv: probe_before.curve_shift_uv,
                written_off_uv: pre.orig_curve_shift_uv,
                post_eff_uv: None,
                post_off_uv: rb,
            });
            if rb != pre.orig_curve_shift_uv {
                errors.push(format!(
                    "curve shift readback {} != expected {}",
                    rb, pre.orig_curve_shift_uv
                ));
            }
        }
        Err(e) => errors.push(format!("curve shift restore failed: {e:#}")),
    }

    // 3. Restore the rail floor.
    match backend.set_limit_off_uv(VoltLimit::Floor, pre.orig_floor_off_uv) {
        Ok(rb) => {
            log_audit_write(&AuditWriteRecord {
                pci_bus_id: &pre.pci_bus_id,
                driver: &probe_before.driver_version,
                record: "rail_floor(restore)",
                pre_eff_uv: Some(probe_before.floor_limit.eff_uv),
                pre_off_uv: probe_before.floor_limit.off_uv,
                written_off_uv: pre.orig_floor_off_uv,
                post_eff_uv: Some(rb.eff_uv),
                post_off_uv: rb.off_uv,
            });
            if rb.off_uv != pre.orig_floor_off_uv {
                errors.push(format!(
                    "rail floor readback off_uV={} != expected {}",
                    rb.off_uv, pre.orig_floor_off_uv
                ));
            }
        }
        Err(e) => errors.push(format!("rail floor restore failed: {e:#}")),
    }

    // 4. Final full readback verification of all three controls.
    match backend.probe() {
        Ok(after) => {
            if after.cap_limit.off_uv != pre.orig_cap_off_uv {
                errors.push(format!(
                    "final probe rail cap off_uV={} != expected {}",
                    after.cap_limit.off_uv, pre.orig_cap_off_uv
                ));
            }
            if after.curve_shift_uv != pre.orig_curve_shift_uv {
                errors.push(format!(
                    "final probe curve shift {} != expected {}",
                    after.curve_shift_uv, pre.orig_curve_shift_uv
                ));
            }
            if after.floor_limit.off_uv != pre.orig_floor_off_uv {
                errors.push(format!(
                    "final probe rail floor off_uV={} != expected {}",
                    after.floor_limit.off_uv, pre.orig_floor_off_uv
                ));
            }
            if errors.is_empty() {
                eprintln!(
                    "[core-voltage][pci={}] restore verified: rail floor={} uV (off={}), rail cap={} uV (off={}), curve shift={} uV",
                    pre.pci_bus_id,
                    after.floor_limit.eff_uv,
                    after.floor_limit.off_uv,
                    after.cap_limit.eff_uv,
                    after.cap_limit.off_uv,
                    after.curve_shift_uv
                );
            }
        }
        Err(e) => errors.push(format!("final readback probe failed: {e:#}")),
    }

    if !errors.is_empty() {
        let joined = errors.join("; ");
        eprintln!(
            "[core-voltage][pci={}] WARN: core-voltage restore readback mismatch ({joined}) — reboot recommended",
            pre.pci_bus_id
        );
        bail!("core-voltage restore readback mismatch ({joined}) — reboot recommended");
    }
    Ok(())
}

// ============================================================================
// Live backend: the closed kernel library's `fp8_vctl_*` C ABI (ALL `unsafe` isolated here)
// ============================================================================

const VCTL_ERR_LEN: usize = 512;

fn vctl_err(buf: &[c_char]) -> String {
    // SAFETY: the library always NUL-terminates `err` within `VCTL_ERR_LEN`; the buffer starts
    // zeroed, so it is a valid C string even when nothing was written.
    let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string();
    if msg.is_empty() {
        "voltage control unavailable".to_string()
    } else {
        msg
    }
}

fn vctl_stub_note(rc: i32) -> &'static str {
    if rc == fp8_cuda_sys::STUB_RC {
        " (this build has no kernel library: stub-kernels)"
    } else {
        ""
    }
}

fn c_chars_to_string(chars: &[c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
}

/// Live backend bound strictly to one PCI BDF, implemented by the kernel library.
pub struct LiveCoreVoltageBackend {
    pci_bus_id: String,
    handle: *mut c_void,
}

// SAFETY: the handle is owned by this instance and used only through `&mut self` / `&self`.
unsafe impl Send for LiveCoreVoltageBackend {}

impl LiveCoreVoltageBackend {
    /// Opens the voltage controls strictly for `pci_bus_id` (read-only; performs zero writes).
    #[cfg(unix)]
    pub fn open(pci_bus_id: &str) -> Result<Self> {
        let canonical_pci = normalize_pci_bus_id(pci_bus_id);
        let pci_bus = parse_pci_bus_number(&canonical_pci)?;
        let pci_c = CString::new(canonical_pci.as_str())?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err = [0 as c_char; VCTL_ERR_LEN];
        // SAFETY: valid C string, out pointer and error buffer of the stated length.
        let rc = unsafe {
            fp8_cuda_sys::fp8_vctl_open(
                pci_c.as_ptr(),
                pci_bus,
                &mut handle,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        ensure!(
            rc == 0 && !handle.is_null(),
            "core-voltage open failed for {canonical_pci}: {}{}",
            vctl_err(&err),
            vctl_stub_note(rc)
        );
        Ok(Self {
            pci_bus_id: canonical_pci,
            handle,
        })
    }

    #[cfg(not(unix))]
    pub fn open(_pci_bus_id: &str) -> Result<Self> {
        bail!("--core-voltage is only supported on Linux");
    }

    /// Live rail voltage (uV), if the driver reports it.
    pub fn read_meas_volt_uv(&self) -> Option<u32> {
        let mut uv = 0u32;
        // SAFETY: `handle` is a live handle from `fp8_vctl_open`.
        let rc = unsafe { fp8_cuda_sys::fp8_vctl_read_meas_volt_uv(self.handle, &mut uv) };
        (rc == 0 && uv > 0).then_some(uv)
    }

    fn limit_from_raw(which: VoltLimit, l: &fp8_cuda_sys::Fp8VctlLimit) -> Result<RailLimitRecord> {
        RailLimitRecord::new(which, l.vfe_idx, l.eff_uv, l.off_uv)
    }
}

impl CoreVoltageBackend for LiveCoreVoltageBackend {
    fn probe(&mut self) -> Result<CoreVoltageProbe> {
        let mut raw = fp8_cuda_sys::Fp8VctlProbe::default();
        let mut err = [0 as c_char; VCTL_ERR_LEN];
        // SAFETY: live handle, valid out struct and error buffer.
        let rc = unsafe {
            fp8_cuda_sys::fp8_vctl_probe(self.handle, &mut raw, err.as_mut_ptr(), err.len())
        };
        ensure!(
            rc == 0,
            "core-voltage probe failed on {}: {}",
            self.pci_bus_id,
            vctl_err(&err)
        );
        let driver_version = c_chars_to_string(&raw.driver_version);
        let driver_allowlisted = validate_driver_allowlist(&driver_version).is_ok();
        Ok(CoreVoltageProbe {
            pci_bus_id: self.pci_bus_id.clone(),
            gpu_name: c_chars_to_string(&raw.gpu_name),
            driver_version,
            driver_allowlisted,
            ctrl_table_size: raw.ctrl_table_size,
            floor_limit: Self::limit_from_raw(VoltLimit::Floor, &raw.floor)?,
            cap_limit: Self::limit_from_raw(VoltLimit::Cap, &raw.cap)?,
            curve_shift_uv: raw.curve_shift_uv,
            meas_volt_uv: (raw.meas_volt_uv > 0).then_some(raw.meas_volt_uv),
        })
    }

    fn set_limit_off_uv(&mut self, which: VoltLimit, new_off_uv: i32) -> Result<RailLimitRecord> {
        let sel = match which {
            VoltLimit::Floor => fp8_cuda_sys::VCTL_LIMIT_FLOOR,
            VoltLimit::Cap => fp8_cuda_sys::VCTL_LIMIT_CAP,
        };
        let mut rb = fp8_cuda_sys::Fp8VctlLimit::default();
        let mut err = [0 as c_char; VCTL_ERR_LEN];
        // SAFETY: live handle, valid out struct and error buffer.
        let rc = unsafe {
            fp8_cuda_sys::fp8_vctl_set_limit_offset(
                self.handle,
                sel,
                new_off_uv,
                &mut rb,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        ensure!(rc == 0, "{}", vctl_err(&err));
        Self::limit_from_raw(which, &rb)
    }

    fn set_curve_shift_uv(&mut self, new_shift_uv: i32) -> Result<i32> {
        let mut rb = 0i32;
        let mut err = [0 as c_char; VCTL_ERR_LEN];
        // SAFETY: live handle, valid out pointer and error buffer.
        let rc = unsafe {
            fp8_cuda_sys::fp8_vctl_set_curve_shift(
                self.handle,
                new_shift_uv,
                &mut rb,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        ensure!(rc == 0, "{}", vctl_err(&err));
        Ok(rb)
    }
}

impl Drop for LiveCoreVoltageBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle from `fp8_vctl_open`, closed exactly once.
            unsafe { fp8_cuda_sys::fp8_vctl_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Runs the zero-write structural probe on `pci_bus_id` and prints the dry-run report.
pub fn run_probe_zero_write(pci_bus_id: &str, target_mv: Option<u32>) -> Result<CoreVoltageProbe> {
    let mut backend = LiveCoreVoltageBackend::open(pci_bus_id)?;
    let probe = backend.probe()?;
    print!("{}", format_probe_report(&probe, target_mv));
    Ok(probe)
}

/// Applies `--core-voltage <target_mv>` on `pci_bus_id` (enforcing all policy gates + hardened
/// GB206 offset guard, persisting `RestoreJournal` before the first write, and verifying every
/// readback), optionally using a measured loaded rail voltage (`loaded_volt_uv`) for Step B.
pub fn apply_live_with_loaded_ref<F>(
    pci_bus_id: &str,
    target_mv: u32,
    autotune_enabled: bool,
    has_full_sm_lock: bool,
    core_offset_mhz: i32,
    loaded_volt_uv: Option<u32>,
    persist_journal: F,
) -> Result<CoreVoltagePreimage>
where
    F: FnMut(&CoreVoltagePreimage) -> Result<()>,
{
    validate_write_policy(
        target_mv,
        autotune_enabled,
        has_full_sm_lock,
        is_effective_root(),
        false,
    )?;
    let mut backend = LiveCoreVoltageBackend::open(pci_bus_id)?;
    let probe = backend.probe()?;
    let live_off = read_live_core_offset_mhz(pci_bus_id);
    let external_vf = crate::lact::detect_external_vf(pci_bus_id);
    validate_offset_guard(&probe, target_mv, core_offset_mhz, live_off, &external_vf)?;
    apply_with_backend_loaded(&mut backend, target_mv, loaded_volt_uv, persist_journal)
}

/// Applies `--core-voltage <target_mv>` on `pci_bus_id` (legacy immediate idle-time apply).
#[allow(dead_code)]
pub fn apply_live<F>(
    pci_bus_id: &str,
    target_mv: u32,
    autotune_enabled: bool,
    has_full_sm_lock: bool,
    core_offset_mhz: i32,
    persist_journal: F,
) -> Result<CoreVoltagePreimage>
where
    F: FnMut(&CoreVoltagePreimage) -> Result<()>,
{
    apply_live_with_loaded_ref(
        pci_bus_id,
        target_mv,
        autotune_enabled,
        has_full_sm_lock,
        core_offset_mhz,
        None,
        persist_journal,
    )
}

/// Restores voltage limits (rail cap -> curve shift -> rail floor) + readback verification on `pci_bus_id`.
pub fn restore_live(pre: &CoreVoltagePreimage) -> Result<()> {
    ensure!(
        is_effective_root(),
        "REFUSED: core-voltage restore requires root (geteuid() == 0)"
    );
    let mut backend = LiveCoreVoltageBackend::open(&pre.pci_bus_id)?;
    restore_with_backend(&mut backend, pre)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rec(which: VoltLimit, eff_uv: u32, off_uv: i32) -> RailLimitRecord {
        let vfe_idx = if which == VoltLimit::Floor { 9 } else { 3 };
        RailLimitRecord::new(which, vfe_idx, eff_uv, off_uv).unwrap()
    }

    struct MockBackend {
        gpu_name: String,
        driver: String,
        base_8e_uv: u32,
        off_8e_uv: i32,
        base_42_uv: u32,
        off_42_uv: i32,
        voff_uv: i32,
        meas_uv: Option<u32>,
        events: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
        /// Simulate a driver where the floor write does not lower eff_uV (must fail & restore, never VFE).
        clamp_8e_eff: bool,
        /// Simulate a readback mismatch during restore on the cap.
        mismatch_restore_42: bool,
    }

    impl MockBackend {
        fn rtx5070ti() -> Self {
            Self {
                gpu_name: "NVIDIA GeForce RTX 5070 Ti".into(),
                driver: "620.70.06".into(),
                base_8e_uv: 800_000,
                off_8e_uv: 0,
                base_42_uv: 1_035_000,
                off_42_uv: 0,
                voff_uv: 0,
                meas_uv: Some(815_000),
                events: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                clamp_8e_eff: false,
                mismatch_restore_42: false,
            }
        }

        fn rtx5090() -> Self {
            Self {
                gpu_name: "NVIDIA GeForce RTX 5090".into(),
                driver: "620.70.06".into(),
                base_8e_uv: 800_000,
                off_8e_uv: 0,
                base_42_uv: 1_095_000,
                off_42_uv: 0,
                voff_uv: 0,
                meas_uv: Some(810_000),
                events: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                clamp_8e_eff: false,
                mismatch_restore_42: false,
            }
        }

        fn rtx5060ti() -> Self {
            Self {
                gpu_name: "NVIDIA GeForce RTX 5060 Ti".into(),
                driver: "620.70.06".into(),
                base_8e_uv: 655_000,
                off_8e_uv: 0,
                base_42_uv: 1_055_000,
                off_42_uv: 0,
                voff_uv: 0,
                meas_uv: Some(650_000),
                events: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                clamp_8e_eff: false,
                mismatch_restore_42: false,
            }
        }
    }

    #[test]
    fn plan_pins_floor_to_target_in_both_directions() {
        // GB203: stock floor 800 mV above an 760 mV target -> lowered.
        let mut b = MockBackend::rtx5070ti();
        let p = plan_voltage_writes(&b.probe().unwrap(), 760).unwrap();
        assert_eq!(p.step_a_floor_new_off_uv, Some(-40_000));
        // GB206 (RTX 5060 Ti #2): stock floor 655 mV below an 860 mV target -> raised, not skipped.
        b.base_8e_uv = 655_000;
        b.base_42_uv = 1_055_000;
        let p = plan_voltage_writes(&b.probe().unwrap(), 860).unwrap();
        assert_eq!(p.step_a_floor_new_off_uv, Some(205_000));
        assert_eq!(p.step_c_cap_new_off_uv, -195_000);
        // Floor already at the target -> no write.
        b.base_8e_uv = 860_000;
        let p = plan_voltage_writes(&b.probe().unwrap(), 860).unwrap();
        assert_eq!(p.step_a_floor_new_off_uv, None);
    }

    #[test]
    fn offset_refused_when_stock_floor_is_below_target() {
        let mut b = MockBackend::rtx5070ti();
        // GB203: stock floor 800 -> +1000 allowed below and above it (B8 760 mV, leg 3 880 mV).
        assert!(validate_offset_vs_floor(&b.probe().unwrap(), 760, 1000).is_ok());
        assert!(validate_offset_vs_floor(&b.probe().unwrap(), 880, 1000).is_ok());
        // GB206: floor 655 < 900 target -> offset refused, offset 0 allowed.
        b.base_8e_uv = 655_000;
        assert!(validate_offset_vs_floor(&b.probe().unwrap(), 900, 1000).is_err());
        assert!(validate_offset_vs_floor(&b.probe().unwrap(), 900, 0).is_ok());
        // Already-raised floor (stale write) still counts as the stock 655 mV floor.
        b.off_8e_uv = 245_000;
        assert!(validate_offset_vs_floor(&b.probe().unwrap(), 900, 1000).is_err());
    }

    #[test]
    fn apply_on_gb206_raises_floor_then_restores_it() {
        let mut b = MockBackend::rtx5070ti();
        b.base_8e_uv = 635_000;
        b.base_42_uv = 1_030_000;
        b.meas_uv = Some(885_000);
        let pre = apply_with_backend(&mut b, 800, |_| Ok(())).unwrap();
        let after = b.probe().unwrap();
        assert_eq!(after.floor_limit.eff_uv, 800_000);
        assert_eq!(after.cap_limit.eff_uv, 800_000);
        restore_with_backend(&mut b, &pre).unwrap();
        let after = b.probe().unwrap();
        assert_eq!(
            (
                after.floor_limit.off_uv,
                after.cap_limit.off_uv,
                after.curve_shift_uv
            ),
            (0, 0, 0)
        );
    }

    impl CoreVoltageBackend for MockBackend {
        fn probe(&mut self) -> Result<CoreVoltageProbe> {
            let eff_8e = if self.clamp_8e_eff {
                self.base_8e_uv
            } else {
                (self.base_8e_uv as i32 + self.off_8e_uv) as u32
            };
            let eff_42 = (self.base_42_uv as i32 + self.off_42_uv) as u32;
            Ok(CoreVoltageProbe {
                pci_bus_id: "00000000:01:00.0".into(),
                gpu_name: self.gpu_name.clone(),
                driver_version: self.driver.clone(),
                driver_allowlisted: validate_driver_allowlist(&self.driver).is_ok(),
                ctrl_table_size: 0x9b8,
                floor_limit: make_rec(VoltLimit::Floor, eff_8e, self.off_8e_uv),
                cap_limit: make_rec(VoltLimit::Cap, eff_42, self.off_42_uv),
                curve_shift_uv: self.voff_uv,
                meas_volt_uv: self.meas_uv,
            })
        }

        fn set_limit_off_uv(
            &mut self,
            which: VoltLimit,
            new_off_uv: i32,
        ) -> Result<RailLimitRecord> {
            self.events
                .borrow_mut()
                .push(format!("{}_set:{new_off_uv}", which.name()));
            match which {
                VoltLimit::Floor => {
                    self.off_8e_uv = new_off_uv;
                    let eff = if self.clamp_8e_eff {
                        self.base_8e_uv
                    } else {
                        (self.base_8e_uv as i32 + self.off_8e_uv) as u32
                    };
                    Ok(make_rec(VoltLimit::Floor, eff, self.off_8e_uv))
                }
                VoltLimit::Cap => {
                    if self.mismatch_restore_42 && new_off_uv == 0 {
                        // Simulate sticky cap refusing to restore to 0
                        return Ok(make_rec(
                            VoltLimit::Cap,
                            (self.base_42_uv as i32 + self.off_42_uv) as u32,
                            self.off_42_uv,
                        ));
                    }
                    self.off_42_uv = new_off_uv;
                    let eff = (self.base_42_uv as i32 + self.off_42_uv) as u32;
                    Ok(make_rec(VoltLimit::Cap, eff, self.off_42_uv))
                }
            }
        }

        fn set_curve_shift_uv(&mut self, new_voff_uv: i32) -> Result<i32> {
            self.events
                .borrow_mut()
                .push(format!("shift_set:{new_voff_uv}"));
            self.voff_uv = new_voff_uv;
            Ok(self.voff_uv)
        }
    }

    #[test]
    fn allowlist_accepts_only_exact_620_70_06() {
        assert!(validate_driver_allowlist("620.70.06").is_ok());
        assert!(validate_driver_allowlist(" 620.70.06\n").is_ok());
        for bad in [
            "",
            "615.78.08",
            "620.70.05",
            "620.70.07",
            "620.71.00",
            "625.00.00",
            "620.70.06-beta",
            "unknown",
            "not-a-version",
        ] {
            assert!(
                validate_driver_allowlist(bad).is_err(),
                "driver '{bad}' must be refused"
            );
        }
    }

    #[test]
    fn voltage_bounds_and_per_gpu_list_validation() {
        assert_eq!(validate_core_voltage_mv(0).unwrap(), None);
        assert_eq!(validate_core_voltage_mv(650).unwrap(), Some(650));
        assert_eq!(validate_core_voltage_mv(760).unwrap(), Some(760));
        assert_eq!(validate_core_voltage_mv(900).unwrap(), Some(900));
        for bad in [1, 599, 600, 649, 901, 1000] {
            assert!(
                validate_core_voltage_mv(bad).is_err(),
                "{bad} mV must be refused"
            );
        }
        assert_eq!(
            validate_core_voltage_list(&[760, 0, 0, 0], 4).unwrap(),
            vec![Some(760), None, None, None]
        );
        assert_eq!(
            validate_core_voltage_list(&[760], 2).unwrap(),
            vec![Some(760), Some(760)]
        );
        assert!(validate_core_voltage_list(&[760, 760], 4).is_err());
    }

    #[test]
    fn policy_refuses_autotune_missing_full_lock_non_root_and_unacked_toml() {
        // Valid root + full lock + autotune off
        assert!(validate_write_policy(760, false, true, true, false).is_ok());
        // Dry-run works unprivileged
        assert!(validate_write_policy(760, false, true, false, true).is_ok());
        // Refuses --autotune together with --core-voltage
        assert!(validate_write_policy(760, true, true, true, false).is_err());
        assert!(validate_write_policy(760, true, true, true, true).is_err());
        // Refuses missing full SM lock (no lock or cap only)
        assert!(validate_write_policy(760, false, false, true, false).is_err());
        // Refuses non-root for real writes
        assert!(validate_write_policy(760, false, true, false, false).is_err());
        // Refuses out-of-bounds
        assert!(validate_write_policy(600, false, true, true, false).is_err());
        // TOML ack check
        assert!(validate_toml_opt_in_ack(false, false).is_ok());
        assert!(validate_toml_opt_in_ack(true, false).is_err());
        assert!(validate_toml_opt_in_ack(true, true).is_ok());
    }

    #[test]
    fn journal_written_before_first_write_and_apply_restore_orders_match_spec() {
        let mut mock = MockBackend::rtx5070ti();
        let events = mock.events.clone();
        let mut journal_events = Vec::new();
        let pre = apply_with_backend(&mut mock, 760, |p| {
            // At the exact instant journal is persisted, ZERO hardware writes have occurred.
            assert!(
                events.borrow().is_empty(),
                "journal must be written BEFORE any voltage write, saw {:?}",
                events.borrow()
            );
            journal_events.push(p.clone());
            Ok(())
        })
        .unwrap();

        assert_eq!(journal_events.len(), 1);
        assert_eq!(pre.orig_floor_off_uv, 0);
        assert_eq!(pre.orig_cap_off_uv, 0);
        assert_eq!(pre.orig_curve_shift_uv, 0);
        // Apply order MUST be A (floor) -> B (curve shift) -> C (cap), zero VFE writes!
        assert_eq!(
            *events.borrow(),
            vec!["floor_set:-40000", "shift_set:-60000", "cap_set:-275000",]
        );

        // Now verify restore order: rail cap -> curve shift -> rail floor
        events.borrow_mut().clear();
        restore_with_backend(&mut mock, &pre).unwrap();
        assert_eq!(
            *events.borrow(),
            vec!["cap_set:0", "shift_set:0", "floor_set:0",]
        );
        let after = mock.probe().unwrap();
        assert_eq!(after.floor_limit.eff_uv, 800_000);
        assert_eq!(after.floor_limit.off_uv, 0);
        assert_eq!(after.cap_limit.eff_uv, 1_035_000);
        assert_eq!(after.cap_limit.off_uv, 0);
        assert_eq!(after.curve_shift_uv, 0);
    }

    #[test]
    fn apply_readback_mismatch_forbids_vfe_and_restores_cleanly() {
        let mut mock = MockBackend::rtx5070ti();
        let events = mock.events.clone();
        mock.clamp_8e_eff = true;
        let res = apply_with_backend(&mut mock, 760, |_| Ok(()));
        let err = format!("{:#}", res.unwrap_err());
        assert!(err.contains("VFE writes are forbidden"), "got: {err}");
        // Step A ran, saw mismatch, restored cap/curve/floor, never touched the cap target or VFE.
        assert_eq!(
            *events.borrow(),
            vec![
                "floor_set:-40000",
                "cap_set:0",
                "shift_set:0",
                "floor_set:0",
            ]
        );
    }

    #[test]
    fn restore_readback_mismatch_warns_reboot_recommended_and_returns_err() {
        let mut mock = MockBackend::rtx5070ti();
        let pre = apply_with_backend(&mut mock, 760, |_| Ok(())).unwrap();
        mock.mismatch_restore_42 = true;
        let err = format!("{:#}", restore_with_backend(&mut mock, &pre).unwrap_err());
        assert!(
            err.contains("reboot recommended"),
            "expected 'reboot recommended', got: {err}"
        );
    }

    #[test]
    fn unlisted_driver_is_refused_before_journal_or_writes() {
        let mut mock = MockBackend::rtx5070ti();
        mock.driver = "620.71.00".into();
        let mut journal_called = false;
        let res = apply_with_backend(&mut mock, 760, |_| {
            journal_called = true;
            Ok(())
        });
        assert!(res.is_err());
        assert!(!journal_called);
        assert!(mock.events.borrow().is_empty());
    }

    #[test]
    fn pci_bus_parsing_handles_short_and_canonical_bdf() {
        assert_eq!(parse_pci_bus_number("00000000:01:00.0").unwrap(), 1);
        assert_eq!(parse_pci_bus_number("0000:0a:00.0").unwrap(), 0x0a);
        assert!(parse_pci_bus_number("invalid").is_err());
    }

    #[test]
    fn step1_live_offset_gt_zero_with_configured_zero_refused_on_low_floor_allowed_on_800mv() {
        let flat = crate::lact::ExternalVfState::default();

        // GB206 (stock floor 655 mV): configured 0 + live +100 -> REFUSED with source + guidance.
        let mut b60 = MockBackend::rtx5060ti();
        let p60 = b60.probe().unwrap();
        let err = format!(
            "{:#}",
            validate_offset_guard(&p60, 840, 0, Ok(100), &flat).unwrap_err()
        );
        assert!(err.contains("RTX 5060 Ti"), "{err}");
        assert!(err.contains("655.0 mV"), "{err}");
        assert!(err.contains("+100 MHz"), "{err}");
        assert!(err.contains("live NVML"), "{err}");
        assert!(err.contains("use offset 0 on this card"), "{err}");

        // Configured +100 + live 0 -> REFUSED naming config.
        let err_cfg = format!(
            "{:#}",
            validate_offset_guard(&p60, 840, 100, Ok(0), &flat).unwrap_err()
        );
        assert!(err_cfg.contains("config"), "{err_cfg}");
        assert!(err_cfg.contains("use offset 0 on this card"), "{err_cfg}");

        // Both 0 -> ALLOWED.
        assert!(validate_offset_guard(&p60, 840, 0, Ok(0), &flat).is_ok());

        // GB203 (stock floor 800 mV): live +1000 with configured 0 -> ALLOWED.
        let mut b70 = MockBackend::rtx5070ti();
        let p70 = b70.probe().unwrap();
        assert!(validate_offset_guard(&p70, 760, 0, Ok(1000), &flat).is_ok());
        assert!(validate_offset_guard(&p70, 760, 1000, Ok(1000), &flat).is_ok());

        // GB202 (stock floor 800 mV): allowed too.
        let mut b90 = MockBackend::rtx5090();
        let p90 = b90.probe().unwrap();
        assert!(validate_offset_guard(&p90, 780, 1000, Ok(1000), &flat).is_ok());
    }

    #[test]
    fn step1_live_offset_read_error_fails_closed_on_low_floor_allowed_on_800mv() {
        let flat = crate::lact::ExternalVfState::default();

        let mut b60 = MockBackend::rtx5060ti();
        let p60 = b60.probe().unwrap();
        let err = format!(
            "{:#}",
            validate_offset_guard(&p60, 840, 0, Err("nvml rc=3".into()), &flat).unwrap_err()
        );
        assert!(err.contains("RTX 5060 Ti"), "{err}");
        assert!(err.contains("655.0 mV"), "{err}");
        assert!(err.contains("live NVML"), "{err}");
        assert!(err.contains("use offset 0 on this card"), "{err}");

        // GB203 (stock floor 800 mV): offset read error is NOT a low-floor refusal.
        let mut b70 = MockBackend::rtx5070ti();
        let p70 = b70.probe().unwrap();
        assert!(validate_offset_guard(&p70, 760, 1000, Err("nvml rc=3".into()), &flat).is_ok());
    }

    #[test]
    fn step1_lact_curve_active_or_unknown_refused_on_low_floor_allowed_on_800mv() {
        let active_curve = crate::lact::ExternalVfState {
            curve: crate::lact::CurveState::Active { nonzero_points: 12 },
            max_curve_offset_mhz: 250,
            profile: Some("PRL-405".into()),
            ..Default::default()
        };
        let unknown_curve = crate::lact::ExternalVfState {
            curve: crate::lact::CurveState::Unknown {
                reason: "lactd socket unreadable".into(),
            },
            ..Default::default()
        };

        let mut b60 = MockBackend::rtx5060ti();
        let p60 = b60.probe().unwrap();
        let err = format!(
            "{:#}",
            validate_offset_guard(&p60, 840, 0, Ok(0), &active_curve).unwrap_err()
        );
        assert!(err.contains("RTX 5060 Ti"), "{err}");
        assert!(err.contains("655.0 mV"), "{err}");
        assert!(err.contains("LACT curve"), "{err}");
        assert!(err.contains("use offset 0 on this card"), "{err}");

        // Unknown LACT state also fails closed on low-floor dies.
        assert!(validate_offset_guard(&p60, 840, 0, Ok(0), &unknown_curve).is_err());

        // GB203 (800 mV floor): LACT curve is allowed.
        let mut b70 = MockBackend::rtx5070ti();
        let p70 = b70.probe().unwrap();
        assert!(validate_offset_guard(&p70, 760, 1000, Ok(0), &active_curve).is_ok());
    }

    #[test]
    fn step1_precheck_refuses_before_any_write_zero_backend_writes() {
        let flat = crate::lact::ExternalVfState::default();
        let mut b60 = MockBackend::rtx5060ti();
        let res = precheck_offset_guard_with_backend(&mut b60, 840, 100, Ok(0), &flat);
        assert!(res.is_err());
        assert!(
            b60.events.borrow().is_empty(),
            "pre-check must perform ZERO voltage writes, saw {:?}",
            b60.events.borrow()
        );

        let res_live = precheck_offset_guard_with_backend(&mut b60, 840, 0, Ok(150), &flat);
        assert!(res_live.is_err());
        assert!(b60.events.borrow().is_empty());
    }

    #[test]
    fn step1_runtime_positive_offset_write_blocked_while_core_voltage_active() {
        assert!(guard_runtime_core_offset_write(true, 100, "00000000:02:00.0").is_err());
        assert!(guard_runtime_core_offset_write(true, 1, "00000000:02:00.0").is_err());
        // Writing 0 (OQ-043 load-release) or negative offsets remains allowed.
        assert!(guard_runtime_core_offset_write(true, 0, "00000000:02:00.0").is_ok());
        assert!(guard_runtime_core_offset_write(true, -30, "00000000:02:00.0").is_ok());
        // Without --core-voltage active, positive offsets are allowed.
        assert!(guard_runtime_core_offset_write(false, 500, "00000000:02:00.0").is_ok());
    }

    #[test]
    fn step2_shift_from_loaded_reference_885mv_target_840_gives_minus_50mv() {
        // Plan test vector: 885 mV loaded, 840 target -> v_ref = 890 mV, shift = -50,000 uV.
        assert_eq!(
            compute_curve_shift_uv_from_loaded(840, 885_000),
            (890, -50_000)
        );
        // Balanced 900 mV target with 930 mV loaded -> v_ref = 935 mV, shift = -35,000 uV.
        assert_eq!(
            compute_curve_shift_uv_from_loaded(900, 930_000),
            (935, -35_000)
        );
        // Loaded already below target -> clamped to 0 uV (never positive shift).
        assert_eq!(compute_curve_shift_uv_from_loaded(900, 890_000), (895, 0));
        // Extreme drop clamped at -300,000 uV.
        assert_eq!(
            compute_curve_shift_uv_from_loaded(650, 1_100_000),
            (1105, -300_000)
        );
    }

    #[test]
    fn step2_gate_refuses_when_median_clock_is_2010_under_2300_lock_and_accepts_2295() {
        let t0 = Instant::now();
        // Power/thermal-limited card stuck at 2,010 MHz under 2,300 lock -> Skip.
        let mut s_bad = DeferredCoreVoltageSampler::new("00000000:02:00.0".into(), 840, 2300);
        let mut decision = None;
        for step in 0..=110u64 {
            let now = t0 + Duration::from_millis(step * 200);
            if let Some(d) = s_bad.observe(now, true, Some(2010), Some(885_000)) {
                decision = Some(d);
                break;
            }
        }
        match decision.expect("should finish after 15 s warm-up + 5 s sample") {
            DeferredVoltageDecision::Skip { reason } => {
                assert_eq!(
                    reason,
                    "[core-voltage] skipped on pci=00000000:02:00.0: the card does not hold the 2300 MHz lock at stock voltage (median 2010 MHz), the curve shift would be unreliable"
                );
            }
            other => panic!("expected Skip, got {other:?}"),
        }

        // Card holding 2,295 MHz (within 15 MHz of 2,300) at 885 mV loaded -> Apply (-50,000 uV).
        let mut s_ok = DeferredCoreVoltageSampler::new("00000000:02:00.0".into(), 840, 2300);
        let mut decision = None;
        for step in 0..=110u64 {
            let now = t0 + Duration::from_millis(step * 200);
            if let Some(d) = s_ok.observe(now, true, Some(2295), Some(885_000)) {
                decision = Some(d);
                break;
            }
        }
        assert_eq!(
            decision,
            Some(DeferredVoltageDecision::Apply {
                median_sm_mhz: 2295,
                median_loaded_volt_uv: 885_000,
                v_ref_mv: 890,
                shift_uv: -50_000,
            })
        );
    }

    #[test]
    fn step2_no_writes_before_warmup_and_idle_gap_resets_timer() {
        let t0 = Instant::now();
        let mut s = DeferredCoreVoltageSampler::new("00000000:02:00.0".into(), 840, 2300);
        // 0..14.8 s: warm-up not elapsed -> never in sample window, always None.
        for step in 0..74u64 {
            let now = t0 + Duration::from_millis(step * 200);
            assert!(s.observe(now, true, Some(2300), Some(885_000)).is_none());
            assert!(!s.in_sample_window(now));
        }
        // Idle gap at 14.8 s resets warm-up cleanly.
        let t_idle = t0 + Duration::from_millis(14_800);
        assert!(s.observe(t_idle, false, Some(210), Some(650_000)).is_none());

        // Restart load at t1 = t0 + 16 s; must wait full 15 s warm-up + 5 s sample from t1.
        let t1 = t0 + Duration::from_secs(16);
        for step in 0..99u64 {
            let now = t1 + Duration::from_millis(step * 200);
            assert!(
                s.observe(now, true, Some(2300), Some(885_000)).is_none(),
                "must not fire at step {step} ({} ms)",
                step * 200
            );
        }
        // At t1 + 20.0 s (step 100), sample window completes -> Apply.
        let dec = s.observe(
            t1 + Duration::from_secs(20),
            true,
            Some(2300),
            Some(885_000),
        );
        assert!(matches!(dec, Some(DeferredVoltageDecision::Apply { .. })));
    }

    #[test]
    fn step2_gb203_and_gb202_plans_unchanged_bit_identical() {
        // RTX 5070 Ti (GB203): stock floor 800 mV -> not low-floor, exact original plan.
        let mut b70 = MockBackend::rtx5070ti();
        let p70 = b70.probe().unwrap();
        assert!(!is_low_floor_die(&p70));
        let plan70 = plan_voltage_writes(&p70, 760).unwrap();
        assert_eq!(
            plan70,
            PlannedVoltageWrites {
                target_mv: 760,
                target_uv: 760_000,
                step_a_floor_new_off_uv: Some(-40_000),
                step_b_curve_shift_uv: -60_000,
                step_c_cap_new_off_uv: -275_000,
            }
        );

        // RTX 5090 (GB202 probe: floor 800 mV, cap 1,095 mV, shift 0): not low-floor.
        let mut b90 = MockBackend::rtx5090();
        let p90 = b90.probe().unwrap();
        assert!(!is_low_floor_die(&p90));
        assert_eq!(
            plan_voltage_writes(&p90, 780).unwrap(),
            PlannedVoltageWrites {
                target_mv: 780,
                target_uv: 780_000,
                step_a_floor_new_off_uv: Some(-20_000),
                step_b_curve_shift_uv: -40_000,
                step_c_cap_new_off_uv: -315_000,
            }
        );
        assert_eq!(
            plan_voltage_writes(&p90, 715).unwrap(),
            PlannedVoltageWrites {
                target_mv: 715,
                target_uv: 715_000,
                step_a_floor_new_off_uv: Some(-85_000),
                step_b_curve_shift_uv: -105_000,
                step_c_cap_new_off_uv: -380_000,
            }
        );
    }

    #[test]
    fn step2_deferred_apply_writes_journal_before_first_write_and_preserves_restore_order() {
        let mut b60 = MockBackend::rtx5060ti();
        let probe = b60.probe().unwrap();
        assert!(is_low_floor_die(&probe));
        // At idle (650 mV), the old idle-time formula produced shift = 0 for target 840 mV.
        assert_eq!(
            plan_voltage_writes(&probe, 840)
                .unwrap()
                .step_b_curve_shift_uv,
            0
        );

        // With loaded reference 885 mV, Step B shifts -50,000 uV, journal is written BEFORE any
        // voltage write, and apply/restore orders remain unchanged.
        let events = b60.events.clone();
        let mut journal_written = false;
        let pre = apply_with_backend_loaded(&mut b60, 840, Some(885_000), |_pre| {
            assert!(
                events.borrow().is_empty(),
                "journal MUST be written before first write in deferred path, saw {:?}",
                events.borrow()
            );
            journal_written = true;
            Ok(())
        })
        .unwrap();
        assert!(journal_written);
        assert_eq!(
            *events.borrow(),
            vec!["floor_set:185000", "shift_set:-50000", "cap_set:-215000",]
        );
        let mid = b60.probe().unwrap();
        assert_eq!(mid.floor_limit.eff_uv, 840_000);
        assert_eq!(mid.cap_limit.eff_uv, 840_000);
        assert_eq!(mid.curve_shift_uv, -50_000);

        events.borrow_mut().clear();
        restore_with_backend(&mut b60, &pre).unwrap();
        assert_eq!(
            *events.borrow(),
            vec!["cap_set:0", "shift_set:0", "floor_set:0"]
        );
        let after = b60.probe().unwrap();
        assert_eq!(
            (
                after.floor_limit.off_uv,
                after.cap_limit.off_uv,
                after.curve_shift_uv
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn step2_sigint_during_warmup_leaves_no_voltage_write_and_no_journal_voltage_fields() {
        let mut b60 = MockBackend::rtx5060ti();
        let mut sampler = DeferredCoreVoltageSampler::new("00000000:02:00.0".into(), 840, 2300);
        let base_journal = crate::restore_journal::RestoreJournal {
            pid: std::process::id(),
            pci_bus_id: "00000000:02:00.0".into(),
            owner: "mine".into(),
            orig_core_offset_mhz: Some(0),
            reset_gpu_clock: true,
            gpu_lock_mhz: Some(2300),
            reset_mem_clock: true,
            ..Default::default()
        };
        let t0 = Instant::now();
        // Run 10 s of warm-up, then SIGINT stops the loop before 15 s + 5 s completes.
        for step in 0..50u64 {
            let now = t0 + Duration::from_millis(step * 200);
            let dec = sampler.observe(now, true, Some(2300), Some(885_000));
            assert!(dec.is_none());
        }
        // SIGINT exits: zero backend writes and zero voltage fields in RestoreJournal.
        assert!(!sampler.is_completed());
        assert!(b60.events.borrow().is_empty());
        assert!(!base_journal.has_rm_voltage());
        assert!(base_journal.orig_volt_floor_off_uv.is_none());
        assert!(base_journal.orig_volt_cap_off_uv.is_none());
        assert!(base_journal.orig_curve_shift_uv.is_none());
        assert!(base_journal.rm_voltage_driver.is_none());
        // Probe remains completely stock.
        let after = b60.probe().unwrap();
        assert_eq!(
            (
                after.floor_limit.off_uv,
                after.cap_limit.off_uv,
                after.curve_shift_uv
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn q61_high_floor_deferred_loaded_ref_computes_loaded_shift_and_respects_tolerance() {
        // RTX 5090 balanced-uv (1942 MHz, 795 mV): stock loaded ~855 mV @ 1935 MHz -> v_ref=860, shift=-65 mV
        // (unlike idle 800 mV fallback which wrote -25 mV and clipped SM to 1807 MHz).
        let mut s_bal = DeferredCoreVoltageSampler::with_clock_tolerance(
            "00000000:01:00.0".into(),
            795,
            1942,
            DEFERRED_CLOCK_TOLERANCE_HIGH_FLOOR_MHZ,
        );
        let t0 = Instant::now();
        let mut dec = None;
        for step in 0..=110u64 {
            let now = t0 + Duration::from_millis(step * 200);
            if let Some(d) = s_bal.observe(now, true, Some(1935), Some(855_000)) {
                dec = Some(d);
                break;
            }
        }
        assert_eq!(
            dec,
            Some(DeferredVoltageDecision::Apply {
                median_sm_mhz: 1935,
                median_loaded_volt_uv: 855_000,
                v_ref_mv: 860,
                shift_uv: -65_000,
            })
        );

        // RTX 5090 max-uv (2340 MHz lock, 780 mV): stock runs ~2315 MHz (25 MHz below lock <= 45 MHz tol).
        let mut s_max = DeferredCoreVoltageSampler::with_clock_tolerance(
            "00000000:01:00.0".into(),
            780,
            2340,
            DEFERRED_CLOCK_TOLERANCE_HIGH_FLOOR_MHZ,
        );
        let mut dec_max = None;
        for step in 0..=110u64 {
            let now = t0 + Duration::from_millis(step * 200);
            if let Some(d) = s_max.observe(now, true, Some(2315), Some(940_000)) {
                dec_max = Some(d);
                break;
            }
        }
        assert_eq!(
            dec_max,
            Some(DeferredVoltageDecision::Apply {
                median_sm_mhz: 2315,
                median_loaded_volt_uv: 940_000,
                v_ref_mv: 945,
                shift_uv: -165_000,
            })
        );

        // Severely power-throttled card (2200 MHz vs 2340 MHz lock, 140 MHz > 45 MHz) is still skipped.
        let mut s_skip = DeferredCoreVoltageSampler::with_clock_tolerance(
            "00000000:01:00.0".into(),
            780,
            2340,
            DEFERRED_CLOCK_TOLERANCE_HIGH_FLOOR_MHZ,
        );
        let mut dec_skip = None;
        for step in 0..=110u64 {
            let now = t0 + Duration::from_millis(step * 200);
            if let Some(d) = s_skip.observe(now, true, Some(2200), Some(860_000)) {
                dec_skip = Some(d);
                break;
            }
        }
        assert!(matches!(
            dec_skip,
            Some(DeferredVoltageDecision::Skip { .. })
        ));
    }
}

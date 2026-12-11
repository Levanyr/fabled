//! Crash-recovery restore journal (R3-09 §3, restore safety).
//!
//! Before the miner or autotune leaves an NVML change in place, it writes what it would undo to
//! `pending_restore_<pci>.json` (atomic: tmp -> 0600 -> fsync -> rename) in the runtime
//! directory, and removes it after a clean restore. `SIGKILL` / OOM kills cannot be caught, so
//! `fp8-miner restore-state` (systemd `ExecStopPost=`, and every `mine` / `autotune` start)
//! replays journals whose process is gone: NVML offset, clock locks, power limit, then the LACT
//! profile an `--override-external-vf` run replaced.
//!
//! Directory: `$FP8_RUNTIME_DIR`, else `/run/fp8-miner` (systemd `RuntimeDirectory=fp8-miner`;
//! `ProtectSystem=strict` makes `/run` read-only otherwise), else `$XDG_RUNTIME_DIR/fp8-engine`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::mem_switch::{MemSwitchOp, NvmlClockWriter, SM_CAP_MIN_MHZ, SmLock, release_ops};
use crate::nvml::normalize_pci_bus_id;

/// What one process changed on one GPU and how to undo it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreJournal {
    pub pid: u32,
    pub pci_bus_id: String,
    /// `mine` or `autotune`.
    pub owner: String,
    #[serde(default)]
    pub orig_core_offset_mhz: Option<i32>,
    #[serde(default)]
    pub reset_gpu_clock: bool,
    #[serde(default)]
    pub reset_mem_clock: bool,
    /// The SM clock lock value in effect (cap or full lock), so replay can turn a full lock into
    /// a cap before it resets memory (OQ-032). `None` in journals written before it existed.
    #[serde(default)]
    pub gpu_lock_mhz: Option<u32>,
    #[serde(default)]
    pub orig_power_limit_mw: Option<u32>,
    /// LACT profile to re-apply last (an NVML offset replaced its curve).
    #[serde(default)]
    pub lact_profile: Option<String>,
    /// Pre-write rail floor offset (uV) for `--core-voltage` restore.
    #[serde(default)]
    pub orig_volt_floor_off_uv: Option<i32>,
    /// Pre-write rail cap offset (uV) for `--core-voltage` restore.
    #[serde(default)]
    pub orig_volt_cap_off_uv: Option<i32>,
    /// Pre-write V/f curve shift (uV) for `--core-voltage` restore.
    #[serde(default)]
    pub orig_curve_shift_uv: Option<i32>,
    /// Driver version active when `--core-voltage` wrote voltage limits.
    #[serde(default)]
    pub rm_voltage_driver: Option<String>,
}

impl RestoreJournal {
    pub fn has_rm_voltage(&self) -> bool {
        self.orig_volt_floor_off_uv.is_some()
            || self.orig_volt_cap_off_uv.is_some()
            || self.orig_curve_shift_uv.is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.orig_core_offset_mhz.is_none()
            && !self.reset_gpu_clock
            && !self.reset_mem_clock
            && self.orig_power_limit_mw.is_none()
            && self.lact_profile.is_none()
            && !self.has_rm_voltage()
    }
}

/// One replay action, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayStep {
    Clock(MemSwitchOp),
    RmVoltageRestore {
        orig_floor_off_uv: i32,
        orig_cap_off_uv: i32,
        orig_curve_shift_uv: i32,
        driver: String,
    },
    PowerLimitMw(u32),
    LactProfile(String),
}

/// The undo steps of a journal: nothing while its process is alive; otherwise (when voltage
/// was written) core offset `0` first (OQ-043), then voltage restore (rail cap -> curve shift -> rail floor),
/// then the clocks in [`crate::mem_switch::release_ops`] order, then the power limit, the LACT
/// profile last (so LACT's curve is what remains).
pub fn plan_replay(j: &RestoreJournal, process_alive: bool) -> Vec<ReplayStep> {
    if process_alive {
        return Vec::new();
    }
    // Whether the lock was a cap or a full lock is not journaled: a known value is treated as a
    // full lock (one extra cap write before the memory reset); `Cap(0)` = value unknown.
    let sm = match (j.reset_gpu_clock, j.gpu_lock_mhz) {
        (false, _) => SmLock::Released,
        (true, Some(c)) => SmLock::Full(c),
        (true, None) => SmLock::Cap(0),
    };
    let mut steps = Vec::new();
    let cur_off_for_release = if j.has_rm_voltage() {
        // Design §2.2 step 4: OQ-043 offset 0 FIRST while lock is held, then restore voltage
        // (rail cap -> curve shift -> rail floor), then proceed with standard release_ops.
        steps.push(ReplayStep::Clock(MemSwitchOp::CoreOffset(0)));
        steps.push(ReplayStep::RmVoltageRestore {
            orig_floor_off_uv: j.orig_volt_floor_off_uv.unwrap_or(0),
            orig_cap_off_uv: j.orig_volt_cap_off_uv.unwrap_or(0),
            orig_curve_shift_uv: j.orig_curve_shift_uv.unwrap_or(0),
            driver: j.rm_voltage_driver.clone().unwrap_or_default(),
        });
        Some(0)
    } else {
        None
    };
    let plan = release_ops(
        cur_off_for_release,
        j.orig_core_offset_mhz,
        j.reset_mem_clock,
        sm,
    );
    steps.extend(plan.ops.into_iter().map(ReplayStep::Clock));
    if let Some(mw) = j.orig_power_limit_mw {
        steps.push(ReplayStep::PowerLimitMw(mw));
    }
    if let Some(p) = &j.lact_profile {
        steps.push(ReplayStep::LactProfile(p.clone()));
    }
    steps
}

/// `kill(pid, 0)`: alive unless the process is gone (`ESRCH`).
pub fn pid_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 only checks for existence/permission.
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

fn dir_usable(dir: &Path) -> bool {
    std::fs::create_dir_all(dir).is_ok()
        && std::fs::metadata(dir).is_ok_and(|m| m.is_dir() && !m.permissions().readonly())
        && tempfile_probe(dir)
}

fn tempfile_probe(dir: &Path) -> bool {
    let probe = dir.join(format!(".probe-{}", std::process::id()));
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// The journal directory (see module docs), `None` when none is writable.
pub fn journal_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("FP8_RUNTIME_DIR").map(PathBuf::from) {
        return dir_usable(&d).then_some(d);
    }
    let run = PathBuf::from("/run/fp8-miner");
    if dir_usable(&run) {
        return Some(run);
    }
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(|x| PathBuf::from(x).join("fp8-engine"))
        .filter(|d| dir_usable(d))
}

pub fn journal_path_in(dir: &Path, pci_bus_id: &str) -> PathBuf {
    let sanitized: String = normalize_pci_bus_id(pci_bus_id)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    dir.join(format!("pending_restore_{sanitized}.json"))
}

/// Atomic write (tmp -> 0600 -> fsync -> rename). An empty journal removes the file instead.
pub fn write_in(dir: &Path, j: &RestoreJournal) -> Result<PathBuf> {
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt as _;
    let path = journal_path_in(dir, &j.pci_bus_id);
    if j.is_empty() {
        let _ = std::fs::remove_file(&path);
        return Ok(path);
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let body = serde_json::to_vec_pretty(j)?;
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .with_context(|| format!("open {}", tmp.display()))?;
        f.write_all(&body)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &path).with_context(|| format!("rename to {}", path.display()))?;
    Ok(path)
}

/// Best-effort journal write in [`journal_dir`] (logs and continues when none is writable).
pub fn record(j: &RestoreJournal) {
    let Some(dir) = journal_dir() else {
        return;
    };
    if let Err(e) = write_in(&dir, j) {
        eprintln!(
            "[fp8-miner] warning: restore journal for pci={} not written: {e:#}",
            j.pci_bus_id
        );
    }
}

/// Removes this process's journal for `pci_bus_id` after a clean restore.
pub fn clear(pci_bus_id: &str) {
    if let Some(dir) = journal_dir() {
        let path = journal_path_in(&dir, pci_bus_id);
        if let Ok(raw) = std::fs::read(&path)
            && serde_json::from_slice::<RestoreJournal>(&raw)
                .is_ok_and(|j| j.pid == std::process::id())
        {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Executes replay steps; returns `(lines, all_rm_voltage_verified)`. As in
/// [`crate::mem_switch::run_release`], the memory reset is skipped when a clock step before it
/// failed (it would run under a core offset or a full SM lock, OQ-032).
pub fn run_replay(pci_bus_id: &str, steps: &[ReplayStep]) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut rm_voltage_ok = true;
    let nvml = crate::nvml::NvmlSession::shared();
    let handle = nvml
        .as_ref()
        .and_then(|s| s.device_by_pci_bus_id(pci_bus_id).ok());
    let mut before_switch_failed = false;
    let mut switched = false;
    for step in steps {
        let res: std::result::Result<(), String> = match (step, &nvml, &handle) {
            (ReplayStep::LactProfile(p), _, _) => crate::lact::restore_lact_profile(p),
            (
                ReplayStep::RmVoltageRestore {
                    orig_floor_off_uv,
                    orig_cap_off_uv,
                    orig_curve_shift_uv,
                    driver,
                },
                _,
                _,
            ) => crate::core_voltage::restore_live(&crate::core_voltage::CoreVoltagePreimage {
                pci_bus_id: pci_bus_id.to_string(),
                driver_version: driver.clone(),
                orig_floor_off_uv: *orig_floor_off_uv,
                orig_cap_off_uv: *orig_cap_off_uv,
                orig_curve_shift_uv: *orig_curve_shift_uv,
            })
            .map_err(|e| format!("{e:#}")),
            (ReplayStep::Clock(op), _, _) if op.is_mem() && before_switch_failed => Err(
                "skipped: a step before it failed; set the core offset to 0, then run `nvidia-smi -rmc` (OQ-032)".into(),
            ),
            (_, Some(s), Some(h)) => match step {
                ReplayStep::Clock(op) => crate::mem_switch::write_op(
                    &mut NvmlClockWriter {
                        session: s,
                        handle: h,
                        sm_cap_min_mhz: SM_CAP_MIN_MHZ,
                    },
                    *op,
                ),
                ReplayStep::PowerLimitMw(mw) => s.set_power_limit_mw(h, *mw),
                ReplayStep::LactProfile(_) | ReplayStep::RmVoltageRestore { .. } => {
                    unreachable!("handled above")
                }
            }
            .map_err(|rc| format!("NVML rc={rc}")),
            _ => Err("NVML unavailable".into()),
        };
        if matches!(step, ReplayStep::RmVoltageRestore { .. }) && res.is_err() {
            rm_voltage_ok = false;
        }
        if let ReplayStep::Clock(op) = step {
            switched |= op.is_mem();
            before_switch_failed |= res.is_err() && !switched;
        }
        out.push(match res {
            Ok(()) => format!("{step:?}: ok"),
            Err(e) => format!("{step:?}: FAILED ({e})"),
        });
    }
    (out, rm_voltage_ok)
}

/// Replays every journal in `dir` whose process is gone (`only_pci`: just that GPU) and
/// removes it (ONLY after verified voltage restore when voltage fields are present).
/// Returns one report line per journal handled.
pub fn replay_stale_in(dir: &Path, only_pci: Option<&str>) -> Vec<String> {
    let mut reports = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return reports;
    };
    for ent in rd.flatten() {
        let path = ent.path();
        let is_journal = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("pending_restore_") && n.ends_with(".json"));
        if !is_journal {
            continue;
        }
        let Some(j) = std::fs::read(&path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<RestoreJournal>(&raw).ok())
        else {
            continue;
        };
        if only_pci.is_some_and(|p| normalize_pci_bus_id(p) != normalize_pci_bus_id(&j.pci_bus_id))
        {
            continue;
        }
        // A live owner (including this process) still holds its settings.
        if pid_alive(j.pid) {
            continue;
        }
        let steps = plan_replay(&j, false);
        let (lines, rm_voltage_ok) = run_replay(&j.pci_bus_id, &steps);
        if rm_voltage_ok {
            let _ = std::fs::remove_file(&path);
        } else {
            eprintln!(
                "[restore-state] WARN: keeping {} because voltage restore did not verify — reboot recommended",
                path.display()
            );
        }
        reports.push(format!(
            "[restore-state] pci={} ({} pid {} gone): {}",
            j.pci_bus_id,
            j.owner,
            j.pid,
            if lines.is_empty() {
                "nothing to restore".to_string()
            } else {
                lines.join("; ")
            }
        ));
    }
    reports
}

/// [`replay_stale_in`] on [`journal_dir`], logging each report.
pub fn replay_stale(only_pci: Option<&str>) -> usize {
    let Some(dir) = journal_dir() else {
        return 0;
    };
    let reports = replay_stale_in(&dir, only_pci);
    for r in &reports {
        eprintln!("{r}");
    }
    reports.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RestoreJournal {
        RestoreJournal {
            pid: std::process::id(),
            pci_bus_id: "00000000:01:00.0".into(),
            owner: "autotune".into(),
            orig_core_offset_mhz: Some(0),
            reset_gpu_clock: true,
            reset_mem_clock: false,
            gpu_lock_mhz: Some(2550),
            orig_power_limit_mw: Some(600_000),
            lact_profile: Some("FP8 Max".into()),
            ..Default::default()
        }
    }

    #[test]
    fn replay_is_ordered_and_skipped_while_the_owner_lives() {
        use MemSwitchOp::*;
        let j = sample();
        assert!(plan_replay(&j, true).is_empty());
        assert_eq!(
            plan_replay(&j, false),
            vec![
                ReplayStep::Clock(CoreOffset(0)),
                ReplayStep::Clock(SmRelease),
                ReplayStep::PowerLimitMw(600_000),
                ReplayStep::LactProfile("FP8 Max".into()),
            ]
        );
        assert!(RestoreJournal::default().is_empty());
        assert!(plan_replay(&RestoreJournal::default(), false).is_empty());
    }

    /// OQ-032: a memory lock is reset at offset 0 and under a cap, the original offset last.
    #[test]
    fn replay_resets_memory_at_offset_zero_under_a_cap() {
        use MemSwitchOp::*;
        let j = RestoreJournal {
            pid: u32::MAX,
            pci_bus_id: "00000000:01:00.0".into(),
            owner: "mine".into(),
            orig_core_offset_mhz: Some(150),
            reset_gpu_clock: true,
            reset_mem_clock: true,
            gpu_lock_mhz: Some(2310),
            orig_power_limit_mw: Some(600_000),
            lact_profile: None,
            ..Default::default()
        };
        assert_eq!(
            plan_replay(&j, false),
            vec![
                ReplayStep::Clock(CoreOffset(0)),
                ReplayStep::Clock(SmCap(2310)),
                ReplayStep::Clock(MemReset),
                ReplayStep::Clock(SmRelease),
                ReplayStep::Clock(CoreOffset(150)),
                ReplayStep::PowerLimitMw(600_000),
            ]
        );
        // A journal from before `gpu_lock_mhz` (field absent) still parses and replays.
        let old = r#"{"pid":1,"pci_bus_id":"00000000:01:00.0","owner":"mine","reset_gpu_clock":true,"reset_mem_clock":true}"#;
        let j: RestoreJournal = serde_json::from_str(old).unwrap();
        assert_eq!(
            plan_replay(&j, false),
            vec![ReplayStep::Clock(MemReset), ReplayStep::Clock(SmRelease)]
        );
    }

    #[test]
    fn atomic_write_is_0600_roundtrips_and_empty_removes() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = std::env::temp_dir().join(format!("fp8-journal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let j = sample();
        let path = write_in(&dir, &j).unwrap();
        assert_eq!(
            path.file_name().unwrap(),
            "pending_restore_00000000_01_00_0.json"
        );
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let back: RestoreJournal = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(back, j);
        // A live owner (this test process) is never replayed.
        assert!(replay_stale_in(&dir, None).is_empty());
        assert!(path.exists());
        write_in(
            &dir,
            &RestoreJournal {
                pci_bus_id: j.pci_bus_id.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!path.exists());
        // A dead owner with nothing to undo is cleaned up without touching NVML.
        let dead = RestoreJournal {
            pid: u32::MAX,
            pci_bus_id: "00000000:02:00.0".into(),
            owner: "mine".into(),
            ..Default::default()
        };
        let p2 = journal_path_in(&dir, &dead.pci_bus_id);
        std::fs::write(&p2, serde_json::to_vec(&dead).unwrap()).unwrap();
        let reports = replay_stale_in(&dir, None);
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert!(reports[0].contains("nothing to restore"));
        assert!(!p2.exists());
        assert!(!pid_alive(u32::MAX));
        assert!(pid_alive(std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_with_rm_voltage_zeros_offset_restores_rm_then_releases_clocks() {
        use MemSwitchOp::*;
        let j = RestoreJournal {
            pid: u32::MAX,
            pci_bus_id: "00000000:01:00.0".into(),
            owner: "bench".into(),
            orig_core_offset_mhz: Some(0),
            reset_gpu_clock: true,
            reset_mem_clock: true,
            gpu_lock_mhz: Some(2392),
            orig_power_limit_mw: Some(300_000),
            lact_profile: None,
            orig_volt_floor_off_uv: Some(0),
            orig_volt_cap_off_uv: Some(0),
            orig_curve_shift_uv: Some(0),
            rm_voltage_driver: Some("620.70.06".into()),
        };
        assert!(!j.is_empty());
        assert_eq!(
            plan_replay(&j, false),
            vec![
                ReplayStep::Clock(CoreOffset(0)),
                ReplayStep::RmVoltageRestore {
                    orig_floor_off_uv: 0,
                    orig_cap_off_uv: 0,
                    orig_curve_shift_uv: 0,
                    driver: "620.70.06".into(),
                },
                ReplayStep::Clock(SmCap(2392)),
                ReplayStep::Clock(MemReset),
                ReplayStep::Clock(SmRelease),
                ReplayStep::PowerLimitMw(300_000),
            ]
        );
        // Round-trip JSON including voltage fields.
        let json = serde_json::to_string(&j).unwrap();
        let back: RestoreJournal = serde_json::from_str(&json).unwrap();
        assert_eq!(back, j);
    }
}

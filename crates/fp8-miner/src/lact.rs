//! D12 external V/f curve guard (R3-09, R3-10 §4.3).
//!
//! LACT programs a per-point V/f curve through NvAPI. NVML cannot see it
//! (`nvmlDeviceGetClockOffsets` reads 0 under an active curve), and any NVML core-offset write,
//! even 0, replaces the curve with stock + offset (MEASURED +25 mV / +20..+30 W at FP8 Max).
//! This module reads LACT's state (daemon socket first, `/etc/lact/config.yaml` as fallback),
//! read-only, and reports whether an NVML core-offset write would clobber a curve. The parsers
//! are pure so every policy decision is unit-testable without lactd or a GPU.
//!
//! A curve is "active" when the active profile's `nvidia_gpu_vf_curve` has at least one entry
//! with `clockspeed_offset != 0` (LACT's Default profile stores 127 points, all zero).

use std::io::{BufRead as _, BufReader, Write as _};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use crate::nvml::normalize_pci_bus_id;

pub const LACT_SOCKET_PATH: &str = "/run/lactd.sock";
pub const LACT_CONFIG_PATH: &str = "/etc/lact/config.yaml";
/// Read/write timeout of one lactd request (never blocks a caller for long).
const LACT_SOCKET_TIMEOUT: Duration = Duration::from_millis(500);
/// `lact cli profile set` timeout when restoring a profile.
const LACT_CLI_TIMEOUT: Duration = Duration::from_secs(5);

/// LACT's view of one GPU in the active profile.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LactGpuState {
    pub curve_points: usize,
    /// Curve entries with `clockspeed_offset != 0`.
    pub nonzero_curve_points: usize,
    /// Maximum positive per-point `clockspeed_offset` (MHz) across `nvidia_gpu_vf_curve` (0 if none).
    /// R5b-06 (OQ-032): NVML reads 0 under a LACT curve, so direct-NVML `--power-save` memory
    /// switches must fail-closed when this exceeds [`SAFE_DIRECT_MEM_SWITCH_CURVE_OFFSET_MAX_MHZ`].
    pub max_curve_offset_mhz: i32,
    /// Any non-zero `mem_clock_offsets` entry (NVML `-lmc` on top of it trips the Blackwell
    /// firmware arbiter throttle, LACT #1128).
    pub mem_offset_active: bool,
}

/// Highest LACT per-point V/f curve offset (MHz) allowed beneath a direct-NVML `--power-save`
/// memory-clock switch without LACT profile hooks (R5b-06 / OQ-032 conservative ceiling).
pub const SAFE_DIRECT_MEM_SWITCH_CURVE_OFFSET_MAX_MHZ: i32 = 420;

/// Where the external state was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalVfSource {
    LactSocket,
    LactConfig,
}

/// Whether an external per-point V/f curve is programmed on a GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum CurveState {
    #[default]
    None,
    Active {
        nonzero_points: usize,
    },
    /// LACT is present but its state could not be read: fail closed.
    Unknown {
        reason: String,
    },
}

/// External (LACT) V/f state of one GPU, keyed by canonical PCI Bus ID by the caller.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalVfState {
    pub curve: CurveState,
    /// Maximum positive per-point `clockspeed_offset` (MHz) in LACT's active curve (0 if none).
    pub max_curve_offset_mhz: i32,
    pub mem_offset_active: bool,
    /// LACT `current_profile` (`None` = LACT's base/Default settings or unknown).
    pub profile: Option<String>,
    /// LACT `auto_switch_profiles: true` (lactd may swap profiles on its own).
    pub auto_switch: bool,
    pub source: Option<ExternalVfSource>,
}

impl ExternalVfState {
    /// An NVML core-offset write would replace an external curve (or the state is unknown).
    pub fn blocks_core_offset_writes(&self) -> bool {
        !matches!(self.curve, CurveState::None)
    }

    /// One-line description for logs.
    pub fn describe(&self) -> String {
        let profile = self
            .profile
            .as_deref()
            .map_or_else(String::new, |p| format!(" (profile \"{p}\")"));
        let mem = if self.mem_offset_active {
            ", LACT memory offset active"
        } else {
            ""
        };
        match &self.curve {
            CurveState::None if self.mem_offset_active => {
                format!("no external V/f curve{profile}{mem}")
            }
            CurveState::None => "no external V/f curve".into(),
            CurveState::Active { nonzero_points } => {
                format!("LACT V/f curve active{profile}: {nonzero_points} non-zero points{mem}")
            }
            CurveState::Unknown { reason } => format!("LACT state unknown ({reason}){mem}"),
        }
    }
}

/// Whether a NVML core-offset write may proceed on a GPU with this external state. `Err` holds
/// the refusal message. An offset write is allowed when no external curve is active, or when
/// the user passed `--override-external-vf` (the curve is then replaced and LACT's profile is
/// re-applied on exit).
pub fn check_core_offset_write(
    state: &ExternalVfState,
    override_external_vf: bool,
    offset_mhz: i32,
) -> Result<(), String> {
    if !state.blocks_core_offset_writes() || override_external_vf {
        return Ok(());
    }
    Err(format!(
        "refusing NVML core offset {offset_mhz:+} MHz: {} and any NVML offset write (even 0) replaces it with stock + offset (+20..+30 W measured); pass --override-external-vf to let fp8-miner own the offset (LACT's profile is re-applied on exit)",
        state.describe()
    ))
}

/// Whether a NVML memory clock lock may proceed: refused while a LACT memory offset is active
/// (firmware arbiter throttle, LACT #1128) unless overridden.
pub fn check_mem_lock_write(
    state: &ExternalVfState,
    override_external_vf: bool,
    mhz: u32,
) -> Result<(), String> {
    if !state.mem_offset_active || override_external_vf {
        return Ok(());
    }
    Err(format!(
        "refusing NVML memory clock lock {mhz} MHz: a LACT memory clock offset is active and mixing the two trips the Blackwell arbiter throttle (LACT #1128); use the power_save_on_cmd / power_save_off_cmd LACT hooks instead"
    ))
}

/// Whether a direct-NVML `--power-save` memory-clock switch may proceed under this LACT state
/// (R5b-06 / OQ-032). Because NVML reads core offset 0 while a LACT per-point V/f curve is live,
/// a direct-NVML `-lmc`/`-rmc` cannot zero LACT's hidden V/f curve unless overridden. Fail closed
/// when LACT's state is unknown or its curve has any point above
/// [`SAFE_DIRECT_MEM_SWITCH_CURVE_OFFSET_MAX_MHZ`] (+420 MHz) without `--override-external-vf`.
pub fn check_direct_power_save_mem_switch(
    state: &ExternalVfState,
    override_external_vf: bool,
) -> Result<(), String> {
    check_mem_lock_write(state, override_external_vf, 810)?;
    if override_external_vf {
        return Ok(());
    }
    match &state.curve {
        CurveState::None => Ok(()),
        CurveState::Unknown { reason } => Err(format!(
            "refusing direct-NVML --power-save memory switch: LACT state is unknown ({reason}) and could hide a high V/f offset (OQ-032); use power_save_on_cmd / power_save_off_cmd LACT hooks or --override-external-vf"
        )),
        CurveState::Active { .. }
            if state.max_curve_offset_mhz > SAFE_DIRECT_MEM_SWITCH_CURVE_OFFSET_MAX_MHZ =>
        {
            Err(format!(
                "refusing direct-NVML --power-save memory switch: {} has max per-point offset +{} MHz > +{} MHz ceiling (OQ-032: NVML reads 0 under a LACT curve and cannot lower it before -lmc/-rmc); use power_save_on_cmd / power_save_off_cmd LACT hooks or --override-external-vf",
                state.describe(),
                state.max_curve_offset_mhz,
                SAFE_DIRECT_MEM_SWITCH_CURVE_OFFSET_MAX_MHZ
            ))
        }
        CurveState::Active { .. } => Ok(()),
    }
}

// ---- lactd socket (newline-delimited JSON) ----

fn gpu_state_from_json(data: &serde_json::Value) -> LactGpuState {
    let mut st = LactGpuState::default();
    if let Some(curve) = data.get("nvidia_gpu_vf_curve").and_then(|v| v.as_object()) {
        st.curve_points = curve.len();
        for p in curve.values() {
            let off = p
                .get("clockspeed_offset")
                .and_then(|o| o.as_i64())
                .unwrap_or(0);
            if off != 0 {
                st.nonzero_curve_points += 1;
            }
            if off > 0 {
                st.max_curve_offset_mhz = st
                    .max_curve_offset_mhz
                    .max(off.clamp(0, i32::MAX as i64) as i32);
            }
        }
    }
    if let Some(mem) = data.get("mem_clock_offsets").and_then(|v| v.as_object()) {
        st.mem_offset_active = mem.values().any(|v| v.as_i64().unwrap_or(0) != 0);
    }
    st
}

/// Parses a `get_gpu_config` reply (`{"status":"ok","data":{...}}`).
pub fn parse_lact_gpu_config_json(reply: &str) -> Result<LactGpuState, String> {
    let v: serde_json::Value =
        serde_json::from_str(reply.trim()).map_err(|e| format!("invalid lactd JSON: {e}"))?;
    if v.get("status").and_then(|s| s.as_str()) != Some("ok") {
        return Err(format!("lactd error reply: {}", reply.trim()));
    }
    let data = v.get("data").ok_or("lactd reply has no data")?;
    Ok(gpu_state_from_json(data))
}

/// LACT device id (`VENDOR:DEV-SUBV:SUBD-0000:01:00.0`) whose PCI part is `canonical_pci`.
pub fn lact_id_matches_pci(lact_id: &str, canonical_pci: &str) -> bool {
    lact_id
        .rsplit('-')
        .next()
        .is_some_and(|pci| normalize_pci_bus_id(pci) == normalize_pci_bus_id(canonical_pci))
}

/// The LACT device id for `canonical_pci` in a `list_devices` reply.
pub fn parse_lact_device_id_for_pci(reply: &str, canonical_pci: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(reply.trim()).ok()?;
    v.get("data")?
        .as_array()?
        .iter()
        .filter_map(|d| d.get("id").and_then(|i| i.as_str()))
        .find(|id| lact_id_matches_pci(id, canonical_pci))
        .map(str::to_string)
}

fn lact_request(socket: &Path, request: &serde_json::Value) -> Result<String, std::io::Error> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(LACT_SOCKET_TIMEOUT))?;
    stream.set_write_timeout(Some(LACT_SOCKET_TIMEOUT))?;
    stream.write_all(format!("{request}\n").as_bytes())?;
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line)?;
    Ok(line)
}

/// Socket result: `Ok(None)` = lactd has no such GPU.
type SocketQuery = Result<Option<LactGpuState>, String>;

/// Live state of one GPU from lactd at `socket` (read-only requests only).
pub fn query_lact_socket(socket: &Path, canonical_pci: &str) -> SocketQuery {
    let list = lact_request(socket, &serde_json::json!({"command": "list_devices"}))
        .map_err(|e| format!("lactd list_devices: {e}"))?;
    let Some(id) = parse_lact_device_id_for_pci(&list, canonical_pci) else {
        return Ok(None);
    };
    let cfg = lact_request(
        socket,
        &serde_json::json!({"command": "get_gpu_config", "args": {"id": id}}),
    )
    .map_err(|e| format!("lactd get_gpu_config: {e}"))?;
    parse_lact_gpu_config_json(&cfg).map(Some)
}

// ---- /etc/lact/config.yaml (indentation subset of YAML LACT writes) ----

#[derive(Debug, Clone, PartialEq)]
enum YNode {
    Scalar(String),
    Map(Vec<(String, YNode)>),
}

impl YNode {
    fn get(&self, key: &str) -> Option<&YNode> {
        match self {
            YNode::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            YNode::Scalar(_) => None,
        }
    }
    fn scalar(&self) -> Option<&str> {
        match self {
            YNode::Scalar(s) => Some(s),
            YNode::Map(_) => None,
        }
    }
    fn entries(&self) -> &[(String, YNode)] {
        match self {
            YNode::Map(m) => m,
            YNode::Scalar(_) => &[],
        }
    }
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

/// Parser stack frame: (indent, key, entries).
type YFrame = (i64, String, Vec<(String, YNode)>);

/// Parses the block-mapping subset of YAML that LACT writes (`key:` opens a map, `key: value`
/// is a scalar; keys may contain `:` but not `: `). List items and comments are skipped.
fn parse_yaml_subset(text: &str) -> Result<YNode, String> {
    // Stack of (indent, key, entries); the root has indent -1.
    let mut stack: Vec<YFrame> = vec![(-1, String::new(), Vec::new())];
    fn close(stack: &mut Vec<YFrame>) {
        let (_, key, entries) = stack.pop().expect("non-root frame");
        stack
            .last_mut()
            .expect("root frame")
            .2
            .push((key, YNode::Map(entries)));
    }
    for (lineno, raw) in text.lines().enumerate() {
        let body = raw.trim_end();
        let trimmed = body.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('-') {
            continue;
        }
        if body.starts_with('\t') {
            return Err(format!("tab indentation at line {}", lineno + 1));
        }
        let indent = (body.len() - trimmed.len()) as i64;
        while stack.len() > 1 && stack.last().is_some_and(|f| f.0 >= indent) {
            close(&mut stack);
        }
        if let Some(key) = trimmed.strip_suffix(':').filter(|k| !k.contains(": ")) {
            stack.push((indent, unquote(key), Vec::new()));
        } else if let Some((k, v)) = trimmed.split_once(": ") {
            stack
                .last_mut()
                .expect("root frame")
                .2
                .push((unquote(k), YNode::Scalar(unquote(v))));
        } else {
            return Err(format!("unparsed line {}", lineno + 1));
        }
    }
    while stack.len() > 1 {
        close(&mut stack);
    }
    Ok(YNode::Map(stack.pop().expect("root").2))
}

fn gpu_state_from_yaml(gpu: &YNode) -> LactGpuState {
    let mut st = LactGpuState::default();
    if let Some(curve) = gpu.get("nvidia_gpu_vf_curve") {
        st.curve_points = curve.entries().len();
        for (_, p) in curve.entries() {
            let off = p
                .get("clockspeed_offset")
                .and_then(YNode::scalar)
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(0);
            if off != 0 {
                st.nonzero_curve_points += 1;
            }
            if off > 0 {
                st.max_curve_offset_mhz = st
                    .max_curve_offset_mhz
                    .max(off.clamp(0, i32::MAX as i64) as i32);
            }
        }
    }
    if let Some(mem) = gpu.get("mem_clock_offsets") {
        st.mem_offset_active = mem
            .entries()
            .iter()
            .any(|(_, v)| v.scalar().and_then(|s| s.parse::<i64>().ok()).unwrap_or(0) != 0);
    }
    st
}

/// What `/etc/lact/config.yaml` says about one GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LactConfigView {
    pub current_profile: Option<String>,
    pub auto_switch: bool,
    /// State of the GPU in the active profile (`None` = GPU not configured in LACT).
    pub gpu: Option<LactGpuState>,
}

/// Parses LACT's config for `canonical_pci`: the active profile's GPU block
/// (`profiles.<current_profile>.gpus.<id>`), or the base `gpus.<id>` without a profile.
pub fn parse_lact_config_yaml(text: &str, canonical_pci: &str) -> Result<LactConfigView, String> {
    let root = parse_yaml_subset(text)?;
    let current_profile = root
        .get("current_profile")
        .and_then(YNode::scalar)
        .map(str::to_string)
        .filter(|p| !p.is_empty() && p != "null" && p != "~");
    let auto_switch = root
        .get("auto_switch_profiles")
        .and_then(YNode::scalar)
        .is_some_and(|v| v == "true");
    let gpus = match &current_profile {
        Some(p) => root
            .get("profiles")
            .and_then(|ps| ps.get(p))
            .ok_or_else(|| format!("current_profile \"{p}\" not found under profiles"))?
            .get("gpus"),
        None => root.get("gpus"),
    };
    let gpu = gpus.and_then(|g| {
        g.entries()
            .iter()
            .find(|(id, _)| lact_id_matches_pci(id, canonical_pci))
            .map(|(_, node)| gpu_state_from_yaml(node))
    });
    Ok(LactConfigView {
        current_profile,
        auto_switch,
        gpu,
    })
}

/// Combines the socket and config readings (pure decision, fail closed):
/// socket state wins for the curve; the config supplies the profile name and auto-switch; a
/// LACT that is present but unreadable is `Unknown` (blocks offset writes).
pub fn combine_external_vf(
    socket_present: bool,
    socket: Option<SocketQuery>,
    config: Option<Result<LactConfigView, String>>,
) -> ExternalVfState {
    let (profile, auto_switch, cfg_gpu, cfg_err) = match config {
        Some(Ok(v)) => (v.current_profile, v.auto_switch, v.gpu, None),
        Some(Err(e)) => (None, false, None, Some(e)),
        None => (None, false, None, None),
    };
    let from = |st: LactGpuState, source| ExternalVfState {
        curve: if st.nonzero_curve_points > 0 {
            CurveState::Active {
                nonzero_points: st.nonzero_curve_points,
            }
        } else {
            CurveState::None
        },
        max_curve_offset_mhz: st.max_curve_offset_mhz,
        mem_offset_active: st.mem_offset_active,
        profile: profile.clone(),
        auto_switch,
        source: Some(source),
    };
    match socket {
        Some(Ok(Some(st))) => return from(st, ExternalVfSource::LactSocket),
        // lactd answered and does not manage this GPU.
        Some(Ok(None)) if cfg_gpu.is_none() => return ExternalVfState::default(),
        _ => {}
    }
    if let Some(st) = cfg_gpu {
        return from(st, ExternalVfSource::LactConfig);
    }
    let socket_err = match socket {
        Some(Err(e)) => Some(e),
        _ => None,
    };
    if socket_present || cfg_err.is_some() {
        let reason = [socket_err, cfg_err]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("; ");
        return ExternalVfState {
            curve: CurveState::Unknown {
                reason: if reason.is_empty() {
                    "lactd is running but this GPU's state could not be read".into()
                } else {
                    reason
                },
            },
            ..Default::default()
        };
    }
    ExternalVfState::default()
}

/// Reads LACT's live state for one GPU (socket, then config; read-only, at most ~1 s).
pub fn detect_external_vf(canonical_pci: &str) -> ExternalVfState {
    let socket_path = Path::new(LACT_SOCKET_PATH);
    let socket_present = socket_path.exists();
    let socket = socket_present.then(|| query_lact_socket(socket_path, canonical_pci));
    let config = match std::fs::read_to_string(LACT_CONFIG_PATH) {
        Ok(text) => Some(parse_lact_config_yaml(&text, canonical_pci)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => Some(Err(format!("{LACT_CONFIG_PATH}: {e}"))),
    };
    combine_external_vf(socket_present, socket, config)
}

/// Re-applies a LACT profile (`lact cli profile set <name>`, no shell, 5 s timeout), used after
/// `--override-external-vf` replaced the curve with an NVML offset.
pub fn restore_lact_profile(profile: &str) -> Result<(), String> {
    let argv = ["lact", "cli", "profile", "set", profile].map(String::from);
    crate::power_save::run_hook(&argv, &[], LACT_CLI_TIMEOUT).map_err(|f| f.detail)
}

/// True when a power-save hook argv runs LACT (single writer: the miner then never locks the
/// memory clock itself).
pub fn hook_runs_lact(argv: &[String]) -> bool {
    argv.first()
        .and_then(|p| Path::new(p).file_name())
        .is_some_and(|n| n == "lact")
}

#[cfg(test)]
mod tests {
    use super::*;

    const PCI: &str = "00000000:01:00.0";
    const LACT_ID: &str = "10DE:2B85-1462:5300-0000:01:00.0";

    fn curve_yaml(indent: &str, offsets: &[i32]) -> String {
        let mut s = format!("{indent}nvidia_gpu_vf_curve:\n");
        for (i, o) in offsets.iter().enumerate() {
            s.push_str(&format!(
                "{indent}  {i}:\n{indent}    clockspeed_offset: {o}\n{indent}    voltage: {}\n",
                450 + i * 5
            ));
        }
        s
    }

    fn lact_config(current: Option<&str>, max_offsets: &[i32], mem_offset: i32) -> String {
        let mut s = String::from("version: 7\ndaemon:\n  log_level: info\ngpus:\n");
        s.push_str(&format!("  {LACT_ID}:\n    power_cap: 600.0\n"));
        s.push_str(&curve_yaml("    ", &[0; 127]));
        s.push_str("profiles:\n  UV | OC:\n    gpus:\n");
        s.push_str(&format!("      {LACT_ID}:\n        power_cap: 525.0\n"));
        s.push_str(&format!(
            "        mem_clock_offsets:\n          0: {mem_offset}\n"
        ));
        s.push_str(&curve_yaml("        ", &[0, 0, 60, 135]));
        s.push_str("  FP8 Max:\n    gpus:\n");
        s.push_str(&format!("      {LACT_ID}:\n        fan_control_settings:\n          curve:\n            40: 0.3\n"));
        s.push_str(&curve_yaml("        ", max_offsets));
        if let Some(c) = current {
            s.push_str(&format!("current_profile: {c}\n"));
        }
        s.push_str("auto_switch_profiles: false\n");
        s
    }

    #[test]
    fn default_profile_with_127_zero_points_is_not_a_curve() {
        let view = parse_lact_config_yaml(&lact_config(None, &[330; 91], 0), PCI).unwrap();
        assert_eq!(view.current_profile, None);
        let gpu = view.gpu.unwrap();
        assert_eq!((gpu.curve_points, gpu.nonzero_curve_points), (127, 0));
        let st = combine_external_vf(
            false,
            None,
            Some(parse_lact_config_yaml(
                &lact_config(None, &[330; 91], 0),
                PCI,
            )),
        );
        assert!(!st.blocks_core_offset_writes());
    }

    #[test]
    fn active_profile_curve_and_mem_offset_are_detected() {
        let mut max = vec![0; 36];
        max.extend([330; 91]);
        let view = parse_lact_config_yaml(&lact_config(Some("FP8 Max"), &max, 0), PCI).unwrap();
        assert_eq!(view.current_profile.as_deref(), Some("FP8 Max"));
        assert_eq!(view.gpu.as_ref().unwrap().nonzero_curve_points, 91);
        assert!(!view.gpu.as_ref().unwrap().mem_offset_active);
        let uv = parse_lact_config_yaml(&lact_config(Some("UV | OC"), &max, 6000), PCI).unwrap();
        let st = combine_external_vf(false, None, Some(Ok(uv)));
        assert_eq!(st.curve, CurveState::Active { nonzero_points: 2 });
        assert!(st.mem_offset_active);
        assert_eq!(st.profile.as_deref(), Some("UV | OC"));
        assert_eq!(st.source, Some(ExternalVfSource::LactConfig));
        // A GPU on another PCI slot is not configured in LACT.
        let other =
            parse_lact_config_yaml(&lact_config(Some("FP8 Max"), &max, 0), "00000000:02:00.0")
                .unwrap();
        assert_eq!(other.gpu, None);
    }

    #[test]
    fn missing_profile_or_garbage_is_unknown_and_fails_closed() {
        let bad = parse_lact_config_yaml(&lact_config(Some("Nope"), &[1], 0), PCI);
        assert!(bad.is_err());
        let st = combine_external_vf(false, None, Some(bad));
        assert!(matches!(st.curve, CurveState::Unknown { .. }));
        assert!(st.blocks_core_offset_writes());
        // lactd running but unreadable (EACCES) and no config -> Unknown.
        let st = combine_external_vf(true, Some(Err("permission denied".into())), None);
        assert!(st.blocks_core_offset_writes());
        // No LACT at all -> None.
        assert_eq!(
            combine_external_vf(false, None, None),
            ExternalVfState::default()
        );
    }

    #[test]
    fn socket_reply_wins_over_config_and_device_ids_match_by_pci() {
        let list = format!(r#"{{"status":"ok","data":[{{"id":"{LACT_ID}","name":"RTX 5090"}}]}}"#);
        assert_eq!(
            parse_lact_device_id_for_pci(&list, PCI).as_deref(),
            Some(LACT_ID)
        );
        assert_eq!(
            parse_lact_device_id_for_pci(&list, "0000:01:00.0").as_deref(),
            Some(LACT_ID)
        );
        assert_eq!(
            parse_lact_device_id_for_pci(&list, "00000000:02:00.0"),
            None
        );
        let reply = r#"{"status":"ok","data":{"power_cap":600.0,"mem_clock_offsets":{"0":0},"nvidia_gpu_vf_curve":{"0":{"clockspeed_offset":0,"voltage":450},"1":{"clockspeed_offset":997,"voltage":460}}}}"#;
        let st = parse_lact_gpu_config_json(reply).unwrap();
        assert_eq!(
            (
                st.curve_points,
                st.nonzero_curve_points,
                st.mem_offset_active
            ),
            (2, 1, false)
        );
        // Config says Default (no curve) but the socket reports the live curve.
        let cfg = parse_lact_config_yaml(&lact_config(None, &[0], 0), PCI);
        let live = combine_external_vf(true, Some(Ok(Some(st))), Some(cfg));
        assert_eq!(live.curve, CurveState::Active { nonzero_points: 1 });
        assert_eq!(live.source, Some(ExternalVfSource::LactSocket));
        assert!(parse_lact_gpu_config_json(r#"{"status":"error","data":{}}"#).is_err());
    }

    #[test]
    fn socket_client_round_trip_and_timeout() {
        use std::os::unix::net::UnixListener;
        let dir = std::env::temp_dir().join(format!("fp8-lact-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let sock = dir.join("lactd.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let server = std::thread::spawn(move || {
            for reply in [
                format!(r#"{{"status":"ok","data":[{{"id":"{LACT_ID}"}}]}}"#),
                r#"{"status":"ok","data":{"nvidia_gpu_vf_curve":{"0":{"clockspeed_offset":330}},"mem_clock_offsets":{"0":1000}}}"#.to_string(),
            ] {
                let (mut s, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(s.try_clone().unwrap()).read_line(&mut line).unwrap();
                assert!(line.contains("command"));
                s.write_all(format!("{reply}\n").as_bytes()).unwrap();
            }
            // Third connection: never answer (hung lactd).
            let (_s, _) = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(900));
        });
        let st = query_lact_socket(&sock, PCI).unwrap().unwrap();
        assert_eq!(st.nonzero_curve_points, 1);
        assert!(st.mem_offset_active);
        let t0 = std::time::Instant::now();
        assert!(query_lact_socket(&sock, PCI).is_err());
        assert!(
            t0.elapsed() < Duration::from_millis(800),
            "socket timeout must bound the call"
        );
        server.join().unwrap();
        let _ = std::fs::remove_file(&sock);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Manual read-only check on a LACT host: `cargo test -- --ignored host_lact_config`.
    #[test]
    #[ignore]
    fn host_lact_config_parses() {
        let text = std::fs::read_to_string(LACT_CONFIG_PATH).unwrap();
        let view = parse_lact_config_yaml(&text, PCI).unwrap();
        eprintln!("config: {view:?}");
        eprintln!("live: {:?}", detect_external_vf(PCI));
    }

    #[test]
    fn write_checks_refuse_on_curve_or_mem_offset_unless_overridden() {
        let curve = ExternalVfState {
            curve: CurveState::Active { nonzero_points: 91 },
            mem_offset_active: true,
            profile: Some("FP8 Max".into()),
            ..Default::default()
        };
        let err = check_core_offset_write(&curve, false, 0).unwrap_err();
        assert!(
            err.contains("--override-external-vf") && err.contains("FP8 Max"),
            "{err}"
        );
        assert!(check_core_offset_write(&curve, true, 530).is_ok());
        assert!(check_core_offset_write(&ExternalVfState::default(), false, 530).is_ok());
        assert!(check_mem_lock_write(&curve, false, 7001).is_err());
        assert!(check_mem_lock_write(&curve, true, 7001).is_ok());
        assert!(check_mem_lock_write(&ExternalVfState::default(), false, 7001).is_ok());
        assert!(hook_runs_lact(&["/usr/bin/lact".into(), "cli".into()]));
        assert!(!hook_runs_lact(&["nvidia-smi".into()]));
    }

    #[test]
    fn direct_power_save_mem_switch_checks_curve_offset_and_unknown_fail_closed() {
        let low_curve = ExternalVfState {
            curve: CurveState::Active { nonzero_points: 10 },
            max_curve_offset_mhz: 300,
            profile: Some("Gentle".into()),
            ..Default::default()
        };
        assert!(check_direct_power_save_mem_switch(&low_curve, false).is_ok());

        let high_curve = ExternalVfState {
            curve: CurveState::Active { nonzero_points: 91 },
            max_curve_offset_mhz: 1000,
            profile: Some("FP8 Max".into()),
            ..Default::default()
        };
        let err = check_direct_power_save_mem_switch(&high_curve, false).unwrap_err();
        assert!(err.contains("OQ-032") && err.contains("1000"), "{err}");
        assert!(check_direct_power_save_mem_switch(&high_curve, true).is_ok());

        let unknown = ExternalVfState {
            curve: CurveState::Unknown {
                reason: "lactd socket missing".into(),
            },
            ..Default::default()
        };
        let err = check_direct_power_save_mem_switch(&unknown, false).unwrap_err();
        assert!(err.contains("OQ-032") && err.contains("unknown"), "{err}");
        assert!(check_direct_power_save_mem_switch(&unknown, true).is_ok());

        let parsed =
            parse_lact_config_yaml(&lact_config(Some("FP8 Max"), &[450, 1000], 0), PCI).unwrap();
        assert_eq!(parsed.gpu.unwrap().max_curve_offset_mhz, 1000);
    }
}

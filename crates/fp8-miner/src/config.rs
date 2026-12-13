//! Unified `fp8-miner.toml` configuration, preset resolution, wallet/worker parsing,
//! endpoint auto-detection, and per-GPU CSV override mapping.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use fp8_net_stratum::ProofEncoding;
use fp8_protocol::sku::{ALLOWED_PROFILE_NAMES, SkuProfile};
use serde::{Deserialize, Serialize};

use crate::nvml::normalize_pci_bus_id;
use crate::watchdog::AutoYieldMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MinerPreset {
    Auto,
    Desktop,
    Balanced,
    Max,
    Efficiency,
}

impl Default for MinerPreset {
    fn default() -> Self {
        Self::Auto
    }
}

impl MinerPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Desktop => "desktop",
            Self::Balanced => "balanced",
            Self::Max => "max",
            Self::Efficiency => "efficiency",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(Self::Auto),
            "desktop" => Ok(Self::Desktop),
            "balanced" => Ok(Self::Balanced),
            "max" => Ok(Self::Max),
            "efficiency" => Ok(Self::Efficiency),
            other => bail!(
                "unsupported preset '{other}' (expected auto, desktop, balanced, max, or efficiency)"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedPresetDefaults {
    pub effective_preset: MinerPreset,
    pub gpu_share: u32,
    pub yield_ms: u64,
    pub auto_yield: AutoYieldMode,
    pub efficiency_geometry: bool,
}

/// Resolves preset defaults, auto-selecting `balanced` when GPU 0 has an active display
/// and `max` on headless compute rigs.
pub fn resolve_preset_defaults(
    requested: MinerPreset,
    gpu0_display_active: Option<bool>,
) -> ResolvedPresetDefaults {
    let effective = match requested {
        MinerPreset::Auto => match gpu0_display_active {
            Some(false) => MinerPreset::Max,
            // Fail safe toward desktop-friendly balanced when display is active or unknown.
            Some(true) | None => MinerPreset::Balanced,
        },
        other => other,
    };

    match effective {
        MinerPreset::Desktop => ResolvedPresetDefaults {
            effective_preset: effective,
            gpu_share: 75,
            yield_ms: 2,
            auto_yield: AutoYieldMode::Throttle,
            efficiency_geometry: true,
        },
        MinerPreset::Balanced | MinerPreset::Auto => ResolvedPresetDefaults {
            effective_preset: MinerPreset::Balanced,
            gpu_share: 100,
            yield_ms: 1,
            auto_yield: AutoYieldMode::Off,
            efficiency_geometry: false,
        },
        MinerPreset::Max => ResolvedPresetDefaults {
            effective_preset: effective,
            gpu_share: 100,
            yield_ms: 0,
            auto_yield: AutoYieldMode::Off,
            efficiency_geometry: false,
        },
        MinerPreset::Efficiency => ResolvedPresetDefaults {
            effective_preset: effective,
            gpu_share: 100,
            yield_ms: 0,
            auto_yield: AutoYieldMode::Off,
            efficiency_geometry: true,
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedEndpointKind {
    Gateway,
    Stratum,
}

/// Infers whether user-provided endpoints target `pearl-gateway` (`unix://`, `tcp://`)
/// or a Stratum v4 pool (`stratum+ssl://`, `stratum+tls://`, `stratum+tcp://`, `ssl://`, `host:port`).
pub fn detect_endpoint_kind(endpoints: &[String]) -> Result<DetectedEndpointKind> {
    ensure!(!endpoints.is_empty(), "endpoint list cannot be empty");
    let first = endpoints[0].trim();
    let lower = first.to_ascii_lowercase();
    if lower.starts_with("unix://") || lower.starts_with("tcp://") {
        Ok(DetectedEndpointKind::Gateway)
    } else {
        Ok(DetectedEndpointKind::Stratum)
    }
}

/// Splits `WALLET.WORKER` or `WALLET/WORKER` when no explicit `--worker` was provided.
pub fn parse_wallet_and_worker(
    raw_wallet: &str,
    explicit_worker: Option<&str>,
) -> Result<(String, String)> {
    let trimmed = raw_wallet.trim();
    ensure!(!trimmed.is_empty(), "wallet address cannot be empty");

    if let Some(w) = explicit_worker.map(str::trim).filter(|s| !s.is_empty()) {
        // Still strip trailing .worker / /worker from wallet if user passed both.
        let wallet_only = trimmed
            .split_once('.')
            .or_else(|| trimmed.split_once('/'))
            .map(|(head, _)| head.trim())
            .unwrap_or(trimmed);
        ensure!(!wallet_only.is_empty(), "wallet address cannot be empty");
        return Ok((wallet_only.to_string(), w.to_string()));
    }

    if let Some((head, tail)) = trimmed.split_once('.').or_else(|| trimmed.split_once('/')) {
        let w_addr = head.trim();
        let w_name = tail.trim();
        ensure!(
            !w_addr.is_empty(),
            "wallet address before separator cannot be empty"
        );
        let worker = if w_name.is_empty() {
            "fp8-rig".to_string()
        } else {
            w_name.to_string()
        };
        return Ok((w_addr.to_string(), worker));
    }

    Ok((trimmed.to_string(), "fp8-rig".to_string()))
}

/// Expands a per-GPU CSV override vector (empty -> default, length 1 -> broadcast to all GPUs,
/// length N -> exact positional mapping across `devices`).
pub fn expand_per_gpu_csv<T: Copy>(
    flag_name: &str,
    values: &[T],
    gpu_count: usize,
    default_val: T,
) -> Result<Vec<T>> {
    if values.is_empty() {
        return Ok(vec![default_val; gpu_count]);
    }
    if values.len() == 1 {
        return Ok(vec![values[0]; gpu_count]);
    }
    ensure!(
        values.len() == gpu_count,
        "{flag_name} has {} entries, expected 1 or {gpu_count} (matching selected GPUs)",
        values.len()
    );
    Ok(values.to_vec())
}

/// Expands an optional per-GPU CSV override vector (empty -> `None` for all GPUs,
/// length 1 -> `Some(v[0])` for all GPUs, length N -> `Some(v[i])`, with `0` treated as unset).
pub fn expand_optional_per_gpu_u32(
    flag_name: &str,
    values: &[u32],
    gpu_count: usize,
) -> Result<Vec<Option<u32>>> {
    if values.is_empty() {
        return Ok(vec![None; gpu_count]);
    }
    if values.len() == 1 {
        let v = (values[0] > 0).then_some(values[0]);
        return Ok(vec![v; gpu_count]);
    }
    ensure!(
        values.len() == gpu_count,
        "{flag_name} has {} entries, expected 1 or {gpu_count} (matching selected GPUs)",
        values.len()
    );
    Ok(values.iter().map(|&x| (x > 0).then_some(x)).collect())
}

/// Expands an optional per-GPU CSV override vector for signed MHz offsets (empty -> `None` for all
/// GPUs, length 1 -> `Some(v[0])` for all GPUs, length N -> `Some(v[i])`).
pub fn expand_optional_per_gpu_i32(
    flag_name: &str,
    values: &[i32],
    gpu_count: usize,
) -> Result<Vec<Option<i32>>> {
    if values.is_empty() {
        return Ok(vec![None; gpu_count]);
    }
    if values.len() == 1 {
        return Ok(vec![Some(values[0]); gpu_count]);
    }
    ensure!(
        values.len() == gpu_count,
        "{flag_name} has {} entries, expected 1 or {gpu_count} (matching selected GPUs)",
        values.len()
    );
    Ok(values.iter().copied().map(Some).collect())
}

// ---- Tune policy: "No autotune = no limits. Autotune = our set scope and limits." ----
//
// Without autotune (the default) `mine` applies exactly the clocks, offsets, memory locks and
// power limit the user configured. Autotune (`fp8-miner autotune`, or `mine` with
// `[miner].autotune = true` / `--autotune`) works inside the limits below.

/// Base autotune core V/f offset cap (MHz): every autotune path without a widened
/// qualification, and every operating point without an SM clock cap, stays at or below it.
pub const AUTOTUNE_MAX_CORE_OFFSET_MHZ: i32 = 210;
/// Widened, SDC-gated autotune caps (R3-10, 2026-11-28; raised 2026-11-30 to +800 in every band,
/// 200 MHz below the +1000 that soaked bit-exact at Max / Balanced / Efficiency on the RTX 5090,
/// internal test notes sections E-G: "good, but stable, no pushing the limits"),
/// by SM clock cap band. They apply
/// only with an explicit SM clock cap (`-lgc`) at or below [`AUTOTUNE_WIDENED_MAX_CLOCK_CAP_MHZ`]:
/// idle and job-switch boost reaches 3,000+ MHz, so a widened offset never runs uncapped.
pub const AUTOTUNE_WIDENED_CAP_EFFICIENCY_MHZ: i32 = 800;
pub const AUTOTUNE_WIDENED_CAP_BALANCED_MHZ: i32 = 800;
pub const AUTOTUNE_WIDENED_CAP_MAX_MHZ: i32 = 800;
/// Highest SM clock cap (MHz) the widened band runs under (Efficiency <= 1,800, Balanced
/// 1,801..=2,100, Max 2,101..=2,550).
pub const AUTOTUNE_WIDENED_MAX_CLOCK_CAP_MHZ: u32 = 2550;
/// Autotune's memory-lock floor in general: P5 (810 MHz) without a full SM lock cuts GB202's
/// L2/XBAR clock by ~60 % (OQ-027), and a shape that streams B from VRAM loses 10-15 % at 810
/// even under a full lock (internal test notes F1).
pub const AUTOTUNE_MIN_MEM_LOCK_MHZ: u32 = 2500;
/// Autotune's floor for an L2-resident (Tier-S) shape under a full SM lock (min = max): there
/// 810 MHz costs no TH/s and gains TH/W (M3, 2026-12-01: Balanced +2.7-2.9 %, Efficiency +0.7 %,
/// Max +1.4 % TH/W, all VERIFIED, internal test notes F1/F3).
/// P8 (405 MHz) stays out of scope everywhere.
pub const AUTOTUNE_MIN_MEM_LOCK_L2_RESIDENT_MHZ: u32 = 810;

/// The lowest memory lock autotune applies: [`AUTOTUNE_MIN_MEM_LOCK_L2_RESIDENT_MHZ`] when the
/// SM clock is fully locked and the mining shape is L2-resident (Tier-S), else
/// [`AUTOTUNE_MIN_MEM_LOCK_MHZ`]. Fail closed: an unknown shape or lock state uses 2,500.
pub fn autotune_mem_lock_floor_mhz(full_sm_lock: bool, l2_resident_shape: bool) -> u32 {
    if full_sm_lock && l2_resident_shape {
        AUTOTUNE_MIN_MEM_LOCK_L2_RESIDENT_MHZ
    } else {
        AUTOTUNE_MIN_MEM_LOCK_MHZ
    }
}

/// Largest core offset (MHz) autotune applies under SM clock cap `core_clock_cap_mhz`.
/// `widened = false` (no SDC-gated qualification) or no cap / a cap above 2,550 MHz: +210 MHz.
/// Otherwise the band cap: +800 (cap <= 2,550 MHz, all three bands).
pub fn autotune_core_offset_cap(core_clock_cap_mhz: Option<u32>, widened: bool) -> i32 {
    match core_clock_cap_mhz.filter(|_| widened) {
        Some(c) if c <= 1800 => AUTOTUNE_WIDENED_CAP_EFFICIENCY_MHZ,
        Some(c) if c <= 2100 => AUTOTUNE_WIDENED_CAP_BALANCED_MHZ,
        Some(c) if c <= AUTOTUNE_WIDENED_MAX_CLOCK_CAP_MHZ => AUTOTUNE_WIDENED_CAP_MAX_MHZ,
        _ => AUTOTUNE_MAX_CORE_OFFSET_MHZ,
    }
}

/// Whether autotune may apply `core_offset_mhz` without a widened qualification (base cap,
/// independent of any `lgc` cap).
pub fn is_autotune_core_offset_allowed(core_offset_mhz: i32) -> bool {
    core_offset_mhz <= AUTOTUNE_MAX_CORE_OFFSET_MHZ
}

/// Whether `mine` runs with autotune. A CLI flag (`--autotune`, or the old `--use-vf-profile`)
/// turns it on. In the TOML the `autotune` key wins when it is set, so `autotune = false`
/// switches off a leftover `use_vf_profile = true`; the legacy key only counts when `autotune`
/// is absent (L3).
pub fn resolve_autotune_enabled(
    cli_autotune: bool,
    cli_use_vf_profile: bool,
    toml_autotune: Option<bool>,
    toml_use_vf_profile: Option<bool>,
) -> bool {
    cli_autotune || cli_use_vf_profile || toml_autotune.or(toml_use_vf_profile).unwrap_or(false)
}

/// The memory clock `--power-save` manages on one GPU: the P3 clock among the clocks the driver
/// supports (the one in 4,500..=8,500 MHz closest to half the maximum). `None` when the user
/// configured a memory lock for this GPU themselves (their setting is applied as written and
/// power-save keeps its hands off), or when the GPU offers no P3 clock.
pub fn plan_power_save_mem_lock(
    user_mem_clock_mhz: Option<u32>,
    supported_mem_clocks_mhz: &[u32],
) -> Option<u32> {
    if user_mem_clock_mhz.is_some() {
        return None;
    }
    // The display guard is applied live by the watchdog; here only the clock is chosen.
    crate::nvml::NvmlSession::select_mem_pstate_pair(supported_mem_clocks_mhz, Some(false))
        .and_then(|pair| pair.p3_mem_mhz)
        .filter(|&mhz| mhz >= AUTOTUNE_MIN_MEM_LOCK_MHZ)
}

/// Per-GPU overrides as `mine` runs them, computed once at startup through [`plan_mine_tune`]:
/// with autotune on every core offset is capped (+210 MHz, or the widened band cap for a GPU
/// whose saved profile is SDC-qualified and clock-capped), and an offset that would replace an
/// external (LACT) V/f curve is dropped and runtime offset writes are blocked for that GPU.
/// Startup actuation, the thermal V/f derater, the SDC backoff controller, telemetry and the
/// sticky-fault step-down all read this map, so no runtime path starts from an uncapped
/// offset. Returns the map and one log line per adjusted GPU.
pub fn effective_mine_overrides(
    overrides: &HashMap<i32, PerGpuOverride>,
    autotune: bool,
) -> (HashMap<i32, PerGpuOverride>, Vec<String>) {
    let mut effective = overrides.clone();
    let mut notes = Vec::new();
    if autotune {
        let mut devs: Vec<i32> = effective.keys().copied().collect();
        devs.sort_unstable();
        for dev in devs {
            let ov = effective.get_mut(&dev).expect("key from this map");
            let plan = plan_mine_tune(
                ov.core_offset_mhz,
                ov.core_clock_mhz,
                None,
                None,
                true,
                &ov.tune_context(),
            );
            ov.core_offset_mhz = plan.core_offset_mhz;
            ov.offset_writes_blocked = plan.block_runtime_offset_writes;
            for adj in plan.adjustments {
                notes.push(format!("[fp8-miner][gpu={dev}] autotune: {adj}"));
            }
        }
    }
    (effective, notes)
}

/// Inputs of [`plan_mine_tune`] beyond the configured tune.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MineTuneContext {
    /// The saved profile passed the widened SDC qualification (soak, identity, freshness;
    /// `autotune::widened_qualification`). Without it the base +210 MHz cap holds.
    pub widened_qualified: bool,
    /// External (LACT) V/f state of this GPU (D12).
    pub external_vf: crate::lact::ExternalVfState,
    /// `--override-external-vf`: fp8-miner may replace an external curve with NVML offsets.
    pub override_external_vf: bool,
    /// `full_clock_lock` / `--full-clock-lock`: the configured core clock is written as a full
    /// lock (min = max) even without autotune (autotune always locks it fully under a memory
    /// lock, OQ-027).
    pub full_sm_lock: bool,
    /// The GPU mines an L2-resident (Tier-S) shape ([`autotune_mem_lock_floor_mhz`]).
    pub l2_resident_shape: bool,
}

/// The tune `mine` applies to one GPU after the autotune policy.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MineTunePlan {
    pub core_offset_mhz: Option<i32>,
    pub mem_clock_mhz: Option<u32>,
    /// Autotune: no runtime path (thermal derater, SDC backoff, sticky-fault step-down) may
    /// write an NVML core offset on this GPU (an external V/f curve would be replaced).
    pub block_runtime_offset_writes: bool,
    /// Autotune-scope adjustments (empty when autotune is off).
    pub adjustments: Vec<String>,
    /// Settings outside autotune's scope that are applied as-is (autotune off), for the one
    /// startup info line.
    pub outside_autotune_scope: Vec<String>,
    /// Settings applied as configured (autotune off) that interact with an external V/f tool.
    pub warnings: Vec<String>,
}

/// Applies the tune policy to the user's (or saved profile's) core offset and memory lock.
/// Autotune off: everything passes through unchanged ("no autotune = no limits"; warnings
/// only). Autotune on: offsets are capped at [`autotune_core_offset_cap`], an offset over an
/// external V/f curve is skipped (unless overridden), and memory locks below 2,500 MHz, with a
/// display not known to be inactive, or on top of a LACT memory offset are skipped.
pub fn plan_mine_tune(
    core_offset_mhz: Option<i32>,
    core_clock_mhz: Option<u32>,
    mem_clock_mhz: Option<u32>,
    display_active: Option<bool>,
    autotune: bool,
    ctx: &MineTuneContext,
) -> MineTunePlan {
    let mut plan = MineTunePlan {
        core_offset_mhz,
        mem_clock_mhz,
        ..Default::default()
    };
    let ext = &ctx.external_vf;
    let curve_blocks = ext.blocks_core_offset_writes() && !ctx.override_external_vf;
    let mem_offset_blocks = ext.mem_offset_active && !ctx.override_external_vf;
    // The SM clock is a full lock under the memory lock when a core clock is configured and
    // autotune is on (OQ-027) or the user asked for one (`full_clock_lock`).
    let full_sm_lock = core_clock_mhz.is_some() && (autotune || ctx.full_sm_lock);
    let mem_floor = autotune_mem_lock_floor_mhz(full_sm_lock, ctx.l2_resident_shape);
    let floor_why = if mem_floor < AUTOTUNE_MIN_MEM_LOCK_MHZ {
        "L2-resident shape under a full SM lock"
    } else if full_sm_lock {
        "810 needs an L2-resident shape"
    } else {
        "below 2,500 needs a full SM lock and an L2-resident shape"
    };
    if !autotune {
        if let Some(off) = core_offset_mhz
            && off > AUTOTUNE_MAX_CORE_OFFSET_MHZ
        {
            let cap = core_clock_mhz.map_or_else(
                || "no core clock cap".to_string(),
                |c| format!("core clock {c} MHz"),
            );
            plan.outside_autotune_scope
                .push(format!("core offset {off:+} MHz ({cap})"));
        }
        if let Some(mem) = mem_clock_mhz {
            if mem < mem_floor {
                plan.outside_autotune_scope.push(format!(
                    "memory lock {mem} MHz (< {mem_floor} MHz; {floor_why})"
                ));
            }
            if display_active != Some(false) {
                plan.outside_autotune_scope.push(format!(
                    "memory lock {mem} MHz with display_active={display_active:?}"
                ));
            }
        }
        if let Some(off) = core_offset_mhz
            && curve_blocks
        {
            plan.warnings.push(format!(
                "core offset {off:+} MHz is written through NVML and replaces the external curve ({}) with stock + offset until LACT re-applies its profile",
                ext.describe()
            ));
        }
        if let Some(mem) = mem_clock_mhz
            && mem_offset_blocks
        {
            plan.warnings.push(format!(
                "memory lock {mem} MHz on top of a LACT memory offset can trip the Blackwell arbiter throttle (LACT #1128)"
            ));
        }
        return plan;
    }
    let cap = autotune_core_offset_cap(core_clock_mhz, ctx.widened_qualified);
    if let Some(off) = core_offset_mhz
        && off > cap
    {
        plan.core_offset_mhz = Some(cap);
        let why = if cap > AUTOTUNE_MAX_CORE_OFFSET_MHZ {
            "widened SDC-gated band cap"
        } else if ctx.widened_qualified {
            "autotune limit: widened offsets need an SM clock cap <= 2,550 MHz"
        } else {
            "autotune limit"
        };
        plan.adjustments.push(format!(
            "core offset {off:+} MHz capped at {cap:+} MHz ({why})"
        ));
    }
    if curve_blocks {
        plan.block_runtime_offset_writes = true;
        if let Some(off) = plan.core_offset_mhz.take() {
            plan.adjustments.push(format!(
                "core offset {off:+} MHz skipped: {} (D12; --override-external-vf replaces it)",
                ext.describe()
            ));
        }
    }
    if let Some(mem) = mem_clock_mhz {
        if mem < mem_floor {
            plan.mem_clock_mhz = None;
            plan.adjustments.push(format!(
                "memory lock {mem} MHz skipped (< {mem_floor} MHz, autotune limit: {floor_why})"
            ));
        } else if display_active != Some(false) {
            plan.mem_clock_mhz = None;
            plan.adjustments.push(format!(
                "memory lock {mem} MHz skipped (display_active={display_active:?}, autotune display guard)"
            ));
        } else if mem_offset_blocks {
            plan.mem_clock_mhz = None;
            plan.adjustments.push(format!(
                "memory lock {mem} MHz skipped (LACT memory offset active, LACT #1128; use the power_save hooks)"
            ));
        }
    }
    plan
}

// ---- Unified `fp8-miner.toml` schema ----

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MinerConfigFile {
    /// Optional top-level operand mode (`"stock"` default, `"eco"` opt-in; `[miner].operands` also supported).
    #[serde(default)]
    pub operands: Option<String>,
    /// Optional top-level OQ-069 ack allowing `--operands eco` with `--undervolt` / `-uv` on GB202
    /// (`[miner].allow_eco_uv` also supported; default false).
    #[serde(default)]
    pub allow_eco_uv: Option<bool>,
    #[serde(default)]
    pub miner: MinerSection,
    #[serde(default)]
    pub fee: FeeSection,
    #[serde(default)]
    pub metrics: MetricsSection,
    #[serde(default)]
    pub pools: Vec<PoolEntryConfig>,
    #[serde(default)]
    pub gpus: Vec<GpuEntryConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MinerSection {
    pub preset: Option<String>,
    pub source: Option<String>,
    pub sku_config: Option<PathBuf>,
    pub tile: Option<String>,
    pub batch_rounds: Option<u32>,
    pub max_rounds: Option<u64>,
    pub poll_interval_ms: Option<u64>,
    pub stale_heartbeat_secs: Option<u64>,
    pub blocks_per_sm: Option<i32>,
    pub gpu_share: Option<u32>,
    pub yield_ms: Option<u64>,
    /// `--yield-on-load` (QW1): apply `yield_ms` only while other GPU load is seen (default false).
    pub yield_on_load: Option<bool>,
    pub max_temp_c: Option<f64>,
    pub ramp_secs: Option<u64>,
    pub log_interval_secs: Option<u64>,
    pub auto_yield: Option<String>,
    pub yield_share: Option<u32>,
    pub yield_resume_secs: Option<u64>,
    pub vram_reserve_mb: Option<u64>,
    pub sdc_canary_mins: Option<u64>,
    pub stratum_stall_secs: Option<u64>,
    pub sim_nbits: Option<u32>,
    /// Opt-in to autotune's scope inside `mine`: load and apply saved `vf_<pci>.toml`
    /// presets, closed-loop V/f backoff and autotune's limits. Default off: the configured tune
    /// is applied exactly as written.
    pub autotune: Option<bool>,
    /// Deprecated alias for `autotune = true` (pre-R2 configs).
    pub use_vf_profile: Option<bool>,
    /// Opt-in `--power-save`: lock GDDR7 at P3 while the display is off (default false).
    pub power_save: Option<bool>,
    /// `--power-save` command hooks (proposal P1): argv run on display-off instead of a direct
    /// NVML memory lock, e.g. `["lact", "cli", "profile", "set", "FP8 Efficiency"]`. Executed
    /// directly (no shell) with a 5 s timeout. Local TOML only: no CLI flag, pool or HTTP path
    /// can set them. Must be set together with `power_save_off_cmd`.
    pub power_save_on_cmd: Option<Vec<String>>,
    /// Run when the display is on again, on exit and on quarantine, e.g.
    /// `["lact", "cli", "profile", "set", "UV | OC"]`.
    pub power_save_off_cmd: Option<Vec<String>>,
    pub vf_backoff_floor: Option<i32>,
    /// D12: let fp8-miner write NVML core offsets on top of an external (LACT) V/f curve
    /// (the curve is replaced; LACT's profile is re-applied on exit). Default false.
    pub override_external_vf: Option<bool>,
    pub gpu_fault_policy: Option<String>,
    pub min_healthy_gpus: Option<usize>,
    /// Opt-in experimental NVVDD core-voltage target in mV (650..=900, 0 = unchanged).
    /// Requires `undervolt_ack_sticky = true`, root, allowlisted driver, full SM lock,
    /// and `autotune = false`. TOML key `undervolt_mv` (old name `core_voltage_mv` still accepted).
    #[serde(rename = "undervolt_mv", alias = "core_voltage_mv")]
    pub core_voltage_mv: Option<u32>,
    /// Explicit acknowledgment that voltage writes may be sticky until reboot on abnormal kill
    /// (TOML key `undervolt_ack_sticky`; old name `core_voltage_ack_sticky` still accepted).
    #[serde(rename = "undervolt_ack_sticky", alias = "core_voltage_ack_sticky")]
    pub core_voltage_ack_sticky: Option<bool>,
    /// Optional tested operating profile name (`max`, `balanced`, `efficiency`, `eco`, or `<name>-uv`).
    /// Resolved per GPU from its own SKU table; refused with `autotune = true` in v1.
    pub profile: Option<String>,
    /// Operand generation mode (`"stock"` default, `"eco"` opt-in low-toggle clean operands).
    pub operands: Option<String>,
    /// Explicit OQ-069 ack allowing `--operands eco` with `--undervolt` / `-uv` on GB202 (default false).
    pub allow_eco_uv: Option<bool>,
}

/// The `--power-save` command hooks from `[miner]` (validated as a pair).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerSaveHooks {
    pub on_cmd: Vec<String>,
    pub off_cmd: Vec<String>,
}

impl MinerSection {
    /// `Some` when both hooks are set. Errors when only one is set, or when either is empty or
    /// starts with an empty program name.
    pub fn power_save_hooks(&self) -> Result<Option<PowerSaveHooks>> {
        let check = |key: &str, cmd: &[String]| -> Result<()> {
            ensure!(
                cmd.first().is_some_and(|prog| !prog.trim().is_empty()),
                "[miner].{key} must be a non-empty argv list, e.g. [\"lact\", \"cli\", \"profile\", \"set\", \"FP8 Efficiency\"]"
            );
            Ok(())
        };
        match (&self.power_save_on_cmd, &self.power_save_off_cmd) {
            (None, None) => Ok(None),
            (Some(on), Some(off)) => {
                check("power_save_on_cmd", on)?;
                check("power_save_off_cmd", off)?;
                Ok(Some(PowerSaveHooks {
                    on_cmd: on.clone(),
                    off_cmd: off.clone(),
                }))
            }
            (Some(_), None) => bail!(
                "[miner].power_save_on_cmd is set without power_save_off_cmd; set both (the off command undoes the on command on display wake and on exit)"
            ),
            (None, Some(_)) => bail!(
                "[miner].power_save_off_cmd is set without power_save_on_cmd; set both or neither"
            ),
        }
    }
}

/// Multi-GPU fault-handling policy (`--gpu-fault-policy isolate|exit-fatal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuFaultPolicy {
    Isolate,
    ExitFatal,
}

impl GpuFaultPolicy {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "isolate" => Ok(Self::Isolate),
            "exit-fatal" | "exit_fatal" | "fatal" => Ok(Self::ExitFatal),
            other => {
                bail!("unsupported gpu_fault_policy '{other}' (expected isolate or exit-fatal)")
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeeSection {
    #[serde(default = "default_fee_percent")]
    pub percent: f64,
}

impl Default for FeeSection {
    fn default() -> Self {
        Self {
            percent: default_fee_percent(),
        }
    }
}

fn default_fee_percent() -> f64 {
    crate::dev_fee::DEFAULT_DEV_FEE_PCT
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MetricsSection {
    pub bind: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolEntryConfig {
    pub url: String,
    pub wallet: Option<String>,
    pub worker: Option<String>,
    pub pass: Option<String>,
    pub proof_encoding: Option<String>,
    pub tls_spki_pin: Option<String>,
    #[serde(default)]
    pub tls_insecure: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuEntryConfig {
    pub pci_bus_id: Option<String>,
    pub device: Option<i32>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub gpu_share: Option<u32>,
    pub yield_ms: Option<u64>,
    pub max_temp_c: Option<f64>,
    pub power_limit_w: Option<u32>,
    pub core_clock_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_clock_mhz: Option<u32>,
    /// Write `core_clock_mhz` as a full lock (min = max) instead of a cap (`--full-clock-lock`).
    /// TOML key `full_clock_lock` (old name `core_clock_lock` still accepted).
    #[serde(rename = "full_clock_lock", alias = "core_clock_lock")]
    pub core_clock_lock: Option<bool>,
    /// Opt-in per-GPU NVVDD core-voltage target in mV (650..=900, 0 = unchanged).
    /// Requires `[miner].undervolt_ack_sticky = true`, root, full SM lock, and autotune off.
    /// TOML key `undervolt_mv` (old name `core_voltage_mv` still accepted).
    #[serde(rename = "undervolt_mv", alias = "core_voltage_mv")]
    pub core_voltage_mv: Option<u32>,
    /// Accepted for old configs; has no effect (user-set offsets are never refused).
    #[serde(default)]
    pub allow_unlocked_high_offset: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub enum LoadedConfig {
    Unified(MinerConfigFile),
    LegacySkuPath(PathBuf),
}

/// Loads `-c/--config`, automatically distinguishing a unified `fp8-miner.toml`
/// from a legacy hardware SKU profile (`configs/rtx5090.toml`).
pub fn load_config_auto(path: &Path) -> Result<LoadedConfig> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read config file {}", path.display()))?;
    let value: toml::Value = toml::from_str(&raw)
        .with_context(|| format!("failed to parse TOML in {}", path.display()))?;

    let is_legacy_sku = value.get("sm_count").is_some()
        && value.get("l2_cache_mb").is_some()
        && value.get("pools").is_none()
        && value.get("miner").is_none()
        && value.get("gpus").is_none();

    if is_legacy_sku {
        return Ok(LoadedConfig::LegacySkuPath(path.to_path_buf()));
    }

    let parsed: MinerConfigFile = toml::from_str(&raw)
        .with_context(|| format!("invalid unified fp8-miner.toml in {}", path.display()))?;
    for note in deprecated_toml_keys(&value) {
        eprintln!("[fp8-miner] WARN: {}: {note}", path.display());
    }
    crate::dev_fee::validate_toml_dev_fee_pct(parsed.fee.percent)?;
    parsed
        .miner
        .power_save_hooks()
        .with_context(|| format!("invalid power-save hooks in {}", path.display()))?;
    Ok(LoadedConfig::Unified(parsed))
}

/// Old `fp8-miner.toml` keys renamed on 2026-12-13 (`(section, old, new)`). The old
/// names still load (serde aliases); [`load_config_auto`] prints one warning per old name.
const RENAMED_TOML_KEYS: &[(&str, &str, &str)] = &[
    ("miner", "core_voltage_mv", "undervolt_mv"),
    ("miner", "core_voltage_ack_sticky", "undervolt_ack_sticky"),
    ("gpus", "core_voltage_mv", "undervolt_mv"),
    ("gpus", "core_clock_lock", "full_clock_lock"),
];

/// Deprecation notes for old key names in a unified config (one note per old name, however
/// often it appears).
pub fn deprecated_toml_keys(value: &toml::Value) -> Vec<String> {
    let mut notes: Vec<String> = Vec::new();
    let mut push = |note: String| {
        if !notes.contains(&note) {
            notes.push(note);
        }
    };
    let tables: Vec<(&str, &toml::Table)> = {
        let mut t = Vec::new();
        if let Some(root) = value.as_table() {
            t.push(("", root));
            if let Some(m) = root.get("miner").and_then(|v| v.as_table()) {
                t.push(("miner", m));
            }
            if let Some(gpus) = root.get("gpus").and_then(|v| v.as_array()) {
                t.extend(
                    gpus.iter()
                        .filter_map(|g| g.as_table())
                        .map(|g| ("gpus", g)),
                );
            }
        }
        t
    };
    for (section, table) in tables {
        let prefix = match section {
            "" => String::new(),
            "gpus" => "[[gpus]] ".to_string(),
            other => format!("[{other}] "),
        };
        for (sec, old, new) in RENAMED_TOML_KEYS {
            if *sec == section && table.contains_key(*old) {
                push(format!(
                    "{prefix}`{old}` is deprecated, use `{new}` (the old name still works)"
                ));
            }
        }
    }
    notes
}

#[derive(Debug, Clone, Default)]
pub struct PerGpuOverride {
    pub gpu_share: Option<u32>,
    pub yield_ms: Option<u64>,
    pub max_temp_c: Option<f64>,
    pub power_limit_w: Option<u32>,
    pub core_clock_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_clock_mhz: Option<u32>,
    pub calibrated_temp_c: Option<f64>,
    pub require_startup_canary: bool,
    /// Active `vf_<pci>.toml` v2 slot when the overrides came from a saved V/f profile.
    pub vf_profile_slot: Option<String>,
    /// `--power-save`: the P3 memory clock (MHz) the watchdog locks while the display is off.
    /// Only set when the user configured no memory lock for this GPU.
    pub power_save_mem_mhz: Option<u32>,
    /// `--power-save` on the direct NVML route refused at startup by the Q5 gate
    /// (`power_save::direct_power_save_arm_decision`): the reason, shown as `refused`.
    pub power_save_refused: Option<String>,
    /// `--power-save`: the GPU's saved `[xbar].knee_sm_clock_mhz`, the read-back SM-clock
    /// guard's ceiling (`power_save::p3_sm_clock_verdict`); `None` uses the 1,800 MHz default.
    pub power_save_xbar_knee_mhz: Option<u32>,
    /// `--power-save` armed with a core clock on an L2-resident shape: that clock, held as a
    /// full lock while P3 is held, is the read-back guard's ceiling (M3).
    pub power_save_full_lock_mhz: Option<u32>,
    /// Saved profile entry passed the widened SDC qualification (autotune only).
    pub widened_qualified: bool,
    /// External (LACT) V/f state detected at startup (D12).
    pub external_vf: crate::lact::ExternalVfState,
    /// `--override-external-vf` / `[miner].override_external_vf`.
    pub override_external_vf: bool,
    /// Set by [`effective_mine_overrides`]: autotune runtime paths must not write an NVML
    /// core offset on this GPU (an external V/f curve is active).
    pub offset_writes_blocked: bool,
    /// `full_clock_lock` / `--full-clock-lock`: write `core_clock_mhz` as a full lock (min = max)
    /// instead of a cap, as configured (the M3 operating points need one under a memory lock).
    pub core_clock_lock: bool,
    /// Set by `mine` once the shape is known: this GPU mines an L2-resident (Tier-S) shape.
    pub l2_resident_shape: bool,
    /// Opt-in experimental NVVDD core-voltage target in mV (`650..=900`, `None` = disabled).
    pub core_voltage_mv: Option<u32>,
    /// Voltage-offset calculation mode (`auto` default = `curve` on GB202/GB203 high-floor dies,
    /// `loaded` on GB206 low-floor dies; explicit `loaded` overrides on all dies; `curve` fails closed on low-floor).
    pub voff_mode: crate::core_voltage::VoffMode,
    /// Geometry selected by `--profile` (`Some("efficiency")` or `Some("default")`), if any.
    pub profile_geometry: Option<String>,
    /// Selected `--profile` name (informational, e.g. `"balanced-uv"`).
    pub profile_name: Option<String>,
}

impl PerGpuOverride {
    /// The [`plan_mine_tune`] context of this GPU.
    pub fn tune_context(&self) -> MineTuneContext {
        MineTuneContext {
            widened_qualified: self.widened_qualified,
            external_vf: self.external_vf.clone(),
            override_external_vf: self.override_external_vf,
            full_sm_lock: self.core_clock_lock,
            l2_resident_shape: self.l2_resident_shape,
        }
    }

    /// Autotune's core offset cap for this GPU's clock cap and qualification.
    pub fn autotune_offset_cap_mhz(&self) -> i32 {
        autotune_core_offset_cap(self.core_clock_mhz, self.widened_qualified)
    }
}

/// Resolves per-GPU overrides from unified `[[gpus]]` entries (matched strictly by
/// normalized PCI Bus ID first, then CUDA device index).
pub fn match_gpu_config_entry<'a>(
    entries: &'a [GpuEntryConfig],
    device_idx: i32,
    canonical_pci: &str,
) -> Option<&'a GpuEntryConfig> {
    let norm = normalize_pci_bus_id(canonical_pci);
    if let Some(found) = entries.iter().find(|e| {
        e.pci_bus_id.as_deref().map(normalize_pci_bus_id).as_deref() == Some(norm.as_str())
    }) {
        return Some(found);
    }
    entries.iter().find(|e| e.device == Some(device_idx))
}

pub fn parse_proof_encoding_str(s: &str) -> Result<ProofEncoding> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ProofEncoding::Auto),
        "plain" => Ok(ProofEncoding::Plain),
        "gzip" | "gz" => Ok(ProofEncoding::Gzip),
        "zstd" | "zst" => Ok(ProofEncoding::Zstd),
        other => {
            bail!("unsupported proof_encoding '{other}' (expected auto, plain, gzip, or zstd)")
        }
    }
}

pub fn parse_auto_yield_str(s: &str) -> Result<AutoYieldMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(AutoYieldMode::Off),
        "throttle" => Ok(AutoYieldMode::Throttle),
        "release" => Ok(AutoYieldMode::Release),
        other => bail!("unsupported auto_yield '{other}' (expected off, throttle, or release)"),
    }
}

/// Parses a `--profile <name>[-uv]` request into `(base_name, want_uv)` and validates the base name.
pub fn parse_profile_request(raw: &str) -> Result<(String, bool)> {
    let norm = raw.trim().to_ascii_lowercase();
    ensure!(
        !norm.is_empty(),
        "profile name cannot be empty (expected one of: {}, with optional -uv suffix)",
        ALLOWED_PROFILE_NAMES.join(", ")
    );
    let (base, want_uv) = match norm.strip_suffix("-uv") {
        Some(b) => (b.to_string(), true),
        None => (norm, false),
    };
    ensure!(
        ALLOWED_PROFILE_NAMES.contains(&base.as_str()),
        "unknown profile '{raw}' (expected one of: {}, with optional -uv suffix)",
        ALLOWED_PROFILE_NAMES.join(", ")
    );
    Ok((base, want_uv))
}

/// Refuses `--profile` together with `--autotune` in v1 (autotune has its own saved profiles).
pub fn validate_profile_vs_autotune(profile: Option<&str>, autotune_enabled: bool) -> Result<()> {
    if let Some(name) = profile
        && autotune_enabled
    {
        bail!(
            "REFUSED: --profile '{name}' cannot be used together with --autotune in v1 (autotune manages its own saved V/f profiles; use either --profile or --autotune)"
        );
    }
    Ok(())
}

/// Resolved per-GPU overrides, geometry choice, and startup notes from [`resolve_profile_overrides`].
#[derive(Debug, Clone)]
pub struct ResolvedProfileOutcome {
    pub overrides: PerGpuOverride,
    pub geometry: Option<String>,
    pub notes: Vec<String>,
    /// True when the profile's `undervolt_mv` (not an explicit user `undervolt_mv`) populated
    /// `overrides.core_voltage_mv`.
    pub profile_supplied_undervolt: bool,
}

/// Pure per-GPU operating-profile resolver (Batch 9 Step 3).
///
/// Resolves `profile_name` (`<name>` or `<name>-uv`) against `sku.profiles` and merges
/// field-by-field with `user_override` so explicit user values (CLI flags, `[[gpus]]` entries)
/// always win. Never clamps any value (autotune is refused with `--profile`).
pub fn resolve_profile_overrides(
    sku: &SkuProfile,
    profile_name: &str,
    user_override: &PerGpuOverride,
) -> Result<ResolvedProfileOutcome> {
    let trimmed = profile_name.trim();
    let (base, want_uv) = match parse_profile_request(trimmed) {
        Ok(parsed) => parsed,
        Err(e) => {
            if !sku.profiles.is_empty() {
                bail!(
                    "unknown profile '{trimmed}' for {} (available: {})",
                    sku.name,
                    sku.available_profile_names().join(", ")
                );
            }
            return Err(e);
        }
    };

    if sku.profiles.is_empty() {
        return Ok(ResolvedProfileOutcome {
            overrides: user_override.clone(),
            geometry: None,
            notes: vec![format!(
                "profile {trimmed} ({}): no tested profile table for this card; mining with no tune",
                sku.name
            )],
            profile_supplied_undervolt: false,
        });
    }

    let Some(prof) = sku.find_profile(&base) else {
        bail!(
            "unknown profile '{trimmed}' for {} (available: {})",
            sku.name,
            sku.available_profile_names().join(", ")
        );
    };

    let mut out = user_override.clone();
    let mut overridden: Vec<String> = Vec::new();
    let mut extra_notes: Vec<String> = Vec::new();

    // Core clock (full lock is implied and required by every tested profile; `-uv` may override
    // via `undervolt_core_clock_mhz`, e.g. RTX 5060 Ti Capped Max 2600 MHz vs stock 2900 MHz).
    let effective_prof_clk = if want_uv && prof.undervolt_mv.is_some() {
        prof.undervolt_core_clock_mhz.unwrap_or(prof.core_clock_mhz)
    } else {
        prof.core_clock_mhz
    };
    if let Some(u_clk) = user_override.core_clock_mhz {
        if u_clk != effective_prof_clk {
            overridden.push(format!("lock {u_clk}"));
        }
    } else {
        out.core_clock_mhz = Some(effective_prof_clk);
    }
    out.core_clock_lock = true;

    // Core V/f offset.
    if let Some(u_off) = user_override.core_offset_mhz {
        if u_off != prof.core_offset_mhz {
            overridden.push(format!("offset {u_off:+}"));
        }
    } else {
        out.core_offset_mhz = Some(prof.core_offset_mhz);
    }

    // Memory clock (`0` in profile = leave unchanged).
    if let Some(u_mem) = user_override.mem_clock_mhz {
        if u_mem != prof.mem_clock_mhz {
            overridden.push(format!("mem {u_mem}"));
        }
    } else if prof.mem_clock_mhz > 0 {
        out.mem_clock_mhz = Some(prof.mem_clock_mhz);
    }

    // Power limit (optional).
    if let Some(u_pl) = user_override.power_limit_w {
        if Some(u_pl) != prof.power_limit_w {
            overridden.push(format!("PL {u_pl} W"));
        }
    } else {
        out.power_limit_w = prof.power_limit_w;
    }

    // Core voltage (opt-in `-uv` variant only; stock variant writes no voltage).
    let mut profile_supplied_undervolt = false;
    if let Some(u_mv) = user_override.core_voltage_mv {
        if !want_uv || Some(u_mv) != prof.undervolt_mv {
            overridden.push(format!("{u_mv} mV"));
        }
    } else if want_uv {
        if let Some(uv_mv) = prof.undervolt_mv {
            out.core_voltage_mv = Some(uv_mv);
            profile_supplied_undervolt = true;
        } else {
            extra_notes.push(format!(
                "profile {trimmed} ({}): no undervolt_mv for '{base}'; mining at stock voltage",
                sku.name
            ));
        }
    } else {
        out.core_voltage_mv = None;
    }

    out.profile_geometry = Some(prof.geometry.clone());
    out.profile_name = Some(trimmed.to_ascii_lowercase());

    // Format the single startup summary line.
    let mut parts = vec![format!("lock {} full", out.core_clock_mhz.unwrap_or(0))];
    if let Some(off) = out.core_offset_mhz {
        parts.push(format!("offset {off:+}"));
    }
    if let Some(mem) = out.mem_clock_mhz {
        parts.push(format!("mem {mem}"));
    }
    if let Some(pl) = out.power_limit_w {
        parts.push(format!("PL {pl} W"));
    }
    if let Some(mv) = out.core_voltage_mv {
        parts.push(format!("{mv} mV"));
    } else {
        parts.push("stock voltage".to_string());
    }
    let mut summary = format!(
        "profile {} ({}): {}",
        trimmed.to_ascii_lowercase(),
        sku.name,
        parts.join(", ")
    );
    if !overridden.is_empty() {
        summary.push_str(&format!("; overridden by you: {}", overridden.join(", ")));
    }
    if let Some(exp) = &prof.expect {
        let (th, w) = if out.core_voltage_mv.is_some() && exp.uv {
            (exp.th_s, exp.w)
        } else {
            (exp.stock_th_s, exp.stock_w)
        };
        if let (Some(th_s), Some(watts)) = (th, w)
            && watts > 0.0
        {
            summary.push_str(&format!(
                " | expect ~{th_s:.1} TH/s @ {watts:.1} W ({:.3} TH/W)",
                th_s / watts
            ));
        }
    }

    let mut notes = Vec::with_capacity(1 + extra_notes.len());
    notes.push(summary);
    notes.extend(extra_notes);

    Ok(ResolvedProfileOutcome {
        overrides: out,
        geometry: Some(prof.geometry.clone()),
        notes,
        profile_supplied_undervolt,
    })
}

/// Merges unified `[[gpus]]` table settings with CLI per-GPU CSV overrides (CLI wins).
#[allow(clippy::too_many_arguments)]
pub fn build_per_gpu_override_map(
    selected_devices: &[(i32, String)],
    toml_gpus: &[GpuEntryConfig],
    cli_gpu_share: &[u32],
    cli_yield_ms: &[u64],
    cli_max_temp_c: &[f64],
    cli_power_limit: &[u32],
    cli_core_clock: &[u32],
    cli_core_offset: &[i32],
    cli_mem_clock: &[u32],
    default_gpu_share: u32,
    default_yield_ms: u64,
    default_max_temp_c: f64,
) -> Result<HashMap<i32, PerGpuOverride>> {
    let n = selected_devices.len();
    let shares = if cli_gpu_share.is_empty() {
        None
    } else {
        Some(expand_per_gpu_csv(
            "--gpu-share",
            cli_gpu_share,
            n,
            default_gpu_share,
        )?)
    };
    let yields = if cli_yield_ms.is_empty() {
        None
    } else {
        Some(expand_per_gpu_csv(
            "--yield-ms",
            cli_yield_ms,
            n,
            default_yield_ms,
        )?)
    };
    let temps = if cli_max_temp_c.is_empty() {
        None
    } else {
        Some(expand_per_gpu_csv(
            "--max-temp-c",
            cli_max_temp_c,
            n,
            default_max_temp_c,
        )?)
    };
    let pls = expand_optional_per_gpu_u32("--power-limit-w", cli_power_limit, n)?;
    let cores = expand_optional_per_gpu_u32("--core-clock-mhz", cli_core_clock, n)?;
    let offsets = expand_optional_per_gpu_i32("--core-offset-mhz", cli_core_offset, n)?;
    let mems = expand_optional_per_gpu_u32("--mem-clock-mhz", cli_mem_clock, n)?;

    let mut map = HashMap::with_capacity(n);
    for (pos, (dev_idx, pci)) in selected_devices.iter().enumerate() {
        let entry = match_gpu_config_entry(toml_gpus, *dev_idx, pci);
        let mut ov = PerGpuOverride {
            gpu_share: entry.and_then(|e| e.gpu_share),
            yield_ms: entry.and_then(|e| e.yield_ms),
            max_temp_c: entry.and_then(|e| e.max_temp_c),
            power_limit_w: entry.and_then(|e| e.power_limit_w).filter(|&v| v > 0),
            core_clock_mhz: entry.and_then(|e| e.core_clock_mhz).filter(|&v| v > 0),
            core_offset_mhz: entry.and_then(|e| e.core_offset_mhz),
            mem_clock_mhz: entry.and_then(|e| e.mem_clock_mhz).filter(|&v| v > 0),
            core_clock_lock: entry.and_then(|e| e.core_clock_lock).unwrap_or(false),
            calibrated_temp_c: None,
            require_startup_canary: false,
            vf_profile_slot: None,
            power_save_mem_mhz: None,
            power_save_refused: None,
            power_save_xbar_knee_mhz: None,
            ..Default::default()
        };
        if let Some(ref s) = shares {
            ov.gpu_share = Some(s[pos]);
        }
        if let Some(s) = ov.gpu_share {
            ensure!(
                (1..=100).contains(&s),
                "gpu_share for device {dev_idx} must be in 1..=100 (got {s})"
            );
        }
        if let Some(ref y) = yields {
            ov.yield_ms = Some(y[pos]);
        }
        if let Some(ref t) = temps {
            ov.max_temp_c = Some(t[pos]);
        }
        if let Some(t) = ov.max_temp_c {
            ensure!(
                t.is_finite() && (30.0..=110.0).contains(&t),
                "max_temp_c for device {dev_idx} must be finite and within 30..=110 C (got {t})"
            );
        }
        if pls[pos].is_some() {
            ov.power_limit_w = pls[pos];
        }
        if cores[pos].is_some() {
            ov.core_clock_mhz = cores[pos];
        }
        if offsets[pos].is_some() {
            ov.core_offset_mhz = offsets[pos];
        }
        if mems[pos].is_some() {
            ov.mem_clock_mhz = mems[pos];
        }
        map.insert(*dev_idx, ov);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wallet_worker_splitting_handles_dot_slash_and_explicit() {
        assert_eq!(
            parse_wallet_and_worker("prl1abc.rig01", None).unwrap(),
            ("prl1abc".into(), "rig01".into())
        );
        assert_eq!(
            parse_wallet_and_worker("prl1abc/rig02", None).unwrap(),
            ("prl1abc".into(), "rig02".into())
        );
        assert_eq!(
            parse_wallet_and_worker("prl1abc", None).unwrap(),
            ("prl1abc".into(), "fp8-rig".into())
        );
        assert_eq!(
            parse_wallet_and_worker("prl1abc.ignored", Some("override")).unwrap(),
            ("prl1abc".into(), "override".into())
        );
    }

    #[test]
    fn endpoint_kind_detection_distinguishes_stratum_and_gateway() {
        assert_eq!(
            detect_endpoint_kind(&["stratum+ssl://pool.peryn.ai:3443".into()]).unwrap(),
            DetectedEndpointKind::Stratum
        );
        assert_eq!(
            detect_endpoint_kind(&["stratum+tcp://prl.kryptex.network:7048".into()]).unwrap(),
            DetectedEndpointKind::Stratum
        );
        assert_eq!(
            detect_endpoint_kind(&["tcp://127.0.0.1:18332".into()]).unwrap(),
            DetectedEndpointKind::Gateway
        );
        assert_eq!(
            detect_endpoint_kind(&["unix:///run/pearl/gateway.sock".into()]).unwrap(),
            DetectedEndpointKind::Gateway
        );
    }

    #[test]
    fn auto_preset_picks_balanced_on_display_and_max_on_headless() {
        let disp = resolve_preset_defaults(MinerPreset::Auto, Some(true));
        assert_eq!(disp.effective_preset, MinerPreset::Balanced);
        assert_eq!(disp.yield_ms, 1);

        let headless = resolve_preset_defaults(MinerPreset::Auto, Some(false));
        assert_eq!(headless.effective_preset, MinerPreset::Max);
        assert_eq!(headless.yield_ms, 0);

        let desk = resolve_preset_defaults(MinerPreset::Desktop, Some(true));
        assert_eq!(desk.gpu_share, 75);
        assert_eq!(desk.auto_yield, AutoYieldMode::Throttle);
        assert!(desk.efficiency_geometry);
    }

    #[test]
    fn unified_toml_parses_pci_gpus_pools_and_fee() {
        let sample = r#"
[miner]
preset = "balanced"
tile = "16x32"
auto_yield = "throttle"

[fee]
percent = 2.0

[metrics]
bind = "127.0.0.1:9191"

[[pools]]
url = "stratum+ssl://pool.peryn.ai:3443"
wallet = "prl1test.rig01"
pass = "x"

[[gpus]]
pci_bus_id = "0000:01:00.0"
device = 0
gpu_share = 60
max_temp_c = 78.0
power_limit_w = 450
"#;
        let tmp = std::env::temp_dir().join(format!("fp8_cfg_test_{}.toml", std::process::id()));
        std::fs::write(&tmp, sample).unwrap();
        let loaded = load_config_auto(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        match loaded {
            LoadedConfig::Unified(cfg) => {
                assert_eq!(cfg.fee.percent, 2.0);
                assert_eq!(cfg.pools.len(), 1);
                assert_eq!(cfg.gpus.len(), 1);
                let m = match_gpu_config_entry(&cfg.gpus, 0, "00000000:01:00.0").unwrap();
                assert_eq!(m.gpu_share, Some(60));
                assert_eq!(m.power_limit_w, Some(450));
            }
            LoadedConfig::LegacySkuPath(_) => panic!("expected unified config"),
        }
    }

    #[test]
    fn per_gpu_csv_expansion_and_length_validation() {
        assert_eq!(
            expand_per_gpu_csv("--gpu-share", &[40, 100, 100], 3, 100).unwrap(),
            vec![40, 100, 100]
        );
        assert_eq!(
            expand_per_gpu_csv("--gpu-share", &[80], 3, 100).unwrap(),
            vec![80, 80, 80]
        );
        assert!(expand_per_gpu_csv("--gpu-share", &[40, 100], 3, 100).is_err());

        assert_eq!(
            expand_optional_per_gpu_i32("--core-offset-mhz", &[-15, 180], 2).unwrap(),
            vec![Some(-15), Some(180)]
        );
        assert_eq!(
            expand_optional_per_gpu_i32("--core-offset-mhz", &[210], 3).unwrap(),
            vec![Some(210), Some(210), Some(210)]
        );
        assert!(expand_optional_per_gpu_i32("--core-offset-mhz", &[100, 200], 3).is_err());
    }

    #[test]
    fn core_offset_cli_over_toml_precedence() {
        let devs = vec![
            (0, "00000000:01:00.0".to_string()),
            (1, "00000000:02:00.0".to_string()),
        ];
        let toml_gpus = vec![
            GpuEntryConfig {
                pci_bus_id: Some("0000:01:00.0".into()),
                device: Some(0),
                enabled: true,
                core_offset_mhz: Some(150),
                core_clock_mhz: Some(2100),
                ..Default::default()
            },
            GpuEntryConfig {
                pci_bus_id: Some("0000:02:00.0".into()),
                device: Some(1),
                enabled: true,
                core_offset_mhz: Some(180),
                ..Default::default()
            },
        ];
        // CLI overrides [[gpus]]
        let map = build_per_gpu_override_map(
            &devs,
            &toml_gpus,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[240, 120],
            &[],
            100,
            0,
            84.0,
        )
        .unwrap();
        assert_eq!(map[&0].core_offset_mhz, Some(240));
        assert_eq!(map[&1].core_offset_mhz, Some(120));
    }

    /// Tune policy: autotune off (the default) applies the user's tune unchanged, however high
    /// the offset and whatever the memory lock or display state; autotune on keeps its limits.
    #[test]
    fn mine_tune_plan_autotune_off_passes_user_tune_through_unchanged() {
        for (off, clk) in [
            (600, None),
            (600, Some(2950)),
            (390, None),
            (211, None),
            (-120, None),
        ] {
            let p = plan_mine_tune(
                Some(off),
                clk,
                None,
                Some(true),
                false,
                &MineTuneContext::default(),
            );
            assert_eq!(p.core_offset_mhz, Some(off));
            assert!(p.adjustments.is_empty());
        }
        // lmc = 810 (P5) with a display active: applied as configured, one info entry each.
        let p = plan_mine_tune(
            Some(600),
            None,
            Some(810),
            Some(true),
            false,
            &MineTuneContext::default(),
        );
        assert_eq!((p.core_offset_mhz, p.mem_clock_mhz), (Some(600), Some(810)));
        assert!(p.adjustments.is_empty());
        assert_eq!(
            p.outside_autotune_scope.len(),
            3,
            "{:?}",
            p.outside_autotune_scope
        );
        let p = plan_mine_tune(
            Some(150),
            None,
            Some(810),
            None,
            false,
            &MineTuneContext::default(),
        );
        assert_eq!(p.mem_clock_mhz, Some(810));
        let p = plan_mine_tune(
            Some(150),
            None,
            Some(14001),
            Some(false),
            false,
            &MineTuneContext::default(),
        );
        assert!(p.outside_autotune_scope.is_empty());
    }

    #[test]
    fn mine_tune_plan_autotune_on_keeps_cap_and_memory_guards() {
        let p = plan_mine_tune(
            Some(600),
            None,
            None,
            Some(false),
            true,
            &MineTuneContext::default(),
        );
        assert_eq!(p.core_offset_mhz, Some(AUTOTUNE_MAX_CORE_OFFSET_MHZ));
        let p = plan_mine_tune(
            Some(600),
            Some(2950),
            None,
            Some(false),
            true,
            &MineTuneContext::default(),
        );
        assert_eq!(
            p.core_offset_mhz,
            Some(210),
            "a clock lock does not lift the cap"
        );
        assert_eq!(
            plan_mine_tune(
                Some(180),
                None,
                None,
                None,
                true,
                &MineTuneContext::default()
            )
            .core_offset_mhz,
            Some(180)
        );
        // P5 ban and fail-closed display guard.
        assert_eq!(
            plan_mine_tune(
                None,
                None,
                Some(810),
                Some(false),
                true,
                &MineTuneContext::default()
            )
            .mem_clock_mhz,
            None
        );
        assert_eq!(
            plan_mine_tune(
                None,
                None,
                Some(14001),
                Some(true),
                true,
                &MineTuneContext::default()
            )
            .mem_clock_mhz,
            None
        );
        assert_eq!(
            plan_mine_tune(
                None,
                None,
                Some(14001),
                None,
                true,
                &MineTuneContext::default()
            )
            .mem_clock_mhz,
            None
        );
        assert_eq!(
            plan_mine_tune(
                None,
                None,
                Some(14001),
                Some(false),
                true,
                &MineTuneContext::default()
            )
            .mem_clock_mhz,
            Some(14001)
        );
        assert!(!is_autotune_core_offset_allowed(211));
        assert!(is_autotune_core_offset_allowed(210));
    }

    fn lact_curve(mem_offset_active: bool) -> crate::lact::ExternalVfState {
        crate::lact::ExternalVfState {
            curve: crate::lact::CurveState::Active { nonzero_points: 91 },
            mem_offset_active,
            profile: Some("FP8 Max".into()),
            ..Default::default()
        }
    }

    /// Widened band (2026-11-28): qualified AND clock-capped, by band; never uncapped.
    #[test]
    fn widened_cap_requires_qualification_and_an_sm_clock_cap() {
        assert_eq!(autotune_core_offset_cap(None, true), 210);
        assert_eq!(autotune_core_offset_cap(Some(2551), true), 210);
        assert_eq!(autotune_core_offset_cap(Some(2950), true), 210);
        assert_eq!(autotune_core_offset_cap(Some(1725), true), 800);
        assert_eq!(autotune_core_offset_cap(Some(1800), true), 800);
        assert_eq!(autotune_core_offset_cap(Some(1950), true), 800);
        assert_eq!(autotune_core_offset_cap(Some(2100), true), 800);
        assert_eq!(autotune_core_offset_cap(Some(2400), true), 800);
        assert_eq!(autotune_core_offset_cap(Some(2550), true), 800);
        for clk in [None, Some(1725), Some(1950), Some(2400)] {
            assert_eq!(autotune_core_offset_cap(clk, false), 210);
        }
        let wide = MineTuneContext {
            widened_qualified: true,
            ..Default::default()
        };
        let p = plan_mine_tune(Some(530), Some(2400), None, None, true, &wide);
        assert_eq!(p.core_offset_mhz, Some(530));
        assert!(p.adjustments.is_empty());
        let p = plan_mine_tune(Some(900), Some(2400), None, None, true, &wide);
        assert_eq!(p.core_offset_mhz, Some(800));
        let p = plan_mine_tune(Some(530), None, None, None, true, &wide);
        assert_eq!(p.core_offset_mhz, Some(210), "uncapped never above +210");
        assert!(
            p.adjustments[0].contains("SM clock cap"),
            "{:?}",
            p.adjustments
        );
        // Autotune off: no limits, widened or not.
        let p = plan_mine_tune(Some(800), None, None, None, false, &wide);
        assert_eq!(p.core_offset_mhz, Some(800));
    }

    /// D12 policy matrix (R3-09 §4.1): autotune off passes everything through with a warning;
    /// autotune on drops the offset over an external curve and blocks runtime offset writes.
    #[test]
    fn d12_external_curve_policy_matrix() {
        let curve = MineTuneContext {
            external_vf: lact_curve(false),
            ..Default::default()
        };
        let p = plan_mine_tune(None, None, None, Some(false), false, &curve);
        assert!(p.warnings.is_empty() && p.core_offset_mhz.is_none());
        let p = plan_mine_tune(Some(150), None, None, Some(false), false, &curve);
        assert_eq!(p.core_offset_mhz, Some(150));
        assert!(
            p.warnings[0].contains("replaces the external curve"),
            "{:?}",
            p.warnings
        );
        assert!(!p.block_runtime_offset_writes);
        let mem = MineTuneContext {
            external_vf: lact_curve(true),
            ..Default::default()
        };
        let p = plan_mine_tune(None, None, Some(7001), Some(false), false, &mem);
        assert_eq!(p.mem_clock_mhz, Some(7001));
        assert!(p.warnings[0].contains("LACT #1128"));

        let p = plan_mine_tune(Some(150), Some(1950), None, Some(false), true, &curve);
        assert_eq!(p.core_offset_mhz, None);
        assert!(p.block_runtime_offset_writes);
        assert!(p.adjustments[0].contains("D12"), "{:?}", p.adjustments);
        // No configured offset: still blocks the runtime controllers (R3-09 auditor note).
        let p = plan_mine_tune(None, None, None, Some(false), true, &curve);
        assert!(p.block_runtime_offset_writes && p.adjustments.is_empty());
        let unknown = MineTuneContext {
            external_vf: crate::lact::ExternalVfState {
                curve: crate::lact::CurveState::Unknown {
                    reason: "EACCES".into(),
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let p = plan_mine_tune(Some(150), None, None, Some(false), true, &unknown);
        assert_eq!(p.core_offset_mhz, None, "unknown fails closed");
        assert!(p.block_runtime_offset_writes);
        let p = plan_mine_tune(None, None, Some(7001), Some(false), true, &mem);
        assert_eq!(
            p.mem_clock_mhz, None,
            "no -lmc on top of a LACT memory offset"
        );
        let overridden = MineTuneContext {
            external_vf: lact_curve(true),
            override_external_vf: true,
            ..Default::default()
        };
        let p = plan_mine_tune(Some(150), None, Some(7001), Some(false), true, &overridden);
        assert_eq!(
            (p.core_offset_mhz, p.mem_clock_mhz),
            (Some(150), Some(7001))
        );
        assert!(!p.block_runtime_offset_writes);
        // No external tool: unchanged behaviour.
        let p = plan_mine_tune(
            Some(150),
            None,
            None,
            Some(false),
            true,
            &MineTuneContext::default(),
        );
        assert_eq!(p.core_offset_mhz, Some(150));
        assert!(!p.block_runtime_offset_writes);
    }

    #[test]
    fn effective_overrides_block_runtime_offset_writes_over_a_lact_curve() {
        let mut raw = HashMap::new();
        raw.insert(
            0,
            PerGpuOverride {
                core_offset_mhz: Some(180),
                external_vf: lact_curve(false),
                ..Default::default()
            },
        );
        raw.insert(
            1,
            PerGpuOverride {
                core_offset_mhz: Some(530),
                core_clock_mhz: Some(2400),
                widened_qualified: true,
                ..Default::default()
            },
        );
        let (eff, notes) = effective_mine_overrides(&raw, true);
        assert_eq!(eff[&0].core_offset_mhz, None);
        assert!(eff[&0].offset_writes_blocked);
        assert_eq!(eff[&1].core_offset_mhz, Some(530));
        assert!(!eff[&1].offset_writes_blocked);
        assert_eq!(eff[&1].autotune_offset_cap_mhz(), 800);
        assert_eq!(notes.len(), 1, "{notes:?}");
        let (off, _) = effective_mine_overrides(&raw, false);
        assert_eq!(
            off[&0].core_offset_mhz,
            Some(180),
            "autotune off: as configured"
        );
        assert!(!off[&0].offset_writes_blocked);
    }

    /// Old configs keep parsing: `allow_unlocked_high_offset` (now a no-op) and
    /// M3 (2026-12-01): autotune may lock memory at 810 only for an L2-resident shape under a
    /// full SM lock; 2,500 stays the floor otherwise, and 405 is never in scope.
    #[test]
    fn autotune_memory_floor_is_810_only_on_l2_resident_shapes_under_a_full_lock() {
        assert_eq!(autotune_mem_lock_floor_mhz(true, true), 810);
        assert_eq!(autotune_mem_lock_floor_mhz(true, false), 2500);
        assert_eq!(autotune_mem_lock_floor_mhz(false, true), 2500);
        assert_eq!(autotune_mem_lock_floor_mhz(false, false), 2500);
        let l2 = MineTuneContext {
            l2_resident_shape: true,
            ..Default::default()
        };
        // Autotune on: a core clock means a full lock under the memory lock.
        let p = plan_mine_tune(Some(150), Some(1942), Some(810), Some(false), true, &l2);
        assert_eq!(p.mem_clock_mhz, Some(810));
        assert!(p.adjustments.is_empty(), "{:?}", p.adjustments);
        // No SM lock, or a shape that streams B from VRAM: skipped, with the reason.
        let p = plan_mine_tune(None, None, Some(810), Some(false), true, &l2);
        assert_eq!(p.mem_clock_mhz, None);
        assert!(
            p.adjustments[0].contains("full SM lock"),
            "{:?}",
            p.adjustments
        );
        let p = plan_mine_tune(
            None,
            Some(1942),
            Some(810),
            Some(false),
            true,
            &MineTuneContext::default(),
        );
        assert_eq!(p.mem_clock_mhz, None);
        assert!(
            p.adjustments[0].contains("L2-resident"),
            "{:?}",
            p.adjustments
        );
        let p = plan_mine_tune(None, Some(1942), Some(405), Some(false), true, &l2);
        assert_eq!(p.mem_clock_mhz, None, "405 is never in scope");
        // The display guard still wins.
        let p = plan_mine_tune(None, Some(1942), Some(810), Some(true), true, &l2);
        assert_eq!(p.mem_clock_mhz, None);
        // Autotune off: applied as written either way; the M3 point (`full_clock_lock`, L2
        // shape) is inside autotune's scope, so no info line for it.
        let locked = MineTuneContext {
            full_sm_lock: true,
            l2_resident_shape: true,
            ..Default::default()
        };
        let p = plan_mine_tune(None, Some(1942), Some(810), Some(false), false, &locked);
        assert_eq!(p.mem_clock_mhz, Some(810));
        assert!(
            p.outside_autotune_scope.is_empty(),
            "{:?}",
            p.outside_autotune_scope
        );
        let p = plan_mine_tune(None, Some(1942), Some(810), Some(false), false, &l2);
        assert_eq!(p.mem_clock_mhz, Some(810));
        assert_eq!(p.outside_autotune_scope.len(), 1);
    }

    #[test]
    fn core_clock_lock_key_parses_into_the_override() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("fp8_core_lock_{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "[[pools]]\nurl = \"stratum+tcp://127.0.0.1:3333\"\nwallet = \"prl1test.rig\"\n\n\
             [[gpus]]\ndevice = 0\ncore_clock_mhz = 1942\nfull_clock_lock = true\nmem_clock_mhz = 810\n\n\
             [[gpus]]\ndevice = 1\ncore_clock_mhz = 1942\n",
        )
        .unwrap();
        let loaded = load_config_auto(&path);
        let _ = std::fs::remove_file(&path);
        let LoadedConfig::Unified(file) = loaded.unwrap() else {
            panic!("expected a unified config");
        };
        let devs = vec![
            (0, "00000000:01:00.0".to_string()),
            (1, "00000000:02:00.0".to_string()),
        ];
        let map = build_per_gpu_override_map(
            &devs,
            &file.gpus,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            100,
            0,
            84.0,
        )
        .unwrap();
        assert!(map[&0].core_clock_lock && map[&0].tune_context().full_sm_lock);
        assert!(!map[&1].core_clock_lock, "a cap unless asked");
    }

    /// `[miner].use_vf_profile` (now an alias for `autotune = true`).
    #[test]
    fn old_offset_keys_still_parse_and_600_offset_is_kept() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("fp8_old_keys_{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "[miner]\nuse_vf_profile = true\n\n[[pools]]\nurl = \"stratum+tcp://127.0.0.1:3333\"\nwallet = \"prl1test.rig\"\n\n\
             [[gpus]]\npci_bus_id = \"0000:01:00.0\"\ncore_offset_mhz = 600\nmem_clock_mhz = 810\nallow_unlocked_high_offset = true\n",
        )
        .unwrap();
        let loaded = load_config_auto(&path);
        let _ = std::fs::remove_file(&path);
        let LoadedConfig::Unified(file) = loaded.unwrap() else {
            panic!("expected a unified config");
        };
        assert_eq!(file.miner.use_vf_profile, Some(true));
        assert_eq!(file.miner.autotune, None);
        let devs = vec![(0, "00000000:01:00.0".to_string())];
        let map = build_per_gpu_override_map(
            &devs,
            &file.gpus,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            100,
            0,
            84.0,
        )
        .unwrap();
        assert_eq!(map[&0].core_offset_mhz, Some(600));
        assert_eq!(map[&0].mem_clock_mhz, Some(810));
    }

    /// L3: the new `[miner] autotune` key wins over the legacy `use_vf_profile` when set.
    #[test]
    fn toml_autotune_key_overrides_legacy_use_vf_profile() {
        // The reported case: autotune = false must switch off use_vf_profile = true.
        assert!(!resolve_autotune_enabled(
            false,
            false,
            Some(false),
            Some(true)
        ));
        assert!(resolve_autotune_enabled(
            false,
            false,
            Some(true),
            Some(false)
        ));
        // Legacy key alone still enables autotune (old configs keep working).
        assert!(resolve_autotune_enabled(false, false, None, Some(true)));
        assert!(!resolve_autotune_enabled(false, false, None, None));
        assert!(!resolve_autotune_enabled(false, false, None, Some(false)));
        // An explicit CLI flag wins over the file.
        assert!(resolve_autotune_enabled(true, false, Some(false), None));
        assert!(resolve_autotune_enabled(false, true, Some(false), None));
    }

    /// Track 2A: `--power-save` picks the P3 clock (never P5/P8) and never overrides a memory
    /// lock the user set.
    #[test]
    fn power_save_picks_p3_and_leaves_a_user_memory_lock_alone() {
        // RTX 5090 GDDR7 clocks as NVML lists them.
        let clocks_5090 = [14001, 7001, 3501, 810, 405];
        assert_eq!(plan_power_save_mem_lock(None, &clocks_5090), Some(7001));
        assert_eq!(plan_power_save_mem_lock(Some(14001), &clocks_5090), None);
        assert_eq!(plan_power_save_mem_lock(Some(810), &clocks_5090), None);
        // No clock in the P3 band: nothing to lock (never falls back to P5/P8).
        assert_eq!(plan_power_save_mem_lock(None, &[14001, 810, 405]), None);
        assert_eq!(plan_power_save_mem_lock(None, &[]), None);
    }

    /// Proposal P1: the hooks are a pair of non-empty argv lists, or neither.
    #[test]
    fn power_save_hooks_must_be_set_as_a_non_empty_pair() {
        let parse = |toml_src: &str| -> Result<Option<PowerSaveHooks>> {
            let cfg: MinerConfigFile = toml::from_str(toml_src).unwrap();
            cfg.miner.power_save_hooks()
        };
        assert_eq!(parse("[miner]\npower_save = true\n").unwrap(), None);
        let both = parse(
            "[miner]\npower_save_on_cmd = [\"lact\", \"cli\", \"profile\", \"set\", \"FP8 Efficiency\"]\npower_save_off_cmd = [\"lact\", \"cli\", \"profile\", \"set\", \"UV | OC\"]\n",
        )
        .unwrap()
        .expect("both hooks set");
        assert_eq!(
            both.on_cmd,
            ["lact", "cli", "profile", "set", "FP8 Efficiency"]
        );
        assert_eq!(both.off_cmd, ["lact", "cli", "profile", "set", "UV | OC"]);
        for bad in [
            "[miner]\npower_save_on_cmd = [\"lact\"]\n",
            "[miner]\npower_save_off_cmd = [\"lact\"]\n",
            "[miner]\npower_save_on_cmd = []\npower_save_off_cmd = [\"lact\"]\n",
            "[miner]\npower_save_on_cmd = [\"lact\"]\npower_save_off_cmd = []\n",
            "[miner]\npower_save_on_cmd = [\"\"]\npower_save_off_cmd = [\"lact\"]\n",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        // A bad pair fails the whole config load, not just the feature.
        let dir = std::env::temp_dir().join(format!("fp8-hooks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fp8-miner.toml");
        std::fs::write(&path, "[miner]\npower_save_on_cmd = [\"lact\"]\n").unwrap();
        assert!(load_config_auto(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn power_save_toml_key_parses() {
        let cfg: MinerConfigFile = toml::from_str("[miner]\npower_save = true\n").unwrap();
        assert_eq!(cfg.miner.power_save, Some(true));
    }

    #[test]
    fn step3_legacy_sku_detection_keeps_working_with_profiles_tables() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        for name in [
            "rtx5090.toml",
            "rtx5080.toml",
            "rtx5070ti.toml",
            "rtx5070.toml",
            "rtx5060ti_16gb.toml",
            "rtx5060ti_8gb.toml",
        ] {
            let loaded = load_config_auto(&dir.join(name)).unwrap();
            assert!(
                matches!(loaded, LoadedConfig::LegacySkuPath(_)),
                "{name} must remain a LegacySkuPath"
            );
        }
    }

    #[test]
    fn step3_profile_selection_precedence_fallbacks_and_no_clamp_plan() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let load = |f: &str| SkuProfile::from_toml_file(dir.join(f)).unwrap();
        let sku70 = load("rtx5070ti.toml");
        let sku60 = load("rtx5060ti_8gb.toml");
        let sku90 = load("rtx5090.toml");
        let sku80 = load("rtx5080.toml");

        // 1. balanced vs balanced-uv: voltage ONLY in -uv.
        let stock =
            resolve_profile_overrides(&sku70, "balanced", &PerGpuOverride::default()).unwrap();
        assert_eq!(stock.overrides.core_clock_mhz, Some(2392));
        assert!(stock.overrides.core_clock_lock);
        assert_eq!(stock.overrides.core_offset_mhz, Some(1000));
        assert_eq!(stock.overrides.mem_clock_mhz, Some(7001));
        assert_eq!(stock.overrides.power_limit_w, Some(250));
        assert_eq!(stock.overrides.core_voltage_mv, None);
        assert!(!stock.profile_supplied_undervolt);

        let uv =
            resolve_profile_overrides(&sku70, "balanced-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(uv.overrides.core_voltage_mv, Some(760));
        assert!(uv.profile_supplied_undervolt);
        assert!(
            uv.notes[0].contains("profile balanced-uv (rtx5070ti):"),
            "{:?}",
            uv.notes
        );
        assert!(uv.notes[0].contains("760 mV"), "{:?}", uv.notes);

        // 2. Unknown name lists available profiles.
        let err = format!(
            "{:#}",
            resolve_profile_overrides(&sku90, "turbo", &PerGpuOverride::default()).unwrap_err()
        );
        assert!(
            err.contains("available:") && err.contains("max") && err.contains("balanced-uv"),
            "{err}"
        );
        let err_bad = format!(
            "{:#}",
            resolve_profile_overrides(&sku70, "turbo", &PerGpuOverride::default()).unwrap_err()
        );
        assert!(
            err_bad.contains("available:") && err_bad.contains("eco-uv"),
            "{err_bad}"
        );

        // 3. Card with no profile table (5080) -> no tune + note.
        let no_tbl =
            resolve_profile_overrides(&sku80, "balanced-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(no_tbl.overrides.core_clock_mhz, None);
        assert_eq!(no_tbl.overrides.core_voltage_mv, None);
        assert!(no_tbl.geometry.is_none());
        assert!(
            no_tbl.notes[0].contains("no tested profile table"),
            "{:?}",
            no_tbl.notes
        );

        // 4. RTX 5060 Ti max (stock 2900) vs max-uv (Capped Max 2600 / 900 mV) + eco-uv (760 mV)
        //    + balanced / balanced-uv (mem 810), plus synthetic stock-only `-uv` fallback.
        let max60_stock =
            resolve_profile_overrides(&sku60, "max", &PerGpuOverride::default()).unwrap();
        assert_eq!(max60_stock.overrides.core_clock_mhz, Some(2900));
        assert_eq!(max60_stock.overrides.core_offset_mhz, Some(0));
        assert_eq!(max60_stock.overrides.mem_clock_mhz, Some(14001));
        assert_eq!(max60_stock.overrides.core_voltage_mv, None);
        assert!(!max60_stock.profile_supplied_undervolt);

        let max60_uv =
            resolve_profile_overrides(&sku60, "max-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(max60_uv.overrides.core_clock_mhz, Some(2600));
        assert_eq!(max60_uv.overrides.core_offset_mhz, Some(0));
        assert_eq!(max60_uv.overrides.mem_clock_mhz, Some(14001));
        assert_eq!(max60_uv.overrides.power_limit_w, Some(206));
        assert_eq!(max60_uv.overrides.core_voltage_mv, Some(900));
        assert!(max60_uv.profile_supplied_undervolt);

        let eco60_uv =
            resolve_profile_overrides(&sku60, "eco-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(eco60_uv.overrides.core_clock_mhz, Some(1935));
        assert_eq!(eco60_uv.overrides.mem_clock_mhz, Some(810));
        assert_eq!(eco60_uv.overrides.core_voltage_mv, Some(760));
        assert!(eco60_uv.profile_supplied_undervolt);

        for p_name in ["balanced", "balanced-uv"] {
            let bal60 =
                resolve_profile_overrides(&sku60, p_name, &PerGpuOverride::default()).unwrap();
            assert_eq!(bal60.overrides.core_clock_mhz, Some(2450));
            assert_eq!(bal60.overrides.mem_clock_mhz, Some(810));
            assert_eq!(
                bal60.overrides.core_voltage_mv,
                if p_name == "balanced-uv" {
                    Some(900)
                } else {
                    None
                }
            );
        }

        // RTX 5070 Ti max & max-uv: mem 810.
        for p_name in ["max", "max-uv"] {
            let max70 =
                resolve_profile_overrides(&sku70, p_name, &PerGpuOverride::default()).unwrap();
            assert_eq!(max70.overrides.core_clock_mhz, Some(2550));
            assert_eq!(max70.overrides.mem_clock_mhz, Some(810));
            assert_eq!(
                max70.overrides.core_voltage_mv,
                if p_name == "max-uv" { Some(820) } else { None }
            );
        }

        // RTX 5090 balanced-uv (775 mV) & max-uv (770 mV).
        let bal90_uv =
            resolve_profile_overrides(&sku90, "balanced-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(bal90_uv.overrides.core_voltage_mv, Some(775));
        let max90_uv =
            resolve_profile_overrides(&sku90, "max-uv", &PerGpuOverride::default()).unwrap();
        assert_eq!(max90_uv.overrides.core_voltage_mv, Some(770));

        // `-uv` on a profile without `undervolt_mv` -> stock + note.
        let mut stock_only_sku = sku60.clone();
        stock_only_sku.profiles[0].undervolt_mv = None;
        stock_only_sku.profiles[0].undervolt_core_clock_mhz = None;
        let fallback_uv =
            resolve_profile_overrides(&stock_only_sku, "max-uv", &PerGpuOverride::default())
                .unwrap();
        assert_eq!(fallback_uv.overrides.core_clock_mhz, Some(2900));
        assert_eq!(fallback_uv.overrides.core_voltage_mv, None);
        assert!(!fallback_uv.profile_supplied_undervolt);
        assert!(
            fallback_uv
                .notes
                .iter()
                .any(|n| n.contains("stock voltage")),
            "{:?}",
            fallback_uv.notes
        );

        // 5. Field-by-field precedence: user overrides win and are logged.
        let user_ov = PerGpuOverride {
            mem_clock_mhz: Some(810),
            power_limit_w: Some(260),
            ..Default::default()
        };
        let merged = resolve_profile_overrides(&sku70, "balanced-uv", &user_ov).unwrap();
        assert_eq!(merged.overrides.core_clock_mhz, Some(2392));
        assert_eq!(merged.overrides.core_offset_mhz, Some(1000));
        assert_eq!(merged.overrides.mem_clock_mhz, Some(810));
        assert_eq!(merged.overrides.power_limit_w, Some(260));
        assert_eq!(merged.overrides.core_voltage_mv, Some(760));
        assert!(
            merged.notes[0].contains("overridden by you: mem 810, PL 260 W"),
            "{:?}",
            merged.notes
        );

        // 6. --profile + --autotune is refused in v1.
        assert!(validate_profile_vs_autotune(Some("balanced"), true).is_err());
        assert!(validate_profile_vs_autotune(Some("balanced"), false).is_ok());
        assert!(validate_profile_vs_autotune(None, true).is_ok());

        // 7. plan_mine_tune with autotune off returns profile values unchanged (no clamp)
        //    and emits the outside_autotune_scope info line (e.g. +1000 MHz offset, mem 810).
        let p90 = resolve_profile_overrides(&sku90, "max-uv", &PerGpuOverride::default()).unwrap();
        let tune = plan_mine_tune(
            p90.overrides.core_offset_mhz,
            p90.overrides.core_clock_mhz,
            p90.overrides.mem_clock_mhz,
            Some(false),
            false,
            &p90.overrides.tune_context(),
        );
        assert_eq!(p90.overrides.core_clock_mhz, Some(2340));
        assert_eq!(tune.core_offset_mhz, Some(1000));
        assert_eq!(tune.mem_clock_mhz, Some(810));
        assert!(tune.adjustments.is_empty());
        assert!(!tune.outside_autotune_scope.is_empty());
    }
}

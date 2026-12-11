//! Hardware SKU configuration profiles (`configs/*.toml`).

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use zk_pow::v4::api::layout::check_lottery_layout;

/// Allowed operating profile names in SKU TOMLs (`[[profiles]]`).
pub const ALLOWED_PROFILE_NAMES: &[&str] = &["max", "balanced", "efficiency", "eco"];

/// Minimum allowed `undervolt_mv` in SKU `[[profiles]]` (matches `core_voltage`).
pub const PROFILE_MIN_UNDERVOLT_MV: u32 = 650;
/// Maximum allowed `undervolt_mv` in SKU `[[profiles]]` (matches `core_voltage`).
pub const PROFILE_MAX_UNDERVOLT_MV: u32 = 900;

fn default_profile_geometry() -> String {
    "default".to_string()
}

/// Informational expected performance/power snapshot recorded alongside a tested profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileExpect {
    #[serde(default)]
    pub th_s: Option<f64>,
    #[serde(default)]
    pub w: Option<f64>,
    #[serde(default)]
    pub uv: bool,
    /// Optional stock-variant expected Pearl TH/s when measured alongside `-uv`.
    #[serde(default)]
    pub stock_th_s: Option<f64>,
    /// Optional stock-variant expected Avg W when measured alongside `-uv`.
    #[serde(default)]
    pub stock_w: Option<f64>,
}

/// Tested operating profile (`[[profiles]]` entry in `configs/rtx*.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatingProfile {
    pub name: String,
    /// Written as a full SM clock lock (`core_clock_lock = true` is implied and required).
    pub core_clock_mhz: u32,
    /// Optional SM clock lock override (MHz) used only by the `<name>-uv` variant
    /// (e.g. RTX 5060 Ti Capped Max rule: stock `max` is 2900 MHz, `max-uv` is 2600 MHz / 900 mV).
    /// Falls back to `core_clock_mhz` when omitted.
    #[serde(default)]
    pub undervolt_core_clock_mhz: Option<u32>,
    #[serde(default)]
    pub core_offset_mhz: i32,
    /// Memory clock lock in MHz (`0` = leave memory clock unchanged).
    #[serde(default)]
    pub mem_clock_mhz: u32,
    /// Optional power limit in W (omit to leave power limit unchanged).
    #[serde(default)]
    pub power_limit_w: Option<u32>,
    /// `"efficiency"` (the `--preset efficiency` shape) or `"default"`.
    #[serde(default = "default_profile_geometry")]
    pub geometry: String,
    /// Used only by the opt-in `<name>-uv` variant; omitted when stock-only.
    #[serde(default)]
    pub undervolt_mv: Option<u32>,
    #[serde(default)]
    pub evidence: Option<String>,
    #[serde(default)]
    pub expect: Option<ProfileExpect>,
}

/// Hard VRAM cap for RTX 5060 Ti 8 GB safety (6.5 GiB headroom boundary, 6.2 GiB target).
pub const PROFILE_8GB_MAX_VRAM_MB: usize = 6400;

/// Anti-aliasing L2 arena padding (`2 * 192 KiB`) plus rank-32 E/F noise (~256 KiB)
/// subtracted from non-persisting L2 headroom when classifying dual-pool residency tiers.
pub const L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES: usize = (384 + 256) * 1024;

/// Dual-pool L2 cache residency tier for a `(M, N, K)` FP8 working set on Blackwell `sm_120`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2ResidencyTier {
    /// Both `B_fp8` and double-buffered `A_fp8[0..1]` (+ pads) fit inside the 62.5% persisting L2 cap.
    FullAb,
    /// `B_fp8` fits in right-sized persisting L2 and `2 * A_fp8 + 640 KiB <= L_non` (both A slots resident).
    TierS,
    /// `B_fp8` fits in persisting L2 and active `A_fp8 + 640 KiB <= 0.85 * L_non` (`evict_first` protects active A).
    TierA,
    /// Active `A_fp8` or `B_fp8` spills to GDDR7.
    TierB,
}

/// Per-GPU architecture and working-set configuration loaded from TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkuProfile {
    pub name: String,
    pub sm_count: u32,
    pub l2_cache_mb: u32,
    pub vram_budget_mb: usize,
    pub blocks_per_sm: u32,
    pub swizzle_group: u32,
    pub default_m: usize,
    pub default_n: usize,
    pub default_k: usize,
    pub lottery_h: usize,
    pub lottery_w: usize,
    /// Optional tested operating profiles (`[[profiles]]`) for `--profile <name>[-uv]`.
    #[serde(default)]
    pub profiles: Vec<OperatingProfile>,
}

impl SkuProfile {
    /// Load and validate a SKU profile from a TOML file.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let raw = std::fs::read_to_string(path_ref)
            .with_context(|| format!("failed to read SKU profile {}", path_ref.display()))?;
        Self::from_toml_str(&raw)
            .with_context(|| format!("invalid SKU profile {}", path_ref.display()))
    }

    /// Parse and validate a SKU profile from a TOML string.
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let profile: Self = toml::from_str(raw)?;
        profile.validate()?;
        Ok(profile)
    }

    /// Compute the exact number of bytes required for a chunked BLAKE3 Merkle tree buffer.
    pub fn merkle_tree_bytes(raw_bytes: usize, chunk_len: usize) -> usize {
        if raw_bytes == 0 {
            return 32;
        }
        let mut level_len = raw_bytes.div_ceil(chunk_len);
        let mut total_nodes = 0usize;
        if level_len == 1 {
            return 32;
        }
        while level_len > 1 {
            total_nodes += level_len;
            level_len = level_len.div_ceil(2);
        }
        total_nodes += 1; // root node
        total_nodes * 32
    }

    /// Estimate the static Phase 2 GPU VRAM working set in bytes (single-buffered `B`,
    /// `A_int8_base`, and `A_scales`, double-buffered `A_fp8` + `A_val_tree` + `leaf0`,
    /// and rank-32 noise factors; zero `C`, zero per-row norm buffers).
    pub fn estimated_double_buffer_bytes(&self) -> usize {
        const RANK: usize = 32;
        const CHUNK_LEN: usize = 1024;
        let m = self.default_m;
        let n = self.default_n;
        let k = self.default_k;

        let a_val = m * k;
        let b_val = n * k;
        let a_scales = 2 * (a_val / 8);
        let b_scales = 2 * (b_val / 8);

        let single_b = b_val
            + b_scales
            + Self::merkle_tree_bytes(b_val, CHUNK_LEN)
            + Self::merkle_tree_bytes(b_scales, CHUNK_LEN)
            + (n + k + k) * RANK
            + b_val;

        let single_a_base = a_val + a_scales + Self::merkle_tree_bytes(a_scales, CHUNK_LEN);

        let per_slot_a = CHUNK_LEN + Self::merkle_tree_bytes(a_val, CHUNK_LEN) + m * RANK + a_val;

        single_b + single_a_base + 2 * per_slot_a
    }

    /// Classifies dual-pool L2 residency for `(m, n, k)` given total `l2_bytes`,
    /// strictly subtracting `384 KiB` (`2 * 192 KiB` anti-aliasing pads) + `256 KiB` (`E/F`)
    /// from the non-persisting pool headroom.
    pub fn classify_l2_residency(m: usize, n: usize, k: usize, l2_bytes: usize) -> L2ResidencyTier {
        const MIB: usize = 1024 * 1024;
        let persist_max = (l2_bytes * 5) / 8; // 62.5% hardware cap on sm_120
        let a1 = m * k;
        let b = n * k;
        let ab_span = b + 2 * a1 + 384 * 1024;
        if ab_span <= persist_max {
            return L2ResidencyTier::FullAb;
        }
        let b_target = (b + 2 * MIB).div_ceil(MIB) * MIB;
        let p_set = b_target.min(persist_max);
        let l_non = l2_bytes.saturating_sub(p_set);
        if b <= persist_max && 2 * a1 + L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES <= l_non {
            L2ResidencyTier::TierS
        } else if b <= persist_max && (a1 + L2_ARENA_PAD_AND_EF_OVERHEAD_BYTES) * 100 <= l_non * 85
        {
            L2ResidencyTier::TierA
        } else {
            L2ResidencyTier::TierB
        }
    }

    /// Looks up a base operating profile by name (`max`, `balanced`, `efficiency`, `eco`).
    pub fn find_profile(&self, base_name: &str) -> Option<&OperatingProfile> {
        self.profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(base_name))
    }

    /// Lists all selectable profile names for this SKU (base names plus `<name>-uv` where supported).
    pub fn available_profile_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.profiles.len() * 2);
        for p in &self.profiles {
            out.push(p.name.clone());
            if p.undervolt_mv.is_some() {
                out.push(format!("{}-uv", p.name));
            }
        }
        out
    }

    /// Validates hardware bounds, lottery tile envelope, VRAM budget safety, and `[[profiles]]`.
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.name.trim().is_empty(), "profile name cannot be empty");
        ensure!(self.sm_count > 0, "sm_count must be > 0");
        ensure!(self.l2_cache_mb > 0, "l2_cache_mb must be > 0");
        ensure!(self.vram_budget_mb >= 512, "vram_budget_mb too small");
        ensure!(
            self.blocks_per_sm <= 4,
            "blocks_per_sm={} must be <= 4 (0 = dynamic)",
            self.blocks_per_sm
        );
        ensure!(self.swizzle_group >= 1, "swizzle_group must be >= 1");
        ensure!(
            self.default_k >= 1024 && self.default_k <= 65536 && self.default_k.is_multiple_of(32),
            "default_k={} must be in [1024, 65536] and divisible by 32",
            self.default_k
        );
        ensure!(
            self.default_m > 0
                && self.default_m <= (1 << 24)
                && self.default_n > 0
                && self.default_n <= (1 << 24)
                && self.default_m.is_multiple_of(self.lottery_h)
                && self.default_n.is_multiple_of(self.lottery_w),
            "default M/N ({}, {}) must be in 1..={} and multiples of lottery tile ({}, {})",
            self.default_m,
            self.default_n,
            1usize << 24,
            self.lottery_h,
            self.lottery_w
        );
        check_lottery_layout(self.lottery_h, self.lottery_w)?;

        let lower_name = self.name.to_ascii_lowercase();
        if lower_name.contains("5060") && lower_name.contains("8gb") {
            ensure!(
                self.vram_budget_mb <= PROFILE_8GB_MAX_VRAM_MB,
                "8GB profile {} exceeds {} MB safety ceiling: {}",
                self.name,
                PROFILE_8GB_MAX_VRAM_MB,
                self.vram_budget_mb
            );
        }
        let est_mb = self.estimated_double_buffer_bytes().div_ceil(1024 * 1024);
        ensure!(
            est_mb <= self.vram_budget_mb,
            "estimated double-buffer footprint ({est_mb} MiB) exceeds vram_budget_mb ({} MiB)",
            self.vram_budget_mb
        );

        let is_gb206 = lower_name.contains("5060");
        let mut seen_names: HashSet<String> = HashSet::new();
        for p in &self.profiles {
            ensure!(
                ALLOWED_PROFILE_NAMES.contains(&p.name.as_str()),
                "SKU {} profile '{}' is not one of the allowed names {:?}",
                self.name,
                p.name,
                ALLOWED_PROFILE_NAMES
            );
            ensure!(
                seen_names.insert(p.name.clone()),
                "SKU {} has duplicate profile name '{}'",
                self.name,
                p.name
            );
            ensure!(
                p.core_clock_mhz > 0,
                "SKU {} profile '{}' must have core_clock_mhz > 0 (full lock required)",
                self.name,
                p.name
            );
            if let Some(uv_clk) = p.undervolt_core_clock_mhz {
                ensure!(
                    uv_clk > 0,
                    "SKU {} profile '{}' undervolt_core_clock_mhz must be > 0 when set",
                    self.name,
                    p.name
                );
                ensure!(
                    p.undervolt_mv.is_some(),
                    "SKU {} profile '{}' sets undervolt_core_clock_mhz={} without undervolt_mv",
                    self.name,
                    p.name,
                    uv_clk
                );
            }
            ensure!(
                matches!(p.geometry.as_str(), "default" | "efficiency"),
                "SKU {} profile '{}' has invalid geometry '{}' (expected \"default\" or \"efficiency\")",
                self.name,
                p.name,
                p.geometry
            );
            if let Some(pl) = p.power_limit_w {
                ensure!(
                    pl > 0,
                    "SKU {} profile '{}' power_limit_w must be > 0 when set",
                    self.name,
                    p.name
                );
            }
            if let Some(mv) = p.undervolt_mv {
                ensure!(
                    (PROFILE_MIN_UNDERVOLT_MV..=PROFILE_MAX_UNDERVOLT_MV).contains(&mv),
                    "SKU {} profile '{}' undervolt_mv={} out of allowed range {}..={}",
                    self.name,
                    p.name,
                    mv,
                    PROFILE_MIN_UNDERVOLT_MV,
                    PROFILE_MAX_UNDERVOLT_MV
                );
                if is_gb206 {
                    ensure!(
                        p.core_offset_mhz == 0,
                        "SKU {} (GB206) profile '{}' has core_offset_mhz={} with undervolt_mv={} mV; core_offset_mhz must be 0 on GB206 (OQ-054)",
                        self.name,
                        p.name,
                        p.core_offset_mhz,
                        mv
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn repo_configs_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs")
    }

    #[test]
    fn repo_sku_configs_parse_and_validate() {
        let dir = repo_configs_dir();
        let mut parsed: HashMap<String, SkuProfile> = HashMap::new();
        for entry in std::fs::read_dir(&dir).expect("read configs directory") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let profile = SkuProfile::from_toml_file(&path)
                .unwrap_or_else(|e| panic!("failed validating {}: {e:#}", path.display()));
            parsed.insert(profile.name.clone(), profile);
        }

        assert!(
            parsed.len() >= 6,
            "expected at least 6 SKU TOMLs in configs/, found {}",
            parsed.len()
        );

        for (name, expected_sms, expected_l2, expected_swz, expected_vram) in [
            ("rtx5090", 170, 96, 5, 24576),
            ("rtx5080", 84, 64, 7, 12288),
            ("rtx5070ti", 70, 48, 7, 12288),
            ("rtx5070", 48, 48, 6, 9216),
            ("rtx5060ti_16gb", 36, 32, 6, 12288),
            ("rtx5060ti_8gb", 36, 32, 6, 6144),
        ] {
            let p = parsed
                .get(name)
                .unwrap_or_else(|| panic!("missing expected SKU profile '{name}'"));
            assert_eq!(p.sm_count, expected_sms, "sm_count mismatch for {name}");
            assert_eq!(
                p.l2_cache_mb, expected_l2,
                "l2_cache_mb mismatch for {name}"
            );
            assert_eq!(
                p.swizzle_group, expected_swz,
                "swizzle_group mismatch for {name}"
            );
            assert_eq!(
                p.vram_budget_mb, expected_vram,
                "vram_budget_mb mismatch for {name}"
            );
            let tier = SkuProfile::classify_l2_residency(
                p.default_m,
                p.default_n,
                p.default_k,
                (p.l2_cache_mb as usize) * 1024 * 1024,
            );
            assert!(
                matches!(
                    tier,
                    L2ResidencyTier::FullAb | L2ResidencyTier::TierS | L2ResidencyTier::TierA
                ),
                "SKU {name} default {}x{}x{} unexpectedly fell into {tier:?}",
                p.default_m,
                p.default_n,
                p.default_k
            );
        }
    }

    #[test]
    fn vram_8gb_guard_allows_5060ti_16gb_and_blocks_oversized_8gb() {
        let ok_16gb = r#"
name = "rtx5060ti_16gb"
sm_count = 36
l2_cache_mb = 32
vram_budget_mb = 12288
blocks_per_sm = 2
swizzle_group = 6
default_m = 2048
default_n = 6912
default_k = 2048
lottery_h = 16
lottery_w = 32
"#;
        assert!(SkuProfile::from_toml_str(ok_16gb).is_ok());

        let bad_8gb = r#"
name = "rtx5060ti_8gb"
sm_count = 36
l2_cache_mb = 32
vram_budget_mb = 8192
blocks_per_sm = 2
swizzle_group = 6
default_m = 2048
default_n = 6912
default_k = 2048
lottery_h = 16
lottery_w = 32
"#;
        assert!(SkuProfile::from_toml_str(bad_8gb).is_err());
    }

    #[test]
    fn golden_embedded_profiles_match_tested_tables() {
        let dir = repo_configs_dir();
        let load = |file: &str| SkuProfile::from_toml_file(dir.join(file)).unwrap();

        // 5080 and 5070 have no profile table.
        assert!(load("rtx5080.toml").profiles.is_empty());
        assert!(load("rtx5070.toml").profiles.is_empty());

        // RTX 5090 (4 profiles, PL unset; B12b max-uv 770 / balanced-uv 775 / efficiency-uv 690,
        // eco-uv 680 at 1200 MHz).
        let p90 = load("rtx5090.toml");
        assert_eq!(p90.profiles.len(), 4);
        let expected_90 = [
            (
                "max",
                2340u32,
                None,
                1000i32,
                810u32,
                None,
                "efficiency",
                Some(770u32),
            ),
            (
                "balanced",
                1942,
                None,
                900,
                810,
                None,
                "efficiency",
                Some(775),
            ),
            (
                "efficiency",
                1717,
                None,
                1000,
                810,
                None,
                "efficiency",
                Some(690),
            ),
            ("eco", 1200, None, 800, 810, None, "efficiency", Some(680)),
        ];
        for (name, clk, uv_clk, off, mem, pl, geom, uv) in expected_90 {
            let entry = p90.find_profile(name).expect(name);
            assert_eq!(entry.core_clock_mhz, clk, "5090 {name} clock");
            assert_eq!(
                entry.undervolt_core_clock_mhz, uv_clk,
                "5090 {name} uv_clock"
            );
            assert_eq!(entry.core_offset_mhz, off, "5090 {name} offset");
            assert_eq!(entry.mem_clock_mhz, mem, "5090 {name} mem");
            assert_eq!(entry.power_limit_w, pl, "5090 {name} pl");
            assert_eq!(entry.geometry, geom, "5090 {name} geom");
            assert_eq!(entry.undervolt_mv, uv, "5090 {name} uv");
        }
        assert!(p90.find_profile("eco").is_some());

        // RTX 5070 Ti (4 profiles, +1000 offset, efficiency geometry; B12b max/max-uv mem 810).
        let p70 = load("rtx5070ti.toml");
        assert_eq!(p70.profiles.len(), 4);
        let expected_70 = [
            (
                "max",
                2550u32,
                None,
                1000i32,
                810u32,
                Some(267u32),
                "efficiency",
                Some(820u32),
            ),
            (
                "balanced",
                2392,
                None,
                1000,
                7001,
                Some(250),
                "efficiency",
                Some(760),
            ),
            (
                "efficiency",
                2100,
                None,
                1000,
                7001,
                Some(250),
                "efficiency",
                Some(740),
            ),
            (
                "eco",
                1800,
                None,
                1000,
                7001,
                Some(250),
                "efficiency",
                Some(720),
            ),
        ];
        for (name, clk, uv_clk, off, mem, pl, geom, uv) in expected_70 {
            let entry = p70.find_profile(name).expect(name);
            assert_eq!(entry.core_clock_mhz, clk, "5070ti {name} clock");
            assert_eq!(
                entry.undervolt_core_clock_mhz, uv_clk,
                "5070ti {name} uv_clock"
            );
            assert_eq!(entry.core_offset_mhz, off, "5070ti {name} offset");
            assert_eq!(entry.mem_clock_mhz, mem, "5070ti {name} mem");
            assert_eq!(entry.power_limit_w, pl, "5070ti {name} pl");
            assert_eq!(entry.geometry, geom, "5070ti {name} geom");
            assert_eq!(entry.undervolt_mv, uv, "5070ti {name} uv");
        }

        // RTX 5060 Ti 8 GB and 16 GB (B12b: max-uv 2600/900, balanced mem 810, eco-uv 760).
        for file in ["rtx5060ti_8gb.toml", "rtx5060ti_16gb.toml"] {
            let p60 = load(file);
            assert_eq!(p60.profiles.len(), 4, "{file}");
            let expected_60 = [
                (
                    "max",
                    2900u32,
                    Some(2600u32),
                    0i32,
                    14001u32,
                    Some(206u32),
                    "efficiency",
                    Some(900u32),
                ),
                (
                    "balanced",
                    2450,
                    None,
                    0,
                    810,
                    Some(206),
                    "efficiency",
                    Some(900u32),
                ),
                (
                    "efficiency",
                    2300,
                    None,
                    0,
                    14001,
                    Some(206),
                    "efficiency",
                    Some(840),
                ),
                ("eco", 1935, None, 0, 810, Some(150), "default", Some(760)),
            ];
            for (name, clk, uv_clk, off, mem, pl, geom, uv) in expected_60 {
                let entry = p60.find_profile(name).expect(name);
                assert_eq!(entry.core_clock_mhz, clk, "{file} {name} clock");
                assert_eq!(
                    entry.undervolt_core_clock_mhz, uv_clk,
                    "{file} {name} uv_clock"
                );
                assert_eq!(entry.core_offset_mhz, off, "{file} {name} offset");
                assert_eq!(entry.mem_clock_mhz, mem, "{file} {name} mem");
                assert_eq!(entry.power_limit_w, pl, "{file} {name} pl");
                assert_eq!(entry.geometry, geom, "{file} {name} geom");
                assert_eq!(entry.undervolt_mv, uv, "{file} {name} uv");
            }
        }
    }

    #[test]
    fn profile_validation_rejects_duplicates_unknown_names_bad_mv_and_gb206_offset() {
        let base_60 = r#"
name = "rtx5060ti_8gb"
sm_count = 36
l2_cache_mb = 32
vram_budget_mb = 6144
blocks_per_sm = 1
swizzle_group = 6
default_m = 1536
default_n = 3840
default_k = 5120
lottery_h = 16
lottery_w = 32
"#;
        // Duplicate profile name -> Err
        let dup = format!(
            "{base_60}\n[[profiles]]\nname = \"balanced\"\ncore_clock_mhz = 2450\n[[profiles]]\nname = \"balanced\"\ncore_clock_mhz = 2300\n"
        );
        assert!(SkuProfile::from_toml_str(&dup).is_err());

        // Unknown profile name -> Err
        let unknown = format!("{base_60}\n[[profiles]]\nname = \"turbo\"\ncore_clock_mhz = 2450\n");
        assert!(SkuProfile::from_toml_str(&unknown).is_err());

        // undervolt_mv out of range (below 650 / above 900) -> Err
        let low_mv = format!(
            "{base_60}\n[[profiles]]\nname = \"eco\"\ncore_clock_mhz = 1935\nundervolt_mv = 640\n"
        );
        let high_mv = format!(
            "{base_60}\n[[profiles]]\nname = \"balanced\"\ncore_clock_mhz = 2450\nundervolt_mv = 910\n"
        );
        assert!(SkuProfile::from_toml_str(&low_mv).is_err());
        assert!(SkuProfile::from_toml_str(&high_mv).is_err());

        // GB206 entry with core_offset_mhz > 0 and undervolt_mv set -> Err
        let gb206_off = format!(
            "{base_60}\n[[profiles]]\nname = \"efficiency\"\ncore_clock_mhz = 2300\ncore_offset_mhz = 100\nundervolt_mv = 840\n"
        );
        assert!(SkuProfile::from_toml_str(&gb206_off).is_err());

        // GB206 entry with offset 0 and valid undervolt_mv -> Ok
        let gb206_ok = format!(
            "{base_60}\n[[profiles]]\nname = \"efficiency\"\ncore_clock_mhz = 2300\ncore_offset_mhz = 0\nundervolt_mv = 840\n"
        );
        assert!(SkuProfile::from_toml_str(&gb206_ok).is_ok());

        // undervolt_core_clock_mhz == 0 or without undervolt_mv -> Err
        let uv_clk_zero = format!(
            "{base_60}\n[[profiles]]\nname = \"max\"\ncore_clock_mhz = 2900\nundervolt_core_clock_mhz = 0\nundervolt_mv = 900\n"
        );
        let uv_clk_no_uv = format!(
            "{base_60}\n[[profiles]]\nname = \"max\"\ncore_clock_mhz = 2900\nundervolt_core_clock_mhz = 2600\n"
        );
        assert!(SkuProfile::from_toml_str(&uv_clk_zero).is_err());
        assert!(SkuProfile::from_toml_str(&uv_clk_no_uv).is_err());
    }
}

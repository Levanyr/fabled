//! Clean-room low-toggle ("eco") operand generator for Pearl Certificate v4 (B13).
//!
//! Eco operands are opt-in (`--operands eco`, OFF by default; stock random-like
//! orthogonal operands remain the default and fallback). Every row of a side has
//! identical clean magnitudes and uniform unit per-block BF16 scales (`0x3F80 = 1.0`),
//! while per-job 256-bit seed flips (in columns `256..768`) and per-round 64-bit
//! row-0 nonce flips (in columns `0..128` of A row 0) ensure every job, card/rig,
//! and round explores an independent ticket space.
//!
//! Layout per row of length `k` (`1024 <= k <= 65536`, `k % 32 == 0`):
//! - Cols `0..128` (64 pairs): bulk magnitude `ECO_BULK` (`4`). On A row 0, pair `p`
//!   (`2p, 2p+1`) is negated when bit `p` of `round_nonce` is 1.
//! - Cols `128..132` (anchor quad):
//!   - Side A: `[+ECO_ANCHOR, +ECO_BULK, +ECO_BULK, +ECO_BULK]`
//!   - Side B: `[+ECO_BULK, -ECO_BULK, -ECO_ANCHOR, +ECO_BULK]`
//!
//!   Anchors sit on distinct columns (`128` vs `130`), avoiding any anchor-by-anchor
//!   product, and the 4-column clean dot product cancels identically to zero.
//! - Cols `132..256`: bulk (`A: +4, +4`; `B: +4, -4`).
//! - Cols `256..768` (256 pairs): bulk magnitude with 256-bit seed sign flips —
//!   pair `p` (`256 + 2p, 256 + 2p + 1`) is negated when bit `p` of `eco_seed` is 1.
//! - Cols `768..(k - n_shoulders)`: bulk (`A: +4, +4`; `B: +4, -4`).
//! - Cols `(k - n_shoulders)..k`: shoulder magnitude `ECO_SHOULDER` (`20`), with
//!   `A: +20, +20` and `B: +20, -20`. `n_shoulders` is a multiple of 16 chosen from
//!   `k` so every valid `k` holds `l2` in a tight, high-margin band for Checks 1–4.
//!
//! Because every pair `(2p, 2p+1)` cancels cleanly (`A[2p]*B[2p] + A[2p+1]*B[2p+1] == 0`),
//! and the anchor quad cancels identically, the clean dot product over every K32 block
//! is identically zero for every seed and every 64-bit round nonce.

use anyhow::{Result, ensure};
use pearl_blake3::blake3_digest;
use serde::{Deserialize, Serialize};
use zk_pow::v4::api::{
    prequant::{BLOCK_SIZE, exact_norms},
    primitives::Hash256,
};

/// Operand generation mode (`stock` is default; `eco` is opt-in).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OperandMode {
    #[default]
    Stock,
    /// `eco`: picks the best measured layout for the die when the pipeline starts (B15: eco v2 on GB203 /
    /// GB206 and smaller, eco v1 on GB202 / RTX 5090 until eco v2 is measured there), see
    /// [`OperandMode::resolve_for_sm_count`].
    Eco,
    /// `eco1`: always the B13 eco v1 layout.
    Eco1,
    /// B15: eco v2, the clean layout published by Cyberminer (MIT; THIRD_PARTY_NOTICES.md), see [`eco2_elem`].
    Eco2,
}

/// Clean eco layout: v1 (B13, clean dot product cancels to 0) or v2 (Cyberminer's DC-anchored layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcoPattern {
    V1,
    V2,
}

impl OperandMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Eco => "eco",
            Self::Eco1 => "eco1",
            Self::Eco2 => "eco2",
        }
    }

    pub const fn is_eco(self) -> bool {
        matches!(self, Self::Eco | Self::Eco1 | Self::Eco2)
    }

    /// Resolves `eco` to a concrete layout for a die with `sm_count` SMs: eco v1 on GB202 (>= 128 SMs, RTX 5090;
    /// eco v2 not measured there yet), eco v2 elsewhere (B15: +4.9 % / +6.1 % TH/W over eco v1 on the RTX
    /// 5070 Ti / 5060 Ti). Other modes are returned unchanged.
    pub const fn resolve_for_sm_count(self, sm_count: i32) -> Self {
        match self {
            Self::Eco if sm_count >= 128 => Self::Eco1,
            Self::Eco => Self::Eco2,
            other => other,
        }
    }

    /// The eco layout of this mode (`None` for stock).
    pub const fn eco_pattern(self) -> Option<EcoPattern> {
        match self {
            Self::Stock => None,
            Self::Eco | Self::Eco1 => Some(EcoPattern::V1),
            Self::Eco2 => Some(EcoPattern::V2),
        }
    }

    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Stock => 0,
            Self::Eco | Self::Eco1 => 1,
            Self::Eco2 => 2,
        }
    }
}

impl std::fmt::Display for OperandMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for OperandMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stock" => Ok(Self::Stock),
            "eco" => Ok(Self::Eco),
            "eco1" => Ok(Self::Eco1),
            "eco2" => Ok(Self::Eco2),
            other => {
                anyhow::bail!(
                    "invalid operands mode '{other}' (expected 'stock', 'eco', 'eco1' or 'eco2')"
                )
            }
        }
    }
}

/// Clean int8 anchor magnitude (1 entry per row: col 128 on A, col 130 on B).
pub const ECO_ANCHOR: i8 = 122;
/// Clean int8 bulk magnitude (~93–97% of every row).
pub const ECO_BULK: i8 = 4;
/// Clean int8 shoulder magnitude (tail block `[k - n_shoulders, k)`).
pub const ECO_SHOULDER: i8 = 20;
/// Start column of the 256-pair (512-column) per-job seed sign-flip window.
pub const ECO_SEED_COL_START: usize = 256;
/// End column (exclusive) of the 256-pair seed sign-flip window (`256 + 512 = 768`).
pub const ECO_SEED_COL_END: usize = 768;
/// Target mean square `l2^2` before rounding `n_shoulders` up to a multiple of 16.
pub const ECO_TARGET_L2_SQ: u64 = 42;
/// Uniform per-block BF16 scale (`1.0`).
pub const ECO_UNIT_BF16_SCALE: u16 = 0x3F80;

pub const LABEL_ECO_SEED_A: &[u8] = b"fabled/v4/eco/seed-A";
pub const LABEL_ECO_SEED_B: &[u8] = b"fabled/v4/eco/seed-B";

/// Deterministic count of tail shoulder columns (multiple of 16) for row width `k`.
///
/// Guarantees `ECO_SEED_COL_END <= k - n_shoulders <= k` for every legal `k >= 1024`
/// (`k % 32 == 0`), keeping `l2 ≈ 6.5` across all `k in [1024, 65536]`.
pub const fn eco_shoulder_count(k: usize) -> usize {
    let k_u64 = k as u64;
    let bulk_sq = (ECO_BULK as u64) * (ECO_BULK as u64);
    let anchor_sq = (ECO_ANCHOR as u64) * (ECO_ANCHOR as u64);
    let sh_sq = (ECO_SHOULDER as u64) * (ECO_SHOULDER as u64);
    let base_sumsq = k_u64 * bulk_sq + (anchor_sq - bulk_sq);
    let target_sumsq = k_u64 * ECO_TARGET_L2_SQ;
    if target_sumsq <= base_sumsq {
        return 0;
    }
    let delta_per_col = sh_sq - bulk_sq; // 384
    let raw = (target_sumsq - base_sumsq).div_ceil(delta_per_col) as usize;
    let aligned = raw.div_ceil(16) * 16;
    let max_shoulders = k.saturating_sub(ECO_SEED_COL_END) & !15usize;
    if aligned > max_shoulders {
        max_shoulders
    } else {
        aligned
    }
}

/// First shoulder column index (`k - eco_shoulder_count(k)`).
pub const fn eco_shoulder_start(k: usize) -> usize {
    k - eco_shoulder_count(k)
}

/// Derives the 256-bit Side-B eco seed from verifier-visible ancestor key (`key_b`),
/// job `b_seed`, and per-GPU CSPRNG `nonce_space` (so two cards/rigs never share a
/// ticket space, while B stays cached across jobs sharing the same ancestor).
pub fn derive_eco_seed_b(key_b: &Hash256, b_seed: u64, nonce_space: u64) -> Hash256 {
    let mut msg = [0u8; 48];
    msg[0..32].copy_from_slice(key_b);
    msg[32..40].copy_from_slice(&b_seed.to_le_bytes());
    msg[40..48].copy_from_slice(&nonce_space.to_le_bytes());
    let key = blake3_digest(LABEL_ECO_SEED_B, None);
    blake3_digest(&msg, Some(key))
}

/// Derives the 256-bit Side-A eco seed from verifier-visible `key_a` (commits the
/// proposed block header including prev_block, merkle_root/extranonce, timestamp, nbits),
/// `key_b`, job `b_seed`, and per-GPU `nonce_space`.
pub fn derive_eco_seed_a(
    key_a: &Hash256,
    key_b: &Hash256,
    b_seed: u64,
    nonce_space: u64,
) -> Hash256 {
    let mut msg = [0u8; 80];
    msg[0..32].copy_from_slice(key_a);
    msg[32..64].copy_from_slice(key_b);
    msg[64..72].copy_from_slice(&b_seed.to_le_bytes());
    msg[72..80].copy_from_slice(&nonce_space.to_le_bytes());
    let key = blake3_digest(LABEL_ECO_SEED_A, None);
    blake3_digest(&msg, Some(key))
}

/// Unpacks a 32-byte eco seed into 8 little-endian `u32` words (matching CUDA layout).
pub fn eco_seed_to_u32_words(seed: &Hash256) -> [u32; 8] {
    std::array::from_fn(|i| u32::from_le_bytes(seed[i * 4..(i + 1) * 4].try_into().unwrap()))
}

/// Evaluates one clean int8 eco element at `(row, col)` for `side` (`0 = A`, `1 = B`).
///
/// Bit-exact counterpart to CUDA `fp8_eco_elem`.
#[inline]
#[allow(clippy::if_same_then_else)] // one branch per layout column, kept explicit
pub fn eco_elem(
    side: u32,
    row: usize,
    col: usize,
    k: usize,
    seed: &Hash256,
    round_nonce: u64,
) -> i8 {
    let sh_start = eco_shoulder_start(k);
    let is_odd = (col & 1) != 0;

    let mut v: i8 = if col >= sh_start {
        if side == 0 {
            ECO_SHOULDER
        } else if is_odd {
            -ECO_SHOULDER
        } else {
            ECO_SHOULDER
        }
    } else if side == 0 && col == 128 {
        ECO_ANCHOR
    } else if side == 1 && col == 130 {
        -ECO_ANCHOR
    } else if side == 1 && col == 131 {
        ECO_BULK
    } else if side == 0 {
        ECO_BULK
    } else if is_odd {
        -ECO_BULK
    } else {
        ECO_BULK
    };

    // 256-bit per-job eco seed flips pairs in [256, 768) on both sides.
    if (ECO_SEED_COL_START..ECO_SEED_COL_END).contains(&col) {
        let pair = (col - ECO_SEED_COL_START) >> 1; // 0..255
        let flip = ((seed[pair >> 3] >> (pair & 7)) & 1) != 0;
        if flip {
            v = -v;
        }
    }

    // 64-bit per-round nonce flips pairs in [0, 128) of Side A row 0.
    if side == 0 && row == 0 && col < 128 && round_nonce != 0 {
        let pair = col >> 1; // 0..63
        if ((round_nonce >> pair) & 1) != 0 {
            v = -v;
        }
    }

    v
}

/// Eco v2 first tail column: `t = round((38k - 52320 - 16(k - 192)) / 5760)` tail blocks of 32, clamped so
/// the seed window (cols 192..447) stays bulk. 7 blocks at k = 4096 and 15 at k = 6144, as in Cyberminer's
/// eco-k4 / eco-k6. Bit-exact counterpart to CUDA `fp8_eco2_tail_start`.
pub const fn eco2_tail_start(k: usize) -> usize {
    let num = 38 * k as i64 - 52_320 - 16 * (k as i64 - 192);
    let mut t = if num <= 0 { 0 } else { (num + 2_880) / 5_760 };
    let t_max = if k > 448 { ((k - 448) / 32) as i64 } else { 0 };
    if t > t_max {
        t = t_max;
    }
    k - (t as usize) * 32
}

/// Evaluates one clean int8 eco v2 element (Cyberminer's layout, MIT):
/// - cols `0..192`: `14` on both sides (no sign alternation: a constant positive accumulator offset), with
///   the anchors `122` at A col 0 and B col 32;
/// - cols `192..tail_start`: `4`, negated on odd B columns; cols `tail_start..k`: `14`, negated on odd B cols;
/// - cols `192..448`: per-element sign flip by bit `col - 192` of the side's 256-bit eco seed;
/// - A row 0, cols `0..128`: pair `p` negated by bit `p` of the 64-bit round nonce (same as v1).
///
/// Bit-exact counterpart to CUDA `fp8_eco2_elem`.
pub fn eco2_elem(
    side: u32,
    row: usize,
    col: usize,
    k: usize,
    seed: &Hash256,
    round_nonce: u64,
) -> i8 {
    let mut v: i32 = if col < 192 {
        if (side == 0 && col == 0) || (side == 1 && col == 32) {
            122
        } else {
            14
        }
    } else {
        let mag = if col < eco2_tail_start(k) { 4 } else { 14 };
        let mut v = if side == 1 && (col & 1) == 1 {
            -mag
        } else {
            mag
        };
        if col < 448 {
            let bit = col - 192;
            if (seed[bit >> 3] >> (bit & 7)) & 1 == 1 {
                v = -v;
            }
        }
        v
    };
    if side == 0
        && row == 0
        && col < 128
        && round_nonce != 0
        && (round_nonce >> (col >> 1)) & 1 == 1
    {
        v = -v;
    }
    v as i8
}

/// Fills a `(rows x k)` row-major int8 buffer with eco operands of `pattern`.
pub fn fill_eco_matrix_pattern(
    pattern: EcoPattern,
    side: u32,
    rows: usize,
    k: usize,
    seed: &Hash256,
    round_nonce: u64,
) -> Result<Vec<i8>> {
    match pattern {
        EcoPattern::V1 => fill_eco_matrix(side, rows, k, seed, round_nonce),
        EcoPattern::V2 => {
            ensure!(
                (1024..=65536).contains(&k) && k.is_multiple_of(32),
                "eco operands require 1024 <= k <= 65536 and k % 32 == 0, got k={k}"
            );
            let mut out = Vec::with_capacity(rows * k);
            for r in 0..rows {
                let rr = if r == 0 { 0 } else { 1 };
                out.extend((0..k).map(|col| eco2_elem(side, rr, col, k, seed, round_nonce)));
            }
            Ok(out)
        }
    }
}

/// Exact constant `(l2_bf16, linf_bf16)` norms of an eco row of `pattern` and width `k`.
pub fn eco_row_norms_bf16_pattern(pattern: EcoPattern, k: usize) -> Result<(u16, u16)> {
    let row = fill_eco_matrix_pattern(pattern, 0, 1, k, &[0u8; 32], 0)?;
    let scales = vec![ECO_UNIT_BF16_SCALE; k / BLOCK_SIZE];
    let norms = exact_norms(&row, &scales, 1, k, BLOCK_SIZE)?;
    Ok(norms[0])
}

/// Fills an entire `(rows x k)` row-major int8 buffer with eco operands.
pub fn fill_eco_matrix(
    side: u32,
    rows: usize,
    k: usize,
    seed: &Hash256,
    round_nonce: u64,
) -> Result<Vec<i8>> {
    ensure!(
        (1024..=65536).contains(&k) && k.is_multiple_of(32),
        "eco operands require 1024 <= k <= 65536 and k % 32 == 0, got k={k}"
    );
    // Base row (rows >= 1 share it identically; row 0 applies round_nonce on side A).
    let base_row: Vec<i8> = (0..k)
        .map(|col| eco_elem(side, 1, col, k, seed, 0))
        .collect();
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        if r == 0 && side == 0 && round_nonce != 0 {
            for col in 0..k {
                out.push(eco_elem(side, 0, col, k, seed, round_nonce));
            }
        } else {
            out.extend_from_slice(&base_row);
        }
    }
    Ok(out)
}

/// Computes the exact constant `(l2_bf16, linf_bf16)` norms for an eco row of width `k`.
///
/// Every row of A and B (for every eco seed and every 64-bit round nonce) has the exact
/// same element magnitudes and uniform unit BF16 scales, so these norms are invariant.
pub fn eco_row_norms_bf16(k: usize) -> Result<(u16, u16)> {
    ensure!(
        (1024..=65536).contains(&k) && k.is_multiple_of(32),
        "eco operands require 1024 <= k <= 65536 and k % 32 == 0, got k={k}"
    );
    let row = fill_eco_matrix(0, 1, k, &[0u8; 32], 0)?;
    let scales = vec![ECO_UNIT_BF16_SCALE; k / BLOCK_SIZE];
    let norms = exact_norms(&row, &scales, 1, k, BLOCK_SIZE)?;
    Ok(norms[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v4_bridge::{key_a, key_b};
    use rayon::prelude::*;
    use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
    use zk_pow::v4::api::{
        compute::{bf16_div, bf16_fma, bf16_mul},
        dtype::{bf16_to_f32, f32_to_bf16, fp8_e4m3_to_f32},
        noise::compute_fp8_noise,
        plain_proof::PlainProofV4,
        prequant::open_prequant,
        primitives::{BlockHeader, IncompleteBlockHeader, Sides},
        public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
        quantization::{MAX_E4M3, NOISE_TARGET_NORM},
        verify::verify_plain_proof,
    };
    use zk_pow::v4::circuit::unpredictability::{
        budget, grid_exponent, lambda, minimum_noise_coverage_product, noise_coverage_lookup_value,
        noise_coverage_row_parameters, skip,
    };

    /// Minimum policy margins recorded across a multi-trial sweep for one `(k, h, w)`.
    #[derive(Debug, Clone)]
    struct MarginSummary {
        k: usize,
        trials: usize,
        n_shoulders: usize,
        l2_f32: f32,
        s_f32: f32,
        sigma_f32: f32,
        /// Check 1: max dead count observed per side vs allowed floor(rows * k / 64).
        max_dead_a: usize,
        max_dead_b: usize,
        dead_limit_a: usize,
        dead_limit_b: usize,
        /// Check 2: min sigma_A / 2.0 and min sigma_B / 4.0.
        min_sigma_a_ratio: f64,
        min_sigma_b_ratio: f64,
        /// Check 3: max skippable summands observed vs budget floor(k*h*w/20), and max M_ij.
        max_skippable: u64,
        skip_budget: u64,
        max_replay_m: f32,
        /// Check 4: min coverage ratio `(A * sum K_u) / ceil(k * 2^32 / 25)` across all rows.
        min_cov_ratio_a: f64,
        min_cov_ratio_b: f64,
    }

    fn bf16_e_star_m(code: u16) -> (u64, u64) {
        let exp = u64::from((code >> 7) & 0xFF);
        let mantissa = u64::from(code & 0x7F);
        if exp == 0 {
            (1, mantissa)
        } else {
            (exp, 128 + mantissa)
        }
    }

    fn row_coverage_ratio_b200(clean_bf16: &[u16], alpha: u16, l2: u16) -> f64 {
        let k = clean_bf16.len();
        let (alpha_e, alpha_m) = bf16_e_star_m(alpha);
        let (l2_e, l2_m) = bf16_e_star_m(l2);
        let sigma_product = alpha_m * l2_m;
        let sigma_wide = u64::from(sigma_product >= 1 << 15);
        let sigma_norm = sigma_product << (1 - sigma_wide);
        let sigma_enc = alpha_e + l2_e + sigma_wide + Device::B200.sigma_encoding_offset();
        let (_thresh, coeff, region, key_base) =
            noise_coverage_row_parameters(Device::B200, sigma_norm, sigma_enc);
        let kernel_sum: u64 = clean_bf16
            .iter()
            .map(|&x| {
                let d = lambda(Device::B200, alpha, x, l2) - key_base;
                noise_coverage_lookup_value(region, d)
            })
            .sum();
        let prod = coeff as u128 * kernel_sum as u128;
        let thresh = minimum_noise_coverage_product(k) as u128;
        (prod as f64) / (thresh as f64)
    }

    fn derive_alpha_beta_b200_r32(l2: u16, linf: u16) -> (u16, u16) {
        let max_e4m3 = f32_to_bf16(MAX_E4M3).unwrap();
        let delta_r = f32_to_bf16((0.5f64 * 32.0f64.sqrt()) as f32).unwrap();
        let delta_over_std =
            f32_to_bf16((0.5f64 * 32.0f64.sqrt() / (NOISE_TARGET_NORM * NOISE_TARGET_NORM)) as f32)
                .unwrap();
        let nb = bf16_fma(delta_r, l2, linf).unwrap();
        let alpha = bf16_div(max_e4m3, nb).unwrap();
        let beta = bf16_mul(bf16_mul(alpha, l2).unwrap(), delta_over_std).unwrap();
        (alpha, beta)
    }

    fn run_margin_sweep(k: usize, h: usize, w: usize, trials: usize) -> MarginSummary {
        run_margin_sweep_pattern(EcoPattern::V1, k, h, w, trials)
    }

    fn run_margin_sweep_pattern(
        pattern: EcoPattern,
        k: usize,
        h: usize,
        w: usize,
        trials: usize,
    ) -> MarginSummary {
        let hash_id = HashId::Blake3Chunk1024;
        let (l2_bf16, linf_bf16) = eco_row_norms_bf16_pattern(pattern, k).unwrap();
        let (alpha_bf16, beta_bf16) = derive_alpha_beta_b200_r32(l2_bf16, linf_bf16);
        let l2_f32 = bf16_to_f32(l2_bf16);
        let alpha_f32 = bf16_to_f32(alpha_bf16);
        let beta_f32 = bf16_to_f32(beta_bf16);
        let s_f32 = alpha_f32 * l2_f32;
        let sigma_f32 = 0.5 * s_f32;

        // Scales are identical across all trials and rows (uniform 1.0).
        let scales_a_u16 = vec![ECO_UNIT_BF16_SCALE; h * (k / BLOCK_SIZE)];
        let scales_b_u16 = vec![ECO_UNIT_BF16_SCALE; w * (k / BLOCK_SIZE)];
        let scales_a_bytes: Vec<u8> = scales_a_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let scales_b_bytes: Vec<u8> = scales_b_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let a_scale_padded = hash_id.pad(&scales_a_bytes);
        let b_scale_padded = hash_id.pad(&scales_b_bytes);
        let a_scale_leaves: Vec<usize> = (0..a_scale_padded.len() / hash_id.chunk_len()).collect();
        let b_scale_leaves: Vec<usize> = (0..b_scale_padded.len() / hash_id.chunk_len()).collect();

        let results: Vec<(usize, usize, u64, f32, f64, f64)> = (0..trials)
            .into_par_iter()
            .map(|t| {
                // Deterministic pseudo-random parent + proposed header + nonce_space + round_nonce.
                let mut parent = BlockHeader::default();
                let seed_t = blake3_digest(&(t as u64).to_le_bytes(), None);
                parent.incomplete.prev_block = seed_t;
                parent.incomplete.merkle_root = blake3_digest(b"parent-mr", Some(seed_t));
                parent.incomplete.timestamp = 1_765_000_000 + t as u32;
                parent.incomplete.nbits = 0x207fffff;

                let proposed = IncompleteBlockHeader {
                    prev_block: parent.block_hash(),
                    merkle_root: blake3_digest(b"proposed-mr", Some(seed_t)),
                    timestamp: parent.incomplete.timestamp + 10,
                    nbits: 0x207fffff,
                    ..Default::default()
                };

                let ka = key_a(&proposed);
                let kb = key_b(&parent);
                let b_seed = u64::from_le_bytes(seed_t[0..8].try_into().unwrap());
                let nonce_space = u64::from_le_bytes(seed_t[8..16].try_into().unwrap());
                let round_nonce = u64::from_le_bytes(seed_t[16..24].try_into().unwrap());

                let eco_seed_a = derive_eco_seed_a(&ka, &kb, b_seed, nonce_space);
                let eco_seed_b = derive_eco_seed_b(&kb, b_seed, nonce_space);

                let a_i8 =
                    fill_eco_matrix_pattern(pattern, 0, h, k, &eco_seed_a, round_nonce).unwrap();
                let b_i8 = fill_eco_matrix_pattern(pattern, 1, w, k, &eco_seed_b, 0).unwrap();

                // Check clean dot product cancels identically to 0 for every (row, col).
                if t < 4 && pattern == EcoPattern::V1 {
                    for i in 0..h {
                        for j in 0..w {
                            let dot: i64 = (0..k)
                                .map(|u| (a_i8[i * k + u] as i64) * (b_i8[j * k + u] as i64))
                                .sum();
                            assert_eq!(
                                dot, 0,
                                "clean A.B must cancel to 0 (k={k}, t={t}, i={i}, j={j})"
                            );
                        }
                    }
                }

                // 1) Official CPU verifier (`verify_plain_proof`) on the full tile!
                let a_val_u8: Vec<u8> = a_i8.iter().map(|&v| v as u8).collect();
                let b_val_u8: Vec<u8> = b_i8.iter().map(|&v| v as u8).collect();
                let a_val_padded = hash_id.pad(&a_val_u8);
                let b_val_padded = hash_id.pad(&b_val_u8);
                let a_val_leaves: Vec<usize> =
                    (0..a_val_padded.len() / hash_id.chunk_len()).collect();
                let b_val_leaves: Vec<usize> =
                    (0..b_val_padded.len() / hash_id.chunk_len()).collect();

                let a_val_tree = pearl_blake3::MerkleTree::with_chunk_len(
                    &a_val_padded,
                    ka,
                    hash_id.chunk_len(),
                )
                .unwrap();
                let b_val_tree = pearl_blake3::MerkleTree::with_chunk_len(
                    &b_val_padded,
                    kb,
                    hash_id.chunk_len(),
                )
                .unwrap();
                let a_sc_tree = pearl_blake3::MerkleTree::with_chunk_len(
                    &a_scale_padded,
                    ka,
                    hash_id.chunk_len(),
                )
                .unwrap();
                let b_sc_tree = pearl_blake3::MerkleTree::with_chunk_len(
                    &b_scale_padded,
                    kb,
                    hash_id.chunk_len(),
                )
                .unwrap();

                let job = JobParams {
                    ancestor_header: parent,
                    common: CommonParams {
                        k: k as u32,
                        r: 32,
                        quant: Quant::Fp8E4M3Prequant,
                        device: Device::B200,
                    },
                    operands: Sides {
                        a: OperandParams {
                            num_rows: h as u32,
                            hash_id,
                            tile_size: h as u32,
                        },
                        b: OperandParams {
                            num_rows: w as u32,
                            hash_id,
                            tile_size: w as u32,
                        },
                    },
                    moe: None,
                };
                let proof = PlainProofV4 {
                    job,
                    ancestor_chain: vec![],
                    values: Sides {
                        a: MatrixMerkleProof {
                            proof: a_val_tree.get_multileaf_proof(&a_val_leaves),
                            row_indices: (0..h).collect(),
                        },
                        b: MatrixMerkleProof {
                            proof: b_val_tree.get_multileaf_proof(&b_val_leaves),
                            row_indices: (0..w).collect(),
                        },
                    },
                    scales: Sides {
                        a: MatrixMerkleProof {
                            proof: a_sc_tree.get_multileaf_proof(&a_scale_leaves),
                            row_indices: (0..h).collect(),
                        },
                        b: MatrixMerkleProof {
                            proof: b_sc_tree.get_multileaf_proof(&b_scale_leaves),
                            row_indices: (0..w).collect(),
                        },
                    },
                    moe_witness: None,
                };
                verify_plain_proof(&proposed, &proof, Some(0x207fffff)).unwrap_or_else(|e| {
                    panic!("official verify_plain_proof FAILED at k={k} t={t}: {e:#}")
                });

                // On first trial per k, verify 5 one-bit tamper negatives all fail!
                if t == 0 {
                    // 1) Flip 1 bit in A values leaf 0
                    let mut p1 = proof.clone();
                    p1.values.a.proof.leaf_data[0][0] ^= 0x01;
                    assert!(
                        verify_plain_proof(&proposed, &p1, Some(0x207fffff)).is_err(),
                        "tamper A val bit 0 must fail"
                    );
                    // 2) Flip 1 bit in B values leaf 0
                    let mut p2 = proof.clone();
                    p2.values.b.proof.leaf_data[0][17] ^= 0x04;
                    assert!(
                        verify_plain_proof(&proposed, &p2, Some(0x207fffff)).is_err(),
                        "tamper B val must fail"
                    );
                    // 3) Flip 1 bit in A scales leaf 0
                    let mut p3 = proof.clone();
                    p3.scales.a.proof.leaf_data[0][0] ^= 0x01;
                    assert!(
                        verify_plain_proof(&proposed, &p3, Some(0x207fffff)).is_err(),
                        "tamper A scale must fail"
                    );
                    // 4) Flip 1 bit in B scales leaf 0
                    let mut p4 = proof.clone();
                    p4.scales.b.proof.leaf_data[0][1] ^= 0x02;
                    assert!(
                        verify_plain_proof(&proposed, &p4, Some(0x207fffff)).is_err(),
                        "tamper B scale must fail"
                    );
                    // 5) Flip 1 bit in A values root
                    let mut p5 = proof.clone();
                    p5.values.a.proof.root[31] ^= 0x80;
                    assert!(
                        verify_plain_proof(&proposed, &p5, Some(0x207fffff)).is_err(),
                        "tamper A root must fail"
                    );
                }

                // 2) Exact margin measurements using zk-pow's public primitives.
                let (_, pub_params) = proof.parse_proof(&proposed).unwrap();
                let noise = compute_fp8_noise(&pub_params, &proposed);

                let a_clean = open_prequant(&a_i8, &scales_a_u16, h, k, BLOCK_SIZE).unwrap();
                let b_clean = open_prequant(&b_i8, &scales_b_u16, w, k, BLOCK_SIZE).unwrap();

                // Check 1 dead counts.
                let dead_bound = 8.0 * 0.5 * (l2_f32 as f64);
                let dead_a = a_clean
                    .iter()
                    .filter(|&&x| (bf16_to_f32(x).abs() as f64) >= dead_bound)
                    .count();
                let dead_b = b_clean
                    .iter()
                    .filter(|&&x| (bf16_to_f32(x).abs() as f64) >= dead_bound)
                    .count();

                // Check 4 coverage ratios (minimum over rows).
                let cov_a = a_clean
                    .chunks_exact(k)
                    .map(|row| row_coverage_ratio_b200(row, alpha_bf16, l2_bf16))
                    .fold(f64::INFINITY, f64::min);
                let cov_b = b_clean
                    .chunks_exact(k)
                    .map(|row| row_coverage_ratio_b200(row, alpha_bf16, l2_bf16))
                    .fold(f64::INFINITY, f64::min);

                // Check 3 replay M_ij and skippable count via B200 exact partials.
                let quant_side = |ints: &[i8], rows: usize, e: &[u8], f: &[u8]| -> Vec<u8> {
                    let ef = crate::b200_ref::matmul_fp8(e, f, None, rows, k, 32).unwrap();
                    let mut mixed = Vec::with_capacity(rows * k);
                    for idx in 0..rows * k {
                        let sig = alpha_f32 * (ints[idx] as f32);
                        mixed.push(beta_f32.mul_add(ef[idx], sig));
                    }
                    // Reproduce downscale exactly using zk_pow::v4::api::utils.
                    let g = zk_pow::v4::api::utils::downscale_g(&[s_f32], Device::B200)[0];
                    let gs_magn = zk_pow::v4::api::dtype::f32_to_fp8_e4m3(g * s_f32).unwrap();
                    let exp = ((s_f32.to_bits() >> 23) & 0xFF) as i32;
                    let safe_exp = (exp - 127 - 9 + 7) as u8;
                    let mut out = Vec::with_capacity(rows * k);
                    for idx in 0..rows * k {
                        let q = zk_pow::v4::api::dtype::f32_to_fp8_e4m3(mixed[idx]).unwrap();
                        let group_start = idx - (idx % k) % 4;
                        let coin = ((mixed[group_start].to_bits() >> 8) & 0x7F) as f32;
                        if (q & 0x7F) < gs_magn && coin < 112.0 {
                            let sign = q & 0x80;
                            let mant = (q & 0x07) | 1;
                            out.push(sign | (safe_exp << 3) | mant);
                        } else {
                            out.push(q);
                        }
                    }
                    out
                };

                let a_fp8 = quant_side(&a_i8, h, &noise.a.e, &noise.a.f);
                let b_fp8 = quant_side(&b_i8, w, &noise.b.e, &noise.b.f);
                let a_prime: Vec<f32> = a_fp8.iter().map(|&c| fp8_e4m3_to_f32(c)).collect();
                let b_prime: Vec<f32> = b_fp8.iter().map(|&c| fp8_e4m3_to_f32(c)).collect();
                let a_lam: Vec<u64> = a_clean
                    .iter()
                    .map(|&x| lambda(Device::B200, alpha_bf16, x, l2_bf16))
                    .collect();
                let b_lam: Vec<u64> = b_clean
                    .iter()
                    .map(|&x| lambda(Device::B200, alpha_bf16, x, l2_bf16))
                    .collect();

                let max_partials =
                    crate::b200_ref::matmul_fp8_max_abs_partials(&a_fp8, &b_fp8, h, w, k).unwrap();
                let mut skippable = 0u64;
                let mut max_m = 0.0f32;
                for i in 0..h {
                    for j in 0..w {
                        let mut mag = max_partials[i * w + j];
                        for u in 0..k {
                            mag = mag.max((a_prime[i * k + u] * b_prime[j * k + u]).abs());
                        }
                        max_m = max_m.max(mag);
                        let e_grid = grid_exponent(Device::B200, f64::from(mag), f64::from(mag));
                        for u in 0..k {
                            if skip(a_lam[i * k + u], b_lam[j * k + u], e_grid) {
                                skippable += 1;
                            }
                        }
                    }
                }
                (dead_a, dead_b, skippable, max_m, cov_a, cov_b)
            })
            .collect();

        let mut max_dead_a = 0usize;
        let mut max_dead_b = 0usize;
        let mut max_skippable = 0u64;
        let mut max_replay_m = 0.0f32;
        let mut min_cov_ratio_a = f64::INFINITY;
        let mut min_cov_ratio_b = f64::INFINITY;
        for (da, db, sk, mm, ca, cb) in results {
            max_dead_a = max_dead_a.max(da);
            max_dead_b = max_dead_b.max(db);
            max_skippable = max_skippable.max(sk);
            max_replay_m = max_replay_m.max(mm);
            min_cov_ratio_a = min_cov_ratio_a.min(ca);
            min_cov_ratio_b = min_cov_ratio_b.min(cb);
        }

        MarginSummary {
            k,
            trials,
            n_shoulders: match pattern {
                EcoPattern::V1 => eco_shoulder_count(k),
                EcoPattern::V2 => k - eco2_tail_start(k),
            },
            l2_f32,
            s_f32,
            sigma_f32,
            max_dead_a,
            max_dead_b,
            dead_limit_a: (h * k) / 64,
            dead_limit_b: (w * k) / 64,
            min_sigma_a_ratio: (sigma_f32 as f64) / 2.0,
            min_sigma_b_ratio: (sigma_f32 as f64) / 4.0,
            max_skippable,
            skip_budget: budget(k, h, w),
            max_replay_m,
            min_cov_ratio_a,
            min_cov_ratio_b,
        }
    }

    #[test]
    fn eco_norms_invariant_across_seeds_and_nonces() {
        for k in [1024usize, 2048, 2304, 3072, 4096, 4608, 5120, 6144] {
            let expected = eco_row_norms_bf16(k).unwrap();
            let scales = vec![ECO_UNIT_BF16_SCALE; 4 * (k / BLOCK_SIZE)];
            for side in [0u32, 1u32] {
                let seed = blake3_digest(&k.to_le_bytes(), Some([side as u8; 32]));
                let mat = fill_eco_matrix(side, 4, k, &seed, 0xDEAD_BEEF_CAFE_BABE).unwrap();
                let norms = exact_norms(&mat, &scales, 4, k, BLOCK_SIZE).unwrap();
                for (r, &got) in norms.iter().enumerate() {
                    assert_eq!(got, expected, "k={k} side={side} row={r}");
                }
            }
        }
    }

    /// Part 0c: 1,000 random headers/seeds per shipped k (official verify_plain_proof + margins).
    /// Run with `cargo test --release -p fp8-protocol eco_margin_sweep_1000 -- --nocapture`.
    #[test]
    fn eco_margin_sweep_1000() {
        let trials = if cfg!(debug_assertions) { 16 } else { 1000 };
        let ks = [1024usize, 2304, 3072, 4096, 4608, 5120];
        println!(
            "\n=== B13 Part 0c Eco Margin Sweep ({trials} random headers/seeds per k, h=16 w=32, Device::B200) ==="
        );
        println!(
            "{:>6} | {:>5} | {:>5} | {:>5} | {:>6} | {:>13} | {:>13} | {:>9} | {:>11} | {:>10} | {:>10}",
            "k",
            "n_sh",
            "l2",
            "s",
            "sigma",
            "chk1 A (lim)",
            "chk1 B (lim)",
            "chk2 A/B",
            "chk3 (bgt)",
            "chk4 A",
            "chk4 B"
        );
        for k in ks {
            let m = run_margin_sweep(k, 16, 32, trials);
            println!(
                "{:>6} | {:>5} | {:>5.2} | {:>5.2} | {:>6.2} | {:>5}/{:<7} | {:>5}/{:<7} | {:>4.2}x/{:<3.2}x | {:>4}/{:<6} | {:>9.4}x | {:>9.4}x (maxM={:.0})",
                m.k,
                m.n_shoulders,
                m.l2_f32,
                m.s_f32,
                m.sigma_f32,
                m.max_dead_a,
                m.dead_limit_a,
                m.max_dead_b,
                m.dead_limit_b,
                m.min_sigma_a_ratio,
                m.min_sigma_b_ratio,
                m.max_skippable,
                m.skip_budget,
                m.min_cov_ratio_a,
                m.min_cov_ratio_b,
                m.max_replay_m,
            );
            assert!(m.max_dead_a <= m.dead_limit_a, "Check 1 A failed at k={k}");
            assert!(m.max_dead_b <= m.dead_limit_b, "Check 1 B failed at k={k}");
            assert!(m.min_sigma_a_ratio >= 1.5, "Check 2 A margin low at k={k}");
            assert!(m.min_sigma_b_ratio >= 1.5, "Check 2 B margin low at k={k}");
            assert!(m.max_skippable <= m.skip_budget, "Check 3 failed at k={k}");
            assert!(
                m.min_cov_ratio_a >= 1.10,
                "Check 4 A margin <10% at k={k}: {}",
                m.min_cov_ratio_a
            );
            assert!(
                m.min_cov_ratio_b >= 1.10,
                "Check 4 B margin <10% at k={k}: {}",
                m.min_cov_ratio_b
            );
        }
        // Also validate 4x128 lottery tile (bench-pipeline gate) at k=4096.
        let m_4x128 = run_margin_sweep(4096, 4, 128, trials.min(100));
        println!(
            "4x128 k=4096 ({} trials): chk1 A={}/{}, B={}/{}, chk3={}/{}, chk4 A={:.4}x B={:.4}x, maxM={:.0}",
            m_4x128.trials,
            m_4x128.max_dead_a,
            m_4x128.dead_limit_a,
            m_4x128.max_dead_b,
            m_4x128.dead_limit_b,
            m_4x128.max_skippable,
            m_4x128.skip_budget,
            m_4x128.min_cov_ratio_a,
            m_4x128.min_cov_ratio_b,
            m_4x128.max_replay_m,
        );
        assert!(m_4x128.max_skippable <= m_4x128.skip_budget);
    }

    #[test]
    fn eco_resolves_per_die() {
        assert_eq!(
            OperandMode::Eco.resolve_for_sm_count(170),
            OperandMode::Eco1
        );
        assert_eq!(OperandMode::Eco.resolve_for_sm_count(70), OperandMode::Eco2);
        assert_eq!(OperandMode::Eco.resolve_for_sm_count(36), OperandMode::Eco2);
        assert_eq!(
            OperandMode::Eco1.resolve_for_sm_count(36),
            OperandMode::Eco1
        );
        assert_eq!(
            OperandMode::Eco2.resolve_for_sm_count(170),
            OperandMode::Eco2
        );
        assert_eq!(
            OperandMode::Stock.resolve_for_sm_count(70),
            OperandMode::Stock
        );
        assert_eq!("eco1".parse::<OperandMode>().unwrap(), OperandMode::Eco1);
        assert_eq!("eco2".parse::<OperandMode>().unwrap(), OperandMode::Eco2);
        assert!(OperandMode::Eco1.is_eco() && OperandMode::Eco2.is_eco());
    }

    /// B15: eco v2 equals Cyberminer's published layout (`analytic_raw_byte`, src/job_generator.cuh @ e2963d4) for
    /// k = 4096 / 6144 rows >= 1 (A row 0 differs only by our per-round nonce flips in cols 0..127).
    #[test]
    fn eco2_matches_cyberminer_layout() {
        fn cm(k6: bool, seed: &Hash256, side: u32, col: usize) -> i8 {
            let c = if k6 { col % 6144 } else { col & 4095 };
            let b = c >> 5;
            let bulk_end = if k6 { 177 } else { 121 };
            if c == 0 && side == 0 {
                return 122;
            }
            if c == 32 && side == 1 {
                return 122;
            }
            if b < 6 {
                return 14;
            }
            let mag: i8 = if b < bulk_end { 4 } else { 14 };
            let base_neg = side == 1 && (c & 1) == 1;
            let flip =
                (192..448).contains(&c) && (seed[(c - 192) >> 3] >> ((c - 192) & 7)) & 1 == 1;
            if base_neg ^ flip { -mag } else { mag }
        }
        for (k, k6) in [(4096usize, false), (6144, true)] {
            for t in 0..8u8 {
                let seed = blake3_digest(&[t, k as u8], None);
                for side in [0u32, 1] {
                    for col in 0..k {
                        assert_eq!(
                            eco2_elem(side, 1, col, k, &seed, 0),
                            cm(k6, &seed, side, col),
                            "k={k} side={side} col={col}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn eco2_norms_invariant_across_seeds_and_nonces() {
        for k in [1024usize, 2048, 2304, 3072, 4096, 4608, 5120, 6144] {
            let expected = eco_row_norms_bf16_pattern(EcoPattern::V2, k).unwrap();
            let scales = vec![ECO_UNIT_BF16_SCALE; 4 * (k / BLOCK_SIZE)];
            for side in [0u32, 1u32] {
                let seed = blake3_digest(&k.to_le_bytes(), Some([side as u8; 32]));
                let mat = fill_eco_matrix_pattern(
                    EcoPattern::V2,
                    side,
                    4,
                    k,
                    &seed,
                    0xDEAD_BEEF_CAFE_BABE,
                )
                .unwrap();
                let norms = exact_norms(&mat, &scales, 4, k, BLOCK_SIZE).unwrap();
                for (r, &got) in norms.iter().enumerate() {
                    assert_eq!(got, expected, "k={k} side={side} row={r}");
                }
            }
        }
    }

    /// B15: policy checks 1-4 + official verifier for eco v2 (as eco_margin_sweep_1000 for v1).
    /// Run with `cargo test --release -p fp8-protocol eco2_margin_sweep -- --nocapture`.
    #[test]
    fn eco2_margin_sweep() {
        let trials = if cfg!(debug_assertions) { 16 } else { 300 };
        let mut fails = Vec::new();
        println!(
            "\n=== B15 eco v2 margin sweep ({trials} random headers/seeds per k, h=16 w=32, Device::B200) ==="
        );
        for k in [1024usize, 2048, 2304, 3072, 4096, 4608, 5120, 6144] {
            let m = run_margin_sweep_pattern(EcoPattern::V2, k, 16, 32, trials);
            println!(
                "k={:>5} tail={:>4} l2={:.2} s={:.2} sigma={:.2} | chk1 A {}/{} B {}/{} | chk2 {:.2}x/{:.2}x | chk3 {}/{} | chk4 A {:.4}x B {:.4}x | maxM={:.0}",
                m.k,
                m.n_shoulders,
                m.l2_f32,
                m.s_f32,
                m.sigma_f32,
                m.max_dead_a,
                m.dead_limit_a,
                m.max_dead_b,
                m.dead_limit_b,
                m.min_sigma_a_ratio,
                m.min_sigma_b_ratio,
                m.max_skippable,
                m.skip_budget,
                m.min_cov_ratio_a,
                m.min_cov_ratio_b,
                m.max_replay_m,
            );
            fails.push((
                k,
                m.max_dead_a <= m.dead_limit_a
                    && m.max_dead_b <= m.dead_limit_b
                    && m.min_sigma_a_ratio >= 1.5
                    && m.min_sigma_b_ratio >= 1.5
                    && m.max_skippable <= m.skip_budget
                    && m.min_cov_ratio_a >= 1.02
                    && m.min_cov_ratio_b >= 1.02,
            ));
        }
        // Check 4 (noise coverage) depends only on the row magnitudes, which are identical for every row,
        // seed and nonce, so its margin is a fixed number per k (2.5-8 % for v2, the Cyberminer layout; its
        // k = 6144 proofs pass our pinned verifier). The bar here is 2 %, not v1's 10 %, and it is exact.
        let bad: Vec<_> = fails.iter().filter(|f| !f.1).map(|f| f.0).collect();
        assert!(
            bad.is_empty(),
            "eco v2 policy checks failed (or check-4 margin < 2 %) at k = {bad:?}"
        );
    }
}

//! Silent Data Corruption (SDC) known-answer FP8 canaries and `fp8-miner selftest`.
//!
//! Provides:
//! - Legacy standalone `128x128x128` adversarial 0-ULP `B200::matmul_fp8` GEMM canary
//!   (`run_sdc_canary` for `MxF8F6F4` vs `PlainF8` cross-check).
//! - **Layer A (All-SM Hot-Die Golden Mirror, `< 0.3 ms`):** Exercises `mutate_leaf0`,
//!   `noise_lines`, `fused_ef_orthog`, `frag256x128_v2`, and `16x32` BLAKE3 on the static
//!   `256x128x1024` canary slab across `sm_count * 2` CTAs with `65,536` regs/SM co-residency,
//!   checking every CTA's 256-bit digest XOR against a 0-ULP CPU golden oracle and asserting
//!   100% SM coverage (`popcount(sm_tested_mask) == sm_count`).
//! - **Layer B (Zero-Rebuild Live-Arena DMR + Async CPU Check, `~2 ms`):** Swaps only
//!   `d_job->bound_le` (zero Merkle/A/B rebuild), executes two identical overlapped 2-round
//!   bursts with full-tile digest XOR (`CANARY_MODE = 2`), checks DMR equality, restores the
//!   user `bound_le`, and extracts up to 4 hits for `verify_plain_proof_v4` on `cpu_verify_pool()`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use fp8_cuda_sys::{
    ExtractedHitOpenings, Fp8CanaryLayerAReport, Fp8CanaryLayerBReport, Fp8GemmConfig,
    Fp8HitRecord, Fp8PipelineConfig, GemmMode, GpuPipeline, gemm_b200_gpu, get_device_info,
};
use fp8_protocol::{
    b200_ref::{cpu_verify_pool, matmul_fp8_parallel},
    v4_bridge::{
        LABEL_JACKPOT, LABEL_NOISE_LINE, LABEL_SEED_A, LABEL_SEED_B, build_dense_plain_proof_v4,
        compute_difficulty_bound_le, encode_p_a_dense, encode_p_b_dense, hash_labelled, subkey,
        verify_plain_proof_v4,
    },
};
use pearl_blake3::{MerkleTree, blake3_digest};
use zk_pow::v4::api::{
    compute::{bf16_div, bf16_fma, bf16_max, bf16_mul, fp32_fma},
    dtype::{bf16_to_f32, f32_biased_exponent, f32_to_bf16, f32_to_fp8_e4m3, fp8_e4m3_to_f32},
    prequant::{BLOCK_SIZE, exact_norms},
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader},
    public_params::{Device, HashId},
    quantization::{
        DOWNSCALE_COIN_BLOCK, DOWNSCALE_COIN_SHIFT, DOWNSCALE_COIN_THRESHOLD, DOWNSCALING_OFFSET,
        MAX_E4M3, NOISE_TARGET_NORM, NORM_FLOOR,
    },
    utils::{E4M3_EXP_SHIFT, E4M3_EXPONENT_BIAS, E4M3_SIGN_SHIFT, downscale_g},
};

use crate::autotune::VfProfile;
use crate::nvml::{NvmlGpuHandle, NvmlSession, normalize_pci_bus_id};

pub const CANARY_M: usize = 128;
pub const CANARY_N: usize = 128;
pub const CANARY_K: usize = 128;

// Layer A All-SM Golden Mirror fixture constants (must match the kernel library).
pub const CANARY_A_M: usize = 256;
pub const CANARY_A_N: usize = 128;
pub const CANARY_A_K: usize = 1024;
pub const CANARY_A_H: usize = 16;
pub const CANARY_A_W: usize = 32;
pub const CANARY_A_CHUNK_LEN: usize = 1024;
pub const CANARY_A_B_SEED: u64 = 0x5DC0_120A_2561_2801;
pub const CANARY_A_A_SEED: u64 = CANARY_A_B_SEED ^ 0xA5A5_A5A5_5A5A_5A5A;
pub const CANARY_A_NONCE: u64 = 0x5DC0_0000_0000_0001;
pub const CANARY_B_DEFAULT_NONCE: u64 = 0x5DC0_B000_0000_0001;

const FP8_SYNTH_DOMAIN_A: u64 = 0x243F_6A88_85A3_08D3;
const FP8_SYNTH_DOMAIN_B: u64 = 0x1319_8A2E_0370_7344;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_adversarial_e4m3(&mut self) -> u8 {
        match self.next_u64() % 12 {
            0 => 0x7E, // +448.0
            1 => 0xFE, // -448.0
            2 => 0x01, // +2^-9 subnormal
            3 => 0x81, // -2^-9 subnormal
            4 => 0x00, // +0.0
            5 => 0x80, // -0.0
            6 => 0x38, // +1.0
            7 => 0xB8, // -1.0
            _ => {
                let b = (self.next_u64() & 0xFF) as u8;
                if (b & 0x7F) == 0x7F { b ^ 1 } else { b }
            }
        }
    }
}

struct CanaryFixture {
    a: Vec<u8>,
    b: Vec<u8>,
    acc: Vec<f32>,
    expected_bits: Vec<u32>,
    expected_checksum: u64,
}

static CANARY_FIXTURE: OnceLock<CanaryFixture> = OnceLock::new();

pub fn checksum_f32_bits(vals: &[f32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

fn canary_fixture() -> &'static CanaryFixture {
    CANARY_FIXTURE.get_or_init(|| {
        let mut rng = SplitMix64(0x5DC0_B200_120A_CAFE);
        let a: Vec<u8> = (0..CANARY_M * CANARY_K)
            .map(|_| rng.next_adversarial_e4m3())
            .collect();
        let b: Vec<u8> = (0..CANARY_N * CANARY_K)
            .map(|_| rng.next_adversarial_e4m3())
            .collect();
        let acc: Vec<f32> = (0..CANARY_M * CANARY_N)
            .map(|i| {
                let raw = ((rng.next_u64() % 2001) as i64 - 1000) as f32 * 0.25;
                if i % 17 == 0 { -0.0 } else { raw }
            })
            .collect();
        let expected = matmul_fp8_parallel(&a, &b, Some(&acc), CANARY_M, CANARY_N, CANARY_K)
            .expect("CPU B200 canary reference matmul");
        let expected_checksum = checksum_f32_bits(&expected);
        let expected_bits: Vec<u32> = expected.into_iter().map(f32::to_bits).collect();
        CanaryFixture {
            a,
            b,
            acc,
            expected_bits,
            expected_checksum,
        }
    })
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CanaryReport {
    pub device_idx: i32,
    pub mode: GemmMode,
    pub elapsed_ms: f64,
    pub checksum: u64,
    pub cells_checked: usize,
}

/// Runs one bitwise 0-ULP `B200::matmul_fp8` canary GEMM on `device_idx`.
pub fn run_sdc_canary(device_idx: i32, mode: GemmMode) -> Result<CanaryReport> {
    let fix = canary_fixture();
    let cfg = Fp8GemmConfig {
        mode: mode as i32,
        swizzle_group: 8,
        blocks_per_sm: 1,
        block_k: 64,
        stages: 3,
    };
    let t0 = Instant::now();
    let gpu = gemm_b200_gpu(
        device_idx,
        &fix.a,
        &fix.b,
        Some(&fix.acc),
        CANARY_M,
        CANARY_N,
        CANARY_K,
        cfg,
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let got_checksum = checksum_f32_bits(&gpu);

    let mut mismatches = 0usize;
    let mut first_mismatch: Option<(usize, usize, u32, u32)> = None;
    for (idx, (&g, &exp_bits)) in gpu.iter().zip(fix.expected_bits.iter()).enumerate() {
        let got_bits = g.to_bits();
        if got_bits != exp_bits {
            mismatches += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some((idx / CANARY_N, idx % CANARY_N, got_bits, exp_bits));
            }
        }
    }

    if mismatches > 0 {
        let (r, c, gb, eb) = first_mismatch.unwrap();
        bail!(
            "SDC CANARY BIT-EXACTNESS FAILURE on GPU [{device_idx}] mode={mode:?}: {mismatches}/{} cells diverged! first at ({r},{c}) got={gb:#010x} ({}) != ref={eb:#010x} ({}) | checksum {got_checksum:#018x} != expected {:#018x}",
            fix.expected_bits.len(),
            f32::from_bits(gb),
            f32::from_bits(eb),
            fix.expected_checksum
        );
    }
    ensure!(
        got_checksum == fix.expected_checksum,
        "SDC canary checksum mismatch on GPU [{device_idx}]: {got_checksum:#018x} != {:#018x}",
        fix.expected_checksum
    );

    Ok(CanaryReport {
        device_idx,
        mode,
        elapsed_ms,
        checksum: got_checksum,
        cells_checked: fix.expected_bits.len(),
    })
}

/// Runs `rounds` back-to-back canary passes on `device_idx` (for autotune clock stability gating).
#[allow(dead_code)]
pub fn run_sdc_canary_multi_round(device_idx: i32, rounds: usize) -> Result<CanaryReport> {
    let mut last = None;
    for _ in 0..rounds.max(1) {
        last = Some(run_sdc_canary(device_idx, GemmMode::MxF8F6F4)?);
    }
    Ok(last.unwrap())
}

// ---- Layer A (All-SM Hot-Die Golden Mirror) 0-ULP CPU Oracle & Runner ----

fn fp8_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn fp8_negate_i8x4(w: u32) -> u32 {
    (!w).wrapping_add(0x0101_0101)
}

fn fp8_negate_pair_mask_i8x4(mut w: u32, pair_flip_2b: u32) -> u32 {
    if (pair_flip_2b & 1) != 0 {
        w = (w ^ 0x0000_FFFF).wrapping_add(0x0000_0101);
    }
    if (pair_flip_2b & 2) != 0 {
        w = (w ^ 0xFFFF_0000).wrapping_add(0x0101_0000);
    }
    w
}

fn cpu_gen_synthetic_int8(total_bytes: usize, base_key: u64, nonce: u64, side: u32) -> Vec<u8> {
    let mut out = vec![0u8; total_bytes];
    let dom_key = base_key
        ^ if side == 0 {
            FP8_SYNTH_DOMAIN_A
        } else {
            FP8_SYNTH_DOMAIN_B
        };
    for tid in 0..(total_bytes / 16) as u64 {
        let mask4 = (fp8_splitmix64(dom_key ^ (tid >> 3)) & 0xF) as u32;
        let (mut w0, mut w1, mut w2, mut w3) = if side == 0 {
            let mut a0 = if (mask4 & 1) != 0 {
                fp8_negate_i8x4(0xE804_F810)
            } else {
                0xE804_F810
            };
            let mut a1 = if (mask4 & 2) != 0 {
                fp8_negate_i8x4(0x02F0_2008)
            } else {
                0x02F0_2008
            };
            let mut a2 = if (mask4 & 4) != 0 {
                fp8_negate_i8x4(0x08FC_1018)
            } else {
                0x08FC_1018
            };
            let mut a3 = if (mask4 & 8) != 0 {
                fp8_negate_i8x4(0xF008_FEE0)
            } else {
                0xF008_FEE0
            };
            if tid < 8 && nonce != 0 {
                let shift = (tid as u32) * 8;
                let byte_pairs = ((nonce >> shift) & 0xFF) as u32;
                a0 = fp8_negate_pair_mask_i8x4(a0, byte_pairs & 3);
                a1 = fp8_negate_pair_mask_i8x4(a1, (byte_pairs >> 2) & 3);
                a2 = fp8_negate_pair_mask_i8x4(a2, (byte_pairs >> 4) & 3);
                a3 = fp8_negate_pair_mask_i8x4(a3, (byte_pairs >> 6) & 3);
            }
            (a0, a1, a2, a3)
        } else {
            (
                if (mask4 & 1) != 0 {
                    fp8_negate_i8x4(0xFCE8_F0F8)
                } else {
                    0xFCE8_F0F8
                },
                if (mask4 & 2) != 0 {
                    fp8_negate_i8x4(0x1002_F820)
                } else {
                    0x1002_F820
                },
                if (mask4 & 4) != 0 {
                    fp8_negate_i8x4(0x0408_E810)
                } else {
                    0x0408_E810
                },
                if (mask4 & 8) != 0 {
                    fp8_negate_i8x4(0xF8F0_20FE)
                } else {
                    0xF8F0_20FE
                },
            )
        };
        let base = (tid as usize) * 16;
        out[base..base + 4].copy_from_slice(&w0.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&w1.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&w2.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&w3.to_le_bytes());
        let _ = (&mut w0, &mut w1, &mut w2, &mut w3);
    }
    out
}

fn cpu_noise_lines(noise_key: Hash256, side: u8, factor: u8, count: u32) -> Vec<u8> {
    let mut out = vec![0u8; count as usize * 32];
    for line in 0..count {
        let mut mat = [0u8; 64];
        mat[0] = side;
        mat[1] = factor;
        mat[2..6].copy_from_slice(&line.to_le_bytes());
        let raw = blake3_digest(&mat, Some(noise_key));
        let sumsq: u64 = raw.iter().map(|&b| u64::from((b & 0x7F) + 1).pow(2)).sum();
        let norm_scaled = (sumsq * 1024).isqrt();
        let scale = bf16_div(
            f32_to_bf16(8192.0).unwrap(),
            f32_to_bf16(norm_scaled as f32).unwrap(),
        )
        .unwrap();
        let dst = &mut out[line as usize * 32..(line as usize + 1) * 32];
        for (i, &b) in raw.iter().enumerate() {
            let sign = 1 - 2 * i64::from(b >> 7);
            let xi = sign * (i64::from(b & 0x7F) + 1);
            let entry = bf16_mul(f32_to_bf16(xi as f32).unwrap(), scale).unwrap();
            dst[i] = f32_to_fp8_e4m3(bf16_to_f32(entry)).unwrap();
        }
    }
    out
}

fn derive_row_scales_cpu_b200_r32(l2_raw: u16, linf_raw: u16) -> (u16, u16, u16, u16) {
    let floor = f32_to_bf16(NORM_FLOOR).unwrap();
    let max_e4m3 = f32_to_bf16(MAX_E4M3).unwrap();
    let delta_r = f32_to_bf16((0.5 * (32.0f64).sqrt()) as f32).unwrap();
    let delta_over_std =
        f32_to_bf16((0.5 * (32.0f64).sqrt() / (NOISE_TARGET_NORM * NOISE_TARGET_NORM)) as f32)
            .unwrap();

    let l2 = bf16_max(l2_raw, floor);
    let linf = bf16_max(linf_raw, floor);
    let noised_bound = bf16_fma(delta_r, l2, linf).unwrap();
    let alpha = bf16_div(max_e4m3, noised_bound).unwrap();
    let beta = bf16_mul(bf16_mul(alpha, l2).unwrap(), delta_over_std).unwrap();
    (l2, linf, alpha, beta)
}

fn cpu_noisy_quantize_unit_scales(
    codes_u8: &[u8],
    e_fp8: &[u8],
    f_fp8: &[u8],
    rows: usize,
    k: usize,
) -> Vec<u8> {
    let codes: Vec<i8> = codes_u8.iter().map(|&b| b as i8).collect();
    let scales = vec![0x3F80u16; rows * (k / BLOCK_SIZE)];
    let noise = matmul_fp8_parallel(e_fp8, f_fp8, None, rows, k, 32).unwrap();
    let norms = exact_norms(&codes, &scales, rows, k, BLOCK_SIZE).unwrap();
    let mut mixed = Vec::with_capacity(rows * k);
    let mut scaled_rms = Vec::with_capacity(rows);

    for i in 0..rows {
        let (l2, _linf, alpha, beta) = derive_row_scales_cpu_b200_r32(norms[i].0, norms[i].1);
        let alpha_f32 = bf16_to_f32(alpha);
        let beta_f32 = bf16_to_f32(beta);
        for j in 0..k {
            let signal = alpha_f32 * (codes[i * k + j] as f32);
            mixed.push(fp32_fma(beta_f32, noise[i * k + j], signal).unwrap());
        }
        scaled_rms.push(alpha_f32 * bf16_to_f32(l2));
    }

    let quantized: Vec<u8> = mixed.iter().map(|&x| f32_to_fp8_e4m3(x).unwrap()).collect();
    let gs = downscale_g(&scaled_rms, Device::B200);
    let mut out = vec![0u8; rows * k];
    for i in 0..rows {
        let exp = f32_biased_exponent(scaled_rms[i]) as i32;
        let safe_exp = (exp - 127 - DOWNSCALING_OFFSET + E4M3_EXPONENT_BIAS) as u8;
        let gs_magn = f32_to_fp8_e4m3(gs[i] * scaled_rms[i]).unwrap();
        for j in 0..k {
            let idx = i * k + j;
            let q = quantized[idx];
            let magn = q & 0x7F;
            let group_start = idx - (j % DOWNSCALE_COIN_BLOCK);
            let coin = (mixed[group_start].to_bits() >> DOWNSCALE_COIN_SHIFT) & 0x7F;
            let in_strip = magn < gs_magn && (coin as f32) < DOWNSCALE_COIN_THRESHOLD;
            if in_strip {
                let sign = (q >> E4M3_SIGN_SHIFT) & 1;
                out[idx] = f32_to_fp8_e4m3(fp8_e4m3_to_f32(
                    (sign << E4M3_SIGN_SHIFT) | (safe_exp << E4M3_EXP_SHIFT) | ((q & 0x07) | 1),
                ))
                .unwrap();
            } else {
                out[idx] = q;
            }
        }
    }
    out
}

static CANARY_LAYER_A_GOLDEN_XOR: OnceLock<[u32; 8]> = OnceLock::new();

/// Computes the 0-ULP CPU golden 256-bit XOR of all 64 `16x32` tile digests for the static
/// Layer A `256x128x1024` fixture once on the bounded `cpu_verify_pool()` Rayon pool.
pub fn canary_layer_a_expected_digest_xor() -> &'static [u32; 8] {
    CANARY_LAYER_A_GOLDEN_XOR.get_or_init(|| {
        cpu_verify_pool().install(|| {
            let key_a: Hash256 = std::array::from_fn(|i| 0xA1u8.wrapping_add(i as u8));
            let key_b: Hash256 = std::array::from_fn(|i| 0xB1u8.wrapping_add(i as u8));
            let p_a = encode_p_a_dense(
                CANARY_A_M as u32,
                CANARY_A_H as u32,
                HashId::Blake3Chunk1024,
            );
            let p_b = encode_p_b_dense(
                CANARY_A_K as u32,
                CANARY_A_N as u32,
                CANARY_A_W as u32,
                HashId::Blake3Chunk1024,
                Device::B200,
            );

            let b_int8 = cpu_gen_synthetic_int8(CANARY_A_N * CANARY_A_K, CANARY_A_B_SEED, 0, 1);
            let a_int8 =
                cpu_gen_synthetic_int8(CANARY_A_M * CANARY_A_K, CANARY_A_A_SEED, CANARY_A_NONCE, 0);

            let mk_unit_scale_bytes = |rows: usize| -> Vec<u8> {
                let n_scales = rows * (CANARY_A_K / BLOCK_SIZE);
                let mut bytes = Vec::with_capacity(n_scales * 2);
                for _ in 0..n_scales {
                    bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
                }
                bytes
            };
            let b_scales_bytes = mk_unit_scale_bytes(CANARY_A_N);
            let a_scales_bytes = mk_unit_scale_bytes(CANARY_A_M);

            let b_val_root = MerkleTree::with_chunk_len(&b_int8, key_b, CANARY_A_CHUNK_LEN)
                .unwrap()
                .root();
            let b_scale_root =
                MerkleTree::with_chunk_len(&b_scales_bytes, key_b, CANARY_A_CHUNK_LEN)
                    .unwrap()
                    .root();
            let mut hb_in = [0u8; 64];
            hb_in[..32].copy_from_slice(&b_val_root);
            hb_in[32..].copy_from_slice(&b_scale_root);
            let hash_b = blake3_digest(&hb_in, Some(key_b));

            let mut sb_in = [0u8; 83];
            sb_in[..32].copy_from_slice(&hash_b);
            sb_in[32..64].copy_from_slice(&key_b);
            sb_in[64..83].copy_from_slice(&p_b);
            let seed_b = hash_labelled(&sb_in, LABEL_SEED_B, None);
            let noise_key_b = subkey(LABEL_NOISE_LINE, Some(&seed_b));

            let a_val_root = MerkleTree::with_chunk_len(&a_int8, key_a, CANARY_A_CHUNK_LEN)
                .unwrap()
                .root();
            let a_scale_root =
                MerkleTree::with_chunk_len(&a_scales_bytes, key_a, CANARY_A_CHUNK_LEN)
                    .unwrap()
                    .root();
            let mut ha_in = [0u8; 64];
            ha_in[..32].copy_from_slice(&a_val_root);
            ha_in[32..].copy_from_slice(&a_scale_root);
            let hash_a = blake3_digest(&ha_in, Some(key_a));

            let mut sa_in = [0u8; 105];
            sa_in[..32].copy_from_slice(&hash_a);
            sa_in[32..64].copy_from_slice(&seed_b);
            sa_in[64..96].copy_from_slice(&key_a);
            sa_in[96..105].copy_from_slice(&p_a);
            let seed_a = hash_labelled(&sa_in, LABEL_SEED_A, None);
            let noise_key_a = subkey(LABEL_NOISE_LINE, Some(&seed_a));
            let jackpot_key = subkey(LABEL_JACKPOT, Some(&seed_a));

            let eb = cpu_noise_lines(noise_key_b, 1, 0, CANARY_A_N as u32);
            let fb = cpu_noise_lines(noise_key_b, 1, 1, CANARY_A_K as u32);
            let fa = cpu_noise_lines(noise_key_b, 0, 1, CANARY_A_K as u32);
            let ea = cpu_noise_lines(noise_key_a, 0, 0, CANARY_A_M as u32);

            let b_fp8 = cpu_noisy_quantize_unit_scales(&b_int8, &eb, &fb, CANARY_A_N, CANARY_A_K);
            let a_fp8 = cpu_noisy_quantize_unit_scales(&a_int8, &ea, &fa, CANARY_A_M, CANARY_A_K);
            let c = matmul_fp8_parallel(&a_fp8, &b_fp8, None, CANARY_A_M, CANARY_A_N, CANARY_A_K)
                .expect("Layer A CPU B200 matmul");

            let mut xor_acc = [0u32; 8];
            for tr in 0..(CANARY_A_M / CANARY_A_H) {
                for tc in 0..(CANARY_A_N / CANARY_A_W) {
                    let mut msg = [0u8; 64];
                    for r in 0..CANARY_A_H {
                        let mut fold = 0u32;
                        let row_base = (tr * CANARY_A_H + r) * CANARY_A_N + (tc * CANARY_A_W);
                        for col in 0..CANARY_A_W {
                            let w = c[row_base + col].to_bits();
                            fold = fold
                                .wrapping_mul(0x9E37_79B1)
                                .wrapping_add(w)
                                .rotate_left(13);
                        }
                        msg[r * 4..(r + 1) * 4].copy_from_slice(&fold.to_le_bytes());
                    }
                    let dig = blake3_digest(&msg, Some(jackpot_key));
                    for w in 0..8 {
                        let word = u32::from_le_bytes(dig[w * 4..(w + 1) * 4].try_into().unwrap());
                        xor_acc[w] ^= word;
                    }
                }
            }
            xor_acc
        })
    })
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CanaryLayerASummary {
    pub raw: Fp8CanaryLayerAReport,
    pub elapsed_ms: f64,
    pub expected_digest_xor: [u32; 8],
}

#[allow(dead_code)]
impl CanaryLayerASummary {
    pub fn passed(&self) -> bool {
        self.raw.sm_fault_count == 0
            && self.raw.sms_tested == self.raw.sm_count
            && self.raw.digest_xor == self.expected_digest_xor
    }
}

/// Runs Layer A (All-SM Hot-Die Golden Mirror) on an existing `GpuPipeline`'s static canary slab.
/// Asserts 100% SM coverage (`sms_tested == sm_count`), `sm_fault_count == 0`, and exact 0-ULP
/// 256-bit digest XOR parity against the CPU golden oracle.
pub fn run_canary_layer_a(pipe: &mut GpuPipeline, iters: u32) -> Result<CanaryLayerASummary> {
    let expected = *canary_layer_a_expected_digest_xor();
    let t0 = Instant::now();
    let raw = pipe.run_canary_layer_a(&expected, iters.max(1))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = CanaryLayerASummary {
        raw,
        elapsed_ms,
        expected_digest_xor: expected,
    };
    if raw.sm_fault_count > 0 || raw.digest_xor != expected {
        bail!(
            "Layer A SDC CANARY FAILURE: faults={} first_smid={} word={} got={:#010x} != exp={:#010x} (sms_tested={}/{})",
            raw.sm_fault_count,
            raw.first_fault_smid,
            raw.first_fault_word,
            raw.first_fault_got,
            raw.first_fault_expected,
            raw.sms_tested,
            raw.sm_count
        );
    }
    ensure!(
        raw.sms_tested == raw.sm_count,
        "Layer A SM coverage incomplete: tested {}/{} SMs",
        raw.sms_tested,
        raw.sm_count
    );
    Ok(summary)
}

/// Runs Layer A on `pipe` and returns either the passing summary or a structured `SdcFaultContext`
/// preserving `first_fault_smid` and `sm_fault_mask` for `VfBackoffController` (distinguishing
/// recoverable SDC mismatches from CUDA driver/runtime errors).
pub fn run_canary_layer_a_checked(
    pipe: &mut GpuPipeline,
    iters: u32,
) -> Result<std::result::Result<CanaryLayerASummary, SdcFaultContext>> {
    let expected = *canary_layer_a_expected_digest_xor();
    let t0 = Instant::now();
    let raw = pipe.run_canary_layer_a(&expected, iters.max(1))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = CanaryLayerASummary {
        raw,
        elapsed_ms,
        expected_digest_xor: expected,
    };
    if raw.sm_fault_count > 0 || raw.digest_xor != expected {
        let fault_smid = (raw.first_fault_smid < raw.sm_count).then_some(raw.first_fault_smid);
        let mask_any = raw.sm_fault_mask.iter().any(|&w| w != 0);
        return Ok(Err(SdcFaultContext {
            layer: SdcTriggerLayer::Golden,
            detail: format!(
                "Layer A SDC mismatch: faults={} first_smid={} word={} got={:#010x} != exp={:#010x} (sms_tested={}/{})",
                raw.sm_fault_count,
                raw.first_fault_smid,
                raw.first_fault_word,
                raw.first_fault_got,
                raw.first_fault_expected,
                raw.sms_tested,
                raw.sm_count
            ),
            fault_smid,
            fault_sm_mask: mask_any.then_some(raw.sm_fault_mask),
        }));
    }
    if raw.sms_tested < raw.sm_count {
        return Ok(Err(SdcFaultContext {
            layer: SdcTriggerLayer::Golden,
            detail: format!(
                "Layer A SM coverage incomplete: tested {}/{} SMs",
                raw.sms_tested, raw.sm_count
            ),
            fault_smid: None,
            fault_sm_mask: None,
        }));
    }
    Ok(Ok(summary))
}

/// Runs Layer A standalone on `device_idx` by creating a lightweight `256x128x1024` pipeline.
#[allow(dead_code)]
pub fn run_canary_layer_a_standalone(device_idx: i32, iters: u32) -> Result<CanaryLayerASummary> {
    let cfg = Fp8PipelineConfig {
        device_idx,
        m: CANARY_A_M as i32,
        n: CANARY_A_N as i32,
        k: CANARY_A_K as i32,
        lottery_h: CANARY_A_H as i32,
        lottery_w: CANARY_A_W as i32,
        chunk_len: CANARY_A_CHUNK_LEN as i32,
        gemm_cfg: Fp8GemmConfig {
            mode: GemmMode::MxF8F6F4 as i32,
            swizzle_group: 1,
            blocks_per_sm: 0,
            block_k: 64,
            stages: 3,
        },
        vram_budget_bytes: 256 * 1024 * 1024,
    };
    let mut pipe = GpuPipeline::new(cfg)?;
    run_canary_layer_a(&mut pipe, iters)
}

/// Computes a compact Bitcoin-style `nbits` target calibrated to yield ~`target_hits` across
/// `rounds` rounds of an `m x n x k` pipeline (for Layer B live-arena DMR + async CPU verification).
pub fn compute_easy_nbits_for_target_hits(
    m: i32,
    n: i32,
    k: i32,
    rounds: u32,
    target_hits: u32,
) -> u32 {
    // Expected hits = rounds * M * N * K * target / 2^256
    // => target = target_hits * 2^256 / (rounds * M * N * K).
    let work = (rounds.max(1) as u128)
        .saturating_mul(m.max(1) as u128)
        .saturating_mul(n.max(1) as u128)
        .saturating_mul(k.max(1) as u128);
    let desired = target_hits.max(1) as f64;
    let target_log2 = 256.0 + desired.log2() - (work as f64).log2();
    let clamped_log2 = target_log2.clamp(24.0, 250.0);
    // Compact target = mantissa * 2^(8 * (exp - 3)), with mantissa in [0x008000, 0x7FFFFF] (15..23 bits).
    let exp = (((clamped_log2 - 22.0) / 8.0).ceil() as i32 + 3).clamp(4, 32) as u32;
    let shift = 8.0 * (exp as f64 - 3.0);
    let mant = (2.0f64.powf(clamped_log2 - shift)).round() as u32;
    let mant = mant.clamp(0x0080_00, 0x7F_FFFF);
    (exp << 24) | mant
}

/// Extracted Layer B canary hit ready for asynchronous `verify_plain_proof_v4` on `cpu_verify_pool()`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct LayerBPendingProof {
    pub hit: Fp8HitRecord,
    pub openings: ExtractedHitOpenings,
    pub proposed_header: IncompleteBlockHeader,
    pub ancestor_header: BlockHeader,
    pub ancestor_chain: Vec<BlockHeader>,
    pub easy_nbits: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lottery_h: u32,
    pub lottery_w: u32,
    pub chunk_len: usize,
}

impl LayerBPendingProof {
    /// Verifies this extracted Layer B hit synchronously via `verify_plain_proof_v4`.
    pub fn verify(&self) -> Result<()> {
        let hash_id = HashId::from_chunk_len(self.chunk_len)
            .ok_or_else(|| anyhow::anyhow!("invalid chunk_len {}", self.chunk_len))?;
        let proof = build_dense_plain_proof_v4(
            self.ancestor_header,
            self.ancestor_chain.clone(),
            self.m,
            self.n,
            self.k,
            self.lottery_h,
            self.lottery_w,
            hash_id,
            self.openings.a_values.clone(),
            self.openings.a_scales.clone(),
            self.openings.b_values.clone(),
            self.openings.b_scales.clone(),
        );
        verify_plain_proof_v4(&self.proposed_header, &proof, Some(self.easy_nbits))
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CanaryLayerBSummary {
    pub raw: Fp8CanaryLayerBReport,
    pub elapsed_ms: f64,
    pub easy_nbits: u32,
    pub extracted_hits: usize,
}

/// Runs Layer B (Zero-Rebuild Live-Arena DMR) on `pipe`, asserts DMR digest+hit equality, and
/// extracts up to 4 hit openings (`< 0.2 ms`) so the caller can immediately resume GPU mining
/// and dispatch `LayerBPendingProof::verify` asynchronously onto `cpu_verify_pool()`.
pub fn run_canary_layer_b_extract(
    pipe: &mut GpuPipeline,
    proposed_header: &IncompleteBlockHeader,
    ancestor_header: &BlockHeader,
    ancestor_chain: &[BlockHeader],
    canary_nonce: u64,
) -> Result<(CanaryLayerBSummary, Vec<LayerBPendingProof>)> {
    let cfg = *pipe.config();
    let easy_nbits = compute_easy_nbits_for_target_hits(cfg.m, cfg.n, cfg.k, 2, 20);
    let easy_bound_le = compute_difficulty_bound_le(
        easy_nbits,
        cfg.lottery_h as u32,
        cfg.lottery_w as u32,
        cfg.k as u32,
    );
    let t0 = Instant::now();
    let (raw, hits) = pipe.run_canary_layer_b(canary_nonce, &easy_bound_le, 4)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if raw.dmr_match == 0 {
        bail!(
            "Layer B DMR SDC CANARY FAILURE: rounds=({},{}) hits=({},{}) xor1={:08x?} != xor2={:08x?}",
            raw.rounds_burst1,
            raw.rounds_burst2,
            raw.hits_burst1,
            raw.hits_burst2,
            raw.burst1_digest_xor,
            raw.burst2_digest_xor
        );
    }

    let mut pending = Vec::with_capacity(hits.len());
    for hit in hits {
        let openings = pipe.extract_opening_for_hit(&hit)?;
        pending.push(LayerBPendingProof {
            hit,
            openings,
            proposed_header: *proposed_header,
            ancestor_header: *ancestor_header,
            ancestor_chain: ancestor_chain.to_vec(),
            easy_nbits,
            m: cfg.m as u32,
            n: cfg.n as u32,
            k: cfg.k as u32,
            lottery_h: cfg.lottery_h as u32,
            lottery_w: cfg.lottery_w as u32,
            chunk_len: cfg.chunk_len as usize,
        });
    }

    let summary = CanaryLayerBSummary {
        raw,
        elapsed_ms,
        easy_nbits,
        extracted_hits: pending.len(),
    };
    Ok((summary, pending))
}

/// Runs Layer B DMR and synchronously verifies all extracted hits on `cpu_verify_pool()`.
pub fn run_canary_layer_b_sync(
    pipe: &mut GpuPipeline,
    proposed_header: &IncompleteBlockHeader,
    ancestor_header: &BlockHeader,
    ancestor_chain: &[BlockHeader],
    canary_nonce: u64,
) -> Result<(CanaryLayerBSummary, usize)> {
    let (summary, pending) = run_canary_layer_b_extract(
        pipe,
        proposed_header,
        ancestor_header,
        ancestor_chain,
        canary_nonce,
    )?;
    let verified = cpu_verify_pool().install(|| -> Result<usize> {
        for p in &pending {
            p.verify()?;
        }
        Ok(pending.len())
    })?;
    Ok((summary, verified))
}

// ---- Per-GPU Closed-Loop Automatic V/f Backoff Controller (Research 10) ----

pub const VF_BACKOFF_OFFSET_STEP_MHZ: i32 = 15;
pub const VF_BACKOFF_CLOCK_STEP_MHZ: u32 = 30;
pub const VF_BACKOFF_CLOCK_FLOOR_MHZ: u32 = 1200;
pub const VF_BACKOFF_MAX_STEPS: u32 = 6;
pub const VF_BACKOFF_MAX_CONSEC_REQUAL_FAILS: u32 = 2;
pub const VF_PROBATION_SECS: u64 = 10 * 60;
pub const VF_PROBATION_CANARY_SECS: u64 = 2 * 60;
pub const VF_LAYER_A_DEFAULT_SECS: u64 = 90;
pub const VF_SETTLE_DELAY_MS: u64 = 150;
pub const LOCAL_VERIFY_WINDOW_SECS: u64 = 30 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfBackoffState {
    Mining,
    Validating,
    Probation,
    Fatal,
}

impl VfBackoffState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mining => "mining",
            Self::Validating => "validating",
            Self::Probation => "probation",
            Self::Fatal => "fatal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdcTriggerLayer {
    Golden,
    Dmr,
    LocalVerify,
}

impl SdcTriggerLayer {
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Golden => "golden",
            Self::Dmr => "dmr",
            Self::LocalVerify => "local_verify",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SdcFaultContext {
    pub layer: SdcTriggerLayer,
    pub detail: String,
    pub fault_smid: Option<u32>,
    pub fault_sm_mask: Option<[u32; 8]>,
}

pub fn format_sm_mask_hex(mask: &[u32; 8]) -> String {
    let mut s = String::from("0x");
    let mut started = false;
    for &w in mask.iter().rev() {
        if started {
            s.push_str(&format!("{w:08x}"));
        } else if w != 0 {
            s.push_str(&format!("{w:x}"));
            started = true;
        }
    }
    if !started {
        s.push('0');
    }
    s
}

/// Hardware V/f actuation abstraction allowing deterministic unit tests of `VfBackoffController`.
pub trait VfClockActuator {
    fn get_core_offset_mhz(&mut self) -> std::result::Result<i32, String>;
    fn set_core_offset_mhz(&mut self, offset_mhz: i32) -> std::result::Result<(), String>;
    fn set_gpu_locked_clock_mhz(&mut self, max_clock_mhz: u32) -> std::result::Result<(), String>;
    fn settle(&mut self, dur: Duration);
}

pub struct NvmlVfActuator {
    session: Arc<NvmlSession>,
    handle: NvmlGpuHandle,
    external_vf: crate::lact::ExternalVfState,
    override_external_vf: bool,
    sm_full_lock: bool,
}

impl NvmlVfActuator {
    pub fn try_for_pci(pci_bus_id: &str) -> Option<Self> {
        let session = NvmlSession::shared()?;
        let handle = session.device_by_pci_bus_id(pci_bus_id).ok()?;
        let external_vf = crate::lact::detect_external_vf(pci_bus_id);
        Some(Self {
            session,
            handle,
            external_vf,
            override_external_vf: false,
            sm_full_lock: false,
        })
    }

    /// Configures D12 external V/f curve guard and OQ-027 full-lock preservation for SDC backoff.
    pub fn with_guards(
        mut self,
        external_vf: crate::lact::ExternalVfState,
        override_external_vf: bool,
        sm_full_lock: bool,
    ) -> Self {
        self.external_vf = external_vf;
        self.override_external_vf = override_external_vf;
        self.sm_full_lock = sm_full_lock;
        self
    }
}

impl VfClockActuator for NvmlVfActuator {
    fn get_core_offset_mhz(&mut self) -> std::result::Result<i32, String> {
        self.session
            .get_core_clock_offset_mhz(&self.handle)
            .map_err(|rc| format!("NVML get_core_clock_offset_mhz rc={rc}"))
    }

    fn set_core_offset_mhz(&mut self, offset_mhz: i32) -> std::result::Result<(), String> {
        // D12 guard: never clobber an active LACT per-point V/f curve on canary SDC backoff.
        crate::lact::check_core_offset_write(
            &self.external_vf,
            self.override_external_vf,
            offset_mhz,
        )?;
        self.session
            .set_core_clock_offset_mhz(&self.handle, offset_mhz)
            .map_err(|rc| format!("NVML set_core_clock_offset_mhz({offset_mhz}) rc={rc}"))
    }

    fn set_gpu_locked_clock_mhz(&mut self, max_clock_mhz: u32) -> std::result::Result<(), String> {
        // OQ-027: preserve a full SM lock (min = max) when a memory lock is active so SDC backoff
        // does not accidentally collapse the L2 clock into a cap.
        let min_mhz = if self.sm_full_lock {
            max_clock_mhz
        } else {
            210
        };
        self.session
            .set_gpu_locked_clocks(&self.handle, min_mhz, max_clock_mhz)
            .map_err(|rc| format!("NVML set_gpu_locked_clocks({min_mhz}, {max_clock_mhz}) rc={rc}"))
    }

    fn settle(&mut self, dur: Duration) {
        std::thread::sleep(dur);
    }
}

/// Offset one autotune `-15 MHz` step below `cur_offset_mhz`: never under the backoff floor and
/// never above `offset_cap_mhz`, the GPU's autotune cap (+210 MHz, or its widened band cap; the
/// cap wins if the floor is configured above it). A step-down from +480 goes to +465, it does
/// not collapse to +210.
pub fn autotune_stepdown_target_mhz(
    cur_offset_mhz: i32,
    backoff_floor_mhz: i32,
    offset_cap_mhz: i32,
) -> i32 {
    (cur_offset_mhz - VF_BACKOFF_OFFSET_STEP_MHZ)
        .max(backoff_floor_mhz)
        .min(offset_cap_mhz)
}

/// Widened band (offset above +210 MHz): Layer B DMR runs 16+16 rounds every 30 s
/// (R3-10 §2.4, 8 back-to-back 2+2 calls; host-side only).
pub const VF_WIDENED_LAYER_B_SECS: u64 = 30;
/// Back-to-back 2+2-round Layer B calls per widened-band check (16+16 rounds).
pub const VF_WIDENED_LAYER_B_CALLS: u32 = 8;

/// Whether the live offset is in the widened SDC-gated band (above the +210 MHz base cap).
pub fn in_widened_band(core_offset_mhz: Option<i32>) -> bool {
    core_offset_mhz.is_some_and(|o| o > crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ)
}

/// Layer B period (s) and back-to-back 2+2 calls per check for a GPU at `core_offset_mhz`:
/// the configured cadence at or below +210 MHz, at most 30 s and 16+16 rounds above it.
pub fn layer_b_cadence(configured_period_secs: u64, core_offset_mhz: Option<i32>) -> (u64, u32) {
    if configured_period_secs > 0 && in_widened_band(core_offset_mhz) {
        (
            configured_period_secs.min(VF_WIDENED_LAYER_B_SECS),
            VF_WIDENED_LAYER_B_CALLS,
        )
    } else {
        (configured_period_secs, 1)
    }
}

/// With autotune off, an escalated warning is logged on every this-many consecutive SDC canary
/// failures on one GPU (Q2).
pub const OBSERVED_CANARY_ESCALATE_EVERY: u32 = 5;

/// Autotune-off (`VfBackoffOutcome::ObservedOnly`) canary failure streak of one GPU (Q2). Mining
/// continues with no quarantine and no tune change; every [`OBSERVED_CANARY_ESCALATE_EVERY`]
/// consecutive failures produce a louder warning. A passing canary round resets the streak.
#[derive(Debug, Clone, Default)]
pub struct ObservedCanaryStreak {
    consecutive: u32,
    total: u64,
}

impl ObservedCanaryStreak {
    /// A canary round passed on this GPU.
    pub fn record_pass(&mut self) {
        self.consecutive = 0;
    }

    /// Records one observed failure; returns the escalated warning when one is due.
    pub fn record_failure(&mut self, canonical_pci: &str) -> Option<String> {
        self.consecutive = self.consecutive.saturating_add(1);
        self.total = self.total.saturating_add(1);
        if !self
            .consecutive
            .is_multiple_of(OBSERVED_CANARY_ESCALATE_EVERY)
        {
            return None;
        }
        Some(format!(
            "WARNING: {} consecutive SDC canary failures on pci={canonical_pci} ({} total). Autotune is off, so the tune is left exactly as configured and this GPU keeps mining; every share is still CPU-verified (VerifiedPlainProofV4) before submission, so no invalid share reaches the pool, but hits may be lost. Lower the clock/offset or run with --autotune if this persists.",
            self.consecutive, self.total
        ))
    }
}

/// How one SDC canary layer run ended, for [`CanarySchedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanaryRun {
    Passed,
    /// The layer ran and reported an SDC fault.
    Faulted,
    /// The layer could not run to completion (CUDA error); it is retried after recovery.
    CudaError,
}

/// Due times of the two SDC canary layers for one GPU worker. A layer that ran (pass or SDC
/// fault) is rescheduled at its cadence, so a persistent fault that is only observed (autotune
/// off) is re-checked at the normal cadence instead of on every burst.
#[derive(Debug, Clone, Copy)]
pub struct CanarySchedule {
    /// Layer B period; `0` disables both layers.
    period_secs: u64,
    next_layer_a_at: Instant,
    next_layer_b_at: Instant,
}

impl CanarySchedule {
    pub fn new(
        now: Instant,
        period_secs: u64,
        layer_a_phase_secs: u64,
        layer_b_phase_secs: u64,
    ) -> Self {
        Self {
            period_secs,
            next_layer_a_at: now
                + Duration::from_secs(VF_LAYER_A_DEFAULT_SECS.saturating_add(layer_a_phase_secs)),
            next_layer_b_at: now
                + Duration::from_secs(period_secs.saturating_add(layer_b_phase_secs)),
        }
    }

    pub fn layer_a_due(&self, now: Instant) -> bool {
        self.period_secs > 0 && now >= self.next_layer_a_at
    }

    /// During probation Layer B follows Layer A's (2 min) cadence.
    pub fn layer_b_due(&self, now: Instant, probation: bool) -> bool {
        self.period_secs > 0
            && (now >= self.next_layer_b_at || (probation && self.layer_a_due(now)))
    }

    pub fn record_layer_a(&mut self, now: Instant, cadence: Duration, run: CanaryRun) {
        if run != CanaryRun::CudaError {
            self.next_layer_a_at = now + cadence;
        }
    }

    #[allow(dead_code)]
    pub fn record_layer_b(&mut self, now: Instant, run: CanaryRun) {
        self.record_layer_b_every(now, run, self.period_secs);
    }

    /// Like [`Self::record_layer_b`] with an explicit period (the widened-band cadence).
    pub fn record_layer_b_every(&mut self, now: Instant, run: CanaryRun, period_secs: u64) {
        if run != CanaryRun::CudaError {
            self.next_layer_b_at = now + Duration::from_secs(period_secs.max(1));
        }
    }

    /// After a recovered V/f step-down both layers run at the probation cadence.
    pub fn enter_probation(&mut self, now: Instant, cadence: Duration) {
        self.next_layer_a_at = now + cadence;
        self.next_layer_b_at = now + cadence;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VfBackoffOutcome {
    RecoveredProbation {
        new_offset_mhz: Option<i32>,
        new_core_clock_mhz: Option<u32>,
        steps_taken: u32,
        persisted_path: Option<PathBuf>,
    },
    EscalateFatal {
        reason: String,
    },
    /// Autotune off: the fault is logged and counted, the configured tune is left as set and
    /// mining continues (tune policy: no automatic step-down outside autotune).
    ObservedOnly {
        detail: String,
    },
}

/// Per-GPU closed-loop V/f backoff state machine keyed by canonical PCI Bus ID.
/// Implements an asymmetric downward-only `-15 MHz` core offset ratchet (with `-30 MHz` locked
/// core clock secondary fallback down to `1200 MHz`), mandatory NVML read-back verification,
/// `150 ms` PLL settle, `3x Layer A + 1x Layer B` requalification, `10m` probation (`2m` canary
/// cadence), and atomic `vf_<pci>.toml` persistence.
pub struct VfBackoffController {
    pci_bus_id: String,
    state: VfBackoffState,
    backoff_floor_mhz: i32,
    current_core_offset_mhz: Option<i32>,
    locked_core_clock_mhz: Option<u32>,
    steps_taken: u32,
    consecutive_requal_fails: u32,
    probation_started_at: Option<Instant>,
    last_fault_smid: Option<u32>,
    last_fault_sm_mask: Option<[u32; 8]>,
    stock_vf_fault_sm_mask: [u32; 8],
    local_verify_fail_times: Vec<Instant>,
    use_vf_profile: bool,
    /// Autotune scope (closed-loop step-downs); `false` = observe-only.
    autotune: bool,
    vf_profile_path_override: Option<PathBuf>,
    /// `vf_<pci>.toml` v2 slot this GPU is running (`efficiency` / `balanced` / `max`), so a
    /// step-down only rewrites that slot (R2 W1-c5).
    vf_profile_slot: Option<String>,
    /// D12: `false` while an external (LACT) V/f curve is active. NVML then reads offset 0
    /// (not stock V/f) and any offset write would replace the curve, so the controller only
    /// steps a locked core clock down, never persists an offset, and escalates otherwise.
    allow_offset_writes: bool,
    /// Autotune core offset cap of this GPU (+210 MHz, or its widened band cap).
    offset_cap_mhz: i32,
}

impl VfBackoffController {
    pub fn new(
        pci_bus_id: impl Into<String>,
        backoff_floor_mhz: i32,
        initial_core_offset_mhz: Option<i32>,
        locked_core_clock_mhz: Option<u32>,
        use_vf_profile: bool,
    ) -> Self {
        Self {
            pci_bus_id: normalize_pci_bus_id(&pci_bus_id.into()),
            state: VfBackoffState::Mining,
            backoff_floor_mhz,
            current_core_offset_mhz: initial_core_offset_mhz,
            locked_core_clock_mhz,
            steps_taken: 0,
            consecutive_requal_fails: 0,
            probation_started_at: None,
            last_fault_smid: None,
            last_fault_sm_mask: None,
            stock_vf_fault_sm_mask: [0u32; 8],
            local_verify_fail_times: Vec::new(),
            use_vf_profile,
            vf_profile_path_override: None,
            vf_profile_slot: None,
            autotune: true,
            allow_offset_writes: true,
            offset_cap_mhz: crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ,
        }
    }

    /// D12: `false` when an external V/f curve is active on this GPU (see `allow_offset_writes`).
    pub fn with_offset_writes(mut self, allow: bool) -> Self {
        self.allow_offset_writes = allow;
        self
    }

    /// The GPU's autotune offset cap (`PerGpuOverride::autotune_offset_cap_mhz`).
    pub fn with_offset_cap(mut self, cap_mhz: i32) -> Self {
        self.offset_cap_mhz = cap_mhz;
        self
    }

    /// Tune policy: closed-loop V/f step-downs are autotune scope. `false` makes the controller
    /// observe-only: faults are reported, the configured tune is never changed.
    pub fn with_autotune(mut self, autotune: bool) -> Self {
        self.autotune = autotune;
        self
    }

    /// Records which v2 profile slot is active (from `VfProfileV2::select_preset`).
    pub fn with_profile_slot(mut self, slot: Option<String>) -> Self {
        self.vf_profile_slot = slot;
        self
    }

    #[cfg(test)]
    pub fn with_profile_path(mut self, path: PathBuf) -> Self {
        self.vf_profile_path_override = Some(path);
        self
    }

    #[allow(dead_code)]
    pub fn state(&self) -> VfBackoffState {
        self.state
    }

    pub fn steps_taken(&self) -> u32 {
        self.steps_taken
    }

    #[allow(dead_code)]
    pub fn current_core_offset_mhz(&self) -> Option<i32> {
        self.current_core_offset_mhz
    }

    #[allow(dead_code)]
    pub fn locked_core_clock_mhz(&self) -> Option<u32> {
        self.locked_core_clock_mhz
    }

    pub fn last_fault_smid(&self) -> Option<u32> {
        self.last_fault_smid
    }

    pub fn is_probation(&self) -> bool {
        self.state == VfBackoffState::Probation
    }

    /// Records a local `verify_plain_proof_v4` failure inside the 30-minute sliding window
    /// and returns the total number of failures within the window.
    pub fn record_local_verify_failure(&mut self, now: Instant) -> usize {
        let window = Duration::from_secs(LOCAL_VERIFY_WINDOW_SECS);
        self.local_verify_fail_times
            .retain(|&ts| now.saturating_duration_since(ts) <= window);
        self.local_verify_fail_times.push(now);
        self.local_verify_fail_times.len()
    }

    /// Advances probation back to `Mining` once 10 minutes have elapsed cleanly without SDC.
    pub fn tick_probation(&mut self, now: Instant) -> bool {
        if self.state == VfBackoffState::Probation
            && let Some(started) = self.probation_started_at
            && now.saturating_duration_since(started) >= Duration::from_secs(VF_PROBATION_SECS)
        {
            self.state = VfBackoffState::Mining;
            self.probation_started_at = None;
            return true;
        }
        false
    }

    pub fn layer_a_cadence(&self) -> Duration {
        if self.state == VfBackoffState::Probation {
            Duration::from_secs(VF_PROBATION_CANARY_SECS)
        } else {
            Duration::from_secs(VF_LAYER_A_DEFAULT_SECS)
        }
    }

    fn persist_profile(&self, new_offset: i32, new_clock: Option<u32>) -> Option<PathBuf> {
        // D12: the saved offset is not what runs under an external curve; never rewrite it.
        if !self.use_vf_profile || !self.allow_offset_writes {
            return None;
        }
        let mask_hex = self.last_fault_sm_mask.as_ref().map(format_sm_mask_hex);
        if let Some(ref p) = self.vf_profile_path_override {
            match VfProfile::persist_stepdown_at_path(
                p,
                self.vf_profile_slot.as_deref(),
                new_offset,
                new_clock,
                mask_hex,
            ) {
                Ok(Some(_)) => Some(p.clone()),
                Ok(None) => None,
                Err(e) => {
                    warn!(
                        "[vf-backoff][pci={}] warning: failed to persist stepped-down VfProfile to {}: {e:#}",
                        self.pci_bus_id,
                        p.display()
                    );
                    None
                }
            }
        } else {
            match VfProfile::persist_stepdown_for_pci(
                &self.pci_bus_id,
                self.vf_profile_slot.as_deref(),
                new_offset,
                new_clock,
                mask_hex,
            ) {
                Ok(path) => path,
                Err(e) => {
                    warn!(
                        "[vf-backoff][pci={}] warning: failed to persist stepped-down VfProfile: {e:#}",
                        self.pci_bus_id
                    );
                    None
                }
            }
        }
    }

    /// Called before exiting `EX_GPU_FATAL (42)` or quarantining on a sticky CUDA fault
    /// (`46/700/715/716/719`) when `--use-vf-profile` is active, stepping the saved profile down
    /// `-15 MHz` atomically to break infinite `systemd`/HiveOS boot-loops.
    #[allow(dead_code)]
    pub fn persist_sticky_fatal_stepdown(&mut self, live_offset: Option<i32>) -> Option<PathBuf> {
        if !self.use_vf_profile {
            return None;
        }
        let cur = live_offset.or(self.current_core_offset_mhz).unwrap_or(0);
        let next = autotune_stepdown_target_mhz(cur, self.backoff_floor_mhz, self.offset_cap_mhz);
        self.state = VfBackoffState::Fatal;
        self.persist_profile(next, self.locked_core_clock_mhz)
    }

    /// Executes the closed-loop `-15 MHz` V/f backoff + `150 ms` settle + requalification
    /// (`3x Layer A + 1x Layer B`) state machine on a recoverable SDC fault.
    pub fn handle_recoverable_sdc<A, R>(
        &mut self,
        initial_fault: &SdcFaultContext,
        actuator: Option<&mut A>,
        mut requalify: R,
        now: Instant,
    ) -> VfBackoffOutcome
    where
        A: VfClockActuator,
        R: FnMut() -> std::result::Result<(), SdcFaultContext>,
    {
        if !self.autotune {
            // Autotune off: never touch the user's tune; report the fault and keep mining
            // (NVML is not needed for that, so `actuator` may be `None`).
            if let Some(smid) = initial_fault.fault_smid {
                self.last_fault_smid = Some(smid);
            }
            if let Some(mask) = initial_fault.fault_sm_mask {
                self.last_fault_sm_mask = Some(mask);
            }
            return VfBackoffOutcome::ObservedOnly {
                detail: initial_fault.detail.clone(),
            };
        }
        // Closed-loop backoff needs NVML to move the offset / clock lock.
        let Some(actuator) = actuator else {
            self.state = VfBackoffState::Fatal;
            return VfBackoffOutcome::EscalateFatal {
                reason: format!(
                    "NVML unavailable for closed-loop V/f backoff on pci={}: {}",
                    self.pci_bus_id, initial_fault.detail
                ),
            };
        };
        let mut active_fault = initial_fault.clone();
        loop {
            if let Some(smid) = active_fault.fault_smid {
                self.last_fault_smid = Some(smid);
            }
            if let Some(mask) = active_fault.fault_sm_mask {
                self.last_fault_sm_mask = Some(mask);
            }

            if self.steps_taken >= VF_BACKOFF_MAX_STEPS {
                self.state = VfBackoffState::Fatal;
                return VfBackoffOutcome::EscalateFatal {
                    reason: format!(
                        "V/f backoff budget exhausted ({}/{} steps = -{} MHz) on pci={}: {}",
                        self.steps_taken,
                        VF_BACKOFF_MAX_STEPS,
                        self.steps_taken as i32 * VF_BACKOFF_OFFSET_STEP_MHZ,
                        self.pci_bus_id,
                        active_fault.detail
                    ),
                };
            }

            // D12: under an external curve NVML reads 0 although the curve is not stock V/f,
            // so the offset is neither read as truth nor written.
            let cur_offset = if !self.allow_offset_writes {
                None
            } else {
                match actuator.get_core_offset_mhz() {
                    Ok(off) => {
                        self.current_core_offset_mhz = Some(off);
                        Some(off)
                    }
                    Err(e) => {
                        let suggested = (self.current_core_offset_mhz.unwrap_or(0)
                            - VF_BACKOFF_OFFSET_STEP_MHZ)
                            .max(self.backoff_floor_mhz);
                        self.state = VfBackoffState::Fatal;
                        return VfBackoffOutcome::EscalateFatal {
                            reason: format!(
                                "NVML core offset read failed on pci={} ({e}); manually lower LACT/nvidia-smi core offset to {suggested:+} MHz (trigger: {})",
                                self.pci_bus_id, active_fault.detail
                            ),
                        };
                    }
                }
            };

            // Hardware protection: never mask a persistent SM fault occurring at stock V/f (<= 0 MHz).
            if let Some(cur_offset) = cur_offset
                && cur_offset <= 0
            {
                if let Some(mask) = active_fault.fault_sm_mask {
                    let repeated_same_sm =
                        (0..8).any(|i| (self.stock_vf_fault_sm_mask[i] & mask[i]) != 0);
                    for i in 0..8 {
                        self.stock_vf_fault_sm_mask[i] |= mask[i];
                    }
                    if repeated_same_sm || self.locked_core_clock_mhz.is_none() {
                        self.state = VfBackoffState::Fatal;
                        return VfBackoffOutcome::EscalateFatal {
                            reason: format!(
                                "SM fault at stock V/f ({cur_offset:+} MHz, mask={}) on pci={}: {}",
                                format_sm_mask_hex(&mask),
                                self.pci_bus_id,
                                active_fault.detail
                            ),
                        };
                    }
                }
            }

            let mut stepped_offset: Option<i32> = None;
            let mut stepped_clock: Option<u32> = None;

            if let Some(cur_offset) = cur_offset
                && cur_offset > self.backoff_floor_mhz
            {
                // Never above the autotune cap, even when NVML holds a higher offset set by
                // another tool.
                let target_offset = autotune_stepdown_target_mhz(
                    cur_offset,
                    self.backoff_floor_mhz,
                    self.offset_cap_mhz,
                );
                if let Err(e) = actuator.set_core_offset_mhz(target_offset) {
                    self.state = VfBackoffState::Fatal;
                    return VfBackoffOutcome::EscalateFatal {
                        reason: format!(
                            "NVML core offset write denied on pci={} ({e}); manually set LACT/nvidia-smi core offset to {target_offset:+} MHz",
                            self.pci_bus_id
                        ),
                    };
                }
                match actuator.get_core_offset_mhz() {
                    Ok(readback) if (readback - target_offset).abs() <= 1 => {
                        self.current_core_offset_mhz = Some(readback);
                        stepped_offset = Some(readback);
                    }
                    Ok(readback) => {
                        self.state = VfBackoffState::Fatal;
                        return VfBackoffOutcome::EscalateFatal {
                            reason: format!(
                                "NVML core offset readback mismatch on pci={}: requested {target_offset:+} MHz, driver reported {readback:+} MHz; manually set LACT/nvidia-smi offset to {target_offset:+} MHz",
                                self.pci_bus_id
                            ),
                        };
                    }
                    Err(e) => {
                        self.state = VfBackoffState::Fatal;
                        return VfBackoffOutcome::EscalateFatal {
                            reason: format!(
                                "NVML core offset readback failed on pci={} ({e}); manually set LACT/nvidia-smi offset to {target_offset:+} MHz",
                                self.pci_bus_id
                            ),
                        };
                    }
                }
            } else if let Some(cur_clk) = self.locked_core_clock_mhz
                && cur_clk > VF_BACKOFF_CLOCK_FLOOR_MHZ
            {
                let target_clk = cur_clk
                    .saturating_sub(VF_BACKOFF_CLOCK_STEP_MHZ)
                    .max(VF_BACKOFF_CLOCK_FLOOR_MHZ);
                if let Err(e) = actuator.set_gpu_locked_clock_mhz(target_clk) {
                    self.state = VfBackoffState::Fatal;
                    return VfBackoffOutcome::EscalateFatal {
                        reason: format!(
                            "NVML secondary locked core clock step-down failed on pci={} ({e}); manually cap core clock to {target_clk} MHz",
                            self.pci_bus_id
                        ),
                    };
                }
                self.locked_core_clock_mhz = Some(target_clk);
                stepped_clock = Some(target_clk);
            } else if let Some(cur_offset) = cur_offset {
                self.state = VfBackoffState::Fatal;
                return VfBackoffOutcome::EscalateFatal {
                    reason: format!(
                        "SDC fault on pci={} already at core offset floor ({cur_offset:+} <= {:+} MHz) with no locked core clock headroom: {}",
                        self.pci_bus_id, self.backoff_floor_mhz, active_fault.detail
                    ),
                };
            } else {
                self.state = VfBackoffState::Fatal;
                return VfBackoffOutcome::EscalateFatal {
                    reason: format!(
                        "SDC fault on pci={} under an external (LACT) V/f curve with no locked core clock headroom: NVML offset writes are blocked there (D12; NVML's offset 0 is not stock V/f). Relax the LACT curve (e.g. `lact cli profile set Default`) or pass --override-external-vf: {}",
                        self.pci_bus_id, active_fault.detail
                    ),
                };
            }

            self.steps_taken += 1;
            self.state = VfBackoffState::Validating;
            actuator.settle(Duration::from_millis(VF_SETTLE_DELAY_MS));

            match requalify() {
                Ok(()) => {
                    self.consecutive_requal_fails = 0;
                    self.state = VfBackoffState::Probation;
                    self.probation_started_at = Some(now);
                    let persisted_offset = stepped_offset
                        .or(self.current_core_offset_mhz)
                        .unwrap_or(self.backoff_floor_mhz);
                    let persisted_path = self.persist_profile(persisted_offset, stepped_clock);
                    return VfBackoffOutcome::RecoveredProbation {
                        new_offset_mhz: self.current_core_offset_mhz,
                        new_core_clock_mhz: self.locked_core_clock_mhz,
                        steps_taken: self.steps_taken,
                        persisted_path,
                    };
                }
                Err(requal_fault) => {
                    self.consecutive_requal_fails += 1;
                    if let Some(smid) = requal_fault.fault_smid {
                        self.last_fault_smid = Some(smid);
                    }
                    if let Some(mask) = requal_fault.fault_sm_mask {
                        self.last_fault_sm_mask = Some(mask);
                    }
                    if self.consecutive_requal_fails >= VF_BACKOFF_MAX_CONSEC_REQUAL_FAILS {
                        self.state = VfBackoffState::Fatal;
                        return VfBackoffOutcome::EscalateFatal {
                            reason: format!(
                                "V/f backoff aborted after {} consecutive requalification failures on pci={}: {}",
                                self.consecutive_requal_fails, self.pci_bus_id, requal_fault.detail
                            ),
                        };
                    }
                    active_fault = requal_fault;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelftestReport {
    pub device_idx: i32,
    pub gpu_name: String,
    pub pci_bus_id: String,
    pub cc: (i32, i32),
    pub mxf8_canary: CanaryReport,
    pub plain_canary: CanaryReport,
    pub layer_a_canary: CanaryLayerASummary,
    pub layer_b_canary: CanaryLayerBSummary,
    pub layer_b_verified_hits: usize,
    pub tile_16x32_verified: usize,
    pub tile_4x128_verified: usize,
    pub tile_256x128_16x32_verified: usize,
    pub tile_256x128_4x128_verified: usize,
    pub nvml_display_active: Option<bool>,
    pub nvml_temp_c: Option<f64>,
    pub nvml_power_w: Option<f64>,
}

/// End-user hardware bit-exactness self-test (`fp8-miner selftest`).
pub fn run_selftest(device_idx: i32) -> Result<SelftestReport> {
    let info = get_device_info(device_idx)?;
    ensure!(
        info.cc_major >= 12,
        "GPU [{device_idx}] {} (cc={}.{}) does not support sm_120+ FP8 QMMA",
        info.name,
        info.cc_major,
        info.cc_minor
    );
    let canonical_pci = normalize_pci_bus_id(&info.pci_bus_id);

    // 1. Hardware 0-ULP B200 GEMM parity in both MxF8F6F4 and PlainF8 modes.
    let mxf8_canary = run_sdc_canary(device_idx, GemmMode::MxF8F6F4)?;
    let plain_canary = run_sdc_canary(device_idx, GemmMode::PlainF8)?;

    // 2. Full GPU-resident Certificate v4 pipeline verification on BOTH 256x128x1024 (gating
    //    production frag256x128_v2) and 128x128x1024 (gating fallback frag128), for both 16x32
    //    and 4x128 tiles, explicitly checking tile_a == 0 (mutated row 0) and tile_a > 0 hits.
    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x11u8; 32],
            merkle_root: [0x22u8; 32],
            timestamp: 1_770_000_000,
            nbits: 0x1f00_ffff,
        },
        proof_commitment: [0x33u8; 32],
    };
    let proposed = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x44u8; 32],
        timestamp: 1_770_000_194,
        nbits: 0x1f00_ffff,
    };

    let verify_tile = |m: i32,
                       n: i32,
                       lh: i32,
                       lw: i32,
                       seed: u64|
     -> Result<(GpuPipeline, usize)> {
        let cfg = Fp8PipelineConfig {
            device_idx,
            m,
            n,
            k: 1024,
            lottery_h: lh,
            lottery_w: lw,
            chunk_len: 1024,
            gemm_cfg: Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 8,
                blocks_per_sm: 1,
                block_k: 64,
                stages: 3,
            },
            vram_budget_bytes: 256 * 1024 * 1024,
        };
        let mut pipe = GpuPipeline::new(cfg)?;
        pipe.clear_hits()?;
        pipe.update_job_from_headers(1, &proposed, &parent, seed, proposed.nbits, true)?;
        let executed = pipe.run_rounds(1, 2, false)?;
        ensure!(executed == 2, "expected 2 rounds executed during selftest");
        let (hits, _ovf) = pipe.poll_hits(64)?;
        let hash_id = HashId::from_chunk_len(cfg.chunk_len as usize)
            .ok_or_else(|| anyhow::anyhow!("invalid chunk_len {}", cfg.chunk_len))?;

        let mut verified_zero = 0usize;
        let mut verified_nonzero = 0usize;
        for hit in &hits {
            let take = if hit.tile_a == 0 {
                verified_zero < 2
            } else {
                verified_nonzero < 2
            };
            if !take {
                continue;
            }
            let openings = pipe.extract_opening_for_hit(hit)?;
            let proof = build_dense_plain_proof_v4(
                parent,
                vec![],
                cfg.m as u32,
                cfg.n as u32,
                cfg.k as u32,
                cfg.lottery_h as u32,
                cfg.lottery_w as u32,
                hash_id,
                openings.a_values,
                openings.a_scales,
                openings.b_values,
                openings.b_scales,
            );
            verify_plain_proof_v4(&proposed, &proof, Some(proposed.nbits))?;
            if hit.tile_a == 0 {
                verified_zero += 1;
            } else {
                verified_nonzero += 1;
            }
        }
        ensure!(
            verified_zero >= 1 && verified_nonzero >= 1,
            "selftest {m}x{n} {lh}x{lw} expected hits for both tile_a==0 ({verified_zero}) and tile_a>0 ({verified_nonzero})"
        );
        Ok((pipe, verified_zero + verified_nonzero))
    };

    let (_p128_16, tile_16x32_verified) = verify_tile(128, 128, 16, 32, 0x5E1F_1632_0001)?;
    let (_p128_4, tile_4x128_verified) = verify_tile(128, 128, 4, 128, 0x5E1F_0480_0002)?;
    let (mut p256_16, tile_256x128_16x32_verified) =
        verify_tile(256, 128, 16, 32, 0x5E1F_2561_6003)?;
    let (_p256_4, tile_256x128_4x128_verified) = verify_tile(256, 128, 4, 128, 0x5E1F_2560_4004)?;

    // 3. Layer A (All-SM Hot-Die Golden Mirror: 100% SM coverage at 65,536 regs/SM co-residency)
    //    + Layer B (Zero-Rebuild Live-Arena DMR + CPU verify_plain_proof_v4).
    let layer_a_canary = run_canary_layer_a(&mut p256_16, 2)?;
    let (layer_b_canary, layer_b_verified_hits) = run_canary_layer_b_sync(
        &mut p256_16,
        &proposed,
        &parent,
        &[],
        CANARY_B_DEFAULT_NONCE,
    )?;
    ensure!(
        layer_b_canary.raw.used_full_digest_xor == 1,
        "selftest Layer B expected full-tile digest XOR on 256x128x1024 16x32"
    );

    // 4. NVML PCI-Bus-ID check (informational if NVML unavailable).
    let (nvml_display_active, nvml_temp_c, nvml_power_w) =
        if let Some(session) = NvmlSession::shared() {
            if let Ok(handle) = session.device_by_pci_bus_id(&canonical_pci) {
                let s = session.poll_device(&handle);
                ensure!(!s.gpu_lost, "NVML reported GPU lost on {canonical_pci}");
                (s.display_active, s.temp_c, s.power_w)
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

    Ok(SelftestReport {
        device_idx,
        gpu_name: info.name,
        pci_bus_id: canonical_pci,
        cc: (info.cc_major, info.cc_minor),
        mxf8_canary,
        plain_canary,
        layer_a_canary,
        layer_b_canary,
        layer_b_verified_hits,
        tile_16x32_verified,
        tile_4x128_verified,
        tile_256x128_16x32_verified,
        tile_256x128_4x128_verified,
        nvml_display_active,
        nvml_temp_c,
        nvml_power_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdc_canary_passes_zero_ulp_on_live_sm120_silicon() {
        if fp8_cuda_sys::device_count().unwrap_or(0) <= 0 {
            return;
        }
        let mx = run_sdc_canary(0, GemmMode::MxF8F6F4).expect("MxF8F6F4 canary must be 0-ULP");
        let pl = run_sdc_canary(0, GemmMode::PlainF8).expect("PlainF8 canary must be 0-ULP");
        assert_eq!(mx.checksum, pl.checksum);
        assert_eq!(mx.cells_checked, CANARY_M * CANARY_N);
    }

    #[test]
    fn layer_a_and_layer_b_canaries_pass_100pct_sm_coverage_and_zero_rebuild() {
        if fp8_cuda_sys::device_count().unwrap_or(0) <= 0 {
            return;
        }
        let info = get_device_info(0).unwrap();
        let a = run_canary_layer_a_standalone(0, 2).expect("Layer A full-SM golden canary");
        assert!(a.passed());
        assert_eq!(a.raw.sms_tested, info.sm_count as u32);
        assert_eq!(a.raw.sm_fault_count, 0);
        assert_eq!(a.raw.digest_xor, a.expected_digest_xor);

        // Verify Layer B DMR + zero-rebuild bound_le restoration on 256x128x1024 16x32.
        let parent = BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block: [0x11u8; 32],
                merkle_root: [0x22u8; 32],
                timestamp: 1_770_000_000,
                nbits: 0x1e01_0000,
            },
            proof_commitment: [0x33u8; 32],
        };
        let proposed = IncompleteBlockHeader {
            version: 4,
            prev_block: parent.block_hash(),
            merkle_root: [0x44u8; 32],
            timestamp: 1_770_000_194,
            nbits: 0x1e01_0000,
        };
        let cfg = Fp8PipelineConfig {
            device_idx: 0,
            m: 256,
            n: 128,
            k: 1024,
            lottery_h: 16,
            lottery_w: 32,
            chunk_len: 1024,
            gemm_cfg: Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 8,
                blocks_per_sm: 1,
                block_k: 64,
                stages: 3,
            },
            vram_budget_bytes: 256 * 1024 * 1024,
        };
        let mut pipe = GpuPipeline::new(cfg).unwrap();
        pipe.update_job_from_headers(7, &proposed, &parent, 0xBEEF_120A_0001, 0x1c00_8000, true)
            .unwrap();
        let (b, verified) =
            run_canary_layer_b_sync(&mut pipe, &proposed, &parent, &[], CANARY_B_DEFAULT_NONCE)
                .expect("Layer B zero-rebuild DMR + CPU verify");
        assert_eq!(b.raw.dmr_match, 1);
        assert_eq!(b.raw.used_full_digest_xor, 1);
        assert_eq!(b.raw.rounds_burst1, 2);
        assert_eq!(b.raw.rounds_burst2, 2);
        assert_eq!(b.raw.burst1_digest_xor, b.raw.burst2_digest_xor);
        assert!(
            verified >= 1,
            "expected at least 1 CPU-verified Layer B hit"
        );

        // Confirm user's hard bound_le was restored (2 rounds at hard target yields 0 hits).
        let exec = pipe.run_rounds(100, 2, false).unwrap();
        assert_eq!(exec, 2);
        let (post_hits, _) = pipe.poll_hits(64).unwrap();
        assert!(
            post_hits.is_empty(),
            "user hard bound_le should have been restored after Layer B"
        );
    }

    #[test]
    fn layer_a_tampered_expected_xor_detects_fault_with_smid() {
        if fp8_cuda_sys::device_count().unwrap_or(0) <= 0 {
            return;
        }
        let cfg = Fp8PipelineConfig {
            device_idx: 0,
            m: 256,
            n: 128,
            k: 1024,
            lottery_h: 16,
            lottery_w: 32,
            chunk_len: 1024,
            gemm_cfg: Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 1,
                blocks_per_sm: 0,
                block_k: 64,
                stages: 3,
            },
            vram_budget_bytes: 256 * 1024 * 1024,
        };
        let mut pipe = GpuPipeline::new(cfg).unwrap();
        let mut bad_expected = *canary_layer_a_expected_digest_xor();
        bad_expected[3] ^= 1; // Flip 1 bit to verify fault detector + smid mask
        let rep = pipe.run_canary_layer_a(&bad_expected, 1).unwrap();
        assert!(rep.sm_fault_count > 0);
        assert_eq!(rep.sms_tested, rep.sm_count);
        assert_eq!(rep.first_fault_word, 3);
        assert_eq!(rep.first_fault_got ^ rep.first_fault_expected, 1);
        assert!(rep.first_fault_smid < rep.sm_count);
        let fault_sms: u32 = rep.sm_fault_mask.iter().map(|w| w.count_ones()).sum();
        assert_eq!(fault_sms, rep.sm_count);
    }

    struct MockVfActuator {
        offset_mhz: i32,
        locked_clock_mhz: Option<u32>,
        deny_write: bool,
        stale_readback: bool,
        settles: Vec<Duration>,
    }

    impl VfClockActuator for MockVfActuator {
        fn get_core_offset_mhz(&mut self) -> std::result::Result<i32, String> {
            Ok(self.offset_mhz)
        }

        fn set_core_offset_mhz(&mut self, offset_mhz: i32) -> std::result::Result<(), String> {
            if self.deny_write {
                return Err("NVML_ERROR_NO_PERMISSION".into());
            }
            if !self.stale_readback {
                self.offset_mhz = offset_mhz;
            }
            Ok(())
        }

        fn set_gpu_locked_clock_mhz(
            &mut self,
            max_clock_mhz: u32,
        ) -> std::result::Result<(), String> {
            if self.deny_write {
                return Err("NVML_ERROR_NO_PERMISSION".into());
            }
            self.locked_clock_mhz = Some(max_clock_mhz);
            Ok(())
        }

        fn settle(&mut self, dur: Duration) {
            self.settles.push(dur);
        }
    }

    fn sample_fault(smid: Option<u32>) -> SdcFaultContext {
        let mask = smid.map(|s| {
            let mut m = [0u32; 8];
            m[(s >> 5) as usize] |= 1u32 << (s & 31);
            m
        });
        SdcFaultContext {
            layer: SdcTriggerLayer::Golden,
            detail: "synthetic SDC mismatch".into(),
            fault_smid: smid,
            fault_sm_mask: mask,
        }
    }

    /// D12 (R3-09 §4 test 4, canary.rs:1303-1321 fix): under an external curve NVML reads 0,
    /// which is not stock V/f. A repeated SM fault must not be reported as "SM fault at stock
    /// V/f", no offset is ever written, a locked clock steps down -30 MHz, and without a clock
    /// lock the controller escalates with a LACT-specific message.
    #[test]
    fn d12_external_curve_never_writes_offsets_or_reports_stock_vf() {
        let mk = |locked: Option<u32>| MockVfActuator {
            offset_mhz: 0,
            locked_clock_mhz: locked,
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut act = mk(Some(1950));
        let mut ctl = VfBackoffController::new("0000:01:00.0", -90, None, Some(1950), true)
            .with_offset_writes(false);
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(5)),
            Some(&mut act),
            || Ok(()),
            Instant::now(),
        );
        match out {
            VfBackoffOutcome::RecoveredProbation {
                new_offset_mhz,
                new_core_clock_mhz,
                persisted_path,
                ..
            } => {
                assert_eq!(new_core_clock_mhz, Some(1920));
                assert_eq!(new_offset_mhz, None);
                assert_eq!(
                    persisted_path, None,
                    "the saved offset is never rewritten under D12"
                );
            }
            other => panic!("expected a clock step-down, got {other:?}"),
        }
        assert_eq!(
            act.offset_mhz, 0,
            "no NVML offset write (would replace the LACT curve)"
        );
        // Same SM again: still not a stock-V/f verdict.
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(5)),
            Some(&mut act),
            || Ok(()),
            Instant::now(),
        );
        assert!(
            matches!(
                out,
                VfBackoffOutcome::RecoveredProbation {
                    new_core_clock_mhz: Some(1890),
                    ..
                }
            ),
            "{out:?}"
        );

        let mut act = mk(None);
        let mut ctl = VfBackoffController::new("0000:01:00.0", -90, None, None, true)
            .with_offset_writes(false);
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(5)),
            Some(&mut act),
            || Ok(()),
            Instant::now(),
        );
        match out {
            VfBackoffOutcome::EscalateFatal { reason } => {
                assert!(reason.contains("external (LACT)"), "{reason}");
                assert!(!reason.contains("stock V/f ("), "{reason}");
            }
            other => panic!("expected escalation, got {other:?}"),
        }
        assert_eq!(act.offset_mhz, 0);
    }

    /// Widened band: a step-down from +480 goes to +465 (not clamped to +210) under the
    /// widened cap; Layer B runs 16+16 rounds every 30 s above +210 and the configured
    /// cadence at or below it.
    #[test]
    fn widened_stepdown_keeps_band_and_layer_b_cadence_tightens_above_210() {
        assert_eq!(autotune_stepdown_target_mhz(480, 0, 600), 465);
        assert_eq!(autotune_stepdown_target_mhz(480, 0, 210), 210);
        assert_eq!(autotune_stepdown_target_mhz(10, 0, 540), 0);
        let mut act = MockVfActuator {
            offset_mhz: 480,
            locked_clock_mhz: Some(1717),
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl = VfBackoffController::new("0000:01:00.0", 0, Some(480), Some(1717), false)
            .with_offset_cap(600);
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(None),
            Some(&mut act),
            || Ok(()),
            Instant::now(),
        );
        assert!(
            matches!(
                out,
                VfBackoffOutcome::RecoveredProbation {
                    new_offset_mhz: Some(465),
                    ..
                }
            ),
            "{out:?}"
        );
        assert_eq!(act.offset_mhz, 465);

        assert_eq!(layer_b_cadence(600, Some(210)), (600, 1));
        assert_eq!(layer_b_cadence(600, None), (600, 1));
        assert_eq!(
            layer_b_cadence(600, Some(211)),
            (30, VF_WIDENED_LAYER_B_CALLS)
        );
        assert_eq!(
            layer_b_cadence(20, Some(530)),
            (20, VF_WIDENED_LAYER_B_CALLS)
        );
        assert_eq!(
            layer_b_cadence(0, Some(530)),
            (0, 1),
            "canaries off stay off"
        );
        assert_eq!(
            VF_WIDENED_LAYER_B_CALLS * 2,
            16,
            "16+16 rounds as 8 x (2+2)"
        );
        let now = Instant::now();
        let mut sched = CanarySchedule::new(now, 600, 0, 0);
        sched.record_layer_b_every(now, CanaryRun::Passed, 30);
        assert!(!sched.layer_b_due(now + Duration::from_secs(29), false));
        assert!(sched.layer_b_due(now + Duration::from_secs(30), false));
    }

    /// Tune policy: with autotune off a recoverable SDC fault is reported only; the controller
    /// never reads or writes the offset or clock lock and runs no requalification, even at
    /// +600 MHz. With autotune on the same fault steps the offset down -15 MHz.
    #[test]
    fn vf_backoff_is_observe_only_without_autotune() {
        let mut act = MockVfActuator {
            offset_mhz: 600,
            locked_clock_mhz: None,
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl = VfBackoffController::new("0000:01:00.0", 0, Some(600), None, false)
            .with_autotune(false);
        let mut requal_calls = 0u32;
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(7)),
            Some(&mut act),
            || {
                requal_calls += 1;
                Ok(())
            },
            Instant::now(),
        );
        assert!(
            matches!(out, VfBackoffOutcome::ObservedOnly { .. }),
            "{out:?}"
        );
        assert_eq!(
            act.offset_mhz, 600,
            "tune must be left exactly as configured"
        );
        assert_eq!(act.locked_clock_mhz, None);
        assert!(act.settles.is_empty());
        assert_eq!(requal_calls, 0);
        assert_eq!(ctl.steps_taken(), 0);
        assert_eq!(ctl.last_fault_smid(), Some(7));

        let mut act_on = MockVfActuator {
            offset_mhz: 180,
            locked_clock_mhz: None,
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl_on =
            VfBackoffController::new("0000:01:00.0", 0, Some(180), None, false).with_autotune(true);
        let out_on = ctl_on.handle_recoverable_sdc(
            &sample_fault(Some(7)),
            Some(&mut act_on),
            || Ok(()),
            Instant::now(),
        );
        assert!(
            matches!(out_on, VfBackoffOutcome::RecoveredProbation { .. }),
            "{out_on:?}"
        );
        assert_eq!(act_on.offset_mhz, 165);
    }

    #[test]
    fn vf_backoff_steps_down_15mhz_requalifies_probates_and_persists_atomically() {
        let tmp = std::env::temp_dir().join(format!("fp8_vf_backoff_{}.toml", std::process::id()));
        let init_prof = VfProfile {
            pci_bus_id: "00000000:01:00.0".into(),
            gpu_name: "RTX 5090".into(),
            core_clock_mhz: 2100,
            core_offset_mhz: 180,
            mem_clock_mhz: Some(7001),
            measured_tflops: 615.0,
            measured_watts: 410.0,
            measured_tf_per_w: 1.5,
            verified_b200: true,
            backoff_events: 0,
            last_fault_sm_mask: None,
        };
        init_prof.save_to_path(&tmp).unwrap();

        let mut act = MockVfActuator {
            offset_mhz: 180,
            locked_clock_mhz: Some(2100),
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl = VfBackoffController::new("0000:01:00.0", 0, Some(180), Some(2100), true)
            .with_profile_path(tmp.clone());
        let t0 = Instant::now();

        // Fail 1st requalification (-15 -> 165), pass 2nd (-15 -> 150).
        let mut requal_calls = 0u32;
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(142)),
            Some(&mut act),
            || {
                requal_calls += 1;
                if requal_calls == 1 {
                    Err(sample_fault(Some(142)))
                } else {
                    Ok(())
                }
            },
            t0,
        );
        assert!(matches!(
            out,
            VfBackoffOutcome::RecoveredProbation {
                new_offset_mhz: Some(150),
                steps_taken: 2,
                persisted_path: Some(_),
                ..
            }
        ));
        assert_eq!(ctl.state(), VfBackoffState::Probation);
        assert_eq!(ctl.last_fault_smid(), Some(142));
        assert_eq!(act.settles.len(), 2);
        assert_eq!(act.settles[0], Duration::from_millis(VF_SETTLE_DELAY_MS));

        let saved = VfProfile::load_from_path(&tmp).unwrap();
        assert_eq!(saved.core_offset_mhz, 150);
        assert_eq!(saved.backoff_events, 1);
        assert!(saved.last_fault_sm_mask.is_some());

        // Probation stays active for 9m59s, exits cleanly to Mining at 10m.
        assert!(!ctl.tick_probation(t0 + Duration::from_secs(VF_PROBATION_SECS - 1)));
        assert_eq!(ctl.state(), VfBackoffState::Probation);
        assert!(ctl.tick_probation(t0 + Duration::from_secs(VF_PROBATION_SECS)));
        assert_eq!(ctl.state(), VfBackoffState::Mining);

        // Sticky fatal step-down persists another -15 MHz to break boot-loops.
        let p = ctl.persist_sticky_fatal_stepdown(Some(150));
        assert!(p.is_some());
        let saved2 = VfProfile::load_from_path(&tmp).unwrap();
        assert_eq!(saved2.core_offset_mhz, 135);
        assert_eq!(saved2.backoff_events, 2);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn vf_backoff_escalates_on_readback_mismatch_2_consec_fails_budget_and_stock_sm_fault() {
        let t0 = Instant::now();

        // 1. Stale readback -> immediate Fatal.
        let mut act_stale = MockVfActuator {
            offset_mhz: 120,
            locked_clock_mhz: None,
            deny_write: false,
            stale_readback: true,
            settles: Vec::new(),
        };
        let mut ctl1 = VfBackoffController::new("0000:01:00.0", 0, Some(120), None, false);
        assert!(matches!(
            ctl1.handle_recoverable_sdc(
                &sample_fault(Some(5)),
                Some(&mut act_stale),
                || Ok(()),
                t0
            ),
            VfBackoffOutcome::EscalateFatal { .. }
        ));
        assert_eq!(ctl1.state(), VfBackoffState::Fatal);

        // 2. 2 consecutive requalification failures -> Fatal.
        let mut act2 = MockVfActuator {
            offset_mhz: 120,
            locked_clock_mhz: None,
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl2 = VfBackoffController::new("0000:01:00.0", 0, Some(120), None, false);
        assert!(matches!(
            ctl2.handle_recoverable_sdc(
                &sample_fault(Some(9)),
                Some(&mut act2),
                || Err(sample_fault(Some(9))),
                t0
            ),
            VfBackoffOutcome::EscalateFatal { .. }
        ));
        assert_eq!(ctl2.steps_taken(), 2);

        // 3. Secondary axis (-30 MHz locked core clock down to 1200) when offset hits floor.
        let mut act3 = MockVfActuator {
            offset_mhz: 0,
            locked_clock_mhz: Some(1800),
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl3 = VfBackoffController::new("0000:01:00.0", 0, Some(0), Some(1800), false);
        let out3 = ctl3.handle_recoverable_sdc(&sample_fault(None), Some(&mut act3), || Ok(()), t0);
        assert!(matches!(
            out3,
            VfBackoffOutcome::RecoveredProbation {
                new_core_clock_mhz: Some(1770),
                steps_taken: 1,
                ..
            }
        ));

        // 4. Stock V/f SM fault escalates without masking hardware defect.
        let mut act4 = MockVfActuator {
            offset_mhz: 0,
            locked_clock_mhz: None,
            deny_write: false,
            stale_readback: false,
            settles: Vec::new(),
        };
        let mut ctl4 = VfBackoffController::new("0000:01:00.0", 0, Some(0), None, false);
        assert!(matches!(
            ctl4.handle_recoverable_sdc(&sample_fault(Some(169)), Some(&mut act4), || Ok(()), t0),
            VfBackoffOutcome::EscalateFatal { .. }
        ));

        // 5. 30-minute sliding window for local verify failures.
        let mut ctl5 = VfBackoffController::new("0000:01:00.0", 0, Some(90), None, false);
        assert_eq!(ctl5.record_local_verify_failure(t0), 1);
        assert_eq!(
            ctl5.record_local_verify_failure(t0 + Duration::from_secs(600)),
            2
        );
        assert_eq!(
            ctl5.record_local_verify_failure(
                t0 + Duration::from_secs(LOCAL_VERIFY_WINDOW_SECS + 700)
            ),
            1
        );
    }

    /// H2: with autotune off a persistent fault is only observed. Each layer must then be
    /// re-checked at its cadence (Layer A 90 s, Layer B the canary period), not on every burst.
    #[test]
    fn observed_only_fault_is_rechecked_at_cadence_not_every_burst() {
        let t0 = Instant::now();
        // 700 s never coincides with a 90 s Layer A slot inside the hour.
        let period_secs = 700;
        let mut sched = CanarySchedule::new(t0, period_secs, 0, 0);
        let ctl = VfBackoffController::new("0000:01:00.0", 0, Some(600), None, false)
            .with_autotune(false);
        let (mut layer_a_runs, mut layer_b_runs, mut drains) = (0u32, 0u32, 0u32);
        // One hour of 200 ms bursts on a card whose Layer A and Layer B both always fault.
        for burst in 0..=(3600 * 5) {
            let now = t0 + Duration::from_millis(burst * 200);
            let a_due = sched.layer_a_due(now);
            let b_due = sched.layer_b_due(now, ctl.is_probation());
            if !(a_due || b_due) {
                continue;
            }
            drains += 1;
            if a_due {
                layer_a_runs += 1;
                sched.record_layer_a(now, ctl.layer_a_cadence(), CanaryRun::Faulted);
            } else {
                layer_b_runs += 1;
                sched.record_layer_b(now, CanaryRun::Faulted);
            }
        }
        assert_eq!(layer_a_runs, 3600 / VF_LAYER_A_DEFAULT_SECS as u32);
        assert_eq!(layer_b_runs, 3600 / period_secs as u32);
        assert_eq!(drains, layer_a_runs + layer_b_runs);
    }

    /// A CUDA error leaves the layer due, so it runs again right after the pipeline recovers.
    #[test]
    fn canary_schedule_retries_after_cuda_error_and_is_off_at_period_zero() {
        let t0 = Instant::now();
        let mut sched = CanarySchedule::new(t0, 600, 0, 0);
        let due = t0 + Duration::from_secs(VF_LAYER_A_DEFAULT_SECS);
        assert!(!sched.layer_a_due(due - Duration::from_millis(1)));
        assert!(sched.layer_a_due(due));
        sched.record_layer_a(due, Duration::from_secs(90), CanaryRun::CudaError);
        assert!(sched.layer_a_due(due));
        sched.record_layer_a(due, Duration::from_secs(90), CanaryRun::Passed);
        assert!(!sched.layer_a_due(due + Duration::from_secs(89)));
        assert!(sched.layer_a_due(due + Duration::from_secs(90)));
        // Probation: Layer B follows Layer A's due time.
        assert!(!sched.layer_b_due(due + Duration::from_secs(90), false));
        assert!(sched.layer_b_due(due + Duration::from_secs(90), true));
        sched.enter_probation(due, Duration::from_secs(120));
        assert!(!sched.layer_b_due(due + Duration::from_secs(119), true));
        assert!(sched.layer_b_due(due + Duration::from_secs(120), false));

        let off = CanarySchedule::new(t0, 0, 0, 0);
        let late = t0 + Duration::from_secs(86_400);
        assert!(!off.layer_a_due(late) && !off.layer_b_due(late, true));
    }

    /// H2: with autotune off an SDC fault is observed even when NVML is unavailable (no
    /// actuator); only autotune's closed-loop backoff needs NVML and escalates without it.
    #[test]
    fn autotune_off_sdc_fault_without_nvml_is_observed_not_fatal() {
        let mut ctl = VfBackoffController::new("0000:01:00.0", 0, Some(600), None, false)
            .with_autotune(false);
        let out = ctl.handle_recoverable_sdc(
            &sample_fault(Some(3)),
            None::<&mut MockVfActuator>,
            || Ok(()),
            Instant::now(),
        );
        assert!(
            matches!(out, VfBackoffOutcome::ObservedOnly { .. }),
            "{out:?}"
        );
        assert_eq!(ctl.state(), VfBackoffState::Mining);
        assert_eq!(ctl.last_fault_smid(), Some(3));

        let mut ctl_on =
            VfBackoffController::new("0000:01:00.0", 0, Some(180), None, false).with_autotune(true);
        let out_on = ctl_on.handle_recoverable_sdc(
            &sample_fault(Some(3)),
            None::<&mut MockVfActuator>,
            || Ok(()),
            Instant::now(),
        );
        match out_on {
            VfBackoffOutcome::EscalateFatal { reason } => {
                assert!(reason.contains("NVML unavailable"), "{reason}");
            }
            other => panic!("expected EscalateFatal, got {other:?}"),
        }
    }

    /// Q2: autotune off keeps mining; every 5th consecutive failure on a GPU escalates with the
    /// canonical PCI Bus ID, the total failures and the CPU-verification note. A pass resets.
    #[test]
    fn observed_canary_streak_escalates_every_5_consecutive_and_resets_on_pass() {
        let pci = "00000000:01:00.0";
        let mut s = ObservedCanaryStreak::default();
        for _ in 0..4 {
            assert_eq!(s.record_failure(pci), None);
        }
        let w = s
            .record_failure(pci)
            .expect("5th consecutive failure escalates");
        assert!(w.contains(pci), "{w}");
        assert!(w.contains("5 consecutive"), "{w}");
        assert!(w.contains("5 total"), "{w}");
        assert!(w.contains("VerifiedPlainProofV4"), "{w}");
        for _ in 0..4 {
            assert_eq!(s.record_failure(pci), None);
        }
        let w = s
            .record_failure(pci)
            .expect("10th consecutive failure escalates");
        assert!(
            w.contains("10 consecutive") && w.contains("10 total"),
            "{w}"
        );

        // A pass resets the streak but not the total.
        s.record_pass();
        assert_eq!(s.consecutive, 0);
        for _ in 0..4 {
            assert_eq!(s.record_failure(pci), None);
        }
        let w = s
            .record_failure(pci)
            .expect("5 more after a pass escalate again");
        assert!(w.contains("5 consecutive") && w.contains("15 total"), "{w}");
        assert_eq!(s.total, 15);
    }
}

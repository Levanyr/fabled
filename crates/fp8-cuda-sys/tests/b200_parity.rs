//! Bit-exact B200 parity integration tests verifying 0-bit divergence between
//! `sm_120a` hardware QMMA (`mxf8f6f4` + `plain_f8`) and Pearl `B200::matmul_fp8`.

// These tests drive a GPU through the kernel library; a stub-kernels build has none.
#![cfg(not(feature = "stub-kernels"))]

use fp8_cuda_sys::{Fp8GemmConfig, GemmMode, gemm_b200_gpu};
use fp8_protocol::b200_ref::{UPSTREAM_B200_VECTORS, matmul_fp8_parallel};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_finite_e4m3(&mut self) -> u8 {
        loop {
            let b = (self.next_u64() & 0xFF) as u8;
            if (b & 0x7F) != 0x7F {
                return b;
            }
        }
    }

    fn next_subnormal_e4m3(&mut self) -> u8 {
        let sign = if (self.next_u64() & 1) != 0 {
            0x80
        } else {
            0x00
        };
        let man = ((self.next_u64() % 7) + 1) as u8;
        sign | man
    }

    fn next_extreme_or_subnormal_e4m3(&mut self) -> u8 {
        match self.next_u64() % 8 {
            0 => 0x7E, // +448.0
            1 => 0xFE, // -448.0
            2 => 0x01, // +2^-9
            3 => 0x81, // -2^-9
            4 => 0x00, // +0.0
            5 => 0x80, // -0.0
            _ => self.next_finite_e4m3(),
        }
    }

    fn next_triangular_e4m3(&mut self) -> u8 {
        let x = self.next_u64();
        let v = ((x & 127) as i16 + ((x >> 16) & 127) as i16 - 127) as i8 as u8;
        if (v & 0x7F) == 0x7F { v ^ 1 } else { v }
    }
}

fn assert_zero_bit_diff(
    label: &str,
    m: usize,
    n: usize,
    k: usize,
    a: &[u8],
    b: &[u8],
    acc: Option<&[f32]>,
    cfg: Fp8GemmConfig,
) {
    let ref_out = matmul_fp8_parallel(a, b, acc, m, n, k).expect("ref matmul");
    let gpu_out = gemm_b200_gpu(0, a, b, acc, m, n, k, cfg).expect("gpu matmul");
    assert_eq!(ref_out.len(), gpu_out.len());
    for (idx, (&r, &g)) in ref_out.iter().zip(gpu_out.iter()).enumerate() {
        let rb = r.to_bits();
        let gb = g.to_bits();
        assert_eq!(
            rb,
            gb,
            "{label} [{m}x{n}x{k}] mode={} bk={} stages={} cell {idx} ({}, {}): gpu={gb:#010x} ({g}) != ref={rb:#010x} ({r})",
            cfg.mode,
            cfg.block_k,
            cfg.stages,
            idx / n,
            idx % n
        );
    }
}

#[test]
fn matches_all_upstream_b200_vectors_on_sm120_silicon() {
    for mode in [GemmMode::MxF8F6F4, GemmMode::PlainF8] {
        for block_k in [64, 128] {
            let cfg = Fp8GemmConfig {
                mode: mode as i32,
                swizzle_group: 8,
                blocks_per_sm: 1,
                block_k,
                stages: 2,
            };
            for (idx, v) in UPSTREAM_B200_VECTORS.iter().enumerate() {
                // Protocol K is always a multiple of 32; vector 2 has K=40 (non-32-aligned test case).
                if !v.k.is_multiple_of(32) {
                    continue;
                }
                let acc_vec: Option<Vec<f32>> =
                    v.c.map(|bits| bits.iter().map(|&u| f32::from_bits(u)).collect());
                let gpu_out =
                    gemm_b200_gpu(0, v.a, v.b, acc_vec.as_deref(), v.m, v.n, v.k, cfg).unwrap();
                let got: Vec<u32> = gpu_out.into_iter().map(f32::to_bits).collect();
                assert_eq!(
                    got, v.expected,
                    "upstream B200 vector {idx} failed on mode={mode:?} bk={block_k}"
                );
            }
        }
    }
}

#[test]
fn randomized_and_edge_shapes_zero_bit_diff() {
    let mut rng = SplitMix64(0x5EED_B200_120A_0001);

    let shapes = [
        (1, 1, 32),
        (2, 2, 32),
        (16, 16, 32),
        (16, 16, 1024),
        (128, 128, 1024),
        (131, 261, 1056), // Non-tile-multiple M, N, and K % 64 == 32
        (256, 256, 2048),
        (512, 512, 4096),   // 262,144 cells
        (1024, 1024, 2048), // 1,048,576 cells
        (128, 128, 65536),  // MAX_K = 65536
    ];

    for &(m, n, k) in &shapes {
        let a: Vec<u8> = (0..m * k).map(|_| rng.next_finite_e4m3()).collect();
        let b: Vec<u8> = (0..n * k).map(|_| rng.next_finite_e4m3()).collect();

        // Check default mxf8f6f4 BK=64 STAGES=3 across all shapes
        assert_zero_bit_diff(
            "random_finite",
            m,
            n,
            k,
            &a,
            &b,
            None,
            Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 8,
                blocks_per_sm: 1,
                block_k: 64,
                stages: 3,
            },
        );
    }

    // Cross-check BK=128 and PlainF8 on representative shapes + non-aligned tail
    for &(m, n, k) in &[(131, 261, 1056), (256, 256, 2048)] {
        let a: Vec<u8> = (0..m * k).map(|_| rng.next_finite_e4m3()).collect();
        let b: Vec<u8> = (0..n * k).map(|_| rng.next_finite_e4m3()).collect();
        assert_zero_bit_diff(
            "bk128_mxf8",
            m,
            n,
            k,
            &a,
            &b,
            None,
            Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 4,
                blocks_per_sm: 1,
                block_k: 128,
                stages: 3,
            },
        );
        assert_zero_bit_diff(
            "plain_f8",
            m,
            n,
            k,
            &a,
            &b,
            None,
            Fp8GemmConfig {
                mode: GemmMode::PlainF8 as i32,
                swizzle_group: 8,
                blocks_per_sm: 1,
                block_k: 64,
                stages: 3,
            },
        );
    }
}

#[test]
fn adversarial_distributions_and_clamps_zero_bit_diff() {
    let mut rng = SplitMix64(0xBAD_F00D_120A_2026);
    let (m, n, k) = (128usize, 128usize, 2048usize);
    let cfg = Fp8GemmConfig::default();

    // 1. Subnormals only
    let a_sub: Vec<u8> = (0..m * k).map(|_| rng.next_subnormal_e4m3()).collect();
    let b_sub: Vec<u8> = (0..n * k).map(|_| rng.next_subnormal_e4m3()).collect();
    assert_zero_bit_diff("subnormals", m, n, k, &a_sub, &b_sub, None, cfg);

    // 2. +/-448.0 mixed with +/-2^-9 and +/-0.0 (extreme 25-bit window stress)
    let a_ext: Vec<u8> = (0..m * k)
        .map(|_| rng.next_extreme_or_subnormal_e4m3())
        .collect();
    let b_ext: Vec<u8> = (0..n * k)
        .map(|_| rng.next_extreme_or_subnormal_e4m3())
        .collect();
    assert_zero_bit_diff(
        "extremes_and_subnormals",
        m,
        n,
        k,
        &a_ext,
        &b_ext,
        None,
        cfg,
    );

    // 3. Pearl centered triangular distribution + non-trivial carry-in (including -0.0)
    let a_tri: Vec<u8> = (0..m * k).map(|_| rng.next_triangular_e4m3()).collect();
    let b_tri: Vec<u8> = (0..n * k).map(|_| rng.next_triangular_e4m3()).collect();
    let acc: Vec<f32> = (0..m * n)
        .map(|i| match i % 4 {
            0 => 0.0f32,
            1 => f32::from_bits(0x8000_0000), // -0.0
            2 => 1024.0f32,
            _ => -123.456f32,
        })
        .collect();
    assert_zero_bit_diff(
        "triangular_with_acc",
        m,
        n,
        k,
        &a_tri,
        &b_tri,
        Some(&acc),
        cfg,
    );

    // 4. Exact cancellation across K=1024 (including odd K=96)
    for k_cancel in [32usize, 96, 1024] {
        let mut a_can = vec![0u8; m * k_cancel];
        let mut b_can = vec![0u8; n * k_cancel];
        for i in 0..m {
            for u in (0..k_cancel).step_by(2) {
                a_can[i * k_cancel + u] = 0x7E; // +448
                a_can[i * k_cancel + u + 1] = 0xFE; // -448
            }
        }
        for j in 0..n {
            for u in 0..k_cancel {
                b_can[j * k_cancel + u] = 0x38; // 1.0
            }
        }
        assert_zero_bit_diff("exact_cancel", m, n, k_cancel, &a_can, &b_can, None, cfg);
    }
}

#[test]
fn persistent_mode_mxf8f6f4_zero_bit_diff() {
    let mut rng = SplitMix64(0x5090_BEEF_120A_0001);
    let cfg = Fp8GemmConfig {
        mode: GemmMode::MxF8F6F4 as i32,
        swizzle_group: 8,
        blocks_per_sm: 1,
        block_k: 64,
        stages: 3,
    };

    for (m, n, k) in [
        (131usize, 261usize, 1056usize),
        (256usize, 256usize, 2048usize),
    ] {
        let a: Vec<u8> = (0..m * k).map(|_| rng.next_triangular_e4m3()).collect();
        let b: Vec<u8> = (0..n * k).map(|_| rng.next_finite_e4m3()).collect();
        let acc: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
        assert_zero_bit_diff("persistent_mxf8", m, n, k, &a, &b, Some(&acc), cfg);
    }
}

//! Part 1d GPU tests for opt-in eco operands:
//! 1. Bit-exact CPU vs GPU eco operand fill across all shipped k values (both sides + nonzero round_nonce).
//! 2. Full GPU pipeline -> Merkle opening -> official `verify_plain_proof_v4` round-trip for every shipped k,
//!    plus tamper negatives and distinct-card nonce_space ticket-space separation.

// These tests drive a GPU through the kernel library; a stub-kernels build has none.
#![cfg(not(feature = "stub-kernels"))]

use fp8_cuda_sys::{
    Fp8GemmConfig, Fp8PipelineConfig, GemmMode, GpuPipeline, eco_fill_host, eco_set_pattern_host,
};
use fp8_protocol::{
    OperandMode,
    eco::fill_eco_matrix_pattern,
    v4_bridge::{build_dense_plain_proof_v4, verify_plain_proof_v4},
};
use pearl_blake3::blake3_digest;
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::HashId,
};

#[test]
fn eco_fill_gpu_matches_cpu_bit_exact_all_shipped_k() {
    eco_fill_gpu_matches_cpu(OperandMode::Eco1);
}

#[test]
fn eco2_fill_gpu_matches_cpu_bit_exact_all_shipped_k() {
    eco_fill_gpu_matches_cpu(OperandMode::Eco2);
}

fn eco_fill_gpu_matches_cpu(mode: OperandMode) {
    if skip_eco2_on_gb202(mode) {
        return;
    }
    eco_set_pattern_host(0, mode).expect("set eco pattern");
    let pattern = mode.eco_pattern().unwrap();
    let ks = [1024usize, 2048, 2304, 3072, 4096, 4608, 5120, 6144];
    let rows = 16usize;
    let round_nonce = 0xA5C3_F091_5E2D_7B48u64;

    for k in ks {
        for side in [0u32, 1u32] {
            let seed = blake3_digest(&k.to_le_bytes(), Some([0x5Au8 ^ (side as u8); 32]));
            let rn = if side == 0 { round_nonce } else { 0u64 };
            let cpu =
                fill_eco_matrix_pattern(pattern, side, rows, k, &seed, rn).expect("cpu eco fill");
            let gpu =
                eco_fill_host(0, side, rows as i32, k as i32, &seed, rn).expect("gpu eco fill");
            assert_eq!(
                gpu, cpu,
                "GPU vs CPU eco fill mismatch ({mode}) at k={k} side={side}"
            );
        }
    }
}

#[test]
fn eco_pipeline_verifier_roundtrip_all_shipped_k() {
    eco_pipeline_verifier_roundtrip(OperandMode::Eco1);
}

#[test]
fn eco2_pipeline_verifier_roundtrip_all_shipped_k() {
    eco_pipeline_verifier_roundtrip(OperandMode::Eco2);
}

fn eco_pipeline_verifier_roundtrip(mode: OperandMode) {
    if skip_eco2_on_gb202(mode) {
        return;
    }
    let shapes: &[(i32, i32, i32, i32, i32)] = &[
        (256, 256, 2304, 16, 32), // 5060 Ti @ mem 810
        (256, 256, 3072, 16, 32), // 5070 Ti @ mem 810
        (256, 256, 4096, 16, 32), // 5090 / 5060 Ti eff
        (256, 256, 4096, 4, 128), // 4x128 tile gate
        (256, 256, 4608, 16, 32), // 5070 Ti eff
        (256, 256, 5120, 16, 32), // default config k
    ];

    for &(m, n, k, h, w) in shapes {
        let cfg = Fp8PipelineConfig {
            device_idx: 0,
            m,
            n,
            k,
            lottery_h: h,
            lottery_w: w,
            chunk_len: 1024,
            gemm_cfg: Fp8GemmConfig {
                mode: GemmMode::MxF8F6F4 as i32,
                swizzle_group: 4,
                blocks_per_sm: 1,
                block_k: 64,
                stages: 3,
            },
            vram_budget_bytes: 4 * 1024 * 1024 * 1024,
        };
        let mut pipe = GpuPipeline::new(cfg).expect("create eco pipeline");
        pipe.set_operand_mode(mode, 0xB130_0000u64 ^ (k as u64))
            .expect("set eco mode");
        assert_eq!(pipe.operand_mode(), mode);

        let parent = BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block: [0x11u8; 32],
                merkle_root: [0x22u8; 32],
                timestamp: 1_770_000_000 + k as u32,
                nbits: 0x207fffff,
            },
            proof_commitment: [0x33u8; 32],
        };
        let proposed = IncompleteBlockHeader {
            version: 4,
            prev_block: parent.block_hash(),
            merkle_root: [0x44u8; 32],
            timestamp: parent.incomplete.timestamp + 10,
            nbits: 0x207fffff,
        };

        pipe.clear_hits().unwrap();
        pipe.update_job_from_headers(1, &proposed, &parent, 0x5090_120A_0001, 0x207fffff, true)
            .expect("update eco job");

        // Run 4 rounds starting at nonzero nonce 7 so row-0 nonce mutation is active.
        let executed = pipe.run_rounds(7, 4, false).expect("run eco rounds");
        assert_eq!(executed, 4);
        let (hits, _ovf) = pipe.poll_hits(64).expect("poll eco hits");
        assert!(
            !hits.is_empty(),
            "expected hits with easy nbits at {m}x{n}x{k} ({h}x{w})"
        );

        // Verify up to 4 hits (including tile_a == 0 if present, and tile_a > 0).
        let mut verified = 0usize;
        for hit in hits.iter().take(4) {
            let openings = pipe
                .extract_opening_for_hit(hit)
                .expect("extract eco opening");
            let proof = build_dense_plain_proof_v4(
                parent,
                vec![],
                m as u32,
                n as u32,
                k as u32,
                h as u32,
                w as u32,
                HashId::Blake3Chunk1024,
                openings.a_values,
                openings.a_scales,
                openings.b_values,
                openings.b_scales,
            );
            verify_plain_proof_v4(&proposed, &proof, Some(0x207fffff)).unwrap_or_else(|e| {
                panic!(
                    "official verify_plain_proof_v4 FAILED on GPU {mode} hit at {m}x{n}x{k} ({h}x{w}) nonce={} tile=({},{}): {e:#}",
                    hit.round_nonce, hit.tile_a, hit.tile_b
                )
            });

            if verified == 0 {
                let mut tampered = proof.clone();
                tampered.values.a.proof.leaf_data[0][0] ^= 0x01;
                assert!(
                    verify_plain_proof_v4(&proposed, &tampered, Some(0x207fffff)).is_err(),
                    "1-bit tampered eco proof must fail verification"
                );
            }
            verified += 1;
        }
        assert!(verified > 0);

        // Distinct nonce_space (e.g. second GPU/rig) on the exact same job header must yield
        // distinct committed hashes (hash_a and hash_b) -> completely disjoint ticket spaces.
        if k == 4096 && h == 16 {
            let first_hit = hits[0];
            pipe.set_operand_mode(mode, 0xB130_9999u64).unwrap();
            pipe.clear_hits().unwrap();
            pipe.update_job_from_headers(2, &proposed, &parent, 0x5090_120A_0001, 0x207fffff, true)
                .unwrap();
            pipe.run_rounds(7, 2, false).unwrap();
            let (hits2, _) = pipe.poll_hits(8).unwrap();
            assert!(!hits2.is_empty());
            assert_ne!(
                hits2[0].hash_b, first_hit.hash_b,
                "distinct nonce_space must yield distinct B commitment"
            );
            assert_ne!(
                hits2[0].hash_a, first_hit.hash_a,
                "distinct nonce_space must yield distinct A commitment"
            );
        }
    }
}

/// B15: tickets at a real difficulty (as `bench-pipeline --verify-hit`, nbits 0x1e000200). With the easy
/// 0x207fffff target above any hash meets the jackpot condition, so a GPU/verifier mismatch in the tile values
/// (e.g. eco row norms computed for the wrong layout) would pass there and only show up here.
#[test]
fn eco_hard_target_verify() {
    eco_hard_target_verify_mode(OperandMode::Eco1);
}

#[test]
fn eco2_hard_target_verify() {
    eco_hard_target_verify_mode(OperandMode::Eco2);
}

fn eco_hard_target_verify_mode(mode: OperandMode) {
    if skip_eco2_on_gb202(mode) {
        return;
    }
    let (m, n, k, h, w) = (512i32, 2048i32, 4096i32, 16i32, 32i32);
    let cfg = Fp8PipelineConfig {
        device_idx: 0,
        m,
        n,
        k,
        lottery_h: h,
        lottery_w: w,
        chunk_len: 1024,
        gemm_cfg: Fp8GemmConfig {
            mode: GemmMode::MxF8F6F4 as i32,
            swizzle_group: 4,
            blocks_per_sm: 1,
            block_k: 64,
            stages: 3,
        },
        vram_budget_bytes: 4 * 1024 * 1024 * 1024,
    };
    let mut pipe = GpuPipeline::new(cfg).expect("create eco pipeline");
    pipe.set_operand_mode(mode, 0xB150_0001)
        .expect("set eco mode");
    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x51u8; 32],
            merkle_root: [0x52u8; 32],
            timestamp: 1_770_100_000,
            nbits: 0x207fffff,
        },
        proof_commitment: [0x53u8; 32],
    };
    let nbits = 0x1e00_0200u32;
    let proposed = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x54u8; 32],
        timestamp: parent.incomplete.timestamp + 10,
        nbits,
    };
    pipe.clear_hits().unwrap();
    pipe.update_job_from_headers(1, &proposed, &parent, 0x5090_120A_0001, nbits, true)
        .expect("update eco job");
    pipe.run_rounds(1000, 32, true).expect("run eco rounds");
    let (hits, _ovf) = pipe.poll_hits(64).expect("poll eco hits");
    assert!(
        !hits.is_empty(),
        "no {mode} hit at nbits {nbits:#x} in 32 rounds"
    );
    for hit in hits.iter().take(3) {
        let openings = pipe.extract_opening_for_hit(hit).expect("extract opening");
        let proof = build_dense_plain_proof_v4(
            parent,
            vec![],
            m as u32,
            n as u32,
            k as u32,
            h as u32,
            w as u32,
            HashId::Blake3Chunk1024,
            openings.a_values,
            openings.a_scales,
            openings.b_values,
            openings.b_scales,
        );
        verify_plain_proof_v4(&proposed, &proof, Some(nbits)).unwrap_or_else(|e| {
            panic!(
                "{mode} hit at nbits {nbits:#x} failed the official verifier (nonce={} tile=({},{})): {e:#}",
                hit.round_nonce, hit.tile_a, hit.tile_b
            )
        });
    }
}

/// B15: `eco` resolves per die (eco v2 below 128 SMs, eco v1 on GB202) and the pipeline reports the resolved layout.
#[test]
fn eco_auto_resolves_per_die() {
    let sm = fp8_cuda_sys::get_device_info(0)
        .expect("device info")
        .sm_count;
    let cfg = Fp8PipelineConfig {
        device_idx: 0,
        m: 256,
        n: 256,
        k: 4096,
        lottery_h: 16,
        lottery_w: 32,
        chunk_len: 1024,
        gemm_cfg: Fp8GemmConfig {
            mode: GemmMode::MxF8F6F4 as i32,
            swizzle_group: 4,
            blocks_per_sm: 1,
            block_k: 64,
            stages: 3,
        },
        vram_budget_bytes: 4 * 1024 * 1024 * 1024,
    };
    let mut pipe = GpuPipeline::new(cfg).expect("create pipeline");
    pipe.set_operand_mode(OperandMode::Eco, 1).unwrap();
    let want = if sm >= 128 {
        OperandMode::Eco1
    } else {
        OperandMode::Eco2
    };
    assert_eq!(pipe.operand_mode(), want, "sm_count={sm}");
}

/// OQ-072: eco2 is refused on GB202 (RTX 5090); its GPU tests run on the other dies only.
fn skip_eco2_on_gb202(mode: OperandMode) -> bool {
    let sm = fp8_cuda_sys::get_device_info(0)
        .expect("device info")
        .sm_count;
    if mode == OperandMode::Eco2 && sm >= 128 {
        eprintln!("skipping {mode} on a {sm}-SM GB202 device (OQ-072)");
        return true;
    }
    false
}

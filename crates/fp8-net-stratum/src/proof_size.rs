//! Proof-size budget per Stratum encoding (R2 bug fix: 4x128 at K=5120 exceeded the plain cap).
//!
//! A `mining.submit` line must fit `ResolvedProofEncoding::max_line_bytes()`: 1 MiB for plain,
//! 256 KiB for gzip/zstd. The canonical `PlainProofV4` wire size is fixed by the lottery tile
//! `(h, w)` and `K`. Measured on an RTX 5090 (internal test notes, 2 seeds each,
//! m x n from 2048x6144 to 4352x10240):
//!
//! | tile | K | raw bytes | plain base64 |
//! |---|---|---|---|
//! | 16x32 | 3072 / 4096 / 4608 / 5120 | 189,625 / 251,897 / 283,609 / 314,681 | 252,836 / 335,864 / 378,148 / 419,576 |
//! | 4x128 | 3072 / 4096 / 4608 / 5120 | 518,633 / 690,041 / 776,969 / 861,897 | 691,512 / 920,056 / 1,035,960 / 1,149,196 |
//!
//! Raw size is `~1.27 * (h + w) * K` and independent of `m x n` to within ~400 B, so
//! `1.275 * (h + w) * K + 8 KiB` bounds every measurement with < 1 % slack at large K. Compressed
//! proofs measured 2.6-4.6 % of raw (the operands come from the consensus orthogonal-block
//! generator); the budget assumes 10 %. The bound picks a (tile, K) that fits *before* mining;
//! `StratumClient::build_submit_frame` still refuses any frame over the cap at submit time, so an
//! oversized line is never written to the socket.

use crate::ResolvedProofEncoding;

/// JSON-RPC framing around the base64 proof (`id`, method, wallet, worker, job_id, field name).
pub const SUBMIT_FRAME_OVERHEAD_BYTES: usize = 2048;
/// Raw bytes per opened operand element, in 1/1000 (1.275 x).
pub const RAW_BYTES_PER_ELEMENT_MILLI: usize = 1275;
/// Fixed raw bytes (job tuple, headers, Merkle roots, small per-row variation).
pub const RAW_FIXED_BYTES: usize = 8192;
/// Assumed worst-case compressed / raw ratio, in 1/1000 (10 %).
pub const COMPRESSED_RATIO_MILLI: usize = 100;
/// `K` alignment used when shrinking `K` to fit (`frag256x128` needs `K % 128 == 0`).
pub const K_FIT_ALIGNMENT: usize = 512;
/// Smallest `K` the pipeline accepts (`pipeline.cu` `validate_config`).
pub const K_FIT_MIN: usize = 1024;

fn base64_len(n: usize) -> usize {
    n.div_ceil(3) * 4
}

/// Upper bound on the canonical `PlainProofV4::to_bytes()` length for tile `h x w` at `k`.
pub fn plain_proof_raw_bytes_upper_bound(h: usize, w: usize, k: usize) -> usize {
    ((h + w) * k * RAW_BYTES_PER_ELEMENT_MILLI).div_ceil(1000) + RAW_FIXED_BYTES
}

/// Upper bound on the full `mining.submit` line for this encoding, tile and `k`.
pub fn predicted_submit_line_bytes(
    enc: ResolvedProofEncoding,
    h: usize,
    w: usize,
    k: usize,
) -> usize {
    let raw = plain_proof_raw_bytes_upper_bound(h, w, k);
    let payload = match enc {
        ResolvedProofEncoding::Plain => raw,
        ResolvedProofEncoding::Gzip | ResolvedProofEncoding::Zstd => {
            (raw * COMPRESSED_RATIO_MILLI).div_ceil(1000)
        }
    };
    base64_len(payload) + SUBMIT_FRAME_OVERHEAD_BYTES
}

/// Whether a proof for tile `h x w` at `k` is predicted to fit the encoding's line cap.
pub fn proof_fits(enc: ResolvedProofEncoding, h: usize, w: usize, k: usize) -> bool {
    predicted_submit_line_bytes(enc, h, w, k) <= enc.max_line_bytes()
}

/// `k` itself if it fits, else the largest `K' < k` (multiple of [`K_FIT_ALIGNMENT`],
/// at least [`K_FIT_MIN`]) that fits; `None` if nothing does.
pub fn select_k_for_encoding(
    enc: ResolvedProofEncoding,
    h: usize,
    w: usize,
    k: usize,
) -> Option<usize> {
    if proof_fits(enc, h, w, k) {
        return Some(k);
    }
    let mut cand = (k / K_FIT_ALIGNMENT) * K_FIT_ALIGNMENT;
    if cand == k {
        cand = cand.saturating_sub(K_FIT_ALIGNMENT);
    }
    while cand >= K_FIT_MIN {
        if proof_fits(enc, h, w, cand) {
            return Some(cand);
        }
        cand -= K_FIT_ALIGNMENT;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use ResolvedProofEncoding::{Gzip, Plain, Zstd};

    /// (h, w, k, measured raw bytes, measured plain base64 bytes), max over seeds and shapes.
    const MEASURED: &[(usize, usize, usize, usize, usize)] = &[
        (16, 32, 3072, 189_625, 252_836),
        (16, 32, 4096, 251_897, 335_864),
        (16, 32, 4608, 283_609, 378_148),
        (16, 32, 5120, 314_681, 419_576),
        (4, 128, 3072, 518_633, 691_512),
        (4, 128, 4096, 690_041, 920_056),
        (4, 128, 4608, 776_969, 1_035_960),
        (4, 128, 5120, 861_897, 1_149_196),
    ];

    #[test]
    fn bound_covers_every_measurement_and_stays_tight() {
        for &(h, w, k, raw, b64) in MEASURED {
            let ub = plain_proof_raw_bytes_upper_bound(h, w, k);
            assert!(ub >= raw, "{h}x{w} K={k}: bound {ub} < measured {raw}");
            assert!(
                ub <= raw + raw / 25,
                "{h}x{w} K={k}: bound {ub} more than 4 % loose vs {raw}"
            );
            assert!(base64_len(ub) >= b64);
        }
    }

    #[test]
    fn plain_cap_boundaries() {
        // The bug: 4x128 at K=5120 is 1,149,196 B of base64, over the 1 MiB plain cap.
        assert!(!proof_fits(Plain, 4, 128, 5120));
        // 4x128 fits plain at K=4608 (1,035,960 B measured, 1,047,006 B predicted line).
        assert!(proof_fits(Plain, 4, 128, 4608));
        assert!(predicted_submit_line_bytes(Plain, 4, 128, 4608) <= Plain.max_line_bytes());
        assert!(predicted_submit_line_bytes(Plain, 4, 128, 4608) > Plain.max_line_bytes() - 4096);
        // The default 16x32 fits plain far beyond the K the miner uses (<= 6144).
        for k in [1024, 4096, 5120, 6144, 8192, 12288] {
            assert!(proof_fits(Plain, 16, 32, k), "16x32 K={k}");
        }
        assert!(!proof_fits(Plain, 16, 32, 13312));
    }

    #[test]
    fn compressed_cap_boundaries() {
        for enc in [Gzip, Zstd] {
            for k in [4096, 5120, 6144] {
                assert!(proof_fits(enc, 16, 32, k));
                assert!(proof_fits(enc, 4, 128, k));
            }
            // 10 % budget: 4x128 stops fitting 256 KiB at about K = 11,540.
            assert!(proof_fits(enc, 4, 128, 11264));
            assert!(!proof_fits(enc, 4, 128, 12288));
        }
    }

    #[test]
    fn select_k_shrinks_only_when_needed() {
        assert_eq!(select_k_for_encoding(Plain, 16, 32, 5120), Some(5120));
        assert_eq!(select_k_for_encoding(Zstd, 4, 128, 5120), Some(5120));
        assert_eq!(select_k_for_encoding(Gzip, 4, 128, 5120), Some(5120));
        assert_eq!(select_k_for_encoding(Plain, 4, 128, 5120), Some(4608));
        assert_eq!(select_k_for_encoding(Plain, 4, 128, 4608), Some(4608));
        // Unaligned K rounds down to the alignment first.
        assert_eq!(select_k_for_encoding(Plain, 4, 128, 5000), Some(4608));
        for k in [5120, 6144, 8192, 65536] {
            let got = select_k_for_encoding(Plain, 4, 128, k).unwrap();
            assert!(proof_fits(Plain, 4, 128, got));
            assert!(got.is_multiple_of(K_FIT_ALIGNMENT) && got >= K_FIT_MIN);
            assert!(!proof_fits(Plain, 4, 128, got + K_FIT_ALIGNMENT));
        }
        // Nothing fits: an absurd tile at the minimum K.
        assert_eq!(select_k_for_encoding(Plain, 4096, 4096, 65536), None);
    }
}

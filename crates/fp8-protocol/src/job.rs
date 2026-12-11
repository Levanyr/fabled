//! Job source and share/block hit abstractions decoupling network protocols
//! (local `pearl-gateway` vs pool Stratum v4) from the CUDA mining engine.

use anyhow::Result;
use zk_pow::v4::api::{
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader},
    public_params::STATE_WINDOW_DEPTH,
};

/// Validates SHA256d `prev_block` chain linkage across `ancestors[..STATE_WINDOW_DEPTH]`
/// starting from `proposed.prev_block == ancestors[0].block_hash()`, followed by
/// `ancestors[i].incomplete.prev_block == ancestors[i + 1].block_hash()`.
///
/// Returns the length of the valid linked prefix in `0..=ancestors.len().min(STATE_WINDOW_DEPTH)`.
/// Returns `0` when `ancestors` is empty or `ancestors[0]` does not match `proposed.prev_block`.
pub fn validate_ancestor_chain(
    proposed: &IncompleteBlockHeader,
    ancestors: &[BlockHeader],
) -> usize {
    let limit = ancestors.len().min(STATE_WINDOW_DEPTH);
    if limit == 0 || proposed.prev_block != ancestors[0].block_hash() {
        return 0;
    }
    let mut valid_len = 1;
    for i in 0..(limit - 1) {
        if ancestors[i].incomplete.prev_block != ancestors[i + 1].block_hash() {
            break;
        }
        valid_len += 1;
    }
    valid_len
}

/// A mining job pushed from a [`JobSource`] to GPU workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiningJob {
    pub job_id: String,
    pub proposed_header: IncompleteBlockHeader,
    pub ancestor_header: BlockHeader,
    pub ancestor_chain: Vec<BlockHeader>,
    /// Share difficulty target (`nbits`-encoded) if pool-mining, or block `nbits` when solo.
    pub share_nbits: u32,
    pub block_nbits: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lottery_h: u32,
    pub lottery_w: u32,
    pub nonce_seed: u64,
}

/// Candidate winning tile extracted from GPU VRAM into host pinned memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareHit {
    pub job_id: String,
    pub nonce: u64,
    pub tile_a: u32,
    pub tile_b: u32,
    pub jackpot_msg: [u8; 64],
    pub jackpot_digest: Hash256,
    pub is_block_candidate: bool,
}

/// Pluggable upstream work provider (local `pearl-gateway` solo or Stratum v4 pool).
pub trait JobSource: Send + Sync {
    fn source_name(&self) -> &'static str;
    fn poll_job(&mut self) -> Result<Option<MiningJob>>;
    fn submit_hit(&mut self, hit: &ShareHit, proof_bytes: &[u8]) -> Result<bool>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hdr(prev_block: [u8; 32], seed: u8) -> BlockHeader {
        BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block,
                merkle_root: [seed; 32],
                timestamp: 1_770_000_000 + u32::from(seed),
                nbits: 0x1e02_0000,
            },
            proof_commitment: [seed.wrapping_mul(3); 32],
        }
    }

    #[test]
    fn validate_ancestor_chain_enforces_sha256d_linkage_and_depth_4() {
        let h0 = make_hdr([0x01; 32], 1);
        let h1 = make_hdr(h0.block_hash(), 2);
        let h2 = make_hdr(h1.block_hash(), 3);
        let h3 = make_hdr(h2.block_hash(), 4);
        let h4 = make_hdr(h3.block_hash(), 5);
        let proposed = IncompleteBlockHeader {
            version: 4,
            prev_block: h4.block_hash(),
            merkle_root: [0x99; 32],
            timestamp: 1_770_000_100,
            nbits: 0x1e02_0000,
        };

        // 5 linked headers -> capped to STATE_WINDOW_DEPTH (4).
        assert_eq!(
            validate_ancestor_chain(&proposed, &[h4, h3, h2, h1, h0]),
            STATE_WINDOW_DEPTH
        );
        // Empty -> 0.
        assert_eq!(validate_ancestor_chain(&proposed, &[]), 0);
        // Broken head link -> 0.
        let unlinked_head = make_hdr([0xAA; 32], 77);
        assert_eq!(
            validate_ancestor_chain(&proposed, &[unlinked_head, h3, h2]),
            0
        );
        // Broken link at index 2 -> truncated to valid prefix length 2.
        let bogus = make_hdr([0xBB; 32], 88);
        assert_eq!(validate_ancestor_chain(&proposed, &[h4, h3, bogus, h1]), 2);
    }
}

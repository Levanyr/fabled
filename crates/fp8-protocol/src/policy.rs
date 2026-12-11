//! Protocol v4 (Certificate v4 / PIP-3) constants and bounds pinned to
//! `third_party/pearl` (`fp8-scheme` branch).

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use zk_pow::v4::api::{
    layout::{JACKPOT_ENTRIES, check_lottery_layout},
    prequant::BLOCK_SIZE,
    public_params::{Device, HashId, PublicParams},
};

/// Immutable protocol policy bounds and rounding profile for Pearl Certificate v4.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolPolicy {
    pub cert_version: u32,
    pub min_k: usize,
    pub max_k: usize,
    pub k_alignment: usize,
    pub noise_rank: u16,
    pub prequant_block_size: usize,
    pub hash_id: HashId,
    pub device: Device,
    pub jackpot_entries: usize,
    pub max_blake3_witness_bytes: usize,
    pub lottery_h: usize,
    pub lottery_w: usize,
}

impl Default for ProtocolPolicy {
    fn default() -> Self {
        Self::v4_b200_default()
    }
}

impl ProtocolPolicy {
    /// Default Certificate v4 policy targeting `Device::B200` (which `sm_120` reproduces bit-for-bit).
    pub fn v4_b200_default() -> Self {
        Self {
            cert_version: zk_pow::v4::CERT_VERSION,
            min_k: PublicParams::MIN_K,
            max_k: PublicParams::MAX_K,
            k_alignment: 32,
            noise_rank: 32,
            prequant_block_size: BLOCK_SIZE,
            hash_id: HashId::Blake3Chunk1024,
            device: Device::B200,
            jackpot_entries: JACKPOT_ENTRIES,
            max_blake3_witness_bytes: PublicParams::MAX_BLAKE3_WITNESS_BYTES,
            lottery_h: 16,
            lottery_w: 32,
        }
    }

    /// Validates a dense synthetic matrix geometry `(m, n, k)` against v4 protocol rules.
    pub fn validate_dense_geometry(&self, m: usize, n: usize, k: usize) -> Result<()> {
        ensure!(m >= self.lottery_h && m <= (1 << 24), "invalid m={m}");
        ensure!(n >= self.lottery_w && n <= (1 << 24), "invalid n={n}");
        ensure!(
            m.is_multiple_of(self.lottery_h),
            "m={m} must be divisible by h={}",
            self.lottery_h
        );
        ensure!(
            n.is_multiple_of(self.lottery_w),
            "n={n} must be divisible by w={}",
            self.lottery_w
        );
        ensure!(
            k >= self.min_k && k <= self.max_k,
            "k={k} outside [{}..={}]",
            self.min_k,
            self.max_k
        );
        ensure!(
            k.is_multiple_of(self.k_alignment),
            "k={k} must be a multiple of {}",
            self.k_alignment
        );
        check_lottery_layout(self.lottery_h, self.lottery_w)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_matches_upstream_constants() {
        let p = ProtocolPolicy::default();
        assert_eq!(p.cert_version, 4);
        assert_eq!(p.min_k, 1024);
        assert_eq!(p.max_k, 65536);
        assert_eq!(p.noise_rank, 32);
        assert_eq!(p.prequant_block_size, 8);
        assert_eq!(p.device, Device::B200);
        assert_eq!((p.lottery_h, p.lottery_w), (16, 32));
        p.validate_dense_geometry(1024, 1024, 2048).unwrap();
        assert!(p.validate_dense_geometry(1024, 1024, 512).is_err());
        assert!(p.validate_dense_geometry(1024, 1024, 1055).is_err());
    }
}

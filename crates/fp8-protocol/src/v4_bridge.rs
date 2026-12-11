//! Bridge between `fp8-cuda-sys` GPU execution artifacts and `zk-pow` v4 types.

use anyhow::Result;
use pearl_blake3::blake3_digest;
use primitive_types::U256;
use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
    proof_utils::nbits_to_difficulty,
    public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
    verify::verify_plain_proof,
};

pub const LABEL_KEY_A: &[u8] = b"pearl/v4/FP8/key-A";
pub const LABEL_KEY_B: &[u8] = b"pearl/v4/FP8/key-B";
pub const LABEL_SEED_A: &[u8] = b"pearl/v4/FP8/seed-A";
pub const LABEL_SEED_B: &[u8] = b"pearl/v4/FP8/seed-B";
pub const LABEL_NOISE_LINE: &[u8] = b"pearl/v4/FP8/noise-line";
pub const LABEL_JACKPOT: &[u8] = b"pearl/v4/FP8/jackpot";

/// Derive a 32-byte Pearl v4 role subkey (`blake3_digest(label, key)`).
pub fn subkey(label: &[u8], key: Option<&Hash256>) -> Hash256 {
    blake3_digest(label, key.copied())
}

/// Keyed BLAKE3 digest of `msg` under `subkey(label, key)`.
pub fn hash_labelled(msg: &[u8], label: &[u8], key: Option<&Hash256>) -> Hash256 {
    blake3_digest(msg, Some(subkey(label, key)))
}

/// `keyA = H_"key-A"(proposed_header_76B)`.
pub fn key_a(proposed_header: &IncompleteBlockHeader) -> Hash256 {
    hash_labelled(&proposed_header.to_bytes(), LABEL_KEY_A, None)
}

/// `keyB = H_"key-B"(ancestor_header_108B)`.
pub fn key_b(ancestor_header: &BlockHeader) -> Hash256 {
    hash_labelled(&ancestor_header.to_bytes(), LABEL_KEY_B, None)
}

/// Encodes `pB = (k, r=32, Quant=0, Device, n, hash_idB, w, e=0)` (19 bytes LE).
pub fn encode_p_b_dense(k: u32, n: u32, w: u32, hash_id: HashId, device: Device) -> [u8; 19] {
    let mut out = [0u8; 19];
    out[0..4].copy_from_slice(&k.to_le_bytes());
    out[4..6].copy_from_slice(&32u16.to_le_bytes());
    out[6] = Quant::Fp8E4M3Prequant as u8;
    out[7] = device as u8;
    out[8..12].copy_from_slice(&n.to_le_bytes());
    out[12] = hash_id as u8;
    out[13..17].copy_from_slice(&w.to_le_bytes());
    out[17..19].copy_from_slice(&0u16.to_le_bytes());
    out
}

/// Encodes `pA = (m, hash_idA, h)` (9 bytes LE).
pub fn encode_p_a_dense(m: u32, h: u32, hash_id: HashId) -> [u8; 9] {
    let mut out = [0u8; 9];
    out[0..4].copy_from_slice(&m.to_le_bytes());
    out[4] = hash_id as u8;
    out[5..9].copy_from_slice(&h.to_le_bytes());
    out
}

/// Computes the inclusive little-endian U256 difficulty bound `min(U256::MAX, target * h * w * k)`,
/// formatted as 8 little-endian `u32` words for GPU comparison.
pub fn compute_difficulty_bound_le(nbits: u32, h: u32, w: u32, k: u32) -> [u32; 8] {
    let target = nbits_to_difficulty(nbits);
    let adjustment = h
        .checked_mul(w)
        .and_then(|x| x.checked_mul(k))
        .unwrap_or(u32::MAX);
    let bound = if target > U256::MAX / adjustment {
        U256::MAX
    } else {
        target * adjustment
    };
    let mut bytes = [0u8; 32];
    bound.to_little_endian(&mut bytes);
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap()))
}

/// Minimal Merkle proof opening extracted from GPU VRAM for one operand strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedPlaneOpening {
    pub row_indices: Vec<usize>,
    pub leaf_indices: Vec<usize>,
    pub leaf_data: Vec<Vec<u8>>,
    pub total_leaves: usize,
    pub root: Hash256,
    pub siblings: Vec<Hash256>,
}

impl ExtractedPlaneOpening {
    /// Builds an `ExtractedPlaneOpening` from contiguous flat leaf & sibling slices using
    /// exact pre-sized vectors (avoiding growth reallocations).
    #[allow(clippy::too_many_arguments)]
    pub fn from_flat_slices(
        row_start: usize,
        row_count: usize,
        first_leaf: usize,
        num_leaves: usize,
        chunk_len: usize,
        total_leaves: usize,
        root: Hash256,
        flat_leaves: &[u8],
        num_siblings: usize,
        flat_siblings: &[u8],
    ) -> Self {
        let mut leaf_data = Vec::with_capacity(num_leaves);
        for i in 0..num_leaves {
            let start = i * chunk_len;
            leaf_data.push(flat_leaves[start..start + chunk_len].to_vec());
        }
        let mut siblings = Vec::with_capacity(num_siblings);
        for i in 0..num_siblings {
            let start = i * 32;
            let mut h = [0u8; 32];
            h.copy_from_slice(&flat_siblings[start..start + 32]);
            siblings.push(h);
        }
        Self {
            row_indices: (row_start..row_start + row_count).collect(),
            leaf_indices: (first_leaf..first_leaf + num_leaves).collect(),
            leaf_data,
            total_leaves,
            root,
            siblings,
        }
    }

    pub fn into_matrix_merkle_proof(self) -> MatrixMerkleProof {
        MatrixMerkleProof::new(
            self.leaf_data,
            self.leaf_indices,
            self.row_indices,
            self.total_leaves,
            self.root,
            self.siblings,
        )
    }

    /// Total byte size of opened leaf payloads and Merkle sibling digests.
    pub fn payload_bytes(&self) -> usize {
        self.leaf_data.iter().map(Vec::len).sum::<usize>() + self.siblings.len() * 32
    }
}

/// Assembles a dense Certificate v4 `PlainProofV4` from minimal VRAM-extracted Merkle openings.
#[allow(clippy::too_many_arguments)]
pub fn build_dense_plain_proof_v4(
    ancestor_header: BlockHeader,
    ancestor_chain: Vec<BlockHeader>,
    m: u32,
    n: u32,
    k: u32,
    h: u32,
    w: u32,
    hash_id: HashId,
    a_values: ExtractedPlaneOpening,
    a_scales: ExtractedPlaneOpening,
    b_values: ExtractedPlaneOpening,
    b_scales: ExtractedPlaneOpening,
) -> PlainProofV4 {
    let job = JobParams {
        ancestor_header,
        common: CommonParams {
            k,
            r: 32,
            quant: Quant::Fp8E4M3Prequant,
            device: Device::B200,
        },
        operands: Sides {
            a: OperandParams {
                num_rows: m,
                hash_id,
                tile_size: h,
            },
            b: OperandParams {
                num_rows: n,
                hash_id,
                tile_size: w,
            },
        },
        moe: None,
    };

    PlainProofV4 {
        job,
        ancestor_chain,
        values: Sides {
            a: a_values.into_matrix_merkle_proof(),
            b: b_values.into_matrix_merkle_proof(),
        },
        scales: Sides {
            a: a_scales.into_matrix_merkle_proof(),
            b: b_scales.into_matrix_merkle_proof(),
        },
        moe_witness: None,
    }
}

/// Verifies a dense `PlainProofV4` directly against `zk-pow`'s Certificate v4 verifier.
pub fn verify_plain_proof_v4(
    proposed_header: &IncompleteBlockHeader,
    proof: &PlainProofV4,
    nbits_override: Option<u32>,
) -> Result<()> {
    verify_plain_proof(proposed_header, proof, nbits_override)
}

/// Proof witness that has passed local `verify_plain_proof_v4` and been canonically serialized once.
///
/// Passing this newtype into network submitters (`GatewayClient` / `StratumV4Client`) eliminates
/// redundant second-pass `verify_plain_proof_v4` CPU work while holding transport locks.
#[derive(Debug, Clone)]
pub struct VerifiedPlainProofV4 {
    proof: PlainProofV4,
    serialized_bytes: Vec<u8>,
    proposed_header_bytes: [u8; 76],
    verified_nbits: Option<u32>,
}

impl VerifiedPlainProofV4 {
    /// Verifies `proof` via `verify_plain_proof_v4` and serializes its canonical wire bytes once.
    pub fn verify(
        proposed_header: &IncompleteBlockHeader,
        proof: PlainProofV4,
        nbits_override: Option<u32>,
    ) -> Result<Self> {
        verify_plain_proof_v4(proposed_header, &proof, nbits_override)?;
        let serialized_bytes = proof.to_bytes()?;
        Ok(Self {
            proof,
            serialized_bytes,
            proposed_header_bytes: proposed_header.to_bytes(),
            verified_nbits: nbits_override,
        })
    }

    pub fn proof(&self) -> &PlainProofV4 {
        &self.proof
    }

    pub fn serialized_bytes(&self) -> &[u8] {
        &self.serialized_bytes
    }

    pub fn proposed_header_bytes(&self) -> &[u8; 76] {
        &self.proposed_header_bytes
    }

    pub fn verified_nbits(&self) -> Option<u32> {
        self.verified_nbits
    }

    /// Test-only constructor for transport/framing latency tests (`dev-dependencies` only).
    #[cfg(feature = "test-utils")]
    pub fn from_unverified_for_transport_test(
        proposed_header: &IncompleteBlockHeader,
        proof: PlainProofV4,
        nbits_override: Option<u32>,
    ) -> Result<Self> {
        let serialized_bytes = proof.to_bytes()?;
        Ok(Self {
            proof,
            serialized_bytes,
            proposed_header_bytes: proposed_header.to_bytes(),
            verified_nbits: nbits_override,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARENT: Hash256 = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31,
    ];

    fn hex32(s: &str) -> Hash256 {
        std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
    }

    #[test]
    fn subkeys_match_upstream_pins() {
        let cases: &[(&[u8], &str, &str)] = &[
            (
                LABEL_KEY_A,
                "8bd812084a635e5161f84d2fb34f5c50d4e979becc07437fd4d4f6f4896cbc9d",
                "e97059b9fd3a5c744225db08e9dc3e63d795a51ddce01e2ea82f5e9c06925165",
            ),
            (
                LABEL_KEY_B,
                "521d46f9dd031c281000380a382c3fdcd393ff59c71336c13b7347ad2c1a938f",
                "028107616c23fc723994b6e249e45b58f4e2e36aa1b4263be9c1041002ad8a58",
            ),
            (
                LABEL_SEED_A,
                "060fe1ea0482eb3b2cfb927fbcf7e5dd48118192fcb45dca34a58faec0469299",
                "9b454df4917a237f845a35fec59bda9e598b0c1222e09abe52cea8bf118890e6",
            ),
            (
                LABEL_SEED_B,
                "5472d30cc74f93d9273d7d3612bde3702b8f2f5958b4efc5e9235b0ec86b4e3a",
                "8330940458d1f040028c474dff27882dcf717656c5ed49bb9ca083bbff39faf1",
            ),
            (
                LABEL_NOISE_LINE,
                "7aadc28ccbbef879bd58974d4b38c9d538c33b21ee6460b3185e933df1179e90",
                "3f5176a01068c0b9e3c364a8670767a1b909dc5e2762ff99110edbcfe424c198",
            ),
            (
                LABEL_JACKPOT,
                "bce6af9f8fc1313d6904c8315a10e58b476a0cda822c1be77233c98eb1127eb5",
                "1abccbdca824c1fa9707f6456144fcd48a2567a143ac8dc85c7b6ff11f3dc28f",
            ),
        ];

        for &(label, default_hex, keyed_hex) in cases {
            assert_eq!(subkey(label, None), hex32(default_hex));
            assert_eq!(subkey(label, Some(&PARENT)), hex32(keyed_hex));
        }
    }

    #[test]
    fn encode_p_a_b_dense_matches_plain_proof_wire_bytes() {
        let proof = build_dense_plain_proof_v4(
            BlockHeader::default(),
            vec![],
            1024,
            4096,
            2048,
            4,
            128,
            HashId::Blake3Chunk1024,
            ExtractedPlaneOpening {
                row_indices: vec![0],
                leaf_indices: vec![0],
                leaf_data: vec![vec![0u8; 1024]],
                total_leaves: 1,
                root: [0u8; 32],
                siblings: vec![],
            },
            ExtractedPlaneOpening {
                row_indices: vec![0],
                leaf_indices: vec![0],
                leaf_data: vec![vec![0u8; 1024]],
                total_leaves: 1,
                root: [0u8; 32],
                siblings: vec![],
            },
            ExtractedPlaneOpening {
                row_indices: vec![0],
                leaf_indices: vec![0],
                leaf_data: vec![vec![0u8; 1024]],
                total_leaves: 1,
                root: [0u8; 32],
                siblings: vec![],
            },
            ExtractedPlaneOpening {
                row_indices: vec![0],
                leaf_indices: vec![0],
                leaf_data: vec![vec![0u8; 1024]],
                total_leaves: 1,
                root: [0u8; 32],
                siblings: vec![],
            },
        );
        let wire = proof.to_bytes().unwrap();
        // `job` serializes first as fixint bincode Vec<u8> (8B len=136 || ancestor 108B || pB 19B || pA 9B).
        assert_eq!(u64::from_le_bytes(wire[0..8].try_into().unwrap()), 136);
        let job_wire = &wire[8..8 + 136];
        let expected_pb = encode_p_b_dense(2048, 4096, 128, HashId::Blake3Chunk1024, Device::B200);
        let expected_pa = encode_p_a_dense(1024, 4, HashId::Blake3Chunk1024);
        assert_eq!(&job_wire[108..127], &expected_pb);
        assert_eq!(&job_wire[127..136], &expected_pa);
    }

    #[test]
    fn difficulty_bound_matches_edge_cases() {
        // Zero mantissa -> zero bound
        assert_eq!(
            compute_difficulty_bound_le(0x1d000000, 4, 128, 1024),
            [0u32; 8]
        );
        // Overflow clamp to U256::MAX
        assert_eq!(
            compute_difficulty_bound_le(0x207fffff, 4, 128, 1024),
            [u32::MAX; 8]
        );
        // Normal multiplication: 0x1d00ffff * (4 * 128 * 1024 = 2^19)
        let got = compute_difficulty_bound_le(0x1d00ffff, 4, 128, 1024);
        let want_u256 = nbits_to_difficulty(0x1d00ffff) * (4u32 * 128 * 1024);
        let mut want_bytes = [0u8; 32];
        want_u256.to_little_endian(&mut want_bytes);
        let got_bytes: Vec<u8> = got.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(got_bytes.as_slice(), &want_bytes);
    }
}

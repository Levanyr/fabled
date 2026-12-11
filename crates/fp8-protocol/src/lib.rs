//! Pearl Certificate v4 (PIP-3 FP8) protocol policy, hardware SKU profiles,
//! job abstractions, and bit-exact B200 FP8 reference arithmetic.

pub mod b200_ref;
pub mod eco;
pub mod job;
pub mod policy;
pub mod sku;
pub mod v4_bridge;

pub use b200_ref::{matmul_fp8, matmul_fp8_parallel};
pub use eco::OperandMode;
pub use job::{JobSource, MiningJob, ShareHit, validate_ancestor_chain};
pub use policy::ProtocolPolicy;
pub use sku::{OperatingProfile, ProfileExpect, SkuProfile};

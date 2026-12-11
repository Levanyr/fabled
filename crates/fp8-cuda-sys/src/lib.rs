//! Safe Rust wrapper + raw FFI declarations over the Fabled kernel library
//! (`libfabled_kernels.a`, C ABI in `include/fabled_kernels.h`).

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::sync::{Arc, RwLock};

use anyhow::{Result, ensure};
use fp8_protocol::eco::{OperandMode, derive_eco_seed_a, derive_eco_seed_b};
use fp8_protocol::v4_bridge::{
    ExtractedPlaneOpening, compute_difficulty_bound_le, encode_p_a_dense, encode_p_b_dense, key_a,
    key_b,
};
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::{Device, HashId},
};

/// Structured error returned by CUDA FFI operations so callers can distinguish
/// VRAM preflight failures (`-3`), budget rejections (`-2`), OOM (`2`), and
/// sticky driver/context faults (`700`, `719`, `46`, `715`, `716`).
#[derive(Debug, Clone)]
pub struct CudaOpError {
    pub op: &'static str,
    pub code: i32,
    pub detail: String,
}

impl CudaOpError {
    pub fn new(op: &'static str, code: i32, detail: impl Into<String>) -> Self {
        Self {
            op,
            code,
            detail: detail.into(),
        }
    }

    pub fn is_vram_preflight(&self) -> bool {
        self.code == -3
    }

    pub fn is_vram_budget(&self) -> bool {
        self.code == -2
    }

    pub fn is_oom(&self) -> bool {
        self.code == 2
    }

    pub fn is_sticky_fatal(&self) -> bool {
        matches!(self.code, 46 | 700 | 715 | 716 | 719)
    }
}

impl fmt::Display for CudaOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() {
            write!(
                f,
                "{} failed with CUDA/pipeline code {}",
                self.op, self.code
            )
        } else {
            write!(
                f,
                "{} failed (code {}): {}",
                self.op, self.code, self.detail
            )
        }
    }
}

impl std::error::Error for CudaOpError {}

/// Extracts the raw CUDA/pipeline integer error code from an `anyhow::Error` if present.
pub fn cuda_error_code(err: &anyhow::Error) -> Option<i32> {
    err.downcast_ref::<CudaOpError>().map(|e| e.code)
}

/// Returns true if `err` is a sticky CUDA context/device fault requiring process restart.
pub fn is_sticky_cuda_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<CudaOpError>()
        .is_some_and(CudaOpError::is_sticky_fatal)
}

/// Returns true if `err` indicates insufficient free VRAM (`rc == -3`, `-2`, or CUDA OOM `2`).
pub fn is_vram_pressure_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<CudaOpError>()
        .is_some_and(|e| e.is_vram_preflight() || e.is_vram_budget() || e.is_oom())
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmMode {
    /// Full-rate `sm_120a` block-scaled FP8 (`kind::mxf8f6f4`, unit `ue8m0 = 0x7F`).
    MxF8F6F4 = 0,
    /// Plain `sm_120a` FP8 `mma.sync` (half rate, parity cross-check).
    PlainF8 = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8DeviceInfoRaw {
    pub name: [c_char; 128],
    pub pci_bus_id: [c_char; 16],
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub total_vram_bytes: usize,
    pub l2_cache_bytes: usize,
    pub max_smem_per_block: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8GemmConfig {
    pub mode: i32,
    pub swizzle_group: i32,
    pub blocks_per_sm: i32,
    pub block_k: i32,
    pub stages: i32,
}

impl Default for Fp8GemmConfig {
    fn default() -> Self {
        Self {
            mode: GemmMode::MxF8F6F4 as i32,
            swizzle_group: 8,
            blocks_per_sm: 0,
            block_k: 64,
            stages: 2,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8PipelineConfig {
    pub device_idx: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub lottery_h: i32,
    pub lottery_w: i32,
    pub chunk_len: i32,
    pub gemm_cfg: Fp8GemmConfig,
    pub vram_budget_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8JobDesc {
    pub b_seed: u64,
    pub job_seq: u32,
    pub force_rebuild_b: i32,
    pub bound_le: [u32; 8],
    pub key_a: [u8; 32],
    pub key_b: [u8; 32],
    pub p_a: [u8; 9],
    pub p_b: [u8; 19],
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8HitRecord {
    pub round_nonce: u64,
    pub slot: u32,
    pub tile_a: u32,
    pub tile_b: u32,
    pub job_seq: u32,
    pub jackpot_msg: [u8; 64],
    pub jackpot_digest: [u8; 32],
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
}

impl Default for Fp8HitRecord {
    fn default() -> Self {
        Self {
            round_nonce: 0,
            slot: 0,
            tile_a: 0,
            tile_b: 0,
            job_seq: 0,
            jackpot_msg: [0u8; 64],
            jackpot_digest: [0u8; 32],
            hash_a: [0u8; 32],
            hash_b: [0u8; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8PlaneOpeningOut {
    pub first_leaf: u32,
    pub num_leaves: u32,
    pub total_leaves: u32,
    pub num_siblings: u32,
    pub root: [u8; 32],
    pub leaf_bytes_out: *mut u8,
    pub leaf_bytes_cap: usize,
    pub siblings_out: *mut u8,
    pub siblings_cap: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8L2PersistenceInfo {
    pub l2_cache_bytes: usize,
    pub persist_max_bytes: usize,
    pub window_max_bytes: usize,
    pub ab_span_bytes: usize,
    pub window_bytes: usize,
    pub persist_bytes: usize,
    pub hit_ratio: f32,
    pub active: u8,
    pub covers_a_and_b: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8CanaryLayerAReport {
    pub sm_count: u32,
    pub sms_tested: u32,
    pub sm_fault_count: u32,
    pub first_fault_smid: u32,
    pub first_fault_word: u32,
    pub first_fault_got: u32,
    pub first_fault_expected: u32,
    pub iters_run: u32,
    pub sm_tested_mask: [u32; 8],
    pub sm_fault_mask: [u32; 8],
    pub digest_xor: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8CanaryLayerBReport {
    pub rounds_burst1: u32,
    pub rounds_burst2: u32,
    pub hits_burst1: u32,
    pub hits_burst2: u32,
    pub burst1_digest_xor: [u32; 8],
    pub burst2_digest_xor: [u32; 8],
    pub sm_tested_mask: [u32; 8],
    pub sms_tested: u32,
    pub dmr_match: u32,
    pub hits_copied: u32,
    pub used_full_digest_xor: u32,
}

// Compile-time ABI parity guards matching C++ `static_assert` checks in the kernel library.
const _: () = {
    assert!(std::mem::size_of::<Fp8DeviceInfoRaw>() == 184);
    assert!(std::mem::size_of::<Fp8GemmConfig>() == 20);
    assert!(std::mem::size_of::<Fp8PipelineConfig>() == 56);
    assert!(std::mem::size_of::<Fp8JobDesc>() == 144);
    assert!(std::mem::size_of::<Fp8HitRecord>() == 184);
    assert!(std::mem::size_of::<Fp8PlaneOpeningOut>() == 80);
    assert!(std::mem::size_of::<Fp8L2PersistenceInfo>() == 56);
    assert!(std::mem::size_of::<Fp8CanaryLayerAReport>() == 128);
    assert!(std::mem::size_of::<Fp8CanaryLayerBReport>() == 128);
};

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub pci_bus_id: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub total_vram_bytes: usize,
    pub l2_cache_bytes: usize,
    pub max_smem_per_block: usize,
}

/// Return code of every kernel entry point in a `stub-kernels` build (no kernel library).
pub const STUB_RC: i32 = -100;

/// ABI version this crate was written against (`FABLED_KERNELS_ABI_VERSION` in
/// `include/fabled_kernels.h`; the build script refuses a prebuilt library of another version).
pub const ABI_VERSION: u32 = 1;

/// Where the kernel library of this build came from: `prebuilt`, `stub` or `nvcc`.
pub const KERNELS_SOURCE: &str = env!("FP8_KERNELS_SOURCE");

/// `true` when this build has no kernel library (`stub-kernels`): every GPU call fails with
/// [`STUB_RC`].
pub const STUB_KERNELS: bool = cfg!(feature = "stub-kernels");

/// Declares the kernel library's C entry points, or (feature `stub-kernels`) Rust stand-ins with
/// the same signatures that return [`STUB_RC`] / zero and touch no argument.
macro_rules! kernel_abi {
    ($( $(#[$meta:meta])* pub fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? ; )*) => {
        #[cfg(not(feature = "stub-kernels"))]
        unsafe extern "C" {
            $( $(#[$meta])* pub fn $name($($arg: $ty),*) $(-> $ret)?; )*
        }
        #[cfg(feature = "stub-kernels")]
        mod kernel_stubs {
            #![allow(unused_variables, clippy::missing_safety_doc, clippy::too_many_arguments)]
            use super::*;
            $(
                $(#[$meta])*
                pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                    <kernel_abi!(@ret $($ret)?) as StubRet>::stub()
                }
            )*
        }
        #[cfg(feature = "stub-kernels")]
        pub use kernel_stubs::*;
    };
    (@ret) => { () };
    (@ret $ret:ty) => { $ret };
}

#[cfg(feature = "stub-kernels")]
trait StubRet {
    fn stub() -> Self;
}
#[cfg(feature = "stub-kernels")]
impl StubRet for i32 {
    fn stub() -> Self {
        STUB_RC
    }
}
#[cfg(feature = "stub-kernels")]
impl StubRet for i64 {
    fn stub() -> Self {
        i64::from(STUB_RC)
    }
}
#[cfg(feature = "stub-kernels")]
impl StubRet for usize {
    fn stub() -> Self {
        0
    }
}
#[cfg(feature = "stub-kernels")]
impl StubRet for f64 {
    fn stub() -> Self {
        -1.0
    }
}
#[cfg(feature = "stub-kernels")]
impl StubRet for () {
    fn stub() -> Self {}
}

kernel_abi! {
    pub fn fp8_cuda_device_count(count_out: *mut i32) -> i32;
    /// R3/R4 S1 D5: writes the `FP8_DIAG_TS=1` frag256x128_v2 trace ring to a CSV (-2 when the
    /// build has no trace).
    pub fn fp8_diag_ts_dump_csv(device: i32, path: *const c_char) -> i32;
    /// R3/R4 S1 item 9: host-only A fragment layout self-test (mismatch count, -1 bad args).
    pub fn fp8_frag_layout_selftest_host(rows: i32, k: i32) -> i64;
    pub fn fp8_cuda_get_device_info(device_idx: i32, info_out: *mut Fp8DeviceInfoRaw) -> i32;
    pub fn fp8_gemm_b200_host(
        device_idx: i32,
        a_host: *const u8,
        b_host: *const u8,
        acc_host_or_null: *const f32,
        c_host_out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        cfg: *const Fp8GemmConfig,
    ) -> i32;
    pub fn fp8_gemm_sm120_bench(
        device_idx: i32,
        m: i32,
        n: i32,
        k: i32,
        cfg: *const Fp8GemmConfig,
        warmup_iters: i32,
        timed_iters: i32,
        avg_ms_out: *mut f64,
    ) -> i32;
    pub fn fp8_gemm_cublaslt_bench(
        device_idx: i32,
        m: i32,
        n: i32,
        k: i32,
        fast_accum: i32,
        warmup_iters: i32,
        timed_iters: i32,
        avg_ms_out: *mut f64,
    ) -> i32;

    pub fn fp8_pipeline_create(cfg: *const Fp8PipelineConfig, handle_out: *mut *mut c_void) -> i32;
    pub fn fp8_pipeline_destroy(handle: *mut c_void);
    pub fn fp8_pipeline_vram_bytes(handle: *const c_void) -> usize;
    pub fn fp8_pipeline_last_kernel_ms(handle: *const c_void) -> f64;
    pub fn fp8_pipeline_set_operand_mode(handle: *mut c_void, operand_mode: u32) -> i32;
    pub fn fp8_pipeline_set_eco_seeds(
        handle: *mut c_void,
        seed_a_32b: *const u8,
        seed_b_32b: *const u8,
    ) -> i32;
    pub fn fp8_eco_fill_host(
        device_idx: i32,
        side: u32,
        rows: i32,
        k: i32,
        seed_32b: *const u8,
        round_nonce: u64,
        out_host: *mut i8,
    ) -> i32;
    pub fn fp8_eco_set_pattern_host(device_idx: i32, operand_mode: u32) -> i32;
    pub fn fp8_pipeline_update_job(handle: *mut c_void, job: *const Fp8JobDesc) -> i32;
    pub fn fp8_pipeline_run_rounds(
        handle: *mut c_void,
        start_nonce: u64,
        num_rounds: u32,
        stop_on_hit: i32,
        rounds_executed_out: *mut u32,
    ) -> i32;
    pub fn fp8_pipeline_poll_hits(
        handle: *mut c_void,
        hits_out: *mut Fp8HitRecord,
        cap: u32,
        count_out: *mut u32,
        overflow_out: *mut u32,
    ) -> i32;
    pub fn fp8_pipeline_clear_hits(handle: *mut c_void) -> i32;
    pub fn fp8_pipeline_extract_opening(
        handle: *mut c_void,
        slot: u32,
        tile_a: u32,
        tile_b: u32,
        a_val_out: *mut Fp8PlaneOpeningOut,
        a_scale_out: *mut Fp8PlaneOpeningOut,
        b_val_out: *mut Fp8PlaneOpeningOut,
        b_scale_out: *mut Fp8PlaneOpeningOut,
    ) -> i32;
    pub fn fp8_pipeline_extract_opening_for_nonce(
        handle: *mut c_void,
        slot: u32,
        round_nonce: u64,
        tile_a: u32,
        tile_b: u32,
        a_val_out: *mut Fp8PlaneOpeningOut,
        a_scale_out: *mut Fp8PlaneOpeningOut,
        b_val_out: *mut Fp8PlaneOpeningOut,
        b_scale_out: *mut Fp8PlaneOpeningOut,
    ) -> i32;
    pub fn fp8_pipeline_set_abort(handle: *mut c_void, abort: u32) -> i32;
    pub fn fp8_pipeline_submit_burst(
        handle: *mut c_void,
        start_nonce: u64,
        num_rounds: u32,
        stop_on_hit: i32,
        ticket_out: *mut u32,
    ) -> i32;
    pub fn fp8_pipeline_collect_burst(
        handle: *mut c_void,
        ticket: u32,
        hits_out: *mut Fp8HitRecord,
        cap: u32,
        count_out: *mut u32,
        overflow_out: *mut u32,
        rounds_executed_out: *mut u32,
        stop_latched_out: *mut u32,
    ) -> i32;
    pub fn fp8_pipeline_drain(handle: *mut c_void) -> i32;
    pub fn fp8_pipeline_get_l2_info(
        handle: *const c_void,
        info_out: *mut Fp8L2PersistenceInfo,
    ) -> i32;
    pub fn fp8_pipeline_while_graph_enabled(handle: *const c_void) -> i32;
    pub fn fp8_pipeline_cu13_sidecar_active(handle: *const c_void) -> i32;
    pub fn fp8_pipeline_run_canary_layer_a(
        handle: *mut c_void,
        expected_digest_xor_8: *const u32,
        iters: u32,
        report_out: *mut Fp8CanaryLayerAReport,
    ) -> i32;
    pub fn fp8_pipeline_run_canary_layer_b(
        handle: *mut c_void,
        canary_nonce: u64,
        easy_bound_le_8: *const u32,
        hits_out: *mut Fp8HitRecord,
        max_hits: u32,
        report_out: *mut Fp8CanaryLayerBReport,
    ) -> i32;

    pub fn fp8_blake3_merkle_root_host(
        device_idx: i32,
        data: *const u8,
        raw_len: usize,
        chunk_len: u32,
        key_32b: *const u8,
        root_out_32b: *mut u8,
    ) -> i32;
    pub fn fp8_prep_opt1_selftest_host(
        device_idx: i32,
        warps: u32,
        mismatches_out_2: *mut u64,
    ) -> i32;
    pub fn fp8_prep_swar_quad_selftest_host(
        device_idx: i32,
        samples: u32,
        mismatches_out_2: *mut u64,
    ) -> i32;
    pub fn fp8_noise_lines_host(
        device_idx: i32,
        seed_32b: *const u8,
        side: u8,
        factor: u8,
        start_line: u32,
        count: u32,
        out_fp8: *mut u8,
    ) -> i32;
    pub fn fp8_exact_norms_host(
        device_idx: i32,
        codes: *const i8,
        scales: *const u16,
        rows: i32,
        k: i32,
        l2_out: *mut u16,
        linf_out: *mut u16,
        alpha_out: *mut u16,
        beta_out: *mut u16,
    ) -> i32;
    pub fn fp8_noisy_quantize_host(
        device_idx: i32,
        codes: *const i8,
        scales: *const u16,
        e_fp8: *const u8,
        f_fp8: *const u8,
        rows: i32,
        k: i32,
        out_fp8: *mut u8,
    ) -> i32;

    // ---- Experimental core-voltage backend (see `include/fabled_kernels.h`) ----
    pub fn fp8_vctl_open(
        canonical_pci_bus_id: *const c_char,
        pci_bus: u32,
        out: *mut *mut c_void,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    pub fn fp8_vctl_close(h: *mut c_void);
    pub fn fp8_vctl_probe(
        h: *mut c_void,
        out: *mut Fp8VctlProbe,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    pub fn fp8_vctl_read_meas_volt_uv(h: *mut c_void, uv_out: *mut u32) -> i32;
    pub fn fp8_vctl_set_limit_offset(
        h: *mut c_void,
        which: u32,
        new_off_uv: i32,
        readback: *mut Fp8VctlLimit,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    pub fn fp8_vctl_read_vf_status(
        h: *mut c_void,
        pts: *mut Fp8VctlVfPoint,
        cap: u32,
        info_out: *mut Fp8VctlVfInfo,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    pub fn fp8_vctl_read_temp_c(h: *mut c_void, out: *mut u32) -> i32;
    /// Checks the closed library's V/f table parser on synthetic tables (0 = all cases pass).
    pub fn fp8_vctl_parse_selftest() -> i32;
    pub fn fp8_vctl_set_curve_shift(
        h: *mut c_void,
        new_shift_uv: i32,
        readback_uv: *mut i32,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
}

#[cfg(not(feature = "stub-kernels"))]
unsafe extern "C" {
    fn fp8_abi_version() -> u32;
    fn fp8_build_info() -> *const c_char;
}

/// ABI version reported by the linked kernel library.
pub fn library_abi_version() -> u32 {
    #[cfg(not(feature = "stub-kernels"))]
    {
        unsafe { fp8_abi_version() }
    }
    #[cfg(feature = "stub-kernels")]
    {
        ABI_VERSION
    }
}

/// Build description of the linked kernel library (version, toolkit, targets, build kind).
pub fn library_build_info() -> String {
    #[cfg(not(feature = "stub-kernels"))]
    {
        let p = unsafe { fp8_build_info() };
        if p.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
    #[cfg(feature = "stub-kernels")]
    {
        "stub-kernels (no kernel library; GPU calls fail)".to_string()
    }
}

/// Fails when the linked kernel library speaks another ABI than this crate, or is a stub.
pub fn check_kernel_library() -> Result<()> {
    ensure!(
        !STUB_KERNELS,
        "this binary was built with stub-kernels (no kernel library): it cannot drive a GPU; \
         rebuild with FP8_KERNELS_PREBUILT=/path/to/libfabled_kernels.a"
    );
    let got = library_abi_version();
    ensure!(
        got == ABI_VERSION,
        "kernel library ABI {got} does not match this binary (ABI {ABI_VERSION})"
    );
    Ok(())
}

/// Rail floor limit selector for [`fp8_vctl_set_limit_offset`].
pub const VCTL_LIMIT_FLOOR: u32 = 0;
/// Rail cap limit selector for [`fp8_vctl_set_limit_offset`].
pub const VCTL_LIMIT_CAP: u32 = 1;

/// One rail limit as read back by the voltage backend.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8VctlLimit {
    pub vfe_idx: u32,
    pub eff_uv: u32,
    pub off_uv: i32,
    pub _reserved: u32,
}

/// Read-only probe of the voltage backend.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8VctlProbe {
    pub gpu_name: [c_char; 128],
    pub driver_version: [c_char; 128],
    pub ctrl_table_size: u64,
    pub curve_shift_uv: i32,
    pub meas_volt_uv: u32,
    pub floor: Fp8VctlLimit,
    pub cap: Fp8VctlLimit,
}

impl Default for Fp8VctlProbe {
    fn default() -> Self {
        Self {
            gpu_name: [0; 128],
            driver_version: [0; 128],
            ctrl_table_size: 0,
            curve_shift_uv: 0,
            meas_volt_uv: 0,
            floor: Fp8VctlLimit::default(),
            cap: Fp8VctlLimit::default(),
        }
    }
}

/// One runtime V/f curve point read by the voltage backend.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8VctlVfPoint {
    pub index: u32,
    pub eff_uv: u32,
    pub eff_mhz: u32,
    pub src_uv: u32,
    pub base_mhz_q16: u32,
    pub off_khz: i32,
    pub off_uv: i32,
    pub _reserved: u32,
}

/// Header of a runtime V/f curve read.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8VctlVfInfo {
    pub info_hdr: u32,
    pub active_points: u32,
    pub max_idx: u32,
    pub count: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Fp8VctlVfPoint>() == 32);
    assert!(std::mem::size_of::<Fp8VctlVfInfo>() == 16);
    assert!(std::mem::size_of::<Fp8VctlLimit>() == 16);
    assert!(std::mem::size_of::<Fp8VctlProbe>() == 304);
};

/// `true` in a diagnostic `FP8_EP_ABLATE_HASH=1` build (the hot 16x32 epilogue hash is replaced
/// by an XOR sink) or an `FP8_EP_ABLATE_MODE=1..3` build (D6: hash, fold or whole epilogue
/// skipped), so the mining kernel finds no valid hit. The canary instantiations are not
/// ablated, so `selftest` still passes on such a build; callers must check this flag instead.
pub const HASH_ABLATED: bool = cfg!(fp8_ep_ablate_hash);

/// `true` in a diagnostic `FP8_DIAG_PREP_ABLATE_BUILD=1` build (R3/R4 S3 D4): with
/// `FP8_DIAG_PREP_ABLATE=mutate|fused|all` the burst graphs skip stream_prep kernels and every
/// round reuses stale A, so the build must never mine (`worker::ensure_mining_build`).
pub const PREP_ABLATE_BUILD: bool = cfg!(fp8_diag_prep_ablate);

/// R3/R4 S1: `NAME=V,...` of every generically forwarded kernel macro this build forced (see
/// `build_env::FORWARDED_MACROS`); empty in a normal build. Benchmark output prints it so A/B
/// arms cannot be mixed up.
pub const FORCED_MACROS: &str = env!("FP8_FORCED_MACROS");

/// The diagnostic subset of [`FORCED_MACROS`] (e.g. `FP8_DIAG_TS=1`, `FP8_DIAG_SKIP_B=1`).
/// Non-empty means the hot kernel's results are perturbed or invalid: `mine` refuses to start.
pub const DIAG_MACROS: &str = env!("FP8_DIAG_MACROS");

/// `Some(order)` only in an A/B build made with `FP8_KSUB1_BSTAT=0|1` (post-R2 Track 1, T1-5),
/// where `true` is the B-stationary `k_sub = 1` order of the `frag256x128_v2` hot loop. `None` in
/// a normal build, which uses the source default (B-stationary on CUDA 13.x code, A-stationary
/// on CUDA 12.x code). Results are bit-identical either way; benchmark output names a forced
/// order so A/B runs cannot be mixed up.
pub const KSUB1_BSTAT_FORCED: Option<bool> = if cfg!(fp8_ksub1_forced) {
    Some(cfg!(fp8_ksub1_bstat))
} else {
    None
};

/// R3/R4 S1 D5: dumps the last launch's per-K-tile `%clock` / mbarrier-poll trace of an
/// `FP8_DIAG_TS=1` build to `path` (CSV; see `fp8_diag_ts_dump_csv` in `gemm_sm120_fp8.cu`).
/// Fails on a build without the trace.
pub fn diag_ts_dump_csv(device: i32, path: &str) -> Result<()> {
    let c_path = std::ffi::CString::new(path)?;
    let rc = unsafe { fp8_diag_ts_dump_csv(device, c_path.as_ptr()) };
    ensure!(
        rc != -2,
        "this build has no D5 trace (rebuild with FP8_DIAG_TS=1)"
    );
    ensure!(
        rc == 0,
        "fp8_diag_ts_dump_csv('{path}') failed with code {rc}"
    );
    Ok(())
}

pub fn device_count() -> Result<i32> {
    check_kernel_library()?;
    let mut cnt = 0i32;
    let rc = unsafe { fp8_cuda_device_count(&mut cnt) };
    ensure!(rc == 0, "fp8_cuda_device_count failed with code {rc}");
    Ok(cnt)
}

pub fn get_device_info(device_idx: i32) -> Result<DeviceInfo> {
    let mut raw = Fp8DeviceInfoRaw {
        name: [0; 128],
        pci_bus_id: [0; 16],
        cc_major: 0,
        cc_minor: 0,
        sm_count: 0,
        total_vram_bytes: 0,
        l2_cache_bytes: 0,
        max_smem_per_block: 0,
    };
    let rc = unsafe { fp8_cuda_get_device_info(device_idx, &mut raw) };
    if rc != 0 {
        return Err(CudaOpError::new("fp8_cuda_get_device_info", rc, "").into());
    }
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let pci_bus_id = unsafe { CStr::from_ptr(raw.pci_bus_id.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(DeviceInfo {
        name,
        pci_bus_id,
        cc_major: raw.cc_major,
        cc_minor: raw.cc_minor,
        sm_count: raw.sm_count,
        total_vram_bytes: raw.total_vram_bytes,
        l2_cache_bytes: raw.l2_cache_bytes,
        max_smem_per_block: raw.max_smem_per_block,
    })
}

/// Runs `C = A * B^T (+ acc)` on `device_idx` using the `sm_120a` kernel.
pub fn gemm_b200_gpu(
    device_idx: i32,
    a: &[u8],
    b: &[u8],
    acc: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    cfg: Fp8GemmConfig,
) -> Result<Vec<f32>> {
    ensure!(a.len() == m * k, "a length mismatch");
    ensure!(b.len() == n * k, "b length mismatch");
    if let Some(c_in) = acc {
        ensure!(c_in.len() == m * n, "acc length mismatch");
    }
    let mut out = vec![0.0f32; m * n];
    let rc = unsafe {
        fp8_gemm_b200_host(
            device_idx,
            a.as_ptr(),
            b.as_ptr(),
            acc.map_or(std::ptr::null(), <[f32]>::as_ptr),
            out.as_mut_ptr(),
            i32::try_from(m)?,
            i32::try_from(n)?,
            i32::try_from(k)?,
            &cfg,
        )
    };
    ensure!(rc == 0, "fp8_gemm_b200_host failed with code {rc}");
    Ok(out)
}

pub fn bench_sm120(
    device_idx: i32,
    m: i32,
    n: i32,
    k: i32,
    cfg: Fp8GemmConfig,
    warmup: i32,
    iters: i32,
) -> Result<f64> {
    let mut avg_ms = 0.0f64;
    let rc = unsafe { fp8_gemm_sm120_bench(device_idx, m, n, k, &cfg, warmup, iters, &mut avg_ms) };
    ensure!(rc == 0, "fp8_gemm_sm120_bench failed with code {rc}");
    Ok(avg_ms)
}

pub fn bench_cublaslt(
    device_idx: i32,
    m: i32,
    n: i32,
    k: i32,
    fast_accum: bool,
    warmup: i32,
    iters: i32,
) -> Result<f64> {
    let mut avg_ms = 0.0f64;
    let rc = unsafe {
        fp8_gemm_cublaslt_bench(
            device_idx,
            m,
            n,
            k,
            if fast_accum { 1 } else { 0 },
            warmup,
            iters,
            &mut avg_ms,
        )
    };
    ensure!(rc == 0, "fp8_gemm_cublaslt_bench failed with code {rc}");
    Ok(avg_ms)
}

pub fn blake3_merkle_root_gpu(
    device_idx: i32,
    data: &[u8],
    chunk_len: u32,
    key: &[u8; 32],
) -> Result<[u8; 32]> {
    let mut root = [0u8; 32];
    let rc = unsafe {
        fp8_blake3_merkle_root_host(
            device_idx,
            data.as_ptr(),
            data.len(),
            chunk_len,
            key.as_ptr(),
            root.as_mut_ptr(),
        )
    };
    ensure!(rc == 0, "fp8_blake3_merkle_root_host failed with code {rc}");
    Ok(root)
}

/// R2 W4-4b: exhaustive GPU equivalence of T4 Opt #1a (PRMT downscale) and #1e (6-SHFL pack,
/// `warps` random warps) against the pre-R2 code; returns the two mismatch counts.
pub fn prep_opt1_selftest_gpu(device_idx: i32, warps: u32) -> Result<[u64; 2]> {
    let mut out = [0u64; 2];
    let rc = unsafe { fp8_prep_opt1_selftest_host(device_idx, warps, out.as_mut_ptr()) };
    ensure!(rc == 0, "fp8_prep_opt1_selftest_host failed with code {rc}");
    Ok(out)
}

/// R4-05 #1 (S3, `FP8_PREP_SWAR_QUAD`): exhaustive GPU equivalence of the 4-byte SWAR downscale
/// (each 16-bit half over every q, gs 0..=126, safe_exp 0..=15 and coin pair) and of the merged
/// E4M3x4 conversion (`samples` random f32 quads) against the pair code; two mismatch counts.
pub fn prep_swar_quad_selftest_gpu(device_idx: i32, samples: u32) -> Result<[u64; 2]> {
    let mut out = [0u64; 2];
    let rc = unsafe { fp8_prep_swar_quad_selftest_host(device_idx, samples, out.as_mut_ptr()) };
    ensure!(
        rc == 0,
        "fp8_prep_swar_quad_selftest_host failed with code {rc}"
    );
    Ok(out)
}

pub fn noise_lines_gpu(
    device_idx: i32,
    seed: &[u8; 32],
    side: u8,
    factor: u8,
    start_line: u32,
    count: u32,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; count as usize * 32];
    let rc = unsafe {
        fp8_noise_lines_host(
            device_idx,
            seed.as_ptr(),
            side,
            factor,
            start_line,
            count,
            out.as_mut_ptr(),
        )
    };
    ensure!(rc == 0, "fp8_noise_lines_host failed with code {rc}");
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactNormsGpuOut {
    pub l2: Vec<u16>,
    pub linf: Vec<u16>,
    pub alpha: Vec<u16>,
    pub beta: Vec<u16>,
}

pub fn exact_norms_gpu(
    device_idx: i32,
    codes: &[i8],
    scales: &[u16],
    rows: usize,
    k: usize,
) -> Result<ExactNormsGpuOut> {
    ensure!(codes.len() == rows * k, "codes length mismatch");
    ensure!(scales.len() == rows * (k / 8), "scales length mismatch");
    let mut l2 = vec![0u16; rows];
    let mut linf = vec![0u16; rows];
    let mut alpha = vec![0u16; rows];
    let mut beta = vec![0u16; rows];
    let rc = unsafe {
        fp8_exact_norms_host(
            device_idx,
            codes.as_ptr(),
            scales.as_ptr(),
            i32::try_from(rows)?,
            i32::try_from(k)?,
            l2.as_mut_ptr(),
            linf.as_mut_ptr(),
            alpha.as_mut_ptr(),
            beta.as_mut_ptr(),
        )
    };
    ensure!(rc == 0, "fp8_exact_norms_host failed with code {rc}");
    Ok(ExactNormsGpuOut {
        l2,
        linf,
        alpha,
        beta,
    })
}

pub fn noisy_quantize_gpu(
    device_idx: i32,
    codes: &[i8],
    scales: &[u16],
    e_fp8: &[u8],
    f_fp8: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<u8>> {
    ensure!(codes.len() == rows * k, "codes length mismatch");
    ensure!(scales.len() == rows * (k / 8), "scales length mismatch");
    ensure!(e_fp8.len() == rows * 32, "e_fp8 length mismatch");
    ensure!(f_fp8.len() == k * 32, "f_fp8 length mismatch");
    let mut out = vec![0u8; rows * k];
    let rc = unsafe {
        fp8_noisy_quantize_host(
            device_idx,
            codes.as_ptr(),
            scales.as_ptr(),
            e_fp8.as_ptr(),
            f_fp8.as_ptr(),
            i32::try_from(rows)?,
            i32::try_from(k)?,
            out.as_mut_ptr(),
        )
    };
    ensure!(rc == 0, "fp8_noisy_quantize_host failed with code {rc}");
    Ok(out)
}

/// Fills a `(rows x k)` clean int8 eco matrix on the GPU and returns it to host memory
/// for bit-exact CPU vs GPU verification.
/// Test helper: selects the eco layout of `mode` (`Eco` / `Eco2`) for [`eco_fill_host`] on `device_idx`.
pub fn eco_set_pattern_host(device_idx: i32, mode: OperandMode) -> Result<()> {
    ensure!(
        mode.is_eco(),
        "eco_set_pattern_host needs an eco mode, got {mode}"
    );
    let rc = unsafe { fp8_eco_set_pattern_host(device_idx, mode.to_u32()) };
    if rc != 0 {
        return Err(CudaOpError::new("fp8_eco_set_pattern_host", rc, "").into());
    }
    Ok(())
}

pub fn eco_fill_host(
    device_idx: i32,
    side: u32,
    rows: i32,
    k: i32,
    seed: &[u8; 32],
    round_nonce: u64,
) -> Result<Vec<i8>> {
    ensure!(
        rows > 0 && k >= 1024 && k % 32 == 0,
        "invalid eco fill shape {rows}x{k}"
    );
    let mut out = vec![0i8; (rows as usize) * (k as usize)];
    let rc = unsafe {
        fp8_eco_fill_host(
            device_idx,
            side,
            rows,
            k,
            seed.as_ptr(),
            round_nonce,
            out.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(CudaOpError::new("fp8_eco_fill_host", rc, "").into());
    }
    Ok(out)
}

/// Extracted four-plane Merkle openings from one winning hit in VRAM.
#[derive(Debug, Clone)]
pub struct ExtractedHitOpenings {
    pub a_values: ExtractedPlaneOpening,
    pub a_scales: ExtractedPlaneOpening,
    pub b_values: ExtractedPlaneOpening,
    pub b_scales: ExtractedPlaneOpening,
}

struct AbortHandleInner {
    // Cleared to `None` under write lock in `GpuPipeline::drop` before `fp8_pipeline_destroy`
    // frees the mapped abort flag, preventing any use-after-free from background threads.
    handle: RwLock<Option<*mut c_void>>,
}

unsafe impl Send for AbortHandleInner {}
unsafe impl Sync for AbortHandleInner {}

/// Thread-safe handle to signal zero-copy device-side abort on an active `GpuPipeline`
/// (interrupts a running CUDA 13.4 `WHILE` graph within <= 1 ms via host-mapped memory).
#[derive(Clone)]
pub struct PipelineAbortHandle {
    inner: Arc<AbortHandleInner>,
}

impl PipelineAbortHandle {
    /// Sets (`true`) or clears (`false`) the pipeline abort flag. Safe no-op after pipeline drop.
    pub fn set_abort(&self, abort: bool) {
        let guard = self
            .inner
            .handle
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(handle) = *guard {
            let _ = unsafe { fp8_pipeline_set_abort(handle, u32::from(abort)) };
        }
    }

    /// Requests immediate abort of the currently executing round burst.
    pub fn trigger(&self) {
        self.set_abort(true);
    }

    /// Clears a previously set abort flag.
    pub fn clear(&self) {
        self.set_abort(false);
    }
}

/// Reusable per-pipeline host scratch buffers eliminating per-burst `poll_hits` allocations
/// and per-hit zero-fill page faults in `extract_opening_inner`.
struct OpeningScratch {
    hit_scratch: Vec<Fp8HitRecord>,
    av_lbuf: Vec<u8>,
    av_sbuf: Vec<u8>,
    as_lbuf: Vec<u8>,
    as_sbuf: Vec<u8>,
    bv_lbuf: Vec<u8>,
    bv_sbuf: Vec<u8>,
    bs_lbuf: Vec<u8>,
    bs_sbuf: Vec<u8>,
}

impl OpeningScratch {
    fn new_for_cfg(cfg: &Fp8PipelineConfig) -> Self {
        let clen = (cfg.chunk_len as usize).max(1);
        let k = cfg.k as usize;
        let h = cfg.lottery_h as usize;
        let w = cfg.lottery_w as usize;
        let val_row_bytes = k;
        let scale_row_bytes = 2 * (k / 8);

        let cap_for = |rows: usize, row_bytes: usize| -> (usize, usize) {
            let leaves = (rows * row_bytes).div_ceil(clen) + 2;
            (leaves * clen, 128 * 32)
        };

        let (av_lcap, av_scap) = cap_for(h, val_row_bytes);
        let (as_lcap, as_scap) = cap_for(h, scale_row_bytes);
        let (bv_lcap, bv_scap) = cap_for(w, val_row_bytes);
        let (bs_lcap, bs_scap) = cap_for(w, scale_row_bytes);

        Self {
            hit_scratch: vec![Fp8HitRecord::default(); 64],
            av_lbuf: vec![0u8; av_lcap],
            av_sbuf: vec![0u8; av_scap],
            as_lbuf: vec![0u8; as_lcap],
            as_sbuf: vec![0u8; as_scap],
            bv_lbuf: vec![0u8; bv_lcap],
            bv_sbuf: vec![0u8; bv_scap],
            bs_lbuf: vec![0u8; bs_lcap],
            bs_sbuf: vec![0u8; bs_scap],
        }
    }
}

/// Opaque ticket identifying an in-flight double-buffered GPU burst submitted via `submit_burst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BurstTicket(pub u32);

/// Completed burst summary returned by `GpuPipeline::collect_burst`.
#[derive(Debug, Clone)]
pub struct BurstResult {
    pub rounds_executed: u32,
    pub hits: Vec<Fp8HitRecord>,
    pub overflow: u32,
    pub stop_latched: bool,
}

/// RAII wrapper around the GPU-resident dual-stream Pearl v4 synthetic pipeline.
pub struct GpuPipeline {
    handle: *mut c_void,
    cfg: Fp8PipelineConfig,
    operand_mode: OperandMode,
    eco_nonce_space: u64,
    abort_inner: Arc<AbortHandleInner>,
    scratch: OpeningScratch,
}

unsafe impl Send for GpuPipeline {}

impl GpuPipeline {
    pub fn new(cfg: Fp8PipelineConfig) -> Result<Self> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { fp8_pipeline_create(&cfg, &mut handle) };
        if rc == -2 {
            return Err(CudaOpError::new(
                "fp8_pipeline_create",
                rc,
                "static VRAM requirement exceeds this profile's vram_budget_mb (pick a smaller --m/--n/--k)",
            )
            .into());
        }
        if rc == -3 {
            return Err(CudaOpError::new(
                "fp8_pipeline_create",
                rc,
                format!(
                    "not enough free VRAM on GPU {} (need the pipeline arena plus a desktop reserve; close GPU apps, shrink the shape, or lower FP8_VRAM_RESERVE_MB)",
                    cfg.device_idx
                ),
            )
            .into());
        }
        if rc != 0 || handle.is_null() {
            return Err(CudaOpError::new("fp8_pipeline_create", rc, "").into());
        }
        let abort_inner = Arc::new(AbortHandleInner {
            handle: RwLock::new(Some(handle)),
        });
        let scratch = OpeningScratch::new_for_cfg(&cfg);
        Ok(Self {
            handle,
            cfg,
            operand_mode: OperandMode::Stock,
            eco_nonce_space: 0,
            abort_inner,
            scratch,
        })
    }

    /// Configures stock (default) or opt-in eco clean operand mode and per-GPU `nonce_space`
    /// used to bind 256-bit per-job eco seeds so distinct cards/rigs never share a ticket space.
    ///
    /// `OperandMode::Eco` is resolved for this die here ([`OperandMode::resolve_for_sm_count`]);
    /// [`Self::operand_mode`] returns the resolved layout (`Eco1` / `Eco2`).
    pub fn set_operand_mode(&mut self, mode: OperandMode, nonce_space: u64) -> Result<()> {
        let sm_count = get_device_info(self.cfg.device_idx)?.sm_count;
        let mode = mode.resolve_for_sm_count(sm_count);
        // OQ-072 (2026-12-07): eco2 at Balanced (lock 1942 + offset +900, memory 810) hung the RTX 5090 PC
        // ~80 s in (hardware watchdog reset, no Xid), like OQ-069. Fail closed on GB202 unless acknowledged.
        if mode == OperandMode::Eco2
            && sm_count >= 128
            && std::env::var("FP8_ALLOW_ECO2_GB202").as_deref() != Ok("1")
        {
            anyhow::bail!(
                "REFUSED (OQ-072): --operands eco2 hung an RTX 5090 (GB202) host on 2026-12-07; it is blocked \
                 on GB202. Use --operands eco (eco v1 on this card) or stock. Set FP8_ALLOW_ECO2_GB202=1 only \
                 if you accept the risk."
            );
        }
        let rc = unsafe { fp8_pipeline_set_operand_mode(self.handle, mode.to_u32()) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_set_operand_mode", rc, "").into());
        }
        self.operand_mode = mode;
        self.eco_nonce_space = nonce_space;
        Ok(())
    }

    pub fn operand_mode(&self) -> OperandMode {
        self.operand_mode
    }

    pub fn config(&self) -> &Fp8PipelineConfig {
        &self.cfg
    }

    pub fn vram_bytes(&self) -> usize {
        unsafe { fp8_pipeline_vram_bytes(self.handle) }
    }

    /// GPU-side elapsed milliseconds recorded for the most recent `run_rounds` call
    /// (`0.0` if unavailable or before any rounds ran).
    pub fn last_kernel_ms(&self) -> f64 {
        unsafe { fp8_pipeline_last_kernel_ms(self.handle) }
    }

    /// Returns a cloneable, thread-safe handle to trigger zero-copy abort while `run_rounds` is executing.
    pub fn abort_handle(&self) -> PipelineAbortHandle {
        PipelineAbortHandle {
            inner: Arc::clone(&self.abort_inner),
        }
    }

    /// Sets or clears the host-mapped abort flag directly.
    pub fn set_abort(&self, abort: bool) -> Result<()> {
        let rc = unsafe { fp8_pipeline_set_abort(self.handle, u32::from(abort)) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_set_abort", rc, "").into());
        }
        Ok(())
    }

    /// Returns L2 persistence diagnostics configured for this pipeline.
    pub fn l2_info(&self) -> Result<Fp8L2PersistenceInfo> {
        let mut info = Fp8L2PersistenceInfo::default();
        let rc = unsafe { fp8_pipeline_get_l2_info(self.handle, &mut info) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_get_l2_info", rc, "").into());
        }
        Ok(info)
    }

    /// Returns whether the CUDA 13.4 conditional `WHILE` graph path is enabled for this pipeline.
    pub fn while_graph_enabled(&self) -> bool {
        unsafe { fp8_pipeline_while_graph_enabled(self.handle) != 0 }
    }

    /// Returns whether the embedded CUDA 13.4 `frag256x128_v2` Driver-API sidecar cubin is active.
    pub fn cu13_sidecar_active(&self) -> bool {
        unsafe { fp8_pipeline_cu13_sidecar_active(self.handle) != 0 }
    }

    /// Runs Layer A (All-SM Hot-Die Golden Mirror on the static 256x128x1024 canary slab)
    /// across `sm_count * 2` CTAs with co-resident `fused_ef_orthog` stress (`65,536` regs/SM).
    pub fn run_canary_layer_a(
        &mut self,
        expected_digest_xor: &[u32; 8],
        iters: u32,
    ) -> Result<Fp8CanaryLayerAReport> {
        let mut rep = Fp8CanaryLayerAReport::default();
        let rc = unsafe {
            fp8_pipeline_run_canary_layer_a(
                self.handle,
                expected_digest_xor.as_ptr(),
                iters,
                &mut rep,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_run_canary_layer_a", rc, "").into());
        }
        Ok(rep)
    }

    /// Runs Layer B (Zero-Rebuild Live-Arena DMR): swaps only `d_job->bound_le`, executes two
    /// identical overlapped 2-round bursts at `canary_nonce` with full-tile digest XOR, collects
    /// up to `max_hits` records for async CPU verification, and immediately restores `bound_le`.
    pub fn run_canary_layer_b(
        &mut self,
        canary_nonce: u64,
        easy_bound_le: &[u32; 8],
        max_hits: usize,
    ) -> Result<(Fp8CanaryLayerBReport, Vec<Fp8HitRecord>)> {
        let mut rep = Fp8CanaryLayerBReport::default();
        let mut hits = vec![Fp8HitRecord::default(); max_hits];
        let rc = unsafe {
            fp8_pipeline_run_canary_layer_b(
                self.handle,
                canary_nonce,
                easy_bound_le.as_ptr(),
                if max_hits > 0 {
                    hits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                u32::try_from(max_hits)?,
                &mut rep,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_run_canary_layer_b", rc, "").into());
        }
        let n = (rep.hits_copied as usize).min(max_hits);
        hits.truncate(n);
        Ok((rep, hits))
    }

    pub fn update_job(&mut self, job: &Fp8JobDesc) -> Result<()> {
        let rc = unsafe { fp8_pipeline_update_job(self.handle, job) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_update_job", rc, "").into());
        }
        Ok(())
    }

    pub fn update_job_from_headers(
        &mut self,
        job_seq: u32,
        proposed_header: &IncompleteBlockHeader,
        ancestor_header: &BlockHeader,
        b_seed: u64,
        nbits: u32,
        force_rebuild_b: bool,
    ) -> Result<()> {
        let hash_id = HashId::from_chunk_len(self.cfg.chunk_len as usize)
            .ok_or_else(|| anyhow::anyhow!("unsupported chunk_len {}", self.cfg.chunk_len))?;
        let ka = key_a(proposed_header);
        let kb = key_b(ancestor_header);
        if self.operand_mode.is_eco() {
            let seed_a = derive_eco_seed_a(&ka, &kb, b_seed, self.eco_nonce_space);
            let seed_b = derive_eco_seed_b(&kb, b_seed, self.eco_nonce_space);
            let rc = unsafe {
                fp8_pipeline_set_eco_seeds(self.handle, seed_a.as_ptr(), seed_b.as_ptr())
            };
            if rc != 0 {
                return Err(CudaOpError::new("fp8_pipeline_set_eco_seeds", rc, "").into());
            }
        }
        let job = Fp8JobDesc {
            b_seed,
            job_seq,
            force_rebuild_b: i32::from(force_rebuild_b),
            bound_le: compute_difficulty_bound_le(
                nbits,
                self.cfg.lottery_h as u32,
                self.cfg.lottery_w as u32,
                self.cfg.k as u32,
            ),
            key_a: ka,
            key_b: kb,
            p_a: encode_p_a_dense(self.cfg.m as u32, self.cfg.lottery_h as u32, hash_id),
            p_b: encode_p_b_dense(
                self.cfg.k as u32,
                self.cfg.n as u32,
                self.cfg.lottery_w as u32,
                hash_id,
                Device::B200,
            ),
            _pad: 0,
        };
        self.update_job(&job)
    }

    pub fn clear_hits(&mut self) -> Result<()> {
        let rc = unsafe { fp8_pipeline_clear_hits(self.handle) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_clear_hits", rc, "").into());
        }
        Ok(())
    }

    pub fn run_rounds(
        &mut self,
        start_nonce: u64,
        num_rounds: u32,
        stop_on_hit: bool,
    ) -> Result<u32> {
        let mut executed = 0u32;
        let rc = unsafe {
            fp8_pipeline_run_rounds(
                self.handle,
                start_nonce,
                num_rounds,
                i32::from(stop_on_hit),
                &mut executed,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_run_rounds", rc, "").into());
        }
        Ok(executed)
    }

    /// Submits an asynchronous double-buffered burst (`1..=64` rounds, up to 2 in flight)
    /// without blocking on GPU completion. Call `collect_burst` / `collect_burst_into` to wait
    /// for readback and reclaim the burst slot.
    pub fn submit_burst(
        &mut self,
        start_nonce: u64,
        num_rounds: u32,
        stop_on_hit: bool,
    ) -> Result<BurstTicket> {
        let mut ticket = 0u32;
        let rc = unsafe {
            fp8_pipeline_submit_burst(
                self.handle,
                start_nonce,
                num_rounds,
                i32::from(stop_on_hit),
                &mut ticket,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_submit_burst", rc, "").into());
        }
        Ok(BurstTicket(ticket))
    }

    /// Synchronizes only the specified burst's async readback, borrowing `self.scratch.hit_scratch`
    /// with zero heap allocation. Returns `(hits_slice, overflow, rounds_executed, stop_latched)`.
    pub fn collect_burst_into<'a>(
        &'a mut self,
        ticket: BurstTicket,
        max_hits: usize,
    ) -> Result<(&'a [Fp8HitRecord], u32, u32, bool)> {
        if self.scratch.hit_scratch.len() < max_hits {
            self.scratch
                .hit_scratch
                .resize(max_hits, Fp8HitRecord::default());
        }
        let mut count = 0u32;
        let mut overflow = 0u32;
        let mut rounds_executed = 0u32;
        let mut stop_latched = 0u32;
        let rc = unsafe {
            fp8_pipeline_collect_burst(
                self.handle,
                ticket.0,
                self.scratch.hit_scratch.as_mut_ptr(),
                u32::try_from(max_hits)?,
                &mut count,
                &mut overflow,
                &mut rounds_executed,
                &mut stop_latched,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_collect_burst", rc, "").into());
        }
        let n = (count as usize).min(max_hits);
        Ok((
            &self.scratch.hit_scratch[..n],
            overflow,
            rounds_executed,
            stop_latched != 0,
        ))
    }

    /// Synchronizes the specified burst and returns an owned `BurstResult`.
    pub fn collect_burst(&mut self, ticket: BurstTicket, max_hits: usize) -> Result<BurstResult> {
        let (slice, overflow, rounds_executed, stop_latched) =
            self.collect_burst_into(ticket, max_hits)?;
        let hits = if slice.is_empty() {
            Vec::new()
        } else {
            slice.to_vec()
        };
        Ok(BurstResult {
            rounds_executed,
            hits,
            overflow,
            stop_latched,
        })
    }

    /// Synchronizes all compute/prep/copy streams and resets in-flight burst state.
    pub fn drain(&mut self) -> Result<()> {
        let rc = unsafe { fp8_pipeline_drain(self.handle) };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_drain", rc, "").into());
        }
        Ok(())
    }

    /// Polls hits into the pipeline's pre-allocated `hit_scratch` buffer and returns a slice
    /// borrowing it (zero heap allocation on both empty and non-empty bursts).
    pub fn poll_hits_into<'a>(&'a mut self, max_hits: usize) -> Result<(&'a [Fp8HitRecord], u32)> {
        if self.scratch.hit_scratch.len() < max_hits {
            self.scratch
                .hit_scratch
                .resize(max_hits, Fp8HitRecord::default());
        }
        let mut count = 0u32;
        let mut overflow = 0u32;
        let rc = unsafe {
            fp8_pipeline_poll_hits(
                self.handle,
                self.scratch.hit_scratch.as_mut_ptr(),
                u32::try_from(max_hits)?,
                &mut count,
                &mut overflow,
            )
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_poll_hits", rc, "").into());
        }
        let n = (count as usize).min(max_hits);
        Ok((&self.scratch.hit_scratch[..n], overflow))
    }

    pub fn poll_hits(&mut self, max_hits: usize) -> Result<(Vec<Fp8HitRecord>, u32)> {
        let (slice, overflow) = self.poll_hits_into(max_hits)?;
        if slice.is_empty() {
            return Ok((Vec::new(), overflow));
        }
        Ok((slice.to_vec(), overflow))
    }

    fn extract_opening_inner(
        &mut self,
        slot: u32,
        round_nonce: Option<u64>,
        tile_a: u32,
        tile_b: u32,
    ) -> Result<ExtractedHitOpenings> {
        let clen = self.cfg.chunk_len as usize;
        let h = self.cfg.lottery_h as usize;
        let w = self.cfg.lottery_w as usize;

        let mk_out = |lbuf: &mut Vec<u8>, sbuf: &mut Vec<u8>| Fp8PlaneOpeningOut {
            first_leaf: 0,
            num_leaves: 0,
            total_leaves: 0,
            num_siblings: 0,
            root: [0u8; 32],
            leaf_bytes_out: lbuf.as_mut_ptr(),
            leaf_bytes_cap: lbuf.len(),
            siblings_out: sbuf.as_mut_ptr(),
            siblings_cap: sbuf.len(),
        };

        let scratch = &mut self.scratch;
        let mut av_out = mk_out(&mut scratch.av_lbuf, &mut scratch.av_sbuf);
        let mut as_out = mk_out(&mut scratch.as_lbuf, &mut scratch.as_sbuf);
        let mut bv_out = mk_out(&mut scratch.bv_lbuf, &mut scratch.bv_sbuf);
        let mut bs_out = mk_out(&mut scratch.bs_lbuf, &mut scratch.bs_sbuf);

        let rc = unsafe {
            match round_nonce {
                Some(nonce) => fp8_pipeline_extract_opening_for_nonce(
                    self.handle,
                    slot,
                    nonce,
                    tile_a,
                    tile_b,
                    &mut av_out,
                    &mut as_out,
                    &mut bv_out,
                    &mut bs_out,
                ),
                None => fp8_pipeline_extract_opening(
                    self.handle,
                    slot,
                    tile_a,
                    tile_b,
                    &mut av_out,
                    &mut as_out,
                    &mut bv_out,
                    &mut bs_out,
                ),
            }
        };
        if rc != 0 {
            return Err(CudaOpError::new("fp8_pipeline_extract_opening", rc, "").into());
        }

        let decode = |out: &Fp8PlaneOpeningOut,
                      lbuf: &[u8],
                      sbuf: &[u8],
                      row_start: usize,
                      row_count: usize| {
            ExtractedPlaneOpening::from_flat_slices(
                row_start,
                row_count,
                out.first_leaf as usize,
                out.num_leaves as usize,
                clen,
                out.total_leaves as usize,
                out.root,
                lbuf,
                out.num_siblings as usize,
                sbuf,
            )
        };

        Ok(ExtractedHitOpenings {
            a_values: decode(
                &av_out,
                &scratch.av_lbuf,
                &scratch.av_sbuf,
                tile_a as usize,
                h,
            ),
            a_scales: decode(
                &as_out,
                &scratch.as_lbuf,
                &scratch.as_sbuf,
                tile_a as usize,
                h,
            ),
            b_values: decode(
                &bv_out,
                &scratch.bv_lbuf,
                &scratch.bv_sbuf,
                tile_b as usize,
                w,
            ),
            b_scales: decode(
                &bs_out,
                &scratch.bs_lbuf,
                &scratch.bs_sbuf,
                tile_b as usize,
                w,
            ),
        })
    }

    pub fn extract_opening(
        &mut self,
        slot: u32,
        tile_a: u32,
        tile_b: u32,
    ) -> Result<ExtractedHitOpenings> {
        self.extract_opening_inner(slot, None, tile_a, tile_b)
    }

    /// Slot-overwrite-safe opening extraction for `hit`: verifies `slot_state[slot].round_nonce`
    /// and deterministically reconstructs row 0's 128 mutated bytes + left Merkle spine if
    /// another round reused `slot` (e.g. when `stop_on_hit == false`).
    pub fn extract_opening_for_hit(&mut self, hit: &Fp8HitRecord) -> Result<ExtractedHitOpenings> {
        self.extract_opening_inner(hit.slot, Some(hit.round_nonce), hit.tile_a, hit.tile_b)
    }
}

impl Drop for GpuPipeline {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            {
                let mut guard = self
                    .abort_inner
                    .handle
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = None;
            }
            unsafe { fp8_pipeline_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

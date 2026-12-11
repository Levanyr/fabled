/*
 * fabled_kernels.h - C ABI of the Fabled kernel library (libfabled_kernels.a).
 *
 * The kernel library is distributed as a prebuilt static archive (cubin-only sm_120f device
 * code, no PTX, stripped). The Rust crate `fp8-cuda-sys` declares the same functions in
 * `src/lib.rs`; this header is the C view of that ABI for anyone linking the archive directly.
 *
 * ABI rules:
 *  - FABLED_KERNELS_ABI_VERSION changes whenever a declaration or struct layout below changes.
 *    The Rust build refuses an archive whose manifest names another version, and the miner
 *    checks fp8_abi_version() at runtime.
 *  - Every function returns 0 on success unless documented otherwise. Negative codes are
 *    library errors (-1 bad arguments, -2 VRAM budget, -3 VRAM preflight); positive codes are
 *    CUDA runtime error codes.
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0 (this header only; the archive has its own licence)
 */
#ifndef FABLED_KERNELS_H
#define FABLED_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FABLED_KERNELS_ABI_VERSION 1

/* ---- Library identity ---------------------------------------------------------------------- */

/* Returns FABLED_KERNELS_ABI_VERSION of the archive. */
uint32_t fp8_abi_version(void);
/* Returns a static NUL-terminated build description (version, toolkit, targets, build kind). */
const char* fp8_build_info(void);

/* ---- Structures (sizes are part of the ABI) ------------------------------------------------ */

typedef enum Fp8GemmMode {
    FP8_GEMM_MXF8F6F4 = 0,
    FP8_GEMM_PLAIN_F8 = 1,
} Fp8GemmMode;

typedef struct Fp8DeviceInfo { /* 184 bytes */
    char name[128];
    char pci_bus_id[16];
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;
    size_t total_vram_bytes;
    size_t l2_cache_bytes;
    size_t max_smem_per_block;
} Fp8DeviceInfo;

typedef struct Fp8GemmConfig { /* 20 bytes */
    int32_t mode;
    int32_t swizzle_group;
    int32_t blocks_per_sm;
    int32_t block_k;
    int32_t stages;
} Fp8GemmConfig;

typedef struct Fp8PipelineConfig { /* 56 bytes */
    int32_t device_idx;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t lottery_h;
    int32_t lottery_w;
    int32_t chunk_len;
    Fp8GemmConfig gemm_cfg;
    size_t vram_budget_bytes;
} Fp8PipelineConfig;

typedef struct Fp8JobDesc { /* 144 bytes */
    uint64_t b_seed;
    uint32_t job_seq;
    int32_t force_rebuild_b;
    uint32_t bound_le[8];
    uint8_t key_a[32];
    uint8_t key_b[32];
    uint8_t p_a[9];
    uint8_t p_b[19];
    uint32_t _pad;
} Fp8JobDesc;

typedef struct Fp8HitRecord { /* 184 bytes */
    uint64_t round_nonce;
    uint32_t slot;
    uint32_t tile_a;
    uint32_t tile_b;
    uint32_t job_seq;
    uint8_t jackpot_msg[64];
    uint8_t jackpot_digest[32];
    uint8_t hash_a[32];
    uint8_t hash_b[32];
} Fp8HitRecord;

typedef struct Fp8PlaneOpeningOut { /* 80 bytes */
    uint32_t first_leaf;
    uint32_t num_leaves;
    uint32_t total_leaves;
    uint32_t num_siblings;
    uint8_t root[32];
    uint8_t* leaf_bytes_out;
    size_t leaf_bytes_cap;
    uint8_t* siblings_out;
    size_t siblings_cap;
} Fp8PlaneOpeningOut;

typedef struct Fp8L2PersistenceInfo { /* 56 bytes */
    size_t l2_cache_bytes;
    size_t persist_max_bytes;
    size_t window_max_bytes;
    size_t ab_span_bytes;
    size_t window_bytes;
    size_t persist_bytes;
    float hit_ratio;
    uint8_t active;
    uint8_t covers_a_and_b;
    uint8_t _pad[2];
} Fp8L2PersistenceInfo;

typedef struct Fp8CanaryLayerAReport { /* 128 bytes */
    uint32_t sm_count;
    uint32_t sms_tested;
    uint32_t sm_fault_count;
    uint32_t first_fault_smid;
    uint32_t first_fault_word;
    uint32_t first_fault_got;
    uint32_t first_fault_expected;
    uint32_t iters_run;
    uint32_t sm_tested_mask[8];
    uint32_t sm_fault_mask[8];
    uint32_t digest_xor[8];
} Fp8CanaryLayerAReport;

typedef struct Fp8CanaryLayerBReport { /* 128 bytes */
    uint32_t rounds_burst1;
    uint32_t rounds_burst2;
    uint32_t hits_burst1;
    uint32_t hits_burst2;
    uint32_t burst1_digest_xor[8];
    uint32_t burst2_digest_xor[8];
    uint32_t sm_tested_mask[8];
    uint32_t sms_tested;
    uint32_t dmr_match;
    uint32_t hits_copied;
    uint32_t used_full_digest_xor;
} Fp8CanaryLayerBReport;

typedef struct Fp8PipelineHandle Fp8PipelineHandle;

/* ---- Devices and standalone GEMM ----------------------------------------------------------- */

int32_t fp8_cuda_device_count(int32_t* count_out);
int32_t fp8_cuda_get_device_info(int32_t device_idx, Fp8DeviceInfo* info_out);
int32_t fp8_gemm_b200_host(int32_t device_idx, const uint8_t* a_host, const uint8_t* b_host,
                           const float* acc_host_or_null, float* c_host_out, int32_t m, int32_t n,
                           int32_t k, const Fp8GemmConfig* cfg);
int32_t fp8_gemm_sm120_bench(int32_t device_idx, int32_t m, int32_t n, int32_t k,
                             const Fp8GemmConfig* cfg, int32_t warmup_iters, int32_t timed_iters,
                             double* avg_ms_out);
int32_t fp8_gemm_cublaslt_bench(int32_t device_idx, int32_t m, int32_t n, int32_t k,
                                int32_t fast_accum, int32_t warmup_iters, int32_t timed_iters,
                                double* avg_ms_out);

/* ---- GPU-resident mining pipeline ---------------------------------------------------------- */

int32_t fp8_pipeline_create(const Fp8PipelineConfig* cfg, Fp8PipelineHandle** handle_out);
void fp8_pipeline_destroy(Fp8PipelineHandle* handle);
size_t fp8_pipeline_vram_bytes(const Fp8PipelineHandle* handle);
double fp8_pipeline_last_kernel_ms(const Fp8PipelineHandle* handle);
/* Operand mode: 0 = stock, 1 = eco v1, 2 = eco v2 (see OperandMode in fp8-cuda-sys). */
int32_t fp8_pipeline_set_operand_mode(Fp8PipelineHandle* handle, uint32_t operand_mode);
int32_t fp8_pipeline_set_eco_seeds(Fp8PipelineHandle* handle, const uint8_t* seed_a_32b,
                                   const uint8_t* seed_b_32b);
int32_t fp8_pipeline_update_job(Fp8PipelineHandle* handle, const Fp8JobDesc* job);
int32_t fp8_pipeline_run_rounds(Fp8PipelineHandle* handle, uint64_t start_nonce,
                                uint32_t num_rounds, int32_t stop_on_hit,
                                uint32_t* rounds_executed_out);
int32_t fp8_pipeline_poll_hits(Fp8PipelineHandle* handle, Fp8HitRecord* hits_out, uint32_t cap,
                               uint32_t* count_out, uint32_t* overflow_out);
int32_t fp8_pipeline_clear_hits(Fp8PipelineHandle* handle);
int32_t fp8_pipeline_extract_opening(Fp8PipelineHandle* handle, uint32_t slot, uint32_t tile_a,
                                     uint32_t tile_b, Fp8PlaneOpeningOut* a_val_out,
                                     Fp8PlaneOpeningOut* a_scale_out,
                                     Fp8PlaneOpeningOut* b_val_out,
                                     Fp8PlaneOpeningOut* b_scale_out);
int32_t fp8_pipeline_extract_opening_for_nonce(Fp8PipelineHandle* handle, uint32_t slot,
                                               uint64_t round_nonce, uint32_t tile_a,
                                               uint32_t tile_b, Fp8PlaneOpeningOut* a_val_out,
                                               Fp8PlaneOpeningOut* a_scale_out,
                                               Fp8PlaneOpeningOut* b_val_out,
                                               Fp8PlaneOpeningOut* b_scale_out);
int32_t fp8_pipeline_set_abort(Fp8PipelineHandle* handle, uint32_t abort);
int32_t fp8_pipeline_submit_burst(Fp8PipelineHandle* handle, uint64_t start_nonce,
                                  uint32_t num_rounds, int32_t stop_on_hit, uint32_t* ticket_out);
int32_t fp8_pipeline_collect_burst(Fp8PipelineHandle* handle, uint32_t ticket,
                                   Fp8HitRecord* hits_out, uint32_t cap, uint32_t* count_out,
                                   uint32_t* overflow_out, uint32_t* rounds_executed_out,
                                   uint32_t* stop_latched_out);
int32_t fp8_pipeline_drain(Fp8PipelineHandle* handle);
int32_t fp8_pipeline_get_l2_info(const Fp8PipelineHandle* handle, Fp8L2PersistenceInfo* info_out);
int32_t fp8_pipeline_while_graph_enabled(const Fp8PipelineHandle* handle);
int32_t fp8_pipeline_cu13_sidecar_active(const Fp8PipelineHandle* handle);
int32_t fp8_pipeline_run_canary_layer_a(Fp8PipelineHandle* handle,
                                        const uint32_t* expected_digest_xor_8, uint32_t iters,
                                        Fp8CanaryLayerAReport* report_out);
int32_t fp8_pipeline_run_canary_layer_b(Fp8PipelineHandle* handle, uint64_t canary_nonce,
                                        const uint32_t* easy_bound_le_8, Fp8HitRecord* hits_out,
                                        uint32_t max_hits, Fp8CanaryLayerBReport* report_out);

/* ---- Component parity hooks (tests and selftest) ------------------------------------------- */

int32_t fp8_blake3_merkle_root_host(int32_t device_idx, const uint8_t* data, size_t raw_len,
                                    uint32_t chunk_len, const uint8_t* key_32b,
                                    uint8_t* root_out_32b);
int32_t fp8_noise_lines_host(int32_t device_idx, const uint8_t* seed_32b, uint8_t side,
                             uint8_t factor, uint32_t start_line, uint32_t count,
                             uint8_t* out_fp8);
int32_t fp8_exact_norms_host(int32_t device_idx, const int8_t* codes, const uint16_t* scales,
                             int32_t rows, int32_t k, uint16_t* l2_out, uint16_t* linf_out,
                             uint16_t* alpha_out, uint16_t* beta_out);
int32_t fp8_noisy_quantize_host(int32_t device_idx, const int8_t* codes, const uint16_t* scales,
                                const uint8_t* e_fp8, const uint8_t* f_fp8, int32_t rows,
                                int32_t k, uint8_t* out_fp8);
int32_t fp8_prep_opt1_selftest_host(int32_t device_idx, uint32_t warps, uint64_t* mismatches_out_2);
int32_t fp8_prep_swar_quad_selftest_host(int32_t device_idx, uint32_t samples,
                                         uint64_t* mismatches_out_2);
int64_t fp8_frag_layout_selftest_host(int32_t rows, int32_t k);
int32_t fp8_eco_fill_host(int32_t device_idx, uint32_t side, int32_t rows, int32_t k,
                          const uint8_t* seed_32b, uint64_t round_nonce, int8_t* out_host);
int32_t fp8_eco_set_pattern_host(int32_t device_idx, uint32_t operand_mode);
int32_t fp8_diag_ts_dump_csv(int32_t device, const char* path);

/* ---- Experimental core-voltage control (Linux, root, allowlisted drivers only) -------------- */
/*
 * Opaque per-GPU handle. All functions write a NUL-terminated message to `err` on failure
 * (err may be NULL when err_len is 0) and return 0 on success, non-zero on failure.
 * `fp8_vctl_open` performs no writes. Writes happen only through `fp8_vctl_set_limit_offset`
 * and `fp8_vctl_set_curve_shift`; each returns the value read back after the write.
 * Policy (ranges, driver allowlist, journals, apply/restore order) is the caller's job.
 */

typedef struct Fp8Vctl Fp8Vctl;

#define FP8_VCTL_LIMIT_FLOOR 0u /* rail floor limit */
#define FP8_VCTL_LIMIT_CAP 1u   /* rail cap limit */

typedef struct Fp8VctlLimit { /* 16 bytes */
    uint32_t vfe_idx;
    uint32_t eff_uv;
    int32_t off_uv;
    uint32_t _reserved;
} Fp8VctlLimit;

typedef struct Fp8VctlProbe { /* 304 bytes */
    char gpu_name[128];
    char driver_version[128];
    uint64_t ctrl_table_size;
    int32_t curve_shift_uv;
    uint32_t meas_volt_uv; /* 0 = unavailable */
    Fp8VctlLimit floor;
    Fp8VctlLimit cap;
} Fp8VctlProbe;

#define FP8_VCTL_VF_GPC_POINTS 127u

typedef struct Fp8VctlVfPoint { /* 32 bytes, one runtime V/F curve point */
    uint32_t index;
    uint32_t eff_uv;
    uint32_t eff_mhz;
    uint32_t src_uv;
    uint32_t base_mhz_q16;
    int32_t off_khz;
    int32_t off_uv;
    uint32_t _reserved;
} Fp8VctlVfPoint;

typedef struct Fp8VctlVfInfo { /* 16 bytes */
    uint32_t info_hdr;
    uint32_t active_points;
    uint32_t max_idx;
    uint32_t count; /* points written (FP8_VCTL_VF_GPC_POINTS) */
} Fp8VctlVfInfo;

int32_t fp8_vctl_open(const char* canonical_pci_bus_id, uint32_t pci_bus, Fp8Vctl** out,
                      char* err, size_t err_len);
void fp8_vctl_close(Fp8Vctl* h);
int32_t fp8_vctl_probe(Fp8Vctl* h, Fp8VctlProbe* out, char* err, size_t err_len);
int32_t fp8_vctl_read_meas_volt_uv(Fp8Vctl* h, uint32_t* uv_out); /* 0 = ok */
int32_t fp8_vctl_set_limit_offset(Fp8Vctl* h, uint32_t which, int32_t new_off_uv,
                                  Fp8VctlLimit* readback, char* err, size_t err_len);
/* Reads the runtime V/F curve (zero writes); pts must hold FP8_VCTL_VF_GPC_POINTS entries. */
int32_t fp8_vctl_read_vf_status(Fp8Vctl* h, Fp8VctlVfPoint* pts, uint32_t cap,
                                Fp8VctlVfInfo* info_out, char* err, size_t err_len);
int32_t fp8_vctl_read_temp_c(Fp8Vctl* h, uint32_t* out); /* 0 = ok */
/* Checks the V/F table parser on synthetic tables (no driver access); 0 = all cases pass. */
int32_t fp8_vctl_parse_selftest(void);
int32_t fp8_vctl_set_curve_shift(Fp8Vctl* h, int32_t new_shift_uv, int32_t* readback_uv,
                                 char* err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* FABLED_KERNELS_H */

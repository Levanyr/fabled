# Pearl Protocol v4 (Certificate v4 / PIP-3 FP8) Ground-Truth Specification

**Pinned Upstream Source:** `pearl-research-labs/pearl`, branch `fp8-scheme`, commit `1406165c` (`third_party/pearl`, Pearl v1.6.2 final FP8 verifier).  
**Primary Reference Files:**
- `third_party/pearl/zk-pow/src/v4/api/`: `public_params.rs`, `utils.rs`, `layout.rs`, `prequant.rs`, `noise.rs`, `quantization.rs`, `transcript.rs`, `jackpot_policy.rs`, `verify.rs`, `proof_utils.rs`, `dtype.rs`
- `third_party/pearl/zk-pow/src/v4/circuit/unpredictability.rs`
- `third_party/pearl/pearl-blake3/src/`: `hasher.rs`, `merkle.rs`
- `third_party/pearl/miner/pearl-gemm/src/pearl_gemm/protocol_constants.py`

> **Toolchain Note:** `pearld` is Go-based and Go is not installed on this workstation yet; setting up `pearld` and `pearl-gateway` is deferred to Phase 4 (`fp8-net-gateway`).

---

## 1. Operand Bounds, Matrix Geometry & Witness Limits

- **Matrix Dimensions (`A * B^T`):**
  - `A` has `m` rows (`1 <= m <= 2^24`), each of length `k` (`int8` values + per-block BF16 scales).
  - `B` has `n` rows (`1 <= n <= 2^24`), stored transposed as `(n x k)` row-major so cell `(i, j)` of `C = A * B^T` is the dot product of row `i` of `A` and row `j` of `B`.
  - Common contraction dimension `k`: `MIN_K = 1024 <= k <= MAX_K = 65536` (`2^16`), and `32 | k` (`k % 32 == 0`).
  - Noise rank `r`: fixed at `r == 32`.
- **Prequantization Format (`Quant::Fp8E4M3Prequant = 0`):**
  - `BLOCK_SIZE = 8`: every 8 consecutive `int8` values share 1 BF16 (`u16` LE) scale.
  - Per-row byte widths:
    - `value_row_bytes = k`
    - `scale_row_bytes = 2 * (k / 8)`
- **Lottery Tile Layout (`h x w`):**
  - `h >= MIN_TILE_ROWS = 4`, `w >= MIN_TILE_COLS = 16`, `h * w <= MAX_TILE_ELEMS = 2048`, `MAX_TILE_ROWS = 128`.
  - `JACKPOT_ENTRIES = 16` equal-sized contiguous row-major subtiles (`(h * w) % 16 == 0`).
  - `subtile_elems = (h * w) / 16` must be in `MIN_SUBTILE_ELEMS = 16 ..= MAX_SUBTILE_ELEMS = 256` (so `256 <= h * w <= 2048`).
  - Default dense lottery tile: `h = 4`, `w = 128` (`512` elements, `32` elements per lane).
  - Tile bases `(tA, tB)` must satisfy `tA % h == 0`, `tB % w == 0`, `tA + h <= m`, `tB + w <= b_row_bound` (`n` for dense, `n / e` for MoE).
- **Ancestry Window & Witness Cap:**
  - `STATE_WINDOW_DEPTH = 4`: proof-carried ancestor header `sigma_d` (`108` bytes) must be one of `sigma_1..sigma_4` preceding `proposed_header` (`sigma_hat`, `76` bytes), verified via SHA256d link walk (`prev_block`).
  - `MAX_BLAKE3_WITNESS_BYTES = 2^22` (`4,194,304` bytes) across all compiled BLAKE3 witness blocks.

---

## 2. Wire Formats (`JobParams` & `PublicParams`)

- **Enums:**
  - `HashId`: `0 = Blake3Chunk128`, `1 = Blake3Chunk256`, `2 = Blake3Chunk512`, `3 = Blake3Chunk1024`.
  - `Quant`: `0 = Fp8E4M3Prequant`.
  - `Device`: `0 = H100`, `1 = B200` (`sm_120` commits `Device::B200 = 1`).
- **Part Encodings (all multi-byte integers little-endian):**
  - `pB` (19 bytes): `k(u32) || r(u16) || Quant(u8) || Device(u8) || n(u32) || hash_idB(u8) || w(u32) || e(u16)` (`e = 0` for dense, `1 <= e <= 1024` for MoE).
  - `pA`: dense 9 bytes `m(u32) || hash_idA(u8) || h(u32)`; MoE 11 bytes appends `hash_idR(u8) || hash_idO(u8)`.
- **Dense `PublicParams` (`WIRE_SIZE = 240` bytes):**
  - `sigma_d(108) || pB(19) || HB(32) || pA(9) || HA(32) || tA(4) || tB(4) || J(32)`
  - MoE appends `w(2) || O_{w-1}(4) || O_w(4) || O_{e-1}(4) || HR(32) || HO(32) || I_A(4 * h)`.

---

## 3. Keyed BLAKE3 Merkle Commitments & Transcript

- **Header Keys:**
  - Role prefix: `"pearl/v4/FP8/"`.
  - `subkey(label, opt_key) = blake3_digest(label, opt_key)`.
  - `hash_labelled(msg, label, opt_key) = blake3_digest(msg, Some(subkey(label, opt_key)))`.
  - `keyA = hash_labelled(proposed_header_76B, "pearl/v4/FP8/key-A", None)`
  - `keyB = hash_labelled(ancestor_header_108B, "pearl/v4/FP8/key-B", None)`
- **Operand Plane Trees (`pearl-blake3`):**
  - Values strip (`m*k` or `n*k` raw `i8 as u8` bytes) and scales strip (`2 * rows * k/8` bytes) are each padded? Note: `MerkleTree::with_chunk_len(padded_data, key, hash_id.chunk_len())` with zero-padding to `hash_id.padded_len(raw_len)` (multiples of `128 / 256 / 512 / 1024`).
  - Leaf CV: keyed BLAKE3 chunk CV at `chunk_index * 1024` input offset (`chunk_cv`), except a single-leaf tree uses ROOT-finalized keyed hash (`hasher.hash(data)`).
  - Internal nodes: binary tree combining pairs via `merge_subtrees_non_root` (`parent_cv`), with odd trailing node promoted unchanged, and final 2-to-1 root finalized via `merge_subtrees_root` (`root_cv`).
  - Aggregate operand commitment (`operand_digest_fp10`):
    - `HA = blake3_keyed(keyA, int8_root_A || scales_root_A)`
    - `HB = blake3_keyed(keyB, int8_root_B || scales_root_B)`
- **Noise Seed Chain & Jackpot Ticket:**
  - Dense:
    - `noise_seedB = hash_labelled(HB || keyB || pB, "pearl/v4/FP8/seed-B", None)`
    - `noise_seedA = hash_labelled(HA || noise_seedB || keyA || pA, "pearl/v4/FP8/seed-A", None)`
  - MoE inserts `HR || HO` right after `HA` in `noise_seedA`.
  - `jackpot_key = subkey("pearl/v4/FP8/jackpot", Some(&noise_seedA))`
  - `J = blake3_keyed(jackpot_key, msg_64B)` (`compute_jackpot_ticket`).

---

## 4. Low-Rank Noise Factors, Exact Norms & Quantization

- **Constants (`Device::B200`):**
  - `DELTA = 2^(-1) = 0.5` (`lg2_delta = -1`, `fp8_window_bits = 25`).
  - `NOISE_TARGET_NORM = 256.0`, `INT_SQRT_PREC = 32`.
  - `MAX_E4M3 = 448.0`, `NORM_FLOOR = 2^-32` (`0x2f80` BF16), `L2_ROUNDED_BITS = 2`.
  - Strip rewrite constants (B200): `STRIP_G = 0.08`, `STRIP_G_SMALL_RMS = 0.1`, `STRIP_SMALL_RMS = 8.0`, `DOWNSCALE_MIN_SCALED_RMS = 4.0`, `DOWNSCALING_OFFSET = 9`, `DOWNSCALE_COIN_BLOCK = 4`, `DOWNSCALE_COIN_SHIFT = 8`, `DOWNSCALE_COIN_THRESHOLD = 112.0`.
- **Rank-32 Noise Line Sampling (`sample_line`):**
  - Key: `line_key = subkey("pearl/v4/FP8/noise-line", Some(&seed))` (`E_A` uses `seedA`, `E_B`/`F_A`/`F_B` use `seedB`).
  - Address block (64 bytes): `side(u8: A=0, B=1) || factor(u8: E=0, F=1) || line(u32 LE) || 0u8[58]`.
  - Keyed BLAKE3-XOF produces `r = 32` bytes `b`. Each byte maps to signed integer `x_i = (1 - 2*(b>>7)) * ((b & 0x7F) + 1)` in `[-128..-1] U [1..128]`.
  - Integer `sumsq = sum_i ((b_i & 0x7F) + 1)^2`; `norm_scaled = isqrt(sumsq * 1024)`.
  - `scale = bf16_div(bf16(8192.0), bf16(norm_scaled as f32))`.
  - `entry_i = f32_to_fp8_e4m3(bf16_to_f32(bf16_mul(bf16(x_i as f32), scale)))`.
- **Exact Row Norms (`exact_norms`):**
  - Computed directly from `(int8, bf16 scale)` blocks of 8 without intermediate per-element BF16 rounding.
  - `Wl2 = 27 - ceil(log2 k)` (`[11, 17]` for `1024 <= k <= 65536`).
  - `l2 = round_l2_to_grid(rne_bf16(sqrt(v)))` where `round_l2_to_grid(x) = (x + 2) & !3` (clears low 2 mantissa bits).
  - `linf = rne_bf16(max_j(|int8_j| * |scale_{j/8}|))`.
- **Noisy Quantization & Downscale Strip Rewrite:**
  - `E @ F` (`rows x 32` times `k x 32` transposed -> `rows x k` FP32) executes using exact `B200::matmul_fp8`.
  - Floor `l2`, `linf` with `NORM_FLOOR` (`2^-32`), then in BF16:
    - `noised_bound = bf16_fma(delta_r, l2, linf)` where `delta_r = bf16(0.5 * sqrt(32))`.
    - `alpha = bf16_div(bf16(448.0), noised_bound)`.
    - `beta = bf16_mul(bf16_mul(alpha, l2), bf16(0.5 * sqrt(32) / 65536.0))`.
  - Per element in FP32: `mixed[j] = fp32_fma(beta_f32, noise[j], (alpha_f32 * scale_f32) * code_f32)` (single rounding FMA).
  - Downscale strip rewrite: quantize `mixed` to E4M3; if `|q| < e4m3(g * alpha * l2)` AND the aligned 4-column group coin `((mixed[group_start].to_bits() >> 8) & 0x7F) < 112`, replace exponent with `floor(log2(alpha * l2)) - 9` (biased +7) and force mantissa LSB to `1`.

---

## 5. Bit-Exact `B200::matmul_fp8` & `sm_120a` Execution

- **Mathematical Semantics (`B200::matmul_fp8`):**
  - Computes `C[i, j] = sum_{u=0}^{k-1} decode_e4m3(A[i, u]) * decode_e4m3(B[j, u])` (+ optional carry-in `acc[i, j]`).
  - `E4M3FN`: bias `7`, no infinities; `S.1111.111` (`0x7F` / `0xFF`) is NaN and banned. Max finite magnitude `448.0` (`0x7E`/`0xFE`), min subnormal `2^-9` (`0x01`/`0x81`).
  - Products are consumed in **strictly ascending** groups of `MMA_GROUP_PRODUCTS = 32` along `k`, starting from the FP32 carry-in (`+0.0` if absent).
  - Within each group (carry + 32 exact un-normalized products):
    - Align all nonzero terms to the group's max exponent, truncating each term **toward zero** to `B200_FP8_WIDTH = 26` significand bits (`25` fractional bits below the anchor).
    - Sum in exact signed integer arithmetic and renormalize/truncate toward zero to FP32 (preserving `-0.0` on negative underflow, canonicalizing `+0.0` on rank-32 unchained zero, and passing through carry-in when all 32 products are zero with `-0.0` canonicalized to `+0.0` per simulator).
  - Unlike H100 (`WGMMA` 13-bit fractional window + 128-K FP32 promotion reset), B200 has **no promotion boundary**.
- **`sm_120a` Tensor Core Mapping (`pearl-gemm` discovery):**
  - Consumer Blackwell (`sm_120` / `sm_120a`) supports warp-level `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` (native 2x rate vs plain `mma.sync.aligned.m16n8k32...e4m3.e4m3.f32`).
  - Passing constant `ue8m0 = 0x7F` (`127 = 2^0 = 1.0`) executes the identical B200 25-bit fractional window FP8 accumulation atom at full tensor-core throughput.
  - Strictly ascending `K` loop (`k = 0, 32, 64, ...`) with zero split-K guarantees 0-bit divergence across arbitrary `M, N, K`.

---

## 6. Lottery Extraction, Jackpot Policy & Difficulty Target

- **Jackpot Policy (Checks 1–4 on `(h x w)` tile):**
  1. **Entry liveness:** Per side, dead entries `|X_ij| >= 8.0 * 0.5 * l2_i` at most `floor(tile_side_elems / 64)`.
  2. **Noise floor:** `sigma_i >= 0.5 * 4.0 = 2.0` on A rows, `>= 0.5 * 8.0 = 4.0` on B rows (`alpha * l2 in [4.0, 256.0)` for noise coverage).
  3. **Unpredictable summands:** At most `floor(k * h * w / 20)` skippable summands using fixed-point `lambda` and `e(Z), e(M)` grid exponent (`W = 25`).
  4. **Noise coverage:** Per-row integer Q16 Gaussian coverage `>= k * 2^32 / 25`.
- **XOR-Fold Extraction (`xor_fold_extract`):**
  - Partition the compact row-major `(h x w)` FP32 tile into `16` consecutive chunks (`lanes[0..16]`).
  - For each lane `l` starting at `acc = 0u32`, fold each `f32::to_bits()` word `w` in order:
    `acc = acc.wrapping_mul(0x9E3779B1).wrapping_add(w).rotate_left(13);`
  - Serialize `lanes[0..16]` as 16 `u32` LE values (`64` bytes, 1 BLAKE3 block).
- **Difficulty Condition (`check_jackpot_difficulty`):**
  - Compute `J = blake3_keyed(jackpot_key, msg_64B)`.
  - Pass iff `U256::from_little_endian(&J) <= min(U256::MAX, nbits_to_difficulty(nbits) * h * w * k)`.

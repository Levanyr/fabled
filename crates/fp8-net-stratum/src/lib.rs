//! Universal multi-pool Stratum v4 (Certificate v4 / PIP-3) client and lock-free full-duplex I/O actor.
//!
//! Supports Peryn, Kryptex, HeroMiners, F2Pool, LuckyPool, and Suprnova dialects:
//! - Single-owner full-duplex `fp8-stratum-io` actor (`20 ms` read timeout, pipelined `HashMap<u64, PendingSubmit>`)
//! - Native TLS (`stratum+ssl://` / `stratum+tls://`) via `rustls` (`ring` + `webpki-roots`),
//!   optional `--tls-spki-pin` and opt-in `--tls-insecure`
//! - Fast `flate2` gzip (`plain_proof`) and `zstd` level-3 (`plain_proof_zst`) with `auto|plain|gzip|zstd`
//! - Automatic endpoint failover rotation, jittered exponential backoff (`1s..60s`), `SO_KEEPALIVE`,
//!   `450s` stall detection, and background primary-pool recovery probing
//! - Standalone `mining.set_target` / `mining.set_difficulty` handling, `share_nbits` in job dedup key,
//!   and monotonic `session_id` stale-share filtering across reconnects
//! - `STATE_WINDOW_DEPTH = 4` ancestor retention for zero-`B`-rebuild reuse across VarDiff notifies
//! - Ignored `client.reconnect` redirects (MITM protection)

pub mod proof_size;
pub mod tls;

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use fp8_protocol::{
    JobSource, MiningJob, ShareHit, v4_bridge::VerifiedPlainProofV4, validate_ancestor_chain,
};
use primitive_types::U256;
use serde::{Deserialize, Serialize};
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    primitives::{BlockHeader, IncompleteBlockHeader},
    proof_utils::nbits_to_difficulty,
    public_params::STATE_WINDOW_DEPTH,
};

pub use tls::{
    ParsedStratumEndpoint, StratumStream, TlsOptions, extract_spki_der, parse_spki_pin,
    parse_stratum_endpoint, spki_sha256_b64,
};

pub const CERT_VERSION_PLAIN_FP8: u32 = 4;
pub const MAX_STRATUM_LINE_BYTES: usize = 256 * 1024;
pub const MAX_STRATUM_PLAIN_LINE_BYTES: usize = 1024 * 1024;
pub const READER_BUFFER_LIMIT: usize = 4 * 1024 * 1024;
pub const MAX_DECOMPRESSED_PROOF_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_STRATUM_STALL_SECS: u64 = 450;
pub const DEFAULT_SUBMIT_ACK_TIMEOUT_SECS: u64 = 15;
pub const DEFAULT_PRIMARY_RECOVERY_SECS: u64 = 600;
pub const DEFAULT_ACTOR_READ_TIMEOUT_MS: u64 = 20;
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// Prefix of share-rejection reasons produced locally (never by the pool); excluded from the
/// worker's tile-fallback classifier.
pub const LOCAL_REJECT_TAG: &str = "[local]";

// ---- Fast Compression (`flate2` gzip & `zstd` level 3) ----

/// Compresses `data` into an RFC 1952 gzip stream using `flate2`.
pub fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(
        Vec::with_capacity(data.len() / 8 + 64),
        Compression::default(),
    );
    enc.write_all(data)
        .expect("in-memory Vec write cannot fail");
    enc.finish().expect("in-memory gzip finish cannot fail")
}

/// Decompresses an RFC 1952 gzip stream using `flate2` with a hard `MAX_DECOMPRESSED_PROOF_BYTES` cap.
pub fn gzip_decompress(gz: &[u8]) -> Result<Vec<u8>> {
    let dec = GzDecoder::new(gz);
    let mut out = Vec::new();
    dec.take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
        .read_to_end(&mut out)
        .context("failed to decompress gzip payload")?;
    ensure!(
        out.len() <= MAX_DECOMPRESSED_PROOF_BYTES,
        "decompressed gzip payload exceeds {MAX_DECOMPRESSED_PROOF_BYTES} B limit"
    );
    Ok(out)
}

/// Compresses `data` using Zstandard level 3 with RFC 8878 content checksum (HeroMiners `plain_proof_zst`).
pub fn zstd_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut comp =
        zstd::bulk::Compressor::new(3).context("failed to initialize zstd compressor")?;
    comp.include_checksum(true)
        .context("failed to enable zstd frame checksum")?;
    comp.compress(data)
        .context("failed to zstd-compress proof payload")
}

/// Decompresses a Zstandard frame with a hard `MAX_DECOMPRESSED_PROOF_BYTES` cap.
pub fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>> {
    let dec =
        zstd::stream::read::Decoder::new(data).context("failed to initialize zstd decoder")?;
    let mut out = Vec::new();
    dec.take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
        .read_to_end(&mut out)
        .context("failed to decompress zstd payload")?;
    ensure!(
        out.len() <= MAX_DECOMPRESSED_PROOF_BYTES,
        "decompressed zstd payload exceeds {MAX_DECOMPRESSED_PROOF_BYTES} B limit"
    );
    Ok(out)
}

/// User-configured `mining.set_difficulty` interpretation (R5b-05 / OQ-022).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SetDifficultyMode {
    /// 4-layer disambiguator: non-integer/out-of-range -> float, `0x` hex -> nbits, known
    /// commercial float hosts -> float, canonical compact nbits >= block_target -> nbits.
    #[default]
    Auto,
    /// Always treat `mining.set_difficulty` as Bitcoin-style float difficulty (`MAX_TARGET / diff`).
    Float,
    /// Always treat `mining.set_difficulty` as compact 32-bit `nbits` (Pearl reference pool).
    Nbits,
}

/// User-configured proof encoding policy (`--proof-encoding auto|plain|gzip|zstd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ProofEncoding {
    #[default]
    Auto,
    Plain,
    Gzip,
    Zstd,
}

/// Active per-session wire proof encoding resolved after `mining.authorize`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedProofEncoding {
    Plain = 0,
    Gzip = 1,
    Zstd = 2,
}

impl ResolvedProofEncoding {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Gzip,
            2 => Self::Zstd,
            _ => Self::Plain,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Gzip => "gzip",
            Self::Zstd => "zstd",
        }
    }

    pub fn default_proof_field(self) -> &'static str {
        match self {
            Self::Zstd => "plain_proof_zst",
            Self::Plain | Self::Gzip => "plain_proof",
        }
    }

    pub fn max_line_bytes(self) -> usize {
        match self {
            Self::Plain => MAX_STRATUM_PLAIN_LINE_BYTES,
            Self::Gzip | Self::Zstd => MAX_STRATUM_LINE_BYTES,
        }
    }
}

/// Reusable per-thread proof encoder holding a persistent `zstd::bulk::Compressor` context
/// (avoiding per-share Zstandard CCtx allocation on the verification hot path).
pub struct ProofEncoder {
    zstd_level: i32,
    zstd_compressor: Option<zstd::bulk::Compressor<'static>>,
}

impl ProofEncoder {
    /// Creates an encoder with Zstandard level clamped to `1..=3` (default `3`).
    pub fn new(zstd_level: i32) -> Self {
        Self {
            zstd_level: zstd_level.clamp(1, 3),
            zstd_compressor: None,
        }
    }

    /// Reads optional `FP8_ZSTD_LEVEL` (`1..=3`), defaulting to [`DEFAULT_ZSTD_LEVEL`].
    pub fn from_env_or_default() -> Self {
        let level = std::env::var("FP8_ZSTD_LEVEL")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(DEFAULT_ZSTD_LEVEL);
        Self::new(level)
    }

    pub fn zstd_level(&self) -> i32 {
        self.zstd_level
    }

    /// Encodes canonical `PlainProofV4` bytes into Base64 under the resolved wire encoding.
    pub fn encode(&mut self, raw_bytes: &[u8], encoding: ResolvedProofEncoding) -> Result<String> {
        match encoding {
            ResolvedProofEncoding::Plain => Ok(BASE64.encode(raw_bytes)),
            ResolvedProofEncoding::Gzip => Ok(BASE64.encode(gzip_compress(raw_bytes))),
            ResolvedProofEncoding::Zstd => {
                if self.zstd_compressor.is_none() {
                    let mut comp = zstd::bulk::Compressor::new(self.zstd_level)
                        .context("failed to initialize reusable zstd compressor")?;
                    comp.include_checksum(true)
                        .context("failed to enable zstd frame checksum")?;
                    self.zstd_compressor = Some(comp);
                }
                let compressed = self
                    .zstd_compressor
                    .as_mut()
                    .unwrap()
                    .compress(raw_bytes)
                    .context("failed to zstd-compress proof payload")?;
                Ok(BASE64.encode(&compressed))
            }
        }
    }
}

/// Encodes canonical `PlainProofV4` bytes into Base64 under the resolved wire encoding.
pub fn encode_proof_payload(raw_bytes: &[u8], encoding: ResolvedProofEncoding) -> Result<String> {
    let encoded_bytes = match encoding {
        ResolvedProofEncoding::Plain => return Ok(BASE64.encode(raw_bytes)),
        ResolvedProofEncoding::Gzip => gzip_compress(raw_bytes),
        ResolvedProofEncoding::Zstd => zstd_compress(raw_bytes)?,
    };
    Ok(BASE64.encode(&encoded_bytes))
}

// ---- Target, Difficulty & Header Parsing Helpers ----

/// Converts an arbitrary 256-bit share target into Bitcoin compact `nbits`
/// rounding strictly downward (`nbits_to_difficulty(compact_floor(t)) <= t`),
/// so the miner never loosens pool difficulty.
pub fn compact_floor(target: U256) -> u32 {
    if target.is_zero() {
        return 0;
    }
    let mut size = target.bits().div_ceil(8) as u32;
    let mut mantissa = if size <= 3 {
        target.low_u32() << (8 * (3 - size))
    } else {
        (target >> (8 * (size - 3))).low_u32() & 0x00FF_FFFF
    };
    if (mantissa & 0x0080_0000) != 0 {
        mantissa >>= 8;
        size += 1;
    }
    (size << 24) | mantissa
}

/// Converts a positive Stratum difficulty into a 256-bit share target rounded strictly downward
/// against the conservative `0xFFFF << 208` diff-1 baseline so pool difficulty is never loosened.
pub fn difficulty_to_target(difficulty: f64) -> Result<U256> {
    ensure!(
        difficulty.is_finite() && difficulty > 0.0,
        "invalid Stratum difficulty {difficulty}"
    );
    let diff1 = U256::from(0xFFFFu64) << 208;
    let target = if difficulty >= 1e9 {
        let d_u128 = difficulty.ceil() as u128;
        diff1 / U256::from(d_u128.max(1))
    } else {
        // Scale by 10^6 to preserve fractional difficulties (e.g. 0.5 or 1.25) while rounding down.
        let scale = U256::from(1_000_000u64);
        let denom = ((difficulty * 1_000_000.0).ceil() as u128).max(1);
        (diff1 / U256::from(denom)).saturating_mul(scale)
            + ((diff1 % U256::from(denom)).saturating_mul(scale) / U256::from(denom))
    };
    Ok(target.max(U256::from(1u64)))
}

fn decode_hex_bytes(s: &str) -> Result<Vec<u8>> {
    let hex = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    ensure!(hex.len().is_multiple_of(2), "odd hex length {}", hex.len());
    let mut out = Vec::with_capacity(hex.len() / 2);
    for i in (0..hex.len()).step_by(2) {
        let byte = u8::from_str_radix(&hex[i..i + 2], 16)
            .with_context(|| format!("invalid hex at byte offset {}", i / 2))?;
        out.push(byte);
    }
    Ok(out)
}

fn decode_hex_or_b64_exact(s: &str, expected_hex_chars: usize, label: &str) -> Result<Vec<u8>> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"));
    if let Some(hex) = stripped {
        if hex.len() == expected_hex_chars && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return decode_hex_bytes(hex);
        }
    } else if trimmed.len() == expected_hex_chars && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return decode_hex_bytes(trimmed);
    }
    BASE64
        .decode(trimmed.as_bytes())
        .with_context(|| format!("invalid hex/base64 in {label}"))
}

fn parse_target_value(v: &serde_json::Value) -> Result<U256> {
    match v {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                U256::from_str_radix(hex, 16)
                    .map_err(|e| anyhow!("invalid hex target '{trimmed}': {e}"))
            } else if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                U256::from_str_radix(trimmed, 16)
                    .map_err(|e| anyhow!("invalid 64-hex target '{trimmed}': {e}"))
            } else {
                U256::from_dec_str(trimmed)
                    .map_err(|e| anyhow!("invalid decimal target '{trimmed}': {e}"))
            }
        }
        serde_json::Value::Number(num) => U256::from_dec_str(&num.to_string())
            .map_err(|e| anyhow!("invalid numeric target '{num}': {e}")),
        _ => bail!("unsupported JSON target type: {v}"),
    }
}

fn parse_set_target_params(params: &serde_json::Value) -> Result<U256> {
    let val = match params {
        serde_json::Value::Array(arr) => arr
            .first()
            .ok_or_else(|| anyhow!("empty mining.set_target params array"))?,
        serde_json::Value::Object(map) => map
            .get("target")
            .ok_or_else(|| anyhow!("mining.set_target object missing 'target'"))?,
        other => other,
    };
    let target = parse_target_value(val)?;
    ensure!(!target.is_zero(), "mining.set_target supplied zero target");
    Ok(target)
}

fn extract_set_difficulty_value(params: &serde_json::Value) -> Result<&serde_json::Value> {
    match params {
        serde_json::Value::Array(arr) => arr
            .first()
            .ok_or_else(|| anyhow!("empty mining.set_difficulty params array")),
        serde_json::Value::Object(map) => map
            .get("difficulty")
            .or_else(|| map.get("diff"))
            .ok_or_else(|| anyhow!("mining.set_difficulty object missing 'difficulty'")),
        other => Ok(other),
    }
}

fn parse_set_difficulty_params(params: &serde_json::Value) -> Result<f64> {
    let val = extract_set_difficulty_value(params)?;
    match val {
        serde_json::Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| anyhow!("invalid numeric difficulty '{n}'")),
        serde_json::Value::String(s) => s
            .trim()
            .parse::<f64>()
            .with_context(|| format!("invalid string difficulty '{s}'")),
        _ => bail!("unsupported mining.set_difficulty value: {val}"),
    }
}

/// True iff `u` is a canonically encoded positive Bitcoin/Pearl compact `nbits` (`exp` in 3..=32,
/// non-zero 23-bit mantissa without sign bit set).
pub fn is_canonical_compact_nbits(u: u32) -> bool {
    let exp = u >> 24;
    let mant = u & 0x00FF_FFFF;
    (3..=32).contains(&exp) && mant != 0 && (mant & 0x0080_0000) == 0
}

fn is_known_float_difficulty_host(host: Option<&str>) -> bool {
    let Some(h) = host else { return false };
    let h = h.trim().to_ascii_lowercase();
    h.ends_with("herominers.com") || h.ends_with("kryptex.network") || h.ends_with("peryn.ai")
}

/// 4-layer `mining.set_difficulty` disambiguator (R5b-05 / OQ-022):
///   1. Explicit `mode` (`Float` or `Nbits`) overrides auto-detection.
///   2. In `Auto`, `0x`-prefixed hex strings always decode as compact `nbits`.
///   3. Non-integer floats, values `< 0x0100_0000`, values `> u32::MAX`, or values from known
///      commercial float-difficulty hosts always decode as float difficulty.
///   4. Integers in `[0x0100_0000 ..= u32::MAX]` decode as compact `nbits` iff they are canonical
///      compact `nbits` AND their target is `>= block_target` (share target cannot be harder than
///      the block target); otherwise they decode as float difficulty.
///
/// Returns `(target, mode_tag)` where `mode_tag` is `"float"` or `"nbits"`.
pub fn resolve_set_difficulty_target(
    params: &serde_json::Value,
    mode: SetDifficultyMode,
    host: Option<&str>,
    block_target: Option<U256>,
) -> Result<(U256, &'static str)> {
    let val = extract_set_difficulty_value(params)?;
    let parse_nbits = |v: &serde_json::Value| -> Result<U256> {
        let u = match v {
            serde_json::Value::Number(n) => {
                let raw = n
                    .as_u64()
                    .ok_or_else(|| anyhow!("nbits difficulty must be an unsigned integer: {n}"))?;
                u32::try_from(raw)
                    .map_err(|_| anyhow!("nbits difficulty out of u32 range: {raw}"))?
            }
            serde_json::Value::String(s) => {
                let t = s.trim();
                if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                    u32::from_str_radix(hex, 16)
                        .with_context(|| format!("invalid hex nbits '{s}'"))?
                } else {
                    t.parse::<u32>()
                        .with_context(|| format!("invalid decimal nbits '{s}'"))?
                }
            }
            _ => bail!("unsupported nbits mining.set_difficulty value: {v}"),
        };
        ensure!(
            is_canonical_compact_nbits(u),
            "non-canonical compact nbits 0x{u:08x} in mining.set_difficulty"
        );
        let t = nbits_to_difficulty(u);
        ensure!(!t.is_zero(), "zero target from compact nbits 0x{u:08x}");
        Ok(t)
    };

    match mode {
        SetDifficultyMode::Float => {
            let d = parse_set_difficulty_params(params)?;
            return Ok((difficulty_to_target(d)?, "float"));
        }
        SetDifficultyMode::Nbits => {
            return Ok((parse_nbits(val)?, "nbits"));
        }
        SetDifficultyMode::Auto => {}
    }

    if let serde_json::Value::String(s) = val {
        let t = s.trim();
        if t.starts_with("0x") || t.starts_with("0X") {
            return Ok((parse_nbits(val)?, "nbits"));
        }
    }

    let f = parse_set_difficulty_params(params)?;
    ensure!(
        f.is_finite() && f > 0.0,
        "mining.set_difficulty must be positive finite (got {f})"
    );
    let is_u32_int = f.fract() == 0.0 && f >= (0x0100_0000u32 as f64) && f <= (u32::MAX as f64);
    if is_u32_int && !is_known_float_difficulty_host(host) {
        let u = f as u32;
        if is_canonical_compact_nbits(u) {
            let nbits_target = nbits_to_difficulty(u);
            let plausible_vs_block = block_target.is_none_or(|bt| nbits_target >= bt);
            if !nbits_target.is_zero() && plausible_vs_block {
                return Ok((nbits_target, "nbits"));
            }
        }
    }
    Ok((difficulty_to_target(f)?, "float"))
}

/// Computes jittered exponential backoff (`1s -> 2s -> 4s -> ... -> 60s`, +/- 20% jitter).
pub fn reconnect_backoff_with_jitter(attempt: u32) -> Duration {
    let base_secs = (1u64 << attempt.min(6)).min(60);
    let base_ms = base_secs * 1000;
    let mut rnd = [0u8; 2];
    let _ = getrandom::getrandom(&mut rnd);
    let r = u16::from_le_bytes(rnd) as f64 / f64::from(u16::MAX); // [0.0, 1.0]
    let factor = 0.80 + 0.40 * r; // [0.80, 1.20]
    let jittered_ms = ((base_ms as f64) * factor).round() as u64;
    Duration::from_millis(jittered_ms.max(250))
}

/// Parsed `mining.notify` payload from a Certificate v4 Pearl pool.
#[derive(Debug, Clone)]
pub struct StratumNotify {
    pub job_id: String,
    pub proposed_header: IncompleteBlockHeader,
    pub target: U256,
    pub share_nbits: u32,
    pub height: Option<u64>,
    pub cert_version: u32,
    pub ancestor_headers: Vec<BlockHeader>,
    pub clean_jobs: bool,
}

impl StratumNotify {
    pub fn from_params(params: &serde_json::Value) -> Result<Self> {
        Self::from_params_with_fallback_target(params, None)
    }

    pub fn from_params_with_fallback_target(
        params: &serde_json::Value,
        fallback_target: Option<U256>,
    ) -> Result<Self> {
        // The reference pool mode (pearl-gateway `PoolStratumClient`, Pearl PR #541) speaks
        // classic Stratum v1: ten positional params, or eleven with cert-v4 ancestor headers,
        // built into a header from the coinbase and answered with a ZK certificate. That
        // certificate needs the gateway's prover, so this dialect is served through
        // pearl-gateway, not by this plain-proof client.
        ensure!(
            !params.is_array(),
            "mining.notify uses positional params (classic Stratum v1 pool mode, {} entries); this pool expects ZK-certificate shares, so mine on it through pearl-gateway in pool mode (`-o tcp://...` or `-o unix://...`) instead of a direct pool URL",
            params.as_array().map_or(0, Vec::len)
        );
        let obj = params
            .as_object()
            .ok_or_else(|| anyhow!("mining.notify params must be a JSON object"))?;

        let job_id = obj
            .get("job_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("mining.notify missing string 'job_id'"))?
            .to_string();

        let header_str = obj
            .get("header")
            .or_else(|| obj.get("incomplete_header_bytes"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("mining.notify missing 'header' / 'incomplete_header_bytes'"))?;
        let hdr_bytes = decode_hex_or_b64_exact(header_str, 152, "mining.notify.header")?;
        let proposed_header = IncompleteBlockHeader::from_bytes(&hdr_bytes)
            .context("invalid 76-byte header in mining.notify")?;

        let target = match obj.get("target") {
            Some(v) => parse_target_value(v)?,
            None => fallback_target
                .ok_or_else(|| anyhow!("mining.notify missing 'target' and no prior set_target"))?,
        };
        ensure!(
            !target.is_zero(),
            "mining.notify supplied zero share target"
        );
        let share_nbits = compact_floor(target);
        ensure!(
            nbits_to_difficulty(share_nbits) <= target,
            "compact_floor invariant violated"
        );

        let height = obj.get("height").and_then(|v| v.as_u64());
        let clean_jobs = obj
            .get("clean_jobs")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut ancestor_headers = Vec::new();
        // R5b-05: accept Pearl V4 ancestor key aliases (`ancestor_headers`, `ancestors`, `state_window_headers`).
        let anc_val = obj
            .get("ancestor_headers")
            .or_else(|| obj.get("ancestors"))
            .or_else(|| obj.get("state_window_headers"));
        if let Some(arr) = anc_val.and_then(|v| v.as_array()) {
            // Parent first. Only the state window is ever used (Pearl PR #541 drops the rest
            // before validating it), which also bounds the work a pool can make us do.
            ancestor_headers.reserve(arr.len().min(STATE_WINDOW_DEPTH));
            for (i, item) in arr.iter().take(STATE_WINDOW_DEPTH).enumerate() {
                let s = item
                    .as_str()
                    .ok_or_else(|| anyhow!("ancestor_headers[{i}] must be a string"))?;
                let bytes = decode_hex_or_b64_exact(s, 216, &format!("ancestor_headers[{i}]"))?;
                let hdr = BlockHeader::from_bytes(&bytes).with_context(|| {
                    format!("invalid 108-byte BlockHeader at ancestor_headers[{i}]")
                })?;
                ancestor_headers.push(hdr);
            }
        }

        let cert_version = obj
            .get("cert_version")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or_else(|| {
                if !ancestor_headers.is_empty() {
                    CERT_VERSION_PLAIN_FP8
                } else {
                    0
                }
            });
        // Pearl PR #541: ancestor headers key B on cert-v4 jobs only, and a cert-v4 job without
        // its parent header is unminable.
        if cert_version == CERT_VERSION_PLAIN_FP8 {
            ensure!(
                !ancestor_headers.is_empty(),
                "cert-v4 mining.notify job={job_id} carries no ancestor headers to key B by"
            );
        } else {
            ensure!(
                ancestor_headers.is_empty(),
                "ancestor headers are only valid on a cert-v4 mining.notify (job={job_id} has cert_version={cert_version})"
            );
        }

        Ok(Self {
            job_id,
            proposed_header,
            target,
            share_nbits,
            height,
            cert_version,
            ancestor_headers,
            clean_jobs,
        })
    }

    /// Implements `STATE_WINDOW_DEPTH = 4` ancestor retention for `B`-matrix cache reuse with
    /// strict SHA256d `prev_block` chain-linkage validation.
    /// Returns `(selected_ancestor, ancestor_chain_to_selected, reused_cached)`.
    pub fn select_ancestor(
        &self,
        cached_ancestor: Option<&BlockHeader>,
    ) -> Result<(BlockHeader, Vec<BlockHeader>, bool)> {
        ensure!(
            !self.ancestor_headers.is_empty(),
            "v4 mining.notify must carry at least one ancestor header"
        );
        let valid_len = validate_ancestor_chain(&self.proposed_header, &self.ancestor_headers);
        ensure!(
            valid_len > 0,
            "v4 mining.notify ancestor_headers[0] does not link to proposed_header.prev_block"
        );
        let window = &self.ancestor_headers[..valid_len];
        if let Some(cached) = cached_ancestor {
            let cached_bytes = cached.to_bytes();
            if let Some(idx) = window.iter().position(|h| h.to_bytes() == cached_bytes) {
                return Ok((window[idx], window[..idx].to_vec(), true));
            }
        }
        Ok((window[0], Vec::new(), false))
    }
}

/// Resolved Certificate v4 Stratum job ready for GPU execution and share verification.
#[derive(Debug, Clone)]
pub struct StratumJob {
    /// Monotonic socket/pool session identifier incremented on every connect/failover/recovery.
    pub session_id: u64,
    pub notify: StratumNotify,
    pub proposed_header: IncompleteBlockHeader,
    pub ancestor_header: BlockHeader,
    pub ancestor_chain: Vec<BlockHeader>,
    pub share_nbits: u32,
    pub b_seed: u64,
    pub reused_cached_b: bool,
}

/// Optional per-endpoint credential, encoding, and TLS settings for multi-pool configs.
/// Any `None` field falls back to the top-level `StratumClientConfig` default.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StratumEndpointSettings {
    pub wallet: Option<String>,
    pub worker: Option<String>,
    pub password: Option<String>,
    pub proof_encoding: Option<ProofEncoding>,
    pub tls_spki_pin: Option<String>,
    pub tls_insecure: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratumClientConfig {
    pub endpoints: Vec<String>,
    /// Optional per-endpoint overrides aligned 1:1 with `endpoints`.
    #[serde(default)]
    pub endpoint_overrides: Vec<StratumEndpointSettings>,
    pub wallet: String,
    pub worker: String,
    pub password: String,
    pub proof_field: Option<String>,
    pub proof_encoding: ProofEncoding,
    /// R5b-05 (OQ-022): how `mining.set_difficulty` values are decoded (`auto` / `float` / `nbits`).
    #[serde(default)]
    pub set_difficulty_mode: SetDifficultyMode,
    pub tls_spki_pin: Option<String>,
    pub tls_insecure: bool,
    pub agent: String,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
    pub poll_read_timeout: Duration,
    pub submit_ack_timeout: Duration,
    pub stall_timeout: Duration,
    pub primary_recovery_interval: Duration,
}

impl Default for StratumClientConfig {
    fn default() -> Self {
        Self {
            endpoints: Vec::new(),
            endpoint_overrides: Vec::new(),
            wallet: String::new(),
            worker: "fp8-rig".to_string(),
            password: "x".to_string(),
            proof_field: None,
            proof_encoding: ProofEncoding::Auto,
            set_difficulty_mode: SetDifficultyMode::Auto,
            tls_spki_pin: None,
            tls_insecure: false,
            agent: concat!("fp8-engine/", env!("CARGO_PKG_VERSION")).to_string(),
            connect_timeout: Duration::from_secs(10),
            io_timeout: Duration::from_secs(15),
            poll_read_timeout: Duration::from_millis(DEFAULT_ACTOR_READ_TIMEOUT_MS),
            submit_ack_timeout: Duration::from_secs(DEFAULT_SUBMIT_ACK_TIMEOUT_SECS),
            stall_timeout: Duration::from_secs(DEFAULT_STRATUM_STALL_SECS),
            primary_recovery_interval: Duration::from_secs(DEFAULT_PRIMARY_RECOVERY_SECS),
        }
    }
}

impl StratumClientConfig {
    pub fn tls_options(&self) -> TlsOptions {
        TlsOptions {
            spki_pin: self.tls_spki_pin.clone(),
            insecure: self.tls_insecure,
        }
    }

    pub fn tls_options_for(&self, idx: usize) -> TlsOptions {
        if let Some(ov) = self.endpoint_overrides.get(idx) {
            TlsOptions {
                spki_pin: ov
                    .tls_spki_pin
                    .clone()
                    .or_else(|| self.tls_spki_pin.clone()),
                insecure: ov.tls_insecure.unwrap_or(self.tls_insecure),
            }
        } else {
            self.tls_options()
        }
    }

    pub fn wallet_for(&self, idx: usize) -> &str {
        self.endpoint_overrides
            .get(idx)
            .and_then(|ov| ov.wallet.as_deref())
            .unwrap_or(self.wallet.as_str())
    }

    pub fn worker_for(&self, idx: usize) -> &str {
        self.endpoint_overrides
            .get(idx)
            .and_then(|ov| ov.worker.as_deref())
            .unwrap_or(self.worker.as_str())
    }

    pub fn password_for(&self, idx: usize) -> &str {
        self.endpoint_overrides
            .get(idx)
            .and_then(|ov| ov.password.as_deref())
            .unwrap_or(self.password.as_str())
    }

    pub fn proof_encoding_for(&self, idx: usize) -> ProofEncoding {
        self.endpoint_overrides
            .get(idx)
            .and_then(|ov| ov.proof_encoding)
            .unwrap_or(self.proof_encoding)
    }

    pub fn validate(&self) -> Result<Vec<ParsedStratumEndpoint>> {
        ensure!(
            !self.endpoints.is_empty(),
            "at least one Stratum endpoint is required"
        );
        ensure!(
            self.endpoint_overrides.is_empty()
                || self.endpoint_overrides.len() == self.endpoints.len(),
            "endpoint_overrides length ({}) must match endpoints length ({})",
            self.endpoint_overrides.len(),
            self.endpoints.len()
        );
        if let Some(ref pin) = self.tls_spki_pin {
            let _ = parse_spki_pin(pin)?;
        }
        let mut parsed = Vec::with_capacity(self.endpoints.len());
        for (idx, ep_raw) in self.endpoints.iter().enumerate() {
            let ep = parse_stratum_endpoint(ep_raw)?;
            ensure!(
                !self.wallet_for(idx).trim().is_empty(),
                "Stratum wallet cannot be empty for endpoint '{}'",
                ep.raw
            );
            let tls = self.tls_options_for(idx);
            if let Some(ref pin) = tls.spki_pin {
                let _ = parse_spki_pin(pin)?;
                ensure!(
                    ep.use_tls,
                    "tls_spki_pin is set on non-TLS endpoint '{}'; use stratum+ssl://",
                    ep.raw
                );
            }
            if tls.insecure {
                ensure!(
                    ep.use_tls,
                    "tls_insecure is set on non-TLS endpoint '{}'",
                    ep.raw
                );
            }
            parsed.push(ep);
        }
        Ok(parsed)
    }
}

fn is_jsonrpc_response(msg: &serde_json::Value) -> bool {
    msg.get("method").is_none_or(|m| m.is_null())
}

fn resolve_encoding_from_auth_for(
    proof_encoding: ProofEncoding,
    proof_field: Option<&str>,
    ep: &ParsedStratumEndpoint,
    auth_msg: &serde_json::Value,
) -> ResolvedProofEncoding {
    match proof_encoding {
        ProofEncoding::Plain => return ResolvedProofEncoding::Plain,
        ProofEncoding::Gzip => return ResolvedProofEncoding::Gzip,
        ProofEncoding::Zstd => return ResolvedProofEncoding::Zstd,
        ProofEncoding::Auto => {}
    }

    let result_obj = auth_msg.get("result").and_then(|v| v.as_object());
    let advertised_enc = auth_msg
        .get("encoding")
        .or_else(|| auth_msg.get("proof_encoding"))
        .or_else(|| auth_msg.get("compression"))
        .or_else(|| result_obj.and_then(|m| m.get("encoding")))
        .or_else(|| result_obj.and_then(|m| m.get("proof_encoding")))
        .or_else(|| result_obj.and_then(|m| m.get("compression")))
        .and_then(|v| v.as_str());
    let advertised_field = auth_msg
        .get("proof_field")
        .or_else(|| result_obj.and_then(|m| m.get("proof_field")))
        .and_then(|v| v.as_str());
    let advertised_zstd = auth_msg
        .get("zstd")
        .or_else(|| result_obj.and_then(|m| m.get("zstd")))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let is_herominers = ep.host.to_ascii_lowercase().contains("herominers");
    let explicit_zst_field =
        proof_field == Some("plain_proof_zst") || advertised_field == Some("plain_proof_zst");

    if advertised_zstd
        || matches!(advertised_enc, Some(e) if e.eq_ignore_ascii_case("zstd") || e.eq_ignore_ascii_case("zst"))
        || explicit_zst_field
        || is_herominers
    {
        return ResolvedProofEncoding::Zstd;
    }

    let top_type = auth_msg.get("type").and_then(|v| v.as_str());
    let res_type = result_obj
        .and_then(|m| m.get("type"))
        .and_then(|v| v.as_str());
    if top_type == Some("v2") || res_type == Some("v2") {
        return ResolvedProofEncoding::Gzip;
    }

    ResolvedProofEncoding::Plain
}

#[allow(dead_code)]
fn resolve_encoding_from_auth(
    cfg: &StratumClientConfig,
    ep: &ParsedStratumEndpoint,
    auth_msg: &serde_json::Value,
) -> ResolvedProofEncoding {
    resolve_encoding_from_auth_for(cfg.proof_encoding, cfg.proof_field.as_deref(), ep, auth_msg)
}

/// Single-owner buffered line-delimited JSON-RPC transport over `StratumStream` (TCP or TLS).
struct StratumConn {
    endpoint: ParsedStratumEndpoint,
    stream: StratumStream,
    io_timeout: Duration,
    is_nonblocking: bool,
    rx_buf: Vec<u8>,
}

impl StratumConn {
    fn connect(
        ep: &ParsedStratumEndpoint,
        connect_timeout: Duration,
        io_timeout: Duration,
        tls_opts: &TlsOptions,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let stream =
            StratumStream::connect_interruptible(ep, connect_timeout, io_timeout, tls_opts, stop)?;
        Ok(Self {
            endpoint: ep.clone(),
            stream,
            io_timeout,
            is_nonblocking: false,
            rx_buf: Vec::with_capacity(4096),
        })
    }

    fn set_read_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.stream.set_read_timeout(timeout)?;
        Ok(())
    }

    fn set_write_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.stream.set_write_timeout(timeout)?;
        Ok(())
    }

    fn set_nonblocking(&mut self, nonblocking: bool) -> Result<()> {
        if self.is_nonblocking != nonblocking {
            self.stream.set_nonblocking(nonblocking)?;
            self.is_nonblocking = nonblocking;
        }
        Ok(())
    }

    #[cfg(unix)]
    fn as_raw_fd(&self) -> std::os::unix::io::RawFd {
        self.stream.as_raw_fd()
    }

    /// Writes a pre-framed newline-terminated JSON line under both `SO_SNDTIMEO` and a hard
    /// wall-clock `DeadlineTcp` deadline.
    fn send_raw_line(&mut self, line_with_nl: &[u8], max_line_bytes: usize) -> Result<()> {
        ensure!(
            line_with_nl.len() <= max_line_bytes,
            "outbound Stratum JSON frame {} B exceeds {} B limit",
            line_with_nl.len(),
            max_line_bytes
        );
        self.set_nonblocking(false)?;
        let _ = self.set_write_timeout(self.io_timeout);
        self.stream
            .set_io_deadline(Some(Instant::now() + self.io_timeout));
        let write_res = self
            .stream
            .write_all(line_with_nl)
            .and_then(|()| self.stream.flush());
        self.stream.set_io_deadline(None);
        write_res?;
        Ok(())
    }

    fn send_json(&mut self, val: &serde_json::Value, max_line_bytes: usize) -> Result<()> {
        let mut buf = serde_json::to_vec(val)?;
        buf.push(b'\n');
        self.send_raw_line(&buf, max_line_bytes)
    }

    fn has_buffered_line(&self) -> bool {
        self.rx_buf.contains(&b'\n')
    }

    /// Non-blocking drain step used by the `poll(2)`-driven `fp8-stratum-io` actor.
    /// Reads all immediately available plaintext bytes (including any buffered `rustls` records)
    /// without blocking the outbound submit path.
    fn drain_nonblocking_step(&mut self) -> Result<bool> {
        self.set_nonblocking(true)?;
        self.stream.set_io_deadline(None);
        let mut tmp = [0u8; 4096];
        let mut read_any = false;
        for _ in 0..32 {
            match self.stream.read(&mut tmp) {
                Ok(0) => bail!("Stratum peer {} closed connection (EOF)", self.endpoint.raw),
                Ok(n) => {
                    read_any = true;
                    self.rx_buf.extend_from_slice(&tmp[..n]);
                    ensure!(
                        self.rx_buf.len() <= READER_BUFFER_LIMIT,
                        "inbound Stratum frame exceeds {READER_BUFFER_LIMIT} B limit"
                    );
                    if self.rx_buf.len() >= 65_536 && self.has_buffered_line() {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    break;
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("Stratum read failed on {}", self.endpoint.raw));
                }
            }
        }
        Ok(read_any)
    }

    fn pop_buffered_json(&mut self) -> Result<Option<serde_json::Value>> {
        loop {
            let Some(nl_pos) = self.rx_buf.iter().position(|&b| b == b'\n') else {
                return Ok(None);
            };
            let line_bytes: Vec<u8> = self.rx_buf.drain(..=nl_pos).collect();
            let s =
                String::from_utf8(line_bytes).context("non-UTF8 bytes in Stratum JSON frame")?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed).with_context(|| {
                let preview: String = trimmed.chars().take(200).collect();
                format!("invalid Stratum JSON: {preview}")
            })?;
            return Ok(Some(val));
        }
    }

    /// Reads one complete newline-terminated JSON frame under a hard `deadline` and optional `stop` signal.
    /// Returns `Ok(None)` when `deadline` elapses, `stop` is raised, or a poll timeout hits,
    /// preserving any partial buffered bytes cleanly.
    fn try_read_json(
        &mut self,
        deadline: Instant,
        stop: Option<&AtomicBool>,
    ) -> Result<Option<serde_json::Value>> {
        if let Some(val) = self.pop_buffered_json()? {
            return Ok(Some(val));
        }
        self.set_nonblocking(false)?;

        let mut tmp = [0u8; 4096];
        loop {
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(None);
            };
            if remaining.is_zero() {
                return Ok(None);
            }
            let slice = if stop.is_some() {
                remaining.min(Duration::from_millis(200))
            } else {
                remaining
            };
            let _ = self.set_read_timeout(slice);

            // A TLS read can span many socket reads; bound the whole call, not just each syscall.
            self.stream.set_io_deadline(Some(Instant::now() + slice));
            let read_res = self.stream.read(&mut tmp);
            self.stream.set_io_deadline(None);

            match read_res {
                Ok(0) => bail!("Stratum peer {} closed connection (EOF)", self.endpoint.raw),
                Ok(n) => {
                    self.rx_buf.extend_from_slice(&tmp[..n]);
                    ensure!(
                        self.rx_buf.len() <= READER_BUFFER_LIMIT,
                        "inbound Stratum frame exceeds {READER_BUFFER_LIMIT} B limit"
                    );
                    if let Some(val) = self.pop_buffered_json()? {
                        return Ok(Some(val));
                    }
                    if Instant::now() >= deadline {
                        return Ok(None);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    if stop.is_some_and(|s| s.load(Ordering::Relaxed)) || Instant::now() >= deadline
                    {
                        return Ok(None);
                    }
                    continue;
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("Stratum read failed on {}", self.endpoint.raw));
                }
            }
        }
    }
}

struct AuthorizedConn {
    conn: StratumConn,
    encoding: ResolvedProofEncoding,
    preack_messages: Vec<serde_json::Value>,
}

fn connect_and_authorize_endpoint(
    cfg: &StratumClientConfig,
    ep_idx: usize,
    ep: &ParsedStratumEndpoint,
    auth_id: u64,
    stop: Option<&AtomicBool>,
) -> Result<AuthorizedConn> {
    let tls_opts = cfg.tls_options_for(ep_idx);
    let mut conn = StratumConn::connect(ep, cfg.connect_timeout, cfg.io_timeout, &tls_opts, stop)?;
    let password = cfg.password_for(ep_idx);
    let req = serde_json::json!({
        "id": auth_id,
        "jsonrpc": "2.0",
        "method": "mining.authorize",
        "params": {
            "wallet": cfg.wallet_for(ep_idx),
            "worker": cfg.worker_for(ep_idx),
            "pass": password,
            "password": password,
            "agent": cfg.agent,
            "type": "v2"
        }
    });
    conn.set_read_timeout(cfg.io_timeout)?;
    conn.set_write_timeout(cfg.io_timeout)?;
    conn.send_json(&req, MAX_STRATUM_LINE_BYTES)?;

    let mut preack_messages = Vec::new();
    let deadline = Instant::now() + cfg.io_timeout;
    loop {
        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            bail!("mining.authorize cancelled by stop signal on {}", ep.raw);
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out waiting for mining.authorize response on {}",
                ep.raw
            );
        }
        let Some(msg) = conn.try_read_json(deadline, stop)? else {
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                bail!("mining.authorize cancelled by stop signal on {}", ep.raw);
            }
            bail!(
                "timed out waiting for mining.authorize response on {}",
                ep.raw
            );
        };
        let matches_id =
            is_jsonrpc_response(&msg) && msg.get("id").and_then(|v| v.as_u64()) == Some(auth_id);
        if !matches_id {
            preack_messages.push(msg);
            continue;
        }
        if let Some(err) = msg.get("error").filter(|e| !e.is_null()) {
            bail!("mining.authorize rejected by {}: {err}", ep.raw);
        }
        let authorized = match msg.get("result") {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::Object(map)) => map
                .get("authorized")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            _ => false,
        };
        ensure!(authorized, "mining.authorize returned false on {}", ep.raw);

        let encoding = resolve_encoding_from_auth_for(
            cfg.proof_encoding_for(ep_idx),
            cfg.proof_field.as_deref(),
            ep,
            &msg,
        );
        conn.set_read_timeout(cfg.poll_read_timeout)?;
        return Ok(AuthorizedConn {
            conn,
            encoding,
            preack_messages,
        });
    }
}

/// Stateful multi-pool Stratum v4 client with TLS, zstd/gzip, `session_id`,
/// standalone `set_target`/`set_difficulty`, and `STATE_WINDOW_DEPTH = 4` tracking.
/// Reject reasons that are normal mining/protocol outcomes rather than an unsupported proof
/// compression format, so they must never trigger the 1-share compression downgrade (Q34.1).
fn is_non_encoding_reject(reason: &str) -> bool {
    if reason.starts_with(LOCAL_REJECT_TAG) {
        return true;
    }
    let lower = reason.to_ascii_lowercase();
    [
        "stale",
        "job not found",
        "unknown job",
        "duplicate",
        "low difficulty",
        "above target",
        "below target",
        "share target",
        "unacked",
        "rate limit",
        "banned",
        "unauthorized",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

pub struct StratumV4Client {
    cfg: StratumClientConfig,
    parsed_endpoints: Vec<ParsedStratumEndpoint>,
    active_idx: usize,
    conn: Option<StratumConn>,
    next_id: u64,
    session_id: u64,
    encoding: ResolvedProofEncoding,
    encoding_confirmed: bool,
    pending_notifies: VecDeque<StratumNotify>,
    last_notify: Option<StratumNotify>,
    pending_target_override: Option<U256>,
    cached_ancestor: Option<BlockHeader>,
    last_job_key: Option<(String, [u8; 76], u32)>,
    /// Per endpoint: it sent a positional (classic Stratum v1) `mining.notify`, which this
    /// plain-proof client refuses (Audit L4). Refused endpoints are skipped on reconnect and by
    /// the primary-recovery probe while another endpoint is still usable.
    dialect_refused: Vec<bool>,
    /// Set when the active endpoint was just refused and another endpoint is usable.
    dialect_failover: Option<String>,
}

impl StratumV4Client {
    pub fn new(cfg: StratumClientConfig) -> Result<Self> {
        let parsed_endpoints = cfg.validate()?;
        let n_endpoints = parsed_endpoints.len();
        Ok(Self {
            cfg,
            parsed_endpoints,
            active_idx: 0,
            conn: None,
            next_id: 1,
            session_id: 0,
            encoding: ResolvedProofEncoding::Plain,
            encoding_confirmed: false,
            pending_notifies: VecDeque::new(),
            last_notify: None,
            pending_target_override: None,
            cached_ancestor: None,
            last_job_key: None,
            dialect_refused: vec![false; n_endpoints],
            dialect_failover: None,
        })
    }

    /// Some endpoint has not refused the plain-proof dialect.
    fn has_usable_endpoint(&self) -> bool {
        self.dialect_refused.iter().any(|&r| !r)
    }

    /// Takes the pending positional-notify failover reason (Audit L4).
    fn take_dialect_failover(&mut self) -> Option<String> {
        self.dialect_failover.take()
    }

    /// Records that the active endpoint sent a positional `mining.notify` and, when another
    /// endpoint is still usable, asks for an immediate failover instead of waiting for the
    /// stall timeout. With no usable backup the connection is kept (log only).
    fn refuse_positional_notify(&mut self, err: &anyhow::Error) {
        let ep = self.active_endpoint().to_string();
        let first = !self.dialect_refused[self.active_idx];
        self.dialect_refused[self.active_idx] = true;
        if self.has_usable_endpoint() {
            let reason = format!(
                "{ep} speaks classic positional Stratum v1, which needs pearl-gateway in pool mode: {err:#}"
            );
            eprintln!("[stratum] warning: {reason}; failing over to the next endpoint now");
            self.dialect_failover = Some(reason);
        } else if first {
            eprintln!(
                "[stratum] error: {ep} refused: {err:#}. No other endpoint is configured that serves plain-proof jobs, so no work will arrive until the pool URL is fixed."
            );
        }
    }

    pub fn active_endpoint(&self) -> &str {
        &self.cfg.endpoints[self.active_idx]
    }

    pub fn active_index(&self) -> usize {
        self.active_idx
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn resolved_encoding(&self) -> ResolvedProofEncoding {
        self.encoding
    }

    /// Updates session encoding state from a share outcome. When `--proof-encoding auto`
    /// negotiated `zstd` or `gzip`, a single non-stale/non-duplicate rejection before any
    /// compressed share has been accepted downgrades the session to `plain` (Q34.1).
    fn note_share_outcome(
        &mut self,
        sent_encoding: ResolvedProofEncoding,
        accepted: bool,
        reason: Option<&str>,
    ) -> Option<(ResolvedProofEncoding, ResolvedProofEncoding)> {
        if accepted {
            if sent_encoding == self.encoding {
                self.encoding_confirmed = true;
            }
            return None;
        }
        if self.encoding_confirmed
            || sent_encoding == ResolvedProofEncoding::Plain
            || self.encoding != sent_encoding
            || self.cfg.proof_encoding_for(self.active_idx) != ProofEncoding::Auto
        {
            return None;
        }
        if let Some(r) = reason
            && is_non_encoding_reject(r)
        {
            return None;
        }
        let old = self.encoding;
        self.encoding = ResolvedProofEncoding::Plain;
        self.encoding_confirmed = true;
        Some((old, ResolvedProofEncoding::Plain))
    }

    pub fn is_gzip_negotiated(&self) -> bool {
        self.encoding == ResolvedProofEncoding::Gzip
    }

    pub fn is_connected(&self) -> bool {
        self.conn.is_some()
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn proof_field_for(&self, enc: ResolvedProofEncoding) -> &str {
        self.cfg
            .proof_field
            .as_deref()
            .unwrap_or_else(|| enc.default_proof_field())
    }

    fn apply_target_update(&mut self, new_target: U256) {
        let new_nbits = compact_floor(new_target);
        if nbits_to_difficulty(new_nbits) > new_target {
            return;
        }
        self.pending_target_override = Some(new_target);
        if let Some(mut updated) = self.last_notify.clone() {
            updated.target = new_target;
            updated.share_nbits = new_nbits;
            // Standalone target/difficulty update is a VarDiff bump, not a clean-jobs wipe.
            updated.clean_jobs = false;
            self.last_notify = Some(updated.clone());
            self.pending_notifies.push_back(updated);
        }
    }

    fn handle_unsolicited(&mut self, msg: &serde_json::Value) {
        let Some(method) = msg.get("method").and_then(|v| v.as_str()) else {
            return;
        };
        match method {
            "mining.notify" => {
                if let Some(params) = msg.get("params") {
                    match StratumNotify::from_params_with_fallback_target(
                        params,
                        self.pending_target_override,
                    ) {
                        Ok(n) => {
                            // Keep the latest effective target as fallback for subsequent notifies that omit `target`.
                            self.pending_target_override = Some(n.target);
                            self.last_notify = Some(n.clone());
                            self.pending_notifies.push_back(n);
                        }
                        Err(e) if params.is_array() => self.refuse_positional_notify(&e),
                        Err(e) => {
                            eprintln!("[stratum] warning: failed to parse mining.notify: {e:#}");
                        }
                    }
                }
            }
            "mining.set_target" => {
                if let Some(params) = msg.get("params") {
                    match parse_set_target_params(params) {
                        Ok(target) => self.apply_target_update(target),
                        Err(e) => {
                            eprintln!("[stratum] warning: invalid mining.set_target: {e:#}");
                        }
                    }
                }
            }
            "mining.set_difficulty" => {
                if let Some(params) = msg.get("params") {
                    let host = self
                        .parsed_endpoints
                        .get(self.active_idx)
                        .map(|ep| ep.host.as_str());
                    let block_target = self
                        .last_notify
                        .as_ref()
                        .map(|n| nbits_to_difficulty(n.proposed_header.nbits));
                    match resolve_set_difficulty_target(
                        params,
                        self.cfg.set_difficulty_mode,
                        host,
                        block_target,
                    ) {
                        Ok((target, mode_tag)) => {
                            if mode_tag == "nbits" {
                                eprintln!(
                                    "[stratum] info: decoded mining.set_difficulty={params} as compact nbits (OQ-022)"
                                );
                            }
                            self.apply_target_update(target);
                        }
                        Err(e) => {
                            eprintln!("[stratum] warning: invalid mining.set_difficulty: {e:#}");
                        }
                    }
                }
            }
            "client.reconnect" => {
                eprintln!("[stratum] ignoring pool client.reconnect redirect for security");
            }
            _ => {}
        }
    }

    fn install_authorized(&mut self, idx: usize, auth: AuthorizedConn) {
        self.active_idx = idx;
        self.session_id = self.session_id.wrapping_add(1);
        self.encoding = auth.encoding;
        self.encoding_confirmed = false;
        self.conn = Some(auth.conn);
        self.pending_notifies.clear();
        self.last_notify = None;
        self.pending_target_override = None;
        self.last_job_key = None;
        for msg in auth.preack_messages {
            self.handle_unsolicited(&msg);
        }
    }

    /// Connects (failing over across configured endpoints) and authorizes with the pool.
    pub fn ensure_connected(&mut self) -> Result<()> {
        self.ensure_connected_interruptible(None)
    }

    fn ensure_connected_interruptible(&mut self, stop: Option<&AtomicBool>) -> Result<()> {
        if self.conn.is_some() {
            return Ok(());
        }
        let n = self.parsed_endpoints.len();
        let start = self.active_idx;
        let mut last_err: Option<anyhow::Error> = None;
        // Skip endpoints that refused the dialect while another one is usable (Audit L4).
        let skip_refused = self.has_usable_endpoint();

        for step in 0..n {
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                bail!("Stratum reconnect cancelled by stop signal");
            }
            let idx = (start + step) % n;
            if skip_refused && self.dialect_refused[idx] {
                continue;
            }
            let ep = self.parsed_endpoints[idx].clone();
            let auth_id = self.alloc_id();
            match connect_and_authorize_endpoint(&self.cfg, idx, &ep, auth_id, stop) {
                Ok(auth) => {
                    self.install_authorized(idx, auth);
                    return Ok(());
                }
                Err(e) => {
                    eprintln!("[stratum] endpoint {} unavailable: {e:#}", ep.raw);
                    last_err = Some(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("all Stratum endpoints failed")))
    }

    fn disconnect_and_rotate(&mut self) {
        self.conn = None;
        self.dialect_failover = None;
        self.pending_notifies.clear();
        self.last_notify = None;
        self.pending_target_override = None;
        self.last_job_key = None;
        if self.parsed_endpoints.len() > 1 {
            self.active_idx = (self.active_idx + 1) % self.parsed_endpoints.len();
        }
    }

    fn reconnect_failover(&mut self) -> Result<()> {
        self.disconnect_and_rotate();
        self.ensure_connected()
    }

    fn drain_latest_job(&mut self) -> Result<Option<StratumJob>> {
        let mut latest: Option<StratumNotify> = None;
        let mut saw_clean_jobs = false;
        while let Some(n) = self.pending_notifies.pop_front() {
            saw_clean_jobs |= n.clean_jobs;
            latest = Some(n);
        }
        let Some(mut notify) = latest else {
            return Ok(None);
        };
        notify.clean_jobs |= saw_clean_jobs;
        ensure!(
            notify.cert_version == CERT_VERSION_PLAIN_FP8,
            "Stratum notify job={} has cert_version={}, expected {} (Certificate v4)",
            notify.job_id,
            notify.cert_version,
            CERT_VERSION_PLAIN_FP8
        );

        let header_bytes = notify.proposed_header.to_bytes();
        // Include `notify.share_nbits` so VarDiff bumps on the same job_id + header are never dropped!
        let key = (notify.job_id.clone(), header_bytes, notify.share_nbits);
        if self.last_job_key.as_ref() == Some(&key) {
            return Ok(None);
        }

        let (ancestor, chain, reused) = notify.select_ancestor(self.cached_ancestor.as_ref())?;
        self.cached_ancestor = Some(ancestor);
        self.last_job_key = Some(key);
        let b_seed = u64::from_le_bytes(ancestor.proof_commitment[..8].try_into().unwrap());

        Ok(Some(StratumJob {
            session_id: self.session_id,
            proposed_header: notify.proposed_header,
            ancestor_header: ancestor,
            ancestor_chain: chain,
            share_nbits: notify.share_nbits,
            b_seed,
            reused_cached_b: reused,
            notify,
        }))
    }

    /// Polls for the latest `mining.notify`, draining any buffered pre-ack notifies first.
    pub fn poll_job(&mut self) -> Result<Option<StratumJob>> {
        self.ensure_connected()?;

        let poll_deadline = Instant::now() + self.cfg.poll_read_timeout;
        loop {
            let read_res = {
                let conn = self.conn.as_mut().unwrap();
                conn.try_read_json(poll_deadline, None)
            };
            match read_res {
                Ok(Some(msg)) => {
                    self.handle_unsolicited(&msg);
                    if self.dialect_failover.is_some() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    eprintln!("[stratum] poll error on {}: {e:#}", self.active_endpoint());
                    if self.pending_notifies.is_empty() {
                        self.reconnect_failover()?;
                    } else {
                        self.conn = None;
                    }
                    break;
                }
            }
        }
        if self.take_dialect_failover().is_some() {
            self.reconnect_failover()?;
        }

        self.drain_latest_job()
    }

    fn build_submit_frame(
        &mut self,
        job: &StratumJob,
        verified: &VerifiedPlainProofV4,
        preencoded: Option<(&str, ResolvedProofEncoding)>,
    ) -> Result<(u64, Vec<u8>, usize)> {
        ensure!(
            job.session_id == self.session_id,
            "dropping stale Stratum share (job session_id={} != active session_id={})",
            job.session_id,
            self.session_id
        );
        ensure!(
            verified.proposed_header_bytes() == &job.proposed_header.to_bytes(),
            "VerifiedPlainProofV4 header mismatch for Stratum job_id={}",
            job.notify.job_id
        );
        if let Some(nbits) = verified.verified_nbits() {
            ensure!(
                nbits == job.share_nbits,
                "VerifiedPlainProofV4 nbits ({nbits:#010x}) mismatch for job share_nbits ({:#010x})",
                job.share_nbits
            );
        }

        let enc = self.encoding;
        let b64: Cow<'_, str> = match preencoded {
            Some((encoded, was_enc)) if was_enc == enc => Cow::Borrowed(encoded),
            _ => Cow::Owned(encode_proof_payload(verified.serialized_bytes(), enc)?),
        };

        let submit_id = self.alloc_id();
        let proof_field = self.proof_field_for(enc);
        let wallet = self.cfg.wallet_for(self.active_idx);
        let worker = self.cfg.worker_for(self.active_idx);

        // Single-pass JSON framing directly into a pre-sized byte buffer (zero intermediate
        // `serde_json::Value` tree and zero `.to_string()` clone of `preencoded`).
        let mut frame = Vec::with_capacity(
            b64.len() + wallet.len() + worker.len() + job.notify.job_id.len() + 192,
        );
        write!(
            &mut frame,
            "{{\"id\":{submit_id},\"jsonrpc\":\"2.0\",\"method\":\"mining.submit\",\"params\":{{\"wallet\":"
        )?;
        serde_json::to_writer(&mut frame, wallet)?;
        frame.extend_from_slice(b",\"worker\":");
        serde_json::to_writer(&mut frame, worker)?;
        frame.extend_from_slice(b",\"job_id\":");
        serde_json::to_writer(&mut frame, &job.notify.job_id)?;
        frame.push(b',');
        serde_json::to_writer(&mut frame, proof_field)?;
        frame.push(b':');
        serde_json::to_writer(&mut frame, b64.as_ref())?;
        frame.extend_from_slice(b"}}\n");

        // Refuse an oversized proof here, as a local share rejection, instead of letting
        // `send_raw_line` fail: that path is treated as a socket error and drops the session.
        ensure!(
            frame.len() <= enc.max_line_bytes(),
            "{LOCAL_REJECT_TAG} proof frame {} B exceeds the {} cap of {} B (choose a smaller K or a compressed encoding)",
            frame.len(),
            enc.as_str(),
            enc.max_line_bytes()
        );
        Ok((submit_id, frame, enc.max_line_bytes()))
    }

    /// Submits an already locally-verified [`VerifiedPlainProofV4`] via `mining.submit` synchronously.
    pub fn submit_verified_plain_proof_v4(
        &mut self,
        job: &StratumJob,
        verified: &VerifiedPlainProofV4,
        preencoded: Option<(&str, ResolvedProofEncoding)>,
    ) -> Result<bool> {
        self.ensure_connected()?;
        let sent_encoding = self.encoding;
        let (submit_id, frame, max_line_bytes) =
            self.build_submit_frame(job, verified, preencoded)?;

        {
            let conn = self.conn.as_mut().unwrap();
            conn.set_read_timeout(self.cfg.io_timeout)?;
            if let Err(e) = conn.send_raw_line(&frame, max_line_bytes) {
                self.conn = None;
                return Err(e);
            }
        }

        let submit_deadline = Instant::now() + self.cfg.io_timeout;
        loop {
            let msg_opt = {
                let conn = self.conn.as_mut().unwrap();
                conn.try_read_json(submit_deadline, None)
            };
            let msg = match msg_opt {
                Ok(Some(m)) => m,
                Ok(None) => {
                    self.conn = None;
                    bail!("timed out waiting for mining.submit response");
                }
                Err(e) => {
                    self.conn = None;
                    return Err(e);
                }
            };

            if !is_jsonrpc_response(&msg)
                || msg.get("id").and_then(|v| v.as_u64()) != Some(submit_id)
            {
                self.handle_unsolicited(&msg);
                continue;
            }
            if let Some(err) = msg.get("error").filter(|e| !e.is_null()) {
                let err_str = err.to_string();
                eprintln!(
                    "[stratum] share rejected by {}: {err_str}",
                    self.active_endpoint()
                );
                if let Some((old, new)) =
                    self.note_share_outcome(sent_encoding, false, Some(&err_str))
                {
                    eprintln!(
                        "[stratum] 1-share safe downgrade on {}: {} -> {} after share rejection ({err_str})",
                        self.active_endpoint(),
                        old.as_str(),
                        new.as_str()
                    );
                }
                return Ok(false);
            }
            let ok = msg.get("result").and_then(|v| v.as_bool()).unwrap_or(false);
            if let Some((old, new)) = self.note_share_outcome(
                sent_encoding,
                ok,
                (!ok).then_some("pool returned result=false"),
            ) {
                eprintln!(
                    "[stratum] 1-share safe downgrade on {}: {} -> {} after share rejection (result=false)",
                    self.active_endpoint(),
                    old.as_str(),
                    new.as_str()
                );
            }
            return Ok(ok);
        }
    }

    /// Verifies locally (`VerifiedPlainProofV4::verify`), encodes, and submits via `mining.submit`.
    pub fn submit_plain_proof_v4(
        &mut self,
        job: &StratumJob,
        proof: &PlainProofV4,
    ) -> Result<bool> {
        let verified = VerifiedPlainProofV4::verify(
            &job.proposed_header,
            proof.clone(),
            Some(job.share_nbits),
        )
        .context("refusing to submit Stratum proof that failed local verify_plain_proof_v4")?;
        self.submit_verified_plain_proof_v4(job, &verified, None)
    }
}

// ---- Single-Owner Lock-Free Full-Duplex `fp8-stratum-io` Actor ----

/// Outbound share submitted by the off-lock verifier/compressor pool to `fp8-stratum-io`.
pub struct StratumSubmitRequest {
    pub device_idx: i32,
    pub job: StratumJob,
    pub verified: VerifiedPlainProofV4,
    /// Optional pre-encoded `(base64_payload, ResolvedProofEncoding)` computed off the actor thread.
    pub preencoded: Option<(String, ResolvedProofEncoding)>,
}

/// Asynchronous events emitted by `fp8-stratum-io`.
#[derive(Debug, Clone)]
pub enum StratumActorEvent {
    Connected {
        session_id: u64,
        endpoint: String,
        encoding: ResolvedProofEncoding,
        is_primary: bool,
    },
    Disconnected {
        endpoint: String,
        reason: String,
    },
    NewJob(StratumJob),
    ShareOutcome {
        device_idx: i32,
        accepted: bool,
        stale_session: bool,
        reason: Option<String>,
    },
}

struct PendingSubmit {
    device_idx: i32,
    sent_at: Instant,
    sent_encoding: ResolvedProofEncoding,
}

// ---- Sub-millisecond Actor Wakeup (`eventfd` on Linux / self-pipe on Unix) ----

#[cfg(target_os = "linux")]
struct ActorWaker {
    fd: std::os::unix::io::RawFd,
}

#[cfg(target_os = "linux")]
impl ActorWaker {
    fn new() -> io::Result<Self> {
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }

    fn read_fd(&self) -> std::os::unix::io::RawFd {
        self.fd
    }

    fn wake(&self) {
        let one: u64 = 1;
        let _ = unsafe {
            libc::write(
                self.fd,
                (&one as *const u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
    }

    fn drain(&self) {
        let mut val: u64 = 0;
        let _ = unsafe {
            libc::read(
                self.fd,
                (&mut val as *mut u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
    }
}

#[cfg(target_os = "linux")]
impl Drop for ActorWaker {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.fd);
        }
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
struct ActorWaker {
    rfd: std::os::unix::io::RawFd,
    wfd: std::os::unix::io::RawFd,
}

#[cfg(all(unix, not(target_os = "linux")))]
impl ActorWaker {
    fn new() -> io::Result<Self> {
        let mut fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        for &fd in &fds {
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                let fd_flags = libc::fcntl(fd, libc::F_GETFD);
                libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
            }
        }
        Ok(Self {
            rfd: fds[0],
            wfd: fds[1],
        })
    }

    fn read_fd(&self) -> std::os::unix::io::RawFd {
        self.rfd
    }

    fn wake(&self) {
        let b: u8 = 1;
        let _ = unsafe { libc::write(self.wfd, (&b as *const u8).cast::<libc::c_void>(), 1) };
    }

    fn drain(&self) {
        let mut buf = [0u8; 64];
        loop {
            let n =
                unsafe { libc::read(self.rfd, buf.as_mut_ptr().cast::<libc::c_void>(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
impl Drop for ActorWaker {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.rfd);
            libc::close(self.wfd);
        }
    }
}

#[cfg(not(unix))]
struct ActorWaker;

#[cfg(not(unix))]
impl ActorWaker {
    fn new() -> io::Result<Self> {
        Ok(Self)
    }
    fn wake(&self) {}
    fn drain(&self) {}
}

#[cfg(unix)]
fn poll_socket_or_waker(sock_fd: std::os::unix::io::RawFd, waker: &ActorWaker, timeout: Duration) {
    let mut fds = [
        libc::pollfd {
            fd: sock_fd,
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: waker.read_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    let ms = timeout.as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
    let _ = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
}

/// Cloneable submit channel that immediately wakes the `fp8-stratum-io` actor (`< 1 ms`)
/// upon enqueuing an outbound `mining.submit` share.
#[derive(Clone)]
pub struct StratumSubmitSender {
    tx: mpsc::SyncSender<StratumSubmitRequest>,
    waker: Arc<ActorWaker>,
}

impl StratumSubmitSender {
    pub fn send(
        &self,
        req: StratumSubmitRequest,
    ) -> std::result::Result<(), mpsc::SendError<StratumSubmitRequest>> {
        self.tx.send(req)?;
        self.waker.wake();
        Ok(())
    }

    pub fn try_send(
        &self,
        req: StratumSubmitRequest,
    ) -> std::result::Result<(), mpsc::TrySendError<StratumSubmitRequest>> {
        self.tx.try_send(req)?;
        self.waker.wake();
        Ok(())
    }
}

/// Handle to the running lock-free full-duplex `fp8-stratum-io` actor thread.
pub struct StratumActorHandle {
    submit_tx: StratumSubmitSender,
    waker: Arc<ActorWaker>,
    current_encoding: Arc<AtomicU8>,
    current_session_id: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl StratumActorHandle {
    pub fn submit_sender(&self) -> StratumSubmitSender {
        self.submit_tx.clone()
    }

    pub fn wake(&self) {
        self.waker.wake();
    }

    pub fn current_encoding_atomic(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.current_encoding)
    }

    pub fn current_session_id_atomic(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.current_session_id)
    }

    pub fn current_encoding(&self) -> ResolvedProofEncoding {
        ResolvedProofEncoding::from_u8(self.current_encoding.load(Ordering::Acquire))
    }

    pub fn current_session_id(&self) -> u64 {
        self.current_session_id.load(Ordering::Acquire)
    }

    pub fn join(mut self) {
        self.waker.wake();
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn sleep_interruptible_actor(total: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + total;
    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
        let rem = deadline.saturating_duration_since(Instant::now());
        thread::sleep(rem.min(Duration::from_millis(50)));
    }
}

/// Spawns the single-owner full-duplex `fp8-stratum-io` actor thread.
///
/// - Validates endpoints & TLS SPKI pin upfront (failing fast on configuration typos).
/// - Runs startup & reconnect handshakes inside an interruptible jittered exponential backoff loop
///   (`1s..60s`) so boot-time WAN delays never crash the miner.
/// - Drains inbound frames with a `20 ms` read timeout and publishes `NewJob` immediately (`< 1 ms`).
/// - Pipelines outbound `mining.submit` frames via `HashMap<u64, PendingSubmit>` (expiring unacked
///   IDs after `submit_ack_timeout = 15s` without blocking notifies or other shares).
/// - Detects silent stalls (`stall_timeout = 450s`) and probes primary pool recovery in the
///   background every `primary_recovery_interval = 10 min` when on a backup endpoint.
pub fn spawn_stratum_actor<F>(
    cfg: StratumClientConfig,
    stop: Arc<AtomicBool>,
    mut on_event: F,
) -> Result<StratumActorHandle>
where
    F: FnMut(StratumActorEvent) + Send + 'static,
{
    let mut client = StratumV4Client::new(cfg)?;
    let (raw_submit_tx, submit_rx) = mpsc::sync_channel::<StratumSubmitRequest>(64);
    let waker = Arc::new(ActorWaker::new().context("create Stratum actor waker")?);
    let submit_tx = StratumSubmitSender {
        tx: raw_submit_tx,
        waker: Arc::clone(&waker),
    };
    let waker_actor = Arc::clone(&waker);
    let current_encoding = Arc::new(AtomicU8::new(ResolvedProofEncoding::Plain as u8));
    let current_session_id = Arc::new(AtomicU64::new(0));

    let enc_actor = Arc::clone(&current_encoding);
    let sess_actor = Arc::clone(&current_session_id);

    let thread = thread::Builder::new()
        .name("fp8-stratum-io".into())
        .spawn(move || {
            let mut pending_submits: HashMap<u64, PendingSubmit> = HashMap::new();
            let mut backoff_attempt: u32 = 0;
            let mut last_inbound_at = Instant::now();
            let mut last_primary_probe = Instant::now();
            let mut primary_probe_rx: Option<mpsc::Receiver<Option<AuthorizedConn>>> = None;

            let expire_all_pending =
                |pending: &mut HashMap<u64, PendingSubmit>, reason: &str, cb: &mut F| {
                    for (_, ps) in pending.drain() {
                        cb(StratumActorEvent::ShareOutcome {
                            device_idx: ps.device_idx,
                            accepted: false,
                            stale_session: false,
                            reason: Some(reason.to_string()),
                        });
                    }
                };

            while !stop.load(Ordering::Relaxed) {
                // 1. Ensure connected with jittered exponential backoff (including startup).
                if !client.is_connected() {
                    // Drain stale outbound shares while disconnected so verifier queues stay clear.
                    while let Ok(req) = submit_rx.try_recv() {
                        on_event(StratumActorEvent::ShareOutcome {
                            device_idx: req.device_idx,
                            accepted: false,
                            stale_session: true,
                            reason: Some("stratum disconnected".into()),
                        });
                    }

                    match client.ensure_connected_interruptible(Some(&stop)) {
                        Ok(()) if client.dialect_failover.is_some() => {
                            // Refused on its pre-ack notify (Audit L4): try the next endpoint now.
                            let reason = client.take_dialect_failover().unwrap_or_default();
                            let ep = client.active_endpoint().to_string();
                            client.disconnect_and_rotate();
                            on_event(StratumActorEvent::Disconnected { endpoint: ep, reason });
                            continue;
                        }
                        Ok(()) => {
                            backoff_attempt = 0;
                            last_inbound_at = Instant::now();
                            last_primary_probe = Instant::now();
                            primary_probe_rx = None;
                            enc_actor.store(client.resolved_encoding() as u8, Ordering::Release);
                            sess_actor.store(client.session_id(), Ordering::Release);
                            on_event(StratumActorEvent::Connected {
                                session_id: client.session_id(),
                                endpoint: client.active_endpoint().to_string(),
                                encoding: client.resolved_encoding(),
                                is_primary: client.active_index() == 0,
                            });
                            match client.drain_latest_job() {
                                Ok(Some(job)) => on_event(StratumActorEvent::NewJob(job)),
                                Ok(None) => {}
                                Err(e) => eprintln!("[stratum-io] warning: ignoring malformed job after connect: {e:#}"),
                            }
                        }
                        Err(e) => {
                            let delay = reconnect_backoff_with_jitter(backoff_attempt);
                            eprintln!(
                                "[stratum-io] connect failed ({e:#}); retrying in {:.2}s",
                                delay.as_secs_f64()
                            );
                            backoff_attempt = backoff_attempt.saturating_add(1);
                            sleep_interruptible_actor(delay, &stop);
                            continue;
                        }
                    }
                }

                // 2. Background primary-pool recovery probe when mining on a backup pool.
                if client.active_index() != 0
                    && client.parsed_endpoints.len() > 1
                    && !client.dialect_refused[0]
                {
                    if let Some(ref rx) = primary_probe_rx {
                        match rx.try_recv() {
                            Ok(Some(auth)) => {
                                primary_probe_rx = None;
                                expire_all_pending(
                                    &mut pending_submits,
                                    "switched back to recovered primary pool",
                                    &mut on_event,
                                );
                                client.install_authorized(0, auth);
                                last_inbound_at = Instant::now();
                                enc_actor
                                    .store(client.resolved_encoding() as u8, Ordering::Release);
                                sess_actor.store(client.session_id(), Ordering::Release);
                                eprintln!(
                                    "[stratum-io] Primary pool {} recovered — switching back seamlessly",
                                    client.active_endpoint()
                                );
                                on_event(StratumActorEvent::Connected {
                                    session_id: client.session_id(),
                                    endpoint: client.active_endpoint().to_string(),
                                    encoding: client.resolved_encoding(),
                                    is_primary: true,
                                });
                                match client.drain_latest_job() {
                                    Ok(Some(job)) => on_event(StratumActorEvent::NewJob(job)),
                                    Ok(None) => {}
                                    Err(e) => eprintln!("[stratum-io] warning: ignoring malformed job on primary recovery: {e:#}"),
                                }
                            }
                            Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                                primary_probe_rx = None;
                                last_primary_probe = Instant::now();
                            }
                            Err(mpsc::TryRecvError::Empty) => {}
                        }
                    } else if last_primary_probe.elapsed() >= client.cfg.primary_recovery_interval {
                        last_primary_probe = Instant::now();
                        let probe_cfg = client.cfg.clone();
                        let primary_ep = client.parsed_endpoints[0].clone();
                        let auth_id = client.alloc_id();
                        let probe_stop = Arc::clone(&stop);
                        let (ptx, prx) = mpsc::channel();
                        primary_probe_rx = Some(prx);
                        let _ = thread::Builder::new()
                            .name("fp8-stratum-probe".into())
                            .spawn(move || {
                                let res = connect_and_authorize_endpoint(
                                    &probe_cfg,
                                    0,
                                    &primary_ep,
                                    auth_id,
                                    Some(probe_stop.as_ref()),
                                )
                                .ok();
                                let _ = ptx.send(res);
                            });
                    }
                }

                // 3. Drain waker BEFORE draining `submit_rx` so any concurrent `submit_tx.try_send`
                //    after `TryRecvError::Empty` leaves `waker` signaled for `poll(2)` (0 missed wakeups).
                waker_actor.drain();
                let mut disconnected_err: Option<String> = None;
                loop {
                    match submit_rx.try_recv() {
                        Ok(req) => {
                            if req.job.session_id != client.session_id() {
                                on_event(StratumActorEvent::ShareOutcome {
                                    device_idx: req.device_idx,
                                    accepted: false,
                                    stale_session: true,
                                    reason: Some(format!(
                                        "dropped stale-session share (job session {} != active {})",
                                        req.job.session_id,
                                        client.session_id()
                                    )),
                                });
                                continue;
                            }
                            let pre_ref = req
                                .preencoded
                                .as_ref()
                                .map(|(s, enc)| (s.as_str(), *enc));
                            let sent_encoding = client.resolved_encoding();
                            match client.build_submit_frame(&req.job, &req.verified, pre_ref) {
                                Ok((submit_id, frame, max_line_bytes)) => {
                                    let send_res = client
                                        .conn
                                        .as_mut()
                                        .unwrap()
                                        .send_raw_line(&frame, max_line_bytes);
                                    match send_res {
                                        Ok(()) => {
                                            pending_submits.insert(
                                                submit_id,
                                                PendingSubmit {
                                                    device_idx: req.device_idx,
                                                    sent_at: Instant::now(),
                                                    sent_encoding,
                                                },
                                            );
                                        }
                                        Err(e) => {
                                            on_event(StratumActorEvent::ShareOutcome {
                                                device_idx: req.device_idx,
                                                accepted: false,
                                                stale_session: false,
                                                reason: Some(format!("submit write failed: {e:#}")),
                                            });
                                            disconnected_err = Some(format!("{e:#}"));
                                            break;
                                        }
                                    }
                                }
                                Err(e) => {
                                    on_event(StratumActorEvent::ShareOutcome {
                                        device_idx: req.device_idx,
                                        accepted: false,
                                        stale_session: false,
                                        reason: Some(format!("{e:#}")),
                                    });
                                }
                            }
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => break,
                    }
                }

                if let Some(reason) = disconnected_err {
                    let ep = client.active_endpoint().to_string();
                    eprintln!("[stratum-io] write disconnect on {ep}: {reason}");
                    expire_all_pending(&mut pending_submits, &reason, &mut on_event);
                    client.disconnect_and_rotate();
                    on_event(StratumActorEvent::Disconnected {
                        endpoint: ep,
                        reason,
                    });
                    continue;
                }

                // 4. Non-blocking inbound drain + `poll(2)` multiplexing socket readability with
                //    `waker_actor` so outbound `mining.submit` hits the wire in `< 1 ms`.
                let mut read_err: Option<String> = None;
                let mut processed_any = false;
                #[cfg(unix)]
                {
                    let drain_res = client.conn.as_mut().unwrap().drain_nonblocking_step();
                    match drain_res {
                        Ok(_) => {
                            for _ in 0..64 {
                                if stop.load(Ordering::Relaxed) {
                                    break;
                                }
                                let next_msg = client.conn.as_mut().unwrap().pop_buffered_json();
                                match next_msg {
                                    Ok(Some(msg)) => {
                                        processed_any = true;
                                        last_inbound_at = Instant::now();
                                        if is_jsonrpc_response(&msg)
                                            && let Some(id) = msg.get("id").and_then(|v| v.as_u64())
                                            && let Some(ps) = pending_submits.remove(&id)
                                        {
                                            let err_opt = msg.get("error").filter(|e| !e.is_null());
                                            let (accepted, reason) = if let Some(err) = err_opt {
                                                (false, Some(err.to_string()))
                                            } else {
                                                let ok = msg
                                                    .get("result")
                                                    .and_then(|v| v.as_bool())
                                                    .unwrap_or(false);
                                                (ok, (!ok).then(|| "pool returned result=false".to_string()))
                                            };
                                            if let Some((old, new)) = client.note_share_outcome(
                                                ps.sent_encoding,
                                                accepted,
                                                reason.as_deref(),
                                            ) {
                                                enc_actor.store(new as u8, Ordering::Release);
                                                eprintln!(
                                                    "[stratum-io] 1-share safe downgrade on {}: {} -> {} after share rejection ({})",
                                                    client.active_endpoint(),
                                                    old.as_str(),
                                                    new.as_str(),
                                                    reason.as_deref().unwrap_or("rejected")
                                                );
                                            }
                                            on_event(StratumActorEvent::ShareOutcome {
                                                device_idx: ps.device_idx,
                                                accepted,
                                                stale_session: false,
                                                reason,
                                            });
                                        } else {
                                            client.handle_unsolicited(&msg);
                                            if client.dialect_failover.is_some() {
                                                break;
                                            }
                                            match client.drain_latest_job() {
                                                Ok(Some(job)) => on_event(StratumActorEvent::NewJob(job)),
                                                Ok(None) => {}
                                                Err(e) => eprintln!("[stratum-io] warning: ignoring malformed job: {e:#}"),
                                            }
                                        }
                                    }
                                    Ok(None) => break,
                                    Err(e) => {
                                        read_err = Some(format!("{e:#}"));
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            read_err = Some(format!("{e:#}"));
                        }
                    }
                }
                #[cfg(not(unix))]
                {
                    let read_timeout = client.cfg.poll_read_timeout;
                    let poll_deadline = Instant::now() + read_timeout;
                    loop {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        if processed_any && !client.conn.as_ref().unwrap().has_buffered_line() {
                            break;
                        }
                        let res = {
                            let conn = client.conn.as_mut().unwrap();
                            conn.try_read_json(poll_deadline, Some(&stop))
                        };
                        match res {
                            Ok(Some(msg)) => {
                                processed_any = true;
                                last_inbound_at = Instant::now();
                                if is_jsonrpc_response(&msg)
                                    && let Some(id) = msg.get("id").and_then(|v| v.as_u64())
                                    && let Some(ps) = pending_submits.remove(&id)
                                {
                                    let err_opt = msg.get("error").filter(|e| !e.is_null());
                                    let (accepted, reason) = if let Some(err) = err_opt {
                                        (false, Some(err.to_string()))
                                    } else {
                                        let ok = msg
                                            .get("result")
                                            .and_then(|v| v.as_bool())
                                            .unwrap_or(false);
                                        (ok, (!ok).then(|| "pool returned result=false".to_string()))
                                    };
                                    if let Some((old, new)) = client.note_share_outcome(
                                        ps.sent_encoding,
                                        accepted,
                                        reason.as_deref(),
                                    ) {
                                        enc_actor.store(new as u8, Ordering::Release);
                                        eprintln!(
                                            "[stratum-io] 1-share safe downgrade on {}: {} -> {} after share rejection ({})",
                                            client.active_endpoint(),
                                            old.as_str(),
                                            new.as_str(),
                                            reason.as_deref().unwrap_or("rejected")
                                        );
                                    }
                                    on_event(StratumActorEvent::ShareOutcome {
                                        device_idx: ps.device_idx,
                                        accepted,
                                        stale_session: false,
                                        reason,
                                    });
                                } else {
                                    client.handle_unsolicited(&msg);
                                    if client.dialect_failover.is_some() {
                                        break;
                                    }
                                    match client.drain_latest_job() {
                                        Ok(Some(job)) => on_event(StratumActorEvent::NewJob(job)),
                                        Ok(None) => {}
                                        Err(e) => eprintln!("[stratum-io] warning: ignoring malformed job: {e:#}"),
                                    }
                                }
                            }
                            Ok(None) => break,
                            Err(e) => {
                                read_err = Some(format!("{e:#}"));
                                break;
                            }
                        }
                    }
                }

                if let Some(reason) = client.take_dialect_failover() {
                    let ep = client.active_endpoint().to_string();
                    expire_all_pending(&mut pending_submits, &reason, &mut on_event);
                    client.disconnect_and_rotate();
                    on_event(StratumActorEvent::Disconnected {
                        endpoint: ep,
                        reason,
                    });
                    continue;
                }

                if let Some(reason) = read_err {
                    let ep = client.active_endpoint().to_string();
                    eprintln!("[stratum-io] read disconnect on {ep}: {reason}");
                    expire_all_pending(&mut pending_submits, &reason, &mut on_event);
                    client.disconnect_and_rotate();
                    on_event(StratumActorEvent::Disconnected {
                        endpoint: ep,
                        reason,
                    });
                    continue;
                }

                // 5. Expire unacked pending submits after `submit_ack_timeout` (15s) without blocking.
                let ack_timeout = client.cfg.submit_ack_timeout;
                let expired_ids: Vec<u64> = pending_submits
                    .iter()
                    .filter(|(_, ps)| ps.sent_at.elapsed() >= ack_timeout)
                    .map(|(&id, _)| id)
                    .collect();
                for id in expired_ids {
                    if let Some(ps) = pending_submits.remove(&id) {
                        let reason = format!(
                            "share submit id={id} unacked after {}s",
                            ack_timeout.as_secs()
                        );
                        eprintln!("[stratum-io] warning: {reason}");
                        on_event(StratumActorEvent::ShareOutcome {
                            device_idx: ps.device_idx,
                            accepted: false,
                            stale_session: false,
                            reason: Some(reason),
                        });
                    }
                }

                // 6. Stall timeout detection (`--stratum-stall-secs 450`).
                if last_inbound_at.elapsed() >= client.cfg.stall_timeout {
                    let ep = client.active_endpoint().to_string();
                    let reason = format!(
                        "no inbound Stratum frames for {}s (stall timeout)",
                        client.cfg.stall_timeout.as_secs()
                    );
                    eprintln!("[stratum-io] {reason} on {ep}; reconnecting");
                    expire_all_pending(&mut pending_submits, &reason, &mut on_event);
                    client.disconnect_and_rotate();
                    on_event(StratumActorEvent::Disconnected {
                        endpoint: ep,
                        reason,
                    });
                    continue;
                }

                // 7. Sleep in `poll(2)` waiting for either inbound socket bytes OR immediate
                //    outbound share wakeup (`< 1 ms`), skipping sleep if buffered lines remain.
                #[cfg(unix)]
                if !stop.load(Ordering::Relaxed)
                    && !processed_any
                    && !client.conn.as_ref().unwrap().has_buffered_line()
                {
                    let sock_fd = client.conn.as_ref().unwrap().as_raw_fd();
                    poll_socket_or_waker(sock_fd, &waker_actor, client.cfg.poll_read_timeout);
                }
            }
        })
        .context("spawn fp8-stratum-io actor thread")?;

    Ok(StratumActorHandle {
        submit_tx,
        waker,
        current_encoding,
        current_session_id,
        thread: Some(thread),
    })
}

/// `JobSource` adapter wrapping [`StratumV4Client`].
pub struct StratumV4Source {
    client: StratumV4Client,
    active_job: Option<StratumJob>,
    m: u32,
    n: u32,
    k: u32,
    lottery_h: u32,
    lottery_w: u32,
}

impl StratumV4Source {
    pub fn new(
        url: impl Into<String>,
        wallet: impl Into<String>,
        worker: impl Into<String>,
    ) -> Result<Self> {
        let cfg = StratumClientConfig {
            endpoints: vec![url.into()],
            wallet: wallet.into(),
            worker: worker.into(),
            ..Default::default()
        };
        Self::from_config(cfg)
    }

    pub fn from_config(cfg: StratumClientConfig) -> Result<Self> {
        Ok(Self {
            client: StratumV4Client::new(cfg)?,
            active_job: None,
            m: 1024,
            n: 1024,
            k: 2048,
            lottery_h: 16,
            lottery_w: 32,
        })
    }

    pub fn with_geometry(mut self, m: u32, n: u32, k: u32, lottery_h: u32, lottery_w: u32) -> Self {
        self.m = m;
        self.n = n;
        self.k = k;
        self.lottery_h = lottery_h;
        self.lottery_w = lottery_w;
        self
    }

    pub fn client_mut(&mut self) -> &mut StratumV4Client {
        &mut self.client
    }
}

impl JobSource for StratumV4Source {
    fn source_name(&self) -> &'static str {
        "stratum-v4"
    }

    fn poll_job(&mut self) -> Result<Option<MiningJob>> {
        let Some(job) = self.client.poll_job()? else {
            return Ok(None);
        };
        let mapped = MiningJob {
            job_id: job.notify.job_id.clone(),
            proposed_header: job.proposed_header,
            ancestor_header: job.ancestor_header,
            ancestor_chain: job.ancestor_chain.clone(),
            share_nbits: job.share_nbits,
            block_nbits: job.proposed_header.nbits,
            m: self.m,
            n: self.n,
            k: self.k,
            lottery_h: self.lottery_h,
            lottery_w: self.lottery_w,
            nonce_seed: job.b_seed,
        };
        self.active_job = Some(job);
        Ok(Some(mapped))
    }

    fn submit_hit(&mut self, _hit: &ShareHit, proof_bytes: &[u8]) -> Result<bool> {
        let job = self
            .active_job
            .as_ref()
            .ok_or_else(|| anyhow!("no active Stratum job"))?;
        let proof = PlainProofV4::from_bytes(proof_bytes)
            .map_err(|e| anyhow!("invalid PlainProofV4 bytes: {e:#}"))?;
        self.client.submit_plain_proof_v4(job, &proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, BufWriter};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
    use zk_pow::v4::api::{
        plain_proof::PlainProofV4,
        primitives::{BlockHeader, IncompleteBlockHeader, Sides},
        public_params::{CommonParams, Device, HashId, Quant},
    };

    fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[allow(non_snake_case)]
    fn OperandParamsLike(
        num_rows: u32,
        tile_size: u32,
    ) -> zk_pow::v4::api::public_params::OperandParams {
        zk_pow::v4::api::public_params::OperandParams {
            num_rows,
            hash_id: HashId::Blake3Chunk1024,
            tile_size,
        }
    }

    fn test_headers() -> (
        BlockHeader,
        BlockHeader,
        IncompleteBlockHeader,
        BlockHeader,
        IncompleteBlockHeader,
    ) {
        let hdr_a = BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block: [0x11; 32],
                merkle_root: [0x22; 32],
                timestamp: 1_770_000_000,
                nbits: 0x1e02_0000,
            },
            proof_commitment: [0x33; 32],
        };
        let hdr_b = BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block: hdr_a.block_hash(),
                merkle_root: [0x44; 32],
                timestamp: 1_770_000_194,
                nbits: 0x1e02_0000,
            },
            proof_commitment: [0x55; 32],
        };
        let proposed1 = IncompleteBlockHeader {
            version: 4,
            prev_block: hdr_b.block_hash(),
            merkle_root: [0x66; 32],
            timestamp: 1_770_000_388,
            nbits: 0x1e02_0000,
        };
        let hdr_c = BlockHeader {
            incomplete: proposed1,
            proof_commitment: [0x77; 32],
        };
        let proposed3 = IncompleteBlockHeader {
            version: 4,
            prev_block: hdr_c.block_hash(),
            merkle_root: [0x88; 32],
            timestamp: 1_770_000_582,
            nbits: 0x1e02_0000,
        };
        (hdr_a, hdr_b, proposed1, hdr_c, proposed3)
    }

    #[test]
    fn endpoint_parser_supports_tcp_tls_ssl_and_ipv6() {
        let p1 = parse_stratum_endpoint("stratum+ssl://prl.pool.example:3334").unwrap();
        assert!(p1.use_tls);
        assert_eq!(p1.host, "prl.pool.example");
        assert_eq!(p1.port, 3334);

        let p2 = parse_stratum_endpoint("stratum+tls://[::1]:4443").unwrap();
        assert!(p2.use_tls);
        assert_eq!(p2.host, "::1");
        assert_eq!(p2.port, 4443);
        assert_eq!(p2.socket_addr_str(), "[::1]:4443");

        let p3 = parse_stratum_endpoint("stratum+tcp://127.0.0.1:3333").unwrap();
        assert!(!p3.use_tls);
        assert_eq!(p3.host, "127.0.0.1");
        assert_eq!(p3.port, 3333);

        assert!(parse_stratum_endpoint("http://bad:1234").is_err());
    }

    #[test]
    fn gzip_and_zstd_roundtrip_and_compression_ratio_under_limit() {
        let pa: [i8; 16] = [
            16, -8, 4, -24, 8, 32, -16, 2, 24, 16, -4, 8, -32, -2, 8, -16,
        ];
        let mut payload = Vec::with_capacity(340 * 1024);
        for blk in 0u64..((330 * 1024) / 16) {
            let mask = (blk.wrapping_mul(2654435761) >> 28) & 0xF;
            for (i, &v) in pa.iter().enumerate() {
                let sign = if ((mask >> (i / 4)) & 1) != 0 { -1 } else { 1 };
                payload.push((v * sign) as u8);
            }
        }
        for _ in 0..5120 {
            payload.extend_from_slice(&0x3F80u16.to_le_bytes());
        }

        let gz = gzip_compress(&payload);
        assert_eq!(gzip_decompress(&gz).unwrap(), payload);
        assert!(
            gz.len() < payload.len() / 4,
            "expected strong flate2 gzip compression, got {} -> {}",
            payload.len(),
            gz.len()
        );

        let zst = zstd_compress(&payload).unwrap();
        assert_eq!(zstd_decompress(&zst).unwrap(), payload);
        assert!(
            zst.len() < payload.len() / 6,
            "expected strong zstd level-3 compression, got {} -> {}",
            payload.len(),
            zst.len()
        );

        assert_eq!(
            gzip_decompress(&gzip_compress(&[])).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            zstd_decompress(&zstd_compress(&[]).unwrap()).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn compact_floor_never_loosens_kryptex_or_herominers_targets() {
        let two_224 = U256::from(1u8) << 224;
        let herominers_num = U256::from(0xFFFFu32) << 208;
        let diffs = [1u64, 1024, 888_888, 2_097_152, 16_777_216, 1_000_000_000];

        let mut test_targets = vec![
            U256::zero(),
            U256::from(1u64),
            U256::from(0x7Fu64),
            U256::from(0x80u64),
            U256::from(0x0080_0000u64),
            U256::MAX,
        ];
        for d in diffs {
            test_targets.push((two_224 / d) - U256::from(1u8));
            test_targets.push(herominers_num / d);
            test_targets.push(difficulty_to_target(d as f64).unwrap());
        }

        for t in test_targets {
            let nbits = compact_floor(t);
            let decoded = nbits_to_difficulty(nbits);
            assert!(
                decoded <= t,
                "compact_floor({t:#x}) -> {nbits:#010x} -> {decoded:#x} exceeded target!"
            );
            if !t.is_zero() {
                assert!(
                    !decoded.is_zero(),
                    "non-zero target produced zero decoded difficulty"
                );
            }
        }
    }

    #[test]
    fn tcp_loopback_handshake_preack_notify_ancestry_and_failover() {
        let (hdr_a, hdr_b, proposed1, hdr_c, proposed3) = test_headers();
        let ancestors_1 = vec![hex_encode(&hdr_b.to_bytes()), hex_encode(&hdr_a.to_bytes())];
        let ancestors_3 = vec![
            hex_encode(&hdr_c.to_bytes()),
            hex_encode(&hdr_b.to_bytes()),
            hex_encode(&hdr_a.to_bytes()),
        ];

        let dead_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_addr = dead_listener.local_addr().unwrap();
        drop(dead_listener);

        let pool_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let pool_addr = pool_listener.local_addr().unwrap();

        let target_hex = "0000ffff00000000000000000000000000000000000000000000000000000000";
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let server_handle = thread::spawn(move || {
            let (stream, _) = pool_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);

            let mut auth_line = String::new();
            reader.read_line(&mut auth_line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&auth_line).unwrap();
            assert_eq!(auth["method"].as_str(), Some("mining.authorize"));
            assert_eq!(auth["params"]["pass"].as_str(), Some("mode=pplns"));
            assert_eq!(auth["params"]["password"].as_str(), Some("mode=pplns"));
            assert_eq!(auth["params"]["type"].as_str(), Some("v2"));

            // Suprnova quirk: push mining.notify BEFORE sending mining.authorize ack!
            let n1 = serde_json::json!({
                "id": null,
                "method": "mining.notify",
                "params": {
                    "job_id": "job_1",
                    "header": hex_encode(&proposed1.to_bytes()),
                    "target": target_hex,
                    "height": 150283,
                    "cert_version": 4,
                    "ancestor_headers": ancestors_1
                }
            });
            writeln!(writer, "{n1}").unwrap();
            let reconn = serde_json::json!({"id": null, "method": "client.reconnect", "params": ["evil.host", 9999, 0]});
            writeln!(writer, "{reconn}").unwrap();

            let ack =
                serde_json::json!({"id": auth["id"], "result": true, "type": "v2", "error": null});
            writeln!(writer, "{ack}").unwrap();
            writer.flush().unwrap();

            let n2 = serde_json::json!({
                "id": null,
                "method": "mining.notify",
                "params": {
                    "job_id": "job_2",
                    "header": hex_encode(&proposed3.to_bytes()),
                    "target": target_hex,
                    "height": 150284,
                    "cert_version": 4,
                    "ancestor_headers": ancestors_3
                }
            });
            writeln!(writer, "{n2}").unwrap();
            writer.flush().unwrap();

            let _ = done_rx.recv();
        });

        let cfg = StratumClientConfig {
            endpoints: vec![
                format!("stratum+tcp://{dead_addr}"),
                format!("stratum+tcp://{pool_addr}"),
            ],
            wallet: "bc1qtestwallet".into(),
            worker: "rig5090".into(),
            password: "mode=pplns".into(),
            connect_timeout: Duration::from_millis(500),
            io_timeout: Duration::from_secs(2),
            poll_read_timeout: Duration::from_millis(50),
            ..Default::default()
        };
        let mut client = StratumV4Client::new(cfg).unwrap();
        client.ensure_connected().unwrap();
        assert_eq!(
            client.active_endpoint(),
            &format!("stratum+tcp://{pool_addr}")
        );
        assert!(client.is_gzip_negotiated());
        assert_eq!(client.session_id(), 1);

        let job1 = client
            .poll_job()
            .unwrap()
            .expect("expected job from pre-ack or second notify");
        assert_eq!(job1.session_id, 1);
        let _ = done_tx.send(());

        let dummy_cached = Some(hdr_b);
        let notify2 = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_2",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "height": 150284,
            "cert_version": 4,
            "ancestor_headers": [
                hex_encode(&hdr_c.to_bytes()),
                hex_encode(&hdr_b.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
            ]
        }))
        .unwrap();
        let (sel, chain, reused) = notify2.select_ancestor(dummy_cached.as_ref()).unwrap();
        assert!(reused);
        assert_eq!(sel.to_bytes(), hdr_b.to_bytes());
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].to_bytes(), hdr_c.to_bytes());

        let empty_mp = |sz: usize| {
            MatrixMerkleProof::new(vec![vec![0u8; sz]], vec![0], vec![0], 1, [0u8; 32], vec![])
        };
        let dummy_proof = PlainProofV4 {
            job: zk_pow::v4::api::public_params::JobParams {
                ancestor_header: hdr_b,
                common: CommonParams {
                    k: 1024,
                    r: 32,
                    quant: Quant::Fp8E4M3Prequant,
                    device: Device::B200,
                },
                operands: Sides {
                    a: OperandParamsLike(128, 16),
                    b: OperandParamsLike(128, 32),
                },
                moe: None,
            },
            ancestor_chain: vec![],
            values: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            scales: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            moe_witness: None,
        };
        let gz_dummy = gzip_compress(&dummy_proof.to_bytes().unwrap());
        assert!(gzip_decompress(&gz_dummy).is_ok());
        server_handle.join().unwrap();
    }

    #[test]
    fn tls_spki_pinning_accepts_matching_pin_and_rejects_mismatch() {
        let cert_key = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let cert_der = rustls_pki_types::CertificateDer::from(cert_key.cert.der().to_vec());
        let key_der =
            rustls_pki_types::PrivateKeyDer::try_from(cert_key.signing_key.serialize_der())
                .unwrap();
        let good_pin = spki_sha256_b64(cert_der.as_ref()).unwrap();
        let bad_pin = BASE64.encode([0xAAu8; 32]);

        let server_cfg = Arc::new(
            rustls::ServerConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .unwrap(),
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];

        let srv = thread::spawn(move || {
            // Serve 2 connections: 1st rejected by client bad SPKI pin, 2nd accepted with good pin.
            for idx in 0..2 {
                let (tcp, _) = listener.accept().unwrap();
                let _ = tcp.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = tcp.set_write_timeout(Some(Duration::from_secs(3)));
                let sc = rustls::ServerConnection::new(Arc::clone(&server_cfg)).unwrap();
                let mut tls_stream = rustls::StreamOwned::new(sc, tcp);

                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                let mut got_line = false;
                while let Ok(n) = tls_stream.read(&mut byte) {
                    if n == 0 {
                        break;
                    }
                    buf.push(byte[0]);
                    if byte[0] == b'\n' {
                        got_line = true;
                        break;
                    }
                }
                if idx == 0 {
                    assert!(
                        !got_line,
                        "bad SPKI pin must abort TLS handshake before authorize"
                    );
                    continue;
                }
                let auth: serde_json::Value = serde_json::from_slice(&buf).unwrap();
                let ack = serde_json::json!({
                    "id": auth["id"],
                    "result": true,
                    "encoding": "zstd",
                    "error": null
                });
                let notify = serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "tls_job_1",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                });
                writeln!(tls_stream, "{ack}").unwrap();
                writeln!(tls_stream, "{notify}").unwrap();
                tls_stream.flush().unwrap();
            }
        });

        let url = format!("stratum+ssl://localhost:{port}");

        // 1. Wrong SPKI pin must fail TLS handshake cleanly.
        let mut bad_client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec![url.clone()],
            wallet: "bc1qtest".into(),
            tls_spki_pin: Some(bad_pin),
            connect_timeout: Duration::from_secs(2),
            io_timeout: Duration::from_secs(2),
            ..Default::default()
        })
        .unwrap();
        assert!(bad_client.ensure_connected().is_err());

        // 2. Exact SPKI pin succeeds and auto-negotiates zstd (`plain_proof_zst`).
        let mut good_client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec![url],
            wallet: "bc1qtest".into(),
            tls_spki_pin: Some(format!("sha256//{good_pin}")),
            connect_timeout: Duration::from_secs(2),
            io_timeout: Duration::from_secs(2),
            poll_read_timeout: Duration::from_millis(50),
            ..Default::default()
        })
        .unwrap();
        good_client.ensure_connected().unwrap();
        assert_eq!(good_client.resolved_encoding(), ResolvedProofEncoding::Zstd);
        let job = good_client.poll_job().unwrap().expect("expected TLS job");
        assert_eq!(job.notify.job_id, "tls_job_1");
        srv.join().unwrap();
    }

    #[test]
    fn actor_handles_set_target_set_difficulty_nbits_dedup_and_primary_recovery() {
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];

        // Primary starts dead (listening socket created AFTER failover to test 10-min recovery probe).
        let primary_probe_bind = TcpListener::bind("127.0.0.1:0").unwrap();
        let primary_addr = primary_probe_bind.local_addr().unwrap();
        drop(primary_probe_bind);

        let backup_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backup_addr = backup_listener.local_addr().unwrap();

        let (backup_ready_tx, backup_ready_rx) = mpsc::channel::<()>();
        let (stop_srv_tx, stop_srv_rx) = mpsc::channel::<()>();
        let anc_backup = ancestors.clone();
        let backup_srv = thread::spawn(move || {
            let (stream, _) = backup_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({"id": auth["id"], "result": true, "type": "v2", "error": null})
            )
            .unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "backup_job",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": anc_backup
                    }
                })
            )
            .unwrap();
            writer.flush().unwrap();

            // Standalone mining.set_target MUST update and re-emit the job (same job_id + header, new share_nbits!).
            thread::sleep(Duration::from_millis(40));
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.set_target",
                    "params": ["00000fff00000000000000000000000000000000000000000000000000000000"]
                })
            )
            .unwrap();
            writer.flush().unwrap();

            // Standalone mining.set_difficulty MUST also update and re-emit!
            thread::sleep(Duration::from_millis(40));
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.set_difficulty",
                    "params": [4096]
                })
            )
            .unwrap();
            writer.flush().unwrap();

            let _ = backup_ready_tx.send(());
            let _ = stop_srv_rx.recv();
        });

        let events = Arc::new(Mutex::new(Vec::<StratumActorEvent>::new()));
        let ev_clone = Arc::clone(&events);
        let stop = Arc::new(AtomicBool::new(false));

        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![
                    format!("stratum+tcp://{primary_addr}"),
                    format!("stratum+tcp://{backup_addr}"),
                ],
                wallet: "bc1qtest".into(),
                worker: "rig0".into(),
                connect_timeout: Duration::from_millis(300),
                io_timeout: Duration::from_secs(2),
                poll_read_timeout: Duration::from_millis(20),
                submit_ack_timeout: Duration::from_millis(200),
                stall_timeout: Duration::from_secs(30),
                primary_recovery_interval: Duration::from_millis(250),
                ..Default::default()
            },
            Arc::clone(&stop),
            move |ev| {
                ev_clone.lock().unwrap().push(ev);
            },
        )
        .unwrap();

        backup_ready_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("backup pool served notify + set_target + set_difficulty");

        // Wait until the 3 distinct jobs (initial notify + set_target + set_difficulty) are published.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let job_cnt = events
                .lock()
                .unwrap()
                .iter()
                .filter(|e| matches!(e, StratumActorEvent::NewJob(_)))
                .count();
            if job_cnt >= 3 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        // Verify all 3 jobs arrived with distinct share_nbits on session 1!
        {
            let guard = events.lock().unwrap();
            let jobs: Vec<&StratumJob> = guard
                .iter()
                .filter_map(|e| match e {
                    StratumActorEvent::NewJob(j) => Some(j),
                    _ => None,
                })
                .collect();
            assert!(
                jobs.len() >= 3,
                "expected >= 3 jobs (notify + set_target + set_difficulty), got {}",
                jobs.len()
            );
            assert_ne!(jobs[0].share_nbits, jobs[1].share_nbits);
            assert_ne!(jobs[1].share_nbits, jobs[2].share_nbits);
            assert!(!jobs[1].notify.clean_jobs);
            assert!(!jobs[2].notify.clean_jobs);
            assert_eq!(jobs[0].session_id, 1);
        }

        // Now bring the primary pool online and verify seamless background recovery back to primary!
        let primary_listener = TcpListener::bind(primary_addr).unwrap();
        let primary_srv = thread::spawn(move || {
            let (stream, _) = primary_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({"id": auth["id"], "result": true, "type": "v2", "error": null})
            )
            .unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "primary_recovered_job",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                })
            )
            .unwrap();
            writer.flush().unwrap();
            thread::sleep(Duration::from_millis(200));
        });

        let rec_deadline = Instant::now() + Duration::from_secs(3);
        let mut recovered = false;
        while Instant::now() < rec_deadline {
            if events.lock().unwrap().iter().any(|e| {
                matches!(
                    e,
                    StratumActorEvent::Connected {
                        is_primary: true,
                        session_id,
                        ..
                    } if *session_id >= 2
                )
            }) {
                recovered = true;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(
            recovered,
            "expected background primary-pool recovery probe to switch back to primary"
        );
        assert!(actor.current_session_id() >= 2);

        stop.store(true, Ordering::SeqCst);
        let _ = stop_srv_tx.send(());
        actor.join();
        backup_srv.join().unwrap();
        primary_srv.join().unwrap();
    }

    #[test]
    fn auto_encoding_detects_herominers_zstd_v2_gzip_and_1mib_plain_cap() {
        let cfg_auto = StratumClientConfig {
            endpoints: vec!["stratum+ssl://pearl.herominers.com:1199".into()],
            wallet: "bc1qtest".into(),
            proof_encoding: ProofEncoding::Auto,
            ..Default::default()
        };
        let hero_ep = parse_stratum_endpoint("stratum+ssl://pearl.herominers.com:1199").unwrap();
        let plain_ep = parse_stratum_endpoint("stratum+tcp://pool.example.com:3333").unwrap();

        let ack_basic = serde_json::json!({"id": 1, "result": true, "error": null});
        let ack_v2 = serde_json::json!({"id": 1, "result": true, "type": "v2", "error": null});

        assert_eq!(
            resolve_encoding_from_auth(&cfg_auto, &hero_ep, &ack_basic),
            ResolvedProofEncoding::Zstd
        );
        assert_eq!(
            ResolvedProofEncoding::Zstd.default_proof_field(),
            "plain_proof_zst"
        );
        assert_eq!(
            resolve_encoding_from_auth(&cfg_auto, &plain_ep, &ack_v2),
            ResolvedProofEncoding::Gzip
        );
        assert_eq!(
            resolve_encoding_from_auth(&cfg_auto, &plain_ep, &ack_basic),
            ResolvedProofEncoding::Plain
        );
        assert_eq!(ResolvedProofEncoding::Plain.max_line_bytes(), 1024 * 1024);
        assert_eq!(ResolvedProofEncoding::Gzip.max_line_bytes(), 256 * 1024);
        assert_eq!(ResolvedProofEncoding::Zstd.max_line_bytes(), 256 * 1024);
    }

    /// Audit L4: a positional notify requests a failover only while another endpoint is still
    /// usable; with no backup (or every backup refused too) the client stays and only logs.
    #[test]
    fn positional_v1_notify_fails_over_only_when_a_usable_backup_exists() {
        let positional = serde_json::json!({
            "id": null,
            "method": "mining.notify",
            "params": ["job1", "prevhash", "cb1", "cb2", [], "20000000", "1d00ffff", "6650a8f0", true, 4]
        });
        let cfg = |eps: Vec<&str>| StratumClientConfig {
            endpoints: eps.into_iter().map(String::from).collect(),
            wallet: "bc1qtest".into(),
            ..Default::default()
        };

        let mut solo = StratumV4Client::new(cfg(vec!["stratum+tcp://127.0.0.1:3333"])).unwrap();
        solo.handle_unsolicited(&positional);
        assert!(solo.dialect_refused[0]);
        assert_eq!(solo.take_dialect_failover(), None);

        let mut duo = StratumV4Client::new(cfg(vec![
            "stratum+tcp://127.0.0.1:3333",
            "stratum+tcp://127.0.0.1:3334",
        ]))
        .unwrap();
        duo.handle_unsolicited(&positional);
        let reason = duo
            .take_dialect_failover()
            .expect("backup exists: fail over now");
        assert!(reason.contains("pearl-gateway"), "{reason}");
        duo.disconnect_and_rotate();
        assert_eq!(duo.active_index(), 1);
        // The backup refuses too: nothing usable is left, so stay put.
        duo.handle_unsolicited(&positional);
        assert_eq!(duo.take_dialect_failover(), None);
        assert!(duo.dialect_refused.iter().all(|&r| r));
    }

    /// Audit L4: a primary that speaks classic positional Stratum v1 (pearl-gateway pool mode)
    /// is refused; with a backup configured the actor fails over at once instead of sitting on
    /// the incompatible primary until the 450 s stall timeout.
    #[test]
    fn actor_fails_over_at_once_when_primary_sends_positional_v1_notify() {
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];
        let serve = |listener: TcpListener, notify: serde_json::Value| {
            thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = BufWriter::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": auth["id"], "result": true, "error": null})
                )
                .unwrap();
                writeln!(writer, "{notify}").unwrap();
                writer.flush().unwrap();
                // Keep the socket open and silent (well under the stall timeout).
                thread::sleep(Duration::from_millis(2500));
            })
        };
        let primary = TcpListener::bind("127.0.0.1:0").unwrap();
        let backup = TcpListener::bind("127.0.0.1:0").unwrap();
        let (p_addr, b_addr) = (primary.local_addr().unwrap(), backup.local_addr().unwrap());
        let positional = serde_json::json!({
            "id": null,
            "method": "mining.notify",
            "params": ["job1", "prevhash", "cb1", "cb2", [], "20000000", "1d00ffff", "6650a8f0", true, 4]
        });
        let plain = serde_json::json!({
            "id": null,
            "method": "mining.notify",
            "params": {
                "job_id": "backup_job",
                "header": hex_encode(&proposed1.to_bytes()),
                "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                "cert_version": 4,
                "ancestor_headers": ancestors
            }
        });
        let p_srv = serve(primary, positional);
        let b_srv = serve(backup, plain);

        let events = Arc::new(Mutex::new(Vec::<StratumActorEvent>::new()));
        let ev_clone = Arc::clone(&events);
        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![
                    format!("stratum+tcp://{p_addr}"),
                    format!("stratum+tcp://{b_addr}"),
                ],
                wallet: "bc1qtest".into(),
                connect_timeout: Duration::from_secs(1),
                io_timeout: Duration::from_secs(2),
                poll_read_timeout: Duration::from_millis(20),
                ..Default::default()
            },
            Arc::clone(&stop),
            move |ev| ev_clone.lock().unwrap().push(ev),
        )
        .unwrap();

        let deadline = Instant::now() + Duration::from_millis(1500);
        let backup_job = |evs: &[StratumActorEvent]| {
            evs.iter().any(
                |e| matches!(e, StratumActorEvent::NewJob(j) if j.notify.job_id == "backup_job"),
            )
        };
        while Instant::now() < deadline && !backup_job(&events.lock().unwrap()) {
            thread::sleep(Duration::from_millis(20));
        }
        stop.store(true, Ordering::SeqCst);
        actor.join();
        let evs = events.lock().unwrap();
        assert!(
            backup_job(&evs),
            "expected an immediate failover to the backup pool: {evs:?}"
        );
        assert!(evs.iter().any(|e| matches!(
            e,
            StratumActorEvent::Disconnected { reason, .. } if reason.contains("pearl-gateway")
        )));
        drop(evs);
        p_srv.join().unwrap();
        b_srv.join().unwrap();
    }

    #[test]
    fn actor_stall_timeout_reconnects_cleanly() {
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = thread::spawn(move || {
            for conn_num in 0..2u32 {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = BufWriter::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": auth["id"], "result": true, "type": "v2", "error": null})
                )
                .unwrap();
                if conn_num == 1 {
                    writeln!(
                        writer,
                        "{}",
                        serde_json::json!({
                            "id": null,
                            "method": "mining.notify",
                            "params": {
                                "job_id": "after_stall",
                                "header": hex_encode(&proposed1.to_bytes()),
                                "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                                "cert_version": 4,
                                "ancestor_headers": ancestors
                            }
                        })
                    )
                    .unwrap();
                }
                writer.flush().unwrap();
                // Hold connection silent past stall_timeout on conn 0 so actor triggers stall reconnect!
                thread::sleep(Duration::from_millis(350));
            }
        });

        let events = Arc::new(Mutex::new(Vec::<StratumActorEvent>::new()));
        let ev_clone = Arc::clone(&events);
        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![format!("stratum+tcp://{addr}")],
                wallet: "bc1qtest".into(),
                connect_timeout: Duration::from_secs(1),
                io_timeout: Duration::from_secs(2),
                poll_read_timeout: Duration::from_millis(20),
                stall_timeout: Duration::from_millis(180),
                ..Default::default()
            },
            Arc::clone(&stop),
            move |ev| {
                ev_clone.lock().unwrap().push(ev);
            },
        )
        .unwrap();

        let deadline = Instant::now() + Duration::from_secs(4);
        let mut saw_session_2 = false;
        while Instant::now() < deadline {
            if actor.current_session_id() >= 2 {
                saw_session_2 = true;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(
            saw_session_2,
            "expected stall timeout to reconnect and increment session_id to >= 2"
        );
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            StratumActorEvent::Disconnected { reason, .. } if reason.contains("stall")
        )));

        stop.store(true, Ordering::SeqCst);
        actor.join();
        srv.join().unwrap();
    }

    #[test]
    fn m1_slow_drip_peer_respects_total_io_deadline_and_stop() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);

        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let mut req = [0u8; 256];
                let _ = stream.read(&mut req);
                // Drip 1 byte every 25ms with no newline so per-read timeout never fires on its own.
                while !srv_stop_c.load(Ordering::Relaxed) {
                    if stream.write_all(b" ").is_err() || stream.flush().is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
        });

        // 1. Synchronous ensure_connected must fail within overall io_timeout.
        let mut client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec![format!("stratum+tcp://{addr}")],
            wallet: "bc1qtest".into(),
            connect_timeout: Duration::from_secs(1),
            io_timeout: Duration::from_millis(350),
            ..Default::default()
        })
        .unwrap();
        let t0 = Instant::now();
        let err = client.ensure_connected().unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "slow-drip peer exceeded overall io_timeout deadline: {:?} ({err:#})",
            t0.elapsed()
        );

        // 2. Full-duplex actor must exit promptly when `stop` is raised even while peer drips bytes.
        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![format!("stratum+tcp://{addr}")],
                wallet: "bc1qtest".into(),
                connect_timeout: Duration::from_secs(1),
                io_timeout: Duration::from_secs(5),
                ..Default::default()
            },
            Arc::clone(&stop),
            |_| {},
        )
        .unwrap();
        thread::sleep(Duration::from_millis(120));
        let t_stop = Instant::now();
        stop.store(true, Ordering::SeqCst);
        actor.join();
        assert!(
            t_stop.elapsed() < Duration::from_millis(1500),
            "actor shutdown stalled on slow-drip peer: {:?}",
            t_stop.elapsed()
        );

        srv_stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        srv.join().unwrap();
    }

    #[test]
    fn m2_server_request_with_colliding_id_is_not_consumed_as_response() {
        assert!(!is_jsonrpc_response(&serde_json::json!({
            "id": 7,
            "method": "mining.notify",
            "params": {}
        })));
        assert!(is_jsonrpc_response(&serde_json::json!({
            "id": 7,
            "result": true,
            "error": null
        })));
        assert!(is_jsonrpc_response(&serde_json::json!({
            "id": 7,
            "method": null,
            "result": true,
            "error": null
        })));

        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);

            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
            let auth_id = auth["id"].clone();

            // Send a server-initiated mining.notify whose JSON-RPC `id` collides with our authorize request!
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": auth_id,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "job-m2-collide",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                })
            )
            .unwrap();
            // Follow with the real authorize response (no `method` field).
            writeln!(
                writer,
                "{}",
                serde_json::json!({"id": auth_id, "result": true, "type": "v2", "error": null})
            )
            .unwrap();
            writer.flush().unwrap();
            thread::sleep(Duration::from_millis(150));
        });

        let mut client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec![format!("stratum+tcp://{addr}")],
            wallet: "bc1qtest".into(),
            connect_timeout: Duration::from_secs(1),
            io_timeout: Duration::from_secs(2),
            poll_read_timeout: Duration::from_millis(50),
            ..Default::default()
        })
        .unwrap();
        client.ensure_connected().unwrap();
        let job = client
            .poll_job()
            .unwrap()
            .expect("colliding-id mining.notify should be queued and returned as job");
        assert_eq!(job.notify.job_id, "job-m2-collide");
        srv.join().unwrap();
    }

    #[test]
    fn m6_per_endpoint_tls_and_credentials_isolated_and_non_tls_pin_rejected() {
        let valid_pin = format!("sha256//{}", BASE64.encode([0x42u8; 32]));
        let cfg = StratumClientConfig {
            endpoints: vec![
                "stratum+ssl://primary.example.com:3443".into(),
                "stratum+ssl://backup.example.com:3443".into(),
            ],
            endpoint_overrides: vec![
                StratumEndpointSettings {
                    wallet: Some("prl1primary".into()),
                    worker: Some("rigA".into()),
                    password: Some("secret0".into()),
                    proof_encoding: Some(ProofEncoding::Zstd),
                    tls_spki_pin: Some(valid_pin.clone()),
                    tls_insecure: Some(false),
                },
                StratumEndpointSettings {
                    wallet: Some("prl1backup".into()),
                    worker: Some("rigB".into()),
                    password: None,
                    proof_encoding: None,
                    tls_spki_pin: None,
                    tls_insecure: Some(true),
                },
            ],
            wallet: "prl1default".into(),
            worker: "fp8-rig".into(),
            password: "x".into(),
            proof_encoding: ProofEncoding::Auto,
            tls_spki_pin: None,
            tls_insecure: false,
            ..Default::default()
        };
        assert!(cfg.validate().is_ok());
        assert!(!cfg.tls_options_for(0).insecure);
        assert_eq!(
            cfg.tls_options_for(0).spki_pin.as_deref(),
            Some(valid_pin.as_str())
        );
        assert!(cfg.tls_options_for(1).insecure);
        assert!(cfg.tls_options_for(1).spki_pin.is_none());
        assert_eq!(cfg.wallet_for(0), "prl1primary");
        assert_eq!(cfg.worker_for(0), "rigA");
        assert_eq!(cfg.password_for(0), "secret0");
        assert_eq!(cfg.proof_encoding_for(0), ProofEncoding::Zstd);
        assert_eq!(cfg.wallet_for(1), "prl1backup");
        assert_eq!(cfg.worker_for(1), "rigB");
        assert_eq!(cfg.password_for(1), "x");
        assert_eq!(cfg.proof_encoding_for(1), ProofEncoding::Auto);

        // Pin on plain TCP must be rejected.
        let bad_pin_tcp = StratumClientConfig {
            endpoints: vec!["stratum+tcp://127.0.0.1:3333".into()],
            wallet: "prl1test".into(),
            tls_spki_pin: Some(valid_pin),
            ..Default::default()
        };
        assert!(bad_pin_tcp.validate().is_err());

        // tls_insecure on plain TCP must be rejected.
        let bad_insecure_tcp = StratumClientConfig {
            endpoints: vec!["stratum+tcp://127.0.0.1:3333".into()],
            wallet: "prl1test".into(),
            tls_insecure: true,
            ..Default::default()
        };
        assert!(bad_insecure_tcp.validate().is_err());
    }

    #[test]
    fn l14_decompression_bomb_rejected_by_8mib_cap() {
        let payload = vec![0u8; MAX_DECOMPRESSED_PROOF_BYTES + 4096];
        let gz = gzip_compress(&payload);
        assert!(gzip_decompress(&gz).is_err());
        let zst = zstd_compress(&payload).unwrap();
        assert!(zstd_decompress(&zst).is_err());
    }

    #[test]
    fn m1_tls_handshake_slow_drip_respects_deadline_and_stop() {
        // Peer answers the ClientHello with a TLS record header announcing a 16 KiB handshake
        // record, then drips the body one byte at a time so no single socket read ever times out.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);
        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let mut hello = [0u8; 4096];
                let _ = stream.read(&mut hello);
                if stream.write_all(&[0x16, 0x03, 0x03, 0x40, 0x00]).is_err() {
                    continue;
                }
                while !srv_stop_c.load(Ordering::Relaxed) {
                    if stream.write_all(&[0u8]).is_err() || stream.flush().is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
        });

        let ep = parse_stratum_endpoint(&format!("stratum+ssl://{addr}")).unwrap();
        let opts = TlsOptions {
            spki_pin: None,
            insecure: true,
        };

        // 1. No stop flag: the handshake must give up at the overall `io_timeout` deadline.
        let t0 = Instant::now();
        let res = StratumStream::connect_interruptible(
            &ep,
            Duration::from_secs(1),
            Duration::from_millis(400),
            &opts,
            None,
        );
        assert!(res.is_err(), "dripped TLS handshake must not succeed");
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "TLS handshake ignored its overall deadline: {:?}",
            t0.elapsed()
        );

        // 2. With a stop flag: the handshake must abort promptly once `stop` is raised.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let raiser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(150));
            stop_c.store(true, Ordering::SeqCst);
        });
        let t1 = Instant::now();
        let res = StratumStream::connect_interruptible(
            &ep,
            Duration::from_secs(1),
            Duration::from_secs(30),
            &opts,
            Some(stop.as_ref()),
        );
        assert!(res.is_err(), "dripped TLS handshake must not succeed");
        assert!(
            t1.elapsed() < Duration::from_millis(1500),
            "TLS handshake ignored the stop flag: {:?}",
            t1.elapsed()
        );
        raiser.join().unwrap();

        srv_stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        srv.join().unwrap();
    }

    #[test]
    fn m1_tls_partial_record_drip_does_not_pin_actor_shutdown() {
        let cert_key = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let cert_der = rustls_pki_types::CertificateDer::from(cert_key.cert.der().to_vec());
        let key_der =
            rustls_pki_types::PrivateKeyDer::try_from(cert_key.signing_key.serialize_der())
                .unwrap();
        let server_cfg = Arc::new(
            rustls::ServerConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .unwrap(),
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);
        let srv = thread::spawn(move || {
            let Ok((tcp, _)) = listener.accept() else {
                return;
            };
            let _ = tcp.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = tcp.set_write_timeout(Some(Duration::from_secs(3)));
            let sc = rustls::ServerConnection::new(server_cfg).unwrap();
            let mut tls_stream = rustls::StreamOwned::new(sc, tcp);

            // Complete the handshake and swallow the mining.authorize line.
            let mut byte = [0u8; 1];
            while let Ok(n) = tls_stream.read(&mut byte) {
                if n == 0 || byte[0] == b'\n' {
                    break;
                }
            }
            // Raw record header announcing 16 KiB of application data, body dripped byte by byte
            // faster than any per-read socket timeout.
            let raw = &mut tls_stream.sock;
            if raw.write_all(&[0x17, 0x03, 0x03, 0x40, 0x00]).is_err() {
                return;
            }
            while !srv_stop_c.load(Ordering::Relaxed) {
                if raw.write_all(&[0u8]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        });

        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![format!("stratum+ssl://localhost:{port}")],
                wallet: "bc1qtest".into(),
                tls_insecure: true,
                connect_timeout: Duration::from_secs(2),
                io_timeout: Duration::from_secs(30),
                ..Default::default()
            },
            Arc::clone(&stop),
            |_| {},
        )
        .unwrap();
        // Let the handshake finish and the partial-record drip begin.
        thread::sleep(Duration::from_millis(600));
        let t_stop = Instant::now();
        stop.store(true, Ordering::SeqCst);
        actor.join();
        assert!(
            t_stop.elapsed() < Duration::from_millis(1500),
            "actor shutdown stalled on dripped TLS record: {:?}",
            t_stop.elapsed()
        );

        srv_stop.store(true, Ordering::SeqCst);
        srv.join().unwrap();
    }

    #[test]
    fn r9_stratum_select_ancestor_enforces_sha256d_linkage_and_truncates_broken_tail() {
        let (hdr_a, hdr_b, _proposed1, hdr_c, proposed3) = test_headers();
        let target_hex = "0000ffff00000000000000000000000000000000000000000000000000000000";

        // Valid chain [hdr_c, hdr_b, hdr_a] links proposed3 -> hdr_c -> hdr_b -> hdr_a.
        let valid_notify = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_linked",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "cert_version": 4,
            "ancestor_headers": [
                hex_encode(&hdr_c.to_bytes()),
                hex_encode(&hdr_b.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
            ]
        }))
        .unwrap();
        let (sel, chain, reused) = valid_notify.select_ancestor(Some(&hdr_a)).unwrap();
        assert!(reused);
        assert_eq!(sel.to_bytes(), hdr_a.to_bytes());
        assert_eq!(chain.len(), 2);

        // Broken tail: skip hdr_b so [hdr_c, hdr_a] is unlinked at index 1.
        let broken_tail = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_broken_tail",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "cert_version": 4,
            "ancestor_headers": [
                hex_encode(&hdr_c.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
            ]
        }))
        .unwrap();
        let (sel2, chain2, reused2) = broken_tail.select_ancestor(Some(&hdr_a)).unwrap();
        assert!(!reused2, "unlinked tail ancestor must never be reused");
        assert_eq!(sel2.to_bytes(), hdr_c.to_bytes());
        assert!(chain2.is_empty());

        // Broken head: ancestor_headers[0] does not match proposed3.prev_block -> Err!
        let broken_head = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_broken_head",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "cert_version": 4,
            "ancestor_headers": [
                hex_encode(&hdr_b.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
            ]
        }))
        .unwrap();
        assert!(broken_head.select_ancestor(None).is_err());
    }

    #[test]
    fn r9_proof_encoder_reuses_zstd_compressor_across_levels() {
        let payload = vec![0x42u8; 64 * 1024];
        for level in 1..=3 {
            let mut enc = ProofEncoder::new(level);
            assert_eq!(enc.zstd_level(), level);
            let b64_1 = enc.encode(&payload, ResolvedProofEncoding::Zstd).unwrap();
            let b64_2 = enc.encode(&payload, ResolvedProofEncoding::Zstd).unwrap();
            assert_eq!(b64_1, b64_2);
            let raw = BASE64.decode(b64_1.as_bytes()).unwrap();
            assert_eq!(raw.get(0..4), Some(&[0x28, 0xB5, 0x2F, 0xFD][..]));
            assert_ne!(
                raw[4] & 0x04,
                0,
                "zstd frame Content_Checksum_flag must be set (Q20.1)"
            );
            assert_eq!(zstd_decompress(&raw).unwrap(), payload);
            let mut corrupted = raw.clone();
            let last = corrupted.len() - 1;
            corrupted[last] ^= 0x01;
            assert!(
                zstd_decompress(&corrupted).is_err(),
                "zstd frame checksum must detect trailing corruption"
            );
        }
    }

    #[test]
    fn r9_outbound_submit_wakes_actor_under_1ms_despite_long_poll_timeout() {
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (srv_received_tx, srv_received_rx) = mpsc::channel::<(Instant, serde_json::Value)>();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);

        let srv = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let _ = stream.set_nodelay(true);
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);

            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({"id": auth["id"], "result": true, "encoding": "zstd", "error": null})
            )
            .unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "fast_submit_job",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                })
            )
            .unwrap();
            writer.flush().unwrap();

            // Read 5 mining.submit frames and timestamp arrival immediately.
            for _ in 0..5 {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let arrived = Instant::now();
                let req: serde_json::Value = serde_json::from_str(&line).unwrap();
                let _ = srv_received_tx.send((arrived, req.clone()));
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": req["id"], "result": true, "error": null})
                )
                .unwrap();
                writer.flush().unwrap();
            }
            while !srv_stop_c.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(10));
            }
        });

        let (job_tx, job_rx) = mpsc::channel::<StratumJob>();
        let (ack_tx, ack_rx) = mpsc::channel::<bool>();
        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![format!("stratum+tcp://{addr}")],
                wallet: "prl1fastsubmit".into(),
                worker: "rig0".into(),
                connect_timeout: Duration::from_secs(2),
                io_timeout: Duration::from_secs(2),
                // Deliberately huge 250 ms poll timeout: without `poll(2)` + `eventfd` wakeup,
                // outbound shares would stall ~125-250 ms instead of < 1 ms!
                poll_read_timeout: Duration::from_millis(250),
                ..Default::default()
            },
            Arc::clone(&stop),
            move |ev| match ev {
                StratumActorEvent::NewJob(j) => {
                    let _ = job_tx.send(j);
                }
                StratumActorEvent::ShareOutcome { accepted, .. } => {
                    let _ = ack_tx.send(accepted);
                }
                _ => {}
            },
        )
        .unwrap();

        let job = job_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let empty_mp = |sz: usize| {
            MatrixMerkleProof::new(vec![vec![0u8; sz]], vec![0], vec![0], 1, [0u8; 32], vec![])
        };
        let dummy_proof = PlainProofV4 {
            job: zk_pow::v4::api::public_params::JobParams {
                ancestor_header: hdr_b,
                common: CommonParams {
                    k: 1024,
                    r: 32,
                    quant: Quant::Fp8E4M3Prequant,
                    device: Device::B200,
                },
                operands: Sides {
                    a: OperandParamsLike(128, 16),
                    b: OperandParamsLike(128, 32),
                },
                moe: None,
            },
            ancestor_chain: vec![],
            values: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            scales: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            moe_witness: None,
        };
        let verified = VerifiedPlainProofV4::from_unverified_for_transport_test(
            &proposed1,
            dummy_proof,
            Some(job.share_nbits),
        )
        .unwrap();
        let mut enc = ProofEncoder::new(1);
        let pre_b64 = enc
            .encode(verified.serialized_bytes(), ResolvedProofEncoding::Zstd)
            .unwrap();
        let submit_tx = actor.submit_sender();

        // Let the actor settle firmly into `poll(2)` before each submit.
        let mut latencies_us = Vec::new();
        for i in 0..5 {
            thread::sleep(Duration::from_millis(25));
            let t0 = Instant::now();
            submit_tx
                .try_send(StratumSubmitRequest {
                    device_idx: 0,
                    job: job.clone(),
                    verified: verified.clone(),
                    preencoded: Some((pre_b64.clone(), ResolvedProofEncoding::Zstd)),
                })
                .unwrap();
            let (arrived, req) = srv_received_rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap();
            let dt = arrived.saturating_duration_since(t0);
            assert_eq!(req["method"].as_str(), Some("mining.submit"));
            assert_eq!(req["params"]["wallet"].as_str(), Some("prl1fastsubmit"));
            assert_eq!(req["params"]["worker"].as_str(), Some("rig0"));
            assert_eq!(req["params"]["job_id"].as_str(), Some("fast_submit_job"));
            assert_eq!(
                req["params"]["plain_proof_zst"].as_str(),
                Some(pre_b64.as_str())
            );
            assert!(ack_rx.recv_timeout(Duration::from_secs(2)).unwrap());
            if i > 0 {
                latencies_us.push(dt.as_micros());
            }
        }
        latencies_us.sort_unstable();
        let median_us = latencies_us[latencies_us.len() / 2];
        assert!(
            median_us < 10_000,
            "expected sub-ms wakeup (median {median_us} us; all={latencies_us:?}), definitely not 250 ms poll stall"
        );
        // On Linux loopback `eventfd` + `poll(2)` typically completes in 50-400 us; assert < 2 ms median.
        #[cfg(target_os = "linux")]
        assert!(
            median_us < 2_000,
            "expected < 2 ms median loopback submit latency on Linux (got {median_us} us, samples={latencies_us:?})"
        );

        stop.store(true, Ordering::SeqCst);
        srv_stop.store(true, Ordering::SeqCst);
        actor.join();
        srv.join().unwrap();
    }

    /// R2 bug fix: an over-cap proof frame is refused locally as a share rejection tagged
    /// `[local]`, nothing is written to the socket, and the session survives (the next normal
    /// share still arrives on the same connection).
    #[test]
    fn oversized_proof_frame_is_a_local_reject_and_keeps_the_session() {
        let (_hdr_a, hdr_b, proposed1, _, _) = test_headers();
        let ancestors = vec![hex_encode(&hdr_b.to_bytes())];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (srv_tx, srv_rx) = mpsc::channel::<serde_json::Value>();
        let (srv_done_tx, srv_done_rx) = mpsc::channel::<()>();
        let srv = thread::spawn(move || {
            // Accept exactly once: a reconnect would leave the second submit undelivered.
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let auth: serde_json::Value = serde_json::from_str(&line).unwrap();
            writeln!(writer, "{}", serde_json::json!({"id": auth["id"], "result": true, "encoding": "zstd", "error": null})).unwrap();
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "oversize_job",
                        "header": hex_encode(&proposed1.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                })
            )
            .unwrap();
            writer.flush().unwrap();
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) > 0 {
                let req: serde_json::Value = serde_json::from_str(&line).unwrap();
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": req["id"], "result": true, "error": null})
                )
                .unwrap();
                writer.flush().unwrap();
                let _ = srv_tx.send(req);
            }
            // Keep the socket open until the test has read the share outcome: closing it right
            // after the reply races the actor's read of that reply against the EOF.
            let _ = srv_done_rx.recv_timeout(Duration::from_secs(10));
        });

        let (job_tx, job_rx) = mpsc::channel::<StratumJob>();
        let (out_tx, out_rx) = mpsc::channel::<(bool, Option<String>)>();
        let (disc_tx, disc_rx) = mpsc::channel::<()>();
        let stop = Arc::new(AtomicBool::new(false));
        let actor = spawn_stratum_actor(
            StratumClientConfig {
                endpoints: vec![format!("stratum+tcp://{addr}")],
                wallet: "prl1oversize".into(),
                worker: "rig0".into(),
                connect_timeout: Duration::from_secs(2),
                io_timeout: Duration::from_secs(2),
                ..Default::default()
            },
            Arc::clone(&stop),
            move |ev| match ev {
                StratumActorEvent::NewJob(j) => {
                    let _ = job_tx.send(j);
                }
                StratumActorEvent::ShareOutcome {
                    accepted, reason, ..
                } => {
                    let _ = out_tx.send((accepted, reason));
                }
                StratumActorEvent::Disconnected { .. } => {
                    let _ = disc_tx.send(());
                }
                _ => {}
            },
        )
        .unwrap();
        let job = job_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let empty_mp = |sz: usize| {
            MatrixMerkleProof::new(vec![vec![0u8; sz]], vec![0], vec![0], 1, [0u8; 32], vec![])
        };
        let dummy_proof = PlainProofV4 {
            job: zk_pow::v4::api::public_params::JobParams {
                ancestor_header: hdr_b,
                common: CommonParams {
                    k: 1024,
                    r: 32,
                    quant: Quant::Fp8E4M3Prequant,
                    device: Device::B200,
                },
                operands: Sides {
                    a: OperandParamsLike(128, 16),
                    b: OperandParamsLike(128, 32),
                },
                moe: None,
            },
            ancestor_chain: vec![],
            values: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            scales: Sides {
                a: empty_mp(1024),
                b: empty_mp(1024),
            },
            moe_witness: None,
        };
        let verified = VerifiedPlainProofV4::from_unverified_for_transport_test(
            &proposed1,
            dummy_proof,
            Some(job.share_nbits),
        )
        .unwrap();
        let submit_tx = actor.submit_sender();

        // 1) A zstd payload one byte over the 256 KiB line cap once framed.
        let oversized = "A".repeat(MAX_STRATUM_LINE_BYTES);
        submit_tx
            .try_send(StratumSubmitRequest {
                device_idx: 0,
                job: job.clone(),
                verified: verified.clone(),
                preencoded: Some((oversized, ResolvedProofEncoding::Zstd)),
            })
            .unwrap();
        let (accepted, reason) = out_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!accepted);
        let reason = reason.unwrap_or_default();
        assert!(reason.starts_with(LOCAL_REJECT_TAG), "{reason}");
        assert!(reason.contains("exceeds the zstd cap"), "{reason}");

        // 2) A normal share still reaches the pool on the same connection.
        let mut enc = ProofEncoder::new(1);
        let ok_b64 = enc
            .encode(verified.serialized_bytes(), ResolvedProofEncoding::Zstd)
            .unwrap();
        submit_tx
            .try_send(StratumSubmitRequest {
                device_idx: 0,
                job: job.clone(),
                verified,
                preencoded: Some((ok_b64.clone(), ResolvedProofEncoding::Zstd)),
            })
            .unwrap();
        let req = srv_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            req["params"]["plain_proof_zst"].as_str(),
            Some(ok_b64.as_str())
        );
        assert!(out_rx.recv_timeout(Duration::from_secs(2)).unwrap().0);
        assert!(
            disc_rx.try_recv().is_err(),
            "the oversized share must not drop the session"
        );

        stop.store(true, Ordering::SeqCst);
        actor.join();
        let _ = srv_done_tx.send(());
        srv.join().unwrap();
    }

    /// Upstream `target_to_bits` (pearl-gateway `blockchain_utils.py` at `87f5b71a`, PR #541),
    /// ported literally as the oracle for the share-target conversion the reference miner
    /// passes as `nbits_override`.
    fn upstream_target_to_bits(target: U256) -> u32 {
        if target.is_zero() {
            return 0;
        }
        let mut size = target.bits().div_ceil(8) as u32;
        let mut compact = if size <= 3 {
            target << (8 * (3 - size))
        } else {
            target >> (8 * (size - 3))
        };
        if !(compact & U256::from(0x80_0000u32)).is_zero() {
            compact >>= 8;
            size += 1;
        }
        compact.low_u32() | (size << 24)
    }

    /// Track 3 (Pearl PR #541): a share is verified against the pool's share target, converted
    /// to compact bits exactly like the reference miner does.
    #[test]
    fn share_target_to_nbits_matches_upstream_target_to_bits() {
        let mut targets = vec![
            U256::from(1u64),
            U256::from(0x7fu64),
            U256::from(0x80u64),
            U256::from(0xffffu64),
            U256::from(0x7f_ffffu64),
            U256::from(0x80_0000u64),
            U256::from(0x1234_5678_9abcu64),
            U256::from(0xffffu64) << 208,
            U256::MAX,
            U256::MAX >> 1,
        ];
        // The target of every compact value a pool can send with mining.set_difficulty comes
        // back unchanged (0x03000001 is a non-canonical spelling of target 1: same target,
        // canonical bits 0x01010000, in both implementations).
        for bits in [
            0x207f_ffffu32,
            0x1f00_ffff,
            0x1e02_0000,
            0x1d00_ffff,
            0x0300_0001,
        ] {
            let t = nbits_to_difficulty(bits);
            assert_eq!(nbits_to_difficulty(compact_floor(t)), t, "{bits:#010x}");
            if bits != 0x0300_0001 {
                assert_eq!(compact_floor(t), bits, "{bits:#010x}");
            }
            targets.push(t);
            targets.push(t + U256::from(1u64));
            targets.push(t - U256::from(1u64));
        }
        let mut x = U256::from(0x9e37_79b9_7f4a_7c15u64);
        for i in 0..256usize {
            x = x.overflowing_mul(U256::from(0x2545_f491_4f6c_dd1du64)).0 + U256::from(i);
            targets.push(x >> (i % 250));
        }
        for t in targets {
            assert_eq!(
                compact_floor(t),
                upstream_target_to_bits(t),
                "target {t:#x}"
            );
            if !t.is_zero() {
                assert!(
                    nbits_to_difficulty(compact_floor(t)) <= t,
                    "never loosens {t:#x}"
                );
            }
        }
    }

    /// Track 3 (Pearl PR #541): only the `STATE_WINDOW_DEPTH` ancestor headers a job can use are
    /// kept (parent first); anything past the window is dropped unread, as upstream does.
    #[test]
    fn notify_keeps_only_the_state_window_of_ancestor_headers() {
        let (hdr_a, hdr_b, _proposed1, hdr_c, proposed3) = test_headers();
        let target_hex = "0000ffff00000000000000000000000000000000000000000000000000000000";
        let notify = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_window",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "cert_version": 4,
            "ancestor_headers": [
                hex_encode(&hdr_c.to_bytes()),
                hex_encode(&hdr_b.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
                hex_encode(&hdr_a.to_bytes()),
                "not-a-header-and-past-the-window",
                42,
            ]
        }))
        .unwrap();
        assert_eq!(notify.ancestor_headers.len(), STATE_WINDOW_DEPTH);
        assert_eq!(notify.ancestor_headers[0].to_bytes(), hdr_c.to_bytes());
        // Inside the window a malformed header is still an error.
        let bad = StratumNotify::from_params(&serde_json::json!({
            "job_id": "job_bad",
            "header": hex_encode(&proposed3.to_bytes()),
            "target": target_hex,
            "cert_version": 4,
            "ancestor_headers": [hex_encode(&hdr_c.to_bytes()), "zz"]
        }));
        assert!(bad.is_err());
    }

    /// Track 3 (Pearl PR #541): ancestor headers and the certificate version must agree. A
    /// cert-v4 job without a parent header is unminable; ancestors on v1-v3 are rejected.
    #[test]
    fn notify_ancestors_must_match_the_cert_version() {
        let (_hdr_a, _hdr_b, _proposed1, hdr_c, proposed3) = test_headers();
        let target_hex = "0000ffff00000000000000000000000000000000000000000000000000000000";
        let base = |cert: Option<u32>, ancestors: Vec<String>| {
            let mut v = serde_json::json!({
                "job_id": "job_cert",
                "header": hex_encode(&proposed3.to_bytes()),
                "target": target_hex,
                "ancestor_headers": ancestors,
            });
            if let Some(c) = cert {
                v["cert_version"] = serde_json::json!(c);
            }
            StratumNotify::from_params(&v)
        };
        let anc = vec![hex_encode(&hdr_c.to_bytes())];
        assert_eq!(base(Some(4), anc.clone()).unwrap().cert_version, 4);
        // No explicit version but ancestors present: inferred v4, as before.
        assert_eq!(base(None, anc.clone()).unwrap().cert_version, 4);
        let no_parent = format!("{:#}", base(Some(4), Vec::new()).unwrap_err());
        assert!(no_parent.contains("no ancestor headers"), "{no_parent}");
        let wrong_version = format!("{:#}", base(Some(3), anc).unwrap_err());
        assert!(
            wrong_version.contains("only valid on a cert-v4"),
            "{wrong_version}"
        );
        // A v1-v3 job without ancestors still parses (it is refused later as not v4).
        assert_eq!(base(Some(3), Vec::new()).unwrap().cert_version, 3);
    }

    /// Track 3: the classic positional Stratum v1 notify of the reference pool mode (ten
    /// params, or eleven with ancestor headers) is not this client's dialect; the error says
    /// where that dialect is served.
    #[test]
    fn positional_stratum_v1_notify_is_refused_with_a_pointer_to_the_gateway() {
        let (_a, _b, _p1, hdr_c, _p3) = test_headers();
        for with_ancestors in [false, true] {
            let mut params = vec![
                serde_json::json!("job-1"),
                serde_json::json!("00".repeat(32)),
                serde_json::json!("01000000"),
                serde_json::json!("ffffffff"),
                serde_json::json!([]),
                serde_json::json!("00000004"),
                serde_json::json!("1e020000"),
                serde_json::json!("697f1d44"),
                serde_json::json!(true),
                serde_json::json!(4),
            ];
            if with_ancestors {
                params.push(serde_json::json!([hex_encode(&hdr_c.to_bytes())]));
            }
            let err = format!(
                "{:#}",
                StratumNotify::from_params(&serde_json::Value::Array(params)).unwrap_err()
            );
            assert!(err.contains("positional"), "{err}");
            assert!(err.contains("pearl-gateway"), "{err}");
        }
    }

    #[test]
    fn b5b_m3_set_difficulty_auto_distinguishes_compact_nbits_from_float() {
        assert!(is_canonical_compact_nbits(0x1d00_ffff));
        assert!(is_canonical_compact_nbits(0x1a03_3eef));
        assert!(!is_canonical_compact_nbits(1));
        assert!(!is_canonical_compact_nbits(65_536));
        assert!(!is_canonical_compact_nbits(0x1d80_0001)); // negative sign bit

        // Auto mode detects canonical compact nbits integer on unknown host vs normal float difficulty.
        let p_nbits = serde_json::json!([486_604_799u64]);
        let (nb_target, nb_label) =
            resolve_set_difficulty_target(&p_nbits, SetDifficultyMode::Auto, None, None).unwrap();
        assert_eq!(nb_label, "nbits");
        assert_eq!(nb_target, nbits_to_difficulty(0x1d00_ffff));

        // Known commercial float-difficulty host forces float even on canonical nbits integer.
        let (host_target, host_label) = resolve_set_difficulty_target(
            &p_nbits,
            SetDifficultyMode::Auto,
            Some("pool.peryn.ai"),
            None,
        )
        .unwrap();
        assert_eq!(host_label, "float");
        assert_eq!(host_target, difficulty_to_target(486_604_799.0).unwrap());

        let p_float = serde_json::json!([1024.0]);
        let (fl_target, fl_label) =
            resolve_set_difficulty_target(&p_float, SetDifficultyMode::Auto, None, None).unwrap();
        assert_eq!(fl_label, "float");
        assert_eq!(fl_target, difficulty_to_target(1024.0).unwrap());

        // Explicit Float mode forces classic difficulty even for 0x1d00ffff.
        let (forced_fl, lbl) =
            resolve_set_difficulty_target(&p_nbits, SetDifficultyMode::Float, None, None).unwrap();
        assert_eq!(lbl, "float");
        assert_eq!(forced_fl, difficulty_to_target(486_604_799.0).unwrap());

        // Explicit Nbits mode rejects non-canonical float.
        assert!(
            resolve_set_difficulty_target(&p_float, SetDifficultyMode::Nbits, None, None).is_err()
        );
    }

    #[test]
    fn b5b_m3_v4_ancestor_key_aliases_parse() {
        let (_a, _b, _p1, hdr_c, p3) = test_headers();
        for key in ["ancestor_headers", "ancestors", "state_window_headers"] {
            let mut obj = serde_json::json!({
                "job_id": "v4-alias",
                "header": hex_encode(&p3.to_bytes()),
                "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                "clean_jobs": true
            });
            obj.as_object_mut().unwrap().insert(
                key.to_string(),
                serde_json::json!([hex_encode(&hdr_c.to_bytes())]),
            );
            let notify = StratumNotify::from_params(&obj).unwrap();
            assert_eq!(notify.ancestor_headers.len(), 1, "alias={key}");
            assert_eq!(notify.ancestor_headers[0], hdr_c);
        }
    }

    #[test]
    fn q34_auto_zstd_and_gzip_downgrade_to_plain_after_first_rejected_share() {
        for (mode, auth_resp, expected_first_enc, expected_first_field) in [
            (
                "zstd",
                serde_json::json!({"id": 1, "result": true, "zstd": true, "error": null}),
                ResolvedProofEncoding::Zstd,
                "plain_proof_zst",
            ),
            (
                "gzip",
                serde_json::json!({"id": 1, "result": true, "type": "v2", "error": null}),
                ResolvedProofEncoding::Gzip,
                "plain_proof",
            ),
        ] {
            let (_a, _b, _p1, hdr_c, p3) = test_headers();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let (srv_tx, srv_rx) = mpsc::channel::<serde_json::Value>();
            let (srv_done_tx, srv_done_rx) = mpsc::channel::<()>();

            let srv = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = stream;
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let auth_req: serde_json::Value = serde_json::from_str(&line).unwrap();
                let mut resp = auth_resp;
                resp["id"] = auth_req["id"].clone();
                writeln!(writer, "{resp}").unwrap();

                let notify = serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "q34_job",
                        "header": hex_encode(&p3.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "ancestors": [hex_encode(&hdr_c.to_bytes())],
                        "clean_jobs": true
                    }
                });
                writeln!(writer, "{notify}").unwrap();
                writer.flush().unwrap();

                // Share 1: reject compressed payload.
                line.clear();
                reader.read_line(&mut line).unwrap();
                let req1: serde_json::Value = serde_json::from_str(&line).unwrap();
                srv_tx.send(req1.clone()).unwrap();
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": req1["id"], "result": false, "error": "unsupported proof compression"})
                )
                .unwrap();
                writer.flush().unwrap();

                // Share 2: accept downgraded plain payload.
                line.clear();
                reader.read_line(&mut line).unwrap();
                let req2: serde_json::Value = serde_json::from_str(&line).unwrap();
                srv_tx.send(req2.clone()).unwrap();
                writeln!(
                    writer,
                    "{}",
                    serde_json::json!({"id": req2["id"], "result": true, "error": null})
                )
                .unwrap();
                writer.flush().unwrap();
                let _ = srv_done_rx.recv_timeout(Duration::from_secs(2));
            });

            let stop = Arc::new(AtomicBool::new(false));
            let (job_tx, job_rx) = mpsc::channel();
            let (out_tx, out_rx) = mpsc::channel();
            let cfg = StratumClientConfig {
                endpoints: vec![format!("stratum+tcp://{addr}")],
                wallet: "prl1q34test".into(),
                worker: "rig0".into(),
                proof_encoding: ProofEncoding::Auto,
                ..Default::default()
            };
            let actor = spawn_stratum_actor(cfg, Arc::clone(&stop), move |ev| match ev {
                StratumActorEvent::NewJob(j) => {
                    let _ = job_tx.send(j);
                }
                StratumActorEvent::ShareOutcome {
                    accepted, reason, ..
                } => {
                    let _ = out_tx.send((accepted, reason));
                }
                _ => {}
            })
            .unwrap();

            let job = job_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(actor.current_encoding(), expected_first_enc, "mode={mode}");

            let empty_mp = |sz: usize| {
                MatrixMerkleProof::new(vec![vec![0u8; sz]], vec![0], vec![0], 1, [0u8; 32], vec![])
            };
            let dummy_proof = PlainProofV4 {
                job: zk_pow::v4::api::public_params::JobParams {
                    ancestor_header: hdr_c,
                    common: CommonParams {
                        k: 1024,
                        r: 32,
                        quant: Quant::Fp8E4M3Prequant,
                        device: Device::B200,
                    },
                    operands: Sides {
                        a: OperandParamsLike(128, 16),
                        b: OperandParamsLike(128, 32),
                    },
                    moe: None,
                },
                ancestor_chain: vec![],
                values: Sides {
                    a: empty_mp(1024),
                    b: empty_mp(1024),
                },
                scales: Sides {
                    a: empty_mp(1024),
                    b: empty_mp(1024),
                },
                moe_witness: None,
            };
            let verified = VerifiedPlainProofV4::from_unverified_for_transport_test(
                &job.proposed_header,
                dummy_proof,
                Some(job.share_nbits),
            )
            .unwrap();
            let raw_expected = verified.serialized_bytes().to_vec();
            let submit_tx = actor.submit_sender();

            // Submit share 1 (compressed).
            submit_tx
                .try_send(StratumSubmitRequest {
                    device_idx: 0,
                    job: job.clone(),
                    verified: verified.clone(),
                    preencoded: None,
                })
                .unwrap();
            let req1 = srv_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(
                req1["params"].get(expected_first_field).is_some(),
                "mode={mode} first share missing {expected_first_field}"
            );
            let (acc1, _) = out_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(!acc1, "mode={mode} first share must be rejected");
            assert_eq!(
                actor.current_encoding(),
                ResolvedProofEncoding::Plain,
                "mode={mode} must downgrade to Plain after 1 rejected share"
            );

            // Submit share 2 (even with stale compressed preencoded, actor must re-encode Plain).
            let stale_pre = encode_proof_payload(&raw_expected, expected_first_enc).unwrap();
            submit_tx
                .try_send(StratumSubmitRequest {
                    device_idx: 0,
                    job,
                    verified,
                    preencoded: Some((stale_pre, expected_first_enc)),
                })
                .unwrap();
            let req2 = srv_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(req2["params"].get("plain_proof_zst").is_none());
            let raw_b64 = req2["params"]["plain_proof"].as_str().unwrap();
            let decoded = BASE64.decode(raw_b64.as_bytes()).unwrap();
            assert_eq!(
                decoded, raw_expected,
                "mode={mode} second share must be uncompressed plain_proof"
            );
            let (acc2, _) = out_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(acc2, "mode={mode} second share must be accepted");

            stop.store(true, Ordering::Relaxed);
            let _ = srv_done_tx.send(());
            actor.join();
            srv.join().unwrap();
        }
    }

    #[test]
    fn q34_stale_reject_confirmed_session_and_pinned_encoding_do_not_downgrade() {
        let mut auto_client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec!["stratum+tcp://127.0.0.1:3443".into()],
            wallet: "prl1test".into(),
            proof_encoding: ProofEncoding::Auto,
            ..Default::default()
        })
        .unwrap();
        auto_client.encoding = ResolvedProofEncoding::Zstd;
        // Stale-job, duplicate, low-diff, and local rejects must NOT downgrade.
        assert_eq!(
            auto_client.note_share_outcome(
                ResolvedProofEncoding::Zstd,
                false,
                Some("stale job_id"),
            ),
            None
        );
        assert_eq!(
            auto_client.note_share_outcome(
                ResolvedProofEncoding::Zstd,
                false,
                Some("[local] proof frame exceeds cap"),
            ),
            None
        );
        assert_eq!(auto_client.resolved_encoding(), ResolvedProofEncoding::Zstd);

        // Once one compressed share is accepted, a subsequent rejection must NOT downgrade.
        assert_eq!(
            auto_client.note_share_outcome(ResolvedProofEncoding::Zstd, true, None),
            None
        );
        assert_eq!(
            auto_client.note_share_outcome(
                ResolvedProofEncoding::Zstd,
                false,
                Some("invalid proof"),
            ),
            None
        );
        assert_eq!(auto_client.resolved_encoding(), ResolvedProofEncoding::Zstd);

        // Explicit pinned `--proof-encoding zstd` must NEVER auto-downgrade.
        let mut pinned_client = StratumV4Client::new(StratumClientConfig {
            endpoints: vec!["stratum+tcp://127.0.0.1:3443".into()],
            wallet: "prl1test".into(),
            proof_encoding: ProofEncoding::Zstd,
            ..Default::default()
        })
        .unwrap();
        pinned_client.encoding = ResolvedProofEncoding::Zstd;
        assert_eq!(
            pinned_client.note_share_outcome(
                ResolvedProofEncoding::Zstd,
                false,
                Some("unsupported proof compression"),
            ),
            None
        );
        assert_eq!(
            pinned_client.resolved_encoding(),
            ResolvedProofEncoding::Zstd
        );
    }
}

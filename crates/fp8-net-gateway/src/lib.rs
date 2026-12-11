//! Solo `pearl-gateway` / `pearld` JSON-RPC 2.0 client over TCP and Unix Domain Sockets.

use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use fp8_protocol::{
    JobSource, MiningJob, ProtocolPolicy, ShareHit, v4_bridge::VerifiedPlainProofV4,
    validate_ancestor_chain,
};
use primitive_types::U256;
use serde::{Deserialize, Serialize};
use socket2::{SockRef, TcpKeepalive};
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    primitives::{BlockHeader, IncompleteBlockHeader},
    proof_utils::nbits_to_difficulty,
};

pub const CERT_VERSION_PLAIN_FP8: u32 = 4;
pub const RPC_ERR_MINING_PAUSED: i64 = -32001;

/// Whether a share/proof rejection message means the job went stale (superseded by a new
/// template or block, or no longer known) rather than an invalid share (Q8). Matches the
/// gateway's `submitPlainProof` error text (`submitPlainProof error <code>: <message>`) and the
/// usual pool wording, case-insensitively.
pub fn is_stale_job_rejection(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    ["stale", "job not found", "job_not_found", "unknown job"]
        .iter()
        .any(|pat| lower.contains(pat))
}

/// Converts an arbitrary 256-bit target into Bitcoin compact `nbits` rounding strictly downward
/// (`nbits_to_difficulty(compact_floor(t)) <= t`), so pool share difficulty is never loosened.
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

/// Endpoint address for `pearl-gateway` miner RPC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatewayEndpoint {
    Tcp(String),
    Unix(PathBuf),
}

impl GatewayEndpoint {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        ensure!(!trimmed.is_empty(), "gateway endpoint cannot be empty");
        if let Some(rest) = trimmed.strip_prefix("unix://") {
            ensure!(!rest.is_empty(), "empty unix:// endpoint");
            return Ok(Self::Unix(PathBuf::from(rest)));
        }
        if let Some(rest) = trimmed.strip_prefix("tcp://") {
            ensure!(!rest.is_empty(), "empty tcp:// endpoint");
            return Ok(Self::Tcp(rest.to_string()));
        }
        if trimmed.starts_with('/') || trimmed.ends_with(".sock") {
            Ok(Self::Unix(PathBuf::from(trimmed)))
        } else {
            Ok(Self::Tcp(trimmed.to_string()))
        }
    }

    pub fn display_str(&self) -> String {
        match self {
            Self::Tcp(addr) => format!("tcp://{addr}"),
            Self::Unix(path) => format!("unix://{}", path.display()),
        }
    }
}

/// Wire representation matching `pearl_gateway.comm.dataclasses.MiningJob`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewayMiningJob {
    pub incomplete_header_bytes: String,
    /// Lossless arbitrary-precision integer JSON number (can hold full 256-bit target).
    pub target: serde_json::Number,
    pub cert_version: u32,
    #[serde(default)]
    pub ancestor_headers: Vec<String>,
}

impl GatewayMiningJob {
    /// Decodes the 76-byte proposed `IncompleteBlockHeader`.
    pub fn proposed_header(&self) -> Result<IncompleteBlockHeader> {
        let bytes = BASE64
            .decode(self.incomplete_header_bytes.as_bytes())
            .context("invalid base64 in incomplete_header_bytes")?;
        IncompleteBlockHeader::from_bytes(&bytes).context("invalid 76-byte incomplete_header_bytes")
    }

    /// Parses the arbitrary-precision decimal target integer as `U256`.
    pub fn target_u256(&self) -> Result<U256> {
        U256::from_dec_str(&self.target.to_string())
            .map_err(|e| anyhow!("invalid 256-bit target number '{}': {e}", self.target))
    }

    /// Computes compact `share_nbits` from `self.target` (supporting both solo `pearld` jobs where
    /// `target == nbits_to_difficulty(proposed.nbits)` and `pearl-gateway` Stratum Pool Mode `#536`
    /// where `target` is the pool share target).
    pub fn effective_share_nbits(&self) -> Result<u32> {
        let target = self.target_u256()?;
        ensure!(!target.is_zero(), "gateway supplied zero target");
        let nbits = compact_floor(target);
        ensure!(
            nbits_to_difficulty(nbits) <= target,
            "compact_floor invariant violated on gateway target"
        );
        Ok(nbits)
    }

    /// Decodes the parent-first 108-byte wire headers inside `ancestor_headers`.
    pub fn decoded_ancestors(&self) -> Result<Vec<BlockHeader>> {
        let mut out = Vec::with_capacity(self.ancestor_headers.len());
        for (i, b64) in self.ancestor_headers.iter().enumerate() {
            let bytes = BASE64
                .decode(b64.as_bytes())
                .with_context(|| format!("invalid base64 in ancestor_headers[{i}]"))?;
            let hdr = BlockHeader::from_bytes(&bytes)
                .with_context(|| format!("invalid 108-byte header in ancestor_headers[{i}]"))?;
            out.push(hdr);
        }
        Ok(out)
    }

    /// Implements `STATE_WINDOW_DEPTH = 4` ancestor retention (`keeps_ancestor` + `ancestor_chain_to`)
    /// with strict SHA256d `prev_block` chain-linkage validation.
    /// Returns `(selected_ancestor, ancestor_chain_to_selected, reused_cached)`.
    pub fn select_ancestor(
        &self,
        cached_ancestor: Option<&BlockHeader>,
    ) -> Result<(BlockHeader, Vec<BlockHeader>, bool)> {
        let proposed = self.proposed_header()?;
        let ancestors = self.decoded_ancestors()?;
        ensure!(
            !ancestors.is_empty(),
            "v4 mining job must carry at least one ancestor header"
        );

        let valid_len = validate_ancestor_chain(&proposed, &ancestors);
        ensure!(
            valid_len > 0,
            "v4 gateway job ancestor_headers[0] does not link to proposed_header.prev_block"
        );
        let window = &ancestors[..valid_len];
        if let Some(cached) = cached_ancestor {
            let cached_bytes = cached.to_bytes();
            if let Some(idx) = window.iter().position(|h| h.to_bytes() == cached_bytes) {
                return Ok((window[idx], window[..idx].to_vec(), true));
            }
        }
        Ok((window[0], Vec::new(), false))
    }
}

enum TransportStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl io::Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl io::Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

fn enable_tcp_keepalive(stream: &TcpStream) {
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "freebsd"))]
    let keepalive = keepalive.with_retries(3);
    let _ = SockRef::from(stream).set_tcp_keepalive(&keepalive);
}

impl TransportStream {
    fn connect(endpoint: &GatewayEndpoint, timeout: Duration) -> Result<Self> {
        match endpoint {
            GatewayEndpoint::Tcp(addr) => {
                let addrs: Vec<_> = addr
                    .to_socket_addrs()
                    .with_context(|| format!("failed to resolve TCP gateway {addr}"))?
                    .collect();
                ensure!(
                    !addrs.is_empty(),
                    "no socket addresses resolved for TCP gateway {addr}"
                );
                let mut last_err = None;
                let mut connected = None;
                for sock_addr in addrs {
                    match TcpStream::connect_timeout(&sock_addr, timeout) {
                        Ok(s) => {
                            connected = Some(s);
                            break;
                        }
                        Err(e) => last_err = Some(e),
                    }
                }
                let stream = connected.ok_or_else(|| {
                    let e = last_err.unwrap_or_else(|| io::Error::other("connection failed"));
                    anyhow!("failed to connect TCP gateway {addr}: {e}")
                })?;
                stream.set_read_timeout(Some(timeout))?;
                stream.set_write_timeout(Some(timeout))?;
                stream.set_nodelay(true)?;
                enable_tcp_keepalive(&stream);
                Ok(Self::Tcp(stream))
            }
            #[cfg(unix)]
            GatewayEndpoint::Unix(path) => {
                let stream = UnixStream::connect(path)
                    .with_context(|| format!("failed to connect Unix socket {}", path.display()))?;
                stream.set_read_timeout(Some(timeout))?;
                stream.set_write_timeout(Some(timeout))?;
                Ok(Self::Unix(stream))
            }
            #[cfg(not(unix))]
            GatewayEndpoint::Unix(path) => {
                bail!(
                    "Unix domain socket gateway '{}' is only supported on Unix platforms",
                    path.display()
                );
            }
        }
    }

    fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Tcp(s) => Ok(Self::Tcp(s.try_clone()?)),
            #[cfg(unix)]
            Self::Unix(s) => Ok(Self::Unix(s.try_clone()?)),
        }
    }
}

struct RpcConnection {
    reader: BufReader<TransportStream>,
    writer: BufWriter<TransportStream>,
}

impl RpcConnection {
    fn connect(endpoint: &GatewayEndpoint, timeout: Duration) -> Result<Self> {
        let s = TransportStream::connect(endpoint, timeout)?;
        let s_clone = s.try_clone()?;
        Ok(Self {
            reader: BufReader::new(s),
            writer: BufWriter::new(s_clone),
        })
    }
}

#[derive(Deserialize)]
struct JsonRpcError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct JsonRpcResponse {
    #[serde(default)]
    result: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<JsonRpcError>,
    #[serde(default)]
    id: Option<serde_json::Value>,
}

/// Persistent auto-reconnecting JSON-RPC 2.0 client for `pearl-gateway`.
pub struct GatewayClient {
    endpoint: GatewayEndpoint,
    timeout: Duration,
    conn: Option<RpcConnection>,
    next_id: u64,
}

impl GatewayClient {
    pub fn new(endpoint: GatewayEndpoint) -> Self {
        Self {
            endpoint,
            timeout: Duration::from_secs(10),
            conn: None,
            next_id: 1,
        }
    }

    pub fn from_endpoint_str(raw: &str) -> Result<Self> {
        Ok(Self::new(GatewayEndpoint::parse(raw)?))
    }

    pub fn endpoint(&self) -> &GatewayEndpoint {
        &self.endpoint
    }

    fn ensure_connected(&mut self) -> Result<&mut RpcConnection> {
        if self.conn.is_none() {
            self.conn = Some(RpcConnection::connect(&self.endpoint, self.timeout)?);
        }
        Ok(self.conn.as_mut().unwrap())
    }

    fn call_once(&mut self, req_line: &str, expected_id: u64) -> Result<JsonRpcResponse> {
        const MAX_RPC_LINE_BYTES: usize = 4 * 1024 * 1024;
        let conn = self.ensure_connected()?;
        conn.writer.write_all(req_line.as_bytes())?;
        conn.writer.write_all(b"\n")?;
        conn.writer.flush()?;

        let mut resp_line = String::new();
        let n = (&mut conn.reader)
            .take((MAX_RPC_LINE_BYTES + 1) as u64)
            .read_line(&mut resp_line)?;
        if n == 0 {
            return Err(
                io::Error::new(io::ErrorKind::UnexpectedEof, "gateway closed connection").into(),
            );
        }
        ensure!(
            resp_line.len() <= MAX_RPC_LINE_BYTES && resp_line.ends_with('\n'),
            "gateway JSON-RPC response exceeded {MAX_RPC_LINE_BYTES} B limit"
        );
        let resp =
            serde_json::from_str::<JsonRpcResponse>(resp_line.trim_end()).with_context(|| {
                let preview: String = resp_line.trim().chars().take(200).collect();
                format!("invalid JSON-RPC response from gateway: {preview}")
            })?;
        let got_id = resp.id.as_ref().and_then(|v| v.as_u64());
        ensure!(
            got_id == Some(expected_id),
            "gateway JSON-RPC id mismatch: expected {expected_id}, got {:?}",
            resp.id
        );
        Ok(resp)
    }

    fn call_with_reconnect(
        &mut self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<JsonRpcResponse> {
        let req_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let req = serde_json::json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
            "id": req_id,
        });
        let req_line = serde_json::to_string(&req)?;

        match self.call_once(&req_line, req_id) {
            Ok(resp) => Ok(resp),
            Err(first_err) => {
                // Drop stale/desynced socket and reconnect once transparently.
                self.conn = None;
                match self.call_once(&req_line, req_id) {
                    Ok(resp) => Ok(resp),
                    Err(second_err) => {
                        self.conn = None;
                        Err(second_err).with_context(|| {
                            format!("gateway RPC '{method}' failed even after reconnect (initial error: {first_err:#})")
                        })
                    }
                }
            }
        }
    }

    /// Calls `getMiningInfo`. Returns `Ok(None)` when gateway reports `MiningPausedError (-32001)`.
    pub fn get_mining_info(&mut self) -> Result<Option<GatewayMiningJob>> {
        let resp = self.call_with_reconnect("getMiningInfo", serde_json::json!({}))?;
        let _ = resp.id;
        if let Some(err) = resp.error {
            if err.code == RPC_ERR_MINING_PAUSED {
                return Ok(None);
            }
            bail!(
                "getMiningInfo error {}: {} ({:?})",
                err.code,
                err.message,
                err.data
            );
        }
        let val = resp
            .result
            .ok_or_else(|| anyhow!("missing result in getMiningInfo response"))?;
        let job: GatewayMiningJob = serde_json::from_value(val)
            .context("failed to decode GatewayMiningJob from getMiningInfo result")?;
        ensure!(
            job.cert_version == CERT_VERSION_PLAIN_FP8,
            "gateway returned cert_version={}, expected {} (Certificate v4 / PlainFp8)",
            job.cert_version,
            CERT_VERSION_PLAIN_FP8
        );
        ensure!(
            !job.ancestor_headers.is_empty(),
            "gateway v4 job missing ancestor_headers"
        );
        Ok(Some(job))
    }

    /// Submits an already locally-verified `VerifiedPlainProofV4` via `submitPlainProof` RPC
    /// without re-running `verify_plain_proof_v4` under the client lock.
    pub fn submit_verified_plain_proof_v4(
        &mut self,
        verified: &VerifiedPlainProofV4,
        wire_job: &GatewayMiningJob,
    ) -> Result<bool> {
        let proposed = wire_job.proposed_header()?;
        ensure!(
            verified.proposed_header_bytes() == &proposed.to_bytes(),
            "VerifiedPlainProofV4 header does not match wire_job proposed_header"
        );

        let proof_b64 = BASE64.encode(verified.serialized_bytes());
        let params = serde_json::json!({
            "plain_proof": proof_b64,
            "mining_job": {
                "incomplete_header_bytes": wire_job.incomplete_header_bytes,
                "target": wire_job.target,
                "cert_version": wire_job.cert_version,
                "ancestor_headers": wire_job.ancestor_headers,
            }
        });
        let resp = self.call_with_reconnect("submitPlainProof", params)?;
        if let Some(err) = resp.error {
            bail!(
                "submitPlainProof error {}: {} ({:?})",
                err.code,
                err.message,
                err.data
            );
        }
        Ok(resp
            .result
            .and_then(|v| v.as_str().map(|s| s == "submitted"))
            .unwrap_or(false))
    }

    /// Fail-closed local `verify_plain_proof` check (against `wire_job.effective_share_nbits()`,
    /// honoring both solo block targets and `pearl-gateway` Stratum pool share targets) followed
    /// by `submitPlainProof` RPC.
    pub fn submit_plain_proof_v4(
        &mut self,
        proof: &PlainProofV4,
        wire_job: &GatewayMiningJob,
    ) -> Result<bool> {
        let proposed = wire_job.proposed_header()?;
        let share_nbits = wire_job.effective_share_nbits()?;
        let verified = VerifiedPlainProofV4::verify(&proposed, proof.clone(), Some(share_nbits))
            .context("refusing to submit invalid PlainProofV4 (failed local verify_plain_proof)")?;
        self.submit_verified_plain_proof_v4(&verified, wire_job)
    }
}

/// Solo mining client connecting to a local `pearl-gateway` instance and implementing `JobSource`.
pub struct GatewaySource {
    pub endpoint: String,
    client: GatewayClient,
    policy: ProtocolPolicy,
    m: u32,
    n: u32,
    k: u32,
    latest_wire_job: Option<GatewayMiningJob>,
    cached_ancestor: Option<BlockHeader>,
    next_job_seq: u64,
}

impl GatewaySource {
    pub fn new(endpoint: impl Into<String>) -> Result<Self> {
        let ep_str = endpoint.into();
        let client = GatewayClient::from_endpoint_str(&ep_str)?;
        let policy = ProtocolPolicy::default();
        Ok(Self {
            endpoint: ep_str,
            client,
            m: 1024,
            n: 1024,
            k: 2048,
            policy,
            latest_wire_job: None,
            cached_ancestor: None,
            next_job_seq: 1,
        })
    }

    pub fn with_geometry(mut self, m: u32, n: u32, k: u32) -> Self {
        self.m = m;
        self.n = n;
        self.k = k;
        self
    }

    pub fn client_mut(&mut self) -> &mut GatewayClient {
        &mut self.client
    }

    pub fn latest_wire_job(&self) -> Option<&GatewayMiningJob> {
        self.latest_wire_job.as_ref()
    }
}

impl JobSource for GatewaySource {
    fn source_name(&self) -> &'static str {
        "pearl-gateway"
    }

    fn poll_job(&mut self) -> Result<Option<MiningJob>> {
        let Some(wire) = self.client.get_mining_info()? else {
            return Ok(None);
        };
        let proposed_header = wire.proposed_header()?;
        let share_nbits = wire.effective_share_nbits()?;
        let (ancestor_header, ancestor_chain, _reused) =
            wire.select_ancestor(self.cached_ancestor.as_ref())?;
        self.cached_ancestor = Some(ancestor_header);
        let job_seq = self.next_job_seq;
        self.next_job_seq = self.next_job_seq.wrapping_add(1);
        self.latest_wire_job = Some(wire);

        Ok(Some(MiningJob {
            job_id: format!("gw-{job_seq}"),
            proposed_header,
            ancestor_header,
            ancestor_chain,
            share_nbits,
            block_nbits: proposed_header.nbits,
            m: self.m,
            n: self.n,
            k: self.k,
            lottery_h: self.policy.lottery_h as u32,
            lottery_w: self.policy.lottery_w as u32,
            nonce_seed: job_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        }))
    }

    fn submit_hit(&mut self, _hit: &ShareHit, proof_bytes: &[u8]) -> Result<bool> {
        let wire = self
            .latest_wire_job
            .as_ref()
            .ok_or_else(|| anyhow!("cannot submit hit before polling a gateway job"))?
            .clone();
        let proof = PlainProofV4::from_bytes(proof_bytes)
            .context("invalid PlainProofV4 bytes in submit_hit")?;
        self.client.submit_plain_proof_v4(&proof, &wire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Q8: stale-job rejections are told apart from invalid shares.
    #[test]
    fn stale_job_rejection_classification() {
        for stale in [
            "submitPlainProof error -32000: stale job (None)",
            "submitPlainProof error -32002: Stale share: job superseded (None)",
            "job not found",
            "Unknown job id 7f",
            "{\"code\":21,\"message\":\"job_not_found\"}",
        ] {
            assert!(is_stale_job_rejection(stale), "{stale}");
        }
        for not_stale in [
            "submitPlainProof error -32602: Invalid params (Some(\"bad proof\"))",
            "submitPlainProof error -32001: mining_paused (None)",
            "pool returned result=false",
            "low difficulty share",
            "share submit id=4 unacked after 15s",
            "",
        ] {
            assert!(!is_stale_job_rejection(not_stale), "{not_stale}");
        }
    }

    fn linked_hdr(prev: [u8; 32], tag: u8) -> BlockHeader {
        BlockHeader {
            incomplete: IncompleteBlockHeader {
                version: 4,
                prev_block: prev,
                merkle_root: [tag; 32],
                timestamp: 1_770_000_000 + u32::from(tag),
                nbits: 0x1e02_0000,
            },
            proof_commitment: [tag.wrapping_mul(5); 32],
        }
    }

    #[test]
    fn gateway_select_ancestor_rejects_unlinked_head_and_truncates_broken_tail() {
        let h0 = linked_hdr([0x01; 32], 1);
        let h1 = linked_hdr(h0.block_hash(), 2);
        let bogus = linked_hdr([0xFF; 32], 99);
        let proposed = IncompleteBlockHeader {
            version: 4,
            prev_block: h1.block_hash(),
            merkle_root: [0x33; 32],
            timestamp: 1_770_000_200,
            nbits: 0x1e02_0000,
        };

        // Valid head h1, broken tail bogus (even if cached == bogus, must not match!).
        let job = GatewayMiningJob {
            incomplete_header_bytes: BASE64.encode(proposed.to_bytes()),
            target: serde_json::Number::from(1_000_000u64),
            cert_version: CERT_VERSION_PLAIN_FP8,
            ancestor_headers: vec![
                BASE64.encode(h1.to_bytes()),
                BASE64.encode(bogus.to_bytes()),
            ],
        };
        let (sel, chain, reused) = job.select_ancestor(Some(&bogus)).unwrap();
        assert!(!reused);
        assert_eq!(sel.to_bytes(), h1.to_bytes());
        assert!(chain.is_empty());

        // Broken head (bogus does not match proposed.prev_block) must error.
        let bad_head = GatewayMiningJob {
            incomplete_header_bytes: BASE64.encode(proposed.to_bytes()),
            target: serde_json::Number::from(1_000_000u64),
            cert_version: CERT_VERSION_PLAIN_FP8,
            ancestor_headers: vec![BASE64.encode(bogus.to_bytes())],
        };
        assert!(bad_head.select_ancestor(None).is_err());
    }

    /// Track 3 (Pearl PR #541): in pool mode the gateway's `MiningJob.target` is the pool share
    /// target, and the reference miner verifies with `nbits_override = target_to_bits(target)`.
    /// `effective_share_nbits` must give the same compact bits (oracle: a literal port of
    /// upstream `target_to_bits` at `87f5b71a`).
    #[test]
    fn effective_share_nbits_matches_upstream_target_to_bits() {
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
        let proposed = IncompleteBlockHeader {
            version: 4,
            prev_block: [0x10; 32],
            merkle_root: [0x20; 32],
            timestamp: 1_770_000_000,
            // Network difficulty in the header: far harder than any share target below.
            nbits: 0x0300_0001,
        };
        let mut targets = vec![
            U256::from(0x80u64),
            U256::from(0x80_0000u64),
            U256::MAX >> 1,
        ];
        for bits in [0x207f_ffffu32, 0x1f00_ffff, 0x1e02_0000, 0x1d00_ffff] {
            let t = nbits_to_difficulty(bits);
            targets.extend([t, t + U256::from(1u64), t - U256::from(1u64)]);
        }
        for t in targets {
            let job = GatewayMiningJob {
                incomplete_header_bytes: BASE64.encode(proposed.to_bytes()),
                target: serde_json::from_str(&t.to_string()).unwrap(),
                cert_version: CERT_VERSION_PLAIN_FP8,
                ancestor_headers: Vec::new(),
            };
            let nbits = job.effective_share_nbits().unwrap();
            assert_eq!(nbits, upstream_target_to_bits(t), "target {t:#x}");
            assert_ne!(
                nbits, proposed.nbits,
                "the share target, not the header nbits"
            );
        }
    }
}

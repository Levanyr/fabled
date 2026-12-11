//! Native TLS (`rustls` + `ring` + `webpki-roots`), SPKI certificate pinning,
//! `SO_KEEPALIVE`, and single-owner full-duplex `StratumStream` transport.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64, STANDARD_NO_PAD as BASE64_NO_PAD};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls12_signature, verify_tls13_signature};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, Error as TlsError, RootCertStore,
    SignatureScheme, StreamOwned,
};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use sha2::{Digest, Sha256};
use socket2::{SockRef, TcpKeepalive};

/// Parsed Stratum pool endpoint with transport scheme (`tcp` vs `tls`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedStratumEndpoint {
    pub raw: String,
    pub host: String,
    pub port: u16,
    pub use_tls: bool,
}

impl ParsedStratumEndpoint {
    pub fn socket_addr_str(&self) -> String {
        if self.host.contains(':') && !self.host.starts_with('[') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Parses `stratum+ssl://`, `stratum+tls://`, `tls://`, `ssl://`, `stratum+tcp://`,
/// `tcp://`, or bare `host:port` endpoints (including bracketed IPv6 `[::1]:port`).
pub fn parse_stratum_endpoint(raw: &str) -> Result<ParsedStratumEndpoint> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "Stratum endpoint cannot be empty");

    let (use_tls, rest) = if let Some(r) = trimmed
        .strip_prefix("stratum+ssl://")
        .or_else(|| trimmed.strip_prefix("stratum+tls://"))
        .or_else(|| trimmed.strip_prefix("tls://"))
        .or_else(|| trimmed.strip_prefix("ssl://"))
    {
        (true, r)
    } else if let Some(r) = trimmed
        .strip_prefix("stratum+tcp://")
        .or_else(|| trimmed.strip_prefix("tcp://"))
    {
        (false, r)
    } else if trimmed.contains("://") {
        bail!("unsupported Stratum URL scheme in '{trimmed}'");
    } else {
        (false, trimmed)
    };

    let authority = rest.trim_end_matches('/');
    let (host, port_str) = if let Some(after_lbrack) = authority.strip_prefix('[') {
        let (h, p) = after_lbrack.split_once("]:").ok_or_else(|| {
            anyhow!("invalid IPv6 Stratum endpoint '{trimmed}' (expected [host]:port)")
        })?;
        (h, p)
    } else {
        let (h, p) = authority
            .rsplit_once(':')
            .ok_or_else(|| anyhow!("Stratum endpoint '{trimmed}' missing :port"))?;
        (h, p)
    };

    ensure!(
        !host.is_empty(),
        "Stratum endpoint '{trimmed}' has empty host"
    );
    let port: u16 = port_str
        .parse()
        .with_context(|| format!("invalid port '{port_str}' in Stratum endpoint '{trimmed}'"))?;
    ensure!(port > 0, "Stratum endpoint '{trimmed}' port must be > 0");

    Ok(ParsedStratumEndpoint {
        raw: trimmed.to_string(),
        host: host.to_string(),
        port,
        use_tls,
    })
}

/// TLS verification controls for `stratum+ssl://` / `stratum+tls://` connections.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TlsOptions {
    /// Optional base64-encoded SHA-256 hash of the server leaf certificate's DER SubjectPublicKeyInfo.
    pub spki_pin: Option<String>,
    /// Opt-in bypass of CA chain/hostname verification (prints a loud warning on every connect).
    pub insecure: bool,
}

// ---- Minimal Exact ASN.1 DER TLV Parser for X.509 SubjectPublicKeyInfo ----

fn der_read_tlv(input: &[u8]) -> Result<(u8, &[u8], &[u8], &[u8])> {
    ensure!(!input.is_empty(), "truncated DER TLV");
    let tag = input[0];
    ensure!(input.len() >= 2, "truncated DER length");
    let (len, hdr_len) = if (input[1] & 0x80) == 0 {
        (usize::from(input[1]), 2usize)
    } else {
        let num_octets = usize::from(input[1] & 0x7F);
        ensure!(
            num_octets > 0 && num_octets <= 4 && input.len() >= 2 + num_octets,
            "invalid DER length encoding"
        );
        let mut l = 0usize;
        for &b in &input[2..2 + num_octets] {
            l = (l << 8) | usize::from(b);
        }
        (l, 2 + num_octets)
    };
    let end = hdr_len
        .checked_add(len)
        .ok_or_else(|| anyhow!("DER length overflow"))?;
    ensure!(end <= input.len(), "DER element exceeds buffer length");
    Ok((tag, &input[..end], &input[hdr_len..end], &input[end..]))
}

/// Extracts the exact DER-encoded `SubjectPublicKeyInfo` TLV bytes from an X.509 certificate.
pub fn extract_spki_der(cert_der: &[u8]) -> Result<&[u8]> {
    // Certificate ::= SEQUENCE { tbsCertificate TBSCertificate, ... }
    let (cert_tag, _, cert_body, _) = der_read_tlv(cert_der)?;
    ensure!(cert_tag == 0x30, "X.509 Certificate must be a DER SEQUENCE");

    // TBSCertificate ::= SEQUENCE { [0] EXPLICIT version OPTIONAL, serialNumber, signature, issuer, validity, subject, subjectPublicKeyInfo, ... }
    let (tbs_tag, _, mut cur, _) = der_read_tlv(cert_body)?;
    ensure!(tbs_tag == 0x30, "TBSCertificate must be a DER SEQUENCE");

    // Optional explicit tag [0] (0xA0) for version
    let (first_tag, _, _, after_first) = der_read_tlv(cur)?;
    if first_tag == 0xA0 {
        cur = after_first;
    }

    // Skip 5 mandatory fields: serialNumber, signature, issuer, validity, subject
    for _ in 0..5 {
        let (_, _, _, rest) = der_read_tlv(cur)?;
        cur = rest;
    }

    // Next element is SubjectPublicKeyInfo (SEQUENCE)
    let (spki_tag, spki_full_tlv, _, _) = der_read_tlv(cur)?;
    ensure!(
        spki_tag == 0x30,
        "X.509 SubjectPublicKeyInfo must be a DER SEQUENCE (got tag {spki_tag:#04x})"
    );
    Ok(spki_full_tlv)
}

/// Computes the standard Base64-encoded SHA-256 digest of a certificate's SubjectPublicKeyInfo.
pub fn spki_sha256_b64(cert_der: &[u8]) -> Result<String> {
    let spki = extract_spki_der(cert_der)?;
    let digest = Sha256::digest(spki);
    Ok(BASE64.encode(digest))
}

/// Parses a user-provided SPKI pin (`<B64_SHA256>` or `sha256//<B64_SHA256>`).
pub fn parse_spki_pin(raw: &str) -> Result<[u8; 32]> {
    let trimmed = raw.trim();
    let b64 = trimmed
        .strip_prefix("sha256//")
        .or_else(|| trimmed.strip_prefix("SHA256//"))
        .or_else(|| trimmed.strip_prefix("sha256:"))
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed)
        .trim();
    let bytes = BASE64
        .decode(b64.as_bytes())
        .or_else(|_| BASE64_NO_PAD.decode(b64.as_bytes()))
        .with_context(|| format!("invalid base64 in --tls-spki-pin '{raw}'"))?;
    ensure!(
        bytes.len() == 32,
        "--tls-spki-pin must decode to 32-byte SHA-256 digest (got {} bytes)",
        bytes.len()
    );
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

#[derive(Debug)]
struct SpkiPinnedVerifier {
    expected_sha256: [u8; 32],
    supported: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for SpkiPinnedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, TlsError> {
        let spki = extract_spki_der(end_entity.as_ref())
            .map_err(|_| TlsError::InvalidCertificate(rustls::CertificateError::BadEncoding))?;
        let digest = Sha256::digest(spki);
        if digest.as_slice() == self.expected_sha256 {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(TlsError::InvalidCertificate(
                rustls::CertificateError::Other(rustls::OtherError(Arc::new(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "TLS SPKI pin mismatch: server={} expected={}",
                        BASE64.encode(digest),
                        BASE64.encode(self.expected_sha256)
                    ),
                )))),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.supported.supported_schemes()
    }
}

#[derive(Debug)]
struct InsecureSkipCertVerifier {
    supported: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for InsecureSkipCertVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, TlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.supported.supported_schemes()
    }
}

pub fn build_tls_client_config(opts: &TlsOptions) -> Result<Arc<ClientConfig>> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let supported = provider.signature_verification_algorithms;
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("failed to configure rustls protocol versions")?;

    let cfg = if let Some(ref pin_raw) = opts.spki_pin {
        let expected_sha256 = parse_spki_pin(pin_raw)?;
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(SpkiPinnedVerifier {
                expected_sha256,
                supported,
            }))
            .with_no_client_auth()
    } else if opts.insecure {
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(InsecureSkipCertVerifier { supported }))
            .with_no_client_auth()
    } else {
        let roots = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        builder.with_root_certificates(roots).with_no_client_auth()
    };

    Ok(Arc::new(cfg))
}

/// Enables TCP `SO_KEEPALIVE` (`30s` idle, `10s` interval, `3` probes) on `stream`.
pub fn configure_tcp_keepalive(stream: &TcpStream) {
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "freebsd"))]
    let keepalive = keepalive.with_retries(3);
    let _ = SockRef::from(stream).set_tcp_keepalive(&keepalive);
}

/// `TcpStream` wrapper that fails with `TimedOut` once an armed deadline has passed, checked
/// before every socket syscall.
///
/// `rustls` loops over the transport internally (`complete_io` until the handshake finishes,
/// record reassembly inside `StreamOwned::read`), so a per-syscall `SO_RCVTIMEO` alone cannot
/// bound a peer that drips one byte per interval. The armed deadline can, because every one of
/// those inner reads and writes passes through here.
pub struct DeadlineTcp {
    sock: TcpStream,
    deadline: Option<Instant>,
}

impl DeadlineTcp {
    fn new(sock: TcpStream) -> Self {
        Self {
            sock,
            deadline: None,
        }
    }

    fn check_deadline(&self) -> io::Result<()> {
        match self.deadline {
            Some(d) if Instant::now() >= d => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Stratum TLS I/O deadline elapsed",
            )),
            _ => Ok(()),
        }
    }
}

impl Read for DeadlineTcp {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.check_deadline()?;
        self.sock.read(buf)
    }
}

impl Write for DeadlineTcp {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.check_deadline()?;
        self.sock.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.sock.flush()
    }
}

/// Single-owner full-duplex transport supporting plaintext TCP and native `rustls` TLS.
pub enum StratumStream {
    Plain(DeadlineTcp),
    Tls(Box<StreamOwned<ClientConnection, DeadlineTcp>>),
}

impl StratumStream {
    pub fn connect(
        ep: &ParsedStratumEndpoint,
        connect_timeout: Duration,
        io_timeout: Duration,
        tls_opts: &TlsOptions,
    ) -> Result<Self> {
        Self::connect_interruptible(ep, connect_timeout, io_timeout, tls_opts, None)
    }

    pub fn connect_interruptible(
        ep: &ParsedStratumEndpoint,
        connect_timeout: Duration,
        io_timeout: Duration,
        tls_opts: &TlsOptions,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let addr_str = ep.socket_addr_str();
        let addrs: Vec<_> = addr_str
            .to_socket_addrs()
            .with_context(|| format!("failed to resolve Stratum endpoint '{addr_str}'"))?
            .collect();
        ensure!(
            !addrs.is_empty(),
            "no socket addresses resolved for '{addr_str}'"
        );

        let mut last_err = None;
        let mut connected = None;
        for sock_addr in addrs {
            // `TcpStream::connect_timeout` cannot be interrupted, so with a stop flag the full
            // configured `connect_timeout` budget is spent in attempts of at most 2 s, with a
            // stop check between them. Without a stop flag this is a single plain attempt.
            let addr_deadline = Instant::now() + connect_timeout;
            let attempt = loop {
                if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                    bail!("Stratum connect cancelled by stop signal");
                }
                let remaining = addr_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "connection timed out",
                    ));
                }
                let step_timeout = if stop.is_some() {
                    remaining.min(Duration::from_secs(2))
                } else {
                    remaining
                };
                match TcpStream::connect_timeout(&sock_addr, step_timeout) {
                    Err(e)
                        if stop.is_some()
                            && e.kind() == io::ErrorKind::TimedOut
                            && Instant::now() < addr_deadline =>
                    {
                        continue;
                    }
                    other => break other,
                }
            };
            match attempt {
                Ok(s) => {
                    connected = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let sock = connected.ok_or_else(|| {
            let e = last_err.unwrap_or_else(|| io::Error::other("connection failed"));
            anyhow!("failed to connect Stratum endpoint {addr_str}: {e}")
        })?;

        sock.set_nodelay(true)?;
        sock.set_read_timeout(Some(io_timeout))?;
        sock.set_write_timeout(Some(io_timeout))?;
        configure_tcp_keepalive(&sock);

        if !ep.use_tls {
            return Ok(Self::Plain(DeadlineTcp::new(sock)));
        }

        if tls_opts.insecure && tls_opts.spki_pin.is_none() {
            eprintln!(
                "[stratum][SECURITY WARNING] connecting to {} with --tls-insecure (certificate verification DISABLED)",
                ep.raw
            );
        }

        let client_cfg = build_tls_client_config(tls_opts)?;
        let server_name = ServerName::try_from(ep.host.clone())
            .map_err(|_| anyhow!("invalid TLS server name '{}'", ep.host))?;
        let mut tls_conn = ClientConnection::new(client_cfg, server_name)
            .with_context(|| format!("failed to initialize TLS client for {}", ep.raw))?;

        // Enforce a hard total deadline across the entire TLS handshake (prevents slow-drip pin).
        // `complete_io` keeps looping while the peer makes any progress, so the deadline is armed
        // on the transport itself and re-armed per slice to keep the stop flag responsive.
        let mut sock = DeadlineTcp::new(sock);
        let hs_deadline = Instant::now() + io_timeout;
        while tls_conn.is_handshaking() {
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                bail!("TLS handshake with {} cancelled by stop signal", ep.raw);
            }
            let Some(remaining) = hs_deadline.checked_duration_since(Instant::now()) else {
                bail!("TLS handshake timed out with {}", ep.raw);
            };
            if remaining.is_zero() {
                bail!("TLS handshake timed out with {}", ep.raw);
            }
            let slice = if stop.is_some() {
                remaining.min(Duration::from_millis(200))
            } else {
                remaining
            };
            sock.sock.set_read_timeout(Some(slice))?;
            sock.sock.set_write_timeout(Some(slice))?;
            sock.deadline = Some(Instant::now() + slice);
            match tls_conn.complete_io(&mut sock) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if (e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut)
                        && Instant::now() < hs_deadline =>
                {
                    continue;
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("TLS handshake failed with {}", ep.raw));
                }
            }
        }
        sock.deadline = None;
        sock.sock.set_read_timeout(Some(io_timeout))?;
        sock.sock.set_write_timeout(Some(io_timeout))?;

        Ok(Self::Tls(Box::new(StreamOwned::new(tls_conn, sock))))
    }

    /// Arms (`Some`) or clears (`None`) a hard wall-clock deadline for transport I/O (both plain
    /// TCP and TLS). Once it passes, reads and writes fail with `TimedOut` even while the peer
    /// drips bytes or stalls partial writes.
    pub fn set_io_deadline(&mut self, deadline: Option<Instant>) {
        match self {
            Self::Plain(s) => s.deadline = deadline,
            Self::Tls(s) => s.sock.deadline = deadline,
        }
    }

    pub fn set_read_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.sock.set_read_timeout(Some(timeout)),
            Self::Tls(s) => s.sock.sock.set_read_timeout(Some(timeout)),
        }
    }

    pub fn set_write_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.sock.set_write_timeout(Some(timeout)),
            Self::Tls(s) => s.sock.sock.set_write_timeout(Some(timeout)),
        }
    }

    pub fn set_nonblocking(&mut self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.sock.set_nonblocking(nonblocking),
            Self::Tls(s) => s.sock.sock.set_nonblocking(nonblocking),
        }
    }

    #[cfg(unix)]
    pub fn as_raw_fd(&self) -> std::os::unix::io::RawFd {
        use std::os::unix::io::AsRawFd;
        match self {
            Self::Plain(s) => s.sock.as_raw_fd(),
            Self::Tls(s) => s.sock.sock.as_raw_fd(),
        }
    }
}

impl Read for StratumStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for StratumStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

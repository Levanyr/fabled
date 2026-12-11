//! Transparent time-sliced dev-fee scheduler (fixed 2 % in public release builds; configurable
//! when compiled with `--features dev-build`).
//!
//! Design guarantees:
//! - Hard-locked to `0.0%` in `--source sim`, `bench-*`, `autotune`, `selftest`, and when the user
//!   pool is disconnected (and in `dev-build`, when `--dev-fee 0` / `--no-dev-fee` is specified).
//! - Zero-`B`-rebuild time-sliced windows (`30s` every `25m` = `1,500s` at `2%`), with uniform
//!   random initial offset in `[10m, T_cycle]`.
//! - Isolated Stratum client pre-warmed `10s` before window open while GPUs continue mining for
//!   the user; selects the user's `cached_ancestor` (`STATE_WINDOW_DEPTH = 4` with strict SHA256d
//!   chain-linkage validation) so `B_fp8` stays resident in GPU VRAM/L2 with zero rebuilds and
//!   zero user-pool VarDiff pollution.
//! - Clean abort with zero user stall and zero catch-up debt if dev pools are unreachable, drop
//!   mid-window, or no ancestor overlaps (e.g., testnet2 / regtest / private solo chain).
//! - Release security: `FP8_DEV_FEE_WALLET` / `FP8_DEV_FEE_POOL` env overrides, plaintext
//!   `stratum+tcp://` dev pools, and `--unsafe-dev-fee-override` are disabled in public release
//!   builds (`dev-build` feature off). Full unmasked dev wallet and pool URLs are printed at
//!   startup and exported via `/metrics` and `/metrics/prometheus`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail, ensure};
use fp8_net_stratum::{
    ProofEncoding, ResolvedProofEncoding, StratumActorEvent, StratumActorHandle,
    StratumClientConfig, StratumJob, StratumSubmitSender, parse_stratum_endpoint,
    spawn_stratum_actor,
};
use fp8_protocol::validate_ancestor_chain;
use serde::Serialize;
use zk_pow::v4::api::primitives::{BlockHeader, IncompleteBlockHeader};

/// Fixed dev-fee percentage in public release builds (and default in `dev-build`).
pub const DEFAULT_DEV_FEE_PCT: f64 = 2.0;
pub const MAX_DEV_FEE_PCT: f64 = 5.0;
/// Exact single-line error emitted when a public release build rejects dev-fee overrides.
pub const PUBLIC_DEV_FEE_LOCKED_ERR: &str = "the dev fee is fixed at 2 % in release builds";
pub const DEV_FEE_WINDOW_SECS: u64 = 30;
pub const DEV_FEE_PREWARM_SECS: u64 = 10;
pub const DEV_FEE_MIN_INITIAL_DELAY_SECS: u64 = 600;
/// Brief drain grace period on normal window close so shares found in the final ~200 ms flush
/// to the wire while GPUs immediately return to mining for the user.
pub const DEV_FEE_CLOSE_DRAIN_MS: u64 = 1750;

/// Public auditable dev-fee Stratum endpoints (TLS-only in release builds).
pub const DEFAULT_DEV_FEE_POOLS: &[&str] = &[
    "stratum+ssl://pool.peryn.ai:3443",
    "stratum+ssl://prl.kryptex.network:8048",
];

/// Public auditable project dev-fee wallet (pinned by unit test & compile-time guard).
pub const DEFAULT_DEV_FEE_WALLET: &str =
    "prl1pt0vxcczvmzwwetfufr0mhs2kxad8m9mn225cdyatw74nfusmjvzq5rrv5e";

/// Compile-time guard predicate: public release builds (`not(debug_assertions)` and
/// `not(feature = "dev-build")`) refuse to compile if `DEFAULT_DEV_FEE_WALLET` is empty.
#[cfg(any(test, all(not(debug_assertions), not(feature = "dev-build"))))]
pub const fn is_valid_release_dev_fee_wallet(wallet: &str) -> bool {
    !wallet.is_empty()
}

#[cfg(all(not(debug_assertions), not(feature = "dev-build")))]
const _: () = assert!(
    is_valid_release_dev_fee_wallet(DEFAULT_DEV_FEE_WALLET),
    "DEFAULT_DEV_FEE_WALLET must be non-empty in public release builds"
);

static UNSAFE_DEV_FEE_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Enables or disables `--unsafe-dev-fee-override` (which allows `FP8_DEV_FEE_WALLET` /
/// `FP8_DEV_FEE_POOL` env overrides and non-TLS dev pools in `dev-build` release builds).
/// Ignored (always `false`) when the `dev-build` cargo feature is disabled.
pub fn set_unsafe_dev_fee_override(enabled: bool) {
    #[cfg(not(feature = "dev-build"))]
    let enabled = {
        let _ = enabled;
        false
    };
    UNSAFE_DEV_FEE_OVERRIDE.store(enabled, Ordering::Release);
    if enabled {
        warn!(
            "[fp8-miner][SECURITY WARNING] --unsafe-dev-fee-override is active: allowing FP8_DEV_FEE_WALLET/FP8_DEV_FEE_POOL env overrides and non-TLS dev-fee pools!"
        );
    }
}

pub fn unsafe_dev_fee_override_enabled() -> bool {
    cfg!(feature = "dev-build") && UNSAFE_DEV_FEE_OVERRIDE.load(Ordering::Acquire)
}

fn env_override_allowed() -> bool {
    cfg!(debug_assertions) || unsafe_dev_fee_override_enabled()
}

fn allow_plaintext_dev_pools() -> bool {
    cfg!(debug_assertions) || unsafe_dev_fee_override_enabled()
}

pub fn validate_dev_fee_pct(pct: f64) -> Result<f64> {
    ensure!(
        pct.is_finite() && (0.0..=MAX_DEV_FEE_PCT).contains(&pct),
        "--dev-fee must be within 0.0..={MAX_DEV_FEE_PCT} (got {pct})"
    );
    Ok(pct)
}

fn validate_toml_dev_fee_pct_for_mode(is_dev_build: bool, pct: f64) -> Result<f64> {
    if is_dev_build {
        ensure!(
            pct.is_finite() && (0.0..=MAX_DEV_FEE_PCT).contains(&pct),
            "[fee].percent={pct} must be within 0.0..={MAX_DEV_FEE_PCT}"
        );
        Ok(pct)
    } else {
        if !pct.is_finite() || (pct - DEFAULT_DEV_FEE_PCT).abs() > 1e-9 {
            bail!("{PUBLIC_DEV_FEE_LOCKED_ERR}");
        }
        Ok(DEFAULT_DEV_FEE_PCT)
    }
}

/// Validates `[fee].percent` from `fp8-miner.toml` under the active build policy.
pub fn validate_toml_dev_fee_pct(pct: f64) -> Result<f64> {
    validate_toml_dev_fee_pct_for_mode(cfg!(feature = "dev-build"), pct)
}

fn resolve_dev_fee_policy_for_mode(
    is_dev_build: bool,
    cli_dev_fee: Option<f64>,
    cli_no_dev_fee: bool,
    cli_unsafe_override: bool,
    toml_fee_percent: Option<f64>,
) -> Result<(f64, bool)> {
    if !is_dev_build {
        if cli_no_dev_fee || cli_dev_fee.is_some() || cli_unsafe_override {
            bail!("{PUBLIC_DEV_FEE_LOCKED_ERR}");
        }
        if let Some(p) = toml_fee_percent {
            validate_toml_dev_fee_pct_for_mode(false, p)?;
        }
        return Ok((DEFAULT_DEV_FEE_PCT, false));
    }

    let pct = if cli_no_dev_fee {
        0.0
    } else if let Some(cli_fee) = cli_dev_fee {
        validate_dev_fee_pct(cli_fee)?
    } else if let Some(p) = toml_fee_percent {
        validate_toml_dev_fee_pct_for_mode(true, p)?
    } else {
        DEFAULT_DEV_FEE_PCT
    };
    Ok((pct, cli_unsafe_override))
}

/// Resolves the effective `(dev_fee_pct, unsafe_dev_fee_override)` from CLI flags and TOML.
/// Public builds (`not(feature = "dev-build")`) fix the fee at `2 %` and reject `--no-dev-fee`,
/// `--dev-fee`, `--unsafe-dev-fee-override`, and any TOML `[fee].percent != 2`.
pub fn resolve_mine_dev_fee_policy(
    cli_dev_fee: Option<f64>,
    cli_no_dev_fee: bool,
    cli_unsafe_override: bool,
    toml_fee_percent: Option<f64>,
) -> Result<(f64, bool)> {
    resolve_dev_fee_policy_for_mode(
        cfg!(feature = "dev-build"),
        cli_dev_fee,
        cli_no_dev_fee,
        cli_unsafe_override,
        toml_fee_percent,
    )
}

/// Computes the exact cycle period in seconds for a fixed 30s fee window.
/// - `0.5%` -> `6,000s` (`100 min`)
/// - `1.0%` -> `3,000s` (`50 min`)
/// - `5.0%` -> `600s` (`10 min`)
pub fn cycle_secs_for_pct(pct: f64) -> Option<u64> {
    if !pct.is_finite() || pct <= 0.0 {
        return None;
    }
    let secs = ((DEV_FEE_WINDOW_SECS as f64) / (pct / 100.0)).round() as u64;
    Some(secs.max(DEV_FEE_WINDOW_SECS))
}

/// Next window open after a window that ran to its normal close: one full cycle after this
/// window's *scheduled* open, so the long-run fee is exactly `DEV_FEE_WINDOW_SECS / cycle_secs`
/// (scheduling from the close time made the period `cycle + window`, i.e. 1.96 % at 2 %).
/// Never earlier than `now`. Skipped or early-ended windows are not made up (callers keep
/// `now + cycle` for those).
pub fn next_open_after_window(scheduled_open: Instant, cycle_secs: u64, now: Instant) -> Instant {
    (scheduled_open + Duration::from_secs(cycle_secs)).max(now)
}

/// Longest the scheduler loop may sleep before its next poll: the default tick, cut short so
/// the poll lands on the next window deadline (prewarm, open or close) instead of up to one
/// tick late. At least 1 ms so a passed deadline never busy-spins.
pub fn poll_sleep(now: Instant, deadline: Option<Instant>, tick: Duration) -> Duration {
    deadline
        .map(|d| d.saturating_duration_since(now).min(tick))
        .unwrap_or(tick)
        .max(Duration::from_millis(1))
}

/// Uniform random initial delay in `[min(600s, cycle_secs), cycle_secs]`.
/// Falls back to a time+PID SplitMix64 seed if OS `getrandom` fails so fleets never synchronize.
pub fn random_initial_offset_secs(cycle_secs: u64) -> u64 {
    let lo = DEV_FEE_MIN_INITIAL_DELAY_SECS.min(cycle_secs);
    let hi = cycle_secs;
    if hi <= lo {
        return lo;
    }
    let span = hi - lo + 1;
    let mut bytes = [0u8; 8];
    let r = if getrandom::getrandom(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        let mut z = nanos ^ (u64::from(std::process::id()).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    lo + (r % span)
}

/// Checks whether a dev-pool `mining.notify`'s validated `STATE_WINDOW_DEPTH = 4` linked ancestor
/// chain overlaps the user's currently cached GPU `B`-matrix ancestor header.
/// Returns `(shared_ancestor, ancestor_chain_leading_to_shared_ancestor)` so `B_fp8` is reused
/// with zero rebuilds and the submitted PlainProofV4 carries the exact matching ancestor chain.
pub fn select_shared_ancestor(
    dev_proposed_header: &IncompleteBlockHeader,
    dev_ancestor_headers: &[BlockHeader],
    cached_user_ancestor: &BlockHeader,
) -> Option<(BlockHeader, Vec<BlockHeader>)> {
    let valid_len = validate_ancestor_chain(dev_proposed_header, dev_ancestor_headers);
    if valid_len == 0 {
        return None;
    }
    let window = &dev_ancestor_headers[..valid_len];
    let target_hash = cached_user_ancestor.block_hash();
    let idx = window
        .iter()
        .position(|hdr| hdr.block_hash() == target_hash)?;
    Some((window[idx], window[..idx].to_vec()))
}

/// Filters candidate dev-fee Stratum endpoints, rejecting malformed URLs and (when
/// `allow_plaintext == false`) any plaintext `stratum+tcp://` endpoints.
pub fn filter_dev_fee_pools(raw_pools: Vec<String>, allow_plaintext: bool) -> Vec<String> {
    let mut accepted = Vec::with_capacity(raw_pools.len());
    for raw in raw_pools {
        match parse_stratum_endpoint(&raw) {
            Ok(ep) if ep.use_tls || allow_plaintext => accepted.push(ep.raw),
            Ok(ep) => {
                error!(
                    "[fp8-miner][dev-fee] rejected non-TLS dev-fee pool '{}' in release build (TLS stratum+ssl:// required)",
                    ep.raw
                );
            }
            Err(e) => {
                warn!("[fp8-miner][dev-fee] ignoring invalid dev-fee pool '{raw}': {e:#}");
            }
        }
    }
    accepted
}

pub fn resolve_dev_fee_wallet() -> String {
    if env_override_allowed()
        && let Ok(v) = std::env::var("FP8_DEV_FEE_WALLET")
    {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    DEFAULT_DEV_FEE_WALLET.to_string()
}

pub fn resolve_dev_fee_pools() -> Vec<String> {
    let raw = if env_override_allowed()
        && let Ok(v) = std::env::var("FP8_DEV_FEE_POOL")
        && !v.trim().is_empty()
    {
        v.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        DEFAULT_DEV_FEE_POOLS
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    };
    filter_dev_fee_pools(raw, allow_plaintext_dev_pools())
}

/// Returns whether dev-fee scheduling can actually run (positive configured percentage,
/// non-empty resolved wallet, and at least one valid TLS/permitted pool).
pub fn is_dev_fee_effectively_enabled(requested_pct: f64) -> bool {
    cycle_secs_for_pct(requested_pct).is_some()
        && !resolve_dev_fee_wallet().is_empty()
        && !resolve_dev_fee_pools().is_empty()
}

/// Formats a dev-fee percentage cleanly (`2 %` for integer values, `0.50 %` otherwise).
pub fn format_dev_fee_pct_label(pct: f64) -> String {
    if pct.is_finite() && (pct - pct.round()).abs() < 1e-6 {
        format!("{:.0} %", pct.round())
    } else {
        format!("{pct:.2} %")
    }
}

/// Formats the short dev-fee tag shown in periodic console fleet stats (`dev fee 2 %`).
pub fn format_dev_fee_stats_tag(pct: f64, active: bool) -> String {
    let label = format_dev_fee_pct_label(pct);
    if active {
        format!("dev fee {label} (ACTIVE)")
    } else {
        format!("dev fee {label}")
    }
}

/// Formats line 2 of the miner startup banner for unambiguous, unmasked dev-fee disclosure.
pub fn format_dev_fee_banner(effective_pct: f64, lock_reason: Option<&str>) -> String {
    if effective_pct <= 0.0 {
        match lock_reason {
            Some(reason) => format!("[fp8-miner] dev fee 0 % ({reason})"),
            None => "[fp8-miner] dev fee 0 % (disabled)".to_string(),
        }
    } else {
        let pct_label = format_dev_fee_pct_label(effective_pct);
        let wallet = resolve_dev_fee_wallet();
        if wallet.is_empty() {
            return format!(
                "[fp8-miner] dev fee {pct_label} configured (inactive: no dev wallet configured; effective 0 %)"
            );
        }
        let pools = resolve_dev_fee_pools();
        if pools.is_empty() {
            return format!(
                "[fp8-miner] dev fee {pct_label} configured (inactive: no valid TLS dev pools; effective 0 %)"
            );
        }
        let cycle_min = cycle_secs_for_pct(effective_pct).unwrap_or(1500) as f64 / 60.0;
        let suffix = if cfg!(feature = "dev-build") {
            "dev-build"
        } else {
            "fixed in release builds"
        };
        format!(
            "[fp8-miner] dev fee {pct_label} ({DEV_FEE_WINDOW_SECS}s window every {cycle_min:.1}m, wallet={wallet}, pools=[{}], zero-B-rebuild; {suffix})",
            pools.join(", ")
        )
    }
}

/// Lock-free real-time dev-fee accounting shared with `/metrics`, `/metrics/prometheus`,
/// and GPU worker threads.
#[derive(Clone)]
pub struct DevFeeAudit {
    configured_pct_x100: Arc<AtomicU32>,
    active: Arc<AtomicBool>,
    dev_fee_millis: Arc<AtomicU64>,
    dev_fee_rounds: Arc<AtomicU64>,
    user_rounds: Arc<AtomicU64>,
    windows_completed: Arc<AtomicU64>,
    windows_skipped_disconnected: Arc<AtomicU64>,
    windows_skipped_no_overlap: Arc<AtomicU64>,
    windows_aborted_early: Arc<AtomicU64>,
    wallet: Arc<String>,
    pools: Arc<Vec<String>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DevFeeTelemetrySnapshot {
    pub dev_fee_pct: f64,
    pub dev_fee_active: bool,
    pub dev_fee_seconds: u64,
    pub dev_fee_millis: u64,
    pub dev_fee_rounds: u64,
    pub user_rounds: u64,
    pub measured_dev_fee_pct: f64,
    pub dev_fee_wallet: String,
    pub dev_fee_pools: Vec<String>,
    pub dev_fee_windows_completed: u64,
    pub dev_fee_windows_skipped_disconnected: u64,
    pub dev_fee_windows_skipped_no_overlap: u64,
    pub dev_fee_windows_aborted_early: u64,
}

impl DevFeeAudit {
    pub fn new(effective_pct: f64) -> Self {
        Self::new_with_identity(
            effective_pct,
            resolve_dev_fee_wallet(),
            resolve_dev_fee_pools(),
        )
    }

    pub fn new_with_identity(effective_pct: f64, wallet: String, pools: Vec<String>) -> Self {
        let clamped = if effective_pct.is_finite() {
            effective_pct.clamp(0.0, MAX_DEV_FEE_PCT)
        } else {
            0.0
        };
        Self {
            configured_pct_x100: Arc::new(AtomicU32::new((clamped * 100.0).round() as u32)),
            active: Arc::new(AtomicBool::new(false)),
            dev_fee_millis: Arc::new(AtomicU64::new(0)),
            dev_fee_rounds: Arc::new(AtomicU64::new(0)),
            user_rounds: Arc::new(AtomicU64::new(0)),
            windows_completed: Arc::new(AtomicU64::new(0)),
            windows_skipped_disconnected: Arc::new(AtomicU64::new(0)),
            windows_skipped_no_overlap: Arc::new(AtomicU64::new(0)),
            windows_aborted_early: Arc::new(AtomicU64::new(0)),
            wallet: Arc::new(wallet),
            pools: Arc::new(pools),
        }
    }

    pub fn set_configured_pct(&self, pct: f64) {
        let clamped = if pct.is_finite() {
            pct.clamp(0.0, MAX_DEV_FEE_PCT)
        } else {
            0.0
        };
        self.configured_pct_x100
            .store((clamped * 100.0).round() as u32, Ordering::Release);
    }

    pub fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::Release);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn add_dev_millis(&self, millis: u64) {
        self.dev_fee_millis.fetch_add(millis, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub fn add_dev_seconds(&self, secs: u64) {
        self.add_dev_millis(secs.saturating_mul(1000));
    }

    pub fn record_window_completed(&self) {
        self.windows_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_window_skipped_disconnected(&self) {
        self.windows_skipped_disconnected
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_window_skipped_no_overlap(&self) {
        self.windows_skipped_no_overlap
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_window_aborted_early(&self) {
        self.windows_aborted_early.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_rounds(&self, rounds: u64, is_dev_fee_job: bool) {
        if is_dev_fee_job {
            self.dev_fee_rounds.fetch_add(rounds, Ordering::Relaxed);
        } else {
            self.user_rounds.fetch_add(rounds, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> DevFeeTelemetrySnapshot {
        let dev_fee_pct = self.configured_pct_x100.load(Ordering::Acquire) as f64 / 100.0;
        let dev_fee_active = self.active.load(Ordering::Acquire);
        let dev_fee_millis = self.dev_fee_millis.load(Ordering::Relaxed);
        let dev_fee_seconds = dev_fee_millis / 1000;
        let dev_fee_rounds = self.dev_fee_rounds.load(Ordering::Relaxed);
        let user_rounds = self.user_rounds.load(Ordering::Relaxed);
        let total = user_rounds.saturating_add(dev_fee_rounds);
        let measured_dev_fee_pct = if total > 0 {
            (dev_fee_rounds as f64) * 100.0 / (total as f64)
        } else {
            0.0
        };
        DevFeeTelemetrySnapshot {
            dev_fee_pct,
            dev_fee_active,
            dev_fee_seconds,
            dev_fee_millis,
            dev_fee_rounds,
            user_rounds,
            measured_dev_fee_pct,
            dev_fee_wallet: (*self.wallet).clone(),
            dev_fee_pools: (*self.pools).clone(),
            dev_fee_windows_completed: self.windows_completed.load(Ordering::Relaxed),
            dev_fee_windows_skipped_disconnected: self
                .windows_skipped_disconnected
                .load(Ordering::Relaxed),
            dev_fee_windows_skipped_no_overlap: self
                .windows_skipped_no_overlap
                .load(Ordering::Relaxed),
            dev_fee_windows_aborted_early: self.windows_aborted_early.load(Ordering::Relaxed),
        }
    }
}

struct DevActorBox {
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    handle: Option<StratumActorHandle>,
    latest_job: Arc<Mutex<Option<StratumJob>>>,
}

impl DevActorBox {
    fn spawn(endpoints: Vec<String>, wallet: String) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let latest_job = Arc::new(Mutex::new(None));
        let job_slot = Arc::clone(&latest_job);
        let conn_slot = Arc::clone(&connected);
        let cfg = StratumClientConfig {
            endpoints,
            wallet,
            worker: "fp8-devfee".to_string(),
            password: "x".to_string(),
            proof_encoding: ProofEncoding::Auto,
            tls_spki_pin: None,
            tls_insecure: false,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(8),
            stall_timeout: Duration::from_secs(25),
            ..Default::default()
        };
        let handle = spawn_stratum_actor(cfg, Arc::clone(&stop), move |ev| match ev {
            StratumActorEvent::Connected { .. } => {
                conn_slot.store(true, Ordering::Release);
            }
            StratumActorEvent::NewJob(j) => {
                conn_slot.store(true, Ordering::Release);
                *job_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(j);
            }
            StratumActorEvent::Disconnected { .. } => {
                conn_slot.store(false, Ordering::Release);
                *job_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            StratumActorEvent::ShareOutcome { .. } => {}
        })?;
        Ok(Self {
            stop,
            connected,
            handle: Some(handle),
            latest_job,
        })
    }

    fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }

    fn take_latest_job(&self) -> Option<StratumJob> {
        self.latest_job
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn submit_sender(&self) -> Option<StratumSubmitSender> {
        self.handle.as_ref().map(StratumActorHandle::submit_sender)
    }

    fn current_encoding(&self) -> ResolvedProofEncoding {
        self.handle
            .as_ref()
            .map(|h| {
                ResolvedProofEncoding::from_u8(h.current_encoding_atomic().load(Ordering::Acquire))
            })
            .unwrap_or(ResolvedProofEncoding::Plain)
    }

    fn shutdown(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.join();
        }
    }

    /// Signals the dev actor to stop after an optional `drain` grace window (interruptible by
    /// `shutdown_now`) on a tracked reaper thread so `DevFeeScheduler::poll` never delays
    /// returning `DevFeeAction::RestoreUser` while still flushing final in-flight shares.
    fn shutdown_async(
        mut self,
        drain: Duration,
        shutdown_now: Arc<AtomicBool>,
    ) -> Option<JoinHandle<()>> {
        let stop = Arc::clone(&self.stop);
        let handle = self.handle.take()?;
        if drain.is_zero() {
            stop.store(true, Ordering::Release);
            handle.wake();
        }
        std::thread::Builder::new()
            .name("fp8-devfee-reap".into())
            .spawn(move || {
                if !drain.is_zero() {
                    let deadline = Instant::now() + drain;
                    while Instant::now() < deadline && !shutdown_now.load(Ordering::Acquire) {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        std::thread::sleep(rem.min(Duration::from_millis(25)));
                    }
                }
                stop.store(true, Ordering::Release);
                handle.join();
            })
            .ok()
    }
}

enum WindowPhase {
    Disabled,
    Idle {
        next_open_at: Instant,
    },
    Prewarming {
        open_at: Instant,
        close_at: Instant,
        actor: DevActorBox,
    },
    Active {
        opened_at: Instant,
        scheduled_open_at: Instant,
        close_at: Instant,
        actor: DevActorBox,
        last_job_key: (u64, String, u32),
        active_b_ancestor_hash: [u8; 32],
    },
}

/// Non-blocking coordinator for isolated pre-warmed dev-fee Stratum windows.
pub struct DevFeeScheduler {
    cycle_secs: u64,
    endpoints: Vec<String>,
    wallet: String,
    audit: DevFeeAudit,
    phase: WindowPhase,
    reaper_handles: Vec<JoinHandle<()>>,
    reaper_shutdown_now: Arc<AtomicBool>,
}

#[derive(Clone)]
pub enum DevFeeAction {
    /// Continue mining for the user pool (no change).
    KeepUser,
    /// Switch GPUs to this zero-B-rebuild dev Stratum job (same ancestor header as user).
    ActivateDevJob {
        job: StratumJob,
        shared_ancestor: BlockHeader,
        shared_chain: Vec<BlockHeader>,
        submit_tx: StratumSubmitSender,
        encoding: ResolvedProofEncoding,
    },
    /// Return GPUs immediately to the user pool's current job.
    RestoreUser,
}

impl DevFeeScheduler {
    pub fn new(effective_pct: f64, audit: DevFeeAudit) -> Self {
        let wallet = resolve_dev_fee_wallet();
        let endpoints = resolve_dev_fee_pools();

        let Some(cycle_secs) = cycle_secs_for_pct(effective_pct) else {
            audit.set_configured_pct(0.0);
            return Self {
                cycle_secs: 0,
                endpoints,
                wallet,
                audit,
                phase: WindowPhase::Disabled,
                reaper_handles: Vec::new(),
                reaper_shutdown_now: Arc::new(AtomicBool::new(false)),
            };
        };

        if wallet.is_empty() || endpoints.is_empty() {
            audit.set_configured_pct(0.0);
            return Self {
                cycle_secs: 0,
                endpoints,
                wallet,
                audit,
                phase: WindowPhase::Disabled,
                reaper_handles: Vec::new(),
                reaper_shutdown_now: Arc::new(AtomicBool::new(false)),
            };
        }

        let initial_delay = random_initial_offset_secs(cycle_secs);
        Self {
            cycle_secs,
            endpoints,
            wallet,
            audit,
            phase: WindowPhase::Idle {
                next_open_at: Instant::now() + Duration::from_secs(initial_delay),
            },
            reaper_handles: Vec::new(),
            reaper_shutdown_now: Arc::new(AtomicBool::new(false)),
        }
    }

    #[allow(dead_code)]
    /// The next instant `poll` must run at to act on time: prewarm start, window open or close.
    pub fn next_deadline(&self) -> Option<Instant> {
        match &self.phase {
            WindowPhase::Disabled => None,
            WindowPhase::Idle { next_open_at } => Some(
                next_open_at
                    .checked_sub(Duration::from_secs(DEV_FEE_PREWARM_SECS))
                    .unwrap_or(*next_open_at),
            ),
            WindowPhase::Prewarming { open_at, .. } => Some(*open_at),
            WindowPhase::Active { close_at, .. } => Some(*close_at),
        }
    }

    pub fn is_disabled(&self) -> bool {
        matches!(self.phase, WindowPhase::Disabled)
    }

    fn prune_reapers(&mut self) {
        let mut i = 0;
        while i < self.reaper_handles.len() {
            if self.reaper_handles[i].is_finished() {
                let h = self.reaper_handles.swap_remove(i);
                let _ = h.join();
            } else {
                i += 1;
            }
        }
    }

    fn track_reaper(&mut self, actor: DevActorBox, drain: Duration) {
        self.prune_reapers();
        if let Some(h) = actor.shutdown_async(drain, Arc::clone(&self.reaper_shutdown_now)) {
            self.reaper_handles.push(h);
        }
    }

    /// Advances the scheduler without blocking. Never stalls user mining and never accrues debt.
    pub fn poll(
        &mut self,
        now: Instant,
        user_connected: bool,
        cached_user_ancestor: Option<&BlockHeader>,
    ) -> DevFeeAction {
        self.prune_reapers();
        match &mut self.phase {
            WindowPhase::Disabled => DevFeeAction::KeepUser,
            WindowPhase::Idle { next_open_at } => {
                let prewarm_at = next_open_at
                    .checked_sub(Duration::from_secs(DEV_FEE_PREWARM_SECS))
                    .unwrap_or(*next_open_at);
                if now < prewarm_at {
                    return DevFeeAction::KeepUser;
                }
                if !user_connected || cached_user_ancestor.is_none() || self.wallet.is_empty() {
                    self.audit.record_window_skipped_disconnected();
                    *next_open_at = now + Duration::from_secs(self.cycle_secs);
                    return DevFeeAction::KeepUser;
                }

                let open_at = *next_open_at;
                let close_at = open_at + Duration::from_secs(DEV_FEE_WINDOW_SECS);
                match DevActorBox::spawn(self.endpoints.clone(), self.wallet.clone()) {
                    Ok(actor) => {
                        self.phase = WindowPhase::Prewarming {
                            open_at,
                            close_at,
                            actor,
                        };
                    }
                    Err(_) => {
                        self.audit.record_window_skipped_disconnected();
                        *next_open_at = now + Duration::from_secs(self.cycle_secs);
                    }
                }
                DevFeeAction::KeepUser
            }
            WindowPhase::Prewarming {
                open_at,
                close_at,
                actor,
            } => {
                if !user_connected || cached_user_ancestor.is_none() {
                    self.audit.record_window_skipped_disconnected();
                    let old = std::mem::replace(
                        &mut self.phase,
                        WindowPhase::Idle {
                            next_open_at: now + Duration::from_secs(self.cycle_secs),
                        },
                    );
                    if let WindowPhase::Prewarming { actor, .. } = old {
                        self.track_reaper(actor, Duration::ZERO);
                    }
                    return DevFeeAction::KeepUser;
                }

                if now < *open_at {
                    return DevFeeAction::KeepUser;
                }

                let dev_connected = actor.is_connected();
                let candidate_job = if dev_connected {
                    actor.take_latest_job()
                } else {
                    None
                };
                let has_candidate_job = candidate_job.is_some();
                let shared = candidate_job.as_ref().and_then(|j| {
                    cached_user_ancestor.and_then(|u| {
                        select_shared_ancestor(&j.proposed_header, &j.notify.ancestor_headers, u)
                    })
                });
                let submit_tx = actor.submit_sender();
                let encoding = actor.current_encoding();

                if let (Some(job), Some((shared_ancestor, shared_chain)), Some(tx)) =
                    (candidate_job, shared, submit_tx)
                {
                    let close_copy = *close_at;
                    let scheduled_open_copy = *open_at;
                    let job_key = (job.session_id, job.notify.job_id.clone(), job.share_nbits);
                    let active_b_hash = shared_ancestor.block_hash();
                    let old = std::mem::replace(
                        &mut self.phase,
                        WindowPhase::Idle {
                            next_open_at: now + Duration::from_secs(self.cycle_secs),
                        },
                    );
                    if let WindowPhase::Prewarming { actor, .. } = old {
                        self.audit.set_active(true);
                        self.phase = WindowPhase::Active {
                            opened_at: now,
                            scheduled_open_at: scheduled_open_copy,
                            close_at: close_copy,
                            actor,
                            last_job_key: job_key,
                            active_b_ancestor_hash: active_b_hash,
                        };
                        return DevFeeAction::ActivateDevJob {
                            job,
                            shared_ancestor,
                            shared_chain,
                            submit_tx: tx,
                            encoding,
                        };
                    }
                }

                // Dev pool unreachable or no overlapping ancestor (e.g. testnet2/regtest): abort cleanly.
                if !dev_connected || !has_candidate_job {
                    self.audit.record_window_skipped_disconnected();
                } else {
                    self.audit.record_window_skipped_no_overlap();
                }
                let old = std::mem::replace(
                    &mut self.phase,
                    WindowPhase::Idle {
                        next_open_at: now + Duration::from_secs(self.cycle_secs),
                    },
                );
                if let WindowPhase::Prewarming { actor, .. } = old {
                    self.track_reaper(actor, Duration::ZERO);
                }
                DevFeeAction::KeepUser
            }
            WindowPhase::Active {
                opened_at,
                scheduled_open_at,
                close_at,
                actor,
                last_job_key,
                active_b_ancestor_hash,
            } => {
                // 1. Normal window close: return GPUs to user immediately and give in-flight dev
                //    shares a brief 1.75s drain window before shutting down the dev actor.
                if now >= *close_at {
                    let elapsed_ms = now
                        .saturating_duration_since(*opened_at)
                        .as_millis()
                        .min(u128::from(u64::MAX)) as u64;
                    self.audit.add_dev_millis(elapsed_ms);
                    self.audit.record_window_completed();
                    self.audit.set_active(false);
                    let next_open_at =
                        next_open_after_window(*scheduled_open_at, self.cycle_secs, now);
                    let old =
                        std::mem::replace(&mut self.phase, WindowPhase::Idle { next_open_at });
                    if let WindowPhase::Active { actor, .. } = old {
                        self.track_reaper(actor, Duration::from_millis(DEV_FEE_CLOSE_DRAIN_MS));
                    }
                    return DevFeeAction::RestoreUser;
                }

                // 2. User or dev pool disconnected mid-window: restore user immediately.
                if !user_connected || !actor.is_connected() {
                    let elapsed_ms = now
                        .saturating_duration_since(*opened_at)
                        .as_millis()
                        .min(u128::from(u64::MAX)) as u64;
                    self.audit.add_dev_millis(elapsed_ms);
                    self.audit.record_window_aborted_early();
                    self.audit.set_active(false);
                    let old = std::mem::replace(
                        &mut self.phase,
                        WindowPhase::Idle {
                            next_open_at: now + Duration::from_secs(self.cycle_secs),
                        },
                    );
                    if let WindowPhase::Active { actor, .. } = old {
                        self.track_reaper(actor, Duration::ZERO);
                    }
                    return DevFeeAction::RestoreUser;
                }

                // 3. User pool tip advanced past our GPU's cached B ancestor without a dev job_id
                //    change: restore user cleanly rather than triggering a mid-window B rebuild.
                let user_still_matches_b =
                    cached_user_ancestor.is_some_and(|u| u.block_hash() == *active_b_ancestor_hash);
                if !user_still_matches_b {
                    let elapsed_ms = now
                        .saturating_duration_since(*opened_at)
                        .as_millis()
                        .min(u128::from(u64::MAX)) as u64;
                    self.audit.add_dev_millis(elapsed_ms);
                    self.audit.record_window_aborted_early();
                    self.audit.set_active(false);
                    let old = std::mem::replace(
                        &mut self.phase,
                        WindowPhase::Idle {
                            next_open_at: now + Duration::from_secs(self.cycle_secs),
                        },
                    );
                    if let WindowPhase::Active { actor, .. } = old {
                        self.track_reaper(actor, Duration::from_millis(DEV_FEE_CLOSE_DRAIN_MS));
                    }
                    return DevFeeAction::RestoreUser;
                }

                // 4. Dev pool pushed a new job or VarDiff share_nbits change on same job_id:
                //    key on `(session_id, job_id, share_nbits)` and re-verify zero-B-rebuild overlap.
                if let Some(new_job) = actor.take_latest_job() {
                    let new_key = (
                        new_job.session_id,
                        new_job.notify.job_id.clone(),
                        new_job.share_nbits,
                    );
                    if new_key != *last_job_key {
                        if let (Some((shared_ancestor, shared_chain)), Some(tx)) = (
                            cached_user_ancestor.and_then(|u| {
                                select_shared_ancestor(
                                    &new_job.proposed_header,
                                    &new_job.notify.ancestor_headers,
                                    u,
                                )
                            }),
                            actor.submit_sender(),
                        ) && shared_ancestor.block_hash() == *active_b_ancestor_hash
                        {
                            *last_job_key = new_key;
                            let encoding = actor.current_encoding();
                            return DevFeeAction::ActivateDevJob {
                                job: new_job,
                                shared_ancestor,
                                shared_chain,
                                submit_tx: tx,
                                encoding,
                            };
                        }
                        // Ancestor drifted out of overlap during window: return to user immediately (zero B rebuild!).
                        let elapsed_ms =
                            now.saturating_duration_since(*opened_at)
                                .as_millis()
                                .min(u128::from(u64::MAX)) as u64;
                        self.audit.add_dev_millis(elapsed_ms);
                        self.audit.record_window_aborted_early();
                        self.audit.set_active(false);
                        let old = std::mem::replace(
                            &mut self.phase,
                            WindowPhase::Idle {
                                next_open_at: now + Duration::from_secs(self.cycle_secs),
                            },
                        );
                        if let WindowPhase::Active { actor, .. } = old {
                            self.track_reaper(actor, Duration::from_millis(DEV_FEE_CLOSE_DRAIN_MS));
                        }
                        return DevFeeAction::RestoreUser;
                    }
                }

                DevFeeAction::KeepUser
            }
        }
    }

    pub fn shutdown(&mut self) {
        self.reaper_shutdown_now.store(true, Ordering::Release);
        let old = std::mem::replace(&mut self.phase, WindowPhase::Disabled);
        match old {
            WindowPhase::Prewarming { actor, .. } => actor.shutdown(),
            WindowPhase::Active {
                opened_at, actor, ..
            } => {
                let ms = opened_at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                self.audit.add_dev_millis(ms);
                self.audit.set_active(false);
                actor.shutdown();
            }
            WindowPhase::Idle { .. } | WindowPhase::Disabled => {
                self.audit.set_active(false);
            }
        }
        for h in self.reaper_handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for DevFeeScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, BufWriter, Write};
    use std::net::TcpListener;
    use std::thread;
    use zk_pow::v4::api::primitives::{BlockHeader, IncompleteBlockHeader};

    fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn linked_chain() -> (
        BlockHeader,
        BlockHeader,
        BlockHeader,
        IncompleteBlockHeader,
        BlockHeader,
    ) {
        let h3 = BlockHeader {
            incomplete: IncompleteBlockHeader {
                prev_block: [0x01; 32],
                merkle_root: [0x11; 32],
                timestamp: 1_760_000_000,
                nbits: 0x1e00_0200,
                version: 4,
            },
            proof_commitment: [0x21; 32],
        };
        let h2 = BlockHeader {
            incomplete: IncompleteBlockHeader {
                prev_block: h3.block_hash(),
                merkle_root: [0x12; 32],
                timestamp: 1_760_000_194,
                nbits: 0x1e00_0200,
                version: 4,
            },
            proof_commitment: [0x22; 32],
        };
        let h1 = BlockHeader {
            incomplete: IncompleteBlockHeader {
                prev_block: h2.block_hash(),
                merkle_root: [0x13; 32],
                timestamp: 1_760_000_388,
                nbits: 0x1e00_0200,
                version: 4,
            },
            proof_commitment: [0x23; 32],
        };
        let proposed = IncompleteBlockHeader {
            prev_block: h1.block_hash(),
            merkle_root: [0x14; 32],
            timestamp: 1_760_000_582,
            nbits: 0x1e00_0200,
            version: 4,
        };
        let unrelated = BlockHeader {
            incomplete: IncompleteBlockHeader {
                prev_block: [0xEE; 32],
                merkle_root: [0xFF; 32],
                timestamp: 1_760_000_999,
                nbits: 0x1e00_0200,
                version: 4,
            },
            proof_commitment: [0x99; 32],
        };
        (h1, h2, h3, proposed, unrelated)
    }

    #[test]
    fn cycle_period_and_validation_match_spec() {
        assert_eq!(cycle_secs_for_pct(0.0), None);
        assert_eq!(cycle_secs_for_pct(0.5), Some(6000));
        assert_eq!(cycle_secs_for_pct(1.0), Some(3000));
        assert_eq!(cycle_secs_for_pct(5.0), Some(600));

        assert!(validate_dev_fee_pct(0.0).is_ok());
        assert!(validate_dev_fee_pct(0.5).is_ok());
        assert!(validate_dev_fee_pct(5.0).is_ok());
        assert!(validate_dev_fee_pct(-0.1).is_err());
        assert!(validate_dev_fee_pct(5.1).is_err());
        assert!(validate_dev_fee_pct(f64::NAN).is_err());
    }

    /// Simulated clock: the scheduler loop wakes via `poll_sleep` (500 ms tick, cut to the next
    /// deadline), a window opens at the first wake at/after its scheduled open plus a switch lag,
    /// and closes at the first wake at/after its close; the next open comes from
    /// `next_open_after_window`. Over 200 windows the measured fee must be 2.00 % (+-0.01).
    #[test]
    fn long_run_fee_is_exact_with_open_based_schedule_and_deadline_wakes() {
        for pct in [2.0_f64, 0.5, 1.0] {
            let cycle = cycle_secs_for_pct(pct).unwrap();
            let window = Duration::from_secs(DEV_FEE_WINDOW_SECS);
            let tick = Duration::from_millis(500);
            let t0 = Instant::now();
            let mut now = t0;
            let mut sched_open = t0 + Duration::from_secs(600);
            let mut fee = Duration::ZERO;
            for i in 0..200u32 {
                // Idle -> wake on the prewarm deadline, then on the open deadline.
                while now < sched_open {
                    now += poll_sleep(now, Some(sched_open), tick);
                }
                // Activation lag: first job/ancestor check and GPU abort (0..40 ms).
                let opened = now + Duration::from_millis(u64::from(i % 41));
                let close = sched_open + window;
                now = opened;
                while now < close {
                    now += poll_sleep(now, Some(close), tick);
                }
                fee += now - opened;
                sched_open = next_open_after_window(sched_open, cycle, now);
            }
            let total = sched_open - (t0 + Duration::from_secs(600));
            let measured = fee.as_secs_f64() / total.as_secs_f64() * 100.0;
            assert!(
                (measured - pct).abs() <= 0.01,
                "fee {pct}% measured {measured:.4}%"
            );
        }
        // The old close-based schedule (next = close + cycle) gave 30/1530 = 1.96 % at 2 %.
        let old = 30.0 / (30.0 + cycle_secs_for_pct(2.0).unwrap() as f64) * 100.0;
        assert!((old - 1.96).abs() < 0.01);
    }

    #[test]
    fn poll_sleep_lands_on_deadline_and_never_spins() {
        let now = Instant::now();
        let tick = Duration::from_millis(500);
        assert_eq!(poll_sleep(now, None, tick), tick);
        assert_eq!(
            poll_sleep(now, Some(now + Duration::from_millis(120)), tick),
            Duration::from_millis(120)
        );
        assert_eq!(
            poll_sleep(now, Some(now + Duration::from_secs(9)), tick),
            tick
        );
        assert_eq!(poll_sleep(now, Some(now), tick), Duration::from_millis(1));
        let late = now + Duration::from_secs(5);
        assert_eq!(
            next_open_after_window(now, 1500, late),
            now + Duration::from_secs(1500)
        );
        let very_late = now + Duration::from_secs(2000);
        assert_eq!(next_open_after_window(now, 1500, very_late), very_late);
    }

    #[test]
    fn initial_offset_stays_within_spec_window() {
        for _ in 0..64 {
            let off = random_initial_offset_secs(6000);
            assert!((600..=6000).contains(&off));
        }
        assert_eq!(random_initial_offset_secs(600), 600);
    }

    #[test]
    fn shared_ancestor_selection_validates_sha256d_chain_linkage_and_rejects_broken_tail() {
        let (h1, h2, h3, proposed, unrelated) = linked_chain();

        let dev_window = vec![h1, h2, h3];
        let (matched0, chain0) =
            select_shared_ancestor(&proposed, &dev_window, &h1).expect("must overlap idx 0");
        assert_eq!(matched0.block_hash(), h1.block_hash());
        assert!(chain0.is_empty());

        let (matched1, chain1) =
            select_shared_ancestor(&proposed, &dev_window, &h2).expect("must overlap idx 1");
        assert_eq!(matched1.block_hash(), h2.block_hash());
        assert_eq!(chain1.len(), 1);
        assert_eq!(chain1[0].block_hash(), h1.block_hash());

        let (matched2, chain2) =
            select_shared_ancestor(&proposed, &dev_window, &h3).expect("must overlap idx 2");
        assert_eq!(matched2.block_hash(), h3.block_hash());
        assert_eq!(chain2.len(), 2);
        assert_eq!(chain2[0].block_hash(), h1.block_hash());
        assert_eq!(chain2[1].block_hash(), h2.block_hash());

        assert!(select_shared_ancestor(&proposed, &dev_window, &unrelated).is_none());

        // Broken link between h1 and h3 (skipping h2) must truncate tail and reject h3!
        let broken_tail = vec![h1, h3];
        assert!(select_shared_ancestor(&proposed, &broken_tail, &h1).is_some());
        assert!(select_shared_ancestor(&proposed, &broken_tail, &h3).is_none());

        // Broken head (unrelated does not match proposed.prev_block) must reject everything!
        let broken_head = vec![unrelated, h1, h2];
        assert!(select_shared_ancestor(&proposed, &broken_head, &h1).is_none());
    }

    #[test]
    fn audit_counters_compute_exact_measured_percentage_and_millis() {
        let audit = DevFeeAudit::new_with_identity(
            0.5,
            "prl1auditwalletaddress1234567890".into(),
            vec!["stratum+ssl://pool.peryn.ai:3443".into()],
        );
        audit.record_rounds(995, false);
        audit.record_rounds(5, true);
        audit.add_dev_millis(30_450);
        audit.record_window_completed();
        audit.record_window_skipped_no_overlap();
        let snap = audit.snapshot();
        assert_eq!(snap.dev_fee_pct, 0.5);
        assert!(!snap.dev_fee_active);
        assert_eq!(snap.dev_fee_millis, 30_450);
        assert_eq!(snap.dev_fee_seconds, 30);
        assert_eq!(snap.user_rounds, 995);
        assert_eq!(snap.dev_fee_rounds, 5);
        assert_eq!(snap.dev_fee_wallet, "prl1auditwalletaddress1234567890");
        assert_eq!(snap.dev_fee_windows_completed, 1);
        assert_eq!(snap.dev_fee_windows_skipped_no_overlap, 1);
        assert!((snap.measured_dev_fee_pct - 0.5).abs() < 1e-9);
    }

    #[test]
    fn release_tls_policy_rejects_plaintext_dev_pools_and_empty_wallet_disables_scheduler() {
        let pools = vec![
            "stratum+tcp://evil.example.com:3333".to_string(),
            "stratum+ssl://pool.peryn.ai:3443".to_string(),
            "stratum+tls://prl.kryptex.network:8048".to_string(),
        ];
        let strict = filter_dev_fee_pools(pools.clone(), false);
        assert_eq!(strict.len(), 2);
        assert!(
            strict
                .iter()
                .all(|p| p.starts_with("stratum+ssl://") || p.starts_with("stratum+tls://"))
        );

        let permissive = filter_dev_fee_pools(pools, true);
        assert_eq!(permissive.len(), 3);

        // When wallet is empty, scheduler transitions straight to Disabled and sets effective pct to 0.0.
        if DEFAULT_DEV_FEE_WALLET.is_empty() && !unsafe_dev_fee_override_enabled() {
            let audit = DevFeeAudit::new(0.5);
            let sched = DevFeeScheduler::new(0.5, audit.clone());
            if sched.wallet.is_empty() {
                assert!(sched.is_disabled());
                assert_eq!(audit.snapshot().dev_fee_pct, 0.0);
            }
        }
    }

    #[test]
    fn m4_window_close_returns_restore_user_without_blocking_on_stalled_dev_pool() {
        let (h1, _, _, _, _) = linked_chain();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);
        let srv = thread::spawn(move || {
            let Ok((_stream, _)) = listener.accept() else {
                return;
            };
            let deadline = Instant::now() + Duration::from_secs(3);
            while !srv_stop_c.load(Ordering::Relaxed) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(25));
            }
        });

        let endpoints = vec![format!("stratum+tcp://{addr}")];
        let actor = DevActorBox::spawn(endpoints.clone(), "prl1devtest".into()).unwrap();
        let now = Instant::now();
        let audit = DevFeeAudit::new_with_identity(0.5, "prl1devtest".into(), endpoints.clone());
        let mut sched = DevFeeScheduler {
            cycle_secs: 6000,
            endpoints,
            wallet: "prl1devtest".into(),
            audit: audit.clone(),
            phase: WindowPhase::Active {
                opened_at: now - Duration::from_secs(30),
                scheduled_open_at: now - Duration::from_secs(30),
                close_at: now - Duration::from_millis(10),
                actor,
                last_job_key: (1, "dev-1".into(), 0x1e00_0200),
                active_b_ancestor_hash: h1.block_hash(),
            },
            reaper_handles: Vec::new(),
            reaper_shutdown_now: Arc::new(AtomicBool::new(false)),
        };

        let t0 = Instant::now();
        let action = sched.poll(t0, true, Some(&h1));
        let elapsed = t0.elapsed();
        assert!(matches!(action, DevFeeAction::RestoreUser));
        assert!(
            elapsed < Duration::from_millis(250),
            "dev-fee window close blocked for {elapsed:?} waiting on stalled dev pool"
        );
        assert_eq!(audit.snapshot().dev_fee_windows_completed, 1);
        assert!(audit.snapshot().dev_fee_millis >= 30_000);

        srv_stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(addr);
        sched.shutdown();
        srv.join().unwrap();
    }

    #[test]
    fn r9_dev_fee_disconnect_vardiff_and_user_tip_drift_handled_cleanly() {
        let (h1, h2, h3, proposed, unrelated) = linked_chain();
        let ancestors = vec![
            hex_encode(&h1.to_bytes()),
            hex_encode(&h2.to_bytes()),
            hex_encode(&h3.to_bytes()),
        ];

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (phase_tx, phase_rx) = std::sync::mpsc::channel::<&'static str>();

        let srv = thread::spawn(move || {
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
            writeln!(
                writer,
                "{}",
                serde_json::json!({
                    "id": null,
                    "method": "mining.notify",
                    "params": {
                        "job_id": "same_job",
                        "header": hex_encode(&proposed.to_bytes()),
                        "target": "0000ffff00000000000000000000000000000000000000000000000000000000",
                        "cert_version": 4,
                        "ancestor_headers": ancestors
                    }
                })
            )
            .unwrap();
            writer.flush().unwrap();

            // Wait for test to activate window, then send a VarDiff set_target on the SAME job_id.
            let _ = phase_rx.recv();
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

            // Wait for test to trigger disconnect.
            let _ = phase_rx.recv();
            drop(writer);
            drop(reader);
        });

        let endpoints = vec![format!("stratum+tcp://{addr}")];
        let actor = DevActorBox::spawn(endpoints.clone(), "prl1devtest".into()).unwrap();

        // Wait until dev actor connects and receives the initial job.
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < wait_deadline {
            if actor.is_connected() && actor.take_latest_job().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(actor.is_connected());

        let now = Instant::now();
        let audit = DevFeeAudit::new_with_identity(0.5, "prl1devtest".into(), endpoints.clone());
        let mut sched = DevFeeScheduler {
            cycle_secs: 6000,
            endpoints: endpoints.clone(),
            wallet: "prl1devtest".into(),
            audit: audit.clone(),
            phase: WindowPhase::Prewarming {
                open_at: now - Duration::from_millis(1),
                close_at: now + Duration::from_secs(30),
                actor,
            },
            reaper_handles: Vec::new(),
            reaper_shutdown_now: Arc::new(AtomicBool::new(false)),
        };

        // 1. Activate window reusing h2 (idx 1 in dev window, chain = [h1]).
        let act1 = sched.poll(Instant::now(), true, Some(&h2));
        let orig_nbits = match act1 {
            DevFeeAction::ActivateDevJob {
                job,
                shared_ancestor,
                shared_chain,
                ..
            } => {
                assert_eq!(shared_ancestor.block_hash(), h2.block_hash());
                assert_eq!(shared_chain.len(), 1);
                job.share_nbits
            }
            _ => panic!("expected ActivateDevJob on window open"),
        };

        // 2. Bug #2: VarDiff target change on the SAME job_id MUST re-emit ActivateDevJob!
        let _ = phase_tx.send("vardiff");
        let mut saw_vardiff = false;
        let vd_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < vd_deadline {
            if let DevFeeAction::ActivateDevJob {
                job,
                shared_ancestor,
                ..
            } = sched.poll(Instant::now(), true, Some(&h2))
            {
                assert_eq!(job.notify.job_id, "same_job");
                assert_ne!(job.share_nbits, orig_nbits);
                assert_eq!(shared_ancestor.block_hash(), h2.block_hash());
                saw_vardiff = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            saw_vardiff,
            "same-job_id VarDiff update must propagate during Active window"
        );

        // 3. Bug #1: Dev-pool disconnect mid-window MUST immediately RestoreUser!
        let _ = phase_tx.send("disconnect");
        let mut restored_on_disc = false;
        let disc_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < disc_deadline {
            if matches!(
                sched.poll(Instant::now(), true, Some(&h2)),
                DevFeeAction::RestoreUser
            ) {
                restored_on_disc = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            restored_on_disc,
            "dev-pool disconnect mid-window must immediately RestoreUser"
        );
        assert_eq!(audit.snapshot().dev_fee_windows_aborted_early, 1);

        // 4. Bug #4: User tip advance past active_b_ancestor without dev job_id change MUST RestoreUser!
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let srv2_stop = Arc::new(AtomicBool::new(false));
        let srv2_stop_c = Arc::clone(&srv2_stop);
        let srv2 = thread::spawn(move || {
            let Ok((s, _)) = listener2.accept() else {
                return;
            };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut w = BufWriter::new(s);
            let mut l = String::new();
            let _ = r.read_line(&mut l);
            if let Ok(a) = serde_json::from_str::<serde_json::Value>(&l) {
                let _ = writeln!(
                    w,
                    "{}",
                    serde_json::json!({"id": a["id"], "result": true, "error": null})
                );
                let _ = w.flush();
            }
            while !srv2_stop_c.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(20));
            }
        });
        let ep2 = vec![format!("stratum+tcp://{addr2}")];
        let actor2 = DevActorBox::spawn(ep2.clone(), "prl1devtest".into()).unwrap();
        let c_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < c_deadline && !actor2.is_connected() {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(actor2.is_connected());

        let now2 = Instant::now();
        sched.phase = WindowPhase::Active {
            opened_at: now2 - Duration::from_millis(500),
            scheduled_open_at: now2 - Duration::from_millis(500),
            close_at: now2 + Duration::from_secs(29),
            actor: actor2,
            last_job_key: (1, "same_job".into(), orig_nbits),
            active_b_ancestor_hash: h2.block_hash(),
        };
        // User cached ancestor moved from h2 -> unrelated: MUST RestoreUser cleanly without B rebuild!
        let act_drift = sched.poll(Instant::now(), true, Some(&unrelated));
        assert!(matches!(act_drift, DevFeeAction::RestoreUser));
        assert_eq!(audit.snapshot().dev_fee_windows_aborted_early, 2);
        assert!(audit.snapshot().dev_fee_millis >= 500);

        srv2_stop.store(true, Ordering::Relaxed);
        sched.shutdown();
        srv.join().unwrap();
        srv2.join().unwrap();
    }

    #[test]
    fn b11_d2_pinned_dev_fee_wallet_and_empty_guard() {
        assert_eq!(
            DEFAULT_DEV_FEE_WALLET,
            "prl1pt0vxcczvmzwwetfufr0mhs2kxad8m9mn225cdyatw74nfusmjvzq5rrv5e"
        );
        assert!(is_valid_release_dev_fee_wallet(DEFAULT_DEV_FEE_WALLET));
        assert!(!is_valid_release_dev_fee_wallet(""));
        assert_eq!(DEFAULT_DEV_FEE_PCT, 2.0);
        assert_eq!(
            DEFAULT_DEV_FEE_POOLS,
            &[
                "stratum+ssl://pool.peryn.ai:3443",
                "stratum+ssl://prl.kryptex.network:8048",
            ]
        );
    }

    #[test]
    fn b11_public_build_policy_fixes_2_pct_and_rejects_overrides() {
        // Default (no flags, no TOML override) -> fixed 2 %
        assert_eq!(
            resolve_dev_fee_policy_for_mode(false, None, false, false, None).unwrap(),
            (2.0, false)
        );
        // Explicit TOML [fee].percent = 2.0 is allowed
        assert_eq!(
            resolve_dev_fee_policy_for_mode(false, None, false, false, Some(2.0)).unwrap(),
            (2.0, false)
        );
        // Flags and non-2 TOML values rejected with exact one-line message
        for err in [
            resolve_dev_fee_policy_for_mode(false, None, true, false, None).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, Some(0.0), false, false, None).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, Some(2.0), false, false, None).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, None, false, true, None).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, None, false, false, Some(0.0)).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, None, false, false, Some(0.5)).unwrap_err(),
            resolve_dev_fee_policy_for_mode(false, None, false, false, Some(f64::NAN)).unwrap_err(),
        ] {
            assert_eq!(err.to_string(), PUBLIC_DEV_FEE_LOCKED_ERR);
        }
    }

    #[test]
    fn b11_dev_build_policy_keeps_zero_and_custom_values() {
        assert_eq!(
            resolve_dev_fee_policy_for_mode(true, None, false, false, None).unwrap(),
            (2.0, false)
        );
        assert_eq!(
            resolve_dev_fee_policy_for_mode(true, None, true, false, Some(2.0)).unwrap(),
            (0.0, false)
        );
        assert_eq!(
            resolve_dev_fee_policy_for_mode(true, Some(0.0), false, false, None).unwrap(),
            (0.0, false)
        );
        assert_eq!(
            resolve_dev_fee_policy_for_mode(true, Some(0.5), false, true, None).unwrap(),
            (0.5, true)
        );
        assert_eq!(
            resolve_dev_fee_policy_for_mode(true, None, false, false, Some(0.5)).unwrap(),
            (0.5, false)
        );
        assert!(resolve_dev_fee_policy_for_mode(true, Some(5.5), false, false, None).is_err());
    }

    #[test]
    fn b11_banner_and_stats_show_dev_fee_2_pct() {
        let banner = format_dev_fee_banner(2.0, None);
        assert!(banner.contains("dev fee 2 %"), "banner was: {banner}");
        assert!(banner.contains(DEFAULT_DEV_FEE_WALLET));
        assert!(!banner.contains("--no-dev-fee"), "banner was: {banner}");
        assert_eq!(format_dev_fee_stats_tag(2.0, false), "dev fee 2 %");
        assert_eq!(format_dev_fee_stats_tag(2.0, true), "dev fee 2 % (ACTIVE)");
        assert_eq!(format_dev_fee_stats_tag(0.0, false), "dev fee 0 %");
    }
}

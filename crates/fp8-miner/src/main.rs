#[macro_use]
mod ui;

mod autotune;
mod bench_power;
mod canary;
mod config;
mod core_voltage;
mod dev_fee;
mod init;
mod lact;
mod live_bench;
mod mem_switch;
mod nvml;
mod oq043_guard;
mod power_metrics;
mod power_save;
mod restore_journal;
mod stats_view;
mod telemetry;
mod watchdog;
mod worker;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use fp8_cuda_sys::{
    Fp8GemmConfig, Fp8PipelineConfig, GemmMode, GpuPipeline, bench_cublaslt, bench_sm120,
    device_count, get_device_info,
};
use fp8_net_stratum::{DEFAULT_STRATUM_STALL_SECS, ProofEncoding, StratumEndpointSettings};
use fp8_protocol::{
    ProtocolPolicy, SkuProfile,
    v4_bridge::{build_dense_plain_proof_v4, verify_plain_proof_v4},
};
use zk_pow::v4::api::{
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::{Device, HashId},
    zk::Fp8Prover,
};

use crate::config::{
    DetectedEndpointKind, GpuFaultPolicy, LoadedConfig, MinerConfigFile, MinerPreset,
    build_per_gpu_override_map, detect_endpoint_kind, load_config_auto, match_gpu_config_entry,
    parse_auto_yield_str, parse_proof_encoding_str, parse_wallet_and_worker,
    resolve_preset_defaults,
};
use crate::dev_fee::resolve_mine_dev_fee_policy;
use crate::nvml::{NvmlSession, normalize_pci_bus_id};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SourceArg {
    Sim,
    Gateway,
    Stratum,
}

impl SourceArg {
    fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sim" => Ok(Self::Sim),
            "gateway" => Ok(Self::Gateway),
            "stratum" => Ok(Self::Stratum),
            other => bail!("unsupported source '{other}' (expected sim, gateway, or stratum)"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ProofEncodingArg {
    Auto,
    Plain,
    Gzip,
    Zstd,
}

impl From<ProofEncodingArg> for ProofEncoding {
    fn from(v: ProofEncodingArg) -> Self {
        match v {
            ProofEncodingArg::Auto => ProofEncoding::Auto,
            ProofEncodingArg::Plain => ProofEncoding::Plain,
            ProofEncodingArg::Gzip => ProofEncoding::Gzip,
            ProofEncodingArg::Zstd => ProofEncoding::Zstd,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum AutoYieldArg {
    Off,
    Throttle,
    Release,
}

impl From<AutoYieldArg> for watchdog::AutoYieldMode {
    fn from(v: AutoYieldArg) -> Self {
        match v {
            AutoYieldArg::Off => watchdog::AutoYieldMode::Off,
            AutoYieldArg::Throttle => watchdog::AutoYieldMode::Throttle,
            AutoYieldArg::Release => watchdog::AutoYieldMode::Release,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum AutotuneObjectiveArg {
    Efficiency,
    Throughput,
}

impl From<AutotuneObjectiveArg> for autotune::AutotuneObjective {
    fn from(v: AutotuneObjectiveArg) -> Self {
        match v {
            AutotuneObjectiveArg::Efficiency => autotune::AutotuneObjective::Efficiency,
            AutotuneObjectiveArg::Throughput => autotune::AutotuneObjective::Throughput,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OperandsArg {
    Stock,
    /// Best measured layout for the die (eco v2 on RTX 5070 Ti / 5060 Ti class, eco v1 on RTX 5090).
    Eco,
    /// B13 eco v1 layout.
    Eco1,
    /// B15 eco v2 (operand layout from Cyberminer, independently implemented).
    Eco2,
}

impl From<OperandsArg> for fp8_protocol::OperandMode {
    fn from(v: OperandsArg) -> Self {
        match v {
            OperandsArg::Stock => fp8_protocol::OperandMode::Stock,
            OperandsArg::Eco => fp8_protocol::OperandMode::Eco,
            OperandsArg::Eco1 => fp8_protocol::OperandMode::Eco1,
            OperandsArg::Eco2 => fp8_protocol::OperandMode::Eco2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum GpuFaultPolicyArg {
    Isolate,
    ExitFatal,
}

impl From<GpuFaultPolicyArg> for GpuFaultPolicy {
    fn from(v: GpuFaultPolicyArg) -> Self {
        match v {
            GpuFaultPolicyArg::Isolate => GpuFaultPolicy::Isolate,
            GpuFaultPolicyArg::ExitFatal => GpuFaultPolicy::ExitFatal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum MinePresetArg {
    #[value(alias = "default")]
    Auto,
    Desktop,
    Balanced,
    Max,
    Efficiency,
}

impl From<MinePresetArg> for MinerPreset {
    fn from(v: MinePresetArg) -> Self {
        match v {
            MinePresetArg::Auto => MinerPreset::Auto,
            MinePresetArg::Desktop => MinerPreset::Desktop,
            MinePresetArg::Balanced => MinerPreset::Balanced,
            MinePresetArg::Max => MinerPreset::Max,
            MinePresetArg::Efficiency => MinerPreset::Efficiency,
        }
    }
}

fn parse_tile_arg(s: &str) -> Result<(i32, i32), String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "16x32" => Ok((16, 32)),
        "4x128" => Ok((4, 128)),
        other => Err(format!(
            "unsupported --tile '{other}' (expected 16x32 or 4x128)"
        )),
    }
}

fn parse_u32_auto(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        trimmed.parse::<u32>().map_err(|e| e.to_string())
    }
}

/// Rewrites ergonomic 1-line invocations such as `fp8-miner -o ... -u ...` or
/// `fp8-miner -c fp8-miner.toml` into `fp8-miner mine ...` while preserving
/// `-h/--help/-V/--version` and all explicit subcommands.
fn normalize_cli_args<I, S>(raw: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args: Vec<String> = raw.into_iter().map(Into::into).collect();
    // Skip a leading global `--color <when>` / `--color=<when>` so that
    // `fp8-miner --color never selftest` still dispatches to the explicit subcommand.
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--color" {
            idx += 2;
        } else if args[idx].starts_with("--color=") {
            idx += 1;
        } else {
            break;
        }
    }
    if idx < args.len() {
        let first = args[idx].as_str();
        let is_top_meta = matches!(first, "-h" | "--help" | "-V" | "--version");
        if first.starts_with('-') && !is_top_meta {
            args.insert(1, "mine".to_string());
        }
    }
    args
}

#[derive(Parser)]
#[command(
    name = "fp8-miner",
    version,
    about = "Fabled — Pearl (PRL) Certificate v4 / PIP-3 FP8 miner for NVIDIA Blackwell (sm_120)",
    after_help = "Quickstart examples:\n  fp8-miner -o stratum+ssl://pool.peryn.ai:3443 -u YOUR_WALLET.rig01\n  fp8-miner init && fp8-miner -c fp8-miner.toml\n  fp8-miner selftest --all"
)]
struct Cli {
    /// Console colours: auto (TTY only, honours NO_COLOR), always, or never.
    #[arg(long, global = true, value_enum, default_value_t = ui::ColorChoice::Auto)]
    color: ui::ColorChoice,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct MineArgs {
    /// Job source (auto-detected from -o/--pool or fp8-miner.toml when omitted; defaults to sim if none given).
    #[arg(long, value_enum)]
    source: Option<SourceArg>,
    /// Pool or gateway endpoint URL(s) (repeatable or comma-separated failover list).
    #[arg(
        short = 'o',
        long = "pool",
        visible_alias = "endpoint",
        value_delimiter = ','
    )]
    pool: Vec<String>,
    /// Unified `fp8-miner.toml` or legacy hardware SKU profile (`configs/rtx5090.toml`).
    #[arg(short = 'c', long)]
    config: Option<PathBuf>,
    /// Comma-separated CUDA device indices to mine on (default: all enabled GPUs).
    #[arg(short = 'd', long, value_delimiter = ',')]
    devices: Option<Vec<i32>>,
    /// Lottery tile shape override (16x32 default, 4x128 fallback).
    #[arg(long, value_parser = parse_tile_arg)]
    tile: Option<(i32, i32)>,
    /// Synthetic simulation target nbits (used only in --source sim).
    #[arg(long, value_parser = parse_u32_auto)]
    sim_nbits: Option<u32>,
    /// Optional total fleet round cap before clean exit.
    #[arg(long)]
    max_rounds: Option<u64>,
    /// Rounds batched per GPU CUDA Graph burst.
    #[arg(long)]
    batch_rounds: Option<u32>,
    /// Gateway polling interval in ms (for --source gateway).
    #[arg(long)]
    poll_interval_ms: Option<u64>,
    /// Expose JSON telemetry HTTP server (defaults to 127.0.0.1:9191 when passed without value).
    #[arg(long, num_args = 0..=1, default_missing_value = "127.0.0.1:9191")]
    metrics_bind: Option<String>,
    /// Thermal ceiling in °C (scalar or comma-separated per-GPU, default 84).
    #[arg(long, value_delimiter = ',')]
    max_temp_c: Vec<f64>,
    /// Watchdog stale heartbeat threshold in seconds (default 30).
    #[arg(long)]
    stale_heartbeat_secs: Option<u64>,
    /// Optional explicit GEMM blocks_per_sm override.
    #[arg(long)]
    blocks_per_sm: Option<i32>,
    /// Inter-burst host sleep in ms (scalar or comma-separated per-GPU; default from preset).
    #[arg(long, value_delimiter = ',')]
    yield_ms: Vec<u64>,
    /// Keep the 2-deep burst queue and apply the inter-burst sleep (--yield-ms / preset) only
    /// while the watchdog sees other GPU load (default off: the sleep applies every burst).
    #[arg(long)]
    yield_on_load: bool,
    /// Percent of GPU time given to mining (1-100; scalar or comma-separated per-GPU).
    #[arg(long, value_delimiter = ',')]
    gpu_share: Vec<u32>,
    /// Optional NVML power limit in watts (scalar or comma-separated per-GPU; 0 = unchanged; RAII restored on exit).
    #[arg(
        long = "power-limit-w",
        alias = "power-limit",
        value_name = "W",
        value_delimiter = ','
    )]
    power_limit: Vec<u32>,
    /// Optional NVML locked max GPU core clock in MHz (scalar or comma-separated per-GPU; 0 = unchanged; RAII restored).
    #[arg(
        long = "core-clock-mhz",
        alias = "core-clock",
        value_name = "MHZ",
        value_delimiter = ','
    )]
    core_clock: Vec<u32>,
    /// Write --core-clock-mhz as a full lock (min = max) instead of a cap, on every GPU (TOML per
    /// GPU: full_clock_lock = true). Use it with a memory lock: memory locked without a full SM
    /// lock drops the L2 clock (OQ-027). Autotune already locks fully under a memory lock.
    #[arg(long = "full-clock-lock", alias = "core-clock-lock")]
    core_clock_lock: bool,
    /// Optional NVML GPU core V/f clock offset in MHz (scalar or comma-separated per-GPU; RAII restored; >+210 MHz requires --core-clock-mhz).
    #[arg(
        long = "core-offset-mhz",
        alias = "core-offset",
        value_name = "MHZ",
        value_delimiter = ',',
        allow_hyphen_values = true
    )]
    core_offset: Vec<i32>,
    /// Optional NVML locked memory clock in MHz (scalar or comma-separated per-GPU; 0 = unchanged; REFUSED if display active).
    #[arg(
        long = "mem-clock-mhz",
        alias = "mem-clock",
        value_name = "MHZ",
        value_delimiter = ','
    )]
    mem_clock: Vec<u32>,
    /// Opt-in experimental core voltage (NVVDD) target in mV (scalar or comma-separated per-GPU;
    /// 0 = unchanged; range 650..=900; root + allowlisted driver + --full-clock-lock required;
    /// refused together with --autotune; NEVER used by default).
    #[arg(
        long = "undervolt",
        alias = "core-voltage",
        value_name = "MV",
        value_delimiter = ','
    )]
    core_voltage: Vec<u32>,
    /// Zero-write dry run for --undervolt: runs every read-only structural check and prints
    /// the planned voltage writes without writing anything (works unprivileged).
    #[arg(long = "undervolt-dry-run", alias = "core-voltage-dry-run")]
    core_voltage_dry_run: bool,
    /// Voltage-offset calculation mode for --undervolt (`auto` default = `curve` on GB202/GB203
    /// high-floor dies, `loaded` on GB206 low-floor dies; `loaded` forces deferred loaded-ref on all dies;
    /// `curve` forces runtime the runtime V/f curve V/F status curve).
    #[arg(long, value_enum, default_value_t = core_voltage::VoffMode::Auto)]
    voff_mode: core_voltage::VoffMode,
    /// Tested operating profile name (`max`, `balanced`, `efficiency`, `eco`, or `<name>-uv` for
    /// opt-in undervolt). Resolved per GPU from its own SKU profile table; explicit flags win
    /// field-by-field; refused together with `--autotune` in v1.
    #[arg(long)]
    profile: Option<String>,
    /// Print the resolved per-GPU operating plan (profile, shape, clocks, voltage) and exit
    /// without touching any GPU hardware or writing any NVML/RM setting.
    #[arg(long)]
    print_plan: bool,
    /// Soft-start ramp (seconds) from 25% up to target --gpu-share; 0 disables (default 3).
    #[arg(long)]
    ramp_secs: Option<u64>,
    /// Pool payout wallet address (supports WALLET.WORKER or WALLET/WORKER).
    #[arg(short = 'u', long)]
    wallet: Option<String>,
    /// Rig worker name override sent to pool.
    #[arg(short = 'w', long, visible_alias = "worker-name")]
    worker: Option<String>,
    /// Password / pool options string (e.g. "x", "mode=pplns", or "d=2097152").
    #[arg(short = 'p', long)]
    pass: Option<String>,
    /// Stratum proof wire encoding (auto detects zstd/plain_proof_zst and v2 gzip).
    #[arg(long, value_enum)]
    proof_encoding: Option<ProofEncodingArg>,
    /// Optional Base64 SHA-256 SPKI certificate pin for stratum+ssl:// pools (e.g. LuckyPool).
    #[arg(long)]
    tls_spki_pin: Option<String>,
    /// Opt-in bypass of TLS certificate verification (emits loud security warning).
    #[arg(long)]
    tls_insecure: bool,
    /// Stratum silent-connection stall timeout in seconds (default 450s for Pearl ~194s block tail).
    #[arg(long)]
    stratum_stall_secs: Option<u64>,
    /// Console statistics table interval in seconds (0 disables the periodic table; default 30).
    #[arg(long)]
    log_interval_secs: Option<u64>,
    /// Operating preset: auto (balanced on display GPU 0, max headless), desktop, balanced, max, efficiency.
    #[arg(long, value_enum)]
    preset: Option<MinePresetArg>,
    /// NVML process-aware desktop auto-yield mode on display-active GPUs.
    #[arg(long, value_enum)]
    auto_yield: Option<AutoYieldArg>,
    /// Duty-cycle share (%) used when --auto-yield throttle triggers (default 10).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=100))]
    yield_share: Option<u32>,
    /// Cooldown seconds after external GPU app exits before resuming from auto-yield (default 15).
    #[arg(long)]
    yield_resume_secs: Option<u64>,
    /// Minimum free VRAM headroom (MiB) enforced by desktop auto-yield (default 512).
    #[arg(long)]
    vram_reserve_mb: Option<u64>,
    /// Periodic 0-ULP SDC canary GEMM interval in minutes (0 disables timer; 2 consecutive verify failures still trigger).
    #[arg(long)]
    sdc_canary_mins: Option<u64>,
    /// Dev fee percentage (`dev-build` only; rejected in public release builds where dev fee is fixed at 2 %).
    #[cfg_attr(not(feature = "dev-build"), arg(long, hide = true))]
    #[cfg_attr(feature = "dev-build", arg(long))]
    dev_fee: Option<f64>,
    /// Disable dev fee (`dev-build` only; rejected in public release builds where dev fee is fixed at 2 %).
    #[cfg_attr(not(feature = "dev-build"), arg(long, hide = true))]
    #[cfg_attr(feature = "dev-build", arg(long))]
    no_dev_fee: bool,
    /// Allow FP8_DEV_FEE_WALLET / FP8_DEV_FEE_POOL env overrides and non-TLS dev pools (`dev-build` only).
    #[arg(long, hide = true)]
    unsafe_dev_fee_override: bool,
    /// Opt in to autotune's scope while mining: load saved B200-verified V/f profiles
    /// (`~/.config/fp8-engine/vf_<pci>.toml`), closed-loop V/f backoff, and autotune's limits
    /// (+210 MHz offset cap, no memory lock below 2,500 MHz or with a display active). Off by
    /// default: your clocks, offsets, memory lock and power limit are applied exactly as set.
    #[arg(long)]
    autotune: bool,
    /// Deprecated alias for `--autotune`.
    #[arg(long, hide = true)]
    use_vf_profile: bool,
    /// Opt-in power saving: lock the GDDR7 clock at P3 (about half speed, e.g. 7,001 MHz on an
    /// RTX 5090) once the GPU's display has been off for 8 s, release it within about 1-2 s of
    /// the display being on or its state unknown, and release it on exit (only if the miner set
    /// it). Never locks below 2,500 MHz. A GPU with its own `--mem-clock-mhz` / `mem_clock_mhz`
    /// keeps that setting. Needs root (a non-root user with CAP_SYS_ADMIN is refused by the
    /// driver), or the `[miner] power_save_on_cmd` / `power_save_off_cmd` hooks (for example
    /// LACT profiles) in the TOML config. Without hooks it arms only with `--preset efficiency`
    /// or a core clock lock at or below the saved `[xbar]` knee: P3 loses TH/s faster than it
    /// saves power at 1,942 MHz and uncapped.
    #[arg(long, visible_alias = "auto-p3")]
    power_save: bool,
    /// Minimum core clock offset floor (MHz) for automatic closed-loop V/f SDC backoff (default 0).
    #[arg(long, allow_hyphen_values = true)]
    vf_backoff_floor: Option<i32>,
    /// D12: allow NVML core offset writes on top of an active external (LACT) per-point V/f
    /// curve. Any NVML offset write replaces the curve with stock + offset; LACT's profile is
    /// re-applied on exit. Without it, autotune never writes an offset over a LACT curve.
    #[arg(long)]
    override_external_vf: bool,
    /// Multi-GPU fault policy: `isolate` (default on >1 GPU) quarantines a single faulted GPU; `exit-fatal` exits 42 immediately.
    #[arg(long, value_enum)]
    gpu_fault_policy: Option<GpuFaultPolicyArg>,
    /// Minimum healthy GPUs required before escalating isolated faults to EX_GPU_FATAL (42) (default: ceil(N/2)).
    #[arg(long)]
    min_healthy_gpus: Option<usize>,
    /// Operand generation mode: `stock` (default) or `eco` (opt-in low-toggle clean operands).
    #[arg(long, value_enum)]
    operands: Option<OperandsArg>,
    /// Explicit OQ-069 ack allowing `--operands eco` combined with `--undervolt` or `-uv` profiles on GB202 (RTX 5090).
    #[arg(long)]
    allow_eco_uv: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Interactive 30-second setup wizard generating a unified fp8-miner.toml.
    #[cfg_attr(
        not(feature = "dev-build"),
        command(
            after_help = "Note: the dev fee is fixed at 2 % in release builds (30s window every 25.0m; locked to 0 % in sim/benchmarks/autotune/selftest)."
        )
    )]
    Init {
        /// Output path for the generated unified config file.
        #[arg(long, default_value = "fp8-miner.toml")]
        output: PathBuf,
        /// Write config without interactive stdin prompts (uses flags/defaults).
        #[arg(long)]
        non_interactive: bool,
        /// Primary pool or gateway URL.
        #[arg(short = 'o', long)]
        pool: Option<String>,
        /// Optional failover pool URL.
        #[arg(long)]
        failover_pool: Option<String>,
        /// Pearl (PRL) payout wallet (supports WALLET.WORKER).
        #[arg(short = 'u', long)]
        wallet: Option<String>,
        /// Rig worker name override.
        #[arg(short = 'w', long)]
        worker: Option<String>,
        /// Pool password / options string.
        #[arg(short = 'p', long, default_value = "x")]
        pass: String,
        /// Operating preset (auto, desktop, balanced, max, efficiency).
        #[arg(long, value_enum)]
        preset: Option<MinePresetArg>,
        /// Dev fee percentage (`dev-build` only; rejected in public release builds where dev fee is fixed at 2 %).
        #[cfg_attr(not(feature = "dev-build"), arg(long, hide = true))]
        #[cfg_attr(feature = "dev-build", arg(long))]
        dev_fee: Option<f64>,
        /// Disable dev fee (`dev-build` only; rejected in public release builds where dev fee is fixed at 2 %).
        #[cfg_attr(not(feature = "dev-build"), arg(long, hide = true))]
        #[cfg_attr(feature = "dev-build", arg(long))]
        no_dev_fee: bool,
        /// Run a quick live Stratum handshake & authorization probe before writing config.
        #[arg(long)]
        test_auth: bool,
        /// Overwrite an existing output file (refused by default to protect credentials).
        #[arg(long)]
        force: bool,
    },
    /// Print detected GPU info, Protocol v4 policy, and optional SKU or unified config summary.
    Info {
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
    },
    /// Benchmark custom sm_120a QMMA kernel vs cuBLASLt FP8 baseline.
    BenchGemm {
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 5)]
        warmup: i32,
        #[arg(long, default_value_t = 20)]
        iters: i32,
        #[arg(long)]
        sweep: bool,
    },
    /// Benchmark full 100% GPU-resident Phase 2 mining pipeline and optionally verify a live hit.
    BenchPipeline {
        #[arg(short = 'c', long)]
        config: PathBuf,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 20)]
        rounds: u32,
        #[arg(long)]
        m: Option<i32>,
        #[arg(long)]
        n: Option<i32>,
        #[arg(long)]
        k: Option<i32>,
        #[arg(long)]
        swizzle: Option<i32>,
        #[arg(long, default_value_t = 64)]
        block_k: i32,
        #[arg(long, default_value_t = 3)]
        stages: i32,
        #[arg(long)]
        blocks_per_sm: Option<i32>,
        /// Lottery tile shape override (16x32 default, 4x128 fallback).
        #[arg(long, value_parser = parse_tile_arg)]
        tile: Option<(i32, i32)>,
        #[arg(long)]
        verify_hit: bool,
        #[arg(long)]
        json: bool,
        /// Optional output path to write a structured Markdown + JSON leaderboard report with SHA-256 integrity digest.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Optional NVML power limit in watts (0 = unchanged; RAII restored on exit).
        #[arg(long = "power-limit-w", alias = "power-limit", value_name = "W")]
        power_limit: Option<u32>,
        /// Optional NVML GPU core clock cap/lock in MHz (0 = unchanged; RAII restored on exit).
        #[arg(long = "core-clock-mhz", alias = "core-clock", value_name = "MHZ")]
        core_clock: Option<u32>,
        /// Write --core-clock-mhz as a full lock (min = max) instead of a cap.
        #[arg(long = "full-clock-lock", alias = "core-clock-lock")]
        core_clock_lock: bool,
        /// Optional NVML GPU core V/f clock offset in MHz (RAII restored on exit).
        #[arg(
            long = "core-offset-mhz",
            alias = "core-offset",
            value_name = "MHZ",
            allow_hyphen_values = true
        )]
        core_offset: Option<i32>,
        /// Optional NVML locked memory clock in MHz (0 = unchanged; RAII restored on exit).
        #[arg(long = "mem-clock-mhz", alias = "mem-clock", value_name = "MHZ")]
        mem_clock: Option<u32>,
        /// Opt-in experimental core voltage (NVVDD) target in mV (650..=900; 0 = unchanged;
        /// requires root + allowlisted driver + --core-clock-mhz --full-clock-lock).
        #[arg(long = "undervolt", alias = "core-voltage", value_name = "MV")]
        core_voltage: Option<u32>,
        /// Zero-write dry run for --undervolt (runs structural checks and prints planned writes).
        #[arg(long = "undervolt-dry-run", alias = "core-voltage-dry-run")]
        core_voltage_dry_run: bool,
        /// Voltage-offset calculation mode for --undervolt (`auto` default = `curve` on GB202/GB203
        /// high-floor dies, `loaded` on GB206 low-floor dies; `loaded` forces deferred loaded-ref on all dies;
        /// `curve` forces runtime the runtime V/f curve V/F status curve).
        #[arg(long, value_enum, default_value_t = core_voltage::VoffMode::Auto)]
        voff_mode: core_voltage::VoffMode,
        /// Tested operating profile name (`max`, `balanced`, `efficiency`, `eco`, or `<name>-uv`).
        /// Explicit flags (`--core-clock-mhz`, `--mem-clock-mhz`, `--m`, etc.) win field-by-field.
        #[arg(long)]
        profile: Option<String>,
        /// Print the resolved profile/shape/clock/voltage plan and exit without touching any GPU.
        #[arg(long)]
        print_plan: bool,
        /// Operand generation mode: `stock` (default) or `eco` (opt-in low-toggle clean operands).
        #[arg(long, value_enum, default_value_t = OperandsArg::Stock)]
        operands: OperandsArg,
        /// Explicit OQ-069 ack allowing `--operands eco` combined with `--undervolt` or `-uv` profiles on GB202 (RTX 5090).
        #[arg(long)]
        allow_eco_uv: bool,
    },
    /// Continuous live FP8 benchmark for tuning clocks/undervolts (no pool/wallet required).
    Bench {
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Optional SKU profile TOML override (auto-detected from GPU if omitted).
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Use the SKU's L2-safe efficiency geometry (e.g. 3840x13056x4096 on RTX 5090).
        #[arg(long)]
        efficiency: bool,
        #[arg(long)]
        m: Option<i32>,
        #[arg(long)]
        n: Option<i32>,
        #[arg(long)]
        k: Option<i32>,
        #[arg(long)]
        swizzle: Option<i32>,
        #[arg(long, default_value_t = 64)]
        block_k: i32,
        #[arg(long, default_value_t = 3)]
        stages: i32,
        #[arg(long)]
        blocks_per_sm: Option<i32>,
        /// Lottery tile shape override (16x32 default, 4x128 fallback).
        #[arg(long, value_parser = parse_tile_arg)]
        tile: Option<(i32, i32)>,
        /// Refresh interval in seconds (default 2.0, min 0.5).
        #[arg(long, default_value_t = 2.0)]
        interval: f64,
        /// Optional maximum duration in seconds (runs until Ctrl-C if omitted).
        #[arg(long)]
        duration: Option<f64>,
        /// Skip the startup 0-ULP zk-pow v4 hit verification.
        #[arg(long)]
        no_verify: bool,
        /// Pearl reference FP8 miner baseline throughput in TH/s for live comparison.
        #[arg(long)]
        ref_ths: Option<f64>,
        /// Pearl reference FP8 miner baseline power in watts for live efficiency comparison.
        #[arg(long)]
        ref_watts: Option<f64>,
        /// Emit one JSON object per refresh tick instead of the live terminal table.
        #[arg(long)]
        json: bool,
        /// Optional NVML power limit in watts (0 = unchanged; RAII restored on exit).
        #[arg(long = "power-limit-w", alias = "power-limit", value_name = "W")]
        power_limit: Option<u32>,
        /// Optional NVML GPU core clock cap/lock in MHz (0 = unchanged; RAII restored on exit).
        #[arg(long = "core-clock-mhz", alias = "core-clock", value_name = "MHZ")]
        core_clock: Option<u32>,
        /// Write --core-clock-mhz as a full lock (min = max) instead of a cap.
        #[arg(long = "full-clock-lock", alias = "core-clock-lock")]
        core_clock_lock: bool,
        /// Optional NVML GPU core V/f clock offset in MHz (RAII restored on exit).
        #[arg(
            long = "core-offset-mhz",
            alias = "core-offset",
            value_name = "MHZ",
            allow_hyphen_values = true
        )]
        core_offset: Option<i32>,
        /// Optional NVML locked memory clock in MHz (0 = unchanged; RAII restored on exit).
        #[arg(long = "mem-clock-mhz", alias = "mem-clock", value_name = "MHZ")]
        mem_clock: Option<u32>,
        /// Opt-in experimental core voltage (NVVDD) target in mV (650..=900; 0 = unchanged;
        /// requires root + allowlisted driver + --core-clock-mhz --full-clock-lock).
        #[arg(long = "undervolt", alias = "core-voltage", value_name = "MV")]
        core_voltage: Option<u32>,
        /// Zero-write dry run for --undervolt (runs structural checks and prints planned writes).
        #[arg(long = "undervolt-dry-run", alias = "core-voltage-dry-run")]
        core_voltage_dry_run: bool,
        /// Voltage-offset calculation mode for --undervolt (`auto` default = `curve` on GB202/GB203
        /// high-floor dies, `loaded` on GB206 low-floor dies; `loaded` forces deferred loaded-ref on all dies;
        /// `curve` forces runtime the runtime V/f curve V/F status curve).
        #[arg(long, value_enum, default_value_t = core_voltage::VoffMode::Auto)]
        voff_mode: core_voltage::VoffMode,
        /// Operand generation mode: `stock` (default) or `eco` (opt-in low-toggle clean operands).
        #[arg(long, value_enum, default_value_t = OperandsArg::Stock)]
        operands: OperandsArg,
        /// Explicit OQ-069 ack allowing `--operands eco` combined with `--undervolt` on GB202 (RTX 5090).
        #[arg(long)]
        allow_eco_uv: bool,
    },
    /// Run multi-GPU Certificate v4 FP8 miner with telemetry HTTP server and thermal watchdog.
    #[cfg_attr(
        not(feature = "dev-build"),
        command(
            after_help = "Note: the dev fee is fixed at 2 % in release builds (30s window every 25.0m; locked to 0 % in sim/benchmarks/autotune/selftest)."
        )
    )]
    Mine(MineArgs),
    /// Steady-state 5 Hz NVML power-efficiency & geometry autotuner with mandatory B200 bit-exactness gate.
    Autotune {
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(short = 'c', long)]
        config: Option<PathBuf>,
        /// Lottery tile shape override (16x32 default, 4x128 fallback).
        #[arg(long, value_parser = parse_tile_arg)]
        tile: Option<(i32, i32)>,
        /// Active GPU warmup duration (seconds) before 5 Hz NVML sampling begins.
        #[arg(long, default_value_t = 2.0)]
        warmup_secs: f64,
        /// Steady-state active measurement duration (seconds) per candidate.
        #[arg(long, default_value_t = 5.0)]
        sample_secs: f64,
        /// Pre-sweep thermal soak duration (seconds, early exit when dT/dt < 0.5 C / 10s; 0 disables).
        #[arg(long, default_value_t = autotune::DEFAULT_THERMAL_SOAK_SECS)]
        thermal_soak_secs: f64,
        /// Sweep a reduced quick candidate set.
        #[arg(long)]
        quick: bool,
        /// Benchmark only the L2-safe --preset efficiency geometry (e.g. 3840x13056x4096 on RTX 5090).
        #[arg(long)]
        efficiency: bool,
        /// Ranking objective (`efficiency` = TFLOP/W, `throughput` = TFLOP/s).
        #[arg(long, value_enum, default_value_t = AutotuneObjectiveArg::Efficiency)]
        objective: AutotuneObjectiveArg,
        /// Explicitly apply NVML power/clock changes (requires root/CAP_SYS_ADMIN; RAII restored on exit/SIGINT).
        #[arg(long)]
        apply_clocks: bool,
        /// Comma-separated power limits in watts (requires --apply-clocks).
        #[arg(
            long = "power-limits-w",
            alias = "power-limits",
            value_name = "W",
            value_delimiter = ','
        )]
        power_limits: Vec<u32>,
        /// Comma-separated locked max GPU core clocks in MHz (requires --apply-clocks).
        #[arg(
            long = "core-clocks-mhz",
            alias = "core-clocks",
            value_name = "MHZ",
            value_delimiter = ','
        )]
        core_clocks: Vec<u32>,
        /// Comma-separated GPC VF core clock offsets in MHz (requires --apply-clocks; auto-backs off -30 MHz on B200 divergence).
        #[arg(
            long = "core-offsets-mhz",
            alias = "core-offsets",
            value_name = "MHZ",
            value_delimiter = ',',
            allow_hyphen_values = true
        )]
        core_offsets: Vec<i32>,
        /// Comma-separated memory clock locks in MHz (requires --apply-clocks; REFUSED if display is active).
        #[arg(
            long = "mem-clocks-mhz",
            alias = "mem-clocks",
            value_name = "MHZ",
            value_delimiter = ','
        )]
        mem_clocks: Vec<u32>,
        /// Run closed-loop ascending +30 MHz V/f frontier search with J/TF knee anchor and permanent stability guardband.
        #[arg(long)]
        vf_frontier: bool,
        /// Run paired interleaved P3 vs. P1 XBAR crossover bisection (chains V/f frontier on both P3 & P1 when combined with --vf-frontier).
        #[arg(long)]
        xbar_crossover: bool,
        /// Maximum acceptable P3 vs. P1 XBAR throughput loss (%) when locating the crossover knee (default 3.0).
        #[arg(long, default_value_t = autotune::DEFAULT_XBAR_MAX_LOSS_PCT)]
        xbar_max_loss_pct: f64,
        /// Persist full-die B200-verified winning V/f profile v2 to `~/.config/fp8-engine/vf_<pci>.toml`.
        #[arg(long)]
        save_vf_profile: bool,
        /// Optional CSV file to export full autotune table.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Emit results as JSON.
        #[arg(long)]
        json: bool,
        /// Accepted for old scripts; no effect (widened offsets need --widen and a clock cap).
        #[arg(long, hide = true)]
        allow_unlocked_high_offset: bool,
        /// Widened SDC-gated V/f frontier: above +210 MHz (to +800 in every band, always under
        /// an SM clock cap <= 2,550 MHz) in 25 MHz steps, each gated by
        /// Layer A + Layer B DMR, then a 4.0e16-MAC qualification soak (requires --vf-frontier).
        #[arg(long)]
        widen: bool,
        /// D12: allow NVML offset / memory-lock writes on top of an active LACT curve or memory
        /// offset (the curve is replaced; LACT's profile is re-applied on exit).
        #[arg(long)]
        override_external_vf: bool,
    },
    /// Replay crash-recovery restore journals left by a killed `mine` / `autotune` (NVML offset,
    /// clock locks, power limit, LACT profile). Run by systemd `ExecStopPost=`.
    RestoreState,
    /// Zero-write structural probe and diagnostics for opt-in `--undervolt`.
    #[command(name = "undervolt", alias = "core-voltage")]
    CoreVoltage {
        #[command(subcommand)]
        cmd: CoreVoltageCommands,
    },
    /// Validate sm_120 hardware 0-ULP B200 GEMM parity, 16x32 & 4x128 Certificate v4 proofs, and NVML binding.
    Selftest {
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Run selftest on every detected CUDA GPU.
        #[arg(long)]
        all: bool,
    },
    /// Benchmark local CPU Plonky2 v4 ZK prover latency on a GPU-mined PlainProofV4 hit.
    BenchProver {
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 128)]
        m: i32,
        #[arg(long, default_value_t = 128)]
        n: i32,
        #[arg(long, default_value_t = 1024)]
        k: i32,
        /// Lottery tile shape (16x32 default, 4x128 fallback).
        #[arg(long, value_parser = parse_tile_arg, default_value = "16x32")]
        tile: (i32, i32),
    },
}

#[derive(Subcommand)]
enum CoreVoltageCommands {
    /// Zero-write structural probe of the GPU voltage rail (works unprivileged).
    Probe {
        /// CUDA device index to inspect (ignored if --pci is provided).
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Explicit PCI Bus ID (e.g. 00000000:01:00.0 or 0000:01:00.0).
        #[arg(long)]
        pci: Option<String>,
        /// Optional target core voltage in mV (650..=900) to print the exact planned writes.
        #[arg(long)]
        target_mv: Option<u32>,
    },
    /// Zero-write runtime V/F status curve dump (driver V/f curve) with optional curve-mode plan.
    #[command(name = "curve", alias = "vf-status")]
    VfStatus {
        /// CUDA device index to inspect (ignored if --pci is provided).
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Explicit PCI Bus ID (e.g. 00000000:01:00.0 or 0000:01:00.0).
        #[arg(long)]
        pci: Option<String>,
        /// Optional SM clock lock in MHz to evaluate V_status(lock) and curve shift.
        #[arg(long)]
        lock_mhz: Option<u32>,
        /// Optional target core voltage in mV (650..=900) to compute the curve shift.
        #[arg(long)]
        target_mv: Option<u32>,
        /// Dry-run approximation ONLY (stock curve, no NVML offset applied): look up V_status at lock - N MHz.
        #[arg(long, allow_hyphen_values = true)]
        assume_offset_mhz: Option<i32>,
    },
}

fn tflops(m: i32, n: i32, k: i32, ms: f64) -> f64 {
    let ops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    ops / (ms * 1e-3) / 1e12
}

/// Self-contained FIPS 180-4 SHA-256 hex digest (zero external crate dependency).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

#[derive(Debug, Clone, serde::Serialize)]
struct BenchPipelineReportPayload {
    miner_version: String,
    timestamp_unix_s: u64,
    gpu_name: String,
    pci_bus_id: String,
    cc: String,
    sm_count: i32,
    l2_cache_mib: f64,
    total_vram_gib: f64,
    sku: String,
    m: i32,
    n: i32,
    k: i32,
    tile: String,
    block_k: i32,
    stages: i32,
    swizzle: i32,
    blocks_per_sm: i32,
    static_vram_mib: f64,
    rounds: u32,
    elapsed_ms: f64,
    ms_per_round: f64,
    effective_tflops: f64,
    pearl_ths: f64,
    tiles_per_sec: f64,
    tiles_per_round: usize,
    /// Average board power over the timed window (R2 W0 0e: sampled inside the loop).
    power_w: Option<f64>,
    tflops_per_watt: Option<f64>,
    temp_c: Option<f64>,
    sm_clock_mhz: Option<u32>,
    mem_clock_mhz: Option<u32>,
    verified_hit: bool,
    /// `--verify-hit` was requested (the report is written before it runs, then rewritten).
    verify_hit_requested: bool,
    /// Full timed-window power summary (avg/max W, clocks, throttle duty, sample count).
    power_window: bench_power::PowerWindowSummary,
    pj_per_mac: Option<f64>,
    peak_pct_at_clk: Option<f64>,
    median_sm_clock_mhz: Option<f64>,
    tensor_peak_tmacs: Option<f64>,
    kernel_tmacs: Option<f64>,
    kernel_peak_pct: Option<f64>,
    wall_peak_pct: Option<f64>,
}

fn render_bench_pipeline_report(
    payload: &BenchPipelineReportPayload,
) -> Result<(String, String, String)> {
    let canonical_json = serde_json::to_string(payload)?;
    let digest = sha256_hex(canonical_json.as_bytes());
    let wrapped_json = serde_json::to_string_pretty(&serde_json::json!({
        "integrity_sha256": digest,
        "report": payload,
    }))?;
    let pwr = payload
        .power_w
        .map(|w| format!("{w:.1} W"))
        .unwrap_or_else(|| "N/A".to_string());
    let eff = payload
        .tflops_per_watt
        .map(|e| format!("{e:.4} TF/W"))
        .unwrap_or_else(|| "N/A".to_string());
    let temp = payload
        .temp_c
        .map(|t| format!("{t:.0} °C"))
        .unwrap_or_else(|| "N/A".to_string());
    let pw = &payload.power_window;
    let window = match (pw.avg_power_w, pw.max_power_w) {
        (Some(avg), Some(mx)) => format!(
            "{} samples / {:.1} s in the timed loop (first 1.0 s skipped): avg {avg:.1} W, max {mx:.1} W, \
             throttle OR {}, SwPowerCap {:.0} %, HW slowdown {:.0} %",
            pw.samples,
            pw.window_s,
            pw.throttle_mask_or
                .map(|m| format!("0x{m:x}"))
                .unwrap_or_else(|| "N/A".into()),
            pw.sw_pwr_pct.unwrap_or(0.0),
            pw.hw_slow_pct.unwrap_or(0.0),
        ),
        _ => format!(
            "N/A ({} samples < {} after the 1.0 s skip; run more --rounds)",
            pw.samples,
            bench_power::MIN_SAMPLES
        ),
    };
    let cross = power_cross_check_line(pw);
    let pjm = payload
        .pj_per_mac
        .map(|v| format!("{v:.3} pJ/MAC"))
        .unwrap_or_else(|| "N/A".to_string());
    let peak = payload
        .peak_pct_at_clk
        .map(|v| format!("{v:.2} %"))
        .unwrap_or_else(|| "N/A".to_string());
    let md = format!(
        "# FP8 Engine Benchmark Report\n\n\
        - **Miner Version:** `fp8-miner v{}`\n\
        - **Timestamp (Unix):** `{}`\n\
        - **Integrity Digest (SHA-256):** `{}`\n\n\
        ## Hardware & Geometry\n\n\
        | Field | Value |\n\
        | --- | --- |\n\
        | GPU | {} (`{}`) |\n\
        | Architecture | `sm_{}` ({} SMs, {:.1} MiB L2, {:.2} GiB VRAM) |\n\
        | SKU Profile | `{}` |\n\
        | Shape (`M×N×K`) | `{}×{}×{}` (tile `{}`, `BK={}`, `stages={}`, `swizzle={}`, `bps={}`) |\n\
        | Static VRAM | {:.2} MiB |\n\n\
        ## Sustained Performance\n\n\
        | Metric | Value |\n\
        | --- | --- |\n\
        | Rounds Executed | {} ({:.2} ms total, {:.3} ms/round) |\n\
        | Effective Throughput | **{:.2} TFLOP/s** |\n\
        | Pearl Hashrate | **{:.2} TH/s** |\n\
        | Lottery Tiles/s | {:.1} ({} tiles/round) |\n\
        | Power / Efficiency | {} / {} |\n\
        | Power window | {} |\n\
        | Power cross-checks | {} |\n\
        | Energy / Peak | {} / {} of dense FP8 peak at the sampled SM clock |\n\
        | Temp / Clocks | {} / SM={:?} MHz, MEM={:?} MHz |\n\
        | B200 Hit Verification | {} |\n\n\
        ## Machine-Readable JSON\n\n\
        ```json\n{}\n```\n",
        payload.miner_version,
        payload.timestamp_unix_s,
        digest,
        payload.gpu_name,
        payload.pci_bus_id,
        payload.cc,
        payload.sm_count,
        payload.l2_cache_mib,
        payload.total_vram_gib,
        payload.sku,
        payload.m,
        payload.n,
        payload.k,
        payload.tile,
        payload.block_k,
        payload.stages,
        payload.swizzle,
        payload.blocks_per_sm,
        payload.static_vram_mib,
        payload.rounds,
        payload.elapsed_ms,
        payload.ms_per_round,
        payload.effective_tflops,
        payload.pearl_ths,
        payload.tiles_per_sec,
        payload.tiles_per_round,
        pwr,
        eff,
        window,
        cross,
        pjm,
        peak,
        temp,
        payload.sm_clock_mhz,
        payload.mem_clock_mhz,
        if payload.verified_hit {
            "PASS"
        } else if payload.verify_hit_requested {
            "PENDING (report written before --verify-hit; rewritten on success)"
        } else {
            "SKIPPED"
        },
        wrapped_json,
    );
    Ok((digest, md, wrapped_json))
}

/// Energy-counter and ~20 ms sample-buffer power over the timed window (R2 W0 0d).
fn power_cross_check_line(pw: &bench_power::PowerWindowSummary) -> String {
    let energy = pw
        .energy_avg_power_w
        .map(|w| format!("energy counter avg {w:.1} W"))
        .unwrap_or_else(|| "energy counter N/A".into());
    let buf = match (pw.buf_min_w, pw.buf_avg_w, pw.buf_max_w) {
        (Some(lo), Some(avg), Some(hi)) => format!(
            "20 ms buffer {} samples min/avg/max {lo:.1}/{avg:.1}/{hi:.1} W",
            pw.buf_samples
        ),
        _ => format!("20 ms buffer N/A ({} samples)", pw.buf_samples),
    };
    format!("{energy}; {buf}")
}

fn write_bench_pipeline_report(
    report_path: &Path,
    payload: &BenchPipelineReportPayload,
    quiet: bool,
) -> Result<()> {
    let (digest, md_body, json_body) = render_bench_pipeline_report(payload)?;
    if let Some(parent_dir) = report_path.parent()
        && !parent_dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent_dir)?;
    }
    let is_json_ext = report_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    std::fs::write(report_path, if is_json_ext { json_body } else { md_body })?;
    if !quiet {
        println!(
            "Wrote benchmark report to {} (sha256={digest})",
            report_path.display()
        );
    }
    Ok(())
}

fn resolve_relative_sku_path(config_file: &Path, sku_path: &Path) -> PathBuf {
    if sku_path.is_absolute() || sku_path.exists() {
        return sku_path.to_path_buf();
    }
    if let Some(parent) = config_file.parent() {
        let candidate = parent.join(sku_path);
        if candidate.exists() {
            return candidate;
        }
    }
    sku_path.to_path_buf()
}

fn build_mine_config(
    args: MineArgs,
    detected_devices: &[(i32, String, Option<bool>)],
) -> Result<worker::MineConfig> {
    ensure!(!detected_devices.is_empty(), "no CUDA devices detected");

    let (unified, legacy_sku_path, unified_config_path): (
        Option<MinerConfigFile>,
        Option<PathBuf>,
        Option<PathBuf>,
    ) = match args.config {
        Some(path) => match load_config_auto(&path)? {
            LoadedConfig::Unified(u) => (Some(u), None, Some(path)),
            LoadedConfig::LegacySkuPath(p) => (None, Some(p), None),
        },
        None => (None, None, None),
    };

    let toml_miner = unified.as_ref().map(|u| &u.miner);
    let toml_gpus = unified.as_ref().map(|u| u.gpus.as_slice()).unwrap_or(&[]);
    let toml_pools = unified.as_ref().map(|u| u.pools.as_slice()).unwrap_or(&[]);

    // Validate explicit CLI ranges up front.
    for &s in &args.gpu_share {
        ensure!(
            (1..=100).contains(&s),
            "--gpu-share must be in 1..=100 (got {s})"
        );
    }
    for &t in &args.max_temp_c {
        ensure!(
            t.is_finite() && (30.0..=110.0).contains(&t),
            "--max-temp-c must be within 30..=110 °C (got {t})"
        );
    }
    if let Some(s) = toml_miner.and_then(|m| m.gpu_share) {
        ensure!(
            (1..=100).contains(&s),
            "[miner].gpu_share must be in 1..=100 (got {s})"
        );
    }
    if let Some(t) = toml_miner.and_then(|m| m.max_temp_c) {
        ensure!(
            t.is_finite() && (30.0..=110.0).contains(&t),
            "[miner].max_temp_c must be within 30..=110 °C (got {t})"
        );
    }
    for g in toml_gpus {
        if let Some(s) = g.gpu_share {
            ensure!(
                (1..=100).contains(&s),
                "[[gpus]].gpu_share must be in 1..=100 (got {s})"
            );
        }
        if let Some(t) = g.max_temp_c {
            ensure!(
                t.is_finite() && (30.0..=110.0).contains(&t),
                "[[gpus]].max_temp_c must be within 30..=110 °C (got {t})"
            );
        }
    }

    // Select active CUDA devices: CLI `--devices` wins; otherwise filter out `enabled = false` in `[[gpus]]`.
    let (selected_devices, effective_devices_opt): (
        Vec<(i32, String, Option<bool>)>,
        Option<Vec<i32>>,
    ) = if let Some(cli_devs) = args.devices {
        ensure!(!cli_devs.is_empty(), "--devices cannot be empty");
        let mut sel = Vec::with_capacity(cli_devs.len());
        for d in &cli_devs {
            let Some(found) = detected_devices.iter().find(|(id, _, _)| id == d) else {
                bail!(
                    "invalid --devices entry {d} (detected devices: {:?})",
                    detected_devices
                        .iter()
                        .map(|(id, _, _)| *id)
                        .collect::<Vec<_>>()
                );
            };
            sel.push(found.clone());
        }
        (sel, Some(cli_devs))
    } else if !toml_gpus.is_empty() {
        let mut sel = Vec::new();
        let mut any_disabled = false;
        for dev in detected_devices {
            let enabled = match_gpu_config_entry(toml_gpus, dev.0, &dev.1)
                .map(|e| e.enabled)
                .unwrap_or(true);
            if enabled {
                sel.push(dev.clone());
            } else {
                any_disabled = true;
            }
        }
        ensure!(
            !sel.is_empty(),
            "all detected GPUs are disabled (`enabled = false`) in unified config"
        );
        let dev_opt = if any_disabled {
            Some(sel.iter().map(|(id, _, _)| *id).collect())
        } else {
            None
        };
        (sel, dev_opt)
    } else {
        (detected_devices.to_vec(), None)
    };

    // Resolve operating preset (`auto` inspects display activity on first selected GPU).
    let requested_preset = match args.preset {
        Some(p) => MinerPreset::from(p),
        None => match toml_miner.and_then(|m| m.preset.as_deref()) {
            Some(s) => MinerPreset::parse_str(s)?,
            None => MinerPreset::Auto,
        },
    };
    let first_display_active = selected_devices.first().and_then(|(_, _, disp)| *disp);
    let preset_defaults = resolve_preset_defaults(requested_preset, first_display_active);

    // Resolve default top-level operating parameters (CLI > unified TOML > preset defaults).
    let default_gpu_share = args
        .gpu_share
        .first()
        .copied()
        .or_else(|| toml_miner.and_then(|m| m.gpu_share))
        .unwrap_or(preset_defaults.gpu_share);
    ensure!(
        (1..=100).contains(&default_gpu_share),
        "--gpu-share must be in 1..=100 (got {default_gpu_share})"
    );
    let default_yield_ms = args
        .yield_ms
        .first()
        .copied()
        .or_else(|| toml_miner.and_then(|m| m.yield_ms))
        .unwrap_or(preset_defaults.yield_ms);
    let default_max_temp_c = args
        .max_temp_c
        .first()
        .copied()
        .or_else(|| toml_miner.and_then(|m| m.max_temp_c))
        .unwrap_or(84.0);
    ensure!(
        default_max_temp_c.is_finite() && (30.0..=110.0).contains(&default_max_temp_c),
        "--max-temp-c must be finite and within 30..=110 C (got {default_max_temp_c})"
    );

    let selected_pairs: Vec<(i32, String)> = selected_devices
        .iter()
        .map(|(id, pci, _)| (*id, pci.clone()))
        .collect();
    let mut per_gpu_overrides = build_per_gpu_override_map(
        &selected_pairs,
        toml_gpus,
        &args.gpu_share,
        &args.yield_ms,
        &args.max_temp_c,
        &args.power_limit,
        &args.core_clock,
        &args.core_offset,
        &args.mem_clock,
        default_gpu_share,
        default_yield_ms,
        default_max_temp_c,
    )?;
    if args.core_clock_lock {
        for ov in per_gpu_overrides.values_mut() {
            ov.core_clock_lock = true;
        }
    }

    // Tune policy: "No autotune = no limits. Autotune = our set scope and limits." Autotune is
    // opt-in (`--autotune` / `[miner].autotune = true`; `use_vf_profile` is the old alias).
    let autotune_enabled = crate::config::resolve_autotune_enabled(
        args.autotune,
        args.use_vf_profile,
        toml_miner.and_then(|m| m.autotune),
        toml_miner.and_then(|m| m.use_vf_profile),
    );
    let (effective_profile, profile_from_toml) = match args
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(p) => (Some(p.to_string()), false),
        None => match toml_miner
            .and_then(|m| m.profile.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(p) => (Some(p.to_string()), true),
            None => (None, false),
        },
    };
    crate::config::validate_profile_vs_autotune(effective_profile.as_deref(), autotune_enabled)?;

    // Opt-in `--undervolt`: validate CLI/TOML values, resolve `--profile` per GPU (explicit
    // user values win field-by-field), then enforce TOML sticky ack, `--autotune` refusal, full
    // SM clock lock requirement, root privilege gate, and GB206 offset pre-check BEFORE any write.
    let cli_cv_per_gpu =
        core_voltage::validate_core_voltage_list(&args.core_voltage, selected_pairs.len())?;
    let toml_miner_cv = match toml_miner.and_then(|m| m.core_voltage_mv) {
        Some(mv) => core_voltage::validate_core_voltage_mv(mv)?,
        None => None,
    };
    let mut toml_cv_used = false;
    let mut any_core_voltage = false;
    for (idx, (dev_idx, pci)) in selected_pairs.iter().enumerate() {
        let gpu_toml_cv = match match_gpu_config_entry(toml_gpus, *dev_idx, pci)
            .and_then(|g| g.core_voltage_mv)
        {
            Some(mv) => core_voltage::validate_core_voltage_mv(mv)?,
            None => None,
        };
        let eff_cv = if !args.core_voltage.is_empty() {
            cli_cv_per_gpu[idx]
        } else if let Some(mv) = gpu_toml_cv.or(toml_miner_cv) {
            toml_cv_used = true;
            Some(mv)
        } else {
            None
        };
        if let Some(mv) = eff_cv {
            any_core_voltage = true;
            if let Some(ov) = per_gpu_overrides.get_mut(dev_idx) {
                ov.core_voltage_mv = Some(mv);
            }
        }
        if let Some(ov) = per_gpu_overrides.get_mut(dev_idx) {
            ov.voff_mode = args.voff_mode;
        }
    }
    let operand_mode = match args.operands {
        Some(o) => fp8_protocol::OperandMode::from(o),
        None => {
            let raw = toml_miner
                .and_then(|m| m.operands.as_deref())
                .or_else(|| unified.as_ref().and_then(|u| u.operands.as_deref()));
            match raw {
                Some(s) => s.parse::<fp8_protocol::OperandMode>()?,
                None => fp8_protocol::OperandMode::Stock,
            }
        }
    };
    let allow_eco_uv = args.allow_eco_uv
        || toml_miner
            .and_then(|m| m.allow_eco_uv)
            .or_else(|| unified.as_ref().and_then(|u| u.allow_eco_uv))
            .unwrap_or(false);

    let early_sku_path: Option<PathBuf> = legacy_sku_path.clone().or_else(|| {
        toml_miner
            .and_then(|m| m.sku_config.as_deref())
            .map(|raw_sku| match unified_config_path.as_deref() {
                Some(cfg_p) => resolve_relative_sku_path(cfg_p, raw_sku),
                None => raw_sku.to_path_buf(),
            })
    });
    let mut detected_gb202_by_dev: std::collections::HashMap<i32, bool> =
        std::collections::HashMap::new();
    if let Some(ref prof_name) = effective_profile {
        for (dev_idx, pci) in &selected_pairs {
            let sku = if let Some(ref sku_path) = early_sku_path {
                SkuProfile::from_toml_file(sku_path)?
            } else {
                let info = get_device_info(*dev_idx).map_err(|e| {
                    anyhow::anyhow!(
                        "GPU [{dev_idx}] (pci={pci}): failed to query device info for --profile '{prof_name}': {e:#}"
                    )
                })?;
                worker::resolve_sku_for_device(&info, None)?
            };
            detected_gb202_by_dev.insert(
                *dev_idx,
                core_voltage::is_gb202_die(&sku.name, Some(sku.sm_count as i32)),
            );
            let user_ov = per_gpu_overrides.get(dev_idx).cloned().unwrap_or_default();
            let resolved = crate::config::resolve_profile_overrides(&sku, prof_name, &user_ov)
                .map_err(|e| anyhow::anyhow!("GPU [{dev_idx}] (pci={pci}): {e}"))?;
            for note in &resolved.notes {
                info!("[fp8-miner][gpu={dev_idx} pci={pci}] {note}");
            }
            if resolved.overrides.core_voltage_mv.is_some() {
                any_core_voltage = true;
                if resolved.profile_supplied_undervolt && profile_from_toml {
                    toml_cv_used = true;
                }
            }
            per_gpu_overrides.insert(*dev_idx, resolved.overrides);
        }
    }
    if any_core_voltage && operand_mode.is_eco() {
        for (dev_idx, pci) in &selected_pairs {
            if let Some(ov) = per_gpu_overrides.get(dev_idx)
                && ov.core_voltage_mv.is_some()
            {
                let is_gb202 = match detected_gb202_by_dev.get(dev_idx).copied() {
                    Some(v) => v,
                    None => {
                        if let Some(ref sku_path) = early_sku_path {
                            let sku = SkuProfile::from_toml_file(sku_path)?;
                            core_voltage::is_gb202_die(&sku.name, Some(sku.sm_count as i32))
                        } else {
                            let info = get_device_info(*dev_idx).map_err(|e| {
                                anyhow::anyhow!(
                                    "GPU [{dev_idx}] (pci={pci}): failed to query device info for OQ-069 eco+undervolt guard: {e:#}"
                                )
                            })?;
                            core_voltage::is_gb202_die(&info.name, Some(info.sm_count))
                        }
                    }
                };
                core_voltage::validate_gb202_eco_uv_guard(
                    is_gb202,
                    operand_mode,
                    true,
                    allow_eco_uv,
                )
                .map_err(|e| anyhow::anyhow!("GPU [{dev_idx}] (pci={pci}): {e}"))?;
            }
        }
    }
    core_voltage::validate_toml_opt_in_ack(
        toml_cv_used,
        toml_miner
            .and_then(|m| m.core_voltage_ack_sticky)
            .unwrap_or(false),
    )?;
    let dry_run_mode = args.core_voltage_dry_run || args.print_plan;
    if any_core_voltage {
        let is_root = core_voltage::is_effective_root();
        for (dev_idx, pci) in &selected_pairs {
            if let Some(ov) = per_gpu_overrides.get(dev_idx)
                && let Some(mv) = ov.core_voltage_mv
            {
                let has_full_lock = ov.core_clock_mhz.is_some() && ov.core_clock_lock;
                core_voltage::validate_write_policy(
                    mv,
                    autotune_enabled,
                    has_full_lock,
                    is_root,
                    dry_run_mode,
                )
                .map_err(|e| anyhow::anyhow!("GPU [{dev_idx}] (pci={pci}): {e}"))?;
                if !dry_run_mode {
                    core_voltage::precheck_offset_guard_live(
                        pci,
                        mv,
                        ov.core_offset_mhz.unwrap_or(0),
                        false,
                    )
                    .map_err(|e| anyhow::anyhow!("GPU [{dev_idx}] (pci={pci}): {e}"))?;
                }
            }
        }
    }
    if autotune_enabled {
        info!(
            "[fp8-miner] autotune: on (saved V/f profiles, closed-loop V/f backoff, +{} MHz offset cap or the SDC-qualified widened band under an SM clock cap, memory-lock guards, external V/f curve guard)",
            crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ
        );
    }
    if autotune_enabled {
        let nvml_live = NvmlSession::shared();
        let live_driver = nvml_live.as_ref().and_then(|s| s.get_driver_version());
        let preset_key = preset_defaults.effective_preset.as_str();
        for (dev_idx, pci, display_active) in &selected_devices {
            match autotune::VfProfileV2::load_for_pci(pci) {
                Ok(Some(v2)) => {
                    let nvml_h = nvml_live
                        .as_ref()
                        .and_then(|s| s.device_by_pci_bus_id(pci).ok());
                    let live_uuid = match (&nvml_live, &nvml_h) {
                        (Some(s), Some(h)) => s.get_uuid(h),
                        _ => None,
                    };
                    let live_vbios = match (&nvml_live, &nvml_h) {
                        (Some(s), Some(h)) => s.get_vbios_version(h),
                        _ => None,
                    };
                    // Hardware identity guard: reject profile if PCI slot now holds a different physical GPU UUID.
                    if let (Some(saved_u), Some(cur_u)) =
                        (v2.gpu.gpu_uuid.as_deref(), live_uuid.as_deref())
                        && saved_u != cur_u
                    {
                        error!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] REJECTED saved V/f profile: GPU UUID mismatch (saved={saved_u}, live={cur_u}) — re-run `fp8-miner autotune --vf-frontier --save-vf-profile`"
                        );
                        continue;
                    }
                    let Some((slot_name, entry)) = v2.select_preset(preset_key) else {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] WARNING: saved V/f profile has no [{preset_key}] slot; running stock clocks (no cross-slot fallback; re-run autotune for this preset or choose a calibrated one)"
                        );
                        continue;
                    };
                    if !entry.verified_b200_fulldie {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] skipping saved V/f profile [{slot_name}] (verified_b200_fulldie=false)"
                        );
                        continue;
                    }
                    let driver_changed = v2.gpu.driver_version.is_some()
                        && live_driver.is_some()
                        && v2.gpu.driver_version != live_driver;
                    let vbios_changed = v2.gpu.vbios_version.is_some()
                        && live_vbios.is_some()
                        && v2.gpu.vbios_version != live_vbios;
                    if driver_changed || vbios_changed {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] WARNING: driver/VBIOS changed since V/f calibration (saved drv={:?}/vbios={:?}, live drv={:?}/vbios={:?}) — enforcing mandatory startup Layer A canary",
                            v2.gpu.driver_version, v2.gpu.vbios_version, live_driver, live_vbios
                        );
                    }
                    let widened = autotune::widened_qualification(
                        entry,
                        driver_changed || vbios_changed,
                        autotune::unix_now_secs(),
                    );
                    if entry.core_offset_mhz > crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ
                        && let Err(why) = &widened
                    {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] saved offset {:+} MHz is in the widened band but {why}; capped at +{} MHz until `autotune --vf-frontier --widen --save-vf-profile` re-qualifies it",
                            entry.core_offset_mhz,
                            crate::config::AUTOTUNE_MAX_CORE_OFFSET_MHZ
                        );
                    }
                    let ov = per_gpu_overrides.entry(*dev_idx).or_default();
                    ov.widened_qualified = widened.is_ok();
                    if ov.power_limit_w.is_none() && entry.power_limit_w.is_some() {
                        ov.power_limit_w = entry.power_limit_w;
                    }
                    if ov.core_clock_mhz.is_none() && entry.core_clock_mhz.is_some() {
                        ov.core_clock_mhz = entry.core_clock_mhz;
                    }
                    if ov.core_offset_mhz.is_none() && entry.core_offset_mhz != 0 {
                        ov.core_offset_mhz = Some(entry.core_offset_mhz);
                    }
                    if ov.calibrated_temp_c.is_none() {
                        ov.calibrated_temp_c = entry.calibrated_temp_c;
                    }
                    ov.require_startup_canary = true;
                    ov.vf_profile_slot = Some(slot_name.to_string());
                    if ov.mem_clock_mhz.is_none()
                        && let Some(mem_mhz) = entry.mem_clock_mhz
                    {
                        if mem_mhz < 2500 {
                            warn!(
                                "[fp8-miner][gpu={dev_idx} pci={pci}] V/f profile mem_clock={mem_mhz} MHz skipped (< 2500 MHz P5 XBAR cliff banned)"
                            );
                        } else if autotune::is_mem_clock_lock_allowed(*display_active) {
                            ov.mem_clock_mhz = Some(mem_mhz);
                        } else {
                            warn!(
                                "[fp8-miner][gpu={dev_idx} pci={pci}] V/f profile mem_clock={mem_mhz} MHz skipped (display_active={display_active:?}; fail-closed display protection)"
                            );
                        }
                    }
                    ok!(
                        "[fp8-miner][gpu={dev_idx} pci={pci}] loaded full-die B200-verified V/f profile [{slot_name}] (pl={:?}W, core={:?} MHz, offset={:?} MHz, mem={:?} MHz, cal_temp={:?} C)",
                        ov.power_limit_w,
                        ov.core_clock_mhz,
                        ov.core_offset_mhz,
                        ov.mem_clock_mhz,
                        ov.calibrated_temp_c
                    );
                }
                Ok(None) => {
                    warn!(
                        "[fp8-miner][gpu={dev_idx} pci={pci}] autotune is on, but no saved V/f profile was found for this GPU; your configured tune is used (run `fp8-miner autotune --save-vf-profile` to create one)"
                    );
                }
                Err(e) => {
                    warn!(
                        "[fp8-miner][gpu={dev_idx} pci={pci}] warning: failed loading V/f profile: {e:#}"
                    );
                }
            }
        }
    }

    // D12: read each GPU's external (LACT) V/f state once, read-only, before any NVML write
    // (also when nothing is configured: autotune's runtime controllers need it).
    let override_external_vf = args.override_external_vf
        || toml_miner
            .and_then(|m| m.override_external_vf)
            .unwrap_or(false);
    for (dev_idx, pci, _) in &selected_devices {
        let ext = crate::lact::detect_external_vf(pci);
        if ext.blocks_core_offset_writes() || ext.mem_offset_active {
            info!(
                "[fp8-miner][gpu={dev_idx} pci={pci}] external V/f: {}{}",
                ext.describe(),
                if override_external_vf {
                    "; --override-external-vf: NVML offsets may replace it"
                } else if autotune_enabled {
                    "; autotune will not write NVML core offsets on this GPU (D12)"
                } else {
                    ""
                }
            );
        }
        let ov = per_gpu_overrides.entry(*dev_idx).or_default();
        ov.external_vf = ext;
        ov.override_external_vf = override_external_vf;
    }
    let _ = restore_journal::replay_stale(None);

    // Opt-in `--power-save` (`[miner].power_save = true`): choose the P3 memory clock per GPU.
    // The watchdog applies it only while the display is off (fail-closed) and releases it on
    // exit; a memory lock the user (or a saved autotune preset) set for a GPU is left alone.
    let power_save_enabled =
        args.power_save || toml_miner.and_then(|m| m.power_save).unwrap_or(false);
    // Hooks come only from the local TOML (validated as a pair when it was loaded).
    let power_save_hooks = match toml_miner {
        Some(m) => m.power_save_hooks()?,
        None => None,
    };
    if let Some(hooks) = &power_save_hooks {
        if !power_save_enabled {
            info!(
                "[fp8-miner] power-save: power_save_on_cmd / power_save_off_cmd are set but power-save is off; the hooks are not used"
            );
        } else {
            info!(
                "[fp8-miner] power-save: using command hooks (no direct NVML memory locks): on={:?} off={:?}",
                hooks.on_cmd, hooks.off_cmd
            );
            if let Some(path) = &unified_config_path {
                warn_if_config_writable_by_others(path);
            }
            // Single writer: with LACT hooks, lactd must be the only one switching profiles.
            let hooks_run_lact = crate::lact::hook_runs_lact(&hooks.on_cmd)
                || crate::lact::hook_runs_lact(&hooks.off_cmd);
            if hooks_run_lact
                && per_gpu_overrides
                    .values()
                    .any(|ov| ov.external_vf.auto_switch)
            {
                warn!(
                    "[fp8-miner] power-save: WARNING: LACT auto_switch_profiles is on; lactd can switch profiles behind the power_save hooks (two writers). Turn auto-switch off for mining."
                );
            }
        }
    }
    let sku_config_path = if let Some(p) = legacy_sku_path {
        Some(p)
    } else if let Some(raw_sku) = toml_miner.and_then(|m| m.sku_config.as_deref()) {
        Some(match unified_config_path.as_deref() {
            Some(cfg_p) => resolve_relative_sku_path(cfg_p, raw_sku),
            None => raw_sku.to_path_buf(),
        })
    } else {
        None
    };

    if power_save_enabled {
        let nvml_live = NvmlSession::shared();
        for (dev_idx, pci, _display_active) in &selected_devices {
            let ov = per_gpu_overrides.entry(*dev_idx).or_default();
            if let Some(user_mhz) = ov.mem_clock_mhz {
                info!(
                    "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: memory clock is set to {user_mhz} MHz by your configuration; left as configured"
                );
                continue;
            }
            let clocks = nvml_live.as_ref().and_then(|s| {
                s.device_by_pci_bus_id(pci)
                    .ok()
                    .and_then(|h| s.supported_memory_clocks(&h))
            });
            match clocks
                .as_deref()
                .and_then(|c| crate::config::plan_power_save_mem_lock(None, c))
            {
                Some(p3_mhz) => {
                    ov.power_save_mem_mhz = Some(p3_mhz);
                    // Q5 gate (direct NVML route only): P3 pays at ~1,717 MHz, not at
                    // 1,942 MHz or uncapped. Gates only the miner's own automatic P3 switch;
                    // the user's configured clocks are untouched either way.
                    // The saved knee is also the read-back SM-clock guard's ceiling (both
                    // routes; the hook route only warns above it).
                    let knee = saved_xbar_knee_sm_clock_mhz(nvml_live.as_ref(), pci);
                    ov.power_save_xbar_knee_mhz = knee;
                    // M3: with a core clock (held as a full lock while P3 is held) on an
                    // L2-resident shape P3 costs nothing, at any preset. An unknown shape
                    // counts as streaming (fail closed).
                    let l2_resident = get_device_info(*dev_idx)
                        .ok()
                        .and_then(|info| {
                            crate::worker::mine_launch_shape(
                                &info,
                                sku_config_path.as_ref(),
                                preset_defaults.efficiency_geometry,
                            )
                            .ok()
                            .map(|(_, (m, n, k, _))| {
                                crate::worker::shape_is_l2_resident(m, n, k, info.l2_cache_bytes)
                            })
                        })
                        .unwrap_or(false);
                    let full_lock_l2_resident = l2_resident && ov.core_clock_mhz.is_some();
                    ov.power_save_full_lock_mhz =
                        ov.core_clock_mhz.filter(|_| full_lock_l2_resident);
                    // Single writer (LACT #1128) + R5b-06 (OQ-032): refuse direct NVML memory
                    // switches on top of a LACT memory offset, an unreadable LACT state, or a LACT
                    // per-point V/f curve exceeding +420 MHz (NVML reads 0 under a LACT curve and
                    // cannot lower it before -lmc/-rmc); use LACT hooks instead.
                    let lact_mem_refusal = (power_save_hooks.is_none())
                        .then(|| {
                            crate::lact::check_direct_power_save_mem_switch(
                                &ov.external_vf,
                                ov.override_external_vf,
                            )
                            .err()
                        })
                        .flatten();
                    if let Some(reason) = lact_mem_refusal {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: refused, {reason}; memory clock left unlocked"
                        );
                        ov.power_save_refused = Some(reason);
                    } else if let Err(reason) = crate::power_save::direct_power_save_arm_decision(
                        power_save_hooks.is_some(),
                        preset_defaults.effective_preset == MinerPreset::Efficiency,
                        knee,
                        ov.core_clock_mhz,
                        full_lock_l2_resident,
                    ) {
                        warn!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: refused, {reason}; memory clock left unlocked"
                        );
                        ov.power_save_refused = Some(reason);
                    } else if power_save_hooks.is_some() {
                        info!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: on, power_save_on_cmd after the display is off for 8 s (P3 target {p3_mhz} MHz, checked by read-back)"
                        );
                    } else {
                        info!(
                            "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: on, memory clock {p3_mhz} MHz (P3) after the display is off for 8 s; released and refused if the read-back SM clock is above {} MHz",
                            crate::power_save::power_save_p3_sm_ceiling_mhz(
                                knee,
                                ov.power_save_full_lock_mhz
                            )
                        );
                    }
                }
                None => warn!(
                    "[fp8-miner][gpu={dev_idx} pci={pci}] power-save: not available for this GPU ({}); memory clock left unlocked",
                    if clocks.is_some() {
                        "the driver lists no P3 memory clock"
                    } else {
                        "NVML cannot list its memory clocks"
                    }
                ),
            }
        }
    }

    // No refusal of user-set offsets or memory locks here: without autotune they are applied as
    // configured (`ClockRestore::apply` logs one info line for settings outside autotune's
    // scope); with autotune, `config::plan_mine_tune` caps / skips them at apply time.

    // Merge endpoints (CLI `-o/--pool` replaces TOML `[[pools]]`).
    let cli_endpoints: Vec<String> = args
        .pool
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let active_toml_pools: Vec<&crate::config::PoolEntryConfig> = toml_pools
        .iter()
        .filter(|p| !p.url.trim().is_empty())
        .collect();
    let using_toml_pools = cli_endpoints.is_empty();
    let endpoints: Vec<String> = if !using_toml_pools {
        cli_endpoints
    } else {
        active_toml_pools
            .iter()
            .map(|p| p.url.trim().to_string())
            .collect()
    };

    // Determine source kind: CLI `--source` > TOML `[miner].source` > auto-detect from endpoints > Sim.
    let resolved_source = match args.source {
        Some(s) => s,
        None => match toml_miner.and_then(|m| m.source.as_deref()) {
            Some(s) => SourceArg::parse_str(s)?,
            None if !endpoints.is_empty() => match detect_endpoint_kind(&endpoints)? {
                DetectedEndpointKind::Gateway => SourceArg::Gateway,
                DetectedEndpointKind::Stratum => SourceArg::Stratum,
            },
            None => SourceArg::Sim,
        },
    };

    let first_pool = active_toml_pools.first().copied();
    let stratum_stall_secs = args
        .stratum_stall_secs
        .or_else(|| toml_miner.and_then(|m| m.stratum_stall_secs))
        .unwrap_or(DEFAULT_STRATUM_STALL_SECS);
    let sim_nbits = args
        .sim_nbits
        .or_else(|| toml_miner.and_then(|m| m.sim_nbits))
        .unwrap_or(0x0300_0001);

    let source_kind = match resolved_source {
        SourceArg::Sim => worker::MineSourceKind::Sim { sim_nbits },
        SourceArg::Gateway => {
            let Some(ep) = endpoints.into_iter().next() else {
                bail!("-o/--pool (or [[pools]] in fp8-miner.toml) is required for gateway source");
            };
            worker::MineSourceKind::Gateway { endpoint: ep }
        }
        SourceArg::Stratum => {
            ensure!(
                !endpoints.is_empty(),
                "-o/--pool (or [[pools]] in fp8-miner.toml) is required for Stratum mining"
            );
            let cli_wallet_set = args.wallet.as_deref().is_some_and(|s| !s.trim().is_empty());
            let fallback_pool_wallet = first_pool
                .and_then(|p| p.wallet.as_deref())
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    active_toml_pools
                        .iter()
                        .find_map(|p| p.wallet.as_deref().filter(|s| !s.trim().is_empty()))
                });
            let raw_wallet = args
                .wallet
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| fallback_pool_wallet.map(ToString::to_string))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "-u/--wallet (or [[pools]].wallet in fp8-miner.toml) is required for Stratum mining"
                    )
                })?;
            let explicit_worker = args
                .worker
                .clone()
                .or_else(|| first_pool.and_then(|p| p.worker.clone()));
            let (wallet, worker) =
                parse_wallet_and_worker(&raw_wallet, explicit_worker.as_deref())?;

            // Keep top-level defaults free of pool-0-specific secrets/TLS flags when using
            // multi-pool TOML configs so pool 0's pin, password, or tls_insecure never leaks
            // onto failover pools (M6).
            let password = args.pass.clone().unwrap_or_else(|| "x".to_string());
            let proof_encoding = args
                .proof_encoding
                .map(Into::into)
                .unwrap_or(ProofEncoding::Auto);
            let tls_spki_pin = args.tls_spki_pin.clone();
            let tls_insecure = args.tls_insecure;

            let endpoint_overrides = if using_toml_pools {
                let mut overrides = Vec::with_capacity(active_toml_pools.len());
                for p in &active_toml_pools {
                    let (ep_wallet, ep_worker) = if !cli_wallet_set
                        && (p.wallet.as_deref().is_some_and(|s| !s.trim().is_empty())
                            || p.worker.as_deref().is_some_and(|s| !s.trim().is_empty()))
                    {
                        let rw = p
                            .wallet
                            .as_deref()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(&wallet);
                        let ew = args.worker.as_deref().or(p.worker.as_deref());
                        let (pw, pwk) = parse_wallet_and_worker(rw, ew)?;
                        (Some(pw), Some(pwk))
                    } else {
                        (None, None)
                    };
                    let ep_password = if args.pass.is_some() {
                        None
                    } else {
                        p.pass.clone()
                    };
                    let ep_encoding = if args.proof_encoding.is_some() {
                        None
                    } else {
                        match p.proof_encoding.as_deref() {
                            Some(s) => Some(parse_proof_encoding_str(s)?),
                            None => None,
                        }
                    };
                    let ep_pin = if args.tls_spki_pin.is_some() {
                        None
                    } else {
                        p.tls_spki_pin.clone()
                    };
                    overrides.push(StratumEndpointSettings {
                        wallet: ep_wallet,
                        worker: ep_worker,
                        password: ep_password,
                        proof_encoding: ep_encoding,
                        tls_spki_pin: ep_pin,
                        tls_insecure: Some(args.tls_insecure || p.tls_insecure),
                    });
                }
                overrides
            } else {
                Vec::new()
            };

            worker::MineSourceKind::Stratum {
                endpoints,
                endpoint_overrides,
                wallet,
                worker,
                password,
                proof_encoding,
                tls_spki_pin,
                tls_insecure,
                stratum_stall_secs,
            }
        }
    };

    // Resolve tile override, SKU config path, auto-yield, metrics, and dev-fee.
    let tile_override = match args.tile {
        Some(t) => Some(t),
        None => match toml_miner.and_then(|m| m.tile.as_deref()) {
            Some(s) => Some(parse_tile_arg(s).map_err(|e| anyhow::anyhow!(e))?),
            None => None,
        },
    };

    let auto_yield = match args.auto_yield {
        Some(a) => a.into(),
        None => match toml_miner.and_then(|m| m.auto_yield.as_deref()) {
            Some(s) => parse_auto_yield_str(s)?,
            None => preset_defaults.auto_yield,
        },
    };

    let (dev_fee_pct, unsafe_dev_fee_override) = resolve_mine_dev_fee_policy(
        args.dev_fee,
        args.no_dev_fee,
        args.unsafe_dev_fee_override,
        unified.as_ref().map(|u| u.fee.percent),
    )?;

    let batch_rounds = args
        .batch_rounds
        .or_else(|| toml_miner.and_then(|m| m.batch_rounds))
        .unwrap_or(32);
    ensure!(batch_rounds > 0, "--batch-rounds must be > 0");

    let yield_share = args
        .yield_share
        .or_else(|| toml_miner.and_then(|m| m.yield_share))
        .unwrap_or(10);
    ensure!(
        (1..=100).contains(&yield_share),
        "--yield-share must be in 1..=100 (got {yield_share})"
    );

    let poll_interval_ms = args
        .poll_interval_ms
        .or_else(|| toml_miner.and_then(|m| m.poll_interval_ms))
        .unwrap_or(500);
    ensure!(poll_interval_ms > 0, "--poll-interval-ms must be > 0");

    let stale_heartbeat_secs = args
        .stale_heartbeat_secs
        .or_else(|| toml_miner.and_then(|m| m.stale_heartbeat_secs))
        .unwrap_or(30);
    ensure!(
        stale_heartbeat_secs > 0,
        "--stale-heartbeat-secs must be > 0"
    );

    let metrics_bind = args
        .metrics_bind
        .or_else(|| unified.as_ref().and_then(|u| u.metrics.bind.clone()));

    let gpu_fault_policy = match args.gpu_fault_policy {
        Some(p) => GpuFaultPolicy::from(p),
        None => match toml_miner.and_then(|m| m.gpu_fault_policy.as_deref()) {
            Some(s) => GpuFaultPolicy::parse_str(s)?,
            None => {
                if selected_devices.len() > 1 {
                    GpuFaultPolicy::Isolate
                } else {
                    GpuFaultPolicy::ExitFatal
                }
            }
        },
    };
    let default_min_healthy = selected_devices.len().div_ceil(2).max(1);
    let min_healthy_gpus = args
        .min_healthy_gpus
        .or_else(|| toml_miner.and_then(|m| m.min_healthy_gpus))
        .unwrap_or(default_min_healthy);
    ensure!(
        (1..=selected_devices.len()).contains(&min_healthy_gpus),
        "--min-healthy-gpus must be within 1..={} (got {min_healthy_gpus})",
        selected_devices.len()
    );

    Ok(worker::MineConfig {
        source: source_kind,
        config_path: sku_config_path,
        devices: effective_devices_opt,
        tile_override,
        batch_rounds,
        max_rounds: args
            .max_rounds
            .or_else(|| toml_miner.and_then(|m| m.max_rounds)),
        poll_interval_ms,
        metrics_bind,
        max_temp_c: default_max_temp_c,
        stale_heartbeat_secs,
        blocks_per_sm: args
            .blocks_per_sm
            .or_else(|| toml_miner.and_then(|m| m.blocks_per_sm)),
        yield_ms: default_yield_ms,
        yield_on_load: args.yield_on_load
            || toml_miner.and_then(|m| m.yield_on_load).unwrap_or(false),
        gpu_share: default_gpu_share,
        ramp_secs: args
            .ramp_secs
            .or_else(|| toml_miner.and_then(|m| m.ramp_secs))
            .unwrap_or(3),
        log_interval_secs: args
            .log_interval_secs
            .or_else(|| toml_miner.and_then(|m| m.log_interval_secs))
            .unwrap_or(30),
        efficiency_preset: preset_defaults.efficiency_geometry,
        auto_yield,
        yield_share,
        yield_resume_secs: args
            .yield_resume_secs
            .or_else(|| toml_miner.and_then(|m| m.yield_resume_secs))
            .unwrap_or(15),
        vram_reserve_mb: args
            .vram_reserve_mb
            .or_else(|| toml_miner.and_then(|m| m.vram_reserve_mb))
            .unwrap_or(512),
        sdc_canary_mins: args
            .sdc_canary_mins
            .or_else(|| toml_miner.and_then(|m| m.sdc_canary_mins))
            .unwrap_or(10),
        autotune: autotune_enabled,
        vf_backoff_floor: args
            .vf_backoff_floor
            .or_else(|| toml_miner.and_then(|m| m.vf_backoff_floor))
            .unwrap_or(0),
        dev_fee_pct,
        unsafe_dev_fee_override,
        gpu_fault_policy,
        min_healthy_gpus,
        per_gpu_overrides,
        power_save_hooks: if power_save_enabled {
            power_save_hooks
        } else {
            None
        },
        operand_mode,
    })
}

/// The measured `[xbar].knee_sm_clock_mhz` in this GPU's saved `vf_<pci>.toml` (only a valid
/// knee is ever written), for the `--power-save` Q5 gate. `None` without a saved knee, or when
/// the saved profile belongs to a different physical GPU (UUID mismatch) in this PCI slot.
fn saved_xbar_knee_sm_clock_mhz(
    nvml: Option<&std::sync::Arc<NvmlSession>>,
    pci: &str,
) -> Option<u32> {
    let v2 = autotune::VfProfileV2::load_for_pci(pci).ok().flatten()?;
    let live_uuid = nvml.and_then(|s| {
        s.device_by_pci_bus_id(pci)
            .ok()
            .and_then(|h| s.get_uuid(&h))
    });
    if let (Some(saved), Some(live)) = (v2.gpu.gpu_uuid.as_deref(), live_uuid.as_deref())
        && saved != live
    {
        return None;
    }
    v2.xbar.map(|x| x.knee_sm_clock_mhz)
}

/// The hooks run as the miner's user (often root): warn when someone else could edit the
/// config file that holds them.
fn warn_if_config_writable_by_others(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    if let Ok(meta) = std::fs::metadata(path)
        && meta.permissions().mode() & 0o022 != 0
    {
        warn!(
            "[fp8-miner] warning: {} is writable by group or others and holds power-save hook commands; run `chmod go-w` on it",
            path.display()
        );
    }
}

fn probe_detected_devices_with_display() -> Result<Vec<(i32, String, Option<bool>)>> {
    let count = device_count()?;
    ensure!(count > 0, "no CUDA devices detected");
    let nvml = NvmlSession::shared();
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let info = get_device_info(idx)?;
        let pci = normalize_pci_bus_id(&info.pci_bus_id);
        let disp = nvml.as_ref().and_then(|n| {
            n.device_by_pci_bus_id(&pci)
                .ok()
                .and_then(|h| n.poll_device(&h).display_active)
        });
        out.push((idx, pci, disp));
    }
    Ok(out)
}

fn main() -> Result<()> {
    let normalized = normalize_cli_args(std::env::args());
    let cli = Cli::parse_from(normalized);
    ui::init(cli.color);
    match cli.command {
        Commands::Init {
            output,
            non_interactive,
            pool,
            failover_pool,
            wallet,
            worker,
            pass,
            preset,
            dev_fee,
            no_dev_fee,
            test_auth,
            force,
        } => {
            let (effective_fee, _) = resolve_mine_dev_fee_policy(dev_fee, no_dev_fee, false, None)?;
            init::run_init_wizard(init::InitOptions {
                output,
                non_interactive,
                pool,
                failover_pool,
                wallet,
                worker,
                pass,
                preset: preset.map(Into::into),
                dev_fee_pct: effective_fee,
                test_auth,
                force,
            })?;
        }
        Commands::Info { config } => {
            let count = device_count()?;
            println!("Detected CUDA devices: {count}");
            for idx in 0..count {
                let info = get_device_info(idx)?;
                println!(
                    "  [{idx}] {} | pci={} | cc={}.{} | SMs={} | VRAM={:.2} GiB | L2={:.1} MiB | maxOptinSMEM={} B",
                    info.name,
                    info.pci_bus_id,
                    info.cc_major,
                    info.cc_minor,
                    info.sm_count,
                    info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    info.l2_cache_bytes as f64 / (1024.0 * 1024.0),
                    info.max_smem_per_block
                );
            }
            let policy = ProtocolPolicy::default();
            println!(
                "ProtocolPolicy: cert_v={} | K=[{}..{}] | rank={} | device={:?} | default_tile={}x{}",
                policy.cert_version,
                policy.min_k,
                policy.max_k,
                policy.noise_rank,
                policy.device,
                policy.lottery_h,
                policy.lottery_w
            );
            if let Some(cfg_path) = config {
                match load_config_auto(&cfg_path)? {
                    LoadedConfig::LegacySkuPath(p) => {
                        let sku = SkuProfile::from_toml_file(p)?;
                        println!(
                            "SKU {}: SMs={} L2={}MB cap={}MB default={}x{}x{} estDoubleBuf={:.1} MiB",
                            sku.name,
                            sku.sm_count,
                            sku.l2_cache_mb,
                            sku.vram_budget_mb,
                            sku.default_m,
                            sku.default_n,
                            sku.default_k,
                            sku.estimated_double_buffer_bytes() as f64 / (1024.0 * 1024.0)
                        );
                    }
                    LoadedConfig::Unified(u) => {
                        println!(
                            "Unified config {}: preset={} | pools={} | gpus={} | fee={:.2}% | metrics={}",
                            cfg_path.display(),
                            u.miner.preset.as_deref().unwrap_or("auto"),
                            u.pools.len(),
                            u.gpus.len(),
                            u.fee.percent,
                            u.metrics.bind.as_deref().unwrap_or("disabled")
                        );
                    }
                }
            }
        }
        Commands::BenchGemm {
            device,
            warmup,
            iters,
            sweep,
        } => {
            let info = get_device_info(device)?;
            println!(
                "Benchmarking on [{}] {} (sm_{}{}, {} SMs, {:.1} MiB L2)",
                device,
                info.name,
                info.cc_major,
                info.cc_minor,
                info.sm_count,
                info.l2_cache_bytes as f64 / (1024.0 * 1024.0)
            );

            let shapes = [
                (4096, 4096, 4096),
                (8192, 8192, 4096),
                (4096, 4096, 2048),
                (2048, 2048, 8192),
            ];

            if sweep {
                println!(
                    "\n{:<16} | {:>5} {:>6} {:>4} {:>4} | {:>8} {:>9} | {:>10} | {:>7}",
                    "Shape (MxNxK)",
                    "BK",
                    "Stages",
                    "BPS",
                    "Swz",
                    "ms",
                    "TFLOP/s",
                    "cuBLASLt",
                    "%Lt"
                );
                println!("{}", "-".repeat(88));
                for &(m, n, k) in &shapes {
                    let lt_ms = bench_cublaslt(device, m, n, k, false, warmup, iters)?;
                    let lt_tf = tflops(m, n, k, lt_ms);
                    for &(bk, stages) in &[(64, 3), (64, 4), (128, 2), (128, 3)] {
                        for &bps in &[0, 1, 2] {
                            for &swz in &[4, 8, 16] {
                                let cfg = Fp8GemmConfig {
                                    mode: GemmMode::MxF8F6F4 as i32,
                                    swizzle_group: swz,
                                    blocks_per_sm: bps,
                                    block_k: bk,
                                    stages,
                                };
                                let ms = bench_sm120(device, m, n, k, cfg, warmup, iters)?;
                                let tf = tflops(m, n, k, ms);
                                let pct = 100.0 * tf / lt_tf;
                                println!(
                                    "{:<16} | {:>5} {:>6} {:>4} {:>4} | {:>8.3} {:>9.2} | {:>10.2} | {:>6.1}%",
                                    format!("{m}x{n}x{k}"),
                                    bk,
                                    stages,
                                    bps,
                                    swz,
                                    ms,
                                    tf,
                                    lt_tf,
                                    pct
                                );
                            }
                        }
                    }
                }
            } else {
                let best_cfg = Fp8GemmConfig {
                    mode: GemmMode::MxF8F6F4 as i32,
                    swizzle_group: 8,
                    blocks_per_sm: 0,
                    block_k: 64,
                    stages: 3,
                };
                let plain_cfg = Fp8GemmConfig {
                    mode: GemmMode::PlainF8 as i32,
                    ..best_cfg
                };
                println!(
                    "\n{:<16} | {:>11} | {:>11} | {:>12} | {:>12} | {:>8}",
                    "Shape (MxNxK)",
                    "mxf8 (TF/s)",
                    "plain (TF/s)",
                    "cuBLASLt(FA0)",
                    "cuBLASLt(FA1)",
                    "% Lt(FA0)"
                );
                println!("{}", "-".repeat(86));
                for &(m, n, k) in &shapes {
                    let mx_ms = bench_sm120(device, m, n, k, best_cfg, warmup, iters)?;
                    let pl_ms = bench_sm120(device, m, n, k, plain_cfg, warmup, iters)?;
                    let lt0_ms = bench_cublaslt(device, m, n, k, false, warmup, iters)?;
                    let lt1_ms = bench_cublaslt(device, m, n, k, true, warmup, iters)?;
                    let mx_tf = tflops(m, n, k, mx_ms);
                    let pl_tf = tflops(m, n, k, pl_ms);
                    let lt0_tf = tflops(m, n, k, lt0_ms);
                    let lt1_tf = tflops(m, n, k, lt1_ms);
                    println!(
                        "{:<16} | {:>11.2} | {:>11.2} | {:>12.2} | {:>12.2} | {:>7.1}%",
                        format!("{m}x{n}x{k}"),
                        mx_tf,
                        pl_tf,
                        lt0_tf,
                        lt1_tf,
                        100.0 * mx_tf / lt0_tf
                    );
                }
            }
        }
        Commands::BenchPipeline {
            config,
            device,
            rounds,
            m,
            n,
            k,
            swizzle,
            block_k,
            stages,
            blocks_per_sm,
            tile,
            verify_hit,
            json,
            report,
            power_limit,
            core_clock,
            core_clock_lock,
            core_offset,
            mem_clock,
            core_voltage,
            core_voltage_dry_run,
            voff_mode,
            profile,
            print_plan,
            operands,
            allow_eco_uv,
        } => {
            ensure!(rounds > 0, "--rounds must be > 0");
            let sku = SkuProfile::from_toml_file(&config)?;
            let mut eff_power_limit = power_limit.filter(|&w| w > 0);
            let mut eff_core_clock = core_clock.filter(|&c| c > 0);
            let mut eff_core_clock_lock = core_clock_lock;
            let mut eff_core_offset = core_offset;
            let mut eff_mem_clock = mem_clock.filter(|&m| m > 0);
            let mut parsed_cv = match core_voltage {
                Some(mv) => core_voltage::validate_core_voltage_mv(mv)?,
                None => None,
            };
            let mut profile_geom: Option<String> = None;
            if let Some(ref prof_name) = profile {
                let user_ov = crate::config::PerGpuOverride {
                    power_limit_w: eff_power_limit,
                    core_clock_mhz: eff_core_clock,
                    core_clock_lock: eff_core_clock_lock,
                    core_offset_mhz: eff_core_offset,
                    mem_clock_mhz: eff_mem_clock,
                    core_voltage_mv: parsed_cv,
                    ..Default::default()
                };
                let resolved = crate::config::resolve_profile_overrides(&sku, prof_name, &user_ov)?;
                if !json {
                    for note in &resolved.notes {
                        info!("[bench-pipeline] {note}");
                    }
                }
                eff_power_limit = resolved.overrides.power_limit_w;
                eff_core_clock = resolved.overrides.core_clock_mhz;
                eff_core_clock_lock = resolved.overrides.core_clock_lock;
                eff_core_offset = resolved.overrides.core_offset_mhz;
                eff_mem_clock = resolved.overrides.mem_clock_mhz;
                parsed_cv = resolved.overrides.core_voltage_mv;
                profile_geom = resolved.geometry;
            }
            let (base_m, base_n, base_k, base_swz) = if profile_geom.is_some() {
                worker::resolve_profile_shape_for_sku(&sku, profile_geom.as_deref(), eff_mem_clock)
            } else {
                (
                    sku.default_m as i32,
                    sku.default_n as i32,
                    sku.default_k as i32,
                    sku.swizzle_group as i32,
                )
            };
            let eff_m = m.unwrap_or(base_m);
            let eff_n = n.unwrap_or(base_n);
            let eff_k = k.unwrap_or(base_k);
            let (eff_h, eff_w) = tile.unwrap_or((sku.lottery_h as i32, sku.lottery_w as i32));
            let eff_swz = swizzle.unwrap_or(base_swz);
            let bps = blocks_per_sm.unwrap_or(sku.blocks_per_sm as i32);

            let operand_mode = fp8_protocol::OperandMode::from(operands);
            core_voltage::validate_gb202_eco_uv_guard(
                core_voltage::is_gb202_die(&sku.name, Some(sku.sm_count as i32)),
                operand_mode,
                parsed_cv.is_some(),
                allow_eco_uv,
            )?;
            if let Some(mv) = parsed_cv {
                let has_full_lock = eff_core_clock.is_some_and(|c| c > 0) && eff_core_clock_lock;
                core_voltage::validate_write_policy(
                    mv,
                    false,
                    has_full_lock,
                    core_voltage::is_effective_root(),
                    core_voltage_dry_run || print_plan,
                )?;
            }
            if print_plan {
                println!(
                    "bench-pipeline plan (ZERO WRITES): sku={} profile={} shape={}x{}x{} swz={} lock={:?} (full={}) offset={:?} mem={:?} pl={:?} undervolt_mv={:?}",
                    sku.name,
                    profile.as_deref().unwrap_or("none"),
                    eff_m,
                    eff_n,
                    eff_k,
                    eff_swz,
                    eff_core_clock,
                    eff_core_clock_lock,
                    eff_core_offset,
                    eff_mem_clock,
                    eff_power_limit,
                    parsed_cv
                );
                return Ok(());
            }
            let dev_info = get_device_info(device)?;
            let canonical_pci = normalize_pci_bus_id(&dev_info.pci_bus_id);
            if core_voltage_dry_run {
                core_voltage::run_probe_zero_write(&canonical_pci, parsed_cv)?;
                return Ok(());
            }
            if let Some(mv) = parsed_cv {
                core_voltage::precheck_offset_guard_live(
                    &canonical_pci,
                    mv,
                    eff_core_offset.unwrap_or(0),
                    false,
                )?;
            }
            let has_clock_opts = eff_power_limit.is_some()
                || eff_core_clock.is_some()
                || eff_core_offset.is_some()
                || eff_mem_clock.is_some()
                || parsed_cv.is_some();
            if has_clock_opts {
                worker::install_signal_handlers();
            }
            let mut ov_map = std::collections::HashMap::new();
            if has_clock_opts {
                let ov = crate::config::PerGpuOverride {
                    power_limit_w: eff_power_limit,
                    core_clock_mhz: eff_core_clock,
                    core_clock_lock: eff_core_clock_lock,
                    core_offset_mhz: eff_core_offset,
                    mem_clock_mhz: eff_mem_clock,
                    core_voltage_mv: parsed_cv,
                    voff_mode,
                    profile_geometry: profile_geom.clone(),
                    profile_name: profile.clone(),
                    ..Default::default()
                };
                ov_map.insert(device, ov);
            }
            let bench_clock_guard = std::sync::Arc::new(worker::MinerClockGuards::apply_checked(
                &[(device, canonical_pci.clone())],
                &ov_map,
                &std::collections::HashMap::new(),
                false,
                "bench",
            )?);
            if bench_clock_guard.is_core_voltage_applied(device) {
                // Design §3: mandatory post-apply Layer A + 0-ULP selftest before any bench result counts.
                let rep = canary::run_selftest(device)?;
                warn!(
                    "[undervolt][gpu={device} pci={canonical_pci}] post-apply selftest PASS (B200 0-ULP + Layer A {}/{} SMs + Layer B DMR)",
                    rep.layer_a_canary.raw.sms_tested, rep.layer_a_canary.raw.sm_count
                );
            }
            let mut oq043_guard = bench_clock_guard.oq043_guard_for(device);
            if let Some(msg) = oq043_guard.take_startup_inactive_log() {
                eprintln!("{msg}");
            }

            let cfg = Fp8PipelineConfig {
                device_idx: device,
                m: eff_m,
                n: eff_n,
                k: eff_k,
                lottery_h: eff_h,
                lottery_w: eff_w,
                chunk_len: 1024,
                gemm_cfg: Fp8GemmConfig {
                    mode: GemmMode::MxF8F6F4 as i32,
                    swizzle_group: eff_swz,
                    blocks_per_sm: bps,
                    block_k,
                    stages,
                },
                vram_budget_bytes: sku.vram_budget_mb * 1024 * 1024,
            };

            let mut pipe = GpuPipeline::new(cfg)?;
            pipe.set_operand_mode(operand_mode, 0xB13E_C000u64 ^ (device as u64))?;
            if operand_mode.is_eco() && !json {
                println!("operands: {} (opt-in)", pipe.operand_mode());
            }
            let _sig_abort_guard = has_clock_opts.then(|| {
                let handles =
                    std::sync::Arc::new(std::sync::Mutex::new(vec![Some(pipe.abort_handle())]));
                worker::SignalAbortHandlesGuard::register(handles)
            });
            let vram_mib = pipe.vram_bytes() as f64 / (1024.0 * 1024.0);
            if !json {
                println!(
                    "Pipeline [{}] | {}x{}x{} | tile {}x{} | bk={} st={} swz={} bps={} | static VRAM: {:.2} MiB / {} MiB (0 B C-matrix VRAM)",
                    sku.name,
                    eff_m,
                    eff_n,
                    eff_k,
                    eff_h,
                    eff_w,
                    block_k,
                    stages,
                    eff_swz,
                    bps,
                    vram_mib,
                    sku.vram_budget_mb
                );
            }

            let parent = BlockHeader {
                incomplete: IncompleteBlockHeader {
                    version: 4,
                    prev_block: [0x11u8; 32],
                    merkle_root: [0x22u8; 32],
                    timestamp: 1_770_000_000,
                    nbits: 0x0300_0001,
                },
                proof_commitment: [0x33u8; 32],
            };
            let proposed = IncompleteBlockHeader {
                version: 4,
                prev_block: parent.block_hash(),
                merkle_root: [0x44u8; 32],
                timestamp: 1_770_000_194,
                nbits: 0x0300_0001,
            };

            pipe.clear_hits()?;
            pipe.update_job_from_headers(
                1,
                &proposed,
                &parent,
                0x5090_120A_0001,
                0x0300_0001,
                true,
            )?;
            // Warm up both double-buffered burst graphs before starting the steady-state timer.
            let warmup_rounds = if rounds >= 64 { 128 } else { rounds.max(2) };
            pipe.run_rounds(0, warmup_rounds, false)?;
            pipe.clear_hits()?;
            // Batch 9 Step 2: on low-floor dies (GB206), complete the 15 s warm-up + 5 s loaded
            // sampling + deferred voltage apply + selftest BEFORE the timed steady-state window.
            worker::run_deferred_core_voltage_for_pipeline(
                device,
                &canonical_pci,
                &mut pipe,
                &bench_clock_guard,
                || has_clock_opts && worker::global_stop_requested(),
            )?;
            if has_clock_opts && worker::global_stop_requested() {
                return Ok(());
            }

            // R2 W0 0e: sample power on a 200 ms thread inside the timed loop only.
            // OQ-043: when armed, reuse the exact same 5 Hz SM clock samples (zero extra NVML reads).
            let sampler = NvmlSession::shared().and_then(|s| {
                let h = s.device_by_pci_bus_id(&canonical_pci).ok()?;
                let sm_hook: Option<bench_power::SmClockHook> = if oq043_guard.is_armed() {
                    let s_cb = std::sync::Arc::clone(&s);
                    let h_cb = s.device_by_pci_bus_id(&canonical_pci).ok()?;
                    let guard_cb = std::sync::Arc::clone(&bench_clock_guard);
                    let pci_cb = canonical_pci.clone();
                    let mut oq_cb = oq043_guard;
                    Some(Box::new(move |now: Instant, sm_clk: Option<u32>| {
                        if let Some(action) = oq_cb.observe_sm_clock(now, true, sm_clk) {
                            match action {
                                oq043_guard::Oq043Action::TightenLock { new_lock_mhz, .. } => {
                                    match s_cb.set_gpu_locked_clocks(
                                        &h_cb,
                                        new_lock_mhz,
                                        new_lock_mhz,
                                    ) {
                                        Ok(()) => {
                                            oq_cb.confirm_tightened(new_lock_mhz);
                                            guard_cb.update_tightened_lock(device, new_lock_mhz);
                                            eprintln!("{}", action.format_log_line());
                                        }
                                        Err(rc) => {
                                            warn!(
                                                "[OQ-043][gpu={device} pci={pci_cb}] warning: failed to tighten full SM lock to {new_lock_mhz} MHz (NVML rc={rc})"
                                            );
                                        }
                                    }
                                }
                                oq043_guard::Oq043Action::LogInactiveOnce(_) => {
                                    eprintln!("{}", action.format_log_line());
                                }
                            }
                        }
                    }))
                } else {
                    None
                };
                Some(bench_power::PowerSampler::start_with_sm_hook(s, h, sm_hook))
            });
            let t0 = Instant::now();
            let executed = pipe.run_rounds(100, rounds, false);
            let elapsed_s = t0.elapsed().as_secs_f64();
            let power_window = sampler.map(|s| s.finish()).unwrap_or_default();
            let executed = executed?;
            let interrupted = has_clock_opts && worker::global_stop_requested();
            // R3/R4 S1 D5: FP8_DIAG_TS=1 builds dump the last launch's K-loop trace.
            if let Ok(path) = std::env::var("FP8_DIAG_TS_OUT")
                && !path.trim().is_empty()
            {
                fp8_cuda_sys::diag_ts_dump_csv(device, path.trim())?;
                warn!(
                    "[diag] D5 trace of the last launch written to {}",
                    path.trim()
                );
            }

            let ops_per_round = 2.0 * (eff_m as f64) * (eff_n as f64) * (eff_k as f64);
            let total_tflops = (ops_per_round * executed as f64) / elapsed_s / 1e12;
            let pearl_ths = total_tflops * 0.5;
            let tiles_per_round =
                (eff_m as usize / eff_h as usize) * (eff_n as usize / eff_w as usize);
            let tiles_per_sec = (tiles_per_round as f64 * executed as f64) / elapsed_s;
            let ms_per_round = (elapsed_s * 1000.0) / (executed as f64);
            let power_w = power_window.avg_power_w;
            let tflops_per_watt = power_w.and_then(|w| (w > 0.0).then_some(total_tflops / w));
            let pj_per_mac =
                power_w.and_then(|w| power_metrics::compute_pj_per_mac(w, total_tflops));
            let peak_pct_at_clk = power_window.avg_sm_clock_mhz.and_then(|c| {
                power_metrics::compute_fp8_peak_pct_at_clk(dev_info.sm_count, c, total_tflops)
            });
            let median_sm_clock_mhz = power_window.median_sm_clock_mhz;
            let tensor_peak_tmacs = median_sm_clock_mhz
                .and_then(|c| power_metrics::compute_fp8_tensor_peak_tmacs(dev_info.sm_count, c));
            let kernel_ms = pipe.last_kernel_ms();
            let kernel_tmacs = (kernel_ms > 0.0 && executed > 0)
                .then(|| (0.5 * ops_per_round * executed as f64) / (kernel_ms * 1e-3) / 1e12);
            let kernel_peak_pct = match (median_sm_clock_mhz, kernel_tmacs) {
                (Some(c), Some(k)) => {
                    power_metrics::compute_fp8_peak_pct_tmacs(dev_info.sm_count, c, k)
                }
                _ => None,
            };
            let wall_peak_pct = median_sm_clock_mhz.and_then(|c| {
                power_metrics::compute_fp8_peak_pct_tmacs(dev_info.sm_count, c, pearl_ths)
            });

            if json {
                let obj = serde_json::json!({
                    "sku": sku.name,
                    "sm_count": dev_info.sm_count,
                    "m": eff_m,
                    "n": eff_n,
                    "k": eff_k,
                    "block_k": block_k,
                    "stages": stages,
                    "swizzle": eff_swz,
                    "blocks_per_sm": bps,
                    "static_vram_mib": vram_mib,
                    "rounds": executed,
                    "elapsed_ms": elapsed_s * 1000.0,
                    "kernel_ms": kernel_ms,
                    "ms_per_round": ms_per_round,
                    "effective_tflops": total_tflops,
                    "pearl_ths": pearl_ths,
                    "kernel_tmacs": kernel_tmacs,
                    "median_sm_clock_mhz": median_sm_clock_mhz,
                    "tensor_peak_tmacs": tensor_peak_tmacs,
                    "kernel_peak_pct": kernel_peak_pct,
                    "wall_peak_pct": wall_peak_pct,
                    "tiles_per_sec": tiles_per_sec,
                    "tiles_per_round": tiles_per_round,
                    "power_w": power_w,
                    "tflops_per_watt": tflops_per_watt,
                    "pj_per_mac": pj_per_mac,
                    "peak_pct_at_clk": peak_pct_at_clk,
                    "power_window": power_window,
                    "ksub1_bstat_forced": fp8_cuda_sys::KSUB1_BSTAT_FORCED,
                    "forced_macros": fp8_cuda_sys::FORCED_MACROS,
                });
                println!("{}", serde_json::to_string(&obj)?);
            } else {
                if let Some(bstat) = fp8_cuda_sys::KSUB1_BSTAT_FORCED {
                    println!(
                        "Build variant: FP8_KSUB1_BSTAT={} (frag256x128_v2 k_sub = 1 order forced, A/B build)",
                        u8::from(bstat)
                    );
                }
                if !fp8_cuda_sys::FORCED_MACROS.is_empty() {
                    println!(
                        "Build variant: {} (forced kernel macros; diagnostic: {})",
                        fp8_cuda_sys::FORCED_MACROS,
                        if fp8_cuda_sys::DIAG_MACROS.is_empty() {
                            "none"
                        } else {
                            fp8_cuda_sys::DIAG_MACROS
                        }
                    );
                }
                println!(
                    "Steady-state: {} rounds in {:.2} ms ({:.3} ms/round) | {:.2} effective TFLOP/s ({:.2} Pearl TH/s) | {:.1} tiles/s ({} tiles/round) | 0 B steady-state H2D/D2H",
                    executed,
                    elapsed_s * 1000.0,
                    ms_per_round,
                    total_tflops,
                    pearl_ths,
                    tiles_per_sec,
                    tiles_per_round
                );
                match (power_w, tflops_per_watt) {
                    (Some(w), Some(e)) => println!(
                        "Power (timed window, {} samples): avg {w:.1} W, max {:.1} W | {e:.4} TF/W | {} | {} peak @ {:.0} MHz | throttle OR {} (SwPowerCap {:.0} %, HW slowdown {:.0} %)",
                        power_window.samples,
                        power_window.max_power_w.unwrap_or(w),
                        pj_per_mac
                            .map(|v| format!("{v:.3} pJ/MAC"))
                            .unwrap_or_else(|| "N/A".into()),
                        peak_pct_at_clk
                            .map(|v| format!("{v:.2} %"))
                            .unwrap_or_else(|| "N/A".into()),
                        power_window.avg_sm_clock_mhz.unwrap_or(0.0),
                        power_window
                            .throttle_mask_or
                            .map(|m| format!("0x{m:x}"))
                            .unwrap_or_else(|| "N/A".into()),
                        power_window.sw_pwr_pct.unwrap_or(0.0),
                        power_window.hw_slow_pct.unwrap_or(0.0),
                    ),
                    _ => println!(
                        "Power: N/A ({} samples < {} in the timed window after the 1.0 s skip)",
                        power_window.samples,
                        bench_power::MIN_SAMPLES
                    ),
                }
                if power_window.avg_power_w.is_some() {
                    println!(
                        "Power cross-checks: {}",
                        power_cross_check_line(&power_window)
                    );
                }
                if let (Some(med_sm), Some(peak_tmacs)) = (median_sm_clock_mhz, tensor_peak_tmacs) {
                    let kernel_str = match (kernel_tmacs, kernel_peak_pct) {
                        (Some(k), Some(p)) => format!("{k:.2} TMAC/s ({p:.2}% peak)"),
                        _ => "N/A".into(),
                    };
                    let wall_str = wall_peak_pct
                        .map(|p| format!("{pearl_ths:.2} TH/s ({p:.2}% peak)"))
                        .unwrap_or_else(|| format!("{pearl_ths:.2} TH/s"));
                    println!(
                        "Tensor peak ({} SMs x 1024 MAC/clk @ {:.0} MHz med = {:.2} TMAC/s): kernel {} | full-wall {}",
                        dev_info.sm_count, med_sm, peak_tmacs, kernel_str, wall_str
                    );
                }
            }

            // R2 W0 0e: write the report before --verify-hit, so a failing verify still leaves it
            // and no verify-phase NVML reading leaks into it; rewrite it once verify passes.
            let mut payload = BenchPipelineReportPayload {
                miner_version: env!("CARGO_PKG_VERSION").to_string(),
                timestamp_unix_s: telemetry::unix_now_s(),
                gpu_name: dev_info.name.clone(),
                pci_bus_id: canonical_pci.clone(),
                cc: format!("{}{}", dev_info.cc_major, dev_info.cc_minor),
                sm_count: dev_info.sm_count,
                l2_cache_mib: dev_info.l2_cache_bytes as f64 / (1024.0 * 1024.0),
                total_vram_gib: dev_info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                sku: sku.name.clone(),
                m: eff_m,
                n: eff_n,
                k: eff_k,
                tile: format!("{eff_h}x{eff_w}"),
                block_k,
                stages,
                swizzle: eff_swz,
                blocks_per_sm: bps,
                static_vram_mib: vram_mib,
                rounds: executed,
                elapsed_ms: elapsed_s * 1000.0,
                ms_per_round,
                effective_tflops: total_tflops,
                pearl_ths,
                tiles_per_sec,
                tiles_per_round,
                power_w,
                tflops_per_watt,
                temp_c: power_window.avg_temp_c,
                sm_clock_mhz: power_window.avg_sm_clock_mhz.map(|c| c.round() as u32),
                mem_clock_mhz: power_window.mem_clock_mhz,
                verified_hit: false,
                verify_hit_requested: verify_hit,
                power_window: power_window.clone(),
                pj_per_mac,
                peak_pct_at_clk,
                median_sm_clock_mhz,
                tensor_peak_tmacs,
                kernel_tmacs,
                kernel_peak_pct,
                wall_peak_pct,
            };
            if let Some(report_path) = report.as_deref() {
                write_bench_pipeline_report(report_path, &payload, json)?;
            }

            let mut verified_hit_ok = false;
            if verify_hit && !interrupted {
                let verify_nbits = 0x1e00_0200;
                let mut proposed_verify = proposed;
                proposed_verify.nbits = verify_nbits;
                pipe.clear_hits()?;
                pipe.update_job_from_headers(
                    2,
                    &proposed_verify,
                    &parent,
                    0x5090_120A_0001,
                    verify_nbits,
                    false,
                )?;
                pipe.run_rounds(1000, 16, true)?;
                let (hits, _ovf) = pipe.poll_hits(64)?;
                ensure!(
                    !hits.is_empty(),
                    "verify-hit found no winning tile in 16 rounds"
                );
                let hit = hits[0];
                let openings = pipe.extract_opening_for_hit(&hit)?;
                let payload_kib = (openings.a_values.payload_bytes()
                    + openings.a_scales.payload_bytes()
                    + openings.b_values.payload_bytes()
                    + openings.b_scales.payload_bytes()) as f64
                    / 1024.0;
                let hash_id = HashId::from_chunk_len(cfg.chunk_len as usize)
                    .ok_or_else(|| anyhow::anyhow!("unsupported chunk_len {}", cfg.chunk_len))?;
                let proof = build_dense_plain_proof_v4(
                    parent,
                    vec![],
                    eff_m as u32,
                    eff_n as u32,
                    eff_k as u32,
                    eff_h as u32,
                    eff_w as u32,
                    hash_id,
                    openings.a_values,
                    openings.a_scales,
                    openings.b_values,
                    openings.b_scales,
                );
                verify_plain_proof_v4(&proposed_verify, &proof, Some(verify_nbits))?;
                verified_hit_ok = true;
                println!(
                    "Verify hit: VERIFIED OK via zk-pow v4 | nonce={} tile=({},{}) | extracted={:.2} KiB",
                    hit.round_nonce, hit.tile_a, hit.tile_b, payload_kib
                );
            }

            if verified_hit_ok && let Some(report_path) = report.as_deref() {
                payload.verified_hit = true;
                write_bench_pipeline_report(report_path, &payload, json)?;
            }
            // OQ-043: zero core offset before tearing down the pipeline and releasing locks.
            bench_clock_guard.zero_offset_before_drain(device);
            drop(pipe);
            drop(bench_clock_guard);
            if interrupted {
                std::process::exit(130);
            }
        }
        Commands::Bench {
            device,
            config,
            efficiency,
            m,
            n,
            k,
            swizzle,
            block_k,
            stages,
            blocks_per_sm,
            tile,
            interval,
            duration,
            no_verify,
            ref_ths,
            ref_watts,
            json,
            power_limit,
            core_clock,
            core_clock_lock,
            core_offset,
            mem_clock,
            core_voltage,
            core_voltage_dry_run,
            voff_mode,
            operands,
            allow_eco_uv,
        } => {
            live_bench::run_live_bench(live_bench::LiveBenchConfig {
                device,
                config,
                efficiency,
                m,
                n,
                k,
                swizzle,
                block_k,
                stages,
                blocks_per_sm,
                tile,
                interval_secs: interval,
                duration_secs: duration,
                verify_startup: !no_verify,
                ref_ths,
                ref_watts,
                json,
                power_limit_w: power_limit,
                core_clock_mhz: core_clock,
                core_clock_lock,
                core_offset_mhz: core_offset,
                mem_clock_mhz: mem_clock,
                core_voltage_mv: core_voltage,
                core_voltage_dry_run,
                voff_mode,
                operand_mode: fp8_protocol::OperandMode::from(operands),
                allow_eco_uv,
            })?;
        }
        Commands::Mine(args) => {
            resolve_mine_dev_fee_policy(
                args.dev_fee,
                args.no_dev_fee,
                args.unsafe_dev_fee_override,
                None,
            )?;
            let dry_run = args.core_voltage_dry_run;
            let print_plan = args.print_plan;
            let is_legacy_sku_arg = match args.config.as_ref() {
                Some(p) => matches!(load_config_auto(p)?, LoadedConfig::LegacySkuPath(_)),
                None => false,
            };
            let detected = if print_plan && is_legacy_sku_arg {
                // Zero-GPU offline plan preview for any SKU TOML (works with CUDA_VISIBLE_DEVICES="").
                vec![(0, "00000000:00:00.0".to_string(), None)]
            } else {
                probe_detected_devices_with_display()?
            };
            let mine_cfg = build_mine_config(args, &detected)?;
            if print_plan {
                let dev_ids: Vec<i32> = mine_cfg
                    .devices
                    .clone()
                    .unwrap_or_else(|| detected.iter().map(|(id, _, _)| *id).collect());
                for dev_idx in dev_ids {
                    let pci = detected
                        .iter()
                        .find(|(id, _, _)| *id == dev_idx)
                        .map_or("unknown", |(_, p, _)| p.as_str());
                    let ov = mine_cfg
                        .per_gpu_overrides
                        .get(&dev_idx)
                        .cloned()
                        .unwrap_or_default();
                    let sku = if let Some(ref p) = mine_cfg.config_path {
                        SkuProfile::from_toml_file(p)?
                    } else {
                        let info = get_device_info(dev_idx)?;
                        worker::resolve_sku_for_device(&info, None)?
                    };
                    let (m, n, k, swz) = worker::resolve_profile_shape_for_sku(
                        &sku,
                        ov.profile_geometry.as_deref(),
                        ov.mem_clock_mhz,
                    );
                    let tune = crate::config::plan_mine_tune(
                        ov.core_offset_mhz,
                        ov.core_clock_mhz,
                        ov.mem_clock_mhz,
                        None,
                        mine_cfg.autotune,
                        &ov.tune_context(),
                    );
                    println!(
                        "mine plan (ZERO WRITES): gpu={dev_idx} pci={pci} sku={} profile={} shape={}x{}x{} swz={} lock={:?} (full={}) offset={:?} mem={:?} pl={:?} undervolt_mv={:?} outside_autotune_scope={:?}",
                        sku.name,
                        ov.profile_name.as_deref().unwrap_or("none"),
                        m,
                        n,
                        k,
                        swz,
                        ov.core_clock_mhz,
                        ov.core_clock_lock,
                        tune.core_offset_mhz,
                        tune.mem_clock_mhz,
                        ov.power_limit_w,
                        ov.core_voltage_mv,
                        tune.outside_autotune_scope
                    );
                }
                return Ok(());
            }
            if dry_run {
                let dev_ids: Vec<i32> = mine_cfg
                    .devices
                    .clone()
                    .unwrap_or_else(|| detected.iter().map(|(id, _, _)| *id).collect());
                for dev_idx in dev_ids {
                    if let Some((_, pci, _)) = detected.iter().find(|(id, _, _)| *id == dev_idx) {
                        let target_mv = mine_cfg
                            .per_gpu_overrides
                            .get(&dev_idx)
                            .and_then(|o| o.core_voltage_mv);
                        core_voltage::run_probe_zero_write(pci, target_mv)?;
                    }
                }
                return Ok(());
            }
            match worker::run_miner(mine_cfg)? {
                worker::MinerExitStatus::Ok => {}
                worker::MinerExitStatus::GpuFatal(reason) => {
                    fatal!(
                        "[fp8-miner] Exiting with code {} (EX_GPU_FATAL): {reason}",
                        worker::EX_GPU_FATAL
                    );
                    std::process::exit(worker::EX_GPU_FATAL);
                }
            }
        }
        Commands::Autotune {
            device,
            config,
            tile,
            warmup_secs,
            sample_secs,
            thermal_soak_secs,
            quick,
            efficiency,
            objective,
            apply_clocks,
            power_limits,
            core_clocks,
            core_offsets,
            mem_clocks,
            vf_frontier,
            xbar_crossover,
            xbar_max_loss_pct,
            save_vf_profile,
            csv,
            json,
            allow_unlocked_high_offset,
            widen,
            override_external_vf,
        } => {
            autotune::run_autotune(autotune::AutotuneConfig {
                device_idx: device,
                config_path: config,
                tile_override: tile,
                warmup_secs,
                sample_secs,
                thermal_soak_secs,
                quick,
                efficiency_only: efficiency,
                objective: objective.into(),
                apply_clocks,
                power_limits_w: power_limits,
                core_clocks_mhz: core_clocks,
                core_offsets_mhz: core_offsets,
                mem_clocks_mhz: mem_clocks,
                vf_frontier,
                xbar_crossover,
                xbar_max_loss_pct,
                save_vf_profile,
                csv_path: csv,
                json,
                allow_unlocked_high_offset,
                widen,
                override_external_vf,
            })?;
        }
        Commands::RestoreState => {
            let n = restore_journal::replay_stale(None);
            info!("[restore-state] {n} stale restore journal(s) replayed");
        }
        Commands::CoreVoltage { cmd } => match cmd {
            CoreVoltageCommands::Probe {
                device,
                pci,
                target_mv,
            } => {
                let canonical_pci = match pci {
                    Some(p) => normalize_pci_bus_id(&p),
                    None => {
                        let info = get_device_info(device)?;
                        normalize_pci_bus_id(&info.pci_bus_id)
                    }
                };
                let parsed_target = match target_mv {
                    Some(mv) => core_voltage::validate_core_voltage_mv(mv)?,
                    None => None,
                };
                core_voltage::run_probe_zero_write(&canonical_pci, parsed_target)?;
            }
            CoreVoltageCommands::VfStatus {
                device,
                pci,
                lock_mhz,
                target_mv,
                assume_offset_mhz,
            } => {
                let canonical_pci = match pci {
                    Some(p) => normalize_pci_bus_id(&p),
                    None => {
                        let info = get_device_info(device)?;
                        normalize_pci_bus_id(&info.pci_bus_id)
                    }
                };
                let parsed_target = match target_mv {
                    Some(mv) => core_voltage::validate_core_voltage_mv(mv)?,
                    None => None,
                };
                core_voltage::run_vf_status_zero_write(
                    &canonical_pci,
                    lock_mhz,
                    parsed_target,
                    assume_offset_mhz,
                )?;
            }
        },
        Commands::Selftest { device, all } => {
            let devs: Vec<i32> = if all {
                let cnt = device_count()?;
                ensure!(cnt > 0, "no CUDA devices detected");
                (0..cnt).collect()
            } else {
                vec![device]
            };
            if fp8_cuda_sys::HASH_ABLATED {
                warn!(
                    "[selftest] WARNING: diagnostic FP8_EP_ABLATE_HASH=1 build. The canary kernels below are not ablated, so a PASS here says nothing about the mining kernel, which finds no shares in this build; `mine` refuses to start."
                );
            }
            if !fp8_cuda_sys::DIAG_MACROS.is_empty() {
                warn!(
                    "[selftest] WARNING: diagnostic build ({}); `mine` refuses to start.",
                    fp8_cuda_sys::DIAG_MACROS
                );
            }
            for dev in devs {
                let rep = canary::run_selftest(dev)?;
                println!(
                    "[PASS] GPU [{}] {} (pci={}, sm_{}{})",
                    rep.device_idx, rep.gpu_name, rep.pci_bus_id, rep.cc.0, rep.cc.1
                );
                println!(
                    "  B200 GEMM 0-ULP Canary: MxF8F6F4={:.2}ms | PlainF8={:.2}ms | checksum={:#018x} ({} cells)",
                    rep.mxf8_canary.elapsed_ms,
                    rep.plain_canary.elapsed_ms,
                    rep.mxf8_canary.checksum,
                    rep.mxf8_canary.cells_checked
                );
                println!(
                    "  Layer A All-SM Canary (256x128x1024): PASS ({}/{} SMs covered, 0 faults, {:.2}ms, {} iters)",
                    rep.layer_a_canary.raw.sms_tested,
                    rep.layer_a_canary.raw.sm_count,
                    rep.layer_a_canary.elapsed_ms,
                    rep.layer_a_canary.raw.iters_run
                );
                println!(
                    "  Layer B Live-Arena DMR: PASS (full_xor={}, hits={}/{}, cpu_verified={}, {:.2}ms)",
                    rep.layer_b_canary.raw.used_full_digest_xor != 0,
                    rep.layer_b_canary.raw.hits_burst1,
                    rep.layer_b_canary.raw.hits_burst2,
                    rep.layer_b_verified_hits,
                    rep.layer_b_canary.elapsed_ms
                );
                println!(
                    "  Certificate v4 Pipeline: 256x128 (16x32={}, 4x128={}) | 128x128 (16x32={}, 4x128={}) hits (tile_a==0 & >0)",
                    rep.tile_256x128_16x32_verified,
                    rep.tile_256x128_4x128_verified,
                    rep.tile_16x32_verified,
                    rep.tile_4x128_verified
                );
                println!(
                    "  NVML PCI-Bus-ID: display_active={:?} | temp={:?}C | power={:?}W",
                    rep.nvml_display_active, rep.nvml_temp_c, rep.nvml_power_w
                );
            }
        }
        Commands::BenchProver {
            device,
            m,
            n,
            k,
            tile: (tile_h, tile_w),
        } => {
            let parent = BlockHeader {
                incomplete: IncompleteBlockHeader {
                    version: 4,
                    prev_block: [0x11u8; 32],
                    merkle_root: [0x22u8; 32],
                    timestamp: 1_770_000_000,
                    nbits: 0x1e02_0000,
                },
                proof_commitment: [0x33u8; 32],
            };
            let proposed = IncompleteBlockHeader {
                version: 4,
                prev_block: parent.block_hash(),
                merkle_root: [0x44u8; 32],
                timestamp: 1_770_000_194,
                nbits: 0x1e02_0000,
            };
            let pipe_cfg = Fp8PipelineConfig {
                device_idx: device,
                m,
                n,
                k,
                lottery_h: tile_h,
                lottery_w: tile_w,
                chunk_len: 1024,
                gemm_cfg: Fp8GemmConfig::default(),
                vram_budget_bytes: 0,
            };
            let mut pipe = GpuPipeline::new(pipe_cfg)?;
            pipe.clear_hits()?;
            pipe.update_job_from_headers(
                1,
                &proposed,
                &parent,
                0x5090_120A_0002,
                proposed.nbits,
                true,
            )?;
            pipe.run_rounds(0, 16, true)?;
            let (hits, _ovf) = pipe.poll_hits(64)?;
            let hit = hits
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("no GPU hit found for bench-prover"))?;
            let openings = pipe.extract_opening_for_hit(&hit)?;
            let hash_id = HashId::from_chunk_len(pipe_cfg.chunk_len as usize)
                .ok_or_else(|| anyhow::anyhow!("unsupported chunk_len {}", pipe_cfg.chunk_len))?;
            let plain_proof = build_dense_plain_proof_v4(
                parent,
                vec![],
                m as u32,
                n as u32,
                k as u32,
                tile_h as u32,
                tile_w as u32,
                hash_id,
                openings.a_values,
                openings.a_scales,
                openings.b_values,
                openings.b_scales,
            );
            verify_plain_proof_v4(&proposed, &plain_proof, None)?;

            println!("Building Fp8Prover setup for Device::B200...");
            let t_setup = Instant::now();
            let mut prover = Fp8Prover::setup(Device::B200)?;
            prover.warmup_prove(Device::B200)?;
            let setup_s = t_setup.elapsed().as_secs_f64();

            let t_prove = Instant::now();
            let (public_data, proof_data) = prover.prove(&proposed, &plain_proof)?;
            let prove_s = t_prove.elapsed().as_secs_f64();

            println!(
                "Fp8Prover bench ({}x{}x{}): setup+warmup={:.2}s | prove={:.2}s ({:.1}% of 194s target block time) | public={} B | compact_proof={} B",
                m,
                n,
                k,
                setup_s,
                prove_s,
                100.0 * prove_s / 194.0,
                public_data.len(),
                proof_data.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn fake_devices_3() -> Vec<(i32, String, Option<bool>)> {
        vec![
            (0, "00000000:01:00.0".into(), Some(true)),
            (1, "00000000:02:00.0".into(), Some(false)),
            (2, "00000000:03:00.0".into(), Some(false)),
        ]
    }

    #[test]
    fn cli_parses_autotune_selftest_and_mine_phase2_flags() {
        let auto = Cli::try_parse_from([
            "fp8-miner",
            "autotune",
            "--efficiency",
            "--power-limits-w",
            "400,450",
            "--core-offsets-mhz",
            "-30,0,150",
            "--mem-clocks-mhz",
            "7001",
        ])
        .unwrap();
        match auto.command {
            Commands::Autotune {
                efficiency,
                power_limits,
                core_offsets,
                mem_clocks,
                ..
            } => {
                assert!(efficiency);
                assert_eq!(power_limits, vec![400, 450]);
                assert_eq!(core_offsets, vec![-30, 0, 150]);
                assert_eq!(mem_clocks, vec![7001]);
            }
            _ => panic!("expected Autotune"),
        }

        // Track 2A: --power-save (alias --auto-p3) is opt-in and off by default.
        for (argv, expected) in [
            (vec!["fp8-miner", "mine"], false),
            (vec!["fp8-miner", "mine", "--power-save"], true),
            (vec!["fp8-miner", "mine", "--auto-p3"], true),
        ] {
            match Cli::try_parse_from(argv).unwrap().command {
                Commands::Mine(m) => assert_eq!(m.power_save, expected),
                _ => panic!("expected mine"),
            }
        }
        let st = Cli::try_parse_from(["fp8-miner", "selftest", "--all"]).unwrap();
        assert!(matches!(st.command, Commands::Selftest { all: true, .. }));
        assert_eq!(st.color, ui::ColorChoice::Auto);

        // Global --color works before an explicit subcommand, before the implicit `mine`
        // rewrite, and after the subcommand.
        let c = Cli::try_parse_from(normalize_cli_args([
            "fp8-miner",
            "--color",
            "never",
            "selftest",
        ]))
        .unwrap();
        assert_eq!(c.color, ui::ColorChoice::Never);
        assert!(matches!(c.command, Commands::Selftest { .. }));
        let c = Cli::try_parse_from(normalize_cli_args([
            "fp8-miner",
            "--color=always",
            "-o",
            "tcp://127.0.0.1:18332",
        ]))
        .unwrap();
        assert_eq!(c.color, ui::ColorChoice::Always);
        assert!(matches!(c.command, Commands::Mine(_)));
        let c = Cli::try_parse_from(["fp8-miner", "selftest", "--color", "never"]).unwrap();
        assert_eq!(c.color, ui::ColorChoice::Never);

        let m = Cli::try_parse_from([
            "fp8-miner",
            "mine",
            "--devices",
            "0,1",
            "--preset",
            "efficiency",
            "--auto-yield",
            "release",
            "--yield-share",
            "15",
            "--yield-resume-secs",
            "20",
            "--vram-reserve-mb",
            "1024",
            "--sdc-canary-mins",
            "15",
        ])
        .unwrap();
        match m.command {
            Commands::Mine(args) => assert_eq!(args.devices, Some(vec![0, 1])),
            _ => panic!("expected Mine"),
        }
    }

    #[test]
    fn implicit_one_line_mine_parses_stratum_wallet_worker_and_dev_fee() {
        #[allow(unused_mut)]
        let mut argv = vec![
            "fp8-miner",
            "-o",
            "stratum+ssl://pool.peryn.ai:3443,stratum+ssl://prl.kryptex.network:8048",
            "-u",
            "prl1demo.rig01",
        ];
        #[cfg(feature = "dev-build")]
        argv.push("--no-dev-fee");
        let norm = normalize_cli_args(argv);
        let cli = Cli::try_parse_from(norm).unwrap();
        let Commands::Mine(args) = cli.command else {
            panic!("expected implicit Mine");
        };
        let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
        #[cfg(feature = "dev-build")]
        assert_eq!(cfg.dev_fee_pct, 0.0);
        #[cfg(not(feature = "dev-build"))]
        assert_eq!(cfg.dev_fee_pct, 2.0);
        assert_eq!(cfg.yield_ms, 1); // auto preset on display-active GPU 0 -> balanced
        match cfg.source {
            worker::MineSourceKind::Stratum {
                endpoints,
                wallet,
                worker,
                password,
                ..
            } => {
                assert_eq!(endpoints.len(), 2);
                assert_eq!(wallet, "prl1demo");
                assert_eq!(worker, "rig01");
                assert_eq!(password, "x");
            }
            other => panic!("expected Stratum source, got {other:?}"),
        }
    }

    #[test]
    fn implicit_gateway_detection_and_per_gpu_csv_overrides_work() {
        #[allow(unused_mut)]
        let mut argv = vec![
            "fp8-miner",
            "-o",
            "unix:///run/pearl/gateway.sock",
            "-d",
            "0,1,2",
            "--gpu-share",
            "40,100,100",
            "--max-temp-c",
            "78,84,84",
            "--power-limit-w",
            "350,450,450",
            "--core-clock-mhz",
            "1500,2400,2400",
            "--mem-clock-mhz",
            "0,7001,7001",
        ];
        #[cfg(feature = "dev-build")]
        argv.extend(["--dev-fee", "1.0"]);
        let norm = normalize_cli_args(argv);
        let cli = Cli::try_parse_from(norm).unwrap();
        let Commands::Mine(args) = cli.command else {
            panic!("expected Mine");
        };
        let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
        assert!(matches!(cfg.source, worker::MineSourceKind::Gateway { .. }));
        #[cfg(feature = "dev-build")]
        assert_eq!(cfg.dev_fee_pct, 1.0);
        #[cfg(not(feature = "dev-build"))]
        assert_eq!(cfg.dev_fee_pct, 2.0);
        assert_eq!(cfg.per_gpu_overrides[&0].gpu_share, Some(40));
        assert_eq!(cfg.per_gpu_overrides[&1].gpu_share, Some(100));
        assert_eq!(cfg.per_gpu_overrides[&0].max_temp_c, Some(78.0));
        assert_eq!(cfg.per_gpu_overrides[&2].power_limit_w, Some(450));
        assert_eq!(cfg.per_gpu_overrides[&0].mem_clock_mhz, None);
        assert_eq!(cfg.per_gpu_overrides[&1].mem_clock_mhz, Some(7001));
    }

    #[test]
    fn unified_config_merges_with_cli_precedence_and_respects_disabled_gpu() {
        let sample = r#"
[miner]
preset = "desktop"
tile = "16x32"
batch_rounds = 12

[fee]
percent = 2.0

[metrics]
bind = "127.0.0.1:9191"

[[pools]]
url = "stratum+ssl://pool.peryn.ai:3443"
wallet = "prl1cfg.rigA"
pass = "x"

[[gpus]]
pci_bus_id = "0000:01:00.0"
device = 0
enabled = true
gpu_share = 55
max_temp_c = 76.0

[[gpus]]
pci_bus_id = "0000:02:00.0"
device = 1
enabled = false

[[gpus]]
pci_bus_id = "0000:03:00.0"
device = 2
enabled = true
gpu_share = 100
"#;
        let tmp = std::env::temp_dir().join(format!("fp8_main_merge_{}.toml", std::process::id()));
        std::fs::write(&tmp, sample).unwrap();

        #[allow(unused_mut)]
        let mut argv = vec![
            "fp8-miner",
            "-c",
            tmp.to_str().unwrap(),
            "--batch-rounds",
            "8",
        ];
        #[cfg(feature = "dev-build")]
        argv.push("--no-dev-fee");
        let norm = normalize_cli_args(argv);
        let cli = Cli::try_parse_from(norm).unwrap();
        let Commands::Mine(args) = cli.command else {
            panic!("expected Mine");
        };
        let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(cfg.devices, Some(vec![0, 2]));
        #[cfg(feature = "dev-build")]
        assert_eq!(cfg.dev_fee_pct, 0.0);
        #[cfg(not(feature = "dev-build"))]
        assert_eq!(cfg.dev_fee_pct, 2.0);
        assert_eq!(cfg.batch_rounds, 8);
        assert_eq!(cfg.metrics_bind.as_deref(), Some("127.0.0.1:9191"));
        assert!(cfg.efficiency_preset); // desktop preset uses efficiency geometry
        assert_eq!(cfg.auto_yield, watchdog::AutoYieldMode::Throttle);
        assert_eq!(cfg.per_gpu_overrides[&0].gpu_share, Some(55));
        assert_eq!(cfg.per_gpu_overrides[&0].max_temp_c, Some(76.0));
        assert_eq!(cfg.per_gpu_overrides[&2].gpu_share, Some(100));
        assert!(!cfg.per_gpu_overrides.contains_key(&1));
    }

    #[test]
    fn init_subcommand_parses_non_interactive_flags() {
        let cli = Cli::try_parse_from([
            "fp8-miner",
            "init",
            "--non-interactive",
            "--output",
            "/tmp/custom-fp8.toml",
            "-o",
            "stratum+ssl://pool.peryn.ai:3443",
            "-u",
            "prl1demo.rig9",
            "--preset",
            "efficiency",
            "--no-dev-fee",
        ])
        .unwrap();
        match cli.command {
            Commands::Init {
                non_interactive,
                no_dev_fee,
                preset,
                ..
            } => {
                assert!(non_interactive);
                assert!(no_dev_fee);
                assert_eq!(preset, Some(MinePresetArg::Efficiency));
            }
            _ => panic!("expected Init"),
        }
    }

    #[test]
    fn m6_multi_pool_toml_preserves_per_pool_tls_and_credentials() {
        let sample = r#"
[miner]
preset = "balanced"

[[pools]]
url = "stratum+ssl://pool.peryn.ai:3443"
wallet = "prl1primary.rigA"
pass = "secret0"
proof_encoding = "zstd"
tls_spki_pin = "sha256//QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUE="
tls_insecure = false

[[pools]]
url = "stratum+ssl://backup.example.com:8048"
wallet = "prl1backup.rigB"
tls_insecure = true
"#;
        let tmp = std::env::temp_dir().join(format!("fp8_main_m6_{}.toml", std::process::id()));
        std::fs::write(&tmp, sample).unwrap();

        let norm = normalize_cli_args(["fp8-miner", "-c", tmp.to_str().unwrap()]);
        let cli = Cli::try_parse_from(norm).unwrap();
        let Commands::Mine(args) = cli.command else {
            panic!("expected Mine");
        };
        let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
        let _ = std::fs::remove_file(&tmp);

        match cfg.source {
            worker::MineSourceKind::Stratum {
                endpoints,
                endpoint_overrides,
                password,
                tls_spki_pin,
                tls_insecure,
                ..
            } => {
                assert_eq!(endpoints.len(), 2);
                assert_eq!(endpoint_overrides.len(), 2);
                assert!(!tls_insecure, "backup tls_insecure must not leak globally");
                assert!(tls_spki_pin.is_none(), "primary pin must not leak globally");
                assert_eq!(password, "x", "primary password must not leak globally");

                assert_eq!(endpoint_overrides[0].wallet.as_deref(), Some("prl1primary"));
                assert_eq!(endpoint_overrides[0].worker.as_deref(), Some("rigA"));
                assert_eq!(endpoint_overrides[0].password.as_deref(), Some("secret0"));
                assert_eq!(
                    endpoint_overrides[0].proof_encoding,
                    Some(ProofEncoding::Zstd)
                );
                assert!(endpoint_overrides[0].tls_spki_pin.is_some());
                assert_eq!(endpoint_overrides[0].tls_insecure, Some(false));

                assert_eq!(endpoint_overrides[1].wallet.as_deref(), Some("prl1backup"));
                assert_eq!(endpoint_overrides[1].worker.as_deref(), Some("rigB"));
                assert!(endpoint_overrides[1].password.is_none());
                assert!(endpoint_overrides[1].tls_spki_pin.is_none());
                assert_eq!(endpoint_overrides[1].tls_insecure, Some(true));
            }
            other => panic!("expected Stratum source, got {other:?}"),
        }
    }

    #[test]
    fn l13_config_validation_rejects_bad_temp_poll_and_heartbeat() {
        for bad_args in [
            vec!["fp8-miner", "mine", "--max-temp-c", "NaN"],
            vec!["fp8-miner", "mine", "--max-temp-c", "15"],
            vec!["fp8-miner", "mine", "--max-temp-c", "130"],
            vec!["fp8-miner", "mine", "--poll-interval-ms", "0"],
            vec!["fp8-miner", "mine", "--stale-heartbeat-secs", "0"],
        ] {
            let cli = Cli::try_parse_from(bad_args).unwrap();
            let Commands::Mine(args) = cli.command else {
                panic!("expected Mine");
            };
            assert!(
                build_mine_config(args, &fake_devices_3()).is_err(),
                "invalid miner config should be rejected"
            );
        }
    }

    #[test]
    fn cli_parses_vf_frontier_use_vf_profile_and_bench_report() {
        let auto = Cli::try_parse_from([
            "fp8-miner",
            "autotune",
            "--apply-clocks",
            "--vf-frontier",
            "--xbar-crossover",
            "--xbar-max-loss-pct",
            "2.5",
            "--thermal-soak-secs",
            "30",
            "--save-vf-profile",
            "--core-clocks-mhz",
            "2100",
        ])
        .unwrap();
        match auto.command {
            Commands::Autotune {
                vf_frontier,
                xbar_crossover,
                xbar_max_loss_pct,
                thermal_soak_secs,
                save_vf_profile,
                apply_clocks,
                core_clocks,
                ..
            } => {
                assert!(vf_frontier);
                assert!(xbar_crossover);
                assert!((xbar_max_loss_pct - 2.5).abs() < 1e-6);
                assert!((thermal_soak_secs - 30.0).abs() < 1e-6);
                assert!(save_vf_profile);
                assert!(apply_clocks);
                assert_eq!(core_clocks, vec![2100]);
            }
            _ => panic!("expected Autotune"),
        }

        let mine = Cli::try_parse_from([
            "fp8-miner",
            "mine",
            "--use-vf-profile",
            "--core-clock-mhz",
            "1950",
            "--core-offset-mhz",
            "300",
        ])
        .unwrap();
        match mine.command {
            Commands::Mine(args) => {
                assert!(args.use_vf_profile);
                assert_eq!(args.core_offset, vec![300]);
                let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
                assert_eq!(cfg.per_gpu_overrides[&0].core_offset_mhz, Some(300));
                assert_eq!(cfg.per_gpu_overrides[&0].core_clock_mhz, Some(1950));
                assert!(
                    cfg.autotune,
                    "--use-vf-profile is the old alias for --autotune"
                );
            }
            _ => panic!("expected Mine"),
        }

        // Tune policy: without autotune a +600 MHz offset (with or without a core clock lock)
        // and a P5 memory lock are accepted and passed through unchanged, with no extra flag.
        for extra in [&[][..], &["--core-clock-mhz", "2950"][..]] {
            let mut argv = vec![
                "fp8-miner",
                "mine",
                "--core-offset-mhz",
                "600",
                "--mem-clock-mhz",
                "810",
            ];
            argv.extend_from_slice(extra);
            match Cli::try_parse_from(argv).unwrap().command {
                Commands::Mine(args) => {
                    let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
                    assert!(!cfg.autotune);
                    for dev in 0..3 {
                        assert_eq!(cfg.per_gpu_overrides[&dev].core_offset_mhz, Some(600));
                        assert_eq!(cfg.per_gpu_overrides[&dev].mem_clock_mhz, Some(810));
                    }
                }
                _ => panic!("expected Mine"),
            }
        }
        match Cli::try_parse_from([
            "fp8-miner",
            "mine",
            "--autotune",
            "--core-offset-mhz",
            "600",
        ])
        .unwrap()
        .command
        {
            Commands::Mine(args) => {
                let cfg = build_mine_config(args, &fake_devices_3()).unwrap();
                assert!(cfg.autotune);
                // The +210 cap is applied at actuation (`config::plan_mine_tune`).
                assert_eq!(cfg.per_gpu_overrides[&0].core_offset_mhz, Some(600));
            }
            _ => panic!("expected Mine"),
        }

        let bench = Cli::try_parse_from([
            "fp8-miner",
            "bench-pipeline",
            "-c",
            "configs/rtx5090.toml",
            "--report",
            "/tmp/bench.md",
        ])
        .unwrap();
        match bench.command {
            Commands::BenchPipeline { report, .. } => {
                assert_eq!(report, Some(PathBuf::from("/tmp/bench.md")));
            }
            _ => panic!("expected BenchPipeline"),
        }

        let live_default = Cli::try_parse_from(["fp8-miner", "bench"]).unwrap();
        match live_default.command {
            Commands::Bench {
                device,
                efficiency,
                duration,
                no_verify,
                ..
            } => {
                assert_eq!(device, 0);
                assert!(!efficiency);
                assert!(duration.is_none());
                assert!(!no_verify);
            }
            _ => panic!("expected Bench"),
        }

        let live_opts = Cli::try_parse_from([
            "fp8-miner",
            "bench",
            "--efficiency",
            "--duration",
            "10",
            "--ref-ths",
            "149.0",
            "--ref-watts",
            "300",
        ])
        .unwrap();
        match live_opts.command {
            Commands::Bench {
                efficiency,
                duration,
                ref_ths,
                ref_watts,
                ..
            } => {
                assert!(efficiency);
                assert_eq!(duration, Some(10.0));
                assert_eq!(ref_ths, Some(149.0));
                assert_eq!(ref_watts, Some(300.0));
            }
            _ => panic!("expected Bench"),
        }
    }

    #[test]
    fn sha256_and_bench_pipeline_report_match_fips_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let payload = BenchPipelineReportPayload {
            miner_version: "0.1.0".into(),
            timestamp_unix_s: 1_770_000_000,
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            pci_bus_id: "00000000:01:00.0".into(),
            cc: "120".into(),
            sm_count: 170,
            l2_cache_mib: 96.0,
            total_vram_gib: 32.0,
            sku: "rtx5090".into(),
            m: 4096,
            n: 10880,
            k: 4096,
            tile: "16x32".into(),
            block_k: 64,
            stages: 2,
            swizzle: 5,
            blocks_per_sm: 2,
            static_vram_mib: 224.5,
            rounds: 20,
            elapsed_ms: 17.5,
            ms_per_round: 0.875,
            effective_tflops: 417.0,
            pearl_ths: 208.5,
            tiles_per_sec: 99_500_000.0,
            tiles_per_round: 87_040,
            power_w: Some(450.0),
            tflops_per_watt: Some(0.9267),
            temp_c: Some(62.0),
            sm_clock_mhz: Some(2850),
            mem_clock_mhz: Some(14001),
            verified_hit: true,
            verify_hit_requested: true,
            power_window: bench_power::PowerWindowSummary {
                samples: 32,
                window_s: 6.2,
                avg_power_w: Some(450.0),
                max_power_w: Some(455.0),
                avg_sm_clock_mhz: Some(2850.0),
                throttle_mask_or: Some(0x4),
                sw_pwr_pct: Some(100.0),
                hw_slow_pct: Some(0.0),
                ..Default::default()
            },
            pj_per_mac: Some(2.158),
            peak_pct_at_clk: Some(42.0),
            median_sm_clock_mhz: Some(2850.0),
            tensor_peak_tmacs: Some(496.128),
            kernel_tmacs: Some(209.5),
            kernel_peak_pct: Some(42.23),
            wall_peak_pct: Some(42.03),
        };
        let (digest, md, json) = render_bench_pipeline_report(&payload).unwrap();
        assert_eq!(digest.len(), 64);
        assert!(md.contains(&digest));
        assert!(md.contains("417.00 TFLOP/s"));
        assert!(md.contains("208.50 TH/s"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["integrity_sha256"].as_str(), Some(digest.as_str()));
        assert_eq!(parsed["report"]["sku"].as_str(), Some("rtx5090"));
        assert!(md.contains("32 samples"));
        assert!(md.contains("2.158 pJ/MAC"));
        assert_eq!(
            parsed["report"]["power_window"]["samples"].as_u64(),
            Some(32)
        );
    }

    #[test]
    fn core_voltage_cli_and_config_gates_work_end_to_end() {
        let detected = vec![(0, "00000000:01:00.0".to_string(), Some(false))];
        let parse_mine = |argv: &[&str]| -> MineArgs {
            match Cli::try_parse_from(argv).unwrap().command {
                Commands::Mine(a) => a,
                _ => panic!("expected Mine"),
            }
        };

        // 1. --autotune + --undervolt must be refused (even in --undervolt-dry-run).
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "--autotune",
            "--core-clock-mhz",
            "2392",
            "--full-clock-lock",
            "--undervolt",
            "760",
            "--undervolt-dry-run",
        ]);
        let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
        assert!(
            err.contains("--autotune"),
            "expected autotune refusal, got: {err}"
        );

        // 2. Missing --full-clock-lock (cap only) must be refused.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "--core-clock-mhz",
            "2392",
            "--undervolt",
            "760",
            "--undervolt-dry-run",
        ]);
        let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
        assert!(
            err.contains("--full-clock-lock"),
            "expected full-lock refusal, got: {err}"
        );

        // 3. Out-of-bounds voltage (600 mV) must be refused.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "--core-clock-mhz",
            "2392",
            "--full-clock-lock",
            "--undervolt",
            "600",
            "--undervolt-dry-run",
        ]);
        let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
        assert!(
            err.contains("650..=900"),
            "expected range refusal, got: {err}"
        );

        // 4. Valid --undervolt + --full-clock-lock + --undervolt-dry-run succeeds unprivileged.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "--core-clock-mhz",
            "2392",
            "--full-clock-lock",
            "--undervolt",
            "760",
            "--undervolt-dry-run",
        ]);
        let cfg = build_mine_config(args, &detected).unwrap();
        assert_eq!(
            cfg.per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(760)
        );

        // 5. Subcommand `fp8-miner undervolt probe --device 0 --target-mv 760` parses cleanly.
        match Cli::try_parse_from([
            "fp8-miner",
            "core-voltage",
            "probe",
            "--device",
            "0",
            "--target-mv",
            "760",
        ])
        .unwrap()
        .command
        {
            Commands::CoreVoltage {
                cmd:
                    CoreVoltageCommands::Probe {
                        device,
                        pci,
                        target_mv,
                    },
            } => {
                assert_eq!(device, 0);
                assert!(pci.is_none());
                assert_eq!(target_mv, Some(760));
            }
            _ => panic!("expected CoreVoltage::Probe"),
        }
    }

    #[test]
    fn step3_profile_cli_and_toml_gates_work_end_to_end() {
        let detected = vec![(0, "00000000:01:00.0".to_string(), Some(false))];
        let parse_mine = |argv: &[&str]| -> MineArgs {
            match Cli::try_parse_from(argv).unwrap().command {
                Commands::Mine(a) => a,
                _ => panic!("expected Mine"),
            }
        };
        let cfg_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let rtx5070ti = cfg_dir.join("rtx5070ti.toml");
        let rtx5070ti_str = rtx5070ti.to_str().unwrap();

        // 1. --profile + --autotune is refused in v1.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            rtx5070ti_str,
            "--profile",
            "balanced",
            "--autotune",
        ]);
        let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
        assert!(err.contains("--autotune"), "{err}");

        // 2. Stock --profile balanced resolves clocks/offset/mem/PL and writes NO voltage.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            rtx5070ti_str,
            "--profile",
            "balanced",
        ]);
        let cfg = build_mine_config(args, &detected).unwrap();
        let ov = cfg.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov.core_clock_mhz, Some(2392));
        assert!(ov.core_clock_lock);
        assert_eq!(ov.core_offset_mhz, Some(1000));
        assert_eq!(ov.mem_clock_mhz, Some(7001));
        assert_eq!(ov.power_limit_w, Some(250));
        assert_eq!(ov.core_voltage_mv, None);
        assert_eq!(ov.profile_geometry.as_deref(), Some("efficiency"));

        // 3. Explicit CLI flag (--mem-clock-mhz 810) wins over profile value.
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            rtx5070ti_str,
            "--profile",
            "balanced-uv",
            "--mem-clock-mhz",
            "810",
            "--undervolt-dry-run",
        ]);
        let cfg = build_mine_config(args, &detected).unwrap();
        let ov = cfg.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov.mem_clock_mhz, Some(810));
        assert_eq!(ov.core_voltage_mv, Some(760));
        assert_eq!(ov.core_clock_mhz, Some(2392));

        // 4. Live -uv without root is refused before any GPU write (when not running as root).
        if !core_voltage::is_effective_root() {
            let args = parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                rtx5070ti_str,
                "--profile",
                "balanced-uv",
            ]);
            let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
            assert!(err.contains("root"), "expected root refusal, got: {err}");
        }

        // 5. TOML `[miner] profile = "balanced-uv"` requires `undervolt_ack_sticky = true`,
        //    and `[[gpus]]` entries override profile fields field-by-field.
        let tmp_dir = std::env::temp_dir().join(format!("fp8-b9-prof-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let unacked = tmp_dir.join("unacked.toml");
        std::fs::write(
            &unacked,
            format!(
                "[miner]\nsku_config = \"{}\"\nprofile = \"balanced-uv\"\n\n[[gpus]]\npci_bus_id = \"00000000:01:00.0\"\nmem_clock_mhz = 810\n",
                rtx5070ti_str
            ),
        )
        .unwrap();
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            unacked.to_str().unwrap(),
            "--undervolt-dry-run",
        ]);
        let err = format!("{:#}", build_mine_config(args, &detected).unwrap_err());
        assert!(
            err.contains("undervolt_ack_sticky"),
            "expected TOML ack refusal, got: {err}"
        );

        let acked = tmp_dir.join("acked.toml");
        std::fs::write(
            &acked,
            format!(
                "[miner]\nsku_config = \"{}\"\nprofile = \"balanced-uv\"\nundervolt_ack_sticky = true\n\n[[gpus]]\npci_bus_id = \"00000000:01:00.0\"\nmem_clock_mhz = 810\n",
                rtx5070ti_str
            ),
        )
        .unwrap();
        let args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            acked.to_str().unwrap(),
            "--undervolt-dry-run",
        ]);
        let cfg = build_mine_config(args, &detected).unwrap();
        let ov = cfg.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov.mem_clock_mhz, Some(810));
        assert_eq!(ov.core_clock_mhz, Some(2392));
        assert_eq!(ov.core_voltage_mv, Some(760));
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn b11_mine_cli_and_toml_dev_fee_policy() {
        let parse_mine = |argv: &[&str]| -> MineArgs {
            let cli = Cli::try_parse_from(argv).unwrap();
            let Commands::Mine(args) = cli.command else {
                panic!("expected Mine");
            };
            args
        };
        let detected = fake_devices_3();

        // Default mine config has fixed 2 % dev fee and no unsafe override.
        let cfg = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "--source", "sim"]),
            &detected,
        )
        .unwrap();
        assert_eq!(cfg.dev_fee_pct, 2.0);
        assert!(!cfg.unsafe_dev_fee_override);

        let no_fee_res = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "--source", "sim", "--no-dev-fee"]),
            &detected,
        );
        let custom_fee_res = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "--source", "sim", "--dev-fee", "0.5"]),
            &detected,
        );
        let unsafe_res = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "--unsafe-dev-fee-override",
            ]),
            &detected,
        );

        let tmp_dir = std::env::temp_dir().join(format!("fp8_b11_fee_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let bad_toml = tmp_dir.join("fee_05.toml");
        std::fs::write(&bad_toml, "[fee]\npercent = 0.5\n").unwrap();
        let toml_res = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                bad_toml.to_str().unwrap(),
            ]),
            &detected,
        );
        let ok_toml = tmp_dir.join("fee_2.toml");
        std::fs::write(&ok_toml, "[fee]\npercent = 2.0\n").unwrap();
        let ok_toml_cfg = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                ok_toml.to_str().unwrap(),
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_toml_cfg.dev_fee_pct, 2.0);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        #[cfg(not(feature = "dev-build"))]
        {
            for res in [no_fee_res, custom_fee_res, unsafe_res, toml_res] {
                let err = res.unwrap_err().to_string();
                assert_eq!(err, crate::dev_fee::PUBLIC_DEV_FEE_LOCKED_ERR);
            }
        }
        #[cfg(feature = "dev-build")]
        {
            assert_eq!(no_fee_res.unwrap().dev_fee_pct, 0.0);
            assert_eq!(custom_fee_res.unwrap().dev_fee_pct, 0.5);
            assert!(unsafe_res.unwrap().unsafe_dev_fee_override);
            assert_eq!(toml_res.unwrap().dev_fee_pct, 0.5);
        }
    }

    #[test]
    fn b12b_mine_cli_voff_mode_defaults_to_auto_and_accepts_overrides() {
        let parse_mine = |argv: &[&str]| -> MineArgs {
            match Cli::try_parse_from(argv).unwrap().command {
                Commands::Mine(a) => a,
                _ => panic!("expected Mine"),
            }
        };
        let detected = vec![(0, "00000000:01:00.0".to_string(), Some(false))];
        let cfg_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs");

        let default_args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            cfg_dir.join("rtx5090.toml").to_str().unwrap(),
            "--profile",
            "balanced-uv",
            "--undervolt-dry-run",
        ]);
        let cfg_default = build_mine_config(default_args, &detected).unwrap();
        let ov_default = cfg_default.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov_default.voff_mode, core_voltage::VoffMode::Auto);
        assert_eq!(ov_default.core_voltage_mv, Some(775));

        let loaded_args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            cfg_dir.join("rtx5090.toml").to_str().unwrap(),
            "--profile",
            "max-uv",
            "--voff-mode",
            "loaded",
            "--undervolt-dry-run",
        ]);
        let cfg_loaded = build_mine_config(loaded_args, &detected).unwrap();
        let ov_loaded = cfg_loaded.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov_loaded.voff_mode, core_voltage::VoffMode::Loaded);
        assert_eq!(ov_loaded.core_voltage_mv, Some(770));

        let max60_uv_args = parse_mine(&[
            "fp8-miner",
            "mine",
            "--source",
            "sim",
            "-c",
            cfg_dir.join("rtx5060ti_8gb.toml").to_str().unwrap(),
            "--profile",
            "max-uv",
            "--undervolt-dry-run",
        ]);
        let cfg_60 = build_mine_config(max60_uv_args, &detected).unwrap();
        let ov_60 = cfg_60.per_gpu_overrides.get(&0).unwrap();
        assert_eq!(ov_60.core_clock_mhz, Some(2600));
        assert_eq!(ov_60.core_voltage_mv, Some(900));
        assert_eq!(ov_60.voff_mode, core_voltage::VoffMode::Auto);
    }

    #[test]
    fn b13_operands_defaults_to_stock_and_accepts_cli_and_toml_eco() {
        let detected = vec![(0, "00000000:01:00.0".to_string(), Some(false))];
        let parse_mine = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Commands::Mine(args) => args,
            _ => panic!("expected Mine"),
        };

        // Default is always stock.
        let def_cfg = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "--source", "sim"]),
            &detected,
        )
        .unwrap();
        assert_eq!(def_cfg.operand_mode, fp8_protocol::OperandMode::Stock);

        // CLI --operands eco opts in.
        let eco_cfg = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "--source", "sim", "--operands", "eco"]),
            &detected,
        )
        .unwrap();
        assert_eq!(eco_cfg.operand_mode, fp8_protocol::OperandMode::Eco);

        // Config file `operands = "eco"` works both top-level and under [miner], and CLI overrides.
        let tmp_top = std::env::temp_dir().join("b13_test_operands_top.toml");
        std::fs::write(&tmp_top, "operands = \"eco\"\n[miner]\nsource = \"sim\"\n").unwrap();
        let top_cfg = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "-c", tmp_top.to_str().unwrap()]),
            &detected,
        )
        .unwrap();
        assert_eq!(top_cfg.operand_mode, fp8_protocol::OperandMode::Eco);

        let cli_stock_override = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "-c",
                tmp_top.to_str().unwrap(),
                "--operands",
                "stock",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(
            cli_stock_override.operand_mode,
            fp8_protocol::OperandMode::Stock
        );
        let _ = std::fs::remove_file(&tmp_top);

        let tmp_sec = std::env::temp_dir().join("b13_test_operands_sec.toml");
        std::fs::write(&tmp_sec, "[miner]\nsource = \"sim\"\noperands = \"eco\"\n").unwrap();
        let sec_cfg = build_mine_config(
            parse_mine(&["fp8-miner", "mine", "-c", tmp_sec.to_str().unwrap()]),
            &detected,
        )
        .unwrap();
        assert_eq!(sec_cfg.operand_mode, fp8_protocol::OperandMode::Eco);
        let _ = std::fs::remove_file(&tmp_sec);

        // bench-pipeline and bench default to stock and accept --operands eco.
        match Cli::try_parse_from([
            "fp8-miner",
            "bench-pipeline",
            "-c",
            "configs/rtx5090.toml",
            "--operands",
            "eco",
        ])
        .unwrap()
        .command
        {
            Commands::BenchPipeline { operands, .. } => assert_eq!(operands, OperandsArg::Eco),
            _ => panic!("expected BenchPipeline"),
        }
        match Cli::try_parse_from(["fp8-miner", "bench", "--operands", "eco"])
            .unwrap()
            .command
        {
            Commands::Bench { operands, .. } => assert_eq!(operands, OperandsArg::Eco),
            _ => panic!("expected Bench"),
        }
    }

    #[test]
    fn oq069_gb202_eco_core_voltage_guard_end_to_end() {
        let detected = vec![(0, "00000000:01:00.0".to_string(), Some(false))];
        let parse_mine = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Commands::Mine(args) => args,
            _ => panic!("expected Mine"),
        };
        let cfg_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let rtx5090 = cfg_dir.join("rtx5090.toml");
        let rtx5070ti = cfg_dir.join("rtx5070ti.toml");
        let rtx5060ti = cfg_dir.join("rtx5060ti_16gb.toml");
        let p5090 = rtx5090.to_str().unwrap();
        let p5070 = rtx5070ti.to_str().unwrap();
        let p5060 = rtx5060ti.to_str().unwrap();

        // 1. GB202 eco + --undervolt -> REFUSED with OQ-069 & stock-voltage note (before any GPU write).
        let err_cv = format!(
            "{:#}",
            build_mine_config(
                parse_mine(&[
                    "fp8-miner",
                    "mine",
                    "--source",
                    "sim",
                    "-c",
                    p5090,
                    "--operands",
                    "eco",
                    "--core-clock-mhz",
                    "1942",
                    "--full-clock-lock",
                    "--undervolt",
                    "775",
                    "--print-plan",
                ]),
                &detected,
            )
            .unwrap_err()
        );
        assert!(err_cv.contains("OQ-069"), "expected OQ-069, got: {err_cv}");
        assert!(
            err_cv.contains("stock voltage is allowed"),
            "expected stock voltage guidance, got: {err_cv}"
        );

        // 2. GB202 eco + -uv profile (balanced-uv) -> REFUSED with OQ-069.
        let err_uv = format!(
            "{:#}",
            build_mine_config(
                parse_mine(&[
                    "fp8-miner",
                    "mine",
                    "--source",
                    "sim",
                    "-c",
                    p5090,
                    "--operands",
                    "eco",
                    "--profile",
                    "balanced-uv",
                    "--print-plan",
                ]),
                &detected,
            )
            .unwrap_err()
        );
        assert!(err_uv.contains("OQ-069"), "expected OQ-069, got: {err_uv}");
        assert!(
            err_uv.contains("stock voltage is allowed"),
            "expected stock voltage guidance, got: {err_uv}"
        );

        // 3a. GB202 eco + --undervolt + --allow-eco-uv -> ALLOWED.
        let ok_ack_cv = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                p5090,
                "--operands",
                "eco",
                "--core-clock-mhz",
                "1942",
                "--full-clock-lock",
                "--undervolt",
                "775",
                "--allow-eco-uv",
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_ack_cv.operand_mode, fp8_protocol::OperandMode::Eco);
        assert_eq!(
            ok_ack_cv
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(775)
        );

        // 3b. GB202 eco + -uv profile + TOML `allow_eco_uv = true` -> ALLOWED.
        let tmp_ack = std::env::temp_dir().join("b14a_oq069_allow_eco_uv.toml");
        std::fs::write(
            &tmp_ack,
            format!(
                "operands = \"eco\"\nallow_eco_uv = true\n[miner]\nsource = \"sim\"\nsku_config = \"{}\"\nprofile = \"balanced-uv\"\nundervolt_ack_sticky = true\n",
                p5090
            ),
        )
        .unwrap();
        let ok_toml_ack = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "-c",
                tmp_ack.to_str().unwrap(),
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_toml_ack.operand_mode, fp8_protocol::OperandMode::Eco);
        assert_eq!(
            ok_toml_ack
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(775)
        );
        let _ = std::fs::remove_file(&tmp_ack);

        // 4. GB202 eco at stock voltage (balanced stock profile + no --undervolt) -> ALLOWED.
        let ok_stock_v = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                p5090,
                "--operands",
                "eco",
                "--profile",
                "balanced",
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_stock_v.operand_mode, fp8_protocol::OperandMode::Eco);
        assert_eq!(
            ok_stock_v
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            None
        );

        // 5a. GB203 (RTX 5070 Ti) eco + --undervolt -> ALLOWED without ack.
        let ok_gb203 = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                p5070,
                "--operands",
                "eco",
                "--profile",
                "balanced-uv",
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_gb203.operand_mode, fp8_protocol::OperandMode::Eco);
        assert_eq!(
            ok_gb203
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(760)
        );

        // 5b. GB206 (RTX 5060 Ti) eco + --undervolt -> ALLOWED without ack.
        let ok_gb206 = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                p5060,
                "--operands",
                "eco",
                "--core-clock-mhz",
                "1935",
                "--full-clock-lock",
                "--undervolt",
                "760",
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_gb206.operand_mode, fp8_protocol::OperandMode::Eco);
        assert_eq!(
            ok_gb206
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(760)
        );

        // 6. GB202 stock + --undervolt / -uv profile -> UNCHANGED (allowed without ack).
        let ok_stock_uv = build_mine_config(
            parse_mine(&[
                "fp8-miner",
                "mine",
                "--source",
                "sim",
                "-c",
                p5090,
                "--operands",
                "stock",
                "--profile",
                "balanced-uv",
                "--print-plan",
            ]),
            &detected,
        )
        .unwrap();
        assert_eq!(ok_stock_uv.operand_mode, fp8_protocol::OperandMode::Stock);
        assert_eq!(
            ok_stock_uv
                .per_gpu_overrides
                .get(&0)
                .and_then(|o| o.core_voltage_mv),
            Some(775)
        );

        // CLI flag parsing on bench-pipeline and bench.
        match Cli::try_parse_from([
            "fp8-miner",
            "bench-pipeline",
            "-c",
            p5090,
            "--operands",
            "eco",
            "--allow-eco-uv",
        ])
        .unwrap()
        .command
        {
            Commands::BenchPipeline { allow_eco_uv, .. } => assert!(allow_eco_uv),
            _ => panic!("expected BenchPipeline"),
        }
        match Cli::try_parse_from(["fp8-miner", "bench", "--operands", "eco", "--allow-eco-uv"])
            .unwrap()
            .command
        {
            Commands::Bench { allow_eco_uv, .. } => assert!(allow_eco_uv),
            _ => panic!("expected Bench"),
        }
    }
}

/// 2026-12-13 flag renames: the new names are primary and shown in `--help`; the old names stay
/// accepted as hidden aliases (CLI) and serde aliases (TOML).
#[cfg(test)]
mod flag_rename_tests {
    use super::*;
    use clap::CommandFactory;

    fn parse(argv: &[&str]) -> Cli {
        match Cli::try_parse_from(argv) {
            Ok(cli) => cli,
            Err(e) => panic!("{argv:?} failed to parse: {e}"),
        }
    }

    fn mine_args(argv: &[&str]) -> String {
        match parse(argv).command {
            Commands::Mine(a) => format!("{a:?}"),
            _ => panic!("expected mine"),
        }
    }

    /// `flag` appears in `text` as a whole flag (not as the prefix of a longer one).
    fn has_flag(text: &str, flag: &str) -> bool {
        text.match_indices(flag).any(|(i, _)| {
            let next = text[i + flag.len()..].chars().next();
            !matches!(next, Some(c) if c.is_ascii_alphanumeric() || c == '-' || c == '_')
        })
    }

    const MINE_RENAMES: &[(&str, &str, &str)] = &[
        ("--undervolt", "--core-voltage", "760"),
        ("--core-offset-mhz", "--core-offset", "-50"),
        ("--core-clock-mhz", "--core-clock", "1942"),
        ("--mem-clock-mhz", "--mem-clock", "810"),
        ("--power-limit-w", "--power-limit", "400"),
    ];
    const MINE_SWITCHES: &[(&str, &str)] = &[
        ("--undervolt-dry-run", "--core-voltage-dry-run"),
        ("--full-clock-lock", "--core-clock-lock"),
    ];

    #[test]
    fn mine_new_and_old_flag_names_parse_to_the_same_args() {
        let base = ["fp8-miner", "mine", "--source", "sim"];
        for (new, old, val) in MINE_RENAMES {
            let a = mine_args(&[&base[..], &[new, val]].concat());
            let b = mine_args(&[&base[..], &[old, val]].concat());
            assert_eq!(a, b, "{new} vs {old}");
            assert_ne!(a, mine_args(&base), "{new} had no effect");
        }
        for (new, old) in MINE_SWITCHES {
            let a = mine_args(&[&base[..], &[new]].concat());
            let b = mine_args(&[&base[..], &[old]].concat());
            assert_eq!(a, b, "{new} vs {old}");
            assert_ne!(a, mine_args(&base), "{new} had no effect");
        }
    }

    #[test]
    fn bench_and_bench_pipeline_accept_new_and_old_names() {
        for sub in ["bench", "bench-pipeline"] {
            for use_new in [true, false] {
                let n = |new: &'static str, old: &'static str| if use_new { new } else { old };
                let mut argv = vec!["fp8-miner", sub];
                if sub == "bench-pipeline" {
                    argv.extend(["-c", "configs/rtx5090.toml"]);
                }
                argv.extend([
                    n("--power-limit-w", "--power-limit"),
                    "400",
                    n("--core-clock-mhz", "--core-clock"),
                    "1942",
                    n("--full-clock-lock", "--core-clock-lock"),
                    n("--core-offset-mhz", "--core-offset"),
                    "-30",
                    n("--mem-clock-mhz", "--mem-clock"),
                    "810",
                    n("--undervolt", "--core-voltage"),
                    "760",
                    n("--undervolt-dry-run", "--core-voltage-dry-run"),
                    "--operands",
                    "eco2",
                    "--allow-eco-uv",
                ]);
                let got = match parse(&argv).command {
                    Commands::Bench {
                        power_limit,
                        core_clock,
                        core_clock_lock,
                        core_offset,
                        mem_clock,
                        core_voltage,
                        core_voltage_dry_run,
                        operands,
                        allow_eco_uv,
                        ..
                    }
                    | Commands::BenchPipeline {
                        power_limit,
                        core_clock,
                        core_clock_lock,
                        core_offset,
                        mem_clock,
                        core_voltage,
                        core_voltage_dry_run,
                        operands,
                        allow_eco_uv,
                        ..
                    } => (
                        power_limit,
                        core_clock,
                        core_clock_lock,
                        core_offset,
                        mem_clock,
                        core_voltage,
                        core_voltage_dry_run,
                        operands,
                        allow_eco_uv,
                    ),
                    _ => panic!("expected {sub}"),
                };
                assert_eq!(
                    got,
                    (
                        Some(400),
                        Some(1942),
                        true,
                        Some(-30),
                        Some(810),
                        Some(760),
                        true,
                        OperandsArg::Eco2,
                        true
                    ),
                    "{sub} new={use_new}"
                );
            }
        }
    }

    #[test]
    fn autotune_sweep_flags_accept_new_and_old_names() {
        for use_new in [true, false] {
            let n = |new: &'static str, old: &'static str| if use_new { new } else { old };
            let cli = parse(&[
                "fp8-miner",
                "autotune",
                n("--power-limits-w", "--power-limits"),
                "400,450",
                n("--core-clocks-mhz", "--core-clocks"),
                "1800,1942",
                n("--core-offsets-mhz", "--core-offsets"),
                "-30,0,60",
                n("--mem-clocks-mhz", "--mem-clocks"),
                "810,7001",
            ]);
            match cli.command {
                Commands::Autotune {
                    power_limits,
                    core_clocks,
                    core_offsets,
                    mem_clocks,
                    ..
                } => {
                    assert_eq!(power_limits, vec![400, 450]);
                    assert_eq!(core_clocks, vec![1800, 1942]);
                    assert_eq!(core_offsets, vec![-30, 0, 60]);
                    assert_eq!(mem_clocks, vec![810, 7001]);
                }
                _ => panic!("expected autotune"),
            }
        }
    }

    #[test]
    fn undervolt_subcommand_and_curve_accept_old_names() {
        for (top, sub) in [
            ("undervolt", "curve"),
            ("core-voltage", "vf-status"),
            ("undervolt", "vf-status"),
            ("core-voltage", "curve"),
        ] {
            match parse(&["fp8-miner", top, sub, "--lock-mhz", "1942"]).command {
                Commands::CoreVoltage {
                    cmd: CoreVoltageCommands::VfStatus { lock_mhz, .. },
                } => assert_eq!(lock_mhz, Some(1942)),
                _ => panic!("{top} {sub}: expected the curve dump"),
            }
        }
        for top in ["undervolt", "core-voltage"] {
            match parse(&["fp8-miner", top, "probe", "--target-mv", "760"]).command {
                Commands::CoreVoltage {
                    cmd: CoreVoltageCommands::Probe { target_mv, .. },
                } => assert_eq!(target_mv, Some(760)),
                _ => panic!("{top} probe"),
            }
        }
    }

    #[test]
    fn help_shows_only_the_new_names() {
        let mut cmd = Cli::command();
        let mut helps = vec![cmd.render_long_help().to_string()];
        for sub in ["mine", "bench", "bench-pipeline", "autotune", "undervolt"] {
            let sc = cmd
                .find_subcommand_mut(sub)
                .unwrap_or_else(|| panic!("no subcommand {sub}"));
            helps.push(sc.render_long_help().to_string());
            if sub == "undervolt" {
                for inner in ["probe", "curve"] {
                    let ic = sc.find_subcommand_mut(inner).unwrap();
                    helps.push(ic.render_long_help().to_string());
                }
            }
        }
        let all = helps.join("\n");
        for old in [
            "--core-voltage",
            "--core-voltage-dry-run",
            "--core-offset",
            "--core-clock",
            "--mem-clock",
            "--power-limit",
            "--core-clock-lock",
            "--core-offsets",
            "--core-clocks",
            "--mem-clocks",
            "--power-limits",
            "core-voltage",
            "vf-status",
        ] {
            assert!(!has_flag(&all, old), "old name {old} shows in --help");
        }
        for new in [
            "--undervolt",
            "--undervolt-dry-run",
            "--core-offset-mhz",
            "--core-clock-mhz",
            "--mem-clock-mhz",
            "--power-limit-w",
            "--full-clock-lock",
            "--core-offsets-mhz",
            "--core-clocks-mhz",
            "--mem-clocks-mhz",
            "--power-limits-w",
            "--allow-eco-uv",
            "eco2",
        ] {
            assert!(has_flag(&all, new), "new name {new} missing from --help");
        }
    }

    #[test]
    fn old_toml_keys_still_load_and_warn() {
        let dir = std::env::temp_dir().join(format!("fp8_flag_rename_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = "operands = \"eco2\"\nallow_eco_uv = true\n\
                   [miner]\nsource = \"sim\"\ncore_voltage_mv = 760\ncore_voltage_ack_sticky = true\n\
                   operands = \"eco\"\nallow_eco_uv = true\n\
                   [[gpus]]\ndevice = 0\ncore_clock_mhz = 1942\ncore_clock_lock = true\ncore_voltage_mv = 740\n";
        let new = "operands = \"eco2\"\nallow_eco_uv = true\n\
                   [miner]\nsource = \"sim\"\nundervolt_mv = 760\nundervolt_ack_sticky = true\n\
                   operands = \"eco\"\nallow_eco_uv = true\n\
                   [[gpus]]\ndevice = 0\ncore_clock_mhz = 1942\nfull_clock_lock = true\nundervolt_mv = 740\n";
        let load = |name: &str, body: &str| -> MinerConfigFile {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            match load_config_auto(&p).unwrap() {
                LoadedConfig::Unified(c) => c,
                LoadedConfig::LegacySkuPath(_) => panic!("expected a unified config"),
            }
        };
        let (o, n) = (load("old.toml", old), load("new.toml", new));
        for c in [&o, &n] {
            assert_eq!(c.allow_eco_uv, Some(true));
            assert_eq!(c.miner.allow_eco_uv, Some(true));
            assert_eq!(c.miner.core_voltage_mv, Some(760));
            assert_eq!(c.miner.core_voltage_ack_sticky, Some(true));
            assert_eq!(c.gpus[0].core_clock_lock, Some(true));
            assert_eq!(c.gpus[0].core_voltage_mv, Some(740));
        }
        assert_eq!(
            o.operands
                .as_deref()
                .unwrap()
                .parse::<fp8_protocol::OperandMode>()
                .unwrap(),
            n.operands
                .as_deref()
                .unwrap()
                .parse::<fp8_protocol::OperandMode>()
                .unwrap()
        );
        assert_eq!(
            o.miner
                .operands
                .as_deref()
                .unwrap()
                .parse::<fp8_protocol::OperandMode>()
                .unwrap(),
            fp8_protocol::OperandMode::Eco
        );

        let notes = |body: &str| config::deprecated_toml_keys(&toml::from_str(body).unwrap());
        let old_notes = notes(old);
        for key in [
            "core_voltage_mv",
            "core_voltage_ack_sticky",
            "core_clock_lock",
        ] {
            assert!(
                old_notes.iter().any(|n| n.contains(key)),
                "no deprecation note for {key}: {old_notes:?}"
            );
        }
        assert!(notes(new).is_empty(), "{:?}", notes(new));
        // Saving writes the new names.
        let saved = toml::to_string(&o).unwrap();
        for key in ["undervolt_mv", "undervolt_ack_sticky", "full_clock_lock"] {
            assert!(saved.contains(key), "{key} missing from {saved}");
        }
        for key in [
            "core_voltage_mv",
            "core_voltage_ack_sticky",
            "core_clock_lock",
        ] {
            assert!(!saved.contains(key), "{key} still written: {saved}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

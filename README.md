# Fabled

High-efficiency FP8 GPU miner for the Pearl (PRL) network, written in Rust, for NVIDIA
Blackwell GPUs (`sm_120`).

Fabled mines Pearl's Certificate v4 / PIP-3 FP8 proof of work entirely on the GPU: matrix
generation, the FP8 tensor-core GEMM, the BLAKE3 tile lottery and the Merkle openings all run
in one GPU-resident pipeline. Every share is checked on the CPU against Pearl's own consensus
code before it is sent, so a bad share never leaves the miner.

> **Status: release candidate (`v1.0.0-rc.1`).** Pearl's FP8 proof of work is expected on
> mainnet between late December 2026 and late January 2027. Until then Fabled is for
> testnets, pools that already accept FP8 shares, and benchmarking. Expect changes.

## Supported GPUs

| GPU | Status | Tested profiles |
|---|---|---|
| RTX 5090 | Supported | `max`, `balanced`, `efficiency` (+ `-uv`) |
| RTX 5070 Ti | Supported | `max`, `balanced`, `efficiency`, `eco` (+ `-uv`) |
| RTX 5060 Ti 16 GB / 8 GB | Supported | `max`, `balanced-uv`, `efficiency` (+ `-uv`), `eco` |
| RTX 5080, RTX 5070 | Supported, stock settings | none yet (mine with your own clocks) |
| RTX PRO 6000 Blackwell | Should work (same die as the 5090), untested | none |
| RTX 40 / 30 series, Hopper and older | Not supported | — |

Requirements: Linux x86_64 (or Windows 11 + WSL2), NVIDIA driver 575 or newer. Release
binaries have no CUDA toolkit dependency.

## Install

### Release binary (recommended)

Download `fp8-miner` (or the HiveOS package) and its `.sha256` from the
[Releases](https://github.com/Levanyr/fabled/releases) page, then:

```bash
sha256sum -c fp8-miner.sha256
chmod +x fp8-miner
./fp8-miner selftest --all
```

### Build from source

The Rust code is open source; the GPU kernels ship as a prebuilt static library
(`libfabled_kernels.a`, see [Architecture](#architecture)).

```bash
git clone --recurse-submodules https://github.com/Levanyr/fabled.git
cd fabled
# Download libfabled_kernels.a and libfabled_kernels.a.sha256 for the same release, then:
FP8_KERNELS_PREBUILT=/path/to/libfabled_kernels.a cargo build --release -p fp8-miner
./target/release/fp8-miner selftest --all
```

The build verifies the archive's SHA-256 against the manifest and its ABI version against this
source tree. You need Rust (the version in `rust-toolchain.toml`), a C/C++ toolchain and `make`.
No nvcc or CUDA toolkit is needed: the release library includes the CUDA runtime.

Without a GPU (development, CI):

```bash
cargo test --release --workspace --features fp8-cuda-sys/stub-kernels
```

## Usage

```bash
# Pool mining (TLS)
fp8-miner -o stratum+ssl://pool.peryn.ai:3443 -u YOUR_WALLET.rig01

# Tested profile for your card, at stock voltage
fp8-miner -o stratum+ssl://pool.peryn.ai:3443 -u YOUR_WALLET.rig01 --profile balanced

# Preview what a profile would set, without touching the GPU
fp8-miner -o stratum+ssl://pool.peryn.ai:3443 -u YOUR_WALLET.rig01 --profile balanced --print-plan

# Interactive setup that writes fp8-miner.toml
fp8-miner init && fp8-miner -c fp8-miner.toml
```

Solo mining through a local `pearl-gateway`, multi-pool failover, the TOML config, systemd and
all flags are described in [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

The miner serves JSON stats on `http://127.0.0.1:9191/metrics` and Prometheus metrics on
`/metrics/prometheus`.

## Card configs and matrix shapes

Each card has an embedded config, picked automatically from its SM count, L2 size and VRAM.
Shapes are `MxNxK` of the FP8 GEMM per round; the efficiency shape is the L2-resident one used
by `--preset efficiency` and by the tested profiles.

| Profile | Target GPU(s) | SMs | L2 Cache | Default Geometry (`MxNxK`) | Efficiency Geometry (`--preset efficiency`) | Swizzle | Exact Waves | VRAM Cap |
|---|---|---:|---:|---|---|---:|---:|---:|
| `rtx5090.toml` | RTX 5090 (GB202) | 170 | 96 MiB | `4096x10880x5120` | `3840x13056x4096` (`swz=6`) | `5` | `8.000` | `24,576 MiB` |
| `rtx5080.toml` | RTX 5080 (GB203) | 84 | 64 MiB | `3072x7168x5120` | `2048x8064x4608` (`swz=9`) | `7` | `8.000` | `12,288 MiB` |
| `rtx5070ti.toml` | RTX 5070 Ti (GB203) | 70 | 48 MiB | `2560x5376x5120` | `1792x6400x4608` (`swz=10`) | `7` | `6.000` | `12,288 MiB` |
| `rtx5070.toml` | RTX 5070 (GB205) | 48 | 48 MiB | `2048x5376x5120` | `1536x6144x4608` (`swz=8`) | `6` | `7.000` | `9,216 MiB` |
| `rtx5060ti_16gb.toml` | RTX 5060 Ti 16 GB (GB206) | 36 | 32 MiB | `1536x3840x5120` | `1536x4608x4096` (`swz=6`) | `6` | `5.000` | `12,288 MiB` |
| `rtx5060ti_8gb.toml` | RTX 5060 Ti 8 GB (GB206) | 36 | 32 MiB | `1536x3840x5120` | `1536x4608x4096` (`swz=6`) | `6` | `5.000` | `6,144 MiB` |

## Profiles

`--profile <name>` applies a tested operating point for the detected card: SM clock lock, clock
offset, memory clock, matrix shape and (where tested) power limit, all at stock voltage.

`--profile <name>-uv` adds the tested undervolt. It is opt-in and experimental: it needs root,
an allowlisted driver (`620.70.06` today) and a full SM clock lock, and it writes undocumented
driver voltage controls. Values are journaled before the first write and restored on exit or
by `fp8-miner restore-state` after a crash; if the process is killed hard, a reboot always
restores stock voltage.

Without `--profile` or `--autotune`, Fabled applies exactly the clocks and limits you configure
and nothing else. `--autotune` is opt-in and works inside fixed limits (offset caps, memory-lock
rules, an SDC canary that backs off on any wrong result).

## HiveOS

Use **Custom miner** with the `fp8-miner-<version>-hiveos.tar.gz` URL from the release page,
miner name `fp8-miner`, wallet template `%WAL%.%WORKER_NAME%`. Extra arguments such as
`--profile efficiency` go in *Extra config arguments*. See [hiveos/README.md](hiveos/README.md).

## Performance

Measured in December 2026 on the `v1.0.0-rc.1` release candidate binary: driver `620.70.06`,
headless, mirrored A/B/B/A runs with every hit verified, NVML average board power, 0 Xid errors.
Pearl TH/s = GPU FP8 TFLOP/s ÷ 2. Short soaks are under 10 minutes; your silicon and cooling
will differ, and undervolt results vary from card to card.

| GPU | Profile | Stock: TH/s @ W (TH/W) | `-uv`: TH/s @ W (TH/W) | Soak |
|---|---|---|---|---|
| RTX 5090 | `max` | 377.8 @ 517.8 W (0.730) | 379.8 @ 437.8 W (0.867), 780 mV | `-uv` short |
| RTX 5090 | `balanced` | 319.2 @ 408.9 W (0.781) | 318.8 @ 368.6 W (0.865), 795 mV | stock 31 min, `-uv` short |
| RTX 5090 | `efficiency` | 282.5 @ 339.2 W (0.833) | 282.7 @ 266.5 W (1.061), 715 mV | `-uv` short |
| RTX 5070 Ti | `max` | 169.2 @ 238.6 W (0.709) | 169.3 @ 235.5 W (0.719), 820 mV | `-uv` 10 min |
| RTX 5070 Ti | `balanced` | 159.7 @ 214.2 W (0.746) | 159.6 @ 188.7 W (0.846), 760 mV | `-uv` 31 min |
| RTX 5070 Ti | `efficiency` | 139.3 @ 175.6 W (0.793) | 140.8 @ 152.3 W (0.925), 740 mV | `-uv` 10 min |
| RTX 5070 Ti | `eco` | 120.7 @ 150.9 W (0.800) | 120.8 @ 127.9 W (0.945), 720 mV | `-uv` 10 min |
| RTX 5060 Ti 8 GB | `max` | 91.5 @ 193.1 W (0.474) | — | stock only |
| RTX 5060 Ti 8 GB | `balanced-uv` | — | 83.8 @ 128.6 W (0.652), 900 mV | short |
| RTX 5060 Ti 8 GB | `efficiency` | 78.9 @ 121.5 W (0.649) | 78.8 @ 105.1 W (0.750), 840 mV | `-uv` 31 min |
| RTX 5060 Ti 8 GB | `eco` | 65.9 @ 82.4 W (0.800) | — | stock, 31 min |

The RTX 5060 Ti 16 GB uses the same profiles, measured on 8 GB cards.

## Architecture

```text
crates/
  fp8-protocol      Pearl Certificate v4 policy, SKU shapes, CPU reference verifier (open)
  fp8-net-stratum   Stratum client: TLS (rustls), proof compression, failover (open)
  fp8-net-gateway   Solo mining client for pearl-gateway, TCP and Unix socket (open)
  fp8-miner         CLI, config, multi-GPU orchestration, NVML, watchdog, autotune,
                    SDC canaries, dev fee, metrics (open)
  fp8-cuda-sys      Safe Rust wrapper + C ABI of the kernel library (open);
                    include/fabled_kernels.h documents the ABI
libfabled_kernels.a GPU kernels (FP8 GEMM, matrix generation, BLAKE3 lottery, Merkle
                    openings) and the experimental voltage backend (closed, prebuilt)
third_party/pearl   Pearl consensus reference (zk-pow, pearl-blake3), git submodule
```

The kernel library is cubin-only `sm_120f` (no PTX), stripped, and carries the CUDA runtime.
Its ABI is versioned: the build refuses a library made for another version, and the miner checks
it again at startup.

## Developer fee

Release builds mine for the developers 2 % of the time: a 30-second window every 25 minutes,
on the developers' pools over TLS, as worker `fp8-devfee`. The GPUs keep their current matrix,
so the switch costs no extra work. The fee wallet and pool URLs are printed at startup and
exported in `/metrics`; the logic is in `crates/fp8-miner/src/dev_fee.rs`. The fee is fixed in
release builds.

## Licence

- Rust source and `fabled_kernels.h`: MIT OR Apache-2.0, at your option
  ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Prebuilt kernel library: [LICENSE-KERNELS](LICENSE-KERNELS).

Third-party notices (Pearl, ISC licence; NVIDIA CUDA runtime, CUDA EULA; Rust crates) are in
[NOTICE](NOTICE).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Please report security problems privately as described
in [SECURITY.md](SECURITY.md).

## Roadmap

- Longer (24 h) soaks and more tested profiles for the RTX 5080, RTX 5070 and 5060 Ti 16 GB.
- Lower-voltage profiles from the development branch (higher TH/W on RTX 5090), after soak
  testing.
- Pearl mainnet FP8 support as soon as the activation parameters are final.
- Explore Grok Build / Grok tools for iterative kernel optimization, automated testing and
  documentation.

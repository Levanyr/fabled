<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/fabled-logo-dark.svg">
    <img src="docs/img/fabled-logo.svg" alt="Fabled" width="300">
  </picture>
</h1>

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
| RTX 5090 | Supported | `max`, `balanced`, `efficiency`, `eco` (+ `-uv`) |
| RTX 5070 Ti | Supported | `max`, `balanced`, `efficiency`, `eco` (+ `-uv`) |
| RTX 5060 Ti 16 GB / 8 GB | Supported | `max`, `balanced`, `efficiency`, `eco` (+ `-uv`) |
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

Values of the tested profiles in `configs/*.toml`, measured in December 2026 on this code's
development builds: driver `620.70.06`, headless, every hit verified, NVML average board power,
0 Xid errors, runs of 1 to 10 minutes. Pearl TH/s = GPU FP8 TFLOP/s ÷ 2. Your silicon and cooling
will differ, and undervolt results vary from card to card.

| GPU | Profile | SM / memory MHz | Stock: TH/s @ W (TH/W) | `-uv`: TH/s @ W (TH/W), voltage |
|---|---|---|---|---|
| RTX 5090 | `max` | 2340 / 810 | 378.4 @ 519.7 W (0.728) | 385.9 @ 425.6 W (0.907), 770 mV |
| RTX 5090 | `balanced` | 1942 / 810 | 319.6 @ 405.7 W (0.788) | 320.4 @ 346.6 W (0.924), 775 mV |
| RTX 5090 | `efficiency` | 1717 / 810 | 282.7 @ 336.0 W (0.841) | 283.2 @ 251.5 W (1.126), 690 mV † |
| RTX 5090 | `eco` | 1200 / 810 | — | 197.8 @ 172.1 W (1.149), 680 mV † |
| RTX 5070 Ti | `max` | 2550 / 810 | 169.9 @ 243.0 W (0.699) | 169.3 @ 232.2 W (0.729), 820 mV |
| RTX 5070 Ti | `balanced` | 2392 / 7001 | 159.4 @ 214.7 W (0.743) | 159.8 @ 193.8 W (0.825), 760 mV |
| RTX 5070 Ti | `efficiency` | 2100 / 7001 | 140.2 @ 180.3 W (0.778) | 140.6 @ 157.2 W (0.894), 740 mV |
| RTX 5070 Ti | `eco` | 1800 / 7001 | 121.1 @ 153.5 W (0.789) | 120.6 @ 130.9 W (0.921), 720 mV |
| RTX 5060 Ti | `max` | 2900 / 14001 | 87.8 @ 188.0 W (0.467) | 89.5 @ 140.4 W (0.637), 900 mV at 2600 MHz |
| RTX 5060 Ti | `balanced` | 2450 / 810 | 83.7 @ 138.1 W (0.606) | 83.5 @ 125.5 W (0.665), 900 mV |
| RTX 5060 Ti | `efficiency` | 2300 / 14001 | 78.7 @ 122.0 W (0.645) | 78.8 @ 105.6 W (0.746), 840 mV |
| RTX 5060 Ti | `eco` | 1935 / 810 | 66.0 @ 81.3 W (0.812) | 66.0 @ 67.8 W (0.973), 760 mV |

† Re-measured on the release build (kernel library from the CUDA 12.9.1 builder with the CUDA 13.4
sidecar), 11 Dec 2026, 90 s each. The RTX 5060 Ti rows were measured on 8 GB cards; the 16 GB card uses the same profiles.
`--operands eco` (opt-in) adds a few percent TH/W on the RTX 5070 Ti and 5060 Ti class.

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

## Credits

- [Pearl Research Labs](https://github.com/pearl-research-labs/pearl) for the protocol and its
  reference implementation, which Fabled verifies every share against.
- [OPMiner](https://opminer.dev): the experimental undervolt method (`--undervolt`) started from
  studying their work.
- [Cyberminer](https://github.com/CyberHighPing/Cyberminer): eco v2 operand layout from Cyberminer
  (`--operands eco2`), independently implemented (see THIRD_PARTY_NOTICES.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Please report security problems privately as described
in [SECURITY.md](SECURITY.md).

## Roadmap

- Longer (24 h) soaks and more tested profiles for the RTX 5080, RTX 5070 and 5060 Ti 16 GB.
- More measured profiles per card, and eco operand mode on more cards after soak testing.
- Pearl mainnet FP8 support as soon as the activation parameters are final.
- Explore Grok Build / Grok tools for iterative kernel optimization, automated testing and
  documentation.

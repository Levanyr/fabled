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
> testnets and benchmarking, and mining with it earns nothing. Expect changes.
>
> This page describes the download, `v1.0.0-rc.1`. The source code on `main` is newer in places.

Setup in four steps, hashrates and answers: **[fabledminer.dev](https://fabledminer.dev)**

## Supported GPUs

| GPU | Status | Tested profiles |
|---|---|---|
| RTX 5090 | Supported | `max`, `balanced`, `efficiency` (all also `-uv`) |
| RTX 5070 Ti | Supported | `max`, `balanced`, `efficiency`, `eco` (all also `-uv`) |
| RTX 5060 Ti 16 GB / 8 GB | Supported, measured on 8 GB cards | `max`, `balanced`, `efficiency`, `eco` (`-uv` for `balanced` and `efficiency`) |
| RTX 5080, RTX 5070 | Should work, not tested yet | none yet (mine with your own clocks) |
| RTX PRO 6000 Blackwell | Should work (same die as the 5090), not tested yet | none |
| Other RTX 50 cards, such as the RTX 5060 and laptop cards | Not tried | none |
| RTX 40 / 30 series, Hopper and older | Not supported | — |

The `eco` profile for the RTX 5090 isn't in `v1.0.0-rc.1`. It comes with the next release.

Requirements: 64-bit Linux (x86_64) with glibc 2.35 or newer, such as Ubuntu 22.04, and NVIDIA
driver 575.51 or newer. You don't need to install CUDA.

Not ready yet:

- **Windows and WSL2:** we haven't tested them, so we can't help with them yet.
- **HiveOS:** the package of `v1.0.0-rc.1` doesn't install. See [HiveOS](#hiveos).

## Install

### Release binary (recommended)

Download `fp8-miner` and `fp8-miner.sha256` from the
[Releases](https://github.com/Levanyr/fabled/releases) page, then:

```bash
sha256sum -c fp8-miner.sha256
chmod +x fp8-miner
./fp8-miner selftest --all   # every card should show [PASS]
./fp8-miner bench            # your hashrate, without a pool or an address
```

### Build from source

**You can't build a working miner from source yet.** The Rust code is open source, but the GPU
kernels come as a prebuilt library (`libfabled_kernels.a`, see [Architecture](#architecture)),
and `v1.0.0-rc.1` was released without it. The library comes with a later release. The build
will then work like this:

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

You can already build and test the Rust code without the library and without a GPU:

```bash
cargo test --release --workspace --features fp8-cuda-sys/stub-kernels
```

## Usage

Replace `POOL:PORT` with the address of your pool and `YOUR_ADDRESS` with your Pearl address.
The pool has to accept FP8 (Certificate v4) work. We don't name a pool yet: first one has to
accept a Fabled share on Pearl's main network, and that can only happen after the switch to FP8.

```bash
# Pool mining (TLS). Use stratum+tcp:// if your pool has no TLS
./fp8-miner -o stratum+ssl://POOL:PORT -u YOUR_ADDRESS.rig01

# Preview what a profile would set, without touching the GPU
./fp8-miner mine --profile balanced --print-plan

# Tested profile for your card, at stock voltage. Needs sudo, because it changes clocks
sudo ./fp8-miner -o stratum+ssl://POOL:PORT -u YOUR_ADDRESS.rig01 --profile balanced

# Interactive setup that writes fp8-miner.toml
./fp8-miner init && ./fp8-miner -c fp8-miner.toml
```

Don't use a profile on a card with a monitor plugged in: it locks the memory clock, and with a
screen on that made our RTX 5090 much slower.

Solo mining through a local `pearl-gateway`, multi-pool failover, the TOML config, systemd and
all flags are described in [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

With `--metrics-bind`, the miner serves JSON stats on `http://127.0.0.1:9191/metrics` and
Prometheus metrics on `/metrics/prometheus`.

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

**Not ready yet.** The HiveOS package of `v1.0.0-rc.1` doesn't install: HiveOS stops with
"Unable to install miner", because of the dash in the version number. Please don't use it yet.
We're working on a new package.

## Performance

What the profiles of `v1.0.0-rc.1` do, before the 2 % developer fee. TH/W is hashrate for each
watt. `-uv` is the experimental undervolt.

| GPU | Profile | Stock voltage: TH/s @ W (TH/W) | `-uv`: TH/s @ W (TH/W) |
|---|---|---|---|
| RTX 5090 | `max` | 377.8 @ 518 W (0.73) | 379.8 @ 438 W (0.87) |
| RTX 5090 | `balanced` | 319.2 @ 409 W (0.78) | 318.8 @ 369 W (0.86) |
| RTX 5090 | `efficiency` | 282.5 @ 339 W (0.83) | 282.7 @ 267 W (1.06) |
| RTX 5090 | no profile | 367.6 @ 600 W (0.61) | — |
| RTX 5070 Ti | `max` | 169.2 @ 239 W (0.71) | 169.3 @ 236 W (0.72) |
| RTX 5070 Ti | `balanced` | 159.7 @ 214 W (0.75) | 159.6 @ 189 W (0.85) |
| RTX 5070 Ti | `efficiency` | 139.3 @ 176 W (0.79) | 140.8 @ 152 W (0.92) |
| RTX 5070 Ti | `eco` | 120.7 @ 151 W (0.80) | 120.8 @ 128 W (0.94) |
| RTX 5070 Ti | no profile | 166.8 @ 300 W (0.56) | — |
| RTX 5060 Ti 8 GB | `max` | 91.5 @ 193 W (0.47) | — |
| RTX 5060 Ti 8 GB | `balanced` | not measured | 83.8 @ 129 W (0.65) |
| RTX 5060 Ti 8 GB | `efficiency` | 78.9 @ 122 W (0.65) | 78.8 @ 105 W (0.75) |
| RTX 5060 Ti 8 GB | `eco` | 65.9 @ 82 W (0.80) | — |
| RTX 5060 Ti 8 GB | no profile | 87.8 @ 180 W (0.49) | — |

- **Profiles:** mostly runs of less than a minute on 6 December 2026, on a test build just before
  this release, without a pool and with no screen on. In ten-minute runs on `max`, the
  RTX 5060 Ti 8 GB did 87.8 TH/s.
- **No profile:** one 5-minute run per card at factory settings with `v1.0.0-rc.1`, on 23 December
  2026. Our RTX 5090 has a factory limit of 600 W.
- **Power** is what the card reports, not what you'd measure at the socket.
- **Not measured:** the RTX 5080, the RTX 5070 and the 16 GB RTX 5060 Ti.

Your own card will differ. See yours with `./fp8-miner bench`.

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
  (`--operands eco2`, in the source on `main`, not in `v1.0.0-rc.1`), independently implemented
  (see THIRD_PARTY_NOTICES.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Please report security problems privately as described
in [SECURITY.md](SECURITY.md).

## Roadmap

- Longer (24 h) soaks and more tested profiles for the RTX 5080, RTX 5070 and 5060 Ti 16 GB.
- More measured profiles per card, and eco operand mode on more cards after soak testing.
- Pearl mainnet FP8 support as soon as the activation parameters are final.
- Explore Grok Build / Grok tools for iterative kernel optimization, automated testing and
  documentation.

# Fabled — HiveOS Custom Miner Package

This directory contains the standard HiveOS custom miner integration scripts for **Fabled** (`fp8-miner`, NVIDIA Blackwell `sm_120+` Pearl Certificate v4 FP8 miner).

## Files

- `h-manifest.conf` — HiveOS miner metadata (`CUSTOM_NAME`, `CUSTOM_VERSION`, API port `9191`).
- `h-config.sh` — Renders `/hive/miners/custom/fp8-miner/fp8-miner.conf` from HiveOS Flight Sheet parameters.
- `h-run.sh` — Launches `fp8-miner` with `--metrics-bind 127.0.0.1:9191` and appends logs to `/var/log/miner/custom/fp8-miner.log`.
- `h-stats.sh` — Polls `http://127.0.0.1:9191/metrics` via `curl` + `jq` and exports HiveOS `khs` and `$stats` JSON (per-GPU Pearl TH/s, temperatures, accepted/rejected shares, uptime, and PCI bus numbers).

## Packaging a Portable HiveOS Custom Miner Archive

Most users should take the ready-made `fp8-miner-<version>-hiveos.tar.gz` from the release page.

HiveOS images use Ubuntu 22.04 (`glibc 2.35`) with NVIDIA `575.51+` Blackwell drivers, so a self-built binary must be built on Ubuntu 22.04 (or an equally old glibc), not on a newer distro:

```bash
# On Ubuntu 22.04, with the release kernel library next to its .sha256 manifest:
FP8_KERNELS_PREBUILT=/path/to/libfabled_kernels.a cargo build --release -p fp8-miner
./scripts/package_hiveos.sh --bin target/release/fp8-miner --out-dir dist
```

This produces `dist/fp8-miner-1.0.0-rc.1-hiveos.tar.gz` (and `.sha256`) with top-level folder `fp8-miner/`, `0` dynamic CUDA `.so` dependencies, and `GLIBC <= 2.35`.

## Flight Sheet Setup

1. Create a HiveOS Flight Sheet with **Miner: Custom**.
2. Set **Installation URL** to the hosted `fp8-miner-1.0.0-rc.1-hiveos.tar.gz` URL.
3. Set **Miner name**: `fp8-miner`.
4. Set **Pool URL**: e.g. `stratum+ssl://pool.peryn.ai:3443`.
5. Set **Wallet and worker template**: `%WAL%.%WORKER_NAME%`.
6. Set **Pass**: `x` (or pool options).
7. Optional **Extra config arguments**:
   - `--preset max` or `--preset efficiency`
   - `--autotune` (opt-in: apply saved per-GPU V/f frontier profiles and closed-loop V/f backoff within autotune's limits; without it your clocks and offsets are applied as set)
   - `--max-temp-c 80`
   - *(Note: the dev fee is fixed at `2 %` in public release builds; do not pass `--no-dev-fee` or `--dev-fee` in Extra config arguments.)*

## Prometheus Scraping

In addition to HiveOS JSON telemetry (`/metrics`), `fp8-miner` exposes Prometheus 0.0.4 metrics on `http://127.0.0.1:9191/metrics/prometheus`.

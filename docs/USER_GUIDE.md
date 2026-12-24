# Fabled — User Guide (`v1.0.0-rc.1`)

**Fabled** is a 100% GPU-resident **Pearl (PRL) Certificate v4 / PIP-3 FP8** miner built specifically for **NVIDIA consumer and workstation Blackwell (`sm_120` / `sm_120a`)** GPUs.

> This guide is for the download, `v1.0.0-rc.1`. A few options exist only in the newer source code on `main`; they are marked "not in `v1.0.0-rc.1`". Pearl hasn't switched to FP8 yet, so mining earns nothing today. Shorter steps for beginners: [fabledminer.dev/setup](https://fabledminer.dev/setup).

---

## 1. Hardware & Software Requirements

### Supported GPUs (Blackwell `sm_120` / `sm_120a` ONLY)

Fabled executes Blackwell's native 5th-generation Tensor Core block-scaled FP8 instruction (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` / `QMMA.SF`) paired with CTA-scoped Tensor Memory Accelerator (TMA) bulk loads (`cp.async.bulk.tensor.2d.shared::cta.global.tile`).

| GPU Family | Compute Capability | Status | Default SKU Profile (Max / Balanced) | Efficiency Profile (`--preset efficiency`) | XBAR Knee Band (`P3` vs `P1`) |
|---|---:|---|---|---|---|
| **RTX 5090** (RTX PRO 6000 Blackwell: should work, not tested yet) | `sm_120f` (`12.0`) | **Supported** | `rtx5090` (`4096x10880x5120`, `swz=5`, `96 MiB` L2, `8.00` waves) | `3840x13056x4096` (`swz=6`, `9.00` waves) | `1,350–2,160 MHz` (`P3=7,001`) |
| **RTX 5080** | `sm_120f` (`12.0`) | Should work, not tested yet | `rtx5080` (`3072x7168x5120`, `swz=7`, `64 MiB` L2, `8.00` waves) | `2048x8064x4608` (`swz=9`, `6.00` waves) | `1,500–2,400 MHz` (`P3=7,501`) |
| **RTX 5070 Ti** | `sm_120f` (`12.0`) | **Supported** | `rtx5070ti` (`2560x5376x5120`, `swz=7`, `48 MiB` L2, `6.00` waves) | `1792x6400x4608` (`swz=10`, `5.00` waves) | `1,500–2,340 MHz` |
| **RTX 5070** | `sm_120f` (`12.0`) | Should work, not tested yet | `rtx5070` (`2048x5376x5120`, `swz=6`, `48 MiB` L2, `7.00` waves) | `1536x6144x4608` (`swz=8`, `6.00` waves) | `1,500–2,460 MHz` |
| **RTX 5060 Ti 16 GB / 8 GB** | `sm_120f` (`12.0`) | **Supported** (measured on 8 GB cards) | `rtx5060ti_16gb` / `rtx5060ti_8gb` (`1536x3840x5120`, `swz=6`, `32 MiB` L2, `5.00` waves) | `1536x4608x4096` (`swz=6`, `6.00` waves) | `1,500–2,400 MHz` |
| RTX 40-series (Ada `sm_89`), RTX 30-series (Ampere `sm_86`), Hopper (`sm_90`) | `< 12.0` | **Not Supported** | Missing `sm_120` `kind::mxf8f6f4` `QMMA.SF` hardware | — | — |

> **Mixed-GPU & 8 GB / PCIe x1 Riser Support:** All 6 consumer Blackwell SKU profiles are embedded and dispatched automatically by each card's `(SM, L2, VRAM)` hardware signature, so mixed rigs (including RTX 5060 Ti 16 GB vs. 8 GB) get SM-exact zero-tail-wave geometries automatically. All GPU state is allocated in one 256B-aligned VRAM arena (`~46–155 MiB` static VRAM, **0 B** C-matrix VRAM, **0 B** steady-state PCIe traffic), so PCIe x1 risers and 8 GB GPUs run at full speed.

### Operating System & Driver Requirements

- **Linux (`x86_64`):** glibc `2.35` or newer, such as Ubuntu 22.04, and NVIDIA driver `575.51` or newer. RTX 50 cards need the driver with open kernel modules. You don't need to install CUDA or Rust.
- **Windows and WSL2:** not tested yet, so we can't help with them.
- **HiveOS:** the package of `v1.0.0-rc.1` doesn't install yet (see [HiveOS](#hiveos)).
- **macOS:** not supported.

---

## 2. Two-Minute Quickstart

### Download the Miner

Download `fp8-miner` and `fp8-miner.sha256` from the [Releases](https://github.com/Levanyr/fabled/releases) page, then:

```bash
sha256sum -c fp8-miner.sha256
chmod +x fp8-miner
```

You can't build a working miner from source yet: `v1.0.0-rc.1` was released without the kernel library (`libfabled_kernels.a`) that the build needs. It comes with a later release. See [Build from source](../README.md#build-from-source).

### Step 1 — Run the Hardware 0-ULP Self-Test (Mandatory Before Mining)

Validate native `sm_120a` `QMMA.SF` bit-exact parity against Pearl's upstream `Device::B200` verifier, `16x32` & `4x128` Certificate v4 openings, and NVML PCI-Bus-ID binding:

```bash
./fp8-miner selftest --all
```

Every GPU should print `[PASS]` with 0-ULP checksum parity and verified `16x32` / `4x128` hits.

### Step 2 — Start Mining in One Line (or via the 30-Second Wizard)

**Option A — 1-line CLI (implicit `mine`):**

```bash
./fp8-miner \
  -o stratum+ssl://POOL:PORT \
  -u YOUR_PRL_WALLET.rig01
```

**Option B — Interactive `fp8-miner init` wizard (`fp8-miner.toml`):**

```bash
./fp8-miner init
./fp8-miner -c fp8-miner.toml
```

Need a non-interactive config for provisioning scripts?

```bash
./fp8-miner init --non-interactive \
  --output fp8-miner.toml \
  -o stratum+ssl://POOL:PORT \
  --failover-pool stratum+ssl://BACKUP:PORT \
  -u YOUR_PRL_WALLET.rig01 \
  --preset balanced
```

---

## 3. Pool & Solo Examples

Fabled's full-duplex Stratum v4 actor natively supports TLS (`rustls` + `webpki-roots`), automatic `zstd` (`plain_proof_zst`) / `gzip` (`v2`) / `plain` proof negotiation, `mining.set_target` / `mining.set_difficulty` VarDiff updates, `SO_KEEPALIVE`, stall detection (`--stratum-stall-secs 450`), exponential reconnect backoff, and automatic 10-minute primary-pool recovery.

Replace `POOL:PORT` with the address from your pool's own site. The pool has to accept FP8 (Certificate v4) work. We don't name a pool yet: first one has to accept a Fabled share on Pearl's main network, and that can only happen after the switch to FP8.

### Pool with TLS

```bash
fp8-miner -o stratum+ssl://POOL:PORT -u YOUR_PRL_WALLET.rig01
```

### Pool without TLS

```bash
fp8-miner -o stratum+tcp://POOL:PORT -u YOUR_PRL_WALLET.rig01
```

### Pool with its Own Certificate (SPKI Pin)

```bash
fp8-miner \
  -o stratum+ssl://POOL:PORT \
  --tls-spki-pin YOUR_BASE64_SHA256_SPKI_PIN \
  -u YOUR_PRL_WALLET.rig01
```

### Multi-Pool Failover (Automatic Primary Recovery)

Pass comma-separated or repeated `-o` flags (primary first, backup second):

```bash
fp8-miner \
  -o stratum+ssl://POOL:PORT,stratum+ssl://BACKUP:PORT \
  -u YOUR_PRL_WALLET.rig01
```

### Solo Mining (`pearl-gateway` via TCP or Unix Socket)

Endpoint schemes `tcp://` and `unix://` are auto-detected as `pearl-gateway` solo RPC (maintaining Pearl's `STATE_WINDOW_DEPTH = 4` ancestor cache for zero-`B`-rebuild job updates):

```bash
# TCP gateway
fp8-miner -o tcp://127.0.0.1:18332 --preset max --metrics-bind 127.0.0.1:9191

# Local Unix domain socket
fp8-miner -o unix:///run/pearl/gateway.sock --preset max
```

The same two endpoints also mine on a pool through `pearl-gateway` in **pool mode** (Pearl PR #541): the gateway speaks classic Stratum v1 to the pool, hands the miner the pool's share target and the cert-v4 ancestor headers, proves each share and submits the ZK certificate. Fabled mines to that share target and verifies every proof against it before submitting. Pools that only speak this classic dialect (positional `mining.notify`, ZK-certificate shares) cannot be used with a direct `stratum+tcp://` URL, because the certificate needs the gateway's prover; the miner says so when it sees such a notify.

Through the gateway, the share counter reads `queued`, not `acc`: the gateway answers once a proof is queued, then proves it and sends it to the pool, and the pool's verdict never comes back to the miner. A `gateway queue full` drop (counted under `drop`) means ZK proving is behind the share rate; raise `POOL_DIFFICULTY`. If the gateway has no job for 3 polls in a row (for example while it reconnects to the pool), the GPUs pause until work returns.

---

## 4. Unified Configuration (`fp8-miner.toml`)

`fp8-miner -c fp8-miner.toml` loads a single unified config file (and remains backwards-compatible with legacy SKU files such as `-c configs/rtx5090.toml`). CLI flags always take precedence over TOML values.

```toml
[miner]
preset = "balanced"        # auto | desktop | balanced | max | efficiency
tile = "16x32"             # 16x32 (default, 2.75x smaller proofs) | 4x128 (fallback)
batch_rounds = 32          # CUDA Graph rounds per burst (default 32, up to 64)
ramp_secs = 3              # soft-start duty ramp (seconds); 0 disables
log_interval_secs = 30
auto_yield = "throttle"    # off | throttle | release (for display-active desktop GPU 0)
yield_share = 10           # duty-cycle % when auto_yield = "throttle" triggers
yield_resume_secs = 15     # cooldown after external 3D/AI app exits
vram_reserve_mb = 512      # minimum free VRAM headroom
sdc_canary_mins = 10       # Layer B SDC canary interval (default 10; 0 disables both periodic canary layers)
autotune = false           # opt-in: saved V/f presets, V/f backoff and autotune's limits (§6)
power_save = false         # opt-in: GDDR7 at P3 while the display is off (--power-save, §6)
# Optional: switch LACT profiles instead of direct NVML locks (both or neither, local TOML only)
# power_save_on_cmd = ["lact", "cli", "profile", "set", "FP8 Efficiency"]
# power_save_off_cmd = ["lact", "cli", "profile", "set", "UV | OC"]

[fee]
percent = 2.0              # Fixed at 2 % in public release builds

[metrics]
bind = "127.0.0.1:9191"    # exposes GET /metrics (JSON) and GET /health

[[pools]]
url = "stratum+ssl://POOL:PORT"
wallet = "YOUR_PRL_WALLET"
worker = "rig01"
pass = "x"
proof_encoding = "auto"    # auto | plain | gzip | zstd
tls_insecure = false

[[pools]]
url = "stratum+ssl://BACKUP:PORT"
wallet = "YOUR_PRL_WALLET"
worker = "rig01"
pass = "x"

# GPUs are matched strictly by canonical PCI Bus ID first (safe on mixed-GPU rigs!).
[[gpus]]
pci_bus_id = "00000000:01:00.0"
device = 0
enabled = true
gpu_share = 100            # 1..=100 duty cycle (%)
yield_ms = 1               # inter-burst host sleep (0 on headless rigs)
max_temp_c = 84.0          # linear derate starts at max_temp_c - 8 C
# Optional NVML overrides (requires root; RAII restored on exit).
# Without autotune these are applied exactly as written (no limits, no clamps):
# power_limit_w = 450
# core_clock_mhz = 2100
# full_clock_lock = true   # write core_clock_mhz as a full lock (min = max), not a cap
# core_offset_mhz = 600
# mem_clock_mhz = 7001
```

---

## 5. Deployment Guides

### Linux `systemd` (24/7 Unattended Rigs)

> We haven't tested this service in long runs yet. Try it while you can watch the rig.

Fabled installs a strict two-tier fault isolation model:
- **Tier 1 (recoverable VRAM / transient errors):** drops the arena first (`Option<GpuPipeline>`, never doubling VRAM), backs off `2s -> 4s -> 8s -> 30s`, and steps down geometry through the VRAM fallback ladder on `rc == -3`.
- **Tier 2 (sticky CUDA `700`/`719`/`46`, `NVML_ERROR_GPU_IS_LOST`, deadlocked heartbeat, or, with autotune on, an SDC canary fault that the closed-loop V/f backoff cannot recover):** drains healthy GPUs cleanly and exits with **`42` (`EX_GPU_FATAL`)**. Without autotune an SDC canary fault is logged and counted, your tune is left as configured, mining continues and the canary is re-run at its normal cadence (bad shares never leave the miner: every hit is CPU-verified before it is submitted).

Install the release binary, hardened config (`0600`), and unit file from `scripts/fp8-miner.service`:

```bash
sudo install -m 755 fp8-miner /usr/local/bin/fp8-miner
sudo install -d -m 750 /etc/fp8-miner
sudo install -m 600 fp8-miner.toml /etc/fp8-miner/fp8-miner.toml
sudo install -m 644 scripts/fp8-miner.service /etc/systemd/system/fp8-miner.service
sudo systemctl daemon-reload
sudo systemctl enable --now fp8-miner.service
journalctl -u fp8-miner.service -f
```

`fp8-miner init` creates `fp8-miner.toml` with `0600` permissions on Unix and refuses to overwrite an existing file unless `--force` is passed. `Restart=always` + `RestartForceExitStatus=42` with `StartLimitBurst=5` guarantees clean recovery on sticky GPU faults without tight crash loops.

### HiveOS

**Not ready yet.** The HiveOS package of `v1.0.0-rc.1` doesn't install: HiveOS stops with "Unable to install miner", because of the dash in the version number. Please don't use it yet. We're working on a new package. The scripts for it are in `hiveos/`.

### Notes for Any Rig

- The release binary links `cudart_static` and lazily `dlopen`s `libcuda`, `libnvidia-ml`, and `libcublasLt` (**0** CUDA/cuBLAS shared-library dependencies).
- Use `CUDA_DEVICE_ORDER=PCI_BUS_ID` in the environment (Fabled also binds NVML strictly by PCI Bus ID internally).
- Metrics endpoints: JSON at `http://127.0.0.1:9191/metrics` and Prometheus text format at `http://127.0.0.1:9191/metrics/prometheus`. Remember to divide `TFLOP/s` by `2` when reporting Pearl consensus `TH/s`.

### Windows and WSL2

We haven't tested Fabled on Windows or in WSL2 yet, so we have no steps for them.

---

## 6. Understanding `TFLOP/s` vs Pearl `TH/s` & Maximizing Efficiency (`TH/W`)

### Units: GPU `TFLOP/s` vs Pool `TH/s`

- One FP8 matrix-multiply round executes **$2 \times M \times N \times K$** floating-point operations (1 multiply + 1 add per MAC):
  $$\text{GPU TFLOP/s} = \frac{2MNK}{t_{\text{round}} \times 10^{12}}$$
- Pearl Certificate v4 pools and consensus count **MACs ($MNK$)** as hashes, so:
  $$\text{Pearl TH/s} = \frac{\text{GPU TFLOP/s}}{2}$$
- **Lottery tile equivalence:** Both `16x32` (default) and `4x128` have identical tile area (`h * w = 512`), giving identical ticket weight per MAC, while `16x32` reduces raw opening payload size by **2.75×** (`661 KiB -> 241 KiB` at `K = 4096`), speeding up compression, network transmission, and Plonky2 proving.

### Verified `v1.0.0-rc.1` Operating Points (Mirrored ABBA)

Measured on the portable `v1.0.0-rc.1` RC binary (`8440332`, CUDA 12.9.1 + CUDA 13.4 `frag256x128_v2` sidecar, driver `620.70.06`, DPMS-off / headless, 0-ULP `zk-pow` v4 verified, `0` Xids; full per-card details in [Tested Profiles (`--profile`)](#tested-profiles---profile)):

| Card | Profile (`--profile`) | SM Clock | Memory | Stock (Pearl `TH/s` @ `W` = `TH/W`) | Opt-In `-uv` (Pearl `TH/s` @ `W` = `TH/W`) |
|---|---|---:|---:|---|---|
| **RTX 5090** | `max` / `max-uv`\* | `2,310–2,314 MHz` | `810 MHz` | `377.78 @ 517.8 W (0.7297)` | **`379.75 @ 437.8 W (0.8674)`** (`780 mV`) |
| **RTX 5090** | `balanced` / `balanced-uv` | `1,935 MHz` | `810 MHz` | `319.23 @ 408.9 W (0.7807)` | **`318.77 @ 368.6 W (0.8649)`** (`795 mV`) |
| **RTX 5090** | `efficiency` / `efficiency-uv`\* | `1,710 MHz` | `810 MHz` | `282.45 @ 339.2 W (0.8327)` | **`282.72 @ 266.5 W (1.0609)`** (`715 mV`) |
| **RTX 5070 Ti** | `balanced` / `balanced-uv` | `2,377–2,378 MHz` | `7,001 MHz` | `159.67 @ 214.2 W (0.7455)` | **`159.59 @ 188.7 W (0.8461)`** (`760 mV`) |
| **RTX 5070 Ti** | `eco` / `eco-uv` | `1,792 MHz` | `7,001 MHz` | `120.66 @ 150.9 W (0.8001)` | **`120.77 @ 127.9 W (0.9447)`** (`720 mV`) |
| **RTX 5060 Ti 8 GB** | `efficiency` / `efficiency-uv` | `2,295 MHz` | `14,001 MHz` | `78.86 @ 121.5 W (0.6493)` | **`78.78 @ 105.1 W (0.7501)`** (`840 mV`) |
| **RTX 5060 Ti 8 GB** | `eco` (stock only) | `1,924 MHz` | `810 MHz` | **`65.88 @ 82.4 W (0.7998)`** | — |

*\* Short soak only (`< 10 min`) in `v1.0.0-rc.1`. Portable CUDA 12.9.1 + CUDA 13.4 sidecar matches native CUDA 13.4 within `-0.27 % TH/s` / `-0.04 % TH/W` on RTX 5090 `balanced`.*

**Shape at memory 810 on other cards (2026-12-05, s11, internal test notes).** With no SKU config
file, `mine` follows the memory clock the card actually runs, whoever set it (a profile, `--mem-clock-mhz`, autotune, LACT,
Afterburner, HiveOS); it never changes a clock. At or below `2,000 MHz` it mines the L2-fit shape of that card, at
`2,500 MHz` and above the default shape; in between it keeps the current one. The clock is sampled while mining
(every 15 s, two samples in a row, at least 60 s between switches) and a switch rebuilds the pipeline once, with a
`Shape: memory at ... ->` log line. A `--mem-clock-mhz` at or below `2,000` starts on the L2-fit shape directly.

| Card | L2-fit shape (memory 810) | s11 vs the previous 810 shape |
|---|---|---|
| RTX 5090 | `3840x13056x4096` swz 6 (already used with every preset) | - |
| RTX 5070 Ti | `2048x8960x3072` swz 10 | `+0.16 %` TH/s, `+0.29 %` TH/W (0.876 at 2,392 MHz + 740 mV), abort 1.07 ms |
| RTX 5060 Ti 8 / 16 GB | `1536x8448x2304` swz 6 | `-0.04 %` TH/s, `+0.52 %` TH/W, abort 1.73 -> 1.13 ms |
| RTX 5080, RTX 5070 | none yet (default shape) | not measured |

At full memory these shapes trade TH/s for TH/W, so Max and Balanced keep their shapes.

**Current RTX 5090 operating points (M3, 2026-12-01, M0 kernel, LACT `Default` + NVML offset, mirrored 40 s
runs, every run `VERIFIED`; internal test notes F1 / F3).** All use the L2-resident
shape `3840x13056x4096` (swizzle 6), which `mine` now uses on the RTX 5090 with every preset when no SKU config file
is given (`-c configs/rtx5090.toml` keeps that file's `4096x10880x5120`), and memory locked at `810 MHz` under a full
SM lock:

| Profile | SM lock (min = max) | Memory | Offset | Pearl `TH/s` | Power | Pearl `TH/W` |
|---|---:|---:|---:|---:|---:|---:|
| Max | `2,340 MHz` (never binds; delivers ~`2,315`) | `810` | `+1000` | `376.69` | `523.0 W` | `0.720` |
| Balanced | `1,942 MHz` | `810` | `+900` | `319.50` | `410.7 W` | `0.778` |
| Balanced | `1,942 MHz` | `810` | `+1000` | `314.57` | `397.2 W` | `0.792` |
| Efficiency | `1,717 MHz` | `810` | `+1000` | `282.71` | `342.0 W` | `0.827` |
| 1,200 MHz (no profile of `v1.0.0-rc.1`) | `1,200 MHz` | `810` | `+800` | `197.78` | `226.8 W` | `0.872` |

These are tunes you apply yourself (without autotune the miner writes exactly what you configure), for example
Balanced on GPU 0 as root:

```toml
[[gpus]]
device = 0
core_clock_mhz = 1942
full_clock_lock = true     # full lock: memory below P1 needs it (OQ-027)
mem_clock_mhz = 810
core_offset_mhz = 900      # measured on one RTX 5090; check your card (autotune --vf-frontier --widen)
```

The `+900` / `+1000` offsets soaked bit-exact on one card; they are not limits autotune applies. With
`--autotune` the offset stays capped at `+210 MHz` (or the `+800` widened cap of a saved, SDC-qualified profile), and
the memory lock passes autotune's floor because the shape is L2-resident under a full lock. The miner switches memory
in the OQ-032 order (offset `0`, SM cap, memory, full lock, offset last). With memory free the old shape and the
L2-resident shape mine the same TH/s (Max `-0.17 %` / `+0.1 %` across two sessions; Balanced `-0.35 %` TH/s and
`+1.1 %` TH/W).

The table is `bench-pipeline` (back-to-back bursts). In `mine`, `--preset balanced` (and `auto` with a display on or
unknown) sleeps `yield_ms = 1` after every burst and runs one burst at a time, so the fleet line's wall TF/s sits about
`5 %` under burst TF/s: a 32-round burst on `3840x13056x4096` takes about `21 ms` at `628 TF/s`, plus about `1.1 ms`
of sleep and turnaround (`597` vs `628` TF/s measured 2026-12-01). That is the desktop-friendly preset, not a
regression; the shorter rounds of the L2-resident shape make the fixed gap about `0.5` points larger than on the old
shape. On a headless rig use the Balanced clocks with `--yield-ms 0` (or `--yield-on-load`, which keeps the 2-deep
queue unless another GPU load shows up), or `--preset max`.

### Why Memory P-States Matter on Blackwell FP8 (`P1` vs `P3` vs `P5`)

On consumer Blackwell (`GB202`), locking memory P-states directly scales the physical **L2/XBAR crossbar clock** (`lts__cycles_elapsed.avg.per_second`), even when the working set fits inside `< 50%` of L2:
> **Update 2026-11-30 (measured, internal test notes):** the L2/XBAR drop below comes from
> locking memory **without a full SM clock lock** (min = max, `nvidia-smi -lgc X,X`). A max-clock cap (`-lgc 210,X`,
> or a LACT max clock) does not count as a lock. With a full SM lock the L2 runs at about `0.9x` the SM clock at any
> memory clock: `P3` and `810 MHz` then cost no TH/s on an L2-resident shape, and `P3` at a locked `1,942 MHz` on the
> default shape gave `-0.01 %` TH/s and `+1.4 %` TH/W. Autotune and `--power-save` now write a full SM lock
> whenever they lock memory; `mine` without autotune warns when your memory lock comes without one. The tables below
> were measured with caps and are kept for the record.

- **`P5` (`810 MHz`):** Without a full SM lock, clamps the physical L2/XBAR clock by **`-60.5%`** (`2.240 GHz -> 0.885 GHz`), capping throughput even on `< 50%`-L2 shapes. With a full SM lock it costs no TH/s on an L2-resident shape (see the update above). This is performance information, not a rule: `mine` applies a `P5` lock if you set one; autotune never picks one.
- **`P3` (`7,001 MHz`):** Reduces XBAR/memory power by `~5–10 W` for headless efficiency rigs paired with a **`~1,375–1,725 MHz` SM clock cap** (never lock memory clocks on display-active GPUs).
- **`P1` (`13,801 MHz` unlocked):** Keeps the L2/XBAR crossbar at full `2.24 GHz`, unlocking **`724+ TFLOP/s` (`362+ Pearl TH/s`)** sustained at `600 W` and **`598 TFLOP/s` (`299 Pearl TH/s`)** at `436 W` (`FP8 Balanced`) with zero display risk. Above the `P3` knee, `P1` is the right memory state: in the 2026-11-28 same-session P0 matrix (see the `--power-save` section), `P3` at `~1,942 MHz` cost `-8.5%` Pearl TH/s for only `+1.6%` TH/W (`P1` drew `~44 W` more), and uncapped `P3` lost `-18.6%` TH/s and `-24%` TH/W, making `P1` ideal for both desktop and headless `Balanced` / `Max` profiles.

### `--power-save` (display-off P3)

`--power-save` (TOML `[miner].power_save = true`) holds a GPU's GDDR7 clock at `P3` while its
display is off and gives `P1` back as soon as it is not. With a miner-applied `--core-clock-mhz`, the direct NVML
route holds that clock as a full lock (min = max) while `P3` is held and returns it to a cap on
release, which avoids the L2 drop (update 2026-11-30, see above; the 2026-11-28 table below was
measured with caps). Under a cap `P3` only pays at about `1,717 MHz` on an RTX 5090; at
`1,942 MHz` and uncapped it costs far more TH/s than it saves in watts (2026-11-28 table below).
Those losses come from the cap, not from `P3`: under a full SM lock `P3` cost `0.00 %` TH/s at a
locked `1,942 MHz` (`+1.4 %` TH/W) and `-0.01 %` at `2,310 MHz` (`+1.3 %` TH/W), and on the
L2-resident shape even `810 MHz` costs `-0.03..-0.38 %` TH/s (2026-12-01 M3,
internal test notes F1). The direct NVML route is restricted to
those cases.

**Measured (2026-11-28, RTX 5090, driver `620.70.06`).** One session, display off, `P1` vs.
`P3` (`7,001 MHz`) in mirrored `P1 P3 P3 P1` pairs (2 runs per arm), `12,000` rounds per run,
TH/s from the miner and watts from an external `5 Hz` NVML sampler. SM clock and power come from
the LACT profiles `FP8 Efficiency` (`400 W`, `1,725 MHz` max), `FP8 Balanced` (`500 W`,
`1,950 MHz` max) and `FP8 Max` (`600 W`, no clock cap).

| SM clock | Shape | P1 TH/s | P3 TH/s | TH/s change | P1 W | P3 W | P1 TH/W | P3 TH/W | TH/W change |
|---|---|---|---|---|---|---|---|---|---|
| ~1,717 MHz (FP8 Efficiency, 400 W) | `4096x10880x5120` | `275.48` | `274.82` | `-0.24 %` | `368.9` | `361.2` | `0.7468` | `0.7609` | `+1.88 %` |
| ~1,717 MHz (FP8 Efficiency, 400 W) | `3840x13056x4096` | `274.73` | `273.44` | `-0.47 %` | `363.6` | `354.2` | `0.7556` | `0.7720` | `+2.17 %` |
| ~1,942 MHz (FP8 Balanced, 500 W) | `4096x10880x5120` | `315.50` | `288.76` | `-8.47 %` | `446.8` | `402.6` | `0.7061` | `0.7173` | `+1.58 %` |
| ~1,942 MHz (FP8 Balanced, 500 W) | `3840x13056x4096` | `314.07` | `286.49` | `-8.78 %` | `440.4` | `395.2` | `0.7131` | `0.7249` | `+1.65 %` |
| uncapped (FP8 Max, 600 W) | `4096x10880x5120` | `365.55` | `297.51` | `-18.61 %` | `561.2` | `600.0` | `0.6514` | `0.4959` | `-23.88 %` |
| uncapped (FP8 Max, 600 W) | `3840x13056x4096` | `365.23` | `297.97` | `-18.42 %` | `556.0` | `600.0` | `0.6569` | `0.4966` | `-24.39 %` |

Uncapped, `P3` is worse in every way: the SM clock boosts to about `2,975 MHz` and pins the
`600 W` cap while starved by the halved L2/XBAR clock (`57.5 %` of peak per MHz vs. `92.4 %` at
`P1`). Decision rule (Q5), fixed before the run: if `P3` alone gains less than `1.0 %` TH/W, or
loses more than `0.3 %` TH/s without a commensurate gain, at `1,942 MHz` / uncapped, restrict
the direct NVML route. Outcome: **restrict** (`1,942 MHz`: `+1.6 %` TH/W for `-8.5 %` TH/s;
uncapped: `-18.6 %` TH/s and `-24 %` TH/W). At `~1,717 MHz` `P3` passes (`+1.9-2.2 %` TH/W for
`-0.2-0.5 %` TH/s).

**When the direct route arms.** Without hooks, `--power-save` arms a GPU only when one of these
holds; otherwise the GPU shows `power_save_state = refused` for the run, with one log line and
the reason in `power_save_reason`:
- `--preset efficiency` (or `[miner].preset = "efficiency"`) is in effect, or
- a core clock is set (`--core-clock-mhz` / `core_clock_mhz`, with or without `--full-clock-lock`,
  or a saved autotune profile) and the GPU mines an L2-resident shape (every preset on the
  RTX 5090 without a SKU config file, `--preset efficiency` on the other cards), at any preset.
  The direct route holds that clock as a full lock while `P3` is held, which is where `P3` was
  measured free; the read-back guard below then allows the SM clock up to that clock, or
- the GPU's core clock is locked at or below the `[xbar].knee_sm_clock_mhz` that
  `fp8-miner autotune --xbar-crossover --save-vf-profile` measured and saved for that GPU in
  `vf_<pci>.toml`. A saved knee without a core clock lock, or with a lock above the knee, does
  not count.

Refused: no core clock (`P3` under no lock drops the L2 clock, OQ-027), or a shape that streams
`B` from VRAM (for example `-c configs/rtx5090.toml`'s `4096x10880x5120`), unless the knee rule
applies. The refusal message cites these measurements.

This only gates the miner's own automatic `P3` switch: your configured power limit, clocks,
offset and memory lock are applied exactly as written either way (no autotune = no limits). The
hook route is never restricted, since your on/off profiles set the SM clock and power limit
together with the memory clock (for example LACT `FP8 Efficiency`).

**Read-back SM-clock guard.** `--preset efficiency` changes the GEMM shape, not the SM clock,
and a core-clock cap set outside the miner (a LACT profile, for example) is not visible to it
up front, so the miner checks the clock it actually measures. On the direct route, about `1.5 s`
after each `P3` lock it takes the median SM clock seen since the lock; if that is above the
`P3` ceiling, it releases the lock (retried until confirmed, like any release) and the GPU
shows `power_save_state = refused` for the rest of the run, with one log line and the reason
(for example `SM clock 2,974 MHz is above the P3 ceiling of 1,800 MHz (default): P3 there loses
TH/s and TH/W ...; cap the core clock (e.g. the FP8 Efficiency profile) or use hooks`). While
`P3` is held, an SM clock above the ceiling for `10 s` continuously (a later LACT profile
switch, say) does the same; a shorter boost blip is ignored. The ceiling is the GPU's saved
`[xbar].knee_sm_clock_mhz` if `vf_<pci>.toml` has one, otherwise `1,800 MHz`: between the
measured paying point (`~1,717 MHz`, `+1.9-2.2 %` TH/W) and the losing one (`~1,942 MHz`,
`-8.5 %` TH/s); uncapped (`~2,975 MHz`) is far past it. On the hook route the miner never
releases on its own (your hook profile owns the clocks); it logs one warning per lock when the
read-back SM clock is above the ceiling. Like the Q5 gate, this governs only the miner's own
optional `P3` switch; your configured clocks and memory lock are never changed.

**Timing.** The display must report off (`display_active = false`) continuously for `8 s` of
wall clock before the lock is taken, so a DisplayPort 2.1 / DSC connector bounce (about
`1.7 s`) or a display that is only blanking never triggers it. While the lock is held the
display is checked every second, so a waking monitor is released within about `1-2 s`. An
unknown display state counts as on. A release that fails (for example during a link retrain)
is retried on every poll until it succeeds.

**Safety.** After every switch the miner runs a Layer A all-SM canary. If a canary fails while
`P3` is held, the lock is released and power-save is turned off for the rest of the run, with
or without autotune (it is the miner's own change; your configured tune is never touched).

**Two routes.**
- **Direct NVML** (default; HiveOS and the shipped root systemd unit): the miner calls
  `nvmlDeviceSetMemoryLockedClocks`. This needs **root**: a non-root user with ambient
  `CAP_SYS_ADMIN` (systemd `AmbientCapabilities=CAP_SYS_ADMIN`) is refused too, by NVML
  (`rc=4`) and by `nvidia-smi -lmc` alike (measured on driver `620.70.06`). When refused, the
  miner logs it once and the GPU shows `power_save_state = refused`. Run as root (HiveOS, or the
  shipped `scripts/fp8-miner.service` with `User=` left commented out), or use the hooks.
  For reference, NVML reports a memory clock offset range of `-2,000..+6,000 MHz` (and a
  graphics offset range of `-1,000..+1,000 MHz`) at `P0` / `P2` / `P3` on that RTX 5090.
  Each lock and release runs at core offset `0` (OQ-032, see the autotune section): the
  miner reads the NVML core offset (your tune's or one set outside the miner), sets it to `0`,
  turns a full SM lock into the cap, switches memory, locks the SM clock again while `P3` is
  held, and writes the offset back. If the offset cannot be read or set to `0`, the memory
  clock is not switched and the step is retried like any failed lock or release. It never
  writes a memory clock offset, and a LACT curve (which NVML reads as `0`) is never written.
- **Command hooks** (desktops, LACT): set both keys in `[miner]`. The miner then never writes
  the memory clock itself; it runs your commands instead. While mining it does not change the
  offset around them, so your hook profiles should switch memory at a core offset of `0` and
  without a full SM lock (OQ-032); on exit the miner sets an NVML offset to `0` (and a full SM
  lock to a cap) before it runs `power_save_off_cmd`.

```toml
[miner]
power_save = true
power_save_on_cmd = ["lact", "cli", "profile", "set", "FP8 Efficiency"]
power_save_off_cmd = ["lact", "cli", "profile", "set", "UV | OC"]
```

The hooks are argv lists run directly (no shell), with stdin and stdout closed, a strict `5 s`
timeout (the whole process group is killed after that), and these variables set:
`FP8_POWER_SAVE_ACTION` (`on` / `off`), `FP8_POWER_SAVE_GPU`, `FP8_POWER_SAVE_PCI_BUS_ID`,
`FP8_POWER_SAVE_MEM_MHZ`. They run on their own thread, so a hung `lactd` never delays the
thermal governor. A failed or timed-out off command is retried every poll; a failed on command
is retried after `30 s`, doubling to `10 min`, and if it may have half-applied the off command
runs first. About `1.5 s` after each switch the miner reads the memory and SM clocks back and
logs a mismatch; it also warns once if the memory clock drifts while held (another tool
re-applied a profile). Both keys or neither: a config with one, or with an empty list, fails
to load. They can only come from the local TOML (no CLI flag, pool or HTTP endpoint can set
them), and the miner warns if that file is writable by group or others. LACT profiles are
global, so on a multi-GPU rig use per-GPU scripts that read `FP8_POWER_SAVE_PCI_BUS_ID`.

**LACT guardrails** (needed for the hook route to behave):
- Disable automatic profile switching while mining: `lact cli profile auto-switch disable`.
  Otherwise `lactd` can silently re-apply another profile (process or GameMode rules, resume,
  config file edits).
- The `FP8 Efficiency` profile should set the memory offset (`mem_clock_offsets`) to `0`, and
  `UV | OC` should not set min/max memory clocks: an NVML memory lock combined with a memory
  offset triggered a Blackwell firmware power-arbiter throttle in LACT issue #1128 (about
  `-142 W`, `-16 %` performance).
- Use the hooks rather than direct NVML alongside LACT, so there is one writer of the clocks.
- Your user must be in `lactd`'s `admin_group` (or be its `admin_user`) in
  `/etc/lact/config.yaml` to use `/run/lactd.sock`.

**Exit.** On exit, on a quarantined GPU and on a second Ctrl-C, the miner releases the lock
only on GPUs where it holds it: an NVML reset on the direct route, `power_save_off_cmd` on the
hook route, both at core offset `0` with the SM clock capped (OQ-032), the offset put back
after. If the display stayed on all run, or NVML refused, nothing is touched, so a lock
you set with LACT or `nvidia-smi` survives. After `SIGKILL` the lock stays: set the core offset
to `0`, then run `nvidia-smi -rmc` (direct route) or your off command.

**Visibility.** `/metrics` has `power_save_state` (`off`, `armed`, `locked`, `refused`,
`hook_active`) and `power_save_reason` per GPU, `/metrics/prometheus` has
`fp8_power_save_state{gpu,pci,sku,state}` (1 for the current state), and the periodic console
line ends in `power-save gpu0=locked` (`*` marks a reason in `/metrics`).

### Built-In NVML Power-Efficiency Autotuner (`fp8-miner autotune`)

Use `autotune` to sweep geometries, locate the per-card **`P3` vs. `P1` L2/XBAR crossover knee (`--xbar-crossover`)**, and run the closed-loop **`--vf-frontier`** undervolt search with **5 Hz steady-state NVML sampling**, a **45s thermal soak (`--thermal-soak-secs`)**, and a **mandatory full-die Layer A all-SM + live `B200` bit-exactness gate**:

```bash
# Geometry-only sweep (no root required)
fp8-miner autotune --device 0 --objective efficiency

# Full XBAR crossover + V/f frontier search saving multi-profile v2 vf_<pci>.toml
sudo ./fp8-miner autotune \
  --device 0 --efficiency --apply-clocks \
  --xbar-crossover --vf-frontier --save-vf-profile \
  --thermal-soak-secs 45 \
  --csv autotune_5090.csv

# Mine with autotune on: load the saved per-GPU v2 V/f profile (UUID-checked + startup Layer A
# canary + thermal derating + closed-loop SDC backoff), inside autotune's limits
sudo ./fp8-miner \
  -o stratum+ssl://POOL:PORT -u YOUR_PRL_WALLET.rig01 \
  --preset efficiency --autotune --vf-backoff-floor 0
```

> **Autotune is opt-in.** Without it (the default) `mine` applies your power limit, clocks,
> offset and memory lock exactly as configured: no offset limit, no clamp, no automatic
> step-down, no preset. One info line at startup lists any settings outside autotune's scope.
> The SDC canaries still run and log faults but never change your tune. Turn autotune on with
> `--autotune` or `[miner].autotune = true` (`use_vf_profile` is the old name).
>
> **Autotune's scope and limits** (the `autotune` subcommand, and `mine` with autotune on):
> - **Offset scope:** `+210 MHz` by default. `autotune --vf-frontier --widen` searches above it
>   in 25 MHz steps, each gated by Layer A (8 iterations) + Layer B DMR (16+16 rounds) + a live
>   proof check, steps back 50 MHz from the first failure and qualifies the result with a
>   4.0e16-MAC DMR soak. Widened cap: `+800` in every band (SM clock cap `<= 2,550 MHz`; raised
>   from `+600 / +570 / +540` on 2026-11-30, 200 MHz below the `+1000` that soaked bit-exact on an
>   RTX 5090 at Max, Balanced and Efficiency); never without an SM clock cap. `mine --autotune` runs a
>   widened preset only while it is qualified (same driver/VBIOS, under 30 days, < 3 backoffs)
>   and checks it with Layer B every 30 s.
> - **Where the ladder stops:** after 6 steps in a row that do not improve on the best step so
>   far (the best step then anchors the result). With `--objective efficiency` below the power
>   limit a step must cut the energy per TFLOP by at least 0.5 % with the SM clock within
>   30 MHz of the lock. With `--objective throughput`, or when the GPU runs at its power limit
>   (power within 2 % of it, or the power-cap throttle reason), a step must raise TF/s by at
>   least 0.1 % (any gain above `+210`), or keep TF/s while cutting energy per TFLOP by 0.5 %:
>   at the power limit an undervolt shows up as a higher clock, not fewer watts, and a lock the
>   power limit keeps the clock below no longer counts as a throttle (OQ-033).
> - **Memory-clock switches at offset 0 (OQ-032):** `nvidia-smi -lmc 7001` on an RTX 5090 with an
>   NVML core offset of `+1000 MHz` applied and the SM clock locked at `2,310 MHz` halted the GPU's
>   power-management unit (`Xid 62`) and needed a reboot. Every memory lock or reset the miner
>   makes (autotune points, the XBAR probe, `mine` startup and exit, `--power-save`, the
>   hang-watchdog and `restore-state` restores) therefore runs in one order: core offset to `0`,
>   a full SM lock turned into a cap, the memory switch, the SM clock back to its full lock
>   while memory is locked, the offset back last. A point that keeps its memory clock skips
>   this. If the offset cannot be read or set to `0`, the memory clock is not switched (on
>   exit the lock stays and is reported). Under an active LACT V/f curve the miner cannot
>   remove the curve's offset (NVML reads `0` and a write would replace the curve), so it
>   switches memory under the curve with a warning; LACT users should switch memory with LACT
>   profiles (the `power_save_on_cmd` / `power_save_off_cmd` hooks), at a profile without a curve
>   offset.
> - **External V/f curves (LACT):** autotune never writes an NVML core offset over an active
>   LACT curve, nor locks memory over a LACT memory offset; `--override-external-vf` allows it
>   and re-applies the LACT profile on exit. `fp8-miner restore-state` undoes what a killed run
>   left behind (systemd runs it as `ExecStopPost=`).
> - **Memory floor (P5 rule, changed 2026-12-01):** autotune locks memory below `2,500 MHz` only for an L2-resident (Tier-S)
>   shape under a full SM lock (min = max), and never below `810 MHz` (2026-12-01, M3: there
>   `810` costs no TH/s and gains `+0.7-2.9 %` TH/W). Without a full SM lock `810` cuts the
>   L2/XBAR clock by about 60 %, and a shape that streams B from VRAM loses 10-15 % TH/s at `810`
>   even with one, so both stay at the `2,500 MHz` floor. `P8 405 MHz` is never used.
> - **Fail-closed display protection:** autotune never locks memory clocks while
>   `display_active != Some(false)` (DP 2.1 UHBR20 flicker/blackout risk).
> - **Multi-Profile `vf_<pci>.toml` v2:** Saved under `~/.config/fp8-engine/vf_<sanitized_pci>.toml` (`0600` atomic `tmp+fsync+rename`) with `schema_version = 2`, `[gpu]` (`gpu_uuid`, `vbios_version`, `driver_version`), `[xbar]`, and `[profiles.efficiency|balanced|max]`. Swapped cards are rejected on UUID mismatch; driver/VBIOS changes trigger a mandatory startup Layer A canary; runtime thermal V/f derating steps `-15 MHz` per `+10 °C` above `calibrated_temp_c` (`3 °C` hysteresis).
> - **Dual-Layer Full-Die SDC Backoff (autotune on):** During mining, **Layer A** (all-SM hot-die golden mirror, `< 0.3 ms`, every `90 s`) and **Layer B** (zero-rebuild live-arena DMR + async CPU proof check, every `--sdc-canary-mins`, default `10m`) feed the per-GPU `VfBackoffController`. Recoverable SDC automatically ratchets core offset down `-15 MHz` (NVML readback-verified -> `150 ms` settle -> `3× Layer A + 1× Layer B` requalification -> `10m` probation -> atomic `vf_<pci>.toml` update) before escalating to multi-GPU quarantine or `EX_GPU_FATAL (42)`. On sticky CUDA fatals (`46/700/715/716/719`), autotune atomically persists `-15 MHz` before exit to break boot-loops. With autotune off the same canaries run and log, and the tune is left as configured.
> - **Optional CUDA 13.4 Sidecar Cubin (`FP8_CU13_V2_CUBIN`):** Portable CUDA 12.9.1 builds can embed a SHA-256-verified CUDA 13.4 `frag256x128_v2` cubin loaded dynamically on R580+ / CUDA 13+ drivers with automatic fallback to static CUDA 12.9.1 on R575.

### Tested Profiles (`--profile`)

Each tested SKU file in `configs/` (`rtx5090.toml`, `rtx5070ti.toml`, `rtx5060ti_8gb.toml`, `rtx5060ti_16gb.toml`) carries a `[[profiles]]` table selectable via `fp8-miner mine --profile <name>` (or `[miner] profile = "<name>"` in `fp8-miner.toml`), and on `bench-pipeline --profile <name>`:

- **Before you use one:** a profile needs `sudo`, because it changes clocks. Don't use one on a card with a monitor plugged in: it locks the memory clock, and with a screen on that made our RTX 5090 much slower. The RTX 5090 has no `eco` profile in `v1.0.0-rc.1`.
- **Stock vs. `-uv`:** `<name>` (`max`, `balanced`, `efficiency`, `eco`) applies the tested clocks, offset, memory clock, shape, and optional power limit at **stock voltage** (zero voltage writes). Appending `-uv` (e.g. `--profile balanced-uv`) opts into the tested `undervolt_mv` and goes through **every** `--undervolt` gate: root (`euid == 0`), exact driver allowlist (`620.70.06`), full SM clock lock, TOML `undervolt_ack_sticky = true` (when configured in TOML), `--autotune` refusal, the GB206 offset guard, and the post-apply 0-ULP + Layer A/B selftest.
- **Per-GPU resolution & precedence:** In multi-GPU rigs, `--profile` resolves per GPU from its own SKU table (cards without a profile table — RTX 5080 / RTX 5070 — mine with no tune and log a note; `-uv` on a stock-only entry such as 5060 Ti `max-uv` mines at stock voltage with a note). Explicit user flags (`--core-clock-mhz`, `--mem-clock-mhz`, `--power-limit-w`, `--core-offset-mhz`, `--undervolt`, or `[[gpus]]` entries) always win field-by-field and are logged at startup. `--profile` is refused with `--autotune` in v1.
- **Universal deferred loaded-reference apply (`OQ-061`):** On all Blackwell GPUs using `--undervolt` (GB202, GB203, and GB206), the miner runs a `15 s` stock-voltage mining warm-up followed by a `5 s` 5 Hz loaded voltage/clock sample before computing and applying the voltage shift. This prevents cold-start deep-idle voltage reads from under-shifting the curve and clipping SM clocks.
- **RTX 5060 Ti (GB206) rule:** Always uses `core_offset_mhz = 0` with `--undervolt` (any configured, live NVML, or LACT V/f curve offset is refused before any write; `OQ-054`). `rtx5060ti_16gb.toml` ships the same profiles (measured on 8 GB cards).

**RTX 5090** (`configs/rtx5090.toml`, shape `3840×13056×4096` swz `6`, mem `810`, full SM lock, PL unset; `v1.0.0-rc.1` mirrored ABBA):

| Profile | Lock MHz | Offset | Mem MHz | `undervolt_mv` | Stock (Pearl TH/s @ W = TH/W) | `-uv` (Pearl TH/s @ W = TH/W) |
|---|---:|---:|---:|---:|---|---|
| `max` | 2340 | +1000 | 810 | 780 mV | `377.78 @ 517.8 W (0.7297)` | **`379.75 @ 437.8 W (0.8674)`** *(short soak only)* |
| `balanced` | 1942 | +900 | 810 | 795 mV | `319.23 @ 408.9 W (0.7807)` | **`318.77 @ 368.6 W (0.8649)`** *(Q61 cold/warm PASS)* |
| `efficiency` | 1717 | +1000 | 810 | 715 mV | `282.45 @ 339.2 W (0.8327)` | **`282.72 @ 266.5 W (1.0609)`** *(short soak only)* |

**RTX 5070 Ti** (`configs/rtx5070ti.toml`, shape `1792×6400×4608` swz `10`, offset `+1000`, full SM lock; `v1.0.0-rc.1` mirrored ABBA):

| Profile | Lock MHz | Mem MHz | PL | `undervolt_mv` | `-uv` (Pearl TH/s @ W = TH/W) | Stock (Pearl TH/s @ W = TH/W) |
|---|---:|---:|---:|---:|---|---|
| `max` | 2550 | 14001 | 267 W | 820 mV | **`169.32 @ 235.5 W (0.7191)`** | `169.21 @ 238.6 W (0.7093)` |
| `balanced` | 2392 | 7001 | 250 W | 760 mV | **`159.59 @ 188.7 W (0.8461)`** *(31-min soak + Q61 PASS)* | `159.67 @ 214.2 W (0.7455)` |
| `efficiency` | 2100 | 7001 | 250 W | 740 mV | **`140.84 @ 152.3 W (0.9246)`** | `139.29 @ 175.6 W (0.7932)` |
| `eco` | 1800 | 7001 | 250 W | 720 mV | **`120.77 @ 127.9 W (0.9447)`** | `120.66 @ 150.9 W (0.8001)` |

**RTX 5060 Ti 8 GB / 16 GB** (`configs/rtx5060ti_8gb.toml` & `rtx5060ti_16gb.toml`, offset `0`, full SM lock; `v1.0.0-rc.1` mirrored ABBA on 8 GB cards):

| Profile | Lock MHz | Mem MHz | Shape | PL | `undervolt_mv` | Measured (Pearl TH/s @ W = TH/W) |
|---|---:|---:|---|---:|---:|---|
| `max` | 2900 | 14001 | `1536×4608×4096` (`6`) | 206 W | none (stock only) | **`91.49 @ 193.1 W (0.4740)`** |
| `balanced` | 2450 | 14001 | `1536×4608×4096` (`6`) | 206 W | 900 mV | **`83.83 @ 128.6 W (0.6520)`** (`-uv`, *short soak only*) |
| `efficiency` | 2300 | 14001 | `1536×4608×4096` (`6`) | 206 W | 840 mV | **`78.78 @ 105.1 W (0.7501)`** (`-uv`, 31-min soak); stock `78.86 @ 121.5 W (0.6493)` |
| `eco` | 1935 | 810 | L2-fit `1536×8448×2304` (`6`) | 150 W | none (stock only) | **`65.88 @ 82.4 W (0.7998)`** (stock `815–820 mV`, 31-min soak, `OQ-057`) |

```bash
# Preview resolved profile settings with zero GPU writes:
fp8-miner mine -c configs/rtx5070ti.toml --profile balanced-uv --print-plan --source sim

# Run at stock voltage, or with the opt-in undervolt (allowlisted driver only). Both need root:
sudo fp8-miner mine --profile balanced -o stratum+ssl://POOL:PORT -u WALLET.rig01
sudo fp8-miner mine --profile balanced-uv -o stratum+ssl://POOL:PORT -u WALLET.rig01
```

### Experimental Core Voltage Control (`--undervolt`)

`--undervolt <mV>` (range `650..=900`, `0` = unchanged; scalar or comma-separated per GPU) is a strictly **opt-in**, experimental NVVDD core-voltage control (undocumented NVIDIA driver controls) for Blackwell GPUs. It is **never** enabled by default and is **refused together with `--autotune`**.

- **Requirements & guardrails:**
  - **Root required (`geteuid() == 0`)** for live writes. A non-root service holding `CAP_SYS_ADMIN` (for example under systemd `AmbientCapabilities=CAP_SYS_ADMIN` with `NoNewPrivileges=yes` and `ProtectSystem=strict`) can apply NVML clock, offset, and power-limit locks, but `--undervolt` writes and `restore-state` voltage replay strictly require `geteuid() == 0` and refuse cleanly when non-root even if `CAP_SYS_ADMIN` is held. Use `--undervolt-dry-run` or `undervolt probe` unprivileged.
  - **Exact driver allowlist (fail-closed, no override):** only exact allowlisted Linux drivers (`620.70.06` in v1) are accepted. Any other driver version is refused before any write.
  - **Full SM clock lock required:** `--core-clock-mhz <MHz> --full-clock-lock` (or TOML `core_clock_mhz` + `full_clock_lock = true`) must be set on every GPU using `--undervolt`.
  - **No VFE writes & universal deferred loaded-reference apply (`OQ-061`):** only the rail floor and rail cap limits and a V/f-curve voltage shift are written; VFE table entries are never written. On every Blackwell GPU (GB202, GB203, and GB206), `mine` runs a `15 s` stock-voltage warm-up + `5 s` 5 Hz loaded voltage sample before writing the shift, preventing cold-start deep-idle reads from under-shifting the curve.
  - **TOML double opt-in:** setting `undervolt_mv` in `fp8-miner.toml` requires `[miner] undervolt_ack_sticky = true`.
  - **Sticky until reboot if killed:** voltage limits persist in the driver if the process is terminated with `SIGKILL`. Before the first write, the miner persists the pre-write values in `pending_restore_<pci>.json`. Run `sudo fp8-miner restore-state` (or systemd `ExecStopPost=`) to restore after a crash; if readback verification fails on restore, a **reboot is recommended**.
  - **Mandatory post-apply verification & SDC escalation:** after applying voltage, the miner runs a full 0-ULP + Layer A all-SM + Layer B DMR selftest before mining or benchmarking; any SDC canary fault while `--undervolt` is active quarantines the GPU and restores stock voltage and clocks immediately.
  - **Do not externally unlock SM clocks while mining undervolted (`OQ-059`):** never run `nvidia-smi -rgc` (or switch memory locks) externally while `--undervolt` / `--profile *-uv` is active with a high core offset or `810 MHz` memory lock — removing the SM lock instantaneously lets the GPU uncap its clock while starved at the undervolted NVVDD ceiling, which can trigger Xid 62 / PF FLR. Always stop the miner cleanly (`SIGINT`/`SIGTERM`) so OQ-043 zeroes the offset and restores stock voltage before releasing the SM lock.
  - **RTX 5060 Ti (GB206) — offset 0 required with `--undervolt`:** on low-floor dies whose stock rail floor is below `800 mV` (RTX 5060 Ti: `635–655 mV`), voltage limits do not hold the rail against a positive core offset or a LACT per-point V/f curve (`OQ-054`). The miner refuses `--undervolt` before any GPU write if a positive core offset is configured, if a positive live NVML offset is already active on the card (or cannot be read), or if LACT has an active/unknown per-point V/f curve (even with `--override-external-vf`). Always use `--core-offset-mhz 0` and a flat LACT profile (such as `Default`) on the RTX 5060 Ti. On GB202/GB203 cards (RTX 5090 / RTX 5070 Ti, stock floor `800 mV`), positive core offsets remain allowed with `--undervolt`.

- **Zero-write dry run (works unprivileged, safe on any GPU):**

```bash
# Standalone read-only structural probe (prints driver allowlist status, rail floor / cap / curve-shift readback, and planned writes):
fp8-miner undervolt probe --device 0 --target-mv 760

# Or dry-run a full mine / bench-pipeline command with zero hardware writes:
fp8-miner mine -d 0 --core-clock-mhz 2392 --full-clock-lock --undervolt 760 --undervolt-dry-run --source sim
```

---

## 7. Complete CLI Reference (`fp8-miner`)

Passing `-o/--pool` or `-c/--config` directly routes implicitly to `fp8-miner mine`.

### Subcommands

| Subcommand | Purpose |
|---|---|
| `fp8-miner init` | 30-second interactive (or `--non-interactive`) wizard generating `fp8-miner.toml`. |
| `fp8-miner mine` (or implicit `-o`/`-c`) | Run multi-GPU Certificate v4 FP8 miner with watchdog, telemetry, and failover. |
| `fp8-miner selftest [--all]` | Verify 0-ULP `B200` GEMM parity, `16x32` & `4x128` openings, and NVML PCI binding. |
| `fp8-miner autotune` | Steady-state 5 Hz NVML `TFLOP/W` / `TFLOP/s` autotuner with B200 parity gate. |
| `fp8-miner info [-c FILE]` | List detected CUDA GPUs, PCI Bus IDs, L2 sizes, policy, and optional config summary. |
| `fp8-miner bench [--device N]` | Show your live hashrate until you press Ctrl+C. Needs no pool and no wallet. |
| `fp8-miner bench-pipeline -c configs/rtx5090.toml` | Benchmark end-to-end 100% GPU-resident pipeline (`--rounds`, `--verify-hit`, `--json`). |
| `fp8-miner bench-gemm [--sweep]` | Benchmark raw `sm_120a` `QMMA.SF` kernel against `cuBLASLt` FP8 baseline. |
| `fp8-miner bench-prover` | Benchmark local CPU Plonky2 v4 ZK proving latency on a live GPU hit. |
| `fp8-miner restore-state` | Replay crash-recovery restore journals (`pending_restore_<pci>.json`, including voltage & NVML clocks). |
| `fp8-miner undervolt probe [--device N] [--target-mv MV]` | Zero-write read-only probe of core voltage controls and planned writes (works unprivileged). |

### `mine` Flags Reference

| Flag | Default | Description |
|---|---|---|
| `-o, --pool <URL[,URL...]>` | — | Pool (`stratum+ssl://`, `stratum+tcp://`) or solo gateway (`tcp://`, `unix://`) URLs; repeatable or comma-separated for failover (alias `--endpoint`). |
| `-u, --wallet <ADDR[.WORKER]>` | — | Payout wallet address; auto-splits `WALLET.WORKER` and `WALLET/WORKER`. |
| `-w, --worker <NAME>` | `fp8-rig` | Explicit worker name override (alias `--worker-name`). |
| `-p, --pass <PASS>` | `x` | Pool password / options (e.g. `x`, `mode=pplns`, `d=...`). |
| `-c, --config <FILE>` | — | Unified `fp8-miner.toml` or legacy hardware SKU file (`configs/*.toml`). |
| `-d, --devices <CSV>` | all enabled | Comma-separated CUDA device indices (e.g. `-d 0,1,2`). |
| `--source <sim\|gateway\|stratum>` | auto | Force job source (normally auto-detected from `-o` / `[[pools]]`). |
| `--preset <auto\|desktop\|balanced\|max\|efficiency>` | `auto` | `auto` selects `balanced` if display active on GPU 0, `max` on headless rigs. `desktop` sets `gpu_share=75`, `yield_ms=2`, `auto_yield=throttle`, efficiency geometry. |
| `--tile <16x32\|4x128>` | `16x32` | Lottery tile geometry (`16x32` default; `4x128` compatibility fallback). |
| `--gpu-share <1..100[,...]>` | preset | Duty-cycle share (%) — scalar or comma-separated per GPU (e.g. `40,100,100`). |
| `--yield-ms <MS[,...]>` | preset | Inter-burst host sleep in ms — scalar or per-GPU CSV (`0` on headless rigs). |
| `--yield-on-load` | off | Keep the 2-deep zero-bubble burst queue and apply `--yield-ms` only while the watchdog sees other GPU load (another GPU app, VRAM pressure, or another process above 2 % utilization; unknown counts as load). TOML `[miner].yield_on_load`. |
| `--max-temp-c <C[,...]>` | `84` | Thermal ceiling in °C — scalar or per-GPU CSV (derates from `T - 8°C`, pauses at `T`, resumes at `T - 6°C`). |
| `--power-limit-w <W[,...]>` | — | Optional per-GPU NVML power limit in watts (`0` = unchanged; RAII restored). |
| `--core-clock-mhz <MHZ[,...]>` | — | Optional per-GPU NVML max locked core clock in MHz (`0` = unchanged; RAII restored). Written as a cap (`210..=MHZ`) unless `--full-clock-lock`; autotune writes it as a full lock under a memory lock. |
| `--full-clock-lock` | off | Write `--core-clock-mhz` as a full lock (min = max) on every GPU (TOML per GPU: `full_clock_lock = true`). Use it with a memory lock: memory locked without a full SM lock drops the L2 clock (OQ-027). The RTX 5090 operating points in §6 use it. |
| `--core-offset-mhz <MHZ[,...]>` | — | Optional per-GPU NVML core V/f offset in MHz, applied as set (precedence: `CLI > [[gpus]] > vf_<pci>.toml[preset]`; capped at `+210 MHz` only with `--autotune`). |
| `--mem-clock-mhz <MHZ[,...]>` | — | Optional per-GPU NVML locked memory clock in MHz, applied as set (`0` = unchanged; with `--autotune`, `< 2500 MHz` and display-active GPUs are skipped). Written before the SM clock lock and the core offset, at core offset `0` (an offset already on the GPU is set to `0` and put back); not applied if that offset cannot be read (OQ-032). On exit: offset `0`, SM cap, memory reset, SM release, offset back. |
| `--undervolt <MV[,...]>` | — | Opt-in experimental NVVDD core voltage target (`650..=900` mV, `0` = unchanged). Root + allowlisted driver (`620.70.06`) + `--full-clock-lock` required; refused with `--autotune`; zero VFE writes; sticky until `restore-state` or reboot if `SIGKILL`ed. |
| `--undervolt-dry-run` | `false` | Zero-write dry run for `--undervolt`: runs all structural checks and prints planned voltage writes without writing anything (works unprivileged). |
| `--profile <NAME[-uv]>` | — | Select a tested per-GPU operating profile (`max`, `balanced`, `efficiency`, `eco`, or `<name>-uv` for opt-in undervolt). Resolved from each GPU's SKU table; explicit flags win field-by-field; refused with `--autotune`. |
| `--operands <stock\|eco\|eco1\|eco2>` | `stock` | **Not in `v1.0.0-rc.1`.** Operand generation mode. `eco` picks the best measured low-toggle clean layout for the die (`eco2` on RTX 5070 Ti / 5060 Ti class, `eco1` on RTX 5090). TOML `operands = "eco"` (top level or `[miner]`). |
| `--allow-eco-uv` | `false` | **Not in `v1.0.0-rc.1`.** Explicit OQ-069 ack allowing `--operands eco` with `--undervolt` or a `-uv` profile on an RTX 5090 (TOML `allow_eco_uv = true`). |
| `--print-plan` | `false` | Print the resolved per-GPU operating plan (profile, shape, clocks, voltage) and exit without touching any GPU hardware. |
| `--power-save` | `false` | Opt-in power saving (alias `--auto-p3`, TOML `[miner].power_save`). Holds the GDDR7 clock at `P3` (the supported clock nearest half speed, `7,001 MHz` on an RTX 5090) once that GPU's display has been off for `8 s`, and releases it within about `1-2 s` of the display being on or its state unknown. Never locks below `2,500 MHz`. A GPU with its own `--mem-clock-mhz` / `mem_clock_mhz` keeps that setting. Works with or without `--autotune`. Direct NVML needs root (non-root with `CAP_SYS_ADMIN` is refused) and arms only with `--preset efficiency`, a core clock on an L2-resident shape (any preset; held as a full lock while `P3` is held), or a core clock lock at or below the saved `[xbar]` knee (otherwise `power_save_state = refused`); it also releases `P3` and refuses if the measured SM clock is above the `P3` ceiling (that core clock plus 15 MHz when armed on an L2-resident shape, else the saved knee, else `1,800 MHz`) after the lock or for `10 s` while held; on a LACT desktop use the `power_save_on_cmd` / `power_save_off_cmd` hooks instead (not restricted). See [`--power-save`](#--power-save-display-off-p3) in §6. |
| `--autotune` | `false` | Opt in to autotune's scope: load per-GPU `vf_<pci>.toml` v2 (UUID-checked, preset-matched, thermal V/f derated, startup Layer A canary), closed-loop SDC V/f backoff, and autotune's limits. `--use-vf-profile` is the old name. |
| `--vf-backoff-floor <MHZ>` | `0` | Minimum core clock offset floor (MHz) for automatic closed-loop `-15 MHz` SDC backoff. |
| `--gpu-fault-policy <isolate\|exit-fatal>` | `isolate` (`>1` GPU) | Single-GPU sticky/SDC fault policy: quarantine one card on multi-GPU rigs or exit `42` immediately. |
| `--min-healthy-gpus <N>` | `ceil(N/2)` | Minimum healthy GPUs required under `--gpu-fault-policy isolate` before escalating to `EX_GPU_FATAL (42)`. |
| `--auto-yield <off\|throttle\|release>` | preset | Process-aware desktop auto-yield on display GPUs (`throttle` caps to `--yield-share`; `release` frees 100% VRAM). |
| `--yield-share <1..100>` | `10` | Duty-cycle % when `--auto-yield throttle` triggers. |
| `--yield-resume-secs <SECS>` | `15` | Cooldown seconds after external 3D/AI process exits before resuming. |
| `--vram-reserve-mb <MIB>` | `512` | Minimum free VRAM headroom enforced during startup preflight and auto-yield. |
| `--ramp-secs <SECS>` | `3` | Soft-start duty ramp from 25% up to target `--gpu-share` (`0` disables). |
| `--batch-rounds <N>` | `32` | GPU CUDA Graph rounds per double-buffered burst (up to `64`). |
| `--metrics-bind [ADDR]` | disabled | Enable JSON `/metrics`, Prometheus `/metrics/prometheus`, and `/health` HTTP server (defaults to `127.0.0.1:9191`). |
| `--proof-encoding <auto\|plain\|gzip\|zstd>` | `auto` | Stratum proof wire compression mode. |
| `--tls-spki-pin <B64_SHA256>` | — | Pin Stratum TLS server SPKI SHA-256 fingerprint. |
| `--tls-insecure` | `false` | Opt-in skip of TLS certificate verification (emits security warning). |
| `--stratum-stall-secs <SECS>` | `450` | Silent-socket reconnect timeout (tuned for Pearl's ~194s block tail). |
| `--sdc-canary-mins <MINS>` | `10` | Periodic Layer B live-arena DMR canary interval (Layer A runs every `90s`). `0` disables both periodic layers (Layer A and Layer B). |
| `--stale-heartbeat-secs <SECS>` | `30` | Watchdog deadlocked-worker threshold before Stage-1 reset / Tier-2 exit `42`. |
| `--log-interval-secs <SECS>` | `30` | Periodic console statistics table interval (`0` disables). |

### Renamed flags and keys (2026-12-13)

The old names still work as hidden aliases, so existing scripts and configs keep running; the
miner prints one warning per old TOML key at load. New configs and docs use the new names.

| New name | Old name |
|---|---|
| `--undervolt <MV>` / TOML `undervolt_mv` | `--core-voltage` / `core_voltage_mv` |
| `--undervolt-dry-run` | `--core-voltage-dry-run` |
| TOML `[miner] undervolt_ack_sticky` | `core_voltage_ack_sticky` |
| `fp8-miner undervolt probe` / `undervolt curve` | `fp8-miner core-voltage probe` / `core-voltage vf-status` |
| `--core-offset-mhz`, `--core-clock-mhz`, `--mem-clock-mhz`, `--power-limit-w` | `--core-offset`, `--core-clock`, `--mem-clock`, `--power-limit` |
| `autotune --core-offsets-mhz`, `--core-clocks-mhz`, `--mem-clocks-mhz`, `--power-limits-w` | `--core-offsets`, `--core-clocks`, `--mem-clocks`, `--power-limits` |
| `--full-clock-lock` / TOML `[[gpus]] full_clock_lock` | `--core-clock-lock` / `core_clock_lock` |

`--operands eco|eco1|eco2`, `--allow-eco-uv` and the `eco` profile keep their names. `--operands`, `--allow-eco-uv` and `undervolt curve` are not in `v1.0.0-rc.1`: passing them stops the miner with an error.

> **Dev fee:** Fixed at `2 %` in public release builds (`--dev-fee`, `--no-dev-fee`, and non-`2` `[fee].percent` values are rejected).

---
### Console Output & Colours

`fp8-miner mine` opens with the **Fabled** banner and logs one line per event: time, level (`INFO`, `OK`, `WARN`, `ERROR`, `FATAL`), a tag column (`stratum`, `watchdog·gpu0`, ...) with the short PCI address, then the message. `INFO`/`OK` go to stdout and `WARN`/`ERROR`/`FATAL` to stderr, as before.

| Control | Effect |
|---|---|
| `--color auto` (default) | Colour only when the stream is a terminal; truecolor if the terminal advertises it, otherwise 256 colours. |
| `--color always` / `CLICOLOR_FORCE=1` / `FORCE_COLOR=1` | Force colour (e.g. for `less -R`). |
| `--color never` / `NO_COLOR=1` / `TERM=dumb` | Plain 7-bit ASCII, zero escape sequences. |

Pipes, files, `systemd`/journald and the HiveOS `tee` log capture are not terminals, so they always get the plain ASCII banner and full `YYYY-MM-DD HH:MM:SS` timestamps; `hiveos/h-run.sh` additionally exports `NO_COLOR=1`. `--color` is a global flag and works before or after the subcommand.

## 8. Transparent Fixed Dev Fee (`2 %`)

Fabled includes an open-source, auditable **`2 %` fixed dev fee** in public release builds.

### Transparency & Performance Guarantees

1. **Line-2 Startup & Stats Disclosure:** Every invocation prints its exact effective dev-fee rate (`dev fee 2 %`), unmasked wallet, and TLS-only pool list (`pool.peryn.ai:3443`, `prl.kryptex.network:8048`) on line 2 of stdout before mining starts, and displays `dev fee 2 %` on periodic fleet status lines.
2. **Hard-Locked `0 %` Off-Pool:** Always `0 %` in `--source sim`, `bench-*`, `autotune`, `selftest`, and whenever the user's pool is disconnected.
3. **Zero-`B`-Rebuild Time-Slicing:** At `2 %`, the scheduler runs one `30s` window every `25.0 minutes` (`1,500s`, timed from the scheduled window open for an exact `2.00 %` long-run share, with uniform random initial delay in `[10m, 25m]`), pre-warming an isolated TLS Stratum connection `10s` early and selecting the user's cached `STATE_WINDOW_DEPTH = 4` ancestor so `B_fp8` stays resident in VRAM/L2 with **zero rebuild overhead** and **zero user-pool VarDiff disruption**.
4. **Zero Catch-Up Debt:** If dev pools are unreachable or on a different chain (e.g. `testnet2` / private solo chain), the window aborts cleanly with zero user stall and zero accrued debt.
5. **Real-Time `/metrics` Audit:** Start the miner with `--metrics-bind`, then inspect live round accounting at any time:

```bash
curl -s http://127.0.0.1:9191/metrics | jq '{
  dev_fee_pct,
  dev_fee_active,
  dev_fee_seconds,
  dev_fee_rounds,
  user_rounds,
  measured_dev_fee_pct
}'
```

---

## 9. Troubleshooting Checklist

| Symptom | Cause | Resolution |
|---|---|---|
| `VRAM preflight failed (rc = -3)` | Free VRAM is below arena size + `--vram-reserve-mb` (`512 MiB` / 3% default). | Close heavy GPU apps, enable `--auto-yield release`, or allow the automatic VRAM fallback ladder to step down geometry. Override reserve via `--vram-reserve-mb` or `FP8_VRAM_RESERVE_MB`. |
| `autotune: memory lock ... skipped (display_active=...)` | With `--autotune`, fail-closed DP 2.1 protection skips the `-lmc` lock while a monitor is driven by that GPU. | Expected inside autotune. Without autotune the lock is applied as configured; pass `--mem-clock-mhz 0,7001,7001` to leave display GPU 0 alone. |
| Miner exits with code `42` (`EX_GPU_FATAL`) | Tier-2 fault: sticky CUDA `700`/`719`/`46`, `NVML_ERROR_GPU_IS_LOST`, deadlocked GPU, or (autotune on only) an **SDC canary bit-flip** the V/f backoff could not recover. | Check `journalctl -u fp8-miner` for PCI Bus ID and reason. If caused by SDC canary or CUDA `700`, reduce undervolt/core offset by `-30 MHz` and re-run `fp8-miner selftest --all`. |
| `SDC canary FAULT ... autotune off: tune left as configured, mining continues` | A canary found a bit error and autotune is off, so the miner does not change your tune. | Your tune is unstable at the current temperature. Lower the core offset or clock yourself, or turn on `--autotune` to let the miner step down. Shares stay valid (CPU-verified before submit). |
| TLS handshake error on `stratum+ssl://` | Pool uses a self-signed or private CA certificate. | Obtain the pool's SHA-256 SPKI pin and pass `--tls-spki-pin <PIN>` (prefer pinning over `--tls-insecure`). |
| Lower than expected desktop hashrate | Active Wayland/X11 desktop compositing shares SM/memory bandwidth (~8–16% overhead depending on clock). | Turn displays off (DPMS) when unattended, or use `--preset desktop --auto-yield throttle` while working interactively. |
| Need to test without Tier 3 fragment kernel, TMA, or CUDA Graphs | Diagnostic fallback escape hatches. | `FP8_FRAG_V2=0`, `FP8_FRAG_TILE=128x128`, `FP8_DISABLE_FRAG=1`, `FP8_DISABLE_TMA=1`, `FP8_NO_CUDA_GRAPH=1`, `FP8_NO_L2_PIN=1`, `FP8_SINGLE_STREAM=1`. |

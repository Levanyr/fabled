# Contributing to Fabled

Thanks for your interest. Bug reports, pool compatibility fixes, documentation and tests are
very welcome.

## Building without a GPU

The GPU kernels ship as a prebuilt library, so you do not need nvcc or CUDA to work on the
Rust code:

```bash
git clone --recurse-submodules https://github.com/Levanyr/fabled.git
cd fabled
cargo test --release --workspace --features fp8-cuda-sys/stub-kernels
```

A `stub-kernels` build compiles and runs every GPU-free test; its binary cannot mine (every
GPU call returns an error). A working miner needs the release kernel library. `v1.0.0-rc.1` was
released without it; it comes with a later release. You can then link it like this:

```bash
FP8_KERNELS_PREBUILT=/path/to/libfabled_kernels.a cargo build --release -p fp8-miner
```

The build checks the archive against its `libfabled_kernels.a.sha256` manifest and refuses a
library built for another ABI version.

## Before you open a pull request

CI runs exactly these, with the `stub-kernels` feature:

```bash
cargo fmt --all --check
cargo clippy --release --locked --workspace --all-targets --features fp8-cuda-sys/stub-kernels
cargo test --release --locked --workspace --features fp8-cuda-sys/stub-kernels
```

- Clippy is a ratchet: the warning count may not exceed `ci/lint_debt.json`. New code adds
  no warnings; lower the number when you fix old ones.
- Never change consensus behaviour. Proofs must stay bit-identical to the Pearl reference in
  `third_party/pearl` (a read-only submodule).
- Keep hardware safety rules intact: memory locks only under a full SM lock, every NVML or
  voltage change journaled before it is made, nothing applied by default that the user did
  not configure.
- Report performance in Pearl TH/s and TH/W, with the GPU, driver, clocks, power and how long
  you measured.

## Licence of contributions

Unless you state otherwise, any contribution you submit is licensed under MIT OR Apache-2.0,
like the rest of the Rust source, without additional terms.

## Kernel library

The GPU kernel source is not public. Kernel bugs (wrong results, crashes, hangs) are still
very welcome as issues: include `fp8-miner --version`, `fp8-miner selftest --device N`
output, the GPU and the driver version.

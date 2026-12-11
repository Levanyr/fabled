# Security policy

## Supported versions

Only the latest release (currently the `v1.0.0` release candidates) receives security fixes.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub's private
vulnerability reporting instead: **Security → Report a vulnerability** on this repository.

Useful reports include the Fabled version (`fp8-miner --version`), GPU model, driver
version, the command or config used, and the impact you see. We aim to acknowledge a report
within 7 days and to agree a disclosure date with you once a fix is ready.

## Scope

In scope:

- The miner binary and the Rust crates in this repository: Stratum and gateway clients
  (TLS, proof encoding, share submission), the metrics endpoint, config parsing, the
  restore journal, and anything that could make the miner run untrusted input.
- Ways to make a share or block submission go to a wallet other than the one configured.
- Hardware-safety guards (clock, memory and voltage limits, the restore journal) that can be
  bypassed without the user opting in.

Out of scope:

- Changing the fixed developer fee in a self-built binary.
- Reverse engineering the prebuilt kernel library (see LICENSE-KERNELS).
- Damage from settings the user applied on purpose (overclocking, `--core-voltage`).

## Hardening notes

- The metrics endpoint binds to `127.0.0.1` by default; do not expose it to the internet.
- Every share is verified on the CPU against the Pearl consensus code before it is sent.
- Voltage and clock writes need root and are journaled before the first write so that
  `fp8-miner restore-state` can undo them after a crash.

#!/usr/bin/env bash
# Packages a deterministic portable HiveOS Custom Miner archive (`fp8-miner-<version>-hiveos.tar.gz`).
# Enforces HiveOS custom miner layout (`<CUSTOM_NAME>/` top-level folder), `bash -n` syntax checks,
# 0755 executable bits, 0 dynamic CUDA `.so` dependencies, `GLIBC <= 2.35`, `GLIBCXX <= 3.4.30`,
# `sm_120f` fatbin presence, `h-manifest.conf` vs `Cargo.toml` version parity, and bit-reproducible tar+gzip.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HIVE_DIR="$REPO_ROOT/hiveos"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$REPO_ROOT" log -1 --format=%ct 2>/dev/null || echo 1700000000)}"
export TZ=UTC
export LC_ALL=C

ALLOW_HOST_GLIBC=0
BIN_PATH=""
OUT_DIR="$REPO_ROOT/dist"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin)
            BIN_PATH="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --allow-host-glibc)
            ALLOW_HOST_GLIBC=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--bin /path/to/portable/fp8-miner] [--out-dir /path/to/out] [--allow-host-glibc]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# shellcheck disable=SC1091
source "$HIVE_DIR/h-manifest.conf"

# Verify h-manifest.conf CUSTOM_VERSION matches workspace Cargo.toml version.
CARGO_VERSION="$(awk -F'"' '/^\[workspace\.package\]/{in_wp=1; next} /^\[/{in_wp=0} in_wp && /^version[[:space:]]*=/{print $2; exit}' "$REPO_ROOT/Cargo.toml")"
if [[ -z "$CARGO_VERSION" || "$CUSTOM_VERSION" != "$CARGO_VERSION" ]]; then
    echo "[FAIL] Version mismatch: hiveos/h-manifest.conf CUSTOM_VERSION='${CUSTOM_VERSION}' != Cargo.toml version='${CARGO_VERSION}'" >&2
    exit 1
fi

if [[ -z "$BIN_PATH" ]]; then
    if [[ -x "$REPO_ROOT/dist/cuda12.9-ubuntu22.04/fp8-miner" ]]; then
        BIN_PATH="$REPO_ROOT/dist/cuda12.9-ubuntu22.04/fp8-miner"
    elif [[ -x "$REPO_ROOT/scripts/build_portable_cuda129.sh" ]]; then
        echo "[INFO] No --bin supplied; building the portable CUDA 12.9 binary..."
        "$REPO_ROOT/scripts/build_portable_cuda129.sh" "$OUT_DIR/cuda12.9-ubuntu22.04"
        BIN_PATH="$OUT_DIR/cuda12.9-ubuntu22.04/fp8-miner"
    else
        echo "[FAIL] pass --bin <fp8-miner built on Ubuntu 22.04 / glibc 2.35>" >&2
        exit 1
    fi
fi

if [[ ! -f "$BIN_PATH" ]]; then
    echo "[FAIL] Binary not found at: $BIN_PATH" >&2
    exit 1
fi

echo "=== Validating HiveOS scripts & binary portability (version ${CUSTOM_VERSION}) ==="
bash -n "$HIVE_DIR/h-manifest.conf" "$HIVE_DIR/h-config.sh" "$HIVE_DIR/h-run.sh" "$HIVE_DIR/h-stats.sh"

LDD_OUT="$(ldd "$BIN_PATH")"
if echo "$LDD_OUT" | grep -qiE 'libcudart|libcublas|libcuda\.so|libnvidia|not found'; then
    echo "[FAIL] Binary has forbidden dynamic CUDA/NVML or unresolved .so dependencies:" >&2
    echo "$LDD_OUT" >&2
    exit 1
fi

MAX_GLIBC="$(objdump -T "$BIN_PATH" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -n1 || true)"
if [[ "$ALLOW_HOST_GLIBC" -ne 1 && -n "$MAX_GLIBC" ]] && ! printf '%s\nGLIBC_2.35\n' "$MAX_GLIBC" | sort -CV; then
    echo "[FAIL] Binary requires $MAX_GLIBC (> GLIBC_2.35); build on Ubuntu 22.04 (glibc 2.35) for HiveOS!" >&2
    exit 1
fi

MAX_GLIBCXX="$(objdump -T "$BIN_PATH" | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tail -n1 || true)"
if [[ "$ALLOW_HOST_GLIBC" -ne 1 && -n "$MAX_GLIBCXX" ]] && ! printf '%s\nGLIBCXX_3.4.30\n' "$MAX_GLIBCXX" | sort -CV; then
    echo "[FAIL] Binary requires $MAX_GLIBCXX (> GLIBCXX_3.4.30); build on Ubuntu 22.04 (glibc 2.35) for HiveOS!" >&2
    exit 1
fi

CUOBJDUMP_BIN="${CUOBJDUMP:-$(command -v cuobjdump || echo /opt/cuda/bin/cuobjdump)}"
if [[ -x "$CUOBJDUMP_BIN" ]]; then
    ELF_LIST="$("$CUOBJDUMP_BIN" --list-elf "$BIN_PATH")"
    PTX_LIST="$("$CUOBJDUMP_BIN" --list-ptx "$BIN_PATH")"
    if ! echo "$ELF_LIST" | grep -qE "sm_120(f)?\.cubin"; then
        echo "[FAIL] Binary is missing sm_120 ELF cubin!" >&2
        exit 1
    fi
    if ! echo "$PTX_LIST" | grep -qE "(sm_120f|compute_120f)\.ptx"; then
        echo "[FAIL] Binary is missing sm_120f / compute_120f PTX!" >&2
        exit 1
    fi
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "$STAGE_ROOT"' EXIT

PKG_DIR="$STAGE_ROOT/${CUSTOM_NAME}"
mkdir -p "$PKG_DIR"

install -m 0755 "$BIN_PATH" "$PKG_DIR/${CUSTOM_NAME}"
install -m 0644 "$HIVE_DIR/h-manifest.conf" "$PKG_DIR/h-manifest.conf"
install -m 0755 "$HIVE_DIR/h-config.sh" "$PKG_DIR/h-config.sh"
install -m 0755 "$HIVE_DIR/h-run.sh" "$PKG_DIR/h-run.sh"
install -m 0755 "$HIVE_DIR/h-stats.sh" "$PKG_DIR/h-stats.sh"
install -m 0644 "$HIVE_DIR/README.md" "$PKG_DIR/README.md"
install -m 0644 "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$PKG_DIR/THIRD_PARTY_NOTICES.md"

ARCHIVE_NAME="${CUSTOM_NAME}-${CUSTOM_VERSION}-hiveos.tar.gz"
ARCHIVE_PATH="$OUT_DIR/$ARCHIVE_NAME"

tar --sort=name --mtime="@${SOURCE_DATE_EPOCH}" --owner=0 --group=0 --numeric-owner -cf - -C "$STAGE_ROOT" "${CUSTOM_NAME}" | gzip -n > "$ARCHIVE_PATH"
(cd "$OUT_DIR" && sha256sum "$ARCHIVE_NAME" > "${ARCHIVE_NAME}.sha256")

echo "[PASS] HiveOS Custom Miner package created (SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}):"
echo "  Archive: $ARCHIVE_PATH (max GLIBC: ${MAX_GLIBC:-none}, max GLIBCXX: ${MAX_GLIBCXX:-none})"
echo "  SHA-256: $(cat "$ARCHIVE_PATH.sha256")"
tar -tvzf "$ARCHIVE_PATH"

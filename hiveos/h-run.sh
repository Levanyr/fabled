#!/usr/bin/env bash
# HiveOS Custom Miner runner for fp8-miner.

set -euo pipefail

# Enforce deterministic PCI Bus ID GPU ordering and block external dev-fee env overrides.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset FP8_DEV_FEE_WALLET FP8_DEV_FEE_POOL
# Keep HiveOS log files free of ANSI colour codes (stdout is a tee pipe anyway).
export NO_COLOR=1

# Preflight NVIDIA driver >= 575.51 check (required for sm_120f Blackwell fatbin).
MIN_DRIVER_VER="575.51"
DRIVER_VER=""
if command -v nvidia-smi >/dev/null 2>&1; then
    DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
fi
if [[ -z "${DRIVER_VER}" && -r /sys/module/nvidia/version ]]; then
    DRIVER_VER="$(tr -d '[:space:]' < /sys/module/nvidia/version || true)"
fi
if [[ -n "${DRIVER_VER}" ]]; then
    if ! printf '%s\n%s\n' "${MIN_DRIVER_VER}" "${DRIVER_VER}" | sort -CV; then
        echo "[fp8-miner] ERROR: NVIDIA driver ${DRIVER_VER} is older than required ${MIN_DRIVER_VER} for sm_120f Blackwell binary. Please run nvidia-driver-update to >= ${MIN_DRIVER_VER}." >&2
        exit 1
    fi
fi

_CALLER_CONFIG_FILE="${CUSTOM_CONFIG_FILENAME:-}"
_CALLER_LOG_BASE="${CUSTOM_LOG_BASENAME:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/h-manifest.conf"

if [[ -n "${_CALLER_CONFIG_FILE}" ]]; then
    CUSTOM_CONFIG_FILENAME="${_CALLER_CONFIG_FILE}"
fi
if [[ -n "${_CALLER_LOG_BASE}" ]]; then
    CUSTOM_LOG_BASENAME="${_CALLER_LOG_BASE}"
fi

if [[ ! -f "${CUSTOM_CONFIG_FILENAME}" ]]; then
    echo "Config file ${CUSTOM_CONFIG_FILENAME} not found; run h-config.sh first." >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${CUSTOM_CONFIG_FILENAME}"

MINER_BIN="${SCRIPT_DIR}/fp8-miner"
if [[ ! -x "${MINER_BIN}" ]]; then
    echo "fp8-miner binary not found or not executable at ${MINER_BIN}" >&2
    exit 1
fi

LOG_DIR="$(dirname "${CUSTOM_LOG_BASENAME}")"
mkdir -p "${LOG_DIR}"
LOG_FILE="${CUSTOM_LOG_BASENAME}.log"

ARGS=(
    mine
    -o "${POOL_URL}"
    -u "${WALLET_TEMPLATE}"
    -p "${POOL_PASS:-x}"
    --metrics-bind "127.0.0.1:${API_PORT:-9191}"
)

if [[ -n "${EXTRA_ARGS:-}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        mapfile -d '' -t EXTRA_ARR < <(python3 -c 'import shlex, sys; [sys.stdout.write(t + "\0") for t in shlex.split(sys.argv[1])]' "${EXTRA_ARGS}")
    else
        # shellcheck disable=SC2206
        EXTRA_ARR=(${EXTRA_ARGS})
    fi
    ARGS+=("${EXTRA_ARR[@]}")
fi

# Redirect stdout/stderr via process substitution so `exec` replaces this shell directly with `fp8-miner`.
# HiveOS `miner stop` SIGTERM/SIGINT hits `fp8-miner` directly, triggering RAII NVML clock/power restore.
exec > >(tee --append "${LOG_FILE}") 2>&1
exec "${MINER_BIN}" "${ARGS[@]}"

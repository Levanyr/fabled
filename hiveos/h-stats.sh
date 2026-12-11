#!/usr/bin/env bash
# HiveOS Custom Miner telemetry collector querying fp8-miner HTTP /metrics JSON.
# Outputs HiveOS-expected shell variables: `khs` and `stats`.

_CALLER_CONFIG_FILE="${CUSTOM_CONFIG_FILENAME:-}"
_CALLER_API_PORT="${CUSTOM_API_PORT:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/h-manifest.conf"

if [[ -n "${_CALLER_CONFIG_FILE}" ]]; then
    CUSTOM_CONFIG_FILENAME="${_CALLER_CONFIG_FILE}"
fi
if [[ -f "${CUSTOM_CONFIG_FILENAME:-}" ]]; then
    # shellcheck disable=SC1090
    source "${CUSTOM_CONFIG_FILENAME}"
fi
if [[ -n "${_CALLER_API_PORT}" ]]; then
    API_PORT="${_CALLER_API_PORT}"
fi

API_PORT="${API_PORT:-${CUSTOM_API_PORT:-9191}}"
METRICS_URL="${FP8_METRICS_URL:-http://127.0.0.1:${API_PORT}/metrics}"

stats_raw="$(curl --silent --show-error --connect-timeout 2 --max-time 3 "${METRICS_URL}" 2>/dev/null || true)"

if [[ -z "${stats_raw}" ]] || ! echo "${stats_raw}" | jq -e '.gpus' >/dev/null 2>&1; then
    khs=0
    stats="null"
else
    # Pearl effective hashrate: TH/s = effective_tflops * 0.5
    # HiveOS `khs` is total rig hashrate in kH/s (1 TH/s = 1e9 kH/s).
    khs="$(echo "${stats_raw}" | jq -r '((.total_effective_tflops // 0) * 0.5 * 1000000000) | floor')"

    # Per-GPU arrays in HiveOS Custom Miner JSON schema.
    hs_arr="$(echo "${stats_raw}" | jq -c '[.gpus[] | ((.effective_tflops // 0) * 0.5)]')"
    temp_arr="$(echo "${stats_raw}" | jq -c '[.gpus[] | ((.temp_c // 0) | round)]')"
    fan_arr="$(echo "${stats_raw}" | jq -c '[.gpus[] | (.fan_pct // 0)]')"
    uptime_s="$(echo "${stats_raw}" | jq -r '.uptime_s // 0')"
    acc="$(echo "${stats_raw}" | jq -r '.total_hits_accepted // 0')"
    rej="$(echo "${stats_raw}" | jq -r '.total_hits_rejected // 0')"

    # Convert canonical PCI Bus IDs ("00000000:01:00.0" or "0000:0a:00.0") to decimal bus numbers
    # using pure bash arithmetic (compatible with Ubuntu 22.04 `mawk`, avoiding gawk-only `strtonum`).
    bus_list=""
    while IFS= read -r pci_id; do
        [[ -z "${pci_id}" ]] && continue
        IFS=':' read -r _domain bus_hex _devfn <<< "${pci_id}"
        if [[ "${bus_hex:-}" =~ ^[0-9A-Fa-f]+$ ]]; then
            bus_dec=$((16#${bus_hex}))
        else
            bus_dec=0
        fi
        if [[ -z "${bus_list}" ]]; then
            bus_list="${bus_dec}"
        else
            bus_list="${bus_list},${bus_dec}"
        fi
    done < <(echo "${stats_raw}" | jq -r '.gpus[].pci_bus_id // ""')
    bus_numbers="[${bus_list}]"

    stats="$(jq -nc \
        --argjson hs "${hs_arr}" \
        --arg hs_units "ths" \
        --argjson temp "${temp_arr}" \
        --argjson fan "${fan_arr}" \
        --argjson uptime "${uptime_s}" \
        --arg ver "${CUSTOM_VERSION}" \
        --arg algo "pearl-fp8-v4" \
        --argjson ar "[${acc}, ${rej}]" \
        --argjson bus_numbers "${bus_numbers}" \
        '{
            hs: $hs,
            hs_units: $hs_units,
            temp: $temp,
            fan: $fan,
            uptime: $uptime,
            ver: $ver,
            algo: $algo,
            ar: $ar,
            bus_numbers: $bus_numbers
        }')"
fi

: "${khs:=0}"
: "${stats:=null}"

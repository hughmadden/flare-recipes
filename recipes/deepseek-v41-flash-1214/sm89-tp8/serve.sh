#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on SM89 TP8 (8x RTX 4090 D 48 GB, Unified v3)
# with locked dual aliases (stock=0.0, Uncensored=1.0), Pure Leviathan Copy-Drafting
# (W=16/32/64), true unclamped T=0.0, 128 GiB 2 MiB MAP_HUGETLB RAM prefix cache,
# 512 GiB persistent NVMe/Optane disk KV cache (drain-on-shutdown=on), zero-tax
# active-load copyout deferral (FLARE_COPY_GATE_DEFER_ACTIVE_PCT=25), and dual-socket
# 2 MiB MAP_HUGETLB Engram backing (FLARE_HOST_HUGETLB=1).
#
# For 3-model serving (Normal + Uncensored + Auto), run ../gateway/serve-gateway.sh
# in front of this Helios server.
#
# Usage:
#   CACHE_DIR=/data/flare-cache ./serve.sh [CORE_PATH] [extra flare run flags...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$SCRIPT_DIR/config.toml.example}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare 2>/dev/null || echo /usr/local/bin/flare)}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18418}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-128GiB}"
PREFIX_CACHE_DISK_LIMIT="${PREFIX_CACHE_DISK_LIMIT:-512GiB}"
PREFIX_CACHE_DISK_DIR="${PREFIX_CACHE_DISK_DIR:-$CACHE_DIR/sm89-tp8/kv-cache}"
PREFIX_CACHE_DRAIN="${PREFIX_CACHE_DRAIN:-on}"
# Item 22: keep trust material outside writable $CACHE_DIR (e.g. a read-only /etc/flare/trust mount).
# Falls back to $CACHE_DIR/sm89-tp8 only if TRUST_DIR does not contain the trust profile yet.
TRUST_DIR="${TRUST_DIR:-/etc/flare/trust}"
if [[ -f "$TRUST_DIR/development-publisher.json" ]]; then
    DEFAULT_PUBLISHER_KEYS="$TRUST_DIR/development-publisher.json"
    DEFAULT_TRUST_STORE="$TRUST_DIR/trust.toml"
else
    DEFAULT_PUBLISHER_KEYS="$CACHE_DIR/sm89-tp8/development-publisher.json"
    DEFAULT_TRUST_STORE="$CACHE_DIR/sm89-tp8/approved/trust.toml"
fi
PUBLISHER_KEYS="${PUBLISHER_KEYS:-$DEFAULT_PUBLISHER_KEYS}"
TRUST_STORE="${TRUST_STORE:-$DEFAULT_TRUST_STORE}"

# Security controls (Item 1, Item 2, N1):
#   API_KEY_FILE:       Optional serving bearer key (--api-key-file)
#   ADMIN_API_KEY_FILE: Separate admin bearer key for /v1/sleep, /v1/wake_up, /v1/cache/reset
#                       (fail-closed 403 when unset; regular serving keys are never accepted)
#   OWNER_HEADER:       Trusted proxy header for per-user stored-response ownership & prefix-cache salting
API_KEY_FILE="${API_KEY_FILE:-}"
ADMIN_API_KEY_FILE="${ADMIN_API_KEY_FILE:-}"
OWNER_HEADER="${OWNER_HEADER:-X-Flare-Owner}"

CORE_PATH="${CORE_PATH:-}"
if [[ $# -gt 0 && "${1:-}" != -* ]]; then
    CORE_PATH="$1"
    shift
fi

if [[ -z "$CORE_PATH" ]]; then
    SEARCH_ROOT="$CACHE_DIR/sm89-tp8/cores"
    if [[ -d "$SEARCH_ROOT" ]]; then
        CORE_PATH="$(find "$SEARCH_ROOT" -name 'model.safetensors' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
    fi
fi

if [[ -z "$CORE_PATH" || ! -f "$CORE_PATH" ]]; then
    echo "ERROR: Could not locate exported model.safetensors core. Run ./export.sh first or pass CORE_PATH." >&2
    exit 1
fi

if [[ ! -x "$FLARE_BIN" ]]; then
    echo "ERROR: Native flare binary not found or not executable: $FLARE_BIN" >&2
    exit 1
fi

if [[ ! -f "$PUBLISHER_KEYS" ]]; then
    echo "ERROR: Publisher key profile not found: $PUBLISHER_KEYS" >&2
    echo "Run ./export.sh first (writes development-publisher.json beside config.resolved.toml) or set PUBLISHER_KEYS." >&2
    exit 1
fi

RUN_HELP="$("$FLARE_BIN" run --help 2>&1 || true)"
if ! grep -q -- '--model-alias' <<<"$RUN_HELP"; then
    echo "ERROR: $FLARE_BIN lacks --model-alias (stock upstream build detected)." >&2
    echo "       SM89 TP8 (8x RTX 4090 D) requires our published unified-ds41-20261222 fork branches" >&2
    echo "       (0x2685 PCI ID, SM89 b12x kernels, TP8 recipe wiring, Copy-Drafting, and locked --model-alias)." >&2
    echo "       Build the image from sm89-tp8/Dockerfile to pull the published ds41-1214-unified-v3 pins." >&2
    exit 1
fi

[[ -d "$(dirname "$TRUST_STORE")" ]] || mkdir -p "$(dirname "$TRUST_STORE")"

# Item 22: warn if trust files live inside writable CACHE_DIR or if a signing key is present on the serving host.
case "$TRUST_STORE" in
    "$CACHE_DIR"/*)
        echo "WARNING (Item 22): TRUST_STORE ($TRUST_STORE) is inside writable CACHE_DIR; move trust files to a read-only TRUST_DIR (e.g. /etc/flare/trust) for production." >&2
        ;;
esac
if [[ -f "$(dirname "$PUBLISHER_KEYS")/development-signing-key.pem" || -f "$CACHE_DIR/sm89-tp8/development-signing-key.pem" ]]; then
    echo "WARNING (Item 22): development-signing-key.pem found on serving host; move signing keys off serving hosts after export." >&2
fi

SECURITY_ARGS=()
if [[ -n "$API_KEY_FILE" ]]; then
    SECURITY_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
if [[ -n "$ADMIN_API_KEY_FILE" ]]; then
    SECURITY_ARGS+=(--admin-api-key-file "$ADMIN_API_KEY_FILE")
fi
if [[ -n "$OWNER_HEADER" && "$OWNER_HEADER" != "off" ]]; then
    SECURITY_ARGS+=(--owner-header "$OWNER_HEADER")
fi

RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/sm89-tp8/config.resolved.toml}"
python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.write_text(src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir), encoding="utf-8")
PY

TRUST_ARGS=(--config "$RESOLVED_CONFIG" --publisher-keys "$PUBLISHER_KEYS" --trust-store "$TRUST_STORE")
if [[ ! -f "$TRUST_STORE" ]]; then
    echo "NOTE: $TRUST_STORE does not exist yet." >&2
    echo "      First-use trust enrollment requires an interactive TTY (-it) to confirm your local" >&2
    echo "      publisher namespace (persisting $TRUST_STORE for later unattended/background runs)." >&2
fi

export HOME="$FLARE_HOME"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export B12X_PCIE_DMA_RING_ORDER="${B12X_PCIE_DMA_RING_ORDER:-0,3,1,2,7,4,6,5}"
export B12X_PCIE_DMA_TWIN_PAIRS="${B12X_PCIE_DMA_TWIN_PAIRS:-0:7,1:4,2:6,3:5}"
export B12X_PCIE_DMA_FP8="${B12X_PCIE_DMA_FP8:-i4_ring}"
export B12X_PCIE_DMA_FUSED_WAIT="${B12X_PCIE_DMA_FUSED_WAIT:-0}"
export B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES="${B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES:-1048576}"
export B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES="${B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES:-0}"
# Auto-gated on nv_get_compound_order in /proc/kallsyms; pre-allocate 81,920 x 2 MiB pages/socket (320 GiB total)
# to back both the 188.9 GiB RAM Engram and Selene's 128 GiB prefix slab in 2 MiB MAP_HUGETLB (clean 4K fallback).
export FLARE_HOST_HUGETLB="${FLARE_HOST_HUGETLB:-1}"
export FLARE_COPY_GATE_DEFER_ACTIVE_PCT="${FLARE_COPY_GATE_DEFER_ACTIVE_PCT:-25}"

DISK_ARGS=()
if [[ "$PREFIX_CACHE_DISK_LIMIT" != "0" && "$PREFIX_CACHE_DISK_LIMIT" != "off" && -n "$PREFIX_CACHE_DISK_DIR" ]]; then
    mkdir -p "$PREFIX_CACHE_DISK_DIR"
    DISK_ARGS=(--prefix-cache-disk "$PREFIX_CACHE_DISK_DIR" --prefix-cache-drain-on-shutdown="$PREFIX_CACHE_DRAIN")
fi

echo "=== Serving DeepSeek-V4.1-Flash-1214 (SM89 TP8 Unified v3.1, Locked Dual Aliases) ==="
echo "  CORE_PATH:         $CORE_PATH"
echo "  LISTEN:            http://${HOST}:${PORT}"
echo "  PREFIX RAM / DISK: $PREFIX_CACHE_MEMORY (2M HugeTLB) / $PREFIX_CACHE_DISK_LIMIT (drain=$PREFIX_CACHE_DRAIN)"
echo "  SECURITY:          owner_header=${OWNER_HEADER:-off} admin_key=${ADMIN_API_KEY_FILE:+configured}${ADMIN_API_KEY_FILE:-disabled(403)} grpc=off"

# doctor.rs passes RmSetPCIERelaxedOrdering={1,2}, but stock-driver or gpu-unlock-ada consumer
# Ada hosts omit consumer ForceP2P RegistryDwords, so --bypass-performance-check is required.
exec "$FLARE_BIN" run "$CORE_PATH" \
    "${TRUST_ARGS[@]}" \
    "${SECURITY_ARGS[@]}" \
    --deployment ad102-tp8 \
    --tensor-parallel 8 \
    --gpus "$GPUS" \
    --offline \
    --verify-weights \
    --bypass-performance-check \
    --host "$HOST" \
    --port "$PORT" \
    --no-advertise \
    --model-alias "DeepSeek-V4.1-Flash-1214=steering_scale=0.0" \
    --model-alias "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0" \
    --scheduler-policy balanced \
    --max-concurrency 32 \
    --memory-limit=-2GiB \
    --kv-cache-limit memory \
    --kv-cache-extend off \
    --embedding-table-storage ram \
    --mtp-draft-tokens 7 \
    --mtp-adaptive-verification \
    --mtp-adaptive-verification-alpha 1 \
    --prefix-cache-memory "$PREFIX_CACHE_MEMORY" \
    --prefix-cache-disk-limit "$PREFIX_CACHE_DISK_LIMIT" \
    --lossless-kv-compression off \
    "${DISK_ARGS[@]}" \
    "$@"

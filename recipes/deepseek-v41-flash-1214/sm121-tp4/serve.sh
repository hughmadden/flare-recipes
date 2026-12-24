#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on SM121 TP4 (4x NVIDIA DGX Spark GB10 128 GB UMA,
# switched 200 GbE RoCEv2, Unified v3) with locked dual aliases (stock=0.0, Uncensored=1.0),
# Pure Leviathan Copy-Drafting (W=16/32/64), sub-page 512 B O_DIRECT + 8 GiB mlock
# RowCache Disk Engram (--embedding-table-workers 2, VmSwap=0 B), 22.97M live UMA KV
# (--memory-limit=-10GiB, --prefix-cache-memory 0), and optional 192 GiB/node NVMe L3 KV.
#
# For 3-model serving (Normal + Uncensored + Auto), run ../gateway/serve-gateway.sh
# in front of rank0's Helios HTTP endpoint.
#
# Usage (start on all 4 nodes):
#   RENDEZVOUS=<RANK0_ROCE_IP>:29800 CACHE_DIR=/data/flare-cache ./serve.sh rank0 [CORE_PATH]
#   RENDEZVOUS=<RANK0_ROCE_IP>:29800 CACHE_DIR=/data/flare-cache ./serve.sh rank1
#   (and rank2, rank3 on the other two nodes)
set -euo pipefail

ROLE="${1:?Usage: ./serve.sh rank0|rank1|rank2|rank3 [CORE_PATH] [extra flare run flags...]}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$SCRIPT_DIR/config.toml.example}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare 2>/dev/null || echo /usr/local/bin/flare)}"
RENDEZVOUS="${RENDEZVOUS:?Set RENDEZVOUS=<RANK0_ROCE_IP>:29800}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MEMORY_LIMIT="${MEMORY_LIMIT:--10GiB}"
EMBEDDING_TABLE_WORKERS="${EMBEDDING_TABLE_WORKERS:-2}"
ENABLE_KV_DISK="${ENABLE_KV_DISK:-1}"
KV_DISK_LIMIT="${KV_DISK_LIMIT:-192G}"
KV_DISK_DIR="${KV_DISK_DIR:-$CACHE_DIR/sm121-tp4/kv-disk}"
KV_DISK_DRAIN="${KV_DISK_DRAIN:-120s}"

# Item 22: keep trust material outside writable $CACHE_DIR (e.g. a read-only /etc/flare/trust mount).
TRUST_DIR="${TRUST_DIR:-/etc/flare/trust}"
if [[ -f "$TRUST_DIR/development-publisher.json" ]]; then
    DEFAULT_PUBLISHER_KEYS="$TRUST_DIR/development-publisher.json"
    DEFAULT_TRUST_STORE="$TRUST_DIR/trust.toml"
else
    DEFAULT_PUBLISHER_KEYS="$CACHE_DIR/sm121-tp4/development-publisher.json"
    DEFAULT_TRUST_STORE="$CACHE_DIR/sm121-tp4/approved/trust.toml"
fi
PUBLISHER_KEYS="${PUBLISHER_KEYS:-$DEFAULT_PUBLISHER_KEYS}"
TRUST_STORE="${TRUST_STORE:-$DEFAULT_TRUST_STORE}"

# Security controls (Item 1, Item 2, N1 — applied on rank0 HTTP server):
API_KEY_FILE="${API_KEY_FILE:-}"
ADMIN_API_KEY_FILE="${ADMIN_API_KEY_FILE:-}"
OWNER_HEADER="${OWNER_HEADER:-X-Flare-Owner}"

if [[ -r /proc/sys/vm/nr_hugepages && "$(cat /proc/sys/vm/nr_hugepages)" != "0" ]]; then
    echo "ERROR: vm.nr_hugepages must be 0 on GB10 UMA hosts!" >&2
    exit 2
fi

if [[ ! -x "$FLARE_BIN" ]]; then
    echo "ERROR: Native flare binary not found or not executable: $FLARE_BIN" >&2
    exit 1
fi

if [[ ! -f "$PUBLISHER_KEYS" ]]; then
    echo "ERROR: Publisher key profile not found: $PUBLISHER_KEYS" >&2
    echo "Run ./export.sh first (copy development-publisher.json to all 4 nodes) or set PUBLISHER_KEYS." >&2
    exit 1
fi

RUN_HELP="$("$FLARE_BIN" run --help 2>&1 || true)"
if ! grep -q -- '--model-alias' <<<"$RUN_HELP"; then
    echo "ERROR: $FLARE_BIN lacks --model-alias (stock upstream build detected)." >&2
    echo "       Build the image from sm121-tp4/Dockerfile to pull the published ds41-1214-unified-v3 pins." >&2
    exit 1
fi

[[ -d "$(dirname "$TRUST_STORE")" ]] || mkdir -p "$(dirname "$TRUST_STORE")"

case "$TRUST_STORE" in
    "$CACHE_DIR"/*)
        echo "WARNING (Item 22): TRUST_STORE ($TRUST_STORE) is inside writable CACHE_DIR; move trust files to a read-only TRUST_DIR (e.g. /etc/flare/trust) for production." >&2
        ;;
esac
if [[ -f "$(dirname "$PUBLISHER_KEYS")/development-signing-key.pem" || -f "$CACHE_DIR/sm121-tp4/development-signing-key.pem" ]]; then
    echo "WARNING (Item 22): development-signing-key.pem found on serving host; move signing keys off serving hosts after export." >&2
fi

RANK0_SECURITY_ARGS=()
if [[ -n "$API_KEY_FILE" ]]; then
    RANK0_SECURITY_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
if [[ -n "$ADMIN_API_KEY_FILE" ]]; then
    RANK0_SECURITY_ARGS+=(--admin-api-key-file "$ADMIN_API_KEY_FILE")
fi
if [[ -n "$OWNER_HEADER" && "$OWNER_HEADER" != "off" ]]; then
    RANK0_SECURITY_ARGS+=(--owner-header "$OWNER_HEADER")
fi

RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/sm121-tp4/config.resolved.toml}"
python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.write_text(src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir), encoding="utf-8")
PY

if [[ ! -f "$TRUST_STORE" ]]; then
    echo "NOTE: $TRUST_STORE does not exist yet." >&2
    echo "      Enroll your local publisher key once on rank0 and replicate approved/trust.toml across all 4 nodes." >&2
fi

export HOME="$FLARE_HOME"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

COMMON_ARGS=(
    --config "$RESOLVED_CONFIG"
    --publisher-keys "$PUBLISHER_KEYS"
    --trust-store "$TRUST_STORE"
    --gpus 0
    --roce-switch-only
    --verify-weights
    --memory-limit="$MEMORY_LIMIT"
    --max-concurrency 32
    --scheduler-policy balanced
    --kv-cache-limit memory
    --kv-cache-extend off
    --lossless-kv-compression off
    --mtp-draft-tokens 7
    --mtp-adaptive-verification
    --prefix-cache-memory 0
    --embedding-table-storage disk
    --embedding-table-resident-scales
    --embedding-table-cache-size 8GiB
    --embedding-table-workers "$EMBEDDING_TABLE_WORKERS"
    --offline
)

if [[ "$ENABLE_KV_DISK" == "1" && "$KV_DISK_LIMIT" != "0" && "$KV_DISK_LIMIT" != "off" ]]; then
    mkdir -p "$KV_DISK_DIR"
    COMMON_ARGS+=(
        --prefix-cache-disk "$KV_DISK_DIR"
        --prefix-cache-disk-limit "$KV_DISK_LIMIT"
        --prefix-cache-max-age 168h
        --prefix-cache-drain-on-shutdown="$KV_DISK_DRAIN"
    )
fi

case "$ROLE" in
    rank0)
        CORE_PATH="${CORE_PATH:-}"
        if [[ $# -gt 0 && "${1:-}" != -* ]]; then
            CORE_PATH="$1"
            shift
        fi
        if [[ -z "$CORE_PATH" ]]; then
            SEARCH_ROOT="$CACHE_DIR/sm121-tp4/cores"
            if [[ -d "$SEARCH_ROOT" ]]; then
                CORE_PATH="$(find "$SEARCH_ROOT" -name 'model.safetensors' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
            fi
        fi
        if [[ -z "$CORE_PATH" || ! -f "$CORE_PATH" ]]; then
            echo "ERROR: Could not locate exported model.safetensors core. Run ./export.sh rank0 first or pass CORE_PATH." >&2
            exit 4
        fi
        echo "=== Serving DeepSeek-V4.1-Flash-1214 (SM121 TP4 Unified v3.1, rank0, Locked Dual Aliases) ==="
        echo "  CORE_PATH:         $CORE_PATH"
        echo "  RENDEZVOUS:        $RENDEZVOUS"
        echo "  LISTEN:            http://${HOST}:${PORT}"
        echo "  DISK ENGRAM:       512 B O_DIRECT + 8 GiB mlock RowCache (workers=${EMBEDDING_TABLE_WORKERS})"
        echo "  NVME L3 KV:        ENABLE_KV_DISK=${ENABLE_KV_DISK} (${KV_DISK_LIMIT}/node, drain=${KV_DISK_DRAIN})"
        echo "  SECURITY:          owner_header=${OWNER_HEADER:-off} admin_key=${ADMIN_API_KEY_FILE:+configured}${ADMIN_API_KEY_FILE:-disabled(403)} grpc=off"
        exec "$FLARE_BIN" run "$CORE_PATH" \
            --rank 0 \
            --rendezvous "$RENDEZVOUS" \
            --host "$HOST" \
            --port "$PORT" \
            --no-advertise \
            "${RANK0_SECURITY_ARGS[@]}" \
            --model-alias "DeepSeek-V4.1-Flash-1214=steering_scale=0.0" \
            --model-alias "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0" \
            "${COMMON_ARGS[@]}" \
            "$@"
        ;;
    rank1|rank2|rank3)
        RANK="${ROLE#rank}"
        echo "=== Serving DeepSeek-V4.1-Flash-1214 (SM121 TP4 Unified v3, rank=${RANK}, rendezvous=${RENDEZVOUS}) ==="
        exec "$FLARE_BIN" run \
            --rank "$RANK" \
            --rendezvous "$RENDEZVOUS" \
            "${COMMON_ARGS[@]}" \
            "$@"
        ;;
    *)
        echo "ERROR: ROLE must be rank0, rank1, rank2, or rank3 (got: $ROLE)" >&2
        exit 2
        ;;
esac

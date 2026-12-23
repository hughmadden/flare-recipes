#!/usr/bin/env bash
# Multi-rank self-export for DeepSeek-V4.1-Flash-1214 on SM121 TP4
# (4x NVIDIA DGX Spark GB10 128 GB UMA, switched 200 GbE RoCEv2, Unified v3).
# Built from our public unified-ds41-20261222 fork branches (tag: ds41-1214-unified-v3):
#   - https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222
#
# Keeps the 32-layer DeepSeek Vision tower ALWAYS ON (--image-concurrency 4),
# uses stock MXFP8 draft body + #570 norm-weighted MSE NVFP4 draft head,
# Pure Leviathan Copy-Drafting (--copy-drafting, W=16/32/64), B>1 packed burst
# prefill (--packed-prefill), 48-SM FusedRouterTopK, optional Stage-1 LocalSpark
# GlobalKVTap (--global-kv-tap-checkpoint), and WARMIND dual-alias steering.
#
# Run simultaneously on all 4 DGX Spark nodes (rank0 starts export; rank1..3 join):
#   RENDEZVOUS=<RANK0_ROCE_IP>:29630 CACHE_DIR=/data/flare-cache \
#   MODEL_SOURCE=/data/models/DeepSeek-V4.1-Flash-1214 \
#   SIDECAR_PATH=/data/sidecars/warmind-1214-steering.safetensors \
#   ./export.sh rank0
#
#   RENDEZVOUS=<RANK0_ROCE_IP>:29630 CACHE_DIR=/data/flare-cache ./export.sh rank1
#   (and rank2, rank3 on the other two nodes)
set -euo pipefail

ROLE="${1:?Usage: ./export.sh rank0|rank1|rank2|rank3 [extra ignition flags...]}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$SCRIPT_DIR/config.toml.example}"
RENDEZVOUS="${RENDEZVOUS:?Set RENDEZVOUS=<RANK0_ROCE_IP>:29630}"

MODEL_SOURCE="${MODEL_SOURCE:-deepseek-v4.1-flash-1214}"
MODEL_REVISION="${MODEL_REVISION:-1589ebaad349c28fa53ee02584ff0b48c1728522}"
SIDECAR_PATH="${SIDECAR_PATH:-$CACHE_DIR/inputs/sidecars/warmind-1214-steering.safetensors}"
EXPECTED_SIDECAR_SHA256="eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"
# Optional: path to extracted Stage-1 LocalSpark GlobalKVTap canonical directory
# (containing global_kv_tap.safetensors, mtp_merged.safetensors, global_kv_tap_config.json).
GLOBAL_KV_TAP_CKPT="${GLOBAL_KV_TAP_CKPT:-}"

PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-8192}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
SPEC_TOKEN_CAPACITY="${SPEC_TOKEN_CAPACITY:-256}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-80}"

if [[ -r /proc/sys/vm/nr_hugepages && "$(cat /proc/sys/vm/nr_hugepages)" != "0" ]]; then
    echo "ERROR: vm.nr_hugepages must be 0 on GB10 UMA hosts (static hugepages steal live GPU KV)!" >&2
    exit 2
fi

if grep -qE "(^|[[:space:]])(--roce-ring|--roce-chain)([[:space:]]|$)" <<<"$*"; then
    echo "ERROR: switched 200 GbE RoCEv2 mesh forbids --roce-ring and --roce-chain" >&2
    exit 6
fi

mkdir -p "$CACHE_DIR"/sm121-tp4/{cores,kernels,staging} "$CACHE_DIR/inputs/hub" "$FLARE_HOME/.config/flare"
ulimit -Sn 65536 2>/dev/null || true

RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/sm121-tp4/config.resolved.toml}"
python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.write_text(src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir), encoding="utf-8")
PY

export HOME="$FLARE_HOME"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CACHE_DIR/inputs/hub}"

case "$ROLE" in
    rank0)
        if [[ ! -f "$SIDECAR_PATH" ]]; then
            echo "ERROR: Steering sidecar not found: $SIDECAR_PATH" >&2
            echo "Download pure safetensors sidecar from jcartu/WARMIND-1214-Steering-Sidecar:" >&2
            echo "  hf download jcartu/WARMIND-1214-Steering-Sidecar warmind-1214-steering.safetensors --revision 5f0776ccd27039f81789e1ef899389462a1f0000 --local-dir \"$(dirname "$SIDECAR_PATH")\"" >&2
            exit 1
        fi
        ACTUAL_SHA="$(sha256sum "$SIDECAR_PATH" | awk '{print $1}')"
        if [[ "$ACTUAL_SHA" != "$EXPECTED_SIDECAR_SHA256" ]]; then
            echo "ERROR: Sidecar SHA-256 mismatch: $ACTUAL_SHA != $EXPECTED_SIDECAR_SHA256" >&2
            exit 1
        fi

        REVISION_ARGS=()
        if [[ -d "$MODEL_SOURCE" ]]; then
            REVISION_ARGS=(--repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214)
        else
            REVISION_ARGS=(--revision "$MODEL_REVISION")
        fi

        TAP_ARGS=()
        if [[ -n "$GLOBAL_KV_TAP_CKPT" ]]; then
            if [[ ! -f "$GLOBAL_KV_TAP_CKPT/global_kv_tap.safetensors" ]]; then
                echo "ERROR: GLOBAL_KV_TAP_CKPT missing global_kv_tap.safetensors: $GLOBAL_KV_TAP_CKPT" >&2
                exit 10
            fi
            TAP_ARGS=(--global-kv-tap-checkpoint "$GLOBAL_KV_TAP_CKPT")
        fi

        echo "=== Exporting DeepSeek-V4.1-Flash-1214 (SM121 TP4 Unified v3, rank0, Vision ALWAYS ON) ==="
        echo "  MODEL_SOURCE:      $MODEL_SOURCE"
        echo "  RENDEZVOUS:        $RENDEZVOUS"
        echo "  SIDECAR_PATH:      $SIDECAR_PATH (sha256 verified)"
        echo "  GLOBAL_KV_TAP:     ${GLOBAL_KV_TAP_CKPT:-disabled}"

        exec python3 -m hyperflare_recipes.cli export "$MODEL_SOURCE" \
            "${REVISION_ARGS[@]}" \
            --config "$RESOLVED_CONFIG" \
            --ranks 4 \
            --rendezvous "$RENDEZVOUS" \
            --gpus 0 \
            --image-concurrency "$IMAGE_CONCURRENCY" \
            --max-concurrency "$MAX_CONCURRENCY" \
            --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
            --mtp-draft-tokens 7 \
            --speculative-token-capacity "$SPEC_TOKEN_CAPACITY" \
            --speculative-graph-budget "$SPEC_GRAPH_BUDGET" \
            --steering-sidecar "$SIDECAR_PATH" \
            --expert-scale-compression csf \
            --mla-compute-mode bf16 \
            --draft-head-quantization nvfp4 \
            --markov-head-quantization fp8 \
            "${TAP_ARGS[@]}" \
            --copy-drafting \
            --packed-prefill \
            --row-shard-prefill \
            --row-shard-attention \
            --vocabulary-parallel-sampling \
            "$@"
        ;;
    rank1|rank2|rank3)
        RANK="${ROLE#rank}"
        echo "=== Joining SM121 TP4 Unified v3 Export (rank=${RANK}, rendezvous=${RENDEZVOUS}) ==="
        exec python3 -m hyperflare_recipes.cli join "$RENDEZVOUS" \
            --config "$RESOLVED_CONFIG" \
            --rank "$RANK" \
            --ranks 4 \
            --gpu 0 \
            "$@"
        ;;
    *)
        echo "ERROR: ROLE must be rank0, rank1, rank2, or rank3 (got: $ROLE)" >&2
        exit 2
        ;;
esac

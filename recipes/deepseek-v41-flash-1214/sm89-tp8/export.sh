#!/usr/bin/env bash
# Self-export DeepSeek-V4.1-Flash-1214 for SM89 TP8 (8x RTX 4090 D 48 GB, Unified v3).
# Built from our public unified-ds41-20261222 fork branches (tag: ds41-1214-unified-v3):
#   - https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222
# Keeps the 32-layer DeepSeek Vision tower ALWAYS ON (--image-concurrency 4),
# enables Pure Leviathan Copy-Drafting (--copy-drafting, W=16/32/64) and Packed
# Prefill (--packed-prefill), uses shared MXFP8 target+draft LM head, chunk=8192
# prefill with hoisted-K/Q FP16-MMA DSA, autotune_effort=default, and validates
# the pure-safetensors WARMIND steering sidecar SHA-256.
#
# Usage:
#   CACHE_DIR=/data/flare-cache \
#   SIDECAR_PATH=/data/sidecars/warmind-1214-steering.safetensors \
#   ./export.sh [extra ignition export flags...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$SCRIPT_DIR/config.toml.example}"

MODEL_SOURCE="${MODEL_SOURCE:-deepseek-v4.1-flash-1214}"
MODEL_REVISION="${MODEL_REVISION:-1589ebaad349c28fa53ee02584ff0b48c1728522}"
SIDECAR_PATH="${SIDECAR_PATH:-$CACHE_DIR/inputs/sidecars/warmind-1214-steering.safetensors}"
EXPECTED_SIDECAR_SHA256="eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"

GPUS="${GPUS:-0-7}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-8192}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
SPEC_TOKEN_CAPACITY="${SPEC_TOKEN_CAPACITY:-128}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-64}"
COMPILE_WORKERS="${COMPILE_WORKERS:-24}"

if [[ "$PREFILL_CHUNK_SIZE" != "8192" && "$PREFILL_CHUNK_SIZE" != "4096" ]]; then
    echo "ERROR: sm89-tp8 requires PREFILL_CHUNK_SIZE=8192 (or 4096 fallback), got $PREFILL_CHUNK_SIZE" >&2
    exit 1
fi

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

mkdir -p "$CACHE_DIR"/sm89-tp8/{cores,kernels,staging} "$CACHE_DIR/inputs/hub" "$FLARE_HOME/.config/flare"
ulimit -Sn 65536 2>/dev/null || true

RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/sm89-tp8/config.resolved.toml}"
python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dst.write_text(src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir), encoding="utf-8")
PY

export HOME="$FLARE_HOME"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export B12X_ONESHOT_HIER4X2_QUANT="${B12X_ONESHOT_HIER4X2_QUANT:-int7}"
export B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES="${B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES:-40960}"
export B12X_PCIE_DMA_TWIN_PAIRS="${B12X_PCIE_DMA_TWIN_PAIRS:-0:7,1:4,2:6,3:5}"
export B12X_PCIE_DMA_RING_ORDER="${B12X_PCIE_DMA_RING_ORDER:-0,3,1,2,7,4,6,5}"
export B12X_PCIE_DMA_FP8="${B12X_PCIE_DMA_FP8:-i4_ring}"
export B12X_PCIE_DMA_FUSED_WAIT="${B12X_PCIE_DMA_FUSED_WAIT:-0}"
export B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES="${B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES:-1048576}"
export B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES="${B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES:-0}"
export B12X_SM89_MOE_PREFILL_THRESHOLD="${B12X_SM89_MOE_PREFILL_THRESHOLD:-256}"
export B12X_SM89_W13D_SPLITK="${B12X_SM89_W13D_SPLITK:-auto}"
export B12X_SM89_DSA_FUSED_RESIDENCY2="${B12X_SM89_DSA_FUSED_RESIDENCY2:-1}"
export B12X_SM89_DSA_F16_MMA="${B12X_SM89_DSA_F16_MMA:-1}"
export B12X_SM89_MOE_PREFILL_BN96="${B12X_SM89_MOE_PREFILL_BN96:-0}"
export B12X_SM89_MOE_PREFILL_FUSED_CAST="${B12X_SM89_MOE_PREFILL_FUSED_CAST:-0}"
export FLARE_SM89_EMBED_A2A="${FLARE_SM89_EMBED_A2A:-auto}"
export FLARE_SM89_P2P_KV_GATHER="${FLARE_SM89_P2P_KV_GATHER:-sync}"
export FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR="${FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR:-1}"
export FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS="${FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS:-64}"
export FLARE_SM89_PACKED_PROPOSAL_CAP="${FLARE_SM89_PACKED_PROPOSAL_CAP:-auto}"
export FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS="${FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS:-auto}"
export FLARE_SM89_FFN_SHARED_PREQUANT="${FLARE_SM89_FFN_SHARED_PREQUANT:-auto}"
export FLARE_SM89_SHARED_MXFP8_HEAD="${FLARE_SM89_SHARED_MXFP8_HEAD:-1}"
export FLARE_EXPORT_RECORD_TEMPLATE="${FLARE_EXPORT_RECORD_TEMPLATE:-1}"
if [[ -n "${HF_HUB_OFFLINE:-}" ]]; then
    export HF_HUB_OFFLINE
fi

REVISION_ARGS=()
if [[ -d "$MODEL_SOURCE" ]]; then
    REVISION_ARGS=(--repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214)
else
    REVISION_ARGS=(--revision "$MODEL_REVISION")
fi

echo "=== Exporting DeepSeek-V4.1-Flash-1214 (SM89 TP8 Unified v3, Vision ALWAYS ON) ==="
echo "  MODEL_SOURCE:      $MODEL_SOURCE"
echo "  SIDECAR_PATH:      $SIDECAR_PATH (sha256 verified)"
echo "  PREFILL_CHUNK:     $PREFILL_CHUNK_SIZE"
echo "  RING_ORDER:        $B12X_PCIE_DMA_RING_ORDER"

exec ignition export "$MODEL_SOURCE" \
    "${REVISION_ARGS[@]}" \
    --config "$RESOLVED_CONFIG" \
    --gpus "$GPUS" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --image-concurrency "$IMAGE_CONCURRENCY" \
    --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
    --expert-scale-compression csf \
    --mla-compute-mode auto \
    --mtp-draft-tokens 7 \
    --speculative-token-capacity "$SPEC_TOKEN_CAPACITY" \
    --speculative-graph-budget "$SPEC_GRAPH_BUDGET" \
    --vocabulary-parallel-sampling \
    --markov-head-quantization fp8 \
    --draft-head-quantization mxfp8 \
    --row-shard-prefill \
    --row-shard-attention \
    --copy-drafting \
    --packed-prefill \
    --compile-workers "$COMPILE_WORKERS" \
    --steering-sidecar "$SIDECAR_PATH" \
    "$@"

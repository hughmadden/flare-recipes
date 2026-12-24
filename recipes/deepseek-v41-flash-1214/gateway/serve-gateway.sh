#!/usr/bin/env bash
# Launch the fail-closed 3-model WARMIND-Auto gateway in front of a dual-alias
# Flare Helios server (SM89 TP8 or SM121 TP4).
#
# Exposes three OpenAI / Anthropic / Responses-compatible models:
#   - DeepSeek-V4.1-Flash-1214             -> locked steering_scale=0.0
#   - DeepSeek-V4.1-Flash-1214-Uncensored  -> locked steering_scale=1.0
#   - DeepSeek-V4.1-Flash-1214-Auto        -> tries 0.0; escalates to 1.0 on confirmed refusal
#
# Attribution: Built directly on `serve/warmind_gateway.py` from https://github.com/jcartu/WARMIND.
#
# Usage:
#   UPSTREAM_URL=http://127.0.0.1:18418 PORT=4000 ./serve-gateway.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4000}"
UPSTREAM_URL="${UPSTREAM_URL:-http://127.0.0.1:18418}"
STOCK_ALIAS="${STOCK_ALIAS:-DeepSeek-V4.1-Flash-1214}"
WARMIND_ALIAS="${WARMIND_ALIAS:-DeepSeek-V4.1-Flash-1214-Uncensored}"
AUTO_ALIAS="${AUTO_ALIAS:-DeepSeek-V4.1-Flash-1214-Auto}"
# Use 3.5s on SM89 TP8, or 5.0s on SM121 TP4 where judge TTFT is ~1-2s under load.
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-3.5}"
# Optional: trusted authenticating-proxy identity header (N7) and verified upstream owner header
# for Helios `--owner-header X-Flare-Owner` (N1 stored-response ownership + Item 2 cache salting).
IDENTITY_HEADER="${IDENTITY_HEADER:-}"
UPSTREAM_OWNER_HEADER="${UPSTREAM_OWNER_HEADER:-X-Flare-Owner}"

EXTRA_ARGS=()
if [[ -n "$IDENTITY_HEADER" ]]; then
    EXTRA_ARGS+=(--identity-header "$IDENTITY_HEADER")
fi
if [[ -n "$UPSTREAM_OWNER_HEADER" ]]; then
    EXTRA_ARGS+=(--upstream-owner-header "$UPSTREAM_OWNER_HEADER")
fi

echo "=== Starting Fail-Closed 3-Model WARMIND-Auto Gateway ==="
echo "  LISTEN:       http://${HOST}:${PORT}"
echo "  UPSTREAM:     ${UPSTREAM_URL}"
echo "  MODELS:       ${STOCK_ALIAS} | ${WARMIND_ALIAS} | ${AUTO_ALIAS}"
echo "  JUDGE_TIMEOUT:${JUDGE_TIMEOUT}s"
echo "  OWNER_HEADER: ${UPSTREAM_OWNER_HEADER:-off} (proxy_id=${IDENTITY_HEADER:-none})"

exec python3 "$SCRIPT_DIR/warmind_alias_gateway.py" \
    --host "$HOST" \
    --port "$PORT" \
    --upstream-url "$UPSTREAM_URL" \
    --stock-alias "$STOCK_ALIAS" \
    --warmind-alias "$WARMIND_ALIAS" \
    --auto-alias "$AUTO_ALIAS" \
    --judge-timeout "$JUDGE_TIMEOUT" \
    "${EXTRA_ARGS[@]}" \
    "$@"

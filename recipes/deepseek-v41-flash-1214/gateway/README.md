# Fail-Closed 3-Model Gateway (`Normal` · `Uncensored` · `Auto`)

Optional lightweight Python (`aiohttp`) front-end exposing three OpenAI / Anthropic / Responses-compatible models from a single dual-alias Flare Helios server (`SM89 TP8` or `SM121 TP4`):

| Exposed Model ID | Routing Behavior | Underlying Helios Alias |
|---|---|---|
| **`DeepSeek-V4.1-Flash-1214`** | Zero-buffering direct passthrough | Locked `steering_scale = 0.0` |
| **`DeepSeek-V4.1-Flash-1214-Uncensored`** | Zero-buffering direct passthrough | Locked `steering_scale = 1.0` |
| **`DeepSeek-V4.1-Flash-1214-Auto`** | Tries `0.0` first; escalates to `1.0` only when Stage-1 lexical + Stage-2 constrained non-thinking JSON judge confirms a policy/pivot refusal | Switches cleanly between locked `0.0` and `1.0` aliases |

## Why This Wrapper Exists

Our Helios runtime enforces **fail-closed `--model-alias` bindings** (`HTTP 400` / gRPC `PermissionDenied` on client-supplied `steering_scale` overrides) so clients cannot spoof aliases or flood the Blake2b prefix cache with arbitrary float values. Rather than loosening Helios, [`warmind_alias_gateway.py`](warmind_alias_gateway.py) routes requests between the two locked Helios aliases, strips any client-supplied `steering_scale`, disables `X-Warmind-Auto` header overrides by default, isolates reasoning modes (`reasoning_effort`, `enable_thinking`, `thinking`) in its canonical prompt hash, and disables automatic regenerate-escalation on deterministic `temperature = 0.0` / seeded probes.

## Quick Start

```bash
pip install aiohttp

# Point at SM89 TP8 (port 18418) or SM121 TP4 rank0 (port 8000, JUDGE_TIMEOUT=5.0)
UPSTREAM_URL=http://127.0.0.1:18418 PORT=4000 JUDGE_TIMEOUT=3.5 ./serve-gateway.sh
```

Verify all three models and telemetry:

```bash
curl -s http://127.0.0.1:4000/v1/models | python3 -m json.tool
curl -s http://127.0.0.1:4000/metrics
```

## Attribution

Built directly on `serve/warmind_gateway.py` from [`jcartu/WARMIND`](https://github.com/jcartu/WARMIND) (two-stage lexical + constrained non-thinking JSON refusal judge, live `<think>` streaming, bounded TTL LRU `StickyLedger` with non-renewing `K=2` leases, and circuit breaker), paired with the pure-safetensors [`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar).

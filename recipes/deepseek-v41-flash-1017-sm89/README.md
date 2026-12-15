# DeepSeek-V4.1-Flash-1017 on 8× RTX 4090 D 48 GB (`SM89 TP8`, Waves 1–14)

Native Ada Lovelace (`SM89` / `AD102`) port of Local Inference Lab's Flare stack serving **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`552B` MoE / `769B` with host-RAM Engram, **MoonViT Vision ALWAYS ON**, DSpark `MTP-7` speculation) at **TP8** on **8× unlocked RTX 4090 D 48 GB** (`384 GB` aggregate VRAM, dual-socket PCIe Gen4) — clearing **96–100%** of Local Inference Lab's published 600 W `4× RTX PRO 6000 Blackwell` Workstation reference on 5 of 6 decode metrics at roughly half the hardware cost.

- **Standalone Reproducibility Repo:** [`https://github.com/hughmadden/flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89) (`main @ fd5d6ec5c11f`, Apache-2.0, complete `Dockerfile`, `config/flare-sm89.toml`, `probe_topology.sh`, `tune_pcie_host.sh`, `export_ds41_tp8_sm89.sh`, `serve_ds41_tp8_sm89.sh`, and raw benchmark JSONs)
- **Public Engineering Report:** [`https://turquoisebay.ai/share/flare-ds41-sm89/`](https://turquoisebay.ai/share/flare-ds41-sm89/)
- **Status:** Published & Verified (Waves 0–14, 28 live 8-GPU benchmark runs, `0` errors)

---

## 1. Public Fork Branches & Pinned Commits (`sm89-4090d-tp8`)

| Fork Repository | Public Branch | Wave 14 Shipped Commit | Branch HEAD (`+runtime overlays`) | Key SM89 & Runtime Customizations |
|---|---|---|---|---|
| [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer/tree/sm89-4090d-tp8) | `sm89-4090d-tp8` | `16d1b4dd55eb` | `9bf66487cd30` | `Sm80CpAsyncPipeline`, unpadded 32-aligned SM89 W4A8 MXFP4 MoE (`I_local=288`, eliminates `+11.49 GiB/GPU` padding OOM), inline CSF, Stream-K, 0-ULP burst stores, 114-SM `TopKReduce` (`M>64`), K32 MXFP8/BF16 dense GEMM/GEMV, native SM89 compressed sparse MLA & FP8 QK MMA, hardware-redux `route_topk` (`M>=1024`), dual-socket Hier-4+4 INT7 Oneshot (`cos=0.99987`), adaptive `i6_ring`/`i4_ring` CE-DMA, 4-band bidirectional `RingGather`. |
| [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-4090d-tp8) | `sm89-4090d-tp8` | `6bf50870e356` | `0defd0de8ba0` | DeepSeek-V4.1-Flash TP8 Lean VRAM layout, SM89 routing/collective wiring, 32-row aligned TP8 row-sharded prefill & attention (`FLARE_ROW_SHARD_MIN_SHARD_ALIGN=32`), scratch-arena `PreparedFusedSwiGLUDown` (`+131k` live KV), pre-slot fused mHC validation, FP8 MLA unlock, DSpark + copy-verify wiring. |
| [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-4090d-tp8) | `sm89-4090d-tp8` | `65d2016e2e88` | `543d9c55b5d8` | SM89/`ad102` platform gating across Ignition/Helios/Heliopause/CLI, NUMA-pinned rank & Engram threads, `cuDeviceCanAccessPeer` Linux doctor fallback, coalesced async HtoD (`+13.7%` C1), **`18.1×` faster CUDA graph capture** (`687.2 s → 37.9 s`, `#559`), Prometheus histograms/KV gauges, Engram `io_uring`, Selene NVMe coalescing. |

---

## 2. Performance Benchmark Card (LIL `1.7.1 standard/1` + Headline Quartet)

All runs keep **MoonViT Vision ALWAYS ON** (`--image-concurrency 4`), host-RAM Engram, DSpark `MTP-7`, and stock `425 W` card power limit (measured **`247–264 W`** active avg, **`62–75 °C`** peak, zero thermal throttling).

### 2.1 Synthetic External-Leaderboard Reference — `llm-inference-bench` (`LIL` `1.7.1`, matrix `standard/1`, SAM off)

Measured on the shipped Wave 14 RSA build (`i6_ring`, `2.50M` live KV) for direct comparison against external LIL leaderboards (synthetic short/independent context — not an agentic `300k` concurrency proxy):

| `LIL 1.7.1 standard/1` Metric | `C = 1` | `C = 8` | `C = 16` |
|---|---:|---:|---:|
| **Decode `ctx = 0`** (`tok/s`) | `316.9` | `1,146.2` | **`1,583.3`** |
| **Decode `ctx = 64k`** (`tok/s`) | `296.8` | `1,102.1` | **`1,489.9`** |
| **Decode `ctx = 128k`** (`tok/s`) | `296.2` | `1,026.6` | **`1,444.2`** |
| **Cold Prefill `32k` / `128k`** | **`28,607 tok/s`** (`1.128 s` TTFT) | — | **`30,065 tok/s`** (`4.275 s` TTFT) |

### 2.2 Headline Quartet — Shipped Wave 14 RSA vs. Blackwell Baselines (`bench_flare_ds41.py`, Short-Context `~2k` Decode)

> **Context Regime Note:** Decode rows `2a` and `2b` below come from the earlier short-prompt `bench_flare_ds41.py` harness (`~2k` prompt; max cold prefill `128k`) — **not** a `300k + 4k/16k` warm-delta agentic matrix. Do not compare these short-context decode numbers directly against [`DeepSeek-V4.1-Flash-1214`](../deepseek-v41-flash-1214/README.md)'s `300k` warm-delta decode rows.

| Dimension | Wave 14 Shipped RSA (`i6_ring`, `2.50M` KV) | Large-KV Non-RSA (`4.79M` KV) | Opt-In `i4_ring` RSA (`2.41M` KV) | Best Across Waves 11–14 | LIL `4× PRO 6000` 600 W Ref (Published) |
|---|---:|---:|---:|---:|---:|
| **1. Cold Prefill `8k / 16k / 32k / 64k / 128k`** (`tok/s`) | `24.4k / 29.0k / 31.0k / 31.5k / 31.5k` (`3.92 s` @ 128k) | `17.6k / 19.8k / 20.1k / 19.0k / 16.7k` (`7.41 s` @ 128k) | **`26.0k / 31.1k / 33.4k / 33.9k / 33.5k`** (`3.69 s` @ 128k) | **`33,918` @ 64k** (`33,472` @ 128k) | `44.7k / 51.3k / 57.0k / 59.1k / 57.9k` |
| **2a. Decode `C = 1` (Short-Context `~2k`) — Coding \| Unique Prose** (`tok/s`) | **Code `541.8`** (`8.49 ms` sam) · **Prose `377.0`** (`7.63 ms` nosam) | Code `488.8` · Prose `409.3` (`7.50 ms`) | **Code `596.7`** (`8.60 ms` nosam) · Prose `394.5` | **Code `596.7` (`97.4%`)** · **Prose `443.9` (`96.5%`)** | Code `612.4` · Prose `460.1` |
| **2b. Decode `C > 1` (Short-Context `~2k`) — `C4 / C8 / C16 / C32` Unique** (`tok/s`) | `767.6 / 1,043.8 / 1,334.0 / 1,610.9` (`19.00 ms` @ C32) | `772.8 / 1,061.4 / 1,370.0 / 1,674.4` | `795.2 / 1,040.7 / 1,378.2 / 1,670.4` | `817.0 / 1,086.4 / `**`1,384.6 (100%)`**` / `**`1,683.1 (96.5%)`** | `866.3 / 1,120.5 / 1,384.3 / 1,743.4` |
| **3. Live GPU KV Cache** (tokens / `300k` eq.) | **`2,504,832` tok** (`22.5 GiB`, `8.3× 300k`, `237` snaps) | **`4,790,000` tok** (`~16.0× 300k`) | `2,410,000` tok (`8.0× 300k`) | Up to `4.79M` GPU + Selene RAM/NVMe | — |
| **4. Quality, Vision & Settings** | **MoonViT Vision ALWAYS ON** (`--image-concurrency 4`, Red 64×64 PNG check PASS), Sanity `17×23=391` PASS, `0` errors across Wave 14 `nosam`/`sam` + 19-req mixed stress. Core default thinking mode (`SAM` `--history-drafts` ON for `C1`/Coding, OFF for `C4–C32`/Prefill). | Same | Same *(higher 4-bit prefill wire quant noise)* | `0` errors across all 28 live runs | — |

---

## 3. Build Profiles & When to Choose Each

| Build Option | Export Toggle | Use Case |
|---|---|---|
| **Shipped Production (Default)** | `--row-shard-attention`, `DMA_FP8=i6_ring` | Best balance: `31.5k` 128k prefill, `541.8` Coding `C=1`, `1,610.9` `C32`, `2.50M` live VRAM KV. |
| **Large-KV Mode** | `ROW_SHARD_ATTENTION=0` | Nearly doubles live GPU KV (`4.79M` tokens) and boosts `C1`/`C32` decode when cold-prompt latency (`16.7k` @ 128k) is secondary. |
| **Prefill Overdrive (Opt-In)** | `DMA_FP8=i4_ring` | Pushes cold prefill to `33.9k` (64k) / `33.5k` (128k) at the cost of higher 4-bit wire quantization noise. |

---

## 4. Quickstart Deploy Instructions

For the full scripted workflow, clone our standalone public kit [`hughmadden/flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89):

```bash
# 1. Clone reproducibility kit and verify host PCIe/P2P topology (read-only)
git clone https://github.com/hughmadden/flare-ds41-sm89.git
cd flare-ds41-sm89
./scripts/probe_topology.sh

# 2. Preview and apply reversible PCIe tuning on a dedicated single-tenant host
sudo ./scripts/tune_pcie_host.sh apply --dry-run
sudo ./scripts/tune_pcie_host.sh apply

# 3. Build the CUDA 13.2.1 container from our three public sm89-4090d-tp8 forks
docker build -t flare-ds41-sm89:latest .

# 4. Download deepseek-ai/DeepSeek-V4.1-Flash-1017 and export the TP8 core (Vision ON)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir /data/models/DeepSeek-V4.1-Flash-1017
docker run --rm -it --gpus all --ipc=host \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --ulimit memlock=-1 --ulimit nofile=65536:65536 \
  -v /data/models:/data/models:ro -v /data/flare-cache:/data/flare-cache \
  -e MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017 \
  -e CACHE_DIR=/data/flare-cache \
  flare-ds41-sm89:latest \
  /opt/flare-sm89/scripts/export_ds41_tp8_sm89.sh

# 5. Serve with the native zero-Python Rust `flare` binary inside Docker
docker run --rm -it --gpus all --ipc=host --network=host \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --ulimit memlock=-1 --ulimit nofile=65536:65536 \
  -v /data/flare-cache:/data/flare-cache \
  -e CACHE_DIR=/data/flare-cache \
  flare-ds41-sm89:latest \
  /opt/flare-sm89/scripts/serve_ds41_tp8_sm89.sh
```

> **Note:** For new deployments targeting the newer `1214` checkpoint with native upstream `--steering-sidecar` and locked dual aliases, see [`recipes/deepseek-v41-flash-1214/`](../deepseek-v41-flash-1214/README.md).

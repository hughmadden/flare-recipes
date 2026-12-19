# DeepSeek-V4.1-Flash-1214 on `8× RTX 4090 D 48 GB` (`SM89 TP8`, Wave 4 RC)

Hardware-first Ada Lovelace (`SM89`) Flare port for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`1589ebaad349c28fa53ee02584ff0b48c1728522`) with the **32-layer DeepSeek Vision encoder (`deepseek_v41_vision`, `0.904 GiB`) ALWAYS ON** and pure-safetensors **`jcartu/WARMIND-1214-Steering-Sidecar`** (`5f0776ccd270`, SHA-256 `eef3a7cb...`) served through fail-closed dual aliases from a single resident GPU core:

- **`DeepSeek-V4.1-Flash-1214`** (`steering_scale = 0.0`)
- **`DeepSeek-V4.1-Flash-1214-Uncensored`** (`steering_scale = 1.0`)

Client-supplied `core_parameters` or `steering_scale` overrides are rejected fail-closed (`HTTP 400`), preventing alias spoofing and arbitrary-float Blake2b prefix-cache DoS.

> **Why we publish an `SM89` fork (and not `SM120`):** On Blackwell (`SM120`, e.g., `4× RTX PRO 6000 Max-Q`), upstream Flare `main` already achieves `47–49k tok/s` cold prefill out of the box when exported with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192`. On Ada Lovelace (`SM89`, `8× RTX 4090 D 48 GB`), Wave 4 RC brings Ada within `5–10%` of `4× RTX PRO 6000` on `128k–300k` cold prefill while **matching or beating `SM120` across decode (`C=1` through `C=32`, Coding Peak `+8%/+15%`, `300k` agentic `C=4/C=8`)** — all on our public **`sm89-ds41-1214`** branches below.

---

## 1. Published Public Component Repositories & Exact Pins

Every Dockerfile `ARG` in [`sm89-tp8/Dockerfile`](sm89-tp8/Dockerfile) defaults directly to these live public commits (zero `--build-arg` overrides required):

| Component | Public Repository & Branch (`sm89-ds41-1214`) | Pinned Commit SHA | Upstream Rebase Anchor |
|---|---|---|---|
| **Compiler & Rust Runtime** | [`hughmadden/hyperflare-inference@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ds41-1214) | [`376b95e0`](https://github.com/hughmadden/hyperflare-inference/commit/376b95e0890fe7c2361305809dc744ce9abef056) | `NVIDIA/hyperflare-inference@15547d84` |
| **Model Recipes & Wiring** | [`hughmadden/hyperflare-recipes@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-ds41-1214) | [`36db2e7f`](https://github.com/hughmadden/hyperflare-recipes/commit/36db2e7fe30ccb481e3205af083987c74267b82d) | `local-inference-lab/hyperflare-recipes@58c86ad8` |
| **Ada `b12x` Kernels & Collectives** | [`hughmadden/flashinfer@sm89-ds41-1214`](https://github.com/hughmadden/flashinfer/tree/sm89-ds41-1214) | [`9fb3cc8e`](https://github.com/hughmadden/flashinfer/commit/9fb3cc8ee86d37721cc962980d74b3b10caf5733) | `local-inference-lab/flashinfer@03328b4a` |

### Key `SM89` Wave 4 RC Customizations Over Upstream

1. **Ada `b12x` Kernels & PCIe Gen4 Collectives ([`hughmadden/flashinfer@sm89-ds41-1214`](https://github.com/hughmadden/flashinfer/tree/sm89-ds41-1214)):**
   - **SM89 MXFP4 DSA Indexer (`2.69×` faster @ `64k–300k`):** Hoists `K`/`Q` E2M1→E4M3 conversion and UE8M0 scale decode outside the head loop into a conflict-free `512 B` SMEM layout with optional FP16 MMA (`B12X_SM89_DSA_F16_MMA=1`, FP32-exact scale reassociation, `0`-ULP FP32 parity, `>=0.9995` top-512 recall) and residency-2 multi-query tiling (`q_tile=9`).
   - **Dual-socket PCIe Gen4 TP8 Collectives:** `Hier4x2 INT7` decode quantization (`>=40 KiB`) with configurable cross-socket twin pairs (`B12X_PCIE_DMA_TWIN_PAIRS=0:7,1:4,2:6,3:5`), single-piece `Ring1D i4_ring` / hybrid 2-phase DMA (`B12X_PCIE_DMA_FUSED_WAIT=0` to eliminate SM spin-wait starvation), NaN-safe `i4`/`i6` scale clamping, and 4-band bidirectional `RingGather`.
   - **Ada GEMM/MoE/mHC:** Calibrated SM89 MoE prefill threshold (`256`), narrow-N `Sm89Block32Gemm` tile selection, ephemeral-scratch Wave 13D dense FP8 Split-K, single-wave `Sm89ReadOnlyFnPartial` mHC fusion, and Wave 11A/12D Ada decode GEMVs.
2. **Model Recipes & Wiring ([`hughmadden/hyperflare-recipes@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-ds41-1214)):**
   - `chunk=8192` SM89 TP8 prefill with physical headroom budgeting, row-shard embedding `PreparedAllToAll` (`FLARE_SM89_EMBED_A2A=auto`, preserving 0-ULP Vision `VisionState.inject` alignment), and selective P2P KV gather (`FLARE_SM89_P2P_KV_GATHER=sync`, `max_factor=1`).
   - Shared quantized MXFP8 target+draft LM head (`--draft-head-quantization mxfp8` + `FLARE_SM89_SHARED_MXFP8_HEAD=1`, freeing `+100k+` GPU KV tokens), inline shared-FFN MXFP8 prequant (`FLARE_SM89_FFN_SHARED_PREQUANT=auto`), zero-overhead fused steering (`scale=0.0` fast-exit), stratified packed speculative proposal cap, wide-verify single-pass MLA extend, and Engram AllGather threshold tuning (`>=64` tokens).
3. **Ignition, Helios & Selene Runtime ([`hughmadden/hyperflare-inference@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ds41-1214)):**
   - **Host-VMM Unaliased Snapshot Pool:** Eliminates VRAM backing-page overhead for prefix snapshots (`0` VRAM backing pages across `1,191` snapshot slots).
   - **8-Stratum Monotonic Scheduler:** Same-family monotonic clamping, cross-stratum anti-discounting, TTL-filtered medians, and cold-boot `unknown_cost` recovery.
   - **Selene `2 MiB MAP_HUGETLB` Host Prefix Slab + Zero-Tax Deferral + NVMe Shutdown Drain:** Allocates the host prefix cache in `2 MiB` hugepages (`0 B` regular RAM, clean 4K fallback), defers opportunistic background D2H copyouts under active load while VRAM headroom `>25%` (`FLARE_COPY_GATE_DEFER_ACTIVE_PCT=25`), and flushes deferred copyouts cleanly on active-load `SIGTERM` (`--prefix-cache-drain-on-shutdown=on`).
   - **Template Graph Export (`FLARE_EXPORT_RECORD_TEMPLATE=1`):** Preserves `AUTO_FREE_ON_LAUNCH | USE_NODE_PRIORITY` flags without instantiating driver graph executables during export (`~2 GiB` lower peak export VRAM).
   - **Dual-Alias Lock & Host Support:** Fail-closed `--model-alias` (`HTTP 400` on client `core_parameters`), RTX 4090 D PCI ID `0x2685`, Linux `≤6.8` `io_uring` `#1026` fix, and NUMA-pinned `#836` offload workers.

---

## 2. Verified Performance Benchmark Card (`8× RTX 4090 D 48 GB`, Wave 4 RC vs `4× RTX PRO 6000` SM120)

All measurements come from verified Wave 4 RC qualification receipts (`reasoning_mode = "thinking"`, `reasoning_effort = "high"`, `temperature = 1.0`, `top_p = 1.0`, `max_tokens = 4096`, Vision 32L ViT ALWAYS ON, `113.6 GiB` 2 MiB HugeTLB RAM + `512 GiB` NVMe `drain=on`).

### 2.1 Absolute Highlights (`SM89 Wave 4 RC` vs `SM120` Equivalent)

| Dimension | `SM120` (`4× PRO 6000 96 GB`) | **`SM89` Wave 4 RC (`8× 4090 D 48 GB`)** | Δ vs `SM120` |
|---|---:|---:|---:|
| **Cold Prefill (`128k / 300k` Code & Prose)** | `46.8k / 45.6–48.6k tok/s` | **`43.7–44.2k / 43.4–43.9k tok/s`** (`2.9s / 6.9s`) | `-4.6%` to `-9.7%` |
| **Decode `C=1` (Coding Peak · `128k` LIL)** | `519.6 med / 534.4 max` · `249.8` | **`560.2 med / 615.3 max` · `322.3 tok/s`** | **`+7.8% / +15.1%` · `+29.0%`** |
| **Real `300k` Agentic `C=4 / C=8` (`s256` agg)** | `823–898` / `927–1,257` | **`799–953` (`206–224`/req) / `1,140–1,251` (`140–156`/req)** | **`-2.9%..+10.9%` / `-5.9%..+28.4%`** |
| **Peak Concurrency (`C=32`, LIL `0k / 128k`)** | `2,331 / 2,168` (`73 / 68`/req) | **`2,351 / 2,104 tok/s`** (`74 / 66`/req) | **`+0.9% / -2.9%`** |
| **Live KV & Warm Session Capacity** | `20.16M` VRAM (`67× 300k`) | **`5.01M` VRAM (`16× 300k`) + `113.6G` RAM (`~47×`) + `512G` NVMe (`~212×`)** | `-75.2%` VRAM (TP8 vs TP4 MLA) |

### 2.2 Full Mandatory Headline Quartet

| Headline Quartet Dimension | Verified Live Measurement (`SM89 TP8` Wave 4 RC) |
|---|---|
| **1. Prefill (Cold + Warm Δ + Cold-Restart NVMe)** | **Cold Stock:** `16k` `32.7k` Code / `36.4k` Prose · `128k` **`43.7k`** Code (`2.93 s`) / **`44.2k`** Prose (`2.92 s`) · **`300k`** **`43.4k`** Code (`6.91 s`) / **`43.9k`** Prose (`6.83 s`) (`+51–58%` vs W2C) · **Cold WARMIND:** `128k/300k` `42.5–43.5k` · **Warm `300k C=1` `+4k / +16k` Δ TTFT:** **`269–283 ms` / `594–595 ms`** (tied with SM120) · **Cold-Restart `16k` NVMe (`drain=on`, active `SIGTERM`):** **`101.8–106.7 ms` (`99.99%` hit, `0` CRC)**. |
| **2. Decode — Realistic `300k` Agentic (`C=1, C=4, C=8`, Code vs Prose & Mixed)** | **Code (`+4k / +16k` Δ, Stock `s256` agg · `/req`):** `C=1` **`380.3 / 437.7`** · `C=4` **`953.4 (218.7) / 941.9 (223.5)`** (`+10.9% / +4.9%` vs SM120) · **`C=8` `1,251.4 (156.2) / 1,204.6 (149.9)`** (`-0.4% / +28.4%` vs SM120; WARMIND `1,280.1 / 1,162.2`).<br/>**Prose (`+4k / +16k` Δ, Stock `s256` agg · `/req`):** `C=1` **`366.8 / 399.6`** · `C=4` **`799.4 (206.4) / 861.8 (211.4)`** · **`C=8` `1,160.0 (147.6) / 1,139.9 (140.1)`** (`+25.1% / -5.9%` vs SM120; WARMIND `1,145.3 / 1,191.5`).<br/>**Heterogeneous `300k` Mixed (`2C+2P` / `4C+4P`):** **`912.2–912.3` (`C=4`) / `1,178.1–1,265.3` (`C=8`)** (`99.8%` hit, `4/4` PASS). |
| **3. Live KV Cache Tiers & Concurrent Session Capacity** | **Hard concurrency cap (`--max-concurrency 32`):** up to `32` simultaneous active requests (`66–74 tok/s/user`).<br/>**GPU All-VRAM:** **`5,009,792` tokens** (`39,139` pages = **`16× 300k`** / `15× 300k+16k` / **`38× 128k`** / `25× 200k` / `4× 1M` active with zero RAM swap) + `1,191` Host-VMM snapshot slots (`0` VRAM backing).<br/>**Host RAM (`113.6 GiB` `100%` `2 MiB MAP_HUGETLB`, `112,812` slots):** **`~14.1M` tokens ≈ `~47× 300k`** (`~107× 128k`).<br/>**NVMe Disk (`512 GiB`, `drain=on`, `0` CRC):** **`~63.7M` tokens ≈ `~212× 300k`** (`~486× 128k`). Total tiered warm capacity: **`~82.9M` tokens ≈ `~275× 300k` sessions**. |
| **4. Quality, Vision, Fidelity & Release Gates** | **`reasoning_mode = "thinking"`, `reasoning_effort = "high"`** · **All `6/6` Qualification Gates PASS:** Vision+Tools **`56/56`** (`24/24` Vision + `4/4` Tools on **both** `0.0` & `1.0`), Spoof **`20/20`** (`HTTP 400`), Cross-Alias Isolation (`0` leak across RAM & NVMe restart), DSpark (`0.465` / `0.458`), Zero-Tax (`0 ns` background gate wait, `0` CRC), Non-Blocking `300k` (`4/4` short requests TTFT `777–1,173 ms`, max pause `196.4 ms`) · **Dynamic-Floor KLD (`1k/32k/128k` × Stock/WARMIND):** **`0.0068` nats** (`12/12` first-token match) · **Hygiene:** `0` CJK / `0` loops / `0` refusals / `0` errors across all matrix, mixed, and LIL runs. |

### 2.3 Secondary Synthetic External-Leaderboard Reference (`LIL v0.9.2 standard/1`, Local Loopback)

*Disclosure:* Synthetic `0k/64k/128k` sweeps (`llm-decode-bench v0.9.2`, `--max-tokens 2048 --standalone-prefill --coding-peak`, `DeepSeek-V4.1-Flash-1214`, local loopback, `12/12` clean, `0` CJK / `0` loops) are **not** realistic `300k` agentic concurrency and are included strictly for external-leaderboard comparison against `4× RTX PRO 6000` (`SM120`).

| Metric (`SM89 TP8` Wave 4 RC, Local Loopback) | `0k` / `8k` | `64k` | `128k` | Δ vs `SM120` (`0k / 64k / 128k`) |
|---|---:|---:|---:|---:|
| **Standalone Cold Prefill (`srv` / `cli` tok/s)** | `33,974` / `32,516` (`8k`) | **`44,639`** / `43,891` (`1.49 s`) | **`45,267`** / `44,683` (`2.93 s`) | `-11.7%` srv / `+59.9%` cli (`128k`) |
| **`cc1` Coding Peak (`5/5` runs)** | **`560.2` med / `615.3` max** | — | — | **`+7.8% / +15.1%`** |
| **Decode `C=1` (agg · GPU verify)** | **`343.2`** (`6.72 ms`) | **`342.3`** (`6.98 ms`) | **`322.3`** (`7.10 ms`) | **`+2.7% / +15.5% / +29.0%`** |
| **Decode `C=8` (agg · per-req)** | **`1,223.3`** (`152.9`/req) | **`1,187.6`** (`148.4`/req) | **`1,159.4`** (`144.9`/req) | **`+3.4% / +26.1% / +3.6%`** |
| **Decode `C=16` (agg · per-req)** | **`1,399.9`** (`87.5`/req) | **`1,534.0`** (`95.9`/req) | **`1,561.7`** (`97.6`/req) | `-17.8% / +71.8% / -6.2%` |
| **Decode `C=32` (agg · per-req)** | **`2,351.3`** (`73.5`/req) | **`2,191.9`** (`68.5`/req) | **`2,104.2`** (`65.8`/req) | **`+0.9% / -3.9% / -2.9%`** |

---

## 3. Declarative Profile Renderer (`profiles.py`)

Render the exact SM89 TP8 Wave 4 RC export/serve JSON plan offline (never executes commands or modifies host state):

```bash
# Inspect declarative JSON plan for sm89-tp8
python3 profiles.py sm89-tp8

# Verify the downloaded pure-safetensors steering sidecar SHA-256 and tensor layout
python3 profiles.py sm89-tp8 --sidecar /path/to/warmind-1214-steering.safetensors --check-sidecar

# Run offline contract tests (also verifies Dockerfile pins match sources.lock.json)
python3 -m pytest test_profiles.py
```

---

## 4. Step-by-Step Deployment Walkthrough (`8× RTX 4090 D 48 GB`)

1. **Apply dual-socket Ada host OS tuning** from [`docs/host-os-tuning.md`](../../docs/host-os-tuning.md):
   - Disable PCIe ACS on GPU root ports, enable 64G Above-4G / ReBAR, disable ECC, and set `NVreg_RegistryDwords="RmSetPCIERelaxedOrdering=2"` (plus `gpu-unlock-ada` P2P if your driver/host requires it).
   - Pre-allocate **`81,920 × 2 MiB` hugepages per NUMA socket (`320 GiB` total)** on `1 TiB` hosts to back both the `188.9 GiB` RAM Engram and Selene's `128 GiB` host prefix cache in `2 MiB MAP_HUGETLB` (`48,384`/socket covers RAM Engram alone with clean 4 KiB fallback for Selene on `512 GiB` hosts).
2. **Download raw official weights & pure-safetensors steering sidecar:**
   ```bash
   # Requires hf_xet for the two 101.5 GB Engram shards
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
     --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
     --local-dir /data/models/DeepSeek-V4.1-Flash-1214

   hf download jcartu/WARMIND-1214-Steering-Sidecar warmind-1214-steering.safetensors \
     --revision 5f0776ccd27039f81789e1ef899389462a1f0000 \
     --local-dir /data/sidecars

   # Verify sidecar SHA-256
   echo "eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f  /data/sidecars/warmind-1214-steering.safetensors" | sha256sum -c -
   ```
3. **Build the container** from `recipes/deepseek-v41-flash-1214/` (pulls our pinned Wave 4 RC `sm89-ds41-1214` public fork commits automatically):
   ```bash
   docker build -t flare-ds41-1214-sm89:latest ./sm89-tp8
   ```
4. **Self-export the signed core inside Docker (`chunk=8192`, Vision ALWAYS ON):**
   ```bash
   docker run --rm -it \
     --gpus all --ipc=host --shm-size=64g \
     --security-opt seccomp=unconfined \
     --security-opt apparmor=unconfined \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 \
     --cap-add=IPC_LOCK \
     -v "$(pwd):/recipes:ro" \
     -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     -e MODEL_SOURCE=/data/models/DeepSeek-V4.1-Flash-1214 \
     -e SIDECAR_PATH=/data/sidecars/warmind-1214-steering.safetensors \
     flare-ds41-1214-sm89:latest \
     /recipes/sm89-tp8/export.sh
   ```
   Ignition signs the exported core with a locally generated Ed25519 key and writes `development-signing-key.pem` (keep private — never commit or copy out) and `development-publisher.json` beside `config.resolved.toml` at `/data/flare-cache/sm89-tp8/development-publisher.json`.

5. **One-time local trust enrollment (required before unattended/background `serve.sh`):**
   `sm89-tp8/serve.sh` defaults `PUBLISHER_KEYS` to `$CACHE_DIR/sm89-tp8/development-publisher.json` and always passes `--trust-store "$CACHE_DIR/sm89-tp8/approved/trust.toml"`. Enroll your local signing key **once** before daemonizing:
   - **Interactive TTY (recommended):** Run Step 6 once with `docker run --rm -it ...`. Verify the printed SHA-256 fingerprint matches your local `development-publisher.json` and type `local-development` at the prompt. Flare persists `/data/flare-cache/sm89-tp8/approved/trust.toml`, so all subsequent unattended/background runs start with zero prompts.
   - **Headless / non-TTY one-time enrollment:** Extract your local key's SHA-256 fingerprint and pass both approval flags on the **first run only** (then remove them once `approved/trust.toml` is written):
     ```bash
     LOCAL_FP="$(python3 -c 'import hashlib, json; d = json.load(open("/data/flare-cache/sm89-tp8/development-publisher.json")); print(hashlib.sha256(bytes(d[0]["public_key"])).hexdigest())')"
     # Append to Step 6 on first launch only:
     #   --dangerously-approve-key "$LOCAL_FP" --dangerously-accept-publisher local-development
     ```

6. **Serve inside Docker (`--network=host`, RAM + NVMe KV enabled by default):**
   ```bash
   # Use -it on the first run to complete Step 5 interactive trust enrollment;
   # switch -it to -d for unattended background serving once approved/trust.toml exists.
   docker run --rm -it \
     --gpus all --ipc=host --network=host \
     --security-opt seccomp=unconfined \
     --security-opt apparmor=unconfined \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 \
     --cap-add=IPC_LOCK \
     -v "$(pwd):/recipes:ro" \
     -v /data:/data \
     -v /dev/hugepages:/dev/hugepages \
     -e CACHE_DIR=/data/flare-cache \
     flare-ds41-1214-sm89:latest \
     /recipes/sm89-tp8/serve.sh
   ```
   Verify `/v1/models` advertises both locked aliases (`DeepSeek-V4.1-Flash-1214` at `steering_scale=0.0` and `DeepSeek-V4.1-Flash-1214-Uncensored` at `steering_scale=1.0`) and rejects client-supplied `core_parameters` with `HTTP 400`.
   For `16× RTX 4090 D`, deploy **`2× Independent TP8`** instances behind a prefix-sticky router rather than cross-node `TP16` or `PP2×TP8`.

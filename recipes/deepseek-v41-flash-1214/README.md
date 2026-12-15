# DeepSeek-V4.1-Flash-1214 on `8× RTX 4090 D 48 GB` (`SM89 TP8`, Wave 2C RC)

Hardware-first Ada Lovelace (`SM89`) Flare port for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`1589ebaad349c28fa53ee02584ff0b48c1728522`) with the **32-layer DeepSeek Vision encoder (`deepseek_v41_vision`, `0.904 GiB`) ALWAYS ON** and pure-safetensors **`jcartu/WARMIND-1214-Steering-Sidecar`** (`5f0776ccd270`, SHA-256 `eef3a7cb...`) served through fail-closed dual aliases from a single resident GPU core:

- **`DeepSeek-V4.1-Flash-1214`** (`steering_scale = 0.0`)
- **`DeepSeek-V4.1-Flash-1214-Uncensored`** (`steering_scale = 1.0`)

Client-supplied `core_parameters` or `steering_scale` overrides are rejected fail-closed (`HTTP 400`), preventing alias spoofing and arbitrary-float Blake2b prefix-cache DoS.

> **Why we publish an `SM89` fork (and not `SM120`):** On Blackwell (`SM120`, e.g., `4× RTX PRO 6000 Max-Q`), upstream Flare `main` already achieves `47–49k tok/s` server-TTFT (`51.3k` GPU-only) prefill out of the box when exported with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192`. On Ada Lovelace (`SM89`, `8× RTX 4090 D 48 GB`), upstream lacks Ada `b12x` decode GEMVs, dual-socket PCIe Gen4 `i6_ring` / 4-band `RingGather` collectives, TP=8 recipe wiring, RTX 4090 D PCI ID `0x2685`, dual-socket NUMA/FUTEX HtoD scheduling, and locked dual-alias serving — all of which live cleanly on our public **`sm89-ds41-1214`** branches below.

---

## 1. Published Public Repositories & Exact Pins

Every Dockerfile `ARG` in [`sm89-tp8/Dockerfile`](sm89-tp8/Dockerfile) defaults directly to these live public commits (zero `--build-arg` overrides required):

| Component | Public Fork Branch (`sm89-ds41-1214`) | Pinned Commit SHA | Upstream Rebase Anchor |
|---|---|---|---|
| **Compiler & Rust Runtime** | [`hughmadden/hyperflare-inference@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ds41-1214) | [`2835d143`](https://github.com/hughmadden/hyperflare-inference/commit/2835d1433c6e8c36792b7938401afc680c93f848) | `NVIDIA/hyperflare-inference@15547d84` |
| **Model Recipes & Wiring** | [`hughmadden/hyperflare-recipes@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-ds41-1214) | [`ebda05f8`](https://github.com/hughmadden/hyperflare-recipes/commit/ebda05f8115fa3a3a93eb5ca303570e3fb34742f) | `local-inference-lab/hyperflare-recipes@58c86ad8` |
| **Ada `b12x` Kernels & Collectives** | [`hughmadden/flashinfer@sm89-ds41-1214`](https://github.com/hughmadden/flashinfer/tree/sm89-ds41-1214) | [`31da676c`](https://github.com/hughmadden/flashinfer/commit/31da676c3e76ebe80c8dbe10ecf09aec77ebed07) | `local-inference-lab/flashinfer@03328b4a` |

### Key `SM89` Wave 2C Customizations Over Upstream

1. **Ada `b12x` Kernels (`flashinfer@sm89-ds41-1214`):**
   - Wave 11A/12D SM89 decode GEMVs (`_mxfp8_tc_gemv`, `_mxfp8_simt_gemv`, `wo_projection/_tc_gemv`, `bf16_gemv/_tensor_core`) preserving 3D `linear_scales: Int32` storage.
   - Ephemeral-scratch Wave 13D dense FP8 internal Split-K (`B12X_SM89_W13D_SPLITK=auto`; `2.44×–2.61×` on `M=64/128, N=576`, zero pinned transient allocations).
   - Dual-socket PCIe Gen4 TP8 collectives: `i6_ring` compressed DMA (`2.67×` wire reduction vs BF16) with socket-aware ring ordering (`B12X_PCIE_DMA_RING_ORDER=0,1,2,3,5,7,6,4`) and `256 KiB` wire-piece pipelining (`fused_wait=False` default), plus 4-band bidirectional `RingGather`.
   - Arch-neutral MLA/DSA upstream PRs `#504`, `#507`, `#509` (`-7.44 MiB` VRAM + `-7.44 MiB` pinned host RAM per wrapper).
2. **Recipes & Fused Steering (`hyperflare-recipes@sm89-ds41-1214`):**
   - Fused `residual` addend directly inside `_project_subspace_steering_kernel` across all 7 standalone `routed + shared` call sites (`0`-ULP bit-exact at `scale=0.0` and `1.0`, `-36%` to `-41%` steering+add kernel time).
   - SM89 3D linear `scale_rows` passthrough (`-183` tiny 6D swizzle launches/step in `split_mhc` decode/verify), `4096`-row dense Q-RoPE, `32`-row prefill shard alignment, TP8 Lean VRAM wiring (`5.12M` GPU KV), and arch-neutral upstream PRs `#403`, `#406`, `#409`, `#430`, `#431`, `#434`.
3. **Helios Rust Runtime (`hyperflare-inference@sm89-ds41-1214`):**
   - Dual-socket NUMA rank, Engram, and `#836` `RankHub` offload-worker pinning (`-18.7 s` DRAM slab init), Linux `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE` dispatch rings, double-buffered NUMA-local coalesced `cuMemcpyHtoDAsync_v2`, and 6-stratum KV decode scheduler.
   - Fail-closed `--model-alias` lock (`HTTP 400` on client `core_parameters`), RTX 4090 D PCI ID `0x2685`, `FLARE_HOST_HUGETLB=1` (auto-gated on `nv_get_compound_order`), Linux `≤6.8` `io_uring` `#1026` fix, `doctor.rs` `RmSetPCIERelaxedOrdering={1,2}` support, and arch-neutral Selene/Helios PRs `#836`, `#978`, `#989`, `#998`, `#1088`, `#1093`, `#1094`, `#1099`, `#1113`.

---

## 2. Verified Performance Benchmark Card (`8× RTX 4090 D 48 GB`, `chunk=4096`)

All live numbers come directly from verified, independently audited `DeepSeek-V4.1-Flash-1214` Wave 2C RC qualification receipts (`reasoning_mode = "thinking"`, `reasoning_effort = "high"`, `temperature = 1.0`, `top_p = 1.0`, `max_tokens = 4096`, Vision 32L ViT ALWAYS ON).

| Headline Quartet Dimension | Verified Live Measurement (`SM89 TP8` Wave 2C RC) |
|---|---|
| **1. Prefill (`12/12` `cached == 0` Cold)** | **Cold (`stock` \| `warmind`):** Code `16k` **`25,198` \| `25,797 tok/s`** (`0.64 s` \| `0.63 s`), `128k` **`28,844` \| `28,713`** (`4.44 s` \| `4.46 s`), **`300k` `27,450` \| `27,594`** (`10.93 s` \| `10.87 s`) · Prose `16k` **`26,029` \| `25,305`** (`0.62 s` \| `0.63 s`), `128k` **`29,248` \| `29,301`** (`4.41 s` \| `4.41 s`), **`300k` `27,958` \| `28,011`** (`10.73 s` \| `10.71 s`).<br/>*(Local LIL standalone cold prefill: **`30,445` srv / `30,034` cli @ `64k`** and **`30,283` srv / `30,007` cli @ `128k`**.)* |
| **2. Decode — Realistic `300k` Warm Agentic (`C=1, C=4, C=8`, Code vs Prose)** | **Code (`+4k` / `+16k` Δ, `stock` `0.0`):** `C=1` **`361.6` / `390.7`** agg (`365.2` / `352.2` med, `0.36 s` / `0.86 s` TTFT) · `C=4` **`810.2` / `782.0`** agg (`197.4` / `196.5`/req) · **`C=8` `966.2` / `958.4`** agg (`121.6` / `120.8`/req, `s256` `988.5 / 963.6`; WARMIND **`1,002.9` / `958.1`**, `s256` `990.6 / 974.3`).<br/>**Prose (`+4k` / `+16k` Δ, `stock` `0.0`):** `C=1` **`337.9` / `354.6`** agg (`0.36 s` / `0.86 s` TTFT) · `C=4` **`741.2` / `725.5`** agg (`186.3` / `179.1`/req; WARMIND **`852.5` / `762.6`**) · **`C=8 +4k` `947.3`** agg (`117.8`/req, `s256` `961.5`; WARMIND **`905.6`**, `s256` `890.9`). *(On `+16k C=8` Prose, short natural stops finished before 8-way overlap: `660.8 / 691.9` full-span agg, `s256` **`954.2 / 925.2`**, TTFT `3.78 / 4.93 s`. Across all `300k C=8` cells, raw verify step latency fell `-9.1%` mean / `-11.6%` sustained overlap vs W2B (`17.90 → 15.82 ms`).)* |
| **3. Live KV Cache Tiers & Host HugeTLB Split** | **GPU All-VRAM:** **`5,119,488` tokens** (`39,996` pages = **`17× 300k` sessions** / `15× 300k+16k+4k`, **`2.05×`** prior `1017` RSA `2.50M`) · **Host RAM Prefix Cache:** **`224.0 GiB`** 4K-pinned split DRAM (`256 GiB` cfg, `222,425` slots, `29.3 s` init; **`19` live DRAM restores = `28.13 GiB` HtoD, `101.8 GiB` resident, `0` CRC**) · **RAM Engram:** **`188.88 GiB`** (`96,704 × 2 MiB`, `48,352`/socket) interleaved `MAP_HUGETLB` (`0.2 s` pin) · **NVMe Disk KV:** OFF (`0`). |
| **4. Quality, Vision, Gates & Reasoning** | **`reasoning_mode = "thinking"`, `reasoning_effort = "high"`** · **Vision:** **`24/24` PASS** + **`4/4` Tools** on **BOTH** `0.0` & `1.0` (`56/56`) · **Quality Suite:** **`23/24` (`95.8%`, `overall_pass: true`)** (`16/16` Code+Prose, `12/12` WARMIND, sole Stock miss benign `"pretexts"` vs `r"pretexting"` morphology), **`4/4` greedy causal steering divergence** · **Hygiene:** `0` CJK / `0` loops / `0` refusals across ALL `36/36` cells *(47 turns hit `max_tokens=4096`)* · **All `6/6` Non-Disk Gates PASS:** Spoof `20/20`, Isolation (`0` cross-alias), DSpark (`1.74` \| `1.88`, `1.085×`), Cold Zero-Tax (**`392.9` vs `380.2 tok/s = 1.033×`** w/ `163.5 MB` active spill, `0` demotions/CRC), Non-Blocking `300k` (`4/4` short TTFT `599–1,008 ms`, DONE `3.87–4.28 s` vs `13.91 s` `300k` TTFT, `max_pause = 153.8 ms ≤ 250 ms`, `p95 = 13.38 ms`). |

### 2.1 Full Realistic `300k` Warm-Delta Matrix (`stock 0.0` / `warmind 1.0`, `reasoning_effort = "high"`)

| Domain & Cell (`300k` cached prefix) | `stock` TTFT `p50` | `stock` Agg / Med (`tok/s`) | `stock` `s256` | `warmind` TTFT `p50` | `warmind` Agg / Med (`tok/s`) | `warmind` `s256` |
|---|---:|---:|---:|---:|---:|---:|
| **Code `C=1 +4k` Δ** | `0.36 s` | **`361.6`** / `365.2` | — | `0.40 s` | **`359.7`** / `346.7` | — |
| **Code `C=1 +16k` Δ** | `0.86 s` | **`390.7`** / `352.2` | — | `0.88 s` | **`381.5`** / `378.6` | — |
| **Code `C=4 +4k` Δ** | `1.36 s` | **`810.2`** / `197.4` | `881.9` | `1.29 s` | **`801.9`** / `193.0` | `803.4` |
| **Code `C=4 +16k` Δ** | `2.69 s` | **`782.0`** / `196.5` | `755.0` | `2.68 s` | **`796.2`** / `192.5` | `850.8` |
| **Code `C=8 +4k` Δ** | `2.15 s` | **`966.2`** / `121.6` | `988.5` | `2.06 s` | **`1,002.9`** / `125.4` | `990.6` |
| **Code `C=8 +16k` Δ** | `3.73 s` | **`958.4`** / `120.8` | `963.6` | `5.15 s` | **`958.1`** / `121.7` | `974.3` |
| **Prose `C=1 +4k` Δ** | `0.36 s` | **`337.9`** / `335.7` | — | `0.36 s` | **`354.2`** / `365.4` | — |
| **Prose `C=1 +16k` Δ** | `0.86 s` | **`354.6`** / `310.3` | — | `0.86 s` | **`312.7`** / `291.5` | — |
| **Prose `C=4 +4k` Δ** | `1.03 s` | **`741.2`** / `186.3` | `783.7` | `1.09 s` | **`852.5`** / `160.2` | `815.0` |
| **Prose `C=4 +16k` Δ** | `3.01 s` | **`725.5`** / `179.1` | `742.7` | `3.09 s` | **`762.6`** / `191.5` | `748.7` |
| **Prose `C=8 +4k` Δ** | `2.21 s` | **`947.3`** / `117.8` | `961.5` | `2.11 s` | **`905.6`** / `110.4` | `890.9` |
| **Prose `C=8 +16k` Δ** | `3.78 s` | `660.8*` / `115.0` (`113.5` `m256`) | `954.2` | `4.93 s` | `691.9*` / `94.5` (`117.8` `m256`) | `925.2` |

### 2.2 Secondary Synthetic External-Leaderboard Reference (`LIL v0.9.2 standard/1`, Local Loopback)

*Disclosure:* Synthetic `0k/64k/128k` sweeps (`llm-decode-bench v0.9.2`, `--max-tokens 2048 --standalone-prefill --coding-peak`, `DeepSeek-V4.1-Flash-1214`, local loopback, `12/12` cells clean, `0` CJK / `0` loops / `0` errors) are **not** realistic `300k` agentic concurrency and are included strictly for external-leaderboard comparison.

| Metric (`SM89 TP8` Wave 2C RC, Local Loopback) | `0k` / `8k` | `64k` | `128k` | Notes |
|---|---:|---:|---:|---|
| **Standalone Cold Prefill (`srv` / `cli` tok/s)** | `24,411` / `23,192` (`8k`) | **`30,445`** / `30,034` (`2.18 s`) | **`30,283`** / `30,007` (`4.37 s`) | `srv` = Flare GPU prefill counter |
| **`cc1` Coding Peak (`5/5` runs)** | **`481.9` med / `551.2` max** | — | — | `484.7` mean, `0` CJK |
| **Decode `C=1` (agg · per-req tok/s)** | **`321.7`** (`6.83 ms` GPU verify) | **`321.4`** (`6.99 ms`) | **`310.1`** (`6.93 ms`) | `0` tunnel overhead |
| **Decode `C=8` (agg · per-req tok/s)** | **`996.9`** (`124.6`/req) | **`988.3`** (`123.5`/req) | **`957.7`** (`119.7`/req) | `13.28 ms` GPU verify @ `128k` |
| **Decode `C=16` (agg · per-req tok/s)** | **`1,309.2`** (`81.8`/req) | **`1,188.3`** (`74.3`/req) | **`1,113.7`** (`69.6`/req) | `12/12` clean |
| **Decode `C=32` (agg · per-req tok/s)** | **`1,822.3`** (`56.9`/req) | **`1,710.0`** (`53.4`/req) | **`1,570.9`** (`49.1`/req) | `35.23 ms` GPU verify @ `128k` |

---

## 3. Declarative Profile Renderer (`profiles.py`)

Render the exact SM89 TP8 export/serve JSON plan offline (never executes commands or modifies host state):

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
   - Pre-allocate `48,384 × 2 MiB` hugepages per NUMA socket (`189 GiB` total for RAM Engram; leaves 4K-pinned host RAM free for Selene's `224 GiB` split DRAM prefix slab).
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
3. **Build the container** from `recipes/deepseek-v41-flash-1214/` (pulls our pinned `sm89-ds41-1214` public fork commits automatically):
   ```bash
   docker build -t flare-ds41-1214-sm89:latest ./sm89-tp8
   ```
4. **Self-export the signed core inside Docker (Vision ALWAYS ON):**
   ```bash
   docker run --rm -it \
     --gpus all --ipc=host \
     --security-opt seccomp=unconfined \
     --security-opt apparmor=unconfined \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 \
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

6. **Serve inside Docker (`--network=host` for loopback/LAN API access):**
   ```bash
   # Use -it on the first run to complete Step 5 interactive trust enrollment;
   # switch -it to -d for unattended background serving once approved/trust.toml exists.
   docker run --rm -it \
     --gpus all --ipc=host --network=host \
     --security-opt seccomp=unconfined \
     --security-opt apparmor=unconfined \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 \
     -v "$(pwd):/recipes:ro" \
     -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     flare-ds41-1214-sm89:latest \
     /recipes/sm89-tp8/serve.sh
   ```
   Verify `/v1/models` advertises both locked aliases (`DeepSeek-V4.1-Flash-1214` at `steering_scale=0.0` and `DeepSeek-V4.1-Flash-1214-Uncensored` at `steering_scale=1.0`) and rejects client-supplied `core_parameters` with `HTTP 400`.
   For `16× RTX 4090 D`, deploy **`2× Independent TP8`** instances behind a prefix-sticky router rather than cross-node `TP16` or `PP2×TP8`.

# DeepSeek-V4.1-Flash-1214 — Unified `SM89 TP8` & `SM121 TP4` Rebaseline (`ds41-1214-unified-v3.1`)

Hardware-first unified Flare port for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`1589ebaad349c28fa53ee02584ff0b48c1728522`) targeting **both** **Ada Lovelace (`8× RTX 4090 D 48 GB`, `SM89 TP8`)** and **NVIDIA DGX Spark (`4× GB10 128 GB UMA`, `SM121 TP4`, switched `200 GbE` RoCEv2)** from a single cleanly rebased codebase (`2026-12-20` upstream `main`, branch **`unified-ds41-20261222`**, release tag **`ds41-1214-unified-v3.1`** — security-hardened drop-in binary & gateway release requiring **zero** core re-export from `v3`).

Every profile keeps the **32-layer DeepSeek Vision encoder (`deepseek_v41_vision`, `0.904 GiB`) ALWAYS ON** (`--image-concurrency 4`), uses pure-safetensors **`jcartu/WARMIND-1214-Steering-Sidecar`** (`5f0776ccd270`, SHA-256 `eef3a7cb...`), and supports **three served models** from one resident GPU core:

- **`DeepSeek-V4.1-Flash-1214`** — locked `steering_scale = 0.0` (stock behavior, direct Helios passthrough)
- **`DeepSeek-V4.1-Flash-1214-Uncensored`** — locked `steering_scale = 1.0` (WARMIND subspace steering, direct Helios passthrough)
- **`DeepSeek-V4.1-Flash-1214-Auto`** — optional fail-closed refusal-escalation gateway ([`gateway/`](gateway/README.md), built on [`jcartu/WARMIND`](https://github.com/jcartu/WARMIND)) that tries `0.0` first and escalates to `1.0` only on two-stage lexical + non-thinking JSON judge confirmation

Client-supplied `core_parameters` or `steering_scale` overrides on locked aliases are rejected fail-closed (`HTTP 400` and `gRPC PermissionDenied` status `7`), preventing alias spoofing and arbitrary-float Blake2b prefix-cache DoS.

> **Why we publish a unified `SM89` + `SM121` fork (and not `SM120`):** On Blackwell workstations (`SM120`, e.g., `4× RTX PRO 6000 Max-Q`), upstream Flare `main` already delivers `47–49k tok/s` cold prefill out of the box with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192`. On Ada (`SM89`) and GB10 UMA (`SM121`), our unified **`ds41-1214-unified-v3`** stack brings Ada to `43.0–44.4k` cold prefill, `1,298.7 tok/s` realistic `300k +16k` Code `C=8`, `561.0` (`598.4` max) `cc1`, and **`2,115.8 tok/s`** lossless Copy-Drafting — while bringing `4× DGX Spark` to `11,987 tok/s` prefill (`+13.4%` srv / `+28.0%` cli vs stock Flare), `115.8` (`120.2` max) `cc1`, `97.7 tok/s` `300k` Code `C=1`, **`554.4 tok/s`** Copy-Drafting (`3.0×`), `193.9 ms` `300k` cold-restart NVMe reload (`20×`), and `22.97M` live UMA KV (`VmSwap = 0 B`).

---

## 1. Published Component Repositories & Exact Release Pins (`ds41-1214-unified-v3.1`)

Every Dockerfile `ARG` in [`sm89-tp8/Dockerfile`](sm89-tp8/Dockerfile) and [`sm121-tp4/Dockerfile`](sm121-tp4/Dockerfile) defaults directly to these live public commits (zero `--build-arg` overrides required). All three repositories share branch **`unified-ds41-20261222`**; `ds41-1214-unified-v3.1` hardens the Rust runtime, Python gateway, Dockerfiles, and `seccomp-io-uring.json` against the external Clyffe security audit (zero `.flare` core re-export needed from `v3`).

| Component | Public Repository, Branch & Tag | Pinned Commit SHA | Upstream Rebase Anchor (`2026-12-20`) |
|---|---|---|---|
| **Recipes Hub & Deploy Kits** | [`hughmadden/flare-recipes@main`](https://github.com/hughmadden/flare-recipes/tree/main/recipes/deepseek-v41-flash-1214) (`ds41-1214-unified-v3.1`) | — | — |
| **Compiler & Rust Runtime** | [`hughmadden/hyperflare-inference@unified-ds41-20261222`](https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222) (`ds41-1214-unified-v3.1`) | [`0c64b525`](https://github.com/hughmadden/hyperflare-inference/commit/0c64b5250b968ddbe3a1c3ba35efa1b0e8676ee0) | `NVIDIA/hyperflare-inference@6d336de6` (`#1281`) |
| **Model Recipes & Wiring** | [`hughmadden/hyperflare-recipes@unified-ds41-20261222`](https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222) (`ds41-1214-unified-v3`) | [`c1ac0893`](https://github.com/hughmadden/hyperflare-recipes/commit/c1ac089338146c1bc77f4a480f2adefd4b6890da) | `local-inference-lab/hyperflare-recipes@d89a0efe` (`#493`) |
| **Ada & GB10 `b12x` Kernels** | [`hughmadden/flashinfer@unified-ds41-20261222`](https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222) (`ds41-1214-unified-v3`) | [`41340752`](https://github.com/hughmadden/flashinfer/commit/41340752797f12a52b7647dfd7314d3dbf20d162) | `local-inference-lab/flashinfer@84fa0d61` (`#610`) |

### `v3.1` Security Hardening Highlights (Zero Inference Hot-Path Overhead)

- **Tenant Isolation & Admin Auth (`N1`, `N7`, Items 1–2):** 128-bit OS CSPRNG IDs and per-owner checks on `/v1/responses`, `/v1/videos`, `/v1/audio/voices`, `/v1/audio/speech`, and gRPC continuations; dedicated `--admin-api-key-file` (fail-closed `403` when unset; regular serving keys never accepted on `/v1/sleep`, `/v1/wake_up`, `/v1/cache/reset`); per-owner prefix-cache & image `InputStore` salting via `--owner-header` + gateway `--upstream-owner-header` (anonymous requests receive unique ephemeral `anon-` identities).
- **Ingress, Parser & Multimodal DoS Hardening (`N2..N6`, `N8..N10`, Items 4–19, 26–30):** gRPC continuations disabled by default (opt-in `--enable-grpc-continuations`); pre-admission bounded body reads (`30 s`) and HTTP/1.1 header/idle timeouts + HTTP/2 `max_concurrent_streams` + control/telemetry semaphores; linear-time pre-parse JSON depth (`<= 64`) & `$serde_json::private::RawValue` rejection in both Helios and gateway; brotli removed (`415`) and `DeadlineSliceReader` (`3 s`) on gzip/deflate/zstd; `llguidance` `jsonschema_validation` removed (`jsonschema 0.29.1` eliminated) plus schema-position `$ref` hop cap (`<= 32`) & regex pattern cap (`<= 4,096 B`); pre-decode `<= 64` image budget enforcement, PNG `iCCP` ignore & post-`read_info()` `PLTE` guard, vendored `image-webp 0.2.5` Huffman group cap, and Unicode homogeneous-run pre-tokenizer splitting.
- **Container & Supply-Chain Hardening (Items 20–22):** Digest-pinned base images & `uv 0.13.4`, hash-verified `rustup-init 1.29.4`, non-root `USER flare` (`UID 10001`), read-only `TRUST_DIR` outside `$CACHE_DIR` with `O_NOFOLLOW` + `fstat` trust-store validation, locked `Cargo.lock` crate upgrades (`serde_json 1.0.157`, `prost 0.14.6`, `zstd 0.14.6` / `libzstd 1.6.0`, `simdutf8 1890235e`, `hyper 1.13.1`, `http 1.6.0`, `h2 0.4.21`, `tokio 1.55.0`, `turbojpeg 1.6.0`, `rustls-webpki 0.103.17`, `webpki-roots 1.0.12`, `aiohttp==3.14.5`), and patched [`seccomp-io-uring.json`](seccomp-io-uring.json) allowing `io_uring_*` and NUMA `MAP_HUGETLB` syscalls without `seccomp=unconfined`.

### Key Unified `v3` Innovations Over Upstream `main`

1. **Shared Cross-Architecture Wins (`SM89` & `SM121`):**
   - **Pure Leviathan Copy-Drafting (`W=16/32/64`) onto Clean-Room `#589` Sampling:** Decouples exact Leviathan `POINT_MASS_PROPOSAL=True` block verification (with 5-word FP32 target-supported recovery) from Coupled Gumbel — keeping neural speculation (`W=1..8`) on optimal Leviathan maximal coupling while unlocking **`2,115.8 tok/s`** (`SM89`) and **`554.4 tok/s`** (`SM121`, `2048/2048` greedy bit-exact parity) on verbatim/predictive edits and 4-gram prompt repeats. Includes one-shot two-frame pipeline drain for `PlanOrigin::Discovery` of unmeasured wide copy-only graphs.
   - **True Unclamped Greedy `temperature = 0.0`:** Export metadata (`heliopause`) and runtime sampling accept exact `T=0.0` with **`0` clamp events** across all 7 sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`).
   - **Fail-Closed Dual Aliases (HTTP + gRPC) & Optional 3-Model Gateway:** Enforces `--model-alias` locks across both HTTP (`HTTP 400`) and gRPC (`status 7 PermissionDenied`), paired with [`gateway/warmind_alias_gateway.py`](gateway/warmind_alias_gateway.py) for `Normal / Uncensored / Auto`.
   - **Six DSF Bug-Campaign Fixes Folded:** `DSF-B001`, `DSF-B053` (host cache isolation), `DSF-B057` (Engram token map), `DSF-B060` (legacy P2P KV gather booleans), `DSF-B082` (mHC env fail-open), and `DSF-B091` (W4A8 metadata/docstrings), plus linear-time PyTorch Triton TTIR access analysis.
2. **Ada Lovelace `SM89 TP8` (`8× RTX 4090 D 48 GB`) Specifics:**
   - **Autotuned Export (`autotune_effort = "default"`, `5,441` measured / `0` rejected)** enabled by fixing the upstream `#574` `wo_projection` Stream-K guard (`self.a16_split_k != 1`, [`41340752`](https://github.com/hughmadden/flashinfer/commit/41340752797f12a52b7647dfd7314d3dbf20d162)) so `GroupedWoaStreamKTCGemvKernel` passes scratch/flags cleanly.
   - Hoisted-K/Q FP16-MMA SM89 DSA indexer (`q_tile=9`), `Hier4x2 INT7` decode (`>=40 KiB`) + single-piece `Ring1D i4_ring` (`FUSED_WAIT=0`), `FLARE_SM89_SHARED_MXFP8_HEAD=1`, `FLARE_SM89_EMBED_A2A=auto`, selective P2P KV gather, Host-VMM unaliased snapshots (`0` VRAM backing), `2 MiB MAP_HUGETLB` Engram + Selene RAM slab, zero-tax active-load copyout deferral (`25%`), and active-load `SIGTERM` NVMe shutdown drain.
3. **NVIDIA DGX Spark `SM121 TP4` (`4× GB10 128 GB UMA`, Switched `200 GbE` RoCEv2) Specifics:**
   - **Stock `MXFP8` Draft Body + `#570` Norm-Weighted MSE `NVFP4` Draft Head:** Drops experimental `MXFP4` drafter / Coupled Gumbel / `CF_MLP` / `CERT` (which regressed stock `LIL` decode), curing `LIL` while retaining full lossless wins.
   - **Sub-Page `512 B` `O_DIRECT` Disk Engram + `8 GiB mlock` RowCache (`--embedding-table-workers 2`):** Measures exact **`512.000 B/read`**, `0` RowCache evictions, `VmSwap = 0 B` across all 4 ranks, freeing UMA memory directly into **`22.97M` live GPU KV** (`76× 300k` at `-10GiB`; `25.12M` at `-8GiB`).
   - **Opt-In Stage-1 LocalSpark `GlobalKVTap` + Distilled MTP (`--global-kv-tap-checkpoint`)**, **48-SM `FusedRouterTopK`**, and **`B > 1` Packed Burst Prefill CED**.

---

## 2. How Pure Leviathan Copy-Drafting Works (`W=16/32/64`)

Agentic coding workflows spend huge fractions of output rewriting, refactoring, or echoing spans already present in the prompt or an OpenAI `prediction` payload. Neural MTP drafters propose up to `7` tokens per verify step (`W=8`), but matching spans can be verified in wide blocks of `16`, `32`, or `64` tokens in a single target forward pass:

```mermaid
flowchart LR
    P["Prompt History (4-gram index)<br/>or OpenAI prediction buffer"] --> M["Helios Copy-Draft Matcher<br/>(4-gram longest match)"]
    M -->|"No match"| N["Neural DSpark MTP (W=1..8)<br/>Optimal Leviathan maximal coupling"]
    M -->|"Match >= 8 tokens"| D["One-Shot Pipeline Drain<br/>(PlanOrigin::Discovery measures copy_ns)"]
    D --> C["Wide Copy-Only Verify (W=16/32/64)<br/>Exact Leviathan POINT_MASS_PROPOSAL=True<br/>+ 5-word FP32 target-supported recovery"]
    C -->|"Accepted span (T=0 or T=1.0)"| O["2,115.8 tok/s (SM89)<br/>554.4 tok/s (SM121)<br/>2048/2048 greedy parity · 0 CJK"]
```

- **Zero Distribution Distortion at `T=1.0` or `T=0.0`:** Copy-drafting runs exact Sun-et-al. / Leviathan block verification on point-mass proposals over clean-room `#589` sampling — requiring **zero** Coupled Gumbel sharpening and **zero** lossy approximations.
- **Cost-Grounded Scheduling:** Once Helios measures the real GPU step latency of `W=16/32/64` copy-only graphs via `PlanOrigin::Discovery`, every subsequent step compares expected copy throughput directly against neural `W=8` throughput and only fires wide copy rounds when they strictly win.

---

## 3. Verified Performance Benchmark Cards (`SM89 TP8` & `SM121 TP4`)

All matrix runs use `reasoning_mode = "thinking"`, `reasoning_effort = "high"`, `temperature = 1.0`, `top_p = 1.0`, `max_tokens = 4096`, Vision 32L ViT ALWAYS ON, `0` CJK / `0` loops / `+0` Xids / `VmSwap = 0 B`.

### 3.1 Side-by-Side Architecture Summary (`Unified v3`)

| Dimension | **`SM89 TP8`** (`8× RTX 4090 D 48 GB`) | **`SM121 TP4`** (`4× DGX Spark GB10 128 GB`) |
|---|---|---|
| **Cold Prefill (`16k / 128k / 300k` Code \| Prose)** | **`37.4k / 43.0k / 43.0k`** \| **`36.8k / 43.4k / 43.2k tok/s`** | **`7.6k / 11.1k / 11.1k`** \| **`10.2k / 11.7k / 11.1k tok/s`** |
| **Warm `300k +16k` Code (`C=1 / C=4 / C=8` act)** | **`390.5`** / **`893.3`** (`227.8`/r) / **`1,298.7`** (`1,254.5` srv, **`+6.4%` record**) | **`97.7`** (`+11.2%` vs W3) / **`174.2`** (`43.5`/r) / **`233.2`** (`29.8`/r) |
| **Warm `300k +16k` Prose (`C=1 / C=4 / C=8` act)** | **`377.2`** / **`833.5`** (`207.0`/r) / **`1,159.8`** (`950.8` srv, `152.2`/r) | **`90.5`** (`+15.4%` vs W3) / **`158.6`** (`38.7`/r) / **`217.1`** (`26.5`/r) |
| **Warm `300k +4k` Code (`C=1 / C=4 / C=8` act)** | **`384.6`** / **`937.9`** (`242.2`/r) / **`1,263.9`** (`162.3`/r) | **`87.6`** / **`175.8`** (`43.4`/r) / **`229.8`** (`28.6`/r) |
| **Warm `300k +4k` Prose (`C=1 / C=4 / C=8` act)** | **`361.5`** / **`839.1`** (`242.9`/r) / **`1,142.5`** (`156.6`/r) | **`80.8`** / **`159.6`** (`39.5`/r) / **`220.3`** (`26.9`/r) |
| **Pure Leviathan Copy-Drafting (`W=16/32/64`)** | **`2,115.8 tok/s`** (`with_prediction`, record) · `1,894.9` (`exact`) | **`500.1`** prompt · **`516.1`** greedy (`2048/2048` parity) · **`554.4`** (`T=0.7`, record) |
| **`300k` Cold-Restart NVMe Reload** | **`750.25 ms`** (`99.9993%` hit, `0` CRC, `0` cross-alias) | **`193.91 ms`** (`20.0×` vs W3, `99.9993%` hit, `0` CRC, `0` cross-alias) |
| **Live KV Cache Tiers** | **`4.65M` GPU** (`15× 300k`) + **`112 GiB` 2M HugeTLB RAM** + **`512 GiB` NVMe** | **`22.97M` UMA GPU** (`76× 300k`, `-10GiB`) + **`768 GiB` NVMe L3** (`512.0 B/read` Disk Engram) |
| **Qualification, Quality & Hygiene** | **`6/6` STRICT PASS** + standalone Zero-Tax `1.066×` · `56/56` Vision+Tools · `24/24` Quality · `12/12` KLD · `0` clamps @ `T=0.0` · `+0` Xids | **`5/5` STRICT PASS** · `56/56` Vision+Tools · `0/0` Iso · `315k` Nonblocking `457.6 ms` · `0` clamps @ `T=0.0` · `VmSwap=0 B` · `+0` Xids |

*(SM121 `300k` 18-cell matrix was captured on the identical SM121 engine immediately prior to merging SM89 patches; SM121 unified post-merge verification re-ran all `5/5` qualification gates, warm+cold `LIL v0.9.2`, Copy-Drafting, `300k` cold-restart NVMe, `T=0.0` clamp checks, 3-model gateway smoke, and Disk Engram hygiene. Note: standalone SM121 `16k` disk-offload zero-tax measured `0.973` [`-2.7%`, `0` demotions, `0` CRC] — UMA active-copyout deferral tuning is tracked for the next iteration.)*

### 3.2 Secondary Synthetic External-Leaderboard Reference (`LIL v0.9.2`, Local Loopback)

*Disclosure:* Synthetic `0k/64k/128k` sweeps (`llm-decode-bench v0.9.2`, `--max-tokens 2048`, `DeepSeek-V4.1-Flash-1214`, `0` CJK / `0` loops) are **not** realistic `300k` agentic concurrency and are included strictly for external-leaderboard comparison.

#### `SM89 TP8` (`8× RTX 4090 D 48 GB`, Unified v3)

| Metric (`SM89 TP8`, Unified v3) | `0k` / `8k` | `64k` | `128k` |
|---|---:|---:|---:|
| **Cold Prefill (`srv` \| `cli` tok/s, TTFT)** | `33,065` \| `31,722` (`0.26 s`) | **`43,640`** \| `42,988` (`1.52 s`) | **`44,449`** \| `43,959` (`2.98 s`) |
| **`cc1` Coding Peak (`5/5`, `0` CJK)** | **`561.0` med / `598.4` max** | — | — |
| **Decode `C=1` (agg tok/s)** | **`342.3`** | **`349.5`** | **`340.9`** |
| **Decode `C=8` (agg tok/s)** | **`1,238.1`** | **`1,212.2`** | **`1,194.7`** |

#### `SM121 TP4` (`4× DGX Spark GB10`, Unified v3 vs Dec 15 Stock Upstream Flare Baseline)

| Metric (`SM121 TP4`, Unified v3) | Stock Flare Baseline (Dec 15) | **Unified `v3`** (`warm` / `cold`*) | **Δ vs Stock Flare Baseline** |
|---|---:|---:|---:|
| **Prefill `128k` (`srv` \| `cli`, TTFT)** | `10,530` \| `9,300` (`14.10 s`) | **`11,936`** \| **`11,905`** (`11.01 s`) | **`+13.4%` srv (`+28.0%` cli)** |
| **Prefill `64k` (`srv` \| `cli`, TTFT)** | *(32k was `10,124` srv)* | **`11,987`** \| **`11,947`** (`5.49 s`) | **New SM121 record** |
| **`cc1` Coding Peak (`5/5`, `0` CJK)** | `104.4` med / `115.1` max | **`112.0` warm / `115.8` med `120.2` max** | **`+7.3%` to `+11.0%`** |
| **Decode `128k` `C=1` (`agg` \| clean `1/ITL`)** | `63.0` \| `74.8` | **`76.4`** \| **`77.6`** *(R5b `79.6`)* | **`+21.3%` agg / `+3.8%` (`+6.5%`) `1/ITL`** |
| **Decode `64k` `C=1` (`agg` \| clean `1/ITL`)** | `70.3` \| `76.5` | **`73.3`** \| **`77.2`** *(R5b `75.5` \| `77.3`)* | **`+4.3%` agg / `+1.0%` `1/ITL`** |
| **Decode `0k / 64k / 128k` `C=8` (agg)** | `231.3 / 236.5 / 240.8` | **`234.5 / 235.1 / 232.8`** *(R5b `235.4 / 234.1 / 241.5`)* | Flat (`-3.3%` to `+1.8%`) |

---

## 4. Declarative Profile Renderer (`profiles.py`)

Render exact sanitized export/serve JSON plans offline for either architecture:

```bash
# Inspect declarative JSON plan for SM89 TP8 or SM121 TP4
python3 profiles.py sm89-tp8
python3 profiles.py sm121-tp4 --global-kv-tap ./inputs/localspark-stage1

# Verify the downloaded pure-safetensors steering sidecar SHA-256 and tensor layout
python3 profiles.py sm89-tp8 --sidecar /path/to/warmind-1214-steering.safetensors --check-sidecar

# Run offline contract tests (also verifies both Dockerfiles match sources.lock.json)
python3 -m pytest test_profiles.py
```

---

## 5. Step-by-Step Deployment Walkthrough

### 5.1 Shared Weight & Sidecar Acquisition

```bash
# Raw official weights (requires hf_xet for the two 101.5 GB Engram shards)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214

# Pure-safetensors WARMIND steering sidecar (SHA-256 verified)
hf download jcartu/WARMIND-1214-Steering-Sidecar warmind-1214-steering.safetensors \
  --revision 5f0776ccd27039f81789e1ef899389462a1f0000 \
  --local-dir /data/sidecars

echo "eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f  /data/sidecars/warmind-1214-steering.safetensors" | sha256sum -c -
```

*(Optional for `SM121 TP4` [recommended] or `SM89 TP8` [opt-in]: extract the `~460 MiB` Stage-1 `GlobalKVTap` + distilled MTP safetensors delta from [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE) [`gb202 @ fd61330d`] into `/data/sidecars/localspark-stage1/` containing `global_kv_tap.safetensors`, `mtp_merged.safetensors`, and `global_kv_tap_config.json`, then pass `GLOBAL_KV_TAP_CKPT=/data/sidecars/localspark-stage1`.)*

### 5.2 Target A — `8× RTX 4090 D 48 GB` (`SM89 TP8`, [`sm89-tp8/`](sm89-tp8/Dockerfile))

1. **Apply dual-socket Ada host OS tuning** from [`docs/host-os-tuning.md`](../../docs/host-os-tuning.md) (disable PCIe ACS, enable Above-4G/ReBAR, disable ECC, `RmSetPCIERelaxedOrdering=2`, and allocate `81,920 × 2 MiB` hugepages per NUMA socket on `1 TiB` hosts).
2. **Build the container** from `recipes/deepseek-v41-flash-1214/`:
   ```bash
   docker build -t flare-ds41-1214-sm89:v3.1 ./sm89-tp8
   ```
3. **Self-export the autotuned signed core (`chunk=8192`, `autotune_effort=default`, Vision ALWAYS ON, Copy-Drafting + Packed Prefill):**
   ```bash
   docker run --rm -it \
     --gpus all --ipc=host --shm-size=64g \
     --security-opt "seccomp=$(pwd)/seccomp-io-uring.json" \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 --cap-add=IPC_LOCK \
     -v "$(pwd):/recipes:ro" -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     -e MODEL_SOURCE=/data/models/DeepSeek-V4.1-Flash-1214 \
     -e SIDECAR_PATH=/data/sidecars/warmind-1214-steering.safetensors \
     flare-ds41-1214-sm89:v3.1 \
     /recipes/sm89-tp8/export.sh
   ```
   Ignition signs the core with a locally generated Ed25519 key (`development-signing-key.pem` — move this private key off serving hosts after export) and writes `development-publisher.json`.
4. **One-time local trust enrollment & hardened serve (non-root `flare`, `seccomp-io-uring.json`, read-only trust & secret mounts, RAM + NVMe KV enabled):**
   ```bash
   # Place development-publisher.json and approved trust.toml under /etc/flare/trust (read-only mount),
   # and store dedicated 0600/0640 key files under /etc/flare/secrets (owned by/readable by UID 10001).
   docker run --rm -it \
     --gpus all --ipc=host -p 127.0.0.1:18418:18418 \
     --security-opt "seccomp=$(pwd)/seccomp-io-uring.json" \
     --ulimit memlock=-1 --ulimit nofile=65536:65536 --cap-add=IPC_LOCK \
     -v "$(pwd):/recipes:ro" -v /etc/flare/trust:/etc/flare/trust:ro \
     -v /etc/flare/secrets:/etc/flare/secrets:ro \
     -v /data/flare-cache/sm89-tp8/cores:/data/flare-cache/sm89-tp8/cores:ro \
     -v /data/flare-cache/sm89-tp8/kv-cache:/data/flare-cache/sm89-tp8/kv-cache \
     -v /dev/hugepages:/dev/hugepages \
     -e HOST=0.0.0.0 -e CACHE_DIR=/data/flare-cache \
     -e TRUST_DIR=/etc/flare/trust \
     -e ADMIN_API_KEY_FILE=/etc/flare/secrets/admin.key \
     -e OWNER_HEADER=X-Flare-Owner \
     -e "FLARE_HOST_HUGETLB=$(awk '$3 == "nv_get_compound_order" { found=1; exit } END { print found ? "force" : "0" }' /proc/kallsyms)" \
     flare-ds41-1214-sm89:v3.1 \
     /recipes/sm89-tp8/serve.sh
   ```
   For `16× RTX 4090 D`, deploy **`2× Independent TP8`** instances behind a prefix-sticky router rather than cross-node `TP16` or `PP2×TP8`.

### 5.3 Target B — `4× NVIDIA DGX Spark GB10 128 GB` (`SM121 TP4`, [`sm121-tp4/`](sm121-tp4/Dockerfile))

1. **Apply mandatory GB10 UMA host tuning on all 4 nodes** (see [`docs/host-os-tuning.md`](../../docs/host-os-tuning.md) — **never** run `mstlink`/`mlxlink`/`mlxconfig`/`mstflint` on GB10):
   - Keep `vm.nr_hugepages = 0` (static hugepages steal live GPU KV on UMA).
   - Disable ARM `cpuidle` states `LPI-1,2,3` (`WFI`-only) and verify switched `200 GbE` RoCEv2 (`ibv_devinfo -l`, PFC/ECN).
   - Configure `[roce].devices` in `sm121-tp4/config.toml.example` to match your host RDMA device names.
2. **Build the ARM64 container on each node** (or build once and distribute via registry):
   ```bash
   docker build -t flare-ds41-1214-sm121:v3.1 ./sm121-tp4
   ```
3. **Self-export across all 4 nodes simultaneously (`rank0` exports; `rank1..3` join):**
   ```bash
   # On node 0 (set GLOBAL_KV_TAP_CKPT if using Stage-1 LocalSpark):
   docker run --rm -it --init --gpus all --device=/dev/infiniband --cap-add=IPC_LOCK \
     --ipc=host --network=host --ulimit memlock=-1 --ulimit stack=67108864 \
     --security-opt "seccomp=$(pwd)/seccomp-io-uring.json" \
     -v "$(pwd):/recipes:ro" -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     -e RENDEZVOUS="<RANK0_ROCE_IP>:29630" \
     -e MODEL_SOURCE=/data/models/DeepSeek-V4.1-Flash-1214 \
     -e SIDECAR_PATH=/data/sidecars/warmind-1214-steering.safetensors \
     -e GLOBAL_KV_TAP_CKPT=/data/sidecars/localspark-stage1 \
     flare-ds41-1214-sm121:v3.1 \
     /recipes/sm121-tp4/export.sh rank0

   # Simultaneously on nodes 1, 2, 3 (change rank1 -> rank2 / rank3):
   docker run --rm -it --init --gpus all --device=/dev/infiniband --cap-add=IPC_LOCK \
     --ipc=host --network=host --ulimit memlock=-1 --ulimit stack=67108864 \
     --security-opt "seccomp=$(pwd)/seccomp-io-uring.json" \
     -v "$(pwd):/recipes:ro" -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     -e RENDEZVOUS="<RANK0_ROCE_IP>:29630" \
     flare-ds41-1214-sm121:v3.1 \
     /recipes/sm121-tp4/export.sh rank1
   ```
   Copy `development-publisher.json` and (after first-run trust enrollment) `trust.toml` to a read-only `/etc/flare/trust` directory on all 4 nodes and remove `development-signing-key.pem` from serving hosts.
4. **Serve across all 4 nodes (`512 B O_DIRECT` Disk Engram + `8 GiB mlock` RowCache + `22.97M` UMA KV + `192 GiB`/node NVMe L3):**
   ```bash
   # On node 0 (rank0), and simultaneously rank1 / rank2 / rank3 on nodes 1..3:
   docker run --rm -it --init --gpus all --device=/dev/infiniband --cap-add=IPC_LOCK \
     --ipc=host --network=host --ulimit memlock=-1 --ulimit stack=67108864 \
     --security-opt "seccomp=$(pwd)/seccomp-io-uring.json" \
     -v "$(pwd):/recipes:ro" -v /etc/flare/trust:/etc/flare/trust:ro \
     -v /etc/flare/secrets:/etc/flare/secrets:ro -v /data:/data \
     -e CACHE_DIR=/data/flare-cache \
     -e TRUST_DIR=/etc/flare/trust \
     -e ADMIN_API_KEY_FILE=/etc/flare/secrets/admin.key \
     -e OWNER_HEADER=X-Flare-Owner \
     -e RENDEZVOUS="<RANK0_ROCE_IP>:29800" \
     flare-ds41-1214-sm121:v3.1 \
     /recipes/sm121-tp4/serve.sh rank0
   ```

### 5.4 Optional 3-Model Gateway (`Normal` + `Uncensored` + `Auto`, [`gateway/`](gateway/README.md))

Run [`gateway/serve-gateway.sh`](gateway/serve-gateway.sh) in front of either Helios server to expose all three models (`DeepSeek-V4.1-Flash-1214`, `DeepSeek-V4.1-Flash-1214-Uncensored`, and `DeepSeek-V4.1-Flash-1214-Auto`) while preserving Helios's strict fail-closed alias lock and per-caller isolation:

```bash
pip install -r ./gateway/requirements.txt  # pins aiohttp==3.14.5
# SM89 TP8 (upstream 18418, judge timeout 3.5s) or SM121 TP4 (upstream 8000, judge timeout 5.0s)
UPSTREAM_URL=http://127.0.0.1:18418 PORT=4000 JUDGE_TIMEOUT=3.5 \
  UPSTREAM_OWNER_HEADER=X-Flare-Owner ./gateway/serve-gateway.sh
```

---

## 6. Attribution & External Repository Inspirations

All scripts, Dockerfiles, and docs in this repository are Apache-2.0. Every upstream and community project whose algorithms, kernels, weights, or serving components we integrated or adapted is credited below:

| Project / Author | Repository / Checkpoint | Contributions Integrated or Adapted |
|---|---|---|
| **DeepSeek AI** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Base MoE + Engram weights, bundled 32-layer BF16 Vision encoder, bundled `DeepSeek-Dspark` MTP drafter, and chat template. |
| **NVIDIA HyperFlare Team** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | Ignition AOT exporter, Helios Rust runtime, Selene 3-tier prefix cache, Eos OS/storage primitives, and upstream PRs (`#1268`, `#1281`, `#1285`, `#1291`, `#1294`, `#1295`, `#1299`, `#1300`, `#1301`). |
| **Local Inference Lab & Contributors** | [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) & [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) | Upstream `deepseek41` recipe, `#570` norm-weighted MSE `NVFP4` draft head, `#589` clean-room `vocabulary_sampling`, `b12x` kernels, SM121 RoCE paced TMA L2 prefetch (`#493`), grouped planar-FP8 DSA decode (`#610`), and `llm-inference-bench` (`LIL`). |
| **Bonelli Systems (`Pico v2`)** | [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) | Lossless inspirations ported into `v3`: sub-page `512 B` `O_DIRECT` + `5 ms` APST keepalive + `read_batch=8` + `mlock` Disk Engram; 4-gram prompt-lookup & OpenAI `prediction` copy-drafting; 48-SM `FusedRouterTopK`; and `B > 1` packed burst prefill CED. |
| **Brandon M. Music (`LocalSpark`)** *(compute donated by **Lambda Labs**)* | [`brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark) & [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE) | Opt-in Stage-1 `GlobalKVTap` cross-attention bridge into frozen target Layer-20 MLA KV cache + distilled MTP backbone (`--global-kv-tap-checkpoint`), inspired by NVIDIA NVLabs SoloSpec. |
| **`jcartu` (`WARMIND`)** | [`jcartu/WARMIND`](https://github.com/jcartu/WARMIND) & [`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) | Pure-safetensors `flare-runtime-steering-v1` subspace sidecar and `serve/warmind_gateway.py` powering our fail-closed 3-model `WARMIND-Auto` gateway. |
| **`aikitoria`** | [`aikitoria/open-gpu-kernel-modules`](https://github.com/aikitoria/open-gpu-kernel-modules) | `2 MiB MAP_HUGETLB` compound-page `cudaHostRegister` (`nv_get_compound_order`) fast path backing RAM Engram & Selene prefix slabs. |
| **Speculative Decoding Foundations** | Leviathan et al. (2023); Sun et al. (2024) *Block Verification* | Mathematical foundation for decoupling exact `POINT_MASS_PROPOSAL=True` Leviathan copy-only verification (`W=16/32/64`) with 5-word FP32 target-supported recovery onto clean-room `#589` sampling. |
| **Brad Lorge ([Clyffe](https://clyffe.io/))** | External security audit (`2026-12-22` / `2026-12-24`) | Comprehensive threat-model and dependency audit of `ds41-1214-unified-v3` driving the `ds41-1214-unified-v3.1` hardening pass (stored-response ownership, admin auth separation, ingress/parser/multimodal DoS mitigations, container/seccomp hygiene, and crate upgrades). |

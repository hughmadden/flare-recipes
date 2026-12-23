# `flare-recipes` — Hardware-First Flare Customizations, Deploy Guides & Benchmark Cards

**One public hub for all of our open-source Flare (`NVIDIA/hyperflare-inference` · `local-inference-lab/hyperflare-recipes` · `local-inference-lab/flashinfer`) variations, reproducible build/export/serve recipes, host-OS tuning playbooks, and verified benchmark cards.**

- **Why:** Frontier open-weights models ship as static checkpoints, but real inference speed, multi-million-token KV capacity, and cost efficiency depend on matching kernels, collectives, quantization, and memory tiering directly to your silicon (`SM120` Blackwell workstations, `SM89` multi-GPU Ada servers, and `SM121` DGX Spark GB10 UMA nodes).
- **What:** A clean catalog of our Flare customizations across models and GPU architectures — with exact public GitHub fork branches & commits, copy-paste Docker/export/serve recipes, a declarative profile renderer for `DeepSeek-V4.1-Flash-1214`, and **data-first benchmark cards** pairing **Mandatory Headline Quartets** (Prefill, Realistic `300k` Decode split Code vs. Prose, Live KV Tiers, Quality & exact reasoning level) with **synthetic `LIL` external-leaderboard references**.
- **How:** Every variation keeps **Vision ALWAYS ON**, uses **self-exported signed cores** from raw official checkpoints (with pure-safetensors SHA-256-verified sidecars only), stacks hardware adaptations in clean isolated layers over upstream `main`, and passes automated release gates (Zero-Tax KV Offload, Non-Blocking Large Prefill, Alias Lock/Isolation, Vision, and independent read-only audits).

```mermaid
flowchart LR
    OS["Host OS Tuning<br/>docs/host-os-tuning.md<br/>• Spark WFI cpuidle<br/>• 2 MiB MAP_HUGETLB<br/>• PCIe RO=2 / ACS / ReBAR"] --> K["flashinfer (b12x)<br/>0-spill SM89/SM120/SM121<br/>MXFP4/MXFP8/HX6/EXL3<br/>Hier-4+4 & RoCEv2"]
    K --> R["hyperflare-recipes<br/>Model Wiring · CSF Scales<br/>DSpark / DFlash2 / MTP<br/>Vision Always ON · Sidecars"]
    R --> I["hyperflare-inference<br/>Ignition AOT Export<br/>Helios Rust Runner & Alias Lock<br/>Selene 3-Tier GPU/RAM/NVMe KV"]
    I --> P["Verified Deployments<br/>DeepSeek-V4.1-Flash · Qwen4-HX6<br/>Kimi K3.1 · Step-5 · Ergo (Archived)"]
```

---

## Public Component Repositories

All Flare components are published in open-source public repositories under [`hughmadden/*`](https://github.com/hughmadden):

| Component | Public Repository | Upstream Base | Role |
|---|---|---|---|
| **Recipes Hub & Deploy Kits** | [`hughmadden/flare-recipes`](https://github.com/hughmadden/flare-recipes) (`main`) | — | Dockerfiles, export/serve scripts, `sources.lock.json`, declarative profiles, benchmark cards, and host-OS tuning |
| **Compiler & Rust Runtime** | [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference) | `NVIDIA/hyperflare-inference` | Ignition AOT exporter, Helios Rust scheduler/server, Selene 3-tier GPU/RAM/NVMe prefix cache, `eos` HugeTLB |
| **Model Recipes & Wiring** | [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes) | `local-inference-lab/hyperflare-recipes` | Model graphs, TP8/SM89/SM121 wiring, DSpark/DFlash2/MTP, Vision encoders, steering sidecars |
| **Kernels & PCIe/RoCE Collectives** | [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer) | `local-inference-lab/flashinfer` | `b12x` Ada/Blackwell/GB10 CuTe-DSL kernels (`MXFP4`, `MXFP8`, `HX6/HX8`, `EXL3`), DSA indexer, PCIe/RoCE collectives |
| **Legacy Umbrella (`1017` SM89)** | [`hughmadden/flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89) | — | Standalone umbrella repo for `DeepSeek-V4.1-Flash-1017` Waves 1–14 |

---

## Master Variation Catalog

| Model | Target Hardware | Key Customizations | Public Component Branches (`hughmadden/*`: Inference · Recipes · FlashInfer) | Status | Deploy Guide | Public Report |
|---|---|---|---|---|---|---|
| **`DeepSeek-V4.1-Flash-1214`** *(Unified `SM89` + `SM121` Rebaseline `v3`, 3-Model `Normal / Uncensored / Auto`)* | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`, `+ 2× TP8`) **&** **`4× DGX Spark GB10 128 GB`** (`SM121 TP4`, `200 GbE` RoCEv2) | Rebased onto `2026-12-20` upstream `main` (`6d336de6 / d89a0efe / 84fa0d61`) + 6 bug-campaign PRs (`DSF-B001/B053/B057/B060/B082/B091`): **Pure Leviathan Copy-Drafting (`W=16/32/64`)** on `#589`, true unclamped `T=0.0`, fail-closed HTTP+gRPC dual aliases (`0.0`/`1.0`) + optional 3-model **`WARMIND-Auto`** gateway, **32L ViT Vision ALWAYS ON**. **SM89:** autotuned (`5,441` measured, Stream-K `wo_projection` fix `41340752`), `chunk=8192`, FP16-MMA DSA, `Hier4x2 INT7` + `Ring1D i4_ring`, shared MXFP8 head, `2 MiB MAP_HUGETLB` RAM + `512 GiB` NVMe (`750 ms` `300k` reload). **SM121:** stock `MXFP8` draft + `#570` MSE `NVFP4` head, opt-in `GlobalKVTap`, `512 B O_DIRECT` + `8 GiB mlock` Disk Engram (`workers=2`), 48-SM `FusedRouterTopK`, `22.97M` UMA KV + `768 GiB` NVMe (`194 ms` `300k` reload). | `unified-ds41-20261222` (`ds41-1214-unified-v3`): [inf `105fb60a`](https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222) · [rec `c1ac0893`](https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222) · [fi `41340752`](https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222) | **Published & Dual-Arch Verified** (`6/6` SM89 + `5/5` SM121 PASS, `2×` audited) | [`recipes/deepseek-v41-flash-1214/`](recipes/deepseek-v41-flash-1214/README.md) | — |
| **`DeepSeek-V4.1-Flash-1017`** *(Waves 1–14)* | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`) | Unpadded 32-aligned W4A8 MXFP4 MoE (`I=288`), Hier-4+4 INT7 Oneshot + `i6_ring`/`i4_ring` CE-DMA, `18.1×` faster graph capture, **MoonViT Vision ON**, `2.50M` (`4.79M` Large-KV) GPU KV. | `sm89-4090d-tp8`: [inf `543d9c55`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-4090d-tp8) · [rec `0defd0de`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-4090d-tp8) · [fi `9bf66487`](https://github.com/hughmadden/flashinfer/tree/sm89-4090d-tp8) + [`flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89) | **Published & Verified** | [`recipes/deepseek-v41-flash-1017-sm89/`](recipes/deepseek-v41-flash-1017-sm89/README.md) | [`flare-ds41-sm89/`](https://turquoisebay.ai/share/flare-ds41-sm89/) |
| **`Qwen4-35B-A3B-HX6`** *(Unified 4-Model, Waves 1–3)* | **`1× NVIDIA DGX Spark GB10 128 GB UMA`** (`SM121 TP1`) | `HexInt6/HexInt8` (`-20%` VRAM, `42/42` 0-spill `sm_121a` cubins), CuTe-DSL GDN `slot_mode`, L2-chunked BF16 HC (0 precision shortcuts), Disk PLE + `192G` NVMe L3, `DFlash2 W=8`, **27L BF16 ViT Vision ON**. | `sm121-qwen4-hx6`: [inf `c8783ede`](https://github.com/hughmadden/hyperflare-inference/tree/sm121-qwen4-hx6) · [rec `b7133fc3`](https://github.com/hughmadden/hyperflare-recipes/tree/sm121-qwen4-hx6) · [fi `eceaa033`](https://github.com/hughmadden/flashinfer/tree/sm121-qwen4-hx6) + HF [`Qwen4-35B-A3B-HX6`](https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6) | **Published & Release-Qualified** | [`recipes/qwen4-35b-a3b-hx6-sm121/`](recipes/qwen4-35b-a3b-hx6-sm121/README.md) | [`qwen4-35b-hx6-sm121/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm121/) |
| **`Qwen4-35B-A3B-HX6`** *(Unified 4-Model, Wave 4)* | **`2× RTX 4090 D`** (`SM89 TP2`) & **`8× RTX 4090 D`** (`SM89 DP2 × TP4`) | `HX6/HX8` + MiaAI-Lab `chunk_gated_delta_rule_sm80`, `#849` strip-packing, `61+` 0-spill `sm_89` cubins, warm-delta Rust router, **27L BF16 ViT Vision ON**, `2.63M` (`TP2`) / `6.03M` (`DP2×TP4`) GPU KV. | `sm89-qwen4-hx6-wave4`: [inf `af5d59b2`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-qwen4-hx6-wave4) · [rec `bc21b79a`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-qwen4-hx6-wave4) · [fi `8385171e`](https://github.com/hughmadden/flashinfer/tree/sm89-qwen4-hx6-wave4) | **Published & Release-Qualified** | [`recipes/other-variations/`](recipes/other-variations/README.md#1-qwen4-35b-a3b-hx6-on-ada-sm89-2-tp2--8-dp2--tp4-wave-4) | [`sm89/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89/) · [`dp2-tp4/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89-dp2-tp4/) · [`hexint6/`](https://turquoisebay.ai/share/hexint6/) |
| **`Kimi K3.1 Pro`** *(`EXLR8-k1p5`, Opt v4)* | **`16× RTX 4090 D 48 GB`** (`PP2 × TP8` Dual-Rail 100G RoCEv2) | Zero-copy dual-rail RoCEv2 boundary transport, `1.82×` `400K` prefill (`3.37×` marginal `340K..400K`), `4.19M` GPU KV, **MoonViT Vision ON**. | `sm89-kimi31-k1p5-prefill-opt`: [inf `43643936`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-kimi31-k1p5-prefill-opt) · [rec `1a789a61`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-kimi31-k1p5-prefill-opt) · [fi `0a5a2131`](https://github.com/hughmadden/flashinfer/tree/sm89-kimi31-k1p5-prefill-opt) | **Verified / Paused** | [`recipes/other-variations/`](recipes/other-variations/README.md#2-kimi-k31-pro-exlr8-k1p5-on-16-rtx-4090-d-pp2--tp8-dual-rail-rocev2-opt-v4) | — |
| **`Step-5-Preview-NVFP4`** | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`) | SM89 `W4A16`+CSF (`I=192`), `qkv_mxfp8` sparse-indexer fusion, Hier-4+4 + `i6_ring`, `MTP-3`, **47L Perception Vision ON**. | `sm89-step5`: [inf `2f723df3`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-step5) · [rec `2888cd2b`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-step5) · [fi `4de98f28`](https://github.com/hughmadden/flashinfer/tree/sm89-step5) | **Verified Anchor** | [`recipes/other-variations/`](recipes/other-variations/README.md#3-step-5-preview-nvfp4-on-8-rtx-4090-d-sm89-tp8) | — |
| **`Amazon Ergo 1.1T`** *(3 Hardware Studies)* | **`4× RTX PRO 6000`** (`SM120 EP4`)<br/>**`8× RTX 4090 D`** (`SM89`, 4 Quants)<br/>**`8× Spark + 8× 4090 D`** (`PP2`) | Zero-spill `SM120`/`SM89` EXL3/EXLR8/TFQ5 trellis cubins, Elastic VMM v2 (`3.51M–4.47M` KV), single-copy `k_spare=0` Parallax, unbroken PDL, Split `2-MB PP2`. | `sm120-ergo`: [inf `504dd6fe`](https://github.com/hughmadden/hyperflare-inference/tree/sm120-ergo) · [rec `a9ceb205`](https://github.com/hughmadden/hyperflare-recipes/tree/sm120-ergo) · [fi `c63cd644`](https://github.com/hughmadden/flashinfer/tree/sm120-ergo)<br/>`sm89-ergo`: [inf `9cdd6b8b`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ergo) · [rec `d7cba77e`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-ergo) · [fi `84fe4015`](https://github.com/hughmadden/flashinfer/tree/sm89-ergo) | **Archived Research (Paused)** | [`recipes/other-variations/`](recipes/other-variations/README.md#5-archived-research-paused--amazon-ergo-11t--55b-active) | [`sm120/`](https://turquoisebay.ai/share/flare-ergo-sm120/) · [`sm89/`](https://turquoisebay.ai/share/flare-ergo-sm89/) |

*(Experimental CPU/Rust-verified public research branches `ds41-looped-rebaseline` and `sm89-qwen4-photon-wave2` are also indexed in [`recipes/other-variations/README.md`](recipes/other-variations/README.md#4-experimental-public-research-branches-cpu--rust-verified).)*

---

## Flagship Headline Performance Cards

Every card pairs **Prefill**, **Decode (`C=1` & `C>1`, split Code vs. Prose)**, **Live KV Cache Tiers**, and **Quality / Vision / Exact Reasoning Level**, alongside clearly labeled **synthetic `LIL` external-leaderboard references** where measured.

### Card 1 — `DeepSeek-V4.1-Flash-1214` Unified `v3`: `SM89 TP8` (`8× RTX 4090 D`) & `SM121 TP4` (`4× DGX Spark GB10`) · Vision 32L ViT ALWAYS ON

- **Published Component Repos (`unified-ds41-20261222`, tag `ds41-1214-unified-v3`):** [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222) ([`105fb60a`](https://github.com/hughmadden/hyperflare-inference/commit/105fb60a1e5e1b093225a0be8a47796b4e8bb04f)) · [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222) ([`c1ac0893`](https://github.com/hughmadden/hyperflare-recipes/commit/c1ac089338146c1bc77f4a480f2adefd4b6890da)) · [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222) ([`41340752`](https://github.com/hughmadden/flashinfer/commit/41340752797f12a52b7647dfd7314d3dbf20d162)). *(Blackwell `SM120` users can run stock upstream Flare directly with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192`.)*
- **Reasoning, Sampling & 3-Model Serving:** `reasoning_mode = "thinking"`, `reasoning_effort = "high"`, `temp = 1.0`, `top_p = 1.0`, `max_tokens = 4096` (plus true unclamped `T=0.0`, `0` clamps across all 7 params). Serves locked dual aliases (`0.0` Stock / `1.0` WARMIND) plus optional fail-closed **`DeepSeek-V4.1-Flash-1214-Auto`** gateway ([`gateway/`](recipes/deepseek-v41-flash-1214/gateway/README.md)); `56/56` Vision+Tools on **both** architectures, `20/20` spoof rejection, gRPC `PermissionDenied`, `24/24` quality (`4/4` causal WARMIND), `12/12` KLD parity, `0` CJK / `0` loops, `VmSwap = 0 B`, `+0` Xids.
- **`SM89 TP8` (`8× RTX 4090 D 48 GB`, Run 7 Autotuned `5,441` measured / `0` rejected):**
  - **Prefill & Cold-Restart NVMe:** Cold `16k / 128k / 300k` **`37.4k / 43.0k / 43.0k`** Code · **`36.8k / 43.4k / 43.2k tok/s`** Prose · **`300k` Cold-Restart Optane NVMe:** **`750.25 ms`** (`99.9993%` hit, `0` CRC, `0` cross-alias).
  - **Realistic `300k` Agentic Decode (`+4k / +16k` Δ, act agg · `/req`):** Code `C=1` **`384.6 / 390.5`** · `C=4` **`937.9 (242.2) / 893.3 (227.8)`** · **`C=8` `1,263.9 (162.3) / 1,298.7 (1,254.5 srv, +6.4% record, 162.4/req)`** · Prose `C=1` **`361.5 / 377.2`** · `C=4` **`839.1 (242.9) / 833.5 (207.0)`** · `C=8` **`1,142.5 (156.6) / 1,159.8 (152.2)`**.
  - **Pure Leviathan Copy-Drafting (`W=64`) & Secondary `LIL v0.9.2`:** Copy-Drafting **`2,115.8 tok/s`** (`with_prediction`, record) / `1,894.9` (`exact`) · `LIL` Prefill `8k/64k/128k` `33.1k / 43.6k / 44.4k` srv (`2.98 s`), **`cc1` `561.0` med / `598.4` max**, `C=1` `342.3 / 349.5 / 340.9`, `C=8` `1,238.1 / 1,212.2 / 1,194.7`.
  - **Live KV & Gates:** **`4.65M`** GPU VRAM (`15× 300k`, `+58k` vs prior Champ) + `112 GiB` `2 MiB MAP_HUGETLB` RAM + `512 GiB` NVMe · **`6/6` STRICT PASS** + standalone `zero-tax-t0` `1.066×` PASS.
- **`SM121 TP4` (`4× NVIDIA DGX Spark GB10 128 GB UMA`, Switched `200 GbE` RoCEv2):**
  - **Prefill & Cold-Restart NVMe:** Cold `16k / 128k / 300k` `7.6k / 11.1k / 11.1k` Code · `10.2k / 11.7k / 11.1k` Prose · **`300k` Cold-Restart NVMe:** **`193.91 ms`** (`20.0×` vs W3, `99.9993%` hit, `0` CRC, `0` cross-alias).
  - **Realistic `300k` Agentic Decode (`+4k / +16k` Δ, act agg · `/req`):** Code `C=1` **`87.6 / 97.7`** (`+11.2%` vs W3) · `C=4` **`175.8 (43.4) / 174.2 (43.5)`** · `C=8` **`229.8 (28.6) / 233.2 (29.8)`** · Prose `C=1` **`80.8 / 90.5`** (`+15.4%` vs W3) · `C=4` **`159.6 (39.5) / 158.6 (38.7)`** · `C=8` **`220.3 (26.9) / 217.1 (26.5)`**.
  - **Pure Leviathan Copy-Drafting (`W=64`) & Secondary `LIL v0.9.2` (vs Dec 15 Stock Flare):** Copy-Drafting **`500.1`** prompt / **`516.1`** greedy (`2048/2048` parity) / **`554.4 tok/s`** (`T=0.7`, `3.0×` record) · `LIL` Warm Prefill **`64k=11,987` / `128k=11,936`** (`+13.4%` srv / `+28.0%` cli), **`cc1` `112.0` warm / `115.8` med `120.2` max cold** (`+7.3%–11.0%`), `128k C=1` **`76.4`** (`77.6` `1/ITL`, `+3.8%–6.5%`), `C=8` `234.5 / 235.1 / 232.8` (R5b `241.5`).
  - **Live KV & Gates:** **`22.97M`** live UMA KV (`76× 300k`, `-10GiB`, `0 B` swap) + **`768 GiB`** NVMe L3 + `512.000 B/read` `O_DIRECT` Disk Engram (`8 GiB mlock` RowCache) · **`5/5` STRICT PASS** (`56/56` Vision+Tools, `0/0` Iso, `315k` Nonblocking `457.6 ms`).

### Card 2 — `DeepSeek-V4.1-Flash-1017` on `8× RTX 4090 D` (`SM89 TP8`, Wave 14 · MoonViT Vision ALWAYS ON)

- **Prefill (Cold):** Shipped RSA (`i6_ring`): `16k` **`29.0k`**, `64k` **`31.5k`**, `128k` **`31.5k tok/s`** (`3.92 s`) · Opt-in `i4_ring`: **`33.9k`** @ `64k` / **`33.5k`** @ `128k` (`3.69 s`).
- **Decode — Short-Context (`~2k` prompt, `bench_flare_ds41.py`; not a `300k` warm-delta matrix, Shipped W14 / Best W11–14):** Coding `2k` `C=1` **`541.8`** (best **`596.7` = `97.4%` of LIL 600 W Blackwell**), Unique Prose `C=1` **`377.0`** (best **`443.9` = `96.5%`**), `C4` **`767.6`** (`817.0`), `C8` **`1,043.8`** (`1,086.4`), `C16` **`1,334.0`** (best **`1,384.6` = `100.0%`**), `C32` **`1,610.9`** (best **`1,683.1` = `96.5%`**).
- **Secondary Synthetic `LIL 1.7.1 standard/1` Reference (SAM off, `ctx 0 / 64k / 128k`):** `C1` `316.9 / 296.8 / 296.2` · `C8` `1,146.2 / 1,102.1 / 1,026.6` · `C16` **`1,583.3 / 1,489.9 / 1,444.2 tok/s`** · Prefill `32k` **`28,607`** (`1.128 s`), `128k` **`30,065`** (`4.275 s`).
- **Live KV & Quality:** **`2.50M`** GPU KV (Shipped RSA, `8.3× 300k`) / **`4.79M`** (Large-KV Non-RSA, `16× 300k`) · MoonViT Vision ON (Red PNG PASS), `0` errors across 28 runs, `247–264 W` active avg.

### Card 3 — `Qwen4-35B-A3B-HX6` on Single NVIDIA DGX Spark (`SM121 TP1`, Wave 3 · 27L BF16 ViT ALWAYS ON)

- **Prefill (Zero Precision Shortcuts — all 809 BF16 protected tensors intact):** Cold `32K` **`5,920`** (`+51.9%` MXFP8 / `+12.2%` MiaAI FP8), `64K` **`5,867`** (`+51.5%` / `+16.9%`), `300K` **`5,006–5,069`**, `1M` **`3,618–3,629 tok/s`** · Warm `300k+8.7k` Δ `C=1`: **`2.23 s` Code / `2.25 s` Prose** · Cold-restart `64K` NVMe: **`292.5 ms` (`38.9×`)**, `0` CRC.
- **Realistic `300k + 8.7k` Δ Decode (`Official T=1`, `eff=off`, `0` evictions):** Code `C=1 / C=4 / C=8`: **`74.2 / 44.0 / 30.1 tok/s/req`** (`237.2` sum, `1.30×–1.43×` MXFP8) · Prose `C=1 / C=4 / C=8`: **`65.3 / 35.2 / 24.2 tok/s/req`** (`206.8` sum, `1.29×–1.32×`).
- **Secondary Synthetic `C1..C16` (`eff=off` | `eff=high`):** `eff=off` Code `C1` **`110.1`** / `C16` **`439.4`** (`WARMIND` **`447.8`**), Prose `C1` **`66.2`** / `C16` **`312.2`** · `eff=high` Code `C1/C4` `73.0 / 184.9`, Prose `67.5 / 150.0`.
- **Live KV & Quality:** **`3.90M`** UMA KV (`3.89M` + **`192 GiB` NVMe L3** = `13.0× 300k` UMA + `~34× 300k` NVMe, `104` graphs, `1.20 h` compile) · Vision **`24/24` strict**, `1M NIAH 20/20`, `0` CJK / `0` loops, `WARMIND` DUO `4/4` `0.00e+00`, `HumanEval+` `77/80`, `4/4` Zero-Tax PASS, `64K` Non-Blocking PASS (`441.6 ms` `T=1`).

### Card 4 — `Amazon Ergo 1.1T` (Archived Research — Paused · `reasoning_mode = "native-on"`)

- **`4× RTX PRO 6000 Max-Q` (`sm120-ergo`):** Cold `16k/64k/300k` **`3,573 / 3,424 / 2,737–2,783 tok/s`** · Cold-restart `300k` Optane **`4.763 s` (`25.8×`)** · `cc1` **`173.3`**, `300k +16k C=1` **`102.3` Code / `111.0` Prose**, `4×300k Mixed` **`86.7 / 86.8`** sim agg, `8×300k +16k` **`59.2` C / `43.3` P / `49.1` Mix** med/req · *Synthetic `LIL v0.9.2 C32`: `621.0 / 608.2 / 572.1`* · **`311k` All-VRAM → `4.28M` Elastic** + `260.5G` DRAM + `1T` Optane · **`49/50 (98.0%)`** accuracy (`660 W` avg).
- **`8× RTX 4090 D` (`sm89-ergo`, 4 Quants):** `Mia EXL3 W2` ties official API **`49/50 (98.0%, 25/25 Code)`** with **`3.51M`** Elastic KV + `4,315` PF + *`LIL C32` `599.0/513.5/493.3`*; `EXLR8 K2` hits **`4,581`** PF, **`189.1 (201.7)`** `cc1`, *`LIL C32` `754.2`*, `1.13M` All-Hot KV.
- **`Hybrid 8× DGX Spark + 8× RTX 4090 D` (`2-MB PP2`):** Simultaneous **`8/8 × 304k`** All-VRAM **`191.9` Code / `207.0` Prose / `181.8` Mixed** (`3.5×–3.7×` solo 8× 4090 D), cold-restart `300k` NVMe **`2.568 s` (`66.05 GB/s`)**, `2.58M → 4.47M` Stage-1 KV + `6.14M` Stage-0 FP8 KV, `48/50 (96.0%, 25/25 Prose)`.

---

## Documentation & Quick Navigation

| Section | Description |
|---|---|
| [`docs/why-what-how.md`](docs/why-what-how.md) | Hardware-first philosophy, Flare (`Ignition`/`Helios`/`Selene`/`Orbit` + `b12x`) architecture, `L0–L3` customization layering, Vision/alias-lock contracts, and full upstream/community attribution. |
| [`docs/host-os-tuning.md`](docs/host-os-tuning.md) | Shared Linux, CUDA, PCIe, HugeTLB, Docker, and DGX Spark `cpuidle` tuning playbook + GB10 safety rules + proven negatives not to re-test. |
| [`docs/benchmark-methodology.md`](docs/benchmark-methodology.md) | Mandatory Headline Quartet, Realistic `200k–500k` agentic concurrency vs. synthetic `LIL` sweeps, and the 7 automated release qualification gates. |
| [`recipes/deepseek-v41-flash-1214/`](recipes/deepseek-v41-flash-1214/README.md) | Published Unified `v3` (`ds41-1214-unified-v3`) `DeepSeek-V4.1-Flash-1214` deploy kits for **both** `SM89 TP8` (`8× RTX 4090 D`) and `SM121 TP4` (`4× DGX Spark GB10`), fail-closed 3-model `WARMIND-Auto` gateway, pinned `sources.lock.json`, declarative `profiles.py` + `test_profiles.py`, and benchmark cards. |
| [`recipes/deepseek-v41-flash-1017-sm89/`](recipes/deepseek-v41-flash-1017-sm89/README.md) | Published `8× RTX 4090 D` Waves 1–14 `1017` recipe & `LIL 1.7.1` card. |
| [`recipes/qwen4-35b-a3b-hx6-sm121/`](recipes/qwen4-35b-a3b-hx6-sm121/README.md) | Published single-DGX-Spark `HX6/HX8` unified 4-model Wave 3 recipe. |
| [`recipes/other-variations/`](recipes/other-variations/README.md) | `Qwen4-HX6` `SM89` (`TP2` & `DP2×TP4`), `Kimi K3.1 Pro` `16× 4090 D`, `Step-5-Preview`, experimental branches, and archived `Ergo 1.1T` research. |
| [`scripts/check_public_hygiene.py`](scripts/check_public_hygiene.py) | Automated public-hygiene, Vision-always-on, JSON, and relative Markdown link validator. |
| [`reports/2026-12-20-dsf-flare-bug-campaign/`](reports/2026-12-20-dsf-flare-bug-campaign/REPORT.md) | DSF Flare bug campaign (2026-12-20): 91-entry catalogue, 85 baseline reproductions, 22 independently reviewed fork-local fixes with public issues/PRs, review integrity notes, and SM120/SM121 expansion plan. |

---

## Verification & License

Validate everything offline before opening a PR or publishing:

```bash
python3 scripts/check_public_hygiene.py
python3 -m pytest recipes/deepseek-v41-flash-1214/test_profiles.py
bash -n recipes/deepseek-v41-flash-1214/*/*.sh
```

Licensed under the [Apache License 2.0](LICENSE). Upstream code, kernels, sidecars, and weights remain subject to their respective upstream licenses (see [`docs/why-what-how.md#5-attribution--community-credits`](docs/why-what-how.md#5-attribution--community-credits)).

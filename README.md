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

## Master Variation Catalog

| Model | Target Hardware | Key Customizations | Public Fork Branches (`hughmadden/*`) | Status | Deploy Guide | Public Report |
|---|---|---|---|---|---|---|
| **`DeepSeek-V4.1-Flash-1214`** *(Dual-Alias Stock + WARMIND, Wave 2C RC)* | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`, `+ 2× Independent TP8` for `16×`) | Rebased onto upstream `15547d84 / 58c86ad8 / 03328b4a`: Ada `b12x` decode GEMVs, ephemeral Wave 13D Split-K, `i6_ring` 256K PCIe Gen4 DMA + 4-band `RingGather`, fused steering residual, SM89 3D linear scale passthrough (`-183` launches/step), dual-socket NUMA/FUTEX + `#836` offload workers, locked dual aliases (`0.0`/`1.0`, `HTTP 400` spoof guard), `FLARE_HOST_HUGETLB=1`, `#1026` Linux `≤6.8` fix, **32L ViT Vision ON**, self-export only. | [`sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ds41-1214) ([`2835d143`](https://github.com/hughmadden/hyperflare-inference/commit/2835d1433c6e8c36792b7938401afc680c93f848) / [`ebda05f8`](https://github.com/hughmadden/hyperflare-recipes/commit/ebda05f8115fa3a3a93eb5ca303570e3fb34742f) / [`31da676c`](https://github.com/hughmadden/flashinfer/commit/31da676c3e76ebe80c8dbe10ecf09aec77ebed07)) | **Published & Release-Qualified** (`6/6` Non-Disk Gates PASS) | [`recipes/deepseek-v41-flash-1214/`](recipes/deepseek-v41-flash-1214/README.md) | — |
| **`DeepSeek-V4.1-Flash-1017`** *(Waves 1–14)* | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`) | Unpadded 32-aligned W4A8 MXFP4 MoE (`I=288`), Hier-4+4 INT7 Oneshot + `i6_ring`/`i4_ring` CE-DMA, `18.1×` faster graph capture, **MoonViT Vision ON**, `2.50M` (`4.79M` Large-KV) GPU KV. | [`sm89-4090d-tp8`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-4090d-tp8) (`9bf66487` / `0defd0de` / `543d9c55`; W14: `16d1b4dd` / `6bf50870` / `65d2016e`) + [`flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89) | **Published & Verified** | [`recipes/deepseek-v41-flash-1017-sm89/`](recipes/deepseek-v41-flash-1017-sm89/README.md) | [`flare-ds41-sm89/`](https://turquoisebay.ai/share/flare-ds41-sm89/) |
| **`Qwen4-35B-A3B-HX6`** *(Unified 4-Model, Waves 1–3)* | **`1× NVIDIA DGX Spark GB10 128 GB UMA`** (`SM121 TP1`) | `HexInt6/HexInt8` (`-20%` VRAM, `42/42` 0-spill `sm_121a` cubins), CuTe-DSL GDN `slot_mode`, L2-chunked BF16 HC (0 precision shortcuts), Disk PLE + `192G` NVMe L3, `DFlash2 W=8`, **27L BF16 ViT Vision ON**. | [`sm121-qwen4-hx6`](https://github.com/hughmadden/hyperflare-inference/tree/sm121-qwen4-hx6) (`eceaa033` / `b7133fc3` / `c8783ede`) + HF [`Qwen4-35B-A3B-HX6`](https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6) | **Published & Release-Qualified** | [`recipes/qwen4-35b-a3b-hx6-sm121/`](recipes/qwen4-35b-a3b-hx6-sm121/README.md) | [`qwen4-35b-hx6-sm121/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm121/) |
| **`Qwen4-35B-A3B-HX6`** *(Unified 4-Model, Wave 4)* | **`2× RTX 4090 D`** (`SM89 TP2`) & **`8× RTX 4090 D`** (`SM89 DP2 × TP4`) | `HX6/HX8` + MiaAI-Lab `chunk_gated_delta_rule_sm80`, `#849` strip-packing, `61+` 0-spill `sm_89` cubins, warm-delta Rust router, **27L BF16 ViT Vision ON**, `2.63M` (`TP2`) / `6.03M` (`DP2×TP4`) GPU KV. | [`sm89-qwen4-hx6-wave4`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-qwen4-hx6-wave4) (`8385171e` / `bc21b79a` / `af5d59b2`) | **Published & Release-Qualified** | [`recipes/other-variations/`](recipes/other-variations/README.md#1-qwen4-35b-a3b-hx6-on-ada-sm89-2-tp2--8-dp2--tp4-wave-4) | [`sm89/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89/) · [`dp2-tp4/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89-dp2-tp4/) · [`hexint6/`](https://turquoisebay.ai/share/hexint6/) |
| **`Kimi K3.1 Pro`** *(`EXLR8-k1p5`, Opt v4)* | **`16× RTX 4090 D 48 GB`** (`PP2 × TP8` Dual-Rail 100G RoCEv2) | Zero-copy dual-rail RoCEv2 boundary transport, `1.82×` `400K` prefill (`3.37×` marginal `340K..400K`), `4.19M` GPU KV, **MoonViT Vision ON**. | [`sm89-kimi31-k1p5-prefill-opt`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-kimi31-k1p5-prefill-opt) (`0a5a2131` / `1a789a61` / `43643936`) | **Verified / Paused** | [`recipes/other-variations/`](recipes/other-variations/README.md#2-kimi-k31-pro-exlr8-k1p5-on-16-rtx-4090-d-pp2--tp8-dual-rail-rocev2-opt-v4) | — |
| **`Step-5-Preview-NVFP4`** | **`8× RTX 4090 D 48 GB`** (`SM89 TP8`) | SM89 `W4A16`+CSF (`I=192`), `qkv_mxfp8` sparse-indexer fusion, Hier-4+4 + `i6_ring`, `MTP-3`, **47L Perception Vision ON**. | [`sm89-step5`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-step5) (`4de98f28` / `2888cd2b` / `2f723df3`) | **Verified Anchor** | [`recipes/other-variations/`](recipes/other-variations/README.md#3-step-5-preview-nvfp4-on-8-rtx-4090-d-sm89-tp8) | — |
| **`Amazon Ergo 1.1T`** *(3 Hardware Studies)* | **`4× RTX PRO 6000`** (`SM120 EP4`)<br/>**`8× RTX 4090 D`** (`SM89`, 4 Quants)<br/>**`8× Spark + 8× 4090 D`** (`PP2`) | Zero-spill `SM120`/`SM89` EXL3/EXLR8/TFQ5 trellis cubins, Elastic VMM v2 (`3.51M–4.47M` KV), single-copy `k_spare=0` Parallax, unbroken PDL, Split `2-MB PP2`. | [`sm120-ergo`](https://github.com/hughmadden/hyperflare-inference/tree/sm120-ergo) (`c63cd644` / `a9ceb205` / `504dd6fe`) · [`sm89-ergo`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ergo) (`84fe4015` / `d7cba77e` / `9cdd6b8b`) | **Archived Research (Paused)** | [`recipes/other-variations/`](recipes/other-variations/README.md#5-archived-research-paused--amazon-ergo-11t--55b-active) | [`sm120/`](https://turquoisebay.ai/share/flare-ergo-sm120/) · [`sm89/`](https://turquoisebay.ai/share/flare-ergo-sm89/) |

*(Experimental CPU/Rust-verified public research branches `ds41-looped-rebaseline` and `sm89-qwen4-photon-wave2` are also indexed in [`recipes/other-variations/README.md`](recipes/other-variations/README.md#4-experimental-public-research-branches-cpu--rust-verified).)*

---

## Flagship Headline Performance Cards

Every card pairs **Prefill**, **Decode (`C=1` & `C>1`, split Code vs. Prose)**, **Live KV Cache Tiers**, and **Quality / Vision / Exact Reasoning Level**, alongside clearly labeled **synthetic `LIL` external-leaderboard references** where measured.

### Card 1 — `DeepSeek-V4.1-Flash-1214` on `8× RTX 4090 D 48 GB` (`SM89 TP8`, Wave 2C RC · Vision 32L ViT ALWAYS ON)

- **Published Branches:** [`hyperflare-inference@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ds41-1214) (`2835d143`) · [`hyperflare-recipes@sm89-ds41-1214`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-ds41-1214) (`ebda05f8`) · [`flashinfer@sm89-ds41-1214`](https://github.com/hughmadden/flashinfer/tree/sm89-ds41-1214) (`31da676c`). *(Blackwell `SM120` users can run stock upstream Flare directly with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192` — no custom SM120 fork required.)*
- **Reasoning & Sampling:** `reasoning_mode = "thinking"`, `reasoning_effort = "high"`, `temp = 1.0`, `top_p = 1.0`, `max_tokens = 4096`. Serves locked dual aliases (`0.0` Stock / `1.0` WARMIND) from a single signed core; `56/56` Vision (`24/24` ×2) + Tools (`4/4` ×2), `4/4` causal steering divergence, `0` cross-alias cache hits, and independent code + qualification audits passed (`0` P0 blockers).
- **Prefill (Cold, `12/12` `cached == 0`):** Cold `16k / 128k / 300k` **`25.2–25.8k / 28.7–28.8k / 27.5–27.6k tok/s`** Code (`10.87–10.93 s` @ `300k`) · **`25.3–26.0k / 29.2–29.3k / 28.0k`** Prose (`10.71–10.73 s` @ `300k`).
- **Realistic `300k +4k/+16k` Δ Decode (`stock` \| `warmind`):** Code `C=1` **`361.6 / 390.7`** \| `359.7 / 381.5` (`7.4–8.3 ms/step`), `C=4` **`810.2 / 782.0`** \| `801.9 / 796.2` (`193–197`/req), **`C=8` `966.2 / 958.4`** \| **`1,002.9 / 958.1`** (`121–125`/req, `s256` `964–991`) · Prose `C=1` **`337.9 / 354.6`** \| `354.2 / 312.7`, `C=4` **`741.2 / 725.5`** \| `852.5 / 762.6` (`160–192`/req), **`C=8 +4k` `947.3`** \| **`905.6`** (`110–118`/req; `+16k` `661–692` full-span / **`925–954` `s256`**, `3.9×` faster TTFT `3.78 s`, `-9.1%`/`-11.6%` `C=8` verify step latency vs W2B).
- **Secondary Synthetic `LIL v0.9.2 standard/1` Reference (Local Loopback, `12/12` clean, `--max-tokens 2048`):** Standalone prefill `64k / 128k` **`30.4k / 30.3k` srv (`30.0k` cli)** · `cc1` Coding **`481.9` med / `551.2` max** · `C=1` **`321.7 / 321.4 / 310.1`** · `C=8` **`996.9 / 988.3 / 957.7`** · `C=16` **`1,309.2 / 1,188.3 / 1,113.7`** · **`C=32` `1,822.3 / 1,710.0 / 1,570.9`** (`56.9 / 53.4 / 49.1`/req, `0` CJK / `0` loops).
- **Live KV & Quality:** **`5.12M`** GPU All-VRAM (`17× 300k` / `15× 300k+16k`, **`2.05×`** prior `1017` RSA) + **`224.0 GiB`** 4K-pinned split DRAM (`19` live restores / `28.13 GiB` verified, `101.8 GiB` resident, `0` CRC; `188.88 GiB` Engram on `2 MiB MAP_HUGETLB`, disk OFF) · Quality **`23/24` (`95.8%`, `overall_pass: true`; `16/16` Code+Prose, WARMIND `12/12`, 1 benign Stock `"pretexts"` regex miss)**, `0` CJK/loops/refusals (`36/36`), Zero-Tax PASS (`1.033×` cold w/ `163.5 MB` active spill), Non-Blocking `300k` PASS (`max_pause 153.8 ms`, `p95 13.38 ms`).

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
| [`recipes/deepseek-v41-flash-1214/`](recipes/deepseek-v41-flash-1214/README.md) | Published `DeepSeek-V4.1-Flash-1214` `SM89 TP8` (`8× RTX 4090 D`) Wave 2C deploy kit (`Dockerfile`, `export.sh`, `serve.sh`), pinned `sources.lock.json`, declarative `profiles.py` + `test_profiles.py`, and benchmark cards. |
| [`recipes/deepseek-v41-flash-1017-sm89/`](recipes/deepseek-v41-flash-1017-sm89/README.md) | Published `8× RTX 4090 D` Waves 1–14 `1017` recipe & `LIL 1.7.1` card. |
| [`recipes/qwen4-35b-a3b-hx6-sm121/`](recipes/qwen4-35b-a3b-hx6-sm121/README.md) | Published single-DGX-Spark `HX6/HX8` unified 4-model Wave 3 recipe. |
| [`recipes/other-variations/`](recipes/other-variations/README.md) | `Qwen4-HX6` `SM89` (`TP2` & `DP2×TP4`), `Kimi K3.1 Pro` `16× 4090 D`, `Step-5-Preview`, experimental branches, and archived `Ergo 1.1T` research. |
| [`scripts/check_public_hygiene.py`](scripts/check_public_hygiene.py) | Automated public-hygiene, Vision-always-on, JSON, and relative Markdown link validator. |

---

## Verification & License

Validate everything offline before opening a PR or publishing:

```bash
python3 scripts/check_public_hygiene.py
python3 -m pytest recipes/deepseek-v41-flash-1214/test_profiles.py
bash -n recipes/deepseek-v41-flash-1214/*/*.sh
```

Licensed under the [Apache License 2.0](LICENSE). Upstream code, kernels, sidecars, and weights remain subject to their respective upstream licenses (see [`docs/why-what-how.md#5-attribution--community-credits`](docs/why-what-how.md#5-attribution--community-credits)).

# Other Verified Flare Variations & Archived Research

Beyond our flagship `DeepSeek-V4.1-Flash-1214`, `DeepSeek-V4.1-Flash-1017 SM89`, and single-Spark `Qwen4-35B-A3B-HX6` recipes, this catalog collects our other verified public Flare variations — including `SM89` multi-GPU `Qwen4-35B-A3B-HX6`, `16×` Ada `Kimi K3.1 Pro`, `Step-5-Preview`, experimental CPU/Rust-verified branches, and our **archived (paused) Amazon Ergo 1.1T** research series.

Every entry below reports **only proven measurements** from verified local receipts and links only to **live public GitHub branches and HTTP-200 reports**.

---

## 1. Qwen4-35B-A3B-HX6 on Ada `SM89` (`2×` TP2 & `8×` `DP2 × TP4`, Wave 4)

- **Public Branches (`sm89-qwen4-hx6-wave4`):** [`flashinfer @ 8385171e1888`](https://github.com/hughmadden/flashinfer/tree/sm89-qwen4-hx6-wave4) · [`hyperflare-recipes @ bc21b79a7a5c`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-qwen4-hx6-wave4) · [`hyperflare-inference @ af5d59b2d1e4`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-qwen4-hx6-wave4)
- **Pre-Quantized HF Weights:** [`dangermoose/Qwen4-35B-A3B-HX6`](https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6) (`27.90 GiB` GPU core, `-22.3%` vs `MXFP8`, `-31.5%` BF16 KLD)
- **Public Reports:** [`2× RTX 4090 D TP2`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89/) · [`8× RTX 4090 D DP2 × TP4`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm89-dp2-tp4/) · [`HexInt6 Format Paper`](https://turquoisebay.ai/share/hexint6/)
- **Key Wave 4 Customizations:** Unified 4-model single engine (`Official T=1`, `Loop4-HC v3.0 T=3`, `WARMIND T=1`, `WARMIND-Looped T=3`) + `DFlash2 W=8` + **27L BF16 ViT Vision ALWAYS ON**; MiaAI-Lab `chunk_gated_delta_rule_sm80` (`BLK=64`, `9.98×–10.71×` GDN prefill), upstream `#849` flat 1D strip-packing, decoupled bit-exact fused `HX8 SwiGLU+RHT128+INT8` (`1.95×–2.00×`), `61+` zero-spill `sm_89` cubins, Helios low-C full draft (`--mtp-low-c-full-draft`), and warm-delta Rust `DP2` router (`--shard-hyperconnections` empirically retired to NVLink-only after `-62.8%` PCIe Gen4 regression).

### Verified Wave 4 Headline Quartet (`reasoning_effort="off"`, `temp=0.0`, Vision ALWAYS ON)

| Dimension | `2× RTX 4090 D 48 GB` (`TP2`, `64G` HugeTLB RAM + `192G` NVMe) | `8× RTX 4090 D 48 GB` (`DP2 × TP4`, `360G` RAM-only, `disk=0`) |
|---|---|---|
| **1. Prefill (Cold & Warm / Restore)** | Cold `Official`: `64K` **`24,879`** (`+54.3%`), `256K` **`23,421`**, `1M` **`17,782 tok/s`** (`Looped T=3`: `12,617 / 11,991 / 9,163`).<br/>Warm `300K`: `+4K` `0.39 s` Code / `0.36 s` Prose (`C=4`: `1.42 s` / `1.99 s`).<br/>DRAM restore `166.2 ms` (`16.60×`); Cold-restart NVMe `363.0 ms` (`7.46×`, `0` CRC). | Cold `Official`: `64K` **`24,559`/socket (`~49.1k` box-wide)**, `256K` **`23,996`**, `1M` **`20,813 tok/s`** (`48.1 s`) (`Looped T=3`: `12,825 / 12,935 / 11,044`).<br/>Warm `300K C=8`: `+4K` `1.69 s` Code / `1.53 s` Prose (`8/8` hits).<br/>Multimodal DRAM restore `190.2 ms` (`14.16×`, `0 B` disk). |
| **2a. Decode — Realistic `300K +4K/+16K` Agentic** | `100%` hits across all cells: **Code** `C=1` **`362.9 / 465.1`**, `C=4` **`881.0 / 917.3` sum (`202.0 / 195.2`/req)** · **Prose** `C=1` **`342.2 / 296.6`**, `C=4` **`796.8 / 752.7` sum (`211.4 / 168.9`/req)**. | `8× 300K` (`2.5M` KV, `8/8` hits): **Code `C=8`** **`2,587 / 2,573` sum (`341.2 / 337.6`/req)** · **Prose `C=8`** **`2,040 / 1,940` sum (`270.4 / 239.1`/req)**; `C=1` Code `480.7 / 491.3`\*, Prose `390.3 / 399.9` (`1/1` hits, `0.40 / 0.90 s` TTFT). |
| **2b. Secondary Synthetic Saturation (`C=1..C=128`)** | `Official`: Code `C=1` **`514.9`** (max `569.8`; `WARMIND` **`531.1` / max `607.7`**); Prose `C=1` **`305.4`**, `C=16` **`1,655.0 tok/s`**. | `Official`: Code `C=1` **`539.0`** (max `605.6`; `WARMIND` **`559.1` / max `619.1`**), **`C=128` (`128/128`)** Code **`6,580` e2e / `9,798` dec**, Prose **`5,926` / `8,204`**, Mixed 4-Model `5,767` dec. |
| **3. Live KV Tiers** | **`2,629,632` live VRAM** (`52.8 GiB`, `8.77× 300K`, `+36.0%` vs MXFP8) + `64 GiB` HugeTLB DRAM + `192 GiB` NVMe. | **`6,029,312` live VRAM** (`249.2 GiB`, **`20.1× 300K`**, `15.7 GiB/GPU`) + **`315 GiB` RAM slabs** (`0 B` disk). |
| **4. Quality, Vision & Gates** | Vision **`24/24` strict**, `1M NIAH 20/20`, IF **`40/40`**, Isolation `12/12`, WARMIND DUO `4/4` `0.00e+00`, Benign `48/48`, Non-block `4/4` (`125–210 ms` p95). | Vision **`24/24` sem (`23/24` strict)**, `1M NIAH 20/20`, IF **`40/40`**, Isolation `12/12`, WARMIND DUO `4/4` `0.00e+00`, Benign `48/48`, Non-block `8/8` (`33.9–34.2 ms` p50), Tools `4/4`, `+0` Xids. |

*\*`DP2 × TP4` `C=1 Code +4K/+16K` (`480.7 / 491.3 tok/s`) reports post-TTFT decode after a `0/1` cold-cache miss (`cached=13` tok, `13.32 s / 13.92 s` TTFT from an uncalibrated initial interior-cut drop); `Prose C=1` (`1/1` hits) and `C=8` (`8/8` hits across both Code and Prose) were full warm-delta hits.*

---

## 2. Kimi K3.1 Pro (`EXLR8-k1p5`) on `16× RTX 4090 D` (`PP2 × TP8` Dual-Rail RoCEv2, Opt v4)

- **Public Branches (`sm89-kimi31-k1p5-prefill-opt`):** [`flashinfer @ 0a5a21312f0d`](https://github.com/hughmadden/flashinfer/tree/sm89-kimi31-k1p5-prefill-opt) · [`hyperflare-recipes @ 1a789a616be7`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-kimi31-k1p5-prefill-opt) · [`hyperflare-inference @ 43643936ac31`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-kimi31-k1p5-prefill-opt) *(baseline branches: `sm89-kimi31-k1p5` @ `29922c811def` / `0188c0c71f22` / `fdd56583ee32`)*
- **Status:** Verified (Full 4-Slot Reverse-Order BAAB `overall_pass: true`) · Paused Research
- **Topology & Customizations:** Two `8× RTX 4090 D 48 GB` hosts (`16× SM89`, `PP2 × TP8`: Front `L0–47`, Back `L48–92` + sampling) connected over dual-rail 100 GbE lossless RoCEv2 (`zero_copy=true`, RDMA relaxed ordering, seccomp-safe NUMA first-touch slab placement, compact 1-stage `TileLegacy<3,8>` EXLR8 decode, socket-pairs plain prefill, **MoonViT Vision ALWAYS ON**).

### Verified Opt v4 BAAB Performance Card (`16× RTX 4090 D`, MoonViT ON, Thinking Mode)

- **1. Prefill (Cold `192..400K` & Warm `200K` Replay):**
  - Cold prefill **`1.303×` geomean speedup**: `16K` **`1,491`**, **`32K` `1,794 tok/s`** (`18.27 s`, within 8% of LIL's `8× RTX PRO 6000` `1,951 tok/s` ref), `131K` **`1,775`**, `200K` **`1,747`**, **`300K` `1,719`** (`174.7 s`), **`400K` `1,680 tok/s`** (`238.5 s`, **`1.818×`** vs baseline `922 tok/s`, **`3.368×`** marginal `340K..400K` eliminating the `>262K` BAR1 P2P cliff).
  - Warm `200K` prefix replay: **`345.3 ms`** mean TTFT (`4.43×` faster than `1,530.3 ms` baseline; `100%` reuse).
- **2. Decode (`128`-tok BAAB concurrency + 32-stream Code/Prose burst):**
  - BAAB (`128` tok, `ignore_eos=True`): **`C=1` `32.90 tok/s`** (`+0.12%`), **`C=8` `121.89` agg / `19.32` med (`+15.36%`)**, **`C=32` `174.22` agg / `8.31` med (`+19.35%`)**, cutting worst-case `C=32` inter-token gap `4.2–5.3×` (`3,982–4,461 ms → 843–955 ms`).
  - Separate 32-stream burst (ordinary control with 4.19M KV, 256-tok reasoning budget): **`227.2 tok/s` Code** (`225.0` client wall) / **`244.3 tok/s` Prose** (`241.4` client wall).
- **3. Live KV Tiers:** **`4,194,304` device KV tokens** (`4,096` pages = `~14× 300K`, `119` snapshot slots) resident within `47,732` (front) / `46,312 MiB`/GPU (back) + verified Host RAM & NVMe persistent prefix stores (`16/16` RAM + `16/16` NVMe restart hits).
- **4. Quality, Vision & Parity:** **`30/30`** accuracy guard, **`16/16`** Code+Prose graded answers, **`3/3`** MoonViT Vision, and grouped KL20 **`0.00546` nats (short) / `0.00360` nats (docs)** matching cross-export BF16 ULP tolerance.

---

## 3. Step-5-Preview-NVFP4 on `8× RTX 4090 D` (`SM89 TP8`)

- **Public Branches (`sm89-step5`):** [`flashinfer @ 4de98f28f014`](https://github.com/hughmadden/flashinfer/tree/sm89-step5) · [`hyperflare-recipes @ 2888cd2b0247`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-step5) · [`hyperflare-inference @ 2f723df3058e`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-step5)
- **Status:** Verified Single-Node Anchor (`16× 4090 D PP2 × TP8` expansion designed, not yet live-run)
- **Model & Customizations:** `stepfun-ai/Step-5-Preview-NVFP4` (`368 GiB`, 92 target layers + 3 dense `MTP-3` drafter layers, 88 MoE × 352 experts `top-8`, **47-layer Perception Vision ALWAYS ON**); SM89 `W4A16` + CSF, unpadded `local_I=192`, `qkv_mxfp8` sparse-indexer fusion, Hier-4+4 Oneshot + `i6_ring` DMA.
- **Verified Single-Node Anchor (`8× RTX 4090 D 48 GB`, Vision ON, `MTP-3` ON):**
  - **Prefill:** `16k` **`4,220 tok/s`** (`3,915–4,220` across `16k–64k`).
  - **Decode:** `C=1` **`178.6 tok/s`** (`14.13 ms/step`, `2.53 tok/rd`), Coding 2k `C=1` **`182.6 tok/s`**, `C=8` **`548.4`**, `C=16` **`685.4 tok/s`** (`1.46 tok/rd`).
  - **Live GPU KV:** `131k` tokens (`9.34 GiB` across 8 GPUs) + Selene RAM/NVMe offload.
  - **Quality:** **`489/560 (87.32%)`** on `MMLU-Pro-560`.

---

## 4. Experimental Public Research Branches (CPU & Rust Verified)

| Variation | Public Fork Branches (`flashinfer` / `recipes` / `inference`) | Scope & Verified State |
|---|---|---|
| **`DeepSeek-V4.1-Flash-1017` Unified 4-Model Looped `T=3` + WARMIND** | [`ds41-looped-rebaseline`](https://github.com/hughmadden/hyperflare-inference/tree/ds41-looped-rebaseline) (`2fcdc26079d5` / `6b8390aeaff7` / `648896cead2b`) | Unifies `Official`, `WARMIND`, `Official-Looped` (`@jasontitus` `v41-000060` `L24..35 × T=3` + `LoopCD-Hidden`), and `WARMIND-Looped` + MoonViT Vision ON. `0`-ULP Python parity vs `vllm_loop` + full Rust test suite green + `70/70` read-only audit folded. **Parked** (1017-only; no 1214 looped checkpoint). |
| **`Qwen4-35B-A3B` Flare-PHOTON (`SM89`)** | [`sm89-qwen4-photon-wave2`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-qwen4-photon-wave2) (`41e707e2b799` / `703ffa98d651` / `433bef6b4fa8`) | 4-pillar experimental PHOTON port (`PHOTON-BVH`, `PHOTON-HybridDiag` `1.38×` live `T=3` KV, chunked `PHOTON-Prefill`, fail-closed discrete `photon_mode`, 27L BF16 ViT Vision 100% protected). `123/123` CPU/Rust tests green + read-only audit folded; **silicon qualification pending**. |

---

## 5. Archived Research (Paused) — Amazon Ergo 1.1T / 55B-Active

> **Archive Notice:** All Amazon Ergo 1.1T serving campaigns were paused on 15 December 2026 AEDT. The verified public `sm120-ergo` and `sm89-ergo` fork branches and published engineering reports remain available below as durable systems research references (`reasoning_mode = "native-on"`, `Amazon-FMR/Ergo-dspark` `W=8`, `+0` GPU Xids).

| Architecture & Public Links | Public Branches (`flashinfer` / `recipes` / `inference`) | Prefill (Cold & `300k` NVMe) | Realistic `300k` Decode (`C=1` & `C>1`, Code vs Prose) | Secondary `LIL v0.9.2` (`0k/16k/32k`) | Live KV Tiers & 50-Task OpenRouter Accuracy |
|---|---|---|---|---|---|
| **`4× RTX PRO 6000 Max-Q 96 GB` (`SM120 EP4`, `Mia-AiLab EXL3 2.50 bpw`)**<br/>Report: [`flare-ergo-sm120/`](https://turquoisebay.ai/share/flare-ergo-sm120/) | [`sm120-ergo`](https://github.com/hughmadden/hyperflare-inference/tree/sm120-ergo)<br/>`c63cd644b980` / `a9ceb205156e` / `504dd6fe06f5` | Cold `16k/64k/128k`: **`3,573 / 3,424 / 3,198`** · `300k` **`2,737–2,783`** Code / `2,729` Prose · Warm `+16k` `9.35 / 9.51 s` · **Cold-restart `300k` Optane:** **`4.763 s` (`25.8×`, `99.99%`, `0` CRC)** | `C=1`: `cc1` **`173.3`** (max `180.4`), `300k +16k` **`102.3` Code / `111.0` Prose**<br/>`4×300k Mixed` (`4/4` VRAM): **`86.7 / 86.8`** sim agg<br/>`8×300k +16k` (`24/24` hit): **`59.2` C / `43.3` P / `49.1` Mix** med/req | `C1`: `101.2 / 98.7 / 99.7`<br/>`C8`: `301.5 / 295.2 / 291.1`<br/>`C32`: **`621.0 / 608.2 / 572.1`** | Base **`311k`** All-VRAM (`1×300k`) → **`4.28M`** Elastic (`14×300k`) + `260.5 GiB` DRAM + `1 TiB` Optane · **`49/50 (98.0%, 0.0 pp)`** (`25/25` Prose, `24/25` Code, `0` CJK) · `660 W` avg |
| **`8× RTX 4090 D 48 GB` (`SM89`, 4-Quant Study: `Mia EXL3`, `EXLR8 K2/sens12`, `TFQ5`)**<br/>Report: [`flare-ergo-sm89/`](https://turquoisebay.ai/share/flare-ergo-sm89/) | [`sm89-ergo`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-ergo)<br/>`84fe40156338` / `d7cba77e34b4` / `9cdd6b8b8762` | `Mia W2`: `32k` **`4,315`**, `300k` `3,197` C / `2,845` P (`32k` NVMe `0.775 s`, `10.3×`)<br/>`EXLR8 K2`: `16k` **`4,581`**, `300k` `3,441` C / `3,503` P | `Mia W2`: `cc1` `110.5`, `300k C1` `66.1` C / `54.8` P, `300k C4` `101.7` C / `114.5` P (`~62`-tok Δ), `C8` `24.2` C / `27.8` P med<br/>`EXLR8 K2/sens12`: `cc1` **`189.1 (201.7)`**, `300k C1` **`98.6` C / `104.1` P** (`sens12`) | `Mia W2 C32`: **`599.0 / 513.5 / 493.3`**<br/>`EXLR8 K2 C32`: **`754.2 / 736.0`**<br/>`TFQ5 C32`: `396.8 / 324.5 / 275.7` | `Mia W2`: `131.5k →` **`3.51M`** Elastic + `256G` DRAM (`179 GB/s`), **`49/50 (98.0%, 25/25 Code)`**<br/>`EXLR8 K2/sens12`: `1.13M / 645k` All-Hot, `47/50`<br/>`TFQ5`: **`4.00M`** Elastic, `48/50` |
| **Hybrid `8× DGX Spark + 8× RTX 4090 D` (`16-GPU` Asymmetric `2-MB PP2`, `Bob 4.0 L0..13` + `Mia 2.50 L14..63`, plus `0/2/4/8`-Spark Study)** | *Archived research paused (public fork branches & HTML report unpublished)* | Cold `64k`: **`3,371 / 3,363`**, `287.5k`: **`2,662–2,816`** · **Cold-restart `300k` NVMe:** **`2.568 s` (`99.99%`, `66.05 GB/s`, `42–58×`, `0` CRC)** | `C=1` cold-tail **`69.7–75.4` C / `55.6–60.8` P**<br/>`4×304k` (`4/4` sim): **`137.1` C / `135.3` P / `134.1` Mix**<br/>**`8×304k` (`8/8` sim, `0 GB` hostIn):** **`191.9` C (`24.0`/req) / `207.0` P (`25.9`/req) / `181.8` Mix** (`3.5×–3.7×` solo 8× 4090 D; `4× Spark EP4 Mia 2.50` sweet spot = `150.5` agg @ `1,556 W`) | `C8`: **`203.2 / 205.4 / 191.9`**<br/>`C16`: **`184.7 / 200.0 / 206.5`**<br/>`cc1`: `84.3` med / `87.3` max | Stage-1 **`2.58M`** (`S=30`) → **`4.47M`** Elastic + Stage-0 **`6.14M`** FP8 + `256G` DRAM (`149 GB/s`) + `1 TiB` NVMe · **`48/50 (96.0%)`** (`25/25` Prose, `98.0%` agreement, `0` CJK) |

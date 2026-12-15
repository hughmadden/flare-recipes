# Qwen4-35B-A3B-HX6 on a Single NVIDIA DGX Spark (`SM121 TP1`, Waves 1–3)

Native single-node **`SM121` (`sm_121a`)** Flare/Helios/Selene port serving a **unified 4-model engine** (`Official T=1`, `@0xBakeer` `Loop4-HC v3.0 T=3`, `@jcartu` `WARMIND T=1`, `WARMIND-Looped T=3`) + **`RadixArk/Qwen4-35B-A3B-Dflash2` (`W=8`)** + **27-layer BF16 ViT Vision Tower ALWAYS ON** from our calibration-free **`HexInt6 / HexInt8 (HX6/HX8)`** quantization on a single 65 W NVIDIA DGX Spark (`GB10`, 128 GB UMA, `TP=1`).

- **Public Engineering Report:** [`https://turquoisebay.ai/share/qwen4-35b-hx6-sm121/`](https://turquoisebay.ai/share/qwen4-35b-hx6-sm121/)
- **Pre-Quantized Hugging Face Weights:** [`https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6`](https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6) (`48.61 GiB` / 49 shards, `27.90 GiB` GPU core, 27L BF16 ViT preserved)
- **HexInt6 (`HX6/HX8`) Format Paper:** [`https://turquoisebay.ai/share/hexint6/`](https://turquoisebay.ai/share/hexint6/)
- **Status:** Published, Release-Qualified & 4× Independent Read-Only Audited (`100%` audit integrity, `0` P0)

---

## 1. Public Fork Branches & Pinned Commits (`sm121-qwen4-hx6`)

| Fork Repository | Public Branch | Verified Commit | Key SM121 (`sm_121a`) Innovations |
|---|---|---|---|
| [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer/tree/sm121-qwen4-hx6) | `sm121-qwen4-hx6` | `eceaa0334cb2` | **`42/42` zero-spill `sm_121a`/`sm_89` cubins** (`0 B` stack / `0` register spills): dynamic 48-SM grid/Split-K, GB10 24 MiB L2 CTA swizzle + SMEM bank padding, `TP=1` `I=512` `fc2` prefill, register-hoisted `HX8` GEMM (`124 → 118` regs, `105.6 TOPS`), fused zero-spill `HX8` gated-RMSNorm & QSA-gate RHT-128+INT8 epilogues, ephemeral `delta_rule_sm120` `tensormaps_t` fix (`297/297` GB10 tests; routed MoE **`1.85×–2.13×`** faster than `b12x` MXFP8; dense `HX8` `241.8 GB/s` = `88.6%` peak). |
| [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/sm121-qwen4-hx6) | `sm121-qwen4-hx6` | `b7133fc37676` | Wave 4 **`104`-graph compaction** (`262 → 104` graphs, `6.28×` faster cold compile `1.20 h` vs `7.55 h` MXFP8), FlashInfer CuTe-DSL `chunk_gated_delta_rule` `slot_mode` GDN prefill, bit-exact `mc=256` L2-chunked BF16 HyperConnection (`enable_fp_fusion=False`, all 809 BF16 protected tensors untouched), silicon-calibrated `W6A16` verify policy (`58/58` GB10 tests). |
| [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/sm121-qwen4-hx6) | `sm121-qwen4-hx6` | `c8783ede731c` | Native ARM64 Helios/Selene build, single-rank `TP=1` `CopyEngineGate` (`gate_peer_access=false`) for zero-tax UMA→NVMe offload, lazy `fx_graph_runnable` thunk fix for PyTorch `2.14.0a0`. |

---

## 2. Headline Quartet & Synthetic Reference Benchmark Card

Measured head-to-head on identical single NVIDIA DGX Spark (`GB10`, 128 GB UMA [`121.69 GiB` OS-visible], `TP=1`, `--memory-limit=-6G`, `DFlash2 W=8` with `--online-mxfp8 --draft-head-quantization nvfp4`, lossless BF16 target `lm_head`, **27-layer BF16 ViT Vision ALWAYS ON**).

| Headline Quartet Dimension | **Wave 3 `HX6/HX8` (Disk PLE + 192G NVMe / Disk PLE)** | Native `SM121 MXFP8` (Disk PLE) | Advantage vs. `MXFP8` (and MiaAI-Lab FP8 Ref) |
|---|---|---|---|
| **1. Prefill (Cold, Warm `300k` Δ & Cold-Restart NVMe)** | **Cold (`Official T=1`, 0 precision shortcuts):** `8K` **`5,570–5,601`**, `16K` **`5,831–5,833`**, **`32K` `5,913–5,920`** (`5.55 s`), **`64K` `5,851–5,867`** (`11.18 s`), `128K` **`5,679–5,694`** (`23.03 s`), **`300K` `5,006–5,069` Code / `5,008–5,045` Prose**, **`1M` `3,618` Official / `3,629` WARMIND** (`Looped T=3`: `64K` `2,559–2,562`, `1M` `1,689–1,696`).<br/>**Warm `300k + 8.7k` Δ (`97.2%` hit):** `C=1` **`2.23 s` Code / `2.25 s` Prose** (`26.7×` faster than cold); `C=4` `8.71 s / 8.32 s`; `C=8` `18.01 s / 16.03 s`.<br/>**Cold-Restart `64K` NVMe Reload (`17.05 s` boot, `0.0 s` scan):** **`292.5 ms` idle (`38.91×`)** · **`563.6 ms` `3×`-conc (`20.18×`)** · **`920.8 ms` Vision (`12.64×`)**, **`0` CRC**. | `32K`: `3,898` · `64K`: `3,874` · `300K`: `3,411–3,533` · Warm `300k+8.7k` `C=1`: `2.98 s / 3.05 s` | **`+51.5%`** vs `MXFP8` @ 64K; **`+16.9%`** vs MiaAI-Lab FP8 (`5,018` @ 64K) and **`+12.2%`** (`5,277` @ 32K) while keeping all **809 BF16 protected tensors** + 27L ViT lossless! |
| **2a. Decode — Realistic `300k + 8.7k` Δ Agentic (`Official T=1`, `0` evictions, `eff=off`)** | **Code:** `C=1` **`74.2`** warm (`81.6` cold-tail) · `C=4` **`189.4` sum / `150.1` wall / `44.0`/req** · **`C=8` (`2.45M`) `237.2` sum / `168.8` wall / `30.1`/req**.<br/>**Prose:** `C=1` **`65.3`** · `C=4` **`147.2` sum / `118.2` wall / `35.2`/req** · **`C=8` (`2.47M`) `206.8` sum / `138.9` wall / `24.2`/req**. | Code: `56.9` / `32.8`/req / `21.1`/req<br/>Prose: `50.6` / `26.6`/req / `18.3`/req | **`1.30× / 1.34× / 1.43×`** Code per-req med; **`1.29× / 1.32× / 1.32×`** Prose per-req med. |
| **2b. Secondary Synthetic Short-Context Sweep (`C1..C16`, `eff=off` & `eff=high`)** | **`eff=off` (`Official T=1`, UMA / `+NVMe`):** Code `C1` **`110.1` (`114.0` req)**, `C16` **`434.2 / 439.4`** (`WARMIND` **`447.8`**!) · Prose `C1` **`66.2`**, `C16` **`303.2 / 312.2`** (`Looped T=3`: Code `61.2 / 249.5`, Prose `40.6 / 172.1`).<br/>**`eff=high` (`+NVMe`, `Official` / `Looped`):** Code `C1` **`73.0 / 52.5`**, `C4` **`184.9 / 99.7`** · Prose `C1` **`67.5 / 41.0`**, `C4` **`150.0 / 91.7`**. | `eff=off` `Official`: Code `76.0 / 283.9`, Prose `52.2 / 188.1`; `Looped`: Code `40.3 / 156.6` | **`1.45×–1.74×`** Code, **`1.27×–1.66×`** Prose across `C1..C16`. |
| **3. Live UMA KV + NVMe L3 & Footprint** | **Core Fixed:** **`31.95 GiB`** (`104` graphs, `1.20 h` compile) · **Live `T=3` UMA KV:** **`3,899,392`** Disk PLE (`3,887,104` + `192G` NVMe = **`13.0× 300k`**, `555` snaps; `2,916,352` RAM PLE) · **Host RAM KV:** `0 GiB` (UMA) · **NVMe L3:** **`192 GiB`** (`~10.3M` tok / `~34× 300k`, `96.15%` Disk PLE row-cache hit). | Fixed `39.96 GiB` (`262` graphs, `7.55 h` compile) · UMA KV `3,313,664` Disk PLE / `2,314,240` RAM PLE | **`-8.01 GiB (-20.0%)`** weights · **`+17.7%`** Disk-PLE KV / **`+26.0%`** RAM-PLE KV · **`6.28×`** faster compile! |
| **4. Quality, Vision, Gates & Reasoning** | Primary speed/agentic/`HumanEval+` at **`reasoning_effort=off`** (`temp=0.0`); thinking speed/hygiene separately at **`reasoning_effort=high`**. **Vision:** **`24/24` strict (`100%`)** · **1M NIAH:** **`20/20`** · **Hygiene:** **`0` CJK / `0` loops / `0` leaks** (`32/32`) · **IF:** `39/40` · **`HumanEval+` (`n=20×4`):** `77/80 (96.25%, 20/20 Looped)` · **WARMIND DUO:** **`4/4` bit-exact `0.00e+00`** (`0` retries) + `48/48` benign · **Zero-Tax NVMe:** **`4/4` PASS (`0 B` spill, `0` CRC)** · **Isolation:** **`12/12`** + peer UUID PASS · **Non-Blocking `64K`:** **`441.6 ms` (`T=1`) / `591.9 ms` (`T=3`)** max stall (`83×`/`112×` headroom). | `12/12` Vision (`2` arms), `4.31` 128-tok DUO `Δlogp` (`8` retries) | Higher fidelity (`-31.5%` KLD vs BF16, `-33.8%` Vision KLD) + bit-exact DUO parity. |

---

## 3. Why Disk PLE + Disk-Only Prefix Cache Dominates on 128 GB UMA

On a unified-memory GB10 SoC (`121.69 GiB` OS-visible), CPU and GPU share one physical LPDDR5X pool:
- Moving the `19.07 GiB` Per-Layer Embedding (`PLE`) table from `ram` to `disk` (`1 GiB` row cache + async lookahead) frees **`+18.0 GiB` directly into live GPU KV** (`2.92M → 3.90M` tokens, `+33.7%`) while hitting **`96.15%`** in the 1 GiB row cache (`0` evictions, `0.66 GB` NVMe read across `3.85M` lookups).
- Setting `--prefix-cache-memory 0` avoids pointless UMA-to-UMA copies and lets `CopyEngineGate` spill straight UMA → `192 GiB` NVMe L3 with **`0 B` spill tax** whenever working sets fit in UMA.

---

## 4. Step-by-Step Single-DGX-Spark Deploy Guide

1. **Apply mandatory GB10 UMA host hygiene** (see [`docs/host-os-tuning.md`](../../docs/host-os-tuning.md) — **never** run `mstlink`/`mlxlink`/`mlxconfig`/`mstflint` on GB10):
   ```bash
   # Keep static hugepages disabled on UMA (expect 0)
   sysctl -n vm.nr_hugepages

   # Disable ARM cpuidle LPI-1,2,3 (WFI-only)
   for f in /sys/devices/system/cpu/cpu*/cpuidle/state{1,2,3}/disable; do
     echo 1 | sudo tee "$f" >/dev/null
   done
   ```

2. **Clone our three public `sm121-qwen4-hx6` branches and build:**
   ```bash
   git clone -b sm121-qwen4-hx6 https://github.com/hughmadden/flashinfer.git
   git clone -b sm121-qwen4-hx6 https://github.com/hughmadden/hyperflare-recipes.git
   git clone -b sm121-qwen4-hx6 https://github.com/hughmadden/hyperflare-inference.git

   # Build native ARM64 Rust `flare` binary and install Python packages
   (cd hyperflare-inference && cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare)
   pip install --no-deps --no-build-isolation ./hyperflare-inference/heliopause
   BUILD_NVEP=0 pip install --no-deps --no-build-isolation -e ./flashinfer
   pip install --no-deps --no-build-isolation -e ./hyperflare-inference -e ./hyperflare-recipes
   ```

3. **Download pre-quantized `HX6/HX8` weights and `DFlash2` drafter:**
   ```bash
   hf download dangermoose/Qwen4-35B-A3B-HX6 --local-dir ./models/Qwen4-35B-A3B-HX6
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2
   ```
   > **Sidecar Note:** `Loop4-HC v3.0` (`@0xBakeer`) and `WARMIND` (`@jcartu`) are **optional operator-supplied pure-safetensors overlays** and are **not** bundled inside `dangermoose/Qwen4-35B-A3B-HX6`. Use the standalone `Official T=1` export command below if you only have the two Hugging Face downloads above, or place your local pure-safetensors sidecar files under `./sidecars/` for the optional 4-model unified export.

4. **Create a local `config.toml` (aligning export and serve paths) and export the `TP=1` core (`104` CUDA graphs, Vision ALWAYS ON, `~1.20 h` cold compile):**
   ```bash
   mkdir -p ./cores ./kernels ./approved ./nvme-prefix-cache
   cat > ./config.toml <<EOF
   [paths]
   core_cache = "$(pwd)/cores"
   kernel_cache = "$(pwd)/kernels"
   EOF

   # Standalone Official T=1 export (requires only the two HF downloads above)
   B12X_HX6_MOE_PREFILL_THRESHOLD=128 \
   FLARE_DFLASH_SNAPSHOT=./models/Qwen4-35B-A3B-Dflash2 \
   python3 -m hyperflare_recipes.cli export ./models/Qwen4-35B-A3B-HX6 \
     --config ./config.toml \
     --gpus 0 --max-concurrency 16 --prefill-chunk-size 4096 \
     --speculative-method dflash2 --mtp-draft-tokens 7 \
     --online-mxfp8 --draft-head-quantization nvfp4
   ```
   *(Optional unified 4-model build — only if you have supplied local pure-safetensors `Loop4-HC v3.0` and `WARMIND` sidecars under `./sidecars/`, append `--loop-sidecar ./sidecars/loop4hc-v30-bf16.safetensors --loop-depths 1,3 --no-loop-cd-variants --steering-sidecar ./sidecars/warmind-v1-steering.safetensors` to the export command above.)*

   Ignition writes the signed core under `./cores/.../model.safetensors` and creates `./development-publisher.json` beside `./config.toml`.

5. **Serve recommended production configuration (`3.89M` live UMA KV + `192 GiB` NVMe L3):**
   ```bash
   chattr +C ./nvme-prefix-cache 2>/dev/null || true
   CORE_PATH="$(find ./cores -name 'model.safetensors' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"

   ./hyperflare-inference/flare-cli/target/release/flare run "$CORE_PATH" \
     --config ./config.toml \
     --publisher-keys ./development-publisher.json \
     --trust-store ./approved/trust.toml \
     --gpus 0 --host 127.0.0.1 --port 8000 \
     --embedding-table-storage disk \
     --memory-limit=-6G \
     --prefix-cache-memory 0 \
     --prefix-cache-disk ./nvme-prefix-cache \
     --prefix-cache-disk-limit 192G \
     --lossless-kv-compression off \
     --prefix-cache-drain-on-shutdown=on \
     --offline
   ```
   *(On first run in an interactive TTY, confirm `local-development` once to persist `./approved/trust.toml`. Never pass `--embedding-table-resident-scales` on Qwen4-35B-A3B, which uses single-plane `FP8_E4M3_GLOBAL` PLE.)*

---

## 5. Attribution

Wave 3's zero-precision-shortcut prefill breakthrough (`4,346 → 5,867 tok/s`) was directly inspired by **`MiaAI-Lab`** (`Qwen4-35B-FP8-DGX-Spark`), **`Morrowmake`**, and **Ash Hart (`TensorFold` / `flashnext`)**. Built on `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `@0xBakeer` (`Loop4-HC v3.0`), `@jcartu` (`WARMIND`), `eidonix/Qwen4-35B-A3B-MXFP8` baseline, `NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, and `local-inference-lab/flashinfer`.

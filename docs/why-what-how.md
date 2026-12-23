# Why, What & How — Hardware-First Flare Engineering

## 1. Why This Repository Exists

Open-weights frontier models ship as raw weight checkpoints, while real-world GPU hardware spans wildly different memory hierarchies, interconnects, and instruction sets:

- **Blackwell Workstation (`SM120`, e.g., `4× RTX PRO 6000 Max-Q 96 GB`)** — high per-GPU GDDR7 VRAM (`384 GB`), PCIe Gen5 ×16 switch P2P, native `NVFP4`/`MXFP8` Tensor Cores + Programmatic Dependent Launch (`PDL`), and a single shared host PCIe Gen4 uplink.
- **Ada Lovelace Multi-GPU (`SM89`, e.g., `2×` or `8× RTX 4090 D 48 GB`)** — massive aggregate GDDR6X bandwidth (`~8 TB/s` on 8 cards) at roughly half the hardware cost of Blackwell workstations, but **zero** TMA, **zero** PDL, **zero** native FP4 Tensor Cores, and dual-socket (`4+4`) PCIe Gen4 interconnects.
- **Unified Memory Edge Clusters (`SM121`, e.g., `1×` or `4× NVIDIA DGX Spark GB10 128 GB UMA`)** — 65 W desktop nodes with `128 GB` unified LPDDR5X (`273 GB/s`), 48 SMs, 24 MiB L2, and `200 GbE` lossless RoCEv2, where CPU and GPU share one physical memory pool so host RAM offload would steal live GPU KV cache.

**Hardware-first engineering principle:** Start from the actual silicon you own — its exact memory bandwidth, L2 cache size, PCIe/RoCE topology, register file, and page-table geometry — work out the optimal weight placement, collective schedule, quantization layout, and memory tiering for that hardware, and then **build or customize the software stack to match it**. Upstream software caps do not dictate hardware purchases or serving architectures.

This hub collects all of our public **Flare (`NVIDIA/hyperflare-inference` + `local-inference-lab/hyperflare-recipes` + `local-inference-lab/flashinfer`)** variations, verified benchmark cards, host tuning playbooks, and reproducible build/export/serve recipes in one place.

---

## 2. What Flare Is (Architecture Overview)

Flare separates **offline AOT graph compilation** from **zero-Python native Rust serving**, built over three open-source repositories:

```mermaid
flowchart TB
    subgraph HW["Physical Silicon & Host OS Layer"]
        direction LR
        SM120["SM120 Blackwell<br/>4× RTX PRO 6000 96 GB<br/>PCIe Gen5 P2P + NVMe"]
        SM89["SM89 Ada Lovelace<br/>2× / 8× RTX 4090 D 48 GB<br/>Dual-Socket PCIe Gen4 + HugeTLB"]
        SM121["SM121 GB10 UMA<br/>1× / 4× DGX Spark 128 GB<br/>cpuidle WFI + 200 GbE RoCEv2"]
    end

    subgraph KRN["1. flashinfer (b12x Kernels & Collectives)"]
        B12X["CuTe-DSL & Native CUDA Cubins (0-spill)<br/>MXFP4/MXFP8/HexInt6/EXL3 MoE & Dense<br/>Compressed Sparse MLA · GDN · Hier-4+4 PCIe & RoCE"]
    end

    subgraph RCP["2. hyperflare-recipes (Model Preparation & Wiring)"]
        REC["Model Graphs · TP/EP Sharding · CSF Scales<br/>Speculative Drafters (DSpark / DFlash2 / MTP)<br/>Vision Encoders (Always ON) · Pure-Data Sidecars"]
    end

    subgraph INF["3. hyperflare-inference (Ignition · Helios · Selene · Orbit)"]
        direction LR
        IGN["Ignition (Python AOT)<br/>Exports signed .safetensors core<br/>+ captured CUDA graphs"]
        HEL["Helios (Native Rust)<br/>Zero-Python CUDA-graph runner<br/>Scheduler · Dual-Alias Lock · Metrics"]
        SEL["Selene (3-Tier KV)<br/>GPU VRAM → Host DRAM → NVMe<br/>CopyEngineGate (Zero-Tax Offload)"]
        ORB["Orbit (Multi-Host)<br/>Distributed RoCEv2 export & run<br/>Switch-local TP4 / PP2 cells"]
    end

    subgraph API["OpenAI-Compatible Serving Surface"]
        SRV["Locked Model Aliases · Vision Multimodal · Tool Calling · Prometheus /metrics"]
    end

    HW --> KRN
    KRN --> RCP
    RCP --> IGN
    IGN -->|Signed Runtime Core| HEL
    HEL <--> SEL
    HEL <--> ORB
    HEL --> API
```

| Layer | Upstream Repo | Role in the Stack |
|---|---|---|
| **Kernels & Collectives** | [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) (derived from [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer)) | `b12x` CuTe-DSL and CUDA kernels for quantized MoE/dense GEMM/GEMV, MLA/GDN/QSA attention, fused RMSNorm/mHC, and PCIe/RoCEv2 collectives. |
| **Model Recipes** | [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) | Declarative model wiring: weight quantization & CSF scale compression, speculative drafters, multimodal vision towers, row-sharded prefill/attention, and steering/loop sidecars. |
| **Compiler & Runtime** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | `Ignition` (PyTorch/Inductor AOT graph capture into immutable signed cores), `Helios` (zero-Python Rust server, scheduler, Engram/PLE reader, OpenAI API), `Selene` (GPU/RAM/NVMe prefix-cache tiering), and `Orbit` (multi-host cluster execution). |

---

## 3. How Our Customizations Stack Cleanly Over Upstream

Monolithic "everything forks" rot quickly as upstream `flashinfer`, `hyperflare-recipes`, and `hyperflare-inference` merge dozens of PRs per week. Our current generation (`DeepSeek-V4.1-Flash-1214`) enforces a **strict layered architecture** so every hardware customization stays isolated and upstream PRs rebase cleanly:

```mermaid
flowchart LR
    UP["Upstream Main (2026-12-20)<br/>hyperflare-inference<br/>hyperflare-recipes<br/>flashinfer"] --> L0["L0: common/runtime (unified-ds41-20261222)<br/>• Pure Leviathan Copy-Drafting (W=16/32/64)<br/>• True unclamped greedy T=0.0 + 6 bug PRs<br/>• FLARE_HOST_HUGETLB=1 (auto-gated)<br/>• Fail-closed HTTP+gRPC dual aliases + Auto gateway<br/>• RTX 4090 D PCI ID (0x2685)"]
    L0 --> L1["SM120 (Blackwell)<br/>Runs upstream directly!<br/>--row-shard-prefill + chunk=8192"]
    L0 --> L2["L2: sm89-tp8 (ds41-1214-unified-v3)<br/>Autotuned Stream-K wo_projection + FP16-MMA DSA<br/>Hier4x2 INT7 + Ring1D i4_ring + MXFP8 head<br/>Host-VMM snapshots + 2 MiB HugeTLB + NVMe drain"]
    L0 --> L3["L3: sm121-tp4 (ds41-1214-unified-v3)<br/>4x DGX Spark GB10 switched 200 GbE RoCEv2<br/>512 B O_DIRECT Disk Engram + 8 GiB mlock RowCache<br/>48-SM FusedRouterTopK + GlobalKVTap + 22.97M UMA KV"]
```

### Why This Layering Pays Off
1. **Only fork where silicon requires it:** On Blackwell (`SM120`), upstream Flare `main` already delivers `47–49k` TTFT (`51.3k` GPU-only) prefill out of the box with `--row-shard-prefill --row-shard-attention --prefill-chunk-size 8192`, so our unified fork (`unified-ds41-20261222`, tag `ds41-1214-unified-v3`) targets `SM89 TP8` (`L2`) and `SM121 TP4` (`L3`).
2. **Small, auditable rebases:** Stripping retired experiments (such as custom `--max-overlays` forks now superseded by upstream `--steering-sidecar`) keeps the full Ada `SM89` rebase across all three repositories small, isolated to `is_sm89` / `pre_hopper` device guards, and clean to rebase onto future upstream drops.
3. **One-variable `A/B/A` discipline:** Experimental kernel and scheduler batches never land mixed with baseline bring-up; they enter only after clean baseline qualification passes all release gates.

---

## 4. Standing Engineering Contracts

Every recipe in this repository adheres to five non-negotiable engineering invariants:

1. **Vision Is Always On:**
   Every model that ships with a vision encoder keeps its vision tower compiled, resident, and verified end-to-end (`deepseek_v41_vision` 32L ViT on DeepSeek-V4.1-Flash, 27L BF16 ViT on Qwen4-35B-A3B, MoonViT on Kimi K3.1 Pro, 47L Perception ViT on Step-5-Preview). We never disable vision (`--language-model-only`) to inflate text-only KV cache numbers.
2. **Self-Export Only & Pure-Data Sidecars:**
   We always export runtime cores locally from raw official Hugging Face checkpoints using local operator-generated Ed25519 publisher keys. Community steering/looping customizations (such as `jcartu/WARMIND-1214-Steering-Sidecar`) are consumed strictly as **SHA-256-verified pure safetensors data** — never pre-compiled third-party `.flare` binary packages or untrusted publisher keys.
3. **Locked Dual-Alias Steering Sidecar Contract:**
   When serving both standard and steered variants from one resident GPU core (`DeepSeek-V4.1-Flash-1214` at `steering_scale=0.0` and `DeepSeek-V4.1-Flash-1214-Uncensored` at `steering_scale=1.0`), Helios pins `--model-alias <name>=steering_scale=<val>` and **fails closed (`HTTP 400`)** on any client-supplied `core_parameters` or `steering_scale` override. This blocks both privilege escalation across aliases and arbitrary-float prefix-cache DoS (since Blake2b prefix cache keys bind `steering_scale` and `steering_sidecar_sha256`).
4. **Zero-Precision-Shortcut Verification & Honest Quantization Reporting:**
   When porting or quantizing (`HexInt6/HexInt8`, `EXL3`, `NVFP4`), we explicitly document which tensors are quantized and which sensitive tensors remain BF16, and verify accuracy, KL divergence, Vision, NIAH, and hygiene (`0` CJK leaks, `0` repetition loops) directly on silicon.
5. **Independent Read-Only Code & Telemetry Audits:**
   Every optimization wave undergoes an independent, strictly read-only audit covering correctness/fidelity bugs, untapped single-stream and prefill optimizations, concurrency/KV starvation curves, and telemetry integrity before publication.

---

## 5. Attribution & Community Credits

All scripts, configuration templates, and documentation in this repository are licensed under the [Apache License 2.0](../LICENSE). Upstream code, kernels, sidecars, and model weights remain under their respective upstream licenses and `NOTICE` files.

| Project / Contributor | Contribution |
|---|---|
| **[Local Inference Lab](https://github.com/local-inference-lab)** | Flare recipes (`hyperflare-recipes`), `b12x` CuTe-DSL kernel library (`local-inference-lab/flashinfer`), `llm-inference-bench` (`LIL`), and the Blackwell reference serving architectures. |
| **[NVIDIA Hyperflare Team](https://github.com/NVIDIA/hyperflare-inference)** | `Ignition`, `Helios`, `Selene`, `Heliopause`, `Orbit`, and the native Rust `flare` runtime; plus NVIDIA CUDA, CUTLASS, and CuTe-DSL. |
| **[FlashInfer Team](https://github.com/flashinfer-ai/flashinfer)** | Upstream FlashInfer attention and kernel infrastructure. |
| **DeepSeek AI** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and `DeepSeek-V4.1-Flash-1017` MoE + Engram + MoonViT models. |
| **Qwen / Alibaba Cloud** | `Qwen/Qwen4-35B-A3B` hybrid Gated DeltaNet + QSA MoE model and 27-layer BF16 ViT Vision tower. |
| **`MiaAI-Lab`, `Morrowmake`, & Ash Hart (`TensorFold` / `flashnext`)** | Native `chunk_gated_delta_rule_sm80` GDN prefill kernel, `Qwen4-35B-FP8-DGX-Spark` single-Spark prefill inspiration, `TensorFold` Wave 3/4 kernel/scheduler ideas (`plain8`, fused HC, low-C full draft), `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks` (`2.50 bpw`), and `TFQ5`. |
| **`@jcartu`** | `WARMIND` per-layer orthogonal attention steering methodology, pure-safetensors steering sidecars ([`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar), Qwen4 WARMIND), and `serve/warmind_gateway.py` ([`jcartu/WARMIND`](https://github.com/jcartu/WARMIND)) powering our fail-closed 3-model `WARMIND-Auto` gateway. |
| **Bonelli Systems (`Pico v2`)** | [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) lossless inspirations: sub-page `512 B` `O_DIRECT` + `5 ms` APST keepalive + `mlock` Disk Engram, 4-gram prompt-lookup & OpenAI `prediction` copy-drafting, 48-SM `FusedRouterTopK`, and `B > 1` packed burst prefill CED. |
| **Brandon M. Music (`LocalSpark`)** *(compute donated by **Lambda Labs**)* | [`brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark) & [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE): opt-in Stage-1 `GlobalKVTap` + distilled MTP drafter bridge inspired by NVIDIA NVLabs SoloSpec. |
| **`@0xBakeer` & `@jasontitus` (`sliderforthewin`)** | `Loop4-HC v3.0` (`Qwen4-35B-A3B` zero-LoRA Depth-AttnRes `T=3` looping) and `Looped-DeepSeek-V4.1-Flash` (`LoopCD-Hidden`). |
| **`RadixArk` & `eidonix`** | `Qwen4-35B-A3B-Dflash2` (`W=8` speculative drafter) and `Qwen4-35B-A3B-MXFP8` comparison baseline. |
| **`dangermoose` / Turquoise Bay AI** | [`HexInt6 / HexInt8 (HX6/HX8)`](https://turquoisebay.ai/share/hexint6/) quantization format and [`dangermoose/Qwen4-35B-A3B-HX6`](https://huggingface.co/dangermoose/Qwen4-35B-A3B-HX6) weights, SM89/SM120/SM121 Flare ports, Elastic VMM v2, and reproducible benchmark reports. |
| **`KindlingAI` & `BobClawblaw`** | `EXLR8` (`K2` / `sens12`) and `BobClawblaw/Ergo-EXL3-4.0bpw-mcg` quantizations evaluated in archived Ergo research. |
| **`aikitoria` & `QuixiAI`** | Open GPU kernel module patches enabling 2 MiB `MAP_HUGETLB` `cudaHostRegister` (`nv_get_compound_order`), Blackwell PCIe requester atomics, and system memory pool trimming. |
| **StepFun & Moonshot AI** | `Step-5-Preview-NVFP4` and `Kimi K3.1 Pro` base models evaluated in multi-GPU SM89 Flare ports. |

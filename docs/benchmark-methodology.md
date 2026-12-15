# Benchmark Methodology & Release Qualification Gates

Synthetic microbenchmarks routinely hide the bottlenecks that actually govern interactive coding agents and multi-user production servers. Every published recipe and benchmark card in `flare-recipes` follows a unified measurement and disclosure protocol.

---

## 1. Mandatory Headline Quartet

Every benchmark card reports all **four** dimensions together — never decode without prefill, never single-stream without concurrency, and never math-only decode headlines:

| Dimension | Required Metrics | Why It Matters |
|---|---|---|
| **1. Prefill** | Cold prefill `tok/s` + TTFT across context lengths (`16k / 64k / 128k / 300k` and `1M` where applicable) **AND** warm cached-prefix delta TTFT **AND** cold-restart NVMe reload TTFT (when NVMe KV is active). | Captures both initial repository ingestion latency and multi-turn prompt reuse speed. |
| **2. Decode (`C=1` AND `C>1`, Code & Prose Split)** | Single-stream (`C=1`) **AND** multi-stream concurrency (`C=4 / C=8 / C=16 / C=32`, both aggregate and per-request median `tok/s`), explicitly split into **Code** and **Prose**. | Speculative acceptance (`τ`) differs sharply between structured code and open-ended prose; collapsing them hides real behavior. |
| **3. Live KV Cache Sizes (All Tiers)** | Base All-VRAM GPU KV, Max Elastic GPU KV (if applicable), Host RAM KV tier, and NVMe/Optane persistent KV tier — reported in **both tokens AND concurrent `300k`-session equivalents**. | Determines how many long-context agent sessions stay resident without thrashing or preemption. |
| **4. Quality, Vision & Exact Reasoning Level** | Paired Code & Prose accuracy/checks, Vision verification score (Vision ALWAYS ON), hygiene counts (`CJK`, `loops`, `refusals`, `non_stop`), and the **exact `reasoning_mode` / `reasoning_effort`** and sampling settings used for every run. | Makes speed comparisons apples-to-apples and prevents silent quality regressions or reasoning-mode mismatches. |

---

## 2. Realistic Agentic Concurrency vs. Synthetic `LIL` Sweeps

We report **both** regimes and keep them strictly labeled:

- **Primary — Realistic Agentic Concurrency (`200k–500k` Context + `4k–16k` Warm Delta):**
  Real coding and research agents operate with an already-cached **`200k–300k+` token repository/conversation prefix**, append a realistic **`+4,096` to `+16,384` token delta turn** (tool outputs, file diffs, test logs), and generate a multi-hundred to multi-thousand token reply concurrently across `C=1`, `C=4`, and `C=8` independent sessions.
  - Every `delta=0` cold capture must verify `cached_tokens < page_tokens` (fail-closed against accidental warm-cache contamination).
  - Multi-stream cards disclose **steady-state active overlap** (`active_window` / `sustained_overlap`), **fixed-256 simultaneous progress**, and **per-request median `tok/s`** so queued waves are never misrepresented as simultaneous batch decode.

- **Secondary External-Leaderboard Reference — Synthetic Short-Context Sweeps (`LIL` `0k–32k`):**
  Independent short-context sweeps (such as `llm-inference-bench` / `LIL v0.9.2` or `1.7.1 standard/1` across `C1..C32` at `0k / 16k / 32k`) are valuable for apples-to-apples hardware comparisons against external community leaderboards, **not** as realistic agentic concurrency proxies. They are always labeled explicitly as synthetic leaderboard references.

---

## 3. Standard Release Qualification Gates

Before any new build or hardware profile is marked qualified, it must pass seven automated gates:

```mermaid
flowchart LR
    G1["1. Headline Quartet<br/>Cold 16k/128k/300k PF<br/>Warm 300k+4k/16k C1/4/8<br/>Code & Prose Split"] --> G2["2. Alias Lock & Isolation<br/>HTTP 400 on client override<br/>HTTP 404 on bare ID<br/>0 cross-alias KV hits"]
    G2 --> G3["3. Vision & Tools<br/>24/24 Vision (8 Geo + 8 Count + 8 OCR)<br/>4/4 Structured Tools<br/>Tested at BOTH 0.0 & 1.0"]
    G3 --> G4["4. Speculative Parity<br/>Per-alias DSpark / DFlash2<br/>acceptance rate & depth log<br/>0 silent drafter collapse"]
    G4 --> G5["5. Zero-Tax KV Offload<br/>0 demotions/promotions under fit<br/>0 CRC errors · <=2-3% delta<br/>Cold-restart NVMe reload"]
    G5 --> G6["6. Non-Blocking Prefill<br/>4× short interactive decode<br/>finish BEFORE 300k TTFT<br/>Bounded ITL / zero stalls"]
    G6 --> G7["7. Blind Quality & Audit<br/>Code + Prose correctness<br/>0 CJK / 0 loops / 0 benign ref<br/>Causal steering + Read-Only Audit"]
```

### Key Gate Definitions
1. **Zero-Tax RAM/NVMe Offload:** Compare `offload OFF` vs. `RAM + NVMe ON` when the active working set fits in VRAM. Verify `device_kv_pages_demoted == 0`, `device_kv_pages_promoted == 0`, `0` CRC failures, and `offload_tps / baseline_tps >= 0.98` (or `<= 3%` step regression on multi-model UMA profiles). When NVMe persistence is enabled, execute a full process stop + cold restart and prove exact prefix reload with `0` CRC errors and `0` cross-variant hits.
2. **Non-Blocking Large Prefill:** Launch 4 concurrent short interactive decode requests alongside a `64k` or `300k` cold prefill. All short requests must emit tokens continuously and finish **before** the large cold prefill emits its first token, with bounded max inter-token pause (`<250 ms` target on `1214`) while the large prefill measurably advances.
3. **Alias Lock & Spoof Rejection (`DeepSeek-V4.1-Flash-1214`):** Verify `HTTP 400` on any client-supplied `core_parameters` (opposite scale, identical scale, arbitrary float DoS `0.42`, `{}`, `null`) and `HTTP 404` on bare unaliased checkpoint IDs or unknown model names, with `0` scheduler admissions or cache mutations.
4. **Honest Entropy & Budget Disclosure:** Ensure omitted `"seed"` fields use fresh per-request entropy (never lockstep `seed=0` batching), and explicitly report `non_stop` (`finish_reason == "length"`) counts whenever high-reasoning runs hit `max_tokens`.

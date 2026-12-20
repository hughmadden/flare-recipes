# DSF Flare Campaign Extension — SM120/SM121 portability, Blackwell fixes and remaining SM89 fixes

**Date:** 2026-12-20 AEDT  
**Companion to:** [REPORT.md](REPORT.md) (original SM89 campaign: 91-entry catalogue, 22 published fixes).  
**Status:** extension delivered; **nothing submitted upstream**; no production endpoints modified or restarted. Accepted fixes are committed and pushed as fork-local branches in `hughmadden/hyperflare-inference`, `hughmadden/hyperflare-recipes` and `hughmadden/flashinfer`. GitHub Actions is disabled on all three code forks and on `hughmadden/flare-recipes`.

---

## Summary

| Workstream | Result |
|---|---|
| SM89 missing-fix catalogue (66 covered entries) | **59 accepted at CPU/static scope**; **7 open/blocked** with recorded evidence |
| SM120 expansion | 19 reviewed SM89 fixes ported; **7 BFIX + 5 IR candidates accepted**; IR-03/IR-04 remain open blockers after six rounds |
| SM121 expansion | 19 reviewed SM89 fixes ported; **5 FI + 6 IR candidates accepted at CPU/static scope**; hardware gates remain open |
| Independent review | Astra 6.3 high on every remediation round; Gemini 4 Neon X-high final reviews for portability, kernel, API-c and SM121 waves |
| Hardware verification | SM120 4× RTX PRO 6000 host: 211 combined kernel/contract tests, 70 BFIX tests, accepted IR Python 36/40 (4 environmental failures from a missing compiled extension). SM121 hosts: 32 FI + 45 IR inference + 28 recipes tests pass. Full GPU parity/replay remains gated. |

The original 91-entry SM89 catalogue identified 22 published fixes in the first phase. The extension covered the **remaining confirmed entries, test gaps and guards** and ran the same test-first → fix → independent review workflow across SM120 and SM121.

---

## Published extension branches

All branches build on the public campaign test branches (`campaign/dsf-bugfix-20261219`) in each fork. Nothing was merged upstream.

### hyperflare-inference

| Branch | Head | Status |
|---|---|---|
| [`fix/fix-api-a-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-api-a-20261220) | `98d1cf58` | **Accepted:** B031–B035, B011–B013 (B035 closed after five rounds) |
| [`fix/fix-api-b-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-api-b-20261220) | `d50fbdee` | **Accepted:** B036–B042 (B039 pass-with-fixes: WebSocket inheritance unsupported) |
| [`fix/fix-api-c-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-api-c-20261220) | `e6215b37` | **Accepted:** B043, B047, B048, B049. **Blocked:** B044/B045 (upstream parser/pin); their 11 tests are explicitly `#[ignore]`d on this landing branch (`campaign_dsml`: 2 passed, 11 ignored). |
| [`fix/fix-selene-a-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-selene-a-20261220) | `af2b7525` | **Accepted:** B016–B023 (B021 High blocker closed; B017 pass-with-findings residual sizing notes) |
| [`fix/fix-selene-b-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-selene-b-20261220) | `66215fa1` | **Accepted:** B025, B028, B029 |
| [`fix/fix-stack-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-stack-20261220) | `cea1c895` | **Accepted:** B011–B013 |
| [`fix/fix-inference-extra-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-inference-extra-20261220) | `0ba0ccec` | **Accepted:** B064 (pass-with-fixes: production wiring test gap), B065 |
| [`fix/fix-sched-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/fix-sched-20261220) | `c588b280` | **Accepted:** B002, B003, B005, B007–B010; B006 test-fixed (sustained starvation unresolved). **Open High blocker: B004** (per-stratum freshness/confirmation ordering); branch is published for transparency and is not proposed as an accepted fix set. |
| [`fix/sm121-inf-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/sm121-inf-20261220) | `647d84c7` | **Accepted CPU/static:** SM121-IR-01..06; hardware gates open; IR-01 depends on SM121-FI-02 |
| [`fix/sm120-inf-20261220`](https://github.com/hughmadden/hyperflare-inference/tree/fix/sm120-inf-20261220) | `a8d70c5f` | **Accepted CPU/static:** SM120-IR-01/02/05/06/07. **Open blockers:** SM120-IR-03/IR-04 after six rounds incl. fresh redesign. |
| [`sm120-ds41-1220`](https://github.com/hughmadden/hyperflare-inference/tree/sm120-ds41-1220) / [`sm121-ds41-1220`](https://github.com/hughmadden/hyperflare-inference/tree/sm121-ds41-1220) | `628c141e` / `5112bad6` | Portability layers: 19 reviewed SM89 fixes ported to each architecture |

### hyperflare-recipes

| Branch | Head | Status |
|---|---|---|
| [`fix/recipes-20261220`](https://github.com/hughmadden/hyperflare-recipes/tree/fix/recipes-20261220) | `00012ae9` | **Accepted:** B062, B063, B066, B067 (CPU/static pass; published K2.5 half-bit execution explicitly blocked), B069 |
| [`fix/sm121-recipes-20261220`](https://github.com/hughmadden/hyperflare-recipes/tree/fix/sm121-recipes-20261220) | `fef919e9` | **Accepted CPU/static:** SM121-IR-01/02/06 recipe budget/green-context clamp changes |
| [`fix/sm120-recipes-20261220`](https://github.com/hughmadden/hyperflare-recipes/tree/fix/sm120-recipes-20261220) | `88cf234b` | **Accepted CPU/static:** SM120-IR recipe changes tied to accepted IR-02/04/05/06 |
| [`sm120-ds41-1220`](https://github.com/hughmadden/hyperflare-recipes/tree/sm120-ds41-1220) / [`sm121-ds41-1220`](https://github.com/hughmadden/hyperflare-recipes/tree/sm121-ds41-1220) | `bb8f6a8c` / `a53b1c20` | Portability layers |

### flashinfer

| Branch | Head | Status |
|---|---|---|
| [`fix/kernels-a-20261220`](https://github.com/hughmadden/flashinfer/tree/fix/kernels-a-20261220) | `bd47b4fc2` | **Accepted CPU/static:** B071 NaN-preserving saturation + contract hardening (source-contract residuals documented; GPU gate open) |
| [`fix/fix-kernels-b-20261220`](https://github.com/hughmadden/flashinfer/tree/fix/fix-kernels-b-20261220) | `638b9cc13` | **Accepted:** B073 fixture. **GPU-gated:** B072 (FC1/FC2 differential placeholder); **blocked/GPU:** B074 (arrival-order tie determinism) |
| [`fix/fix-kernels-c-20261220`](https://github.com/hughmadden/flashinfer/tree/fix/fix-kernels-c-20261220) | `a01c9b77c` | **Accepted CPU/static:** B075, B076, B077, B080, B081, B083–B086, B088–B090. B087 safe immediate-barrier rollback accepted; deferred-wait optimisation blocked/GPU-required |
| [`fix/sm121-fi-20261220`](https://github.com/hughmadden/flashinfer/tree/fix/sm121-fi-20261220) | `3565e73e5` | **Accepted CPU/static:** SM121-FI-01..05. Neon notes: FI-01/02/03/04 pass with GPU gates; FI-05 conditional (experimental 18 vs 96 MiB default-on requires CuTeDSL compile + silicon A/B or explicit opt-in) |
| [`fix/sm120-fi-20261220`](https://github.com/hughmadden/flashinfer/tree/fix/sm120-fi-20261220) | `8ffe7ae75` | **Accepted CPU/static:** SM120-BFIX-01..07 |
| [`sm120-ds41-1220`](https://github.com/hughmadden/flashinfer/tree/sm120-ds41-1220) / [`sm121-ds41-1220`](https://github.com/hughmadden/flashinfer/tree/sm121-ds41-1220) | `4715a9e1b` / `320a7dbce` | Portability layers |

A machine-readable status table is in [extension_matrix.tsv](extension_matrix.tsv).

---

## SM89 missing-fix extension

66 entries covered across kernels, recipes/EXL3, scheduler, API-a/b/c, stack, Selene-A/B and inference-extra. **59 accepted CPU/static; 7 open/blocked.**

| Wave | Accepted | Open / blocked |
|---|---|---|
| Kernels & kernel contracts | B071, B073, B075, B076, B077, B080, B081, B083–B086, B088–B090 | **B072** GPU_REQUIRED; **B074** blocked/GPU_REQUIRED; **B087** deferred-wait optimisation blocked/GPU (safe rollback accepted) |
| Recipes / EXL3 | B062, B063, B066, B067 (CPU/static; K2.5 execution blocked), B069 | **B055** private-profile patch prepared, unapplied — owner/config decision; B070 guard-only gap; B064 wiring caveat |
| Scheduler | B002, B003, B005, B006 (test-fixed), B007–B010 | **B004** High: per-stratum freshness/confirmation ordering; six rounds incl. fresh redesign; K3r6 recommends recording as open blocker; sustained starvation in B006 remains unresolved |
| API-a / stack | B031–B035, B011–B013 | None blocking; low non-blocking notes (chunk-scan cost, fixture fidelity) |
| API-b | B036–B042 | B039 WebSocket configuration inheritance unsupported; live continuation unproved |
| API-c | B043, B047, B048, B049 | **B044/B045** blocked on upstream `deepseek-recipe` DSML parser ownership and pin; requires upstream fix + approved pin bump. Landing branch ignores the 11 blocked tests. |
| Selene-A | B016–B023 (B017 accepted with sizing findings; B021 High resolved with performance residual; B023 accepted) | Hardware gates: HugeTLB allocation/SIGBUS, TP8 cancellation under delayed transport, NVMe stalls/late DMA, concurrent reset/admission, numerical fidelity, multi-rank graph replay |
| Selene-B | B025, B028, B029 | Oversized streaming fallback disclosed |
| Inference-extra | B064 (pass-with-fixes), B065 | B064 production embedding argument wiring lacks direct regression |

### Notable closed blockers
- **B021** (cascade predecessor cancellation): High blocker closed in round 6 after a deferred full-capacity publication, delayed acknowledgement, renewed retirement and spill-enabled admission regression.
- **B035** (DSML reasoning boundary/stop parity): closed in round 5 after segmented `<`+DSML control-token parity, bounded opener classification, partition-invariance tests and partial explicit-close parity.
- **B067** (EXL3 local header inspection): fail-closed probes/markers/unreadable shards, marker-inferred codebook bitrate recompute and complete indexed fixture; published K2.5 half-bit execution remains explicitly blocked.

---

## SM120 / SM121 portability and Blackwell fixes

**Portability:** 19 reviewed SM89 fixes were ported to both architectures (inference, recipes, flashinfer). Portability checks improved recipes from 6 to 20 passing tests and SM120/SM121 flashinfer suites accordingly; B060/B082/B091 were not ported (architecture conflicts) and withdrawn B061 was excluded.

### SM120
- **SM120-BFIX-01..07** accepted: W4A16 duplicate keyword binding; TRT-LLM MoE Lamport inbox/returns; QSA 4-warp policy; QSA top-k alignment; mHC fallback MXFP8; PDL release guards; persistent-layer offsets.
- **SM120-IR-01/02/05/06/07** accepted at CPU/static: sentinel validation, TrellisMX scales, shutdown race, export fixture/cache isolation, VMM behaviour.
- **SM120-IR-03/IR-04 open blockers** after six rounds including a fresh redesign: combined local + partially-shared alias reconciliation and rank-first propagation across uneven tails; GemmaCall branch selection versus enclosing property constraints and bounded single-pass guarantees.
- **Validation:** 211 combined BFIX/QSA tests on the SM120 host; final sync 70 BFIX tests and 36/40 accepted IR Python tests (the four failures are environmental — the container lacks the compiled `flare_heliopause` extension; the same tests pass 40/40 on the SM89 dev container). Full GPU parity/replay gates remain open. SM120 hardware use was paused at the operator's request while another workload occupied the host; further hardware revalidation is deferred.

### SM121
- **SM121-FI-01..05:** 48-SM persistent MoE residency/guard restoration; process-scoped active-SM budget with Green Context/target-device propagation; W4A16 strict dependencies; compiled QSA ABI validation before draft scratch mutation; shared DSA K-pool 18 MiB threshold for 24 MiB L2 (experimental).
- **SM121-IR-01..06:** codec/worker SM budget with recipe green-context clamp; link-local LLDP route symmetry; deferred Engram row cache; worker device-bytes override; allocator snapshot; integrated TP3 preparation/admission.
- **Neon final conditions:** FI-01/02/03/04 pass with open GPU gates; **FI-05 conditional** (default-on experimental 18 vs 96 MiB requires CuTeDSL compile + silicon A/B or explicit opt-in); **IR-01 conditional** (must ship in lockstep with SM121-FI-02; live Green Context/export unverified); IR-02 minor LLDP-hint ordering note; IR-03–06 provisional because their round-1 patches were outside the Neon packet (covered by Astra review).
- **Validation:** final host run 32 FI + 45 IR inference (+2 skipped, 1 deselected) + 28 recipes tests passed. Hardware gates: live cross-device Green Context, 48/46-SM persistent-kernel parity and graph replay, compiled QSA, DSA 18 vs 96 MiB A/B, RoCE fabric, TP3 export/serve.

---

## Review and evidence posture

- **Astra 6.3 high** reviewed every remediation round read-only; findings, counterexamples and final dispositions are summarized in the branch notes above.
- **Gemini 4 Neon X-high** performed final independent reviews on the SM120 portability wave, kernel fixes, API-c wave, SM121 FI and SM121 IR. Neon's conditions and provisional scopes are preserved above.
- Review coverage includes fail-before/pass-after tests, assertion-integrity audits and explicit hardware-qualification gates. No unresolved review blocker is presented as closed.
- **Nothing was pushed upstream** to NVIDIA or local-inference-lab repositories. GitHub Actions is disabled on the three code forks and the report fork.

---

## What remains open

1. **B004** — scheduler freshness/confirmation ordering across KV strata (open High blocker; K3r6 recommends recording open).
2. **SM120-IR-03/IR-04** — alias reconciliation and GemmaCall bounded-resolution invariants (open after six rounds; L2ar6 disposition says record open).
3. **B044/B045** — upstream `deepseek-recipe` DSML parser fix + approved dependency pin bump.
4. **GPU-gated:** B072, B074, B087 deferred-wait; SM120 full GPU parity/replay; SM121 hardware gates above; FI-05 default-on A/B.
5. **Owner/design follow-ups:** B055 private-profile default decision; B006 sustained-arrival starvation; B064 production embedding wiring regression; B013 low fixture-fidelity note.
6. **SM120 hardware revalidation** when the SM120 host is next free.

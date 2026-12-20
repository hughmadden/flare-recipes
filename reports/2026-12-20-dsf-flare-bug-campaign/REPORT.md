# DSF Flare Bug Campaign — 2026-12-20

**A test-first bug hunt across Flare/HyperFlare inference, recipes and FlashInfer for DeepSeek-V4.1-Flash on SM89, with 22 independently reviewed fork-local fixes.**

- **Public artifacts:** 22 issues + 22 open fork-local PRs in the `hughmadden/*` forks, 22 fix branches, 3 campaign integration test branches, and the companion [test matrix](test_matrix.tsv).
- **Extension artifacts:** fork-local branches for the remaining SM89 fixes and SM120/SM121 portability/fixes, plus [EXTENSION.md](EXTENSION.md) and [extension_matrix.tsv](extension_matrix.tsv).
- **Status:** original SM89 campaign complete; **follow-on extension delivered 2026-12-20** — 59 of 66 remaining SM89 entries accepted CPU/static, SM120/SM121 portability and Blackwell fixes reviewed, and fork-local branches published (see [EXTENSION.md](EXTENSION.md) and [extension_matrix.tsv](extension_matrix.tsv)). Nothing submitted upstream; no production endpoints modified.
- **Attribution:** every finding below is tied to the upstream Flare/fork PR, commit or community source that motivated it; upstream code and weights remain subject to their own licenses.

---

## At a glance

| Metric | Result |
|---|---|
| Raw survey leads | **240** from 20 independent DSF survey agents |
| Deduplicated catalogue | **91** entries (`DSF-B001`…`DSF-B091`) with tests `T001`…`T091` |
| Campaign test cases executed | **133** (Python + Rust CPU/static + 4 live API probes for T050) |
| Baseline tests failing | **85** entries — 84 treated as confirmed defects; **B061 disputed** and its fix withdrawn after review |
| Guards / non-reproductions | **3** PASS (T046, T050, T070) |
| Tests not built | **3** (T018, T023, T064 — worker timeouts) |
| Reviewed fixes | **22** — 8 inference, 9 recipes, 5 flashinfer; 24 local commits |
| Extension (2026-12-20) | **59/66** remaining SM89 entries accepted CPU/static; SM120 7 BFIX + 5 IR accepted (IR-03/04 open); SM121 5 FI + 6 IR accepted CPU/static (hardware gates open) — see [EXTENSION.md](EXTENSION.md) |
| Upstream submissions | **0** — all issues/PRs live in our public forks pending maintainer approval |

### Findings by area

| Area | Entries | Reproduced | Guard / no repro | Test not built |
|---|---:|---:|---:|---:|
| Scheduler (Helios) | 10 | 10 | 0 | 0 |
| Stack (CoreStorage / HugeTLB / replay) | 5 | 5 | 0 | 0 |
| Selene (cache / offload / lifecycle) | 14 | 12 | 0 | 2 |
| API / protocol / DSML / thinking | 21 | 19 | 2 | 0 |
| Recipes / runtime wiring | 20 | 18 | 1 | 1 |
| Kernels & kernels contracts (SM89) | 21 | 21 | 0 | 0 |
| **Total** | **91** | **85** | **3** | **3** |

The strongest clusters were SM89 kernel contract/guard bugs (21/21 reproduced), API protocol and decoding-edge bugs (19/21), recipes/runtime integration bugs (18/20), Selene lifecycle/accounting bugs (12/14, with 2 test gaps), and scheduler policy bugs (10/10).

---

## What the campaign did

1. **Survey.** Twenty independent DSF agents audited upstream Flare/fork issues and PRs (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, `local-inference-lab/flashinfer`), our own forks, and community engines/projects (TensorFold, MiaAI-Lab, Pico, vLLM, SGLang, lmdeploy, and others). Raw leads were deduplicated into 91 entries, with lower-priority leads kept on a watchlist.
2. **Test first.** Each entry got a campaign test that runs on the SM89 baseline and fails if the bug is present. 88/91 tests were built and run: 85 failed on baseline, 3 passed as guards/non-reproductions, and 3 were not built within the worker window.
3. **Fix.** Each confirmed defect was fixed on its own branch in the relevant fork, keeping unrelated code out and adding focused regression tests. Common runtime/Selene/scheduler fixes and architecture-specific kernel/recipe fixes are separated.
4. **Independent review.** Every fix was reviewed read-only by two independent reviewers (Astra 6.3 high and Gemini 4 Neon XHigh). Every P0/P1 finding was adjudicated, revised and re-reviewed where needed. **B053** took nine review rounds; the final qualification gate is substantially stronger than the original backport.
5. **Publish.** All 22 fixes were committed locally, pushed to the public forks, and published as issues and PRs with bug details, tests, review verdicts and limitations.

No upstream repository was modified, no upstream issue/PR was opened, and no production endpoint was restarted or reconfigured.

---

## 22 reviewed fixes

Each row links to the public issue, PR and fix branch. Baseline tests failed on the unpatched branch; the evidence column summarizes fix-branch and campaign test results. Review verdicts are the final read-only verdicts for that entry; qualifications and follow-ups are on the issue/PR.

| Entry | Finding | Repo | Public links | Evidence | Astra / Neon |
|---|---|---|---|---|---|
| DSF-B001 | Pipelined errored request can be resurrected and pollutes speculative forecasts | inference | [#1](https://github.com/hughmadden/hyperflare-inference/issues/1) · [#2](https://github.com/hughmadden/hyperflare-inference/pull/2) · [`pr/dsf-b001-errored-drain`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b001-errored-drain) `913391b7` | T001: 1 passed; baseline failed | PASS / PASS |
| DSF-B014 | Non-VMM CoreStorage host regions abut, coalescing zero ranges across cuMemHostRegister mappings | inference | [#3](https://github.com/hughmadden/hyperflare-inference/issues/3) · [#4](https://github.com/hughmadden/hyperflare-inference/pull/4) · [`pr/dsf-b014-guardpage`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b014-guardpage) `b768ee9b` | 24 passed + 1 skipped; SM89 non-VMM CUDA guard passed | PASS-WITH-FIXES / PASS |
| DSF-B015 | All-zero preferred cluster attribute 11 sent to libcuda on replay (R580 rejection) | inference | [#5](https://github.com/hughmadden/hyperflare-inference/issues/5) · [#6](https://github.com/hughmadden/hyperflare-inference/pull/6) · [`pr/dsf-b015-attr11`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b015-attr11) `378197fe` | 398 passed, 24 ignored; T015 replay | PASS / PASS |
| DSF-B019 | MemoryStore outbound_in_flight omits async-compressing records so drains report early | inference | [#7](https://github.com/hughmadden/hyperflare-inference/issues/7) · [#8](https://github.com/hughmadden/hyperflare-inference/pull/8) · [`pr/dsf-b019-outbound-inflight`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b019-outbound-inflight) `4f42266d` | 782 passed, 2 ignored; T019 | PASS / PASS |
| DSF-B024 | selene-manager row-only matches filtered from non-root buckets; pin deadline uses ClaimState not ExportState | inference | [#9](https://github.com/hughmadden/hyperflare-inference/issues/9) · [#10](https://github.com/hughmadden/hyperflare-inference/pull/10) · [`pr/dsf-b024-selene-manager`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b024-selene-manager) `cff847c9` | 264 lib + integration; T024a/b | PASS / PASS |
| DSF-B026 | Oversized prepared input evicts a valid disk record before being rejected at the 4096-record cap | inference | [#11](https://github.com/hughmadden/hyperflare-inference/issues/11) · [#12](https://github.com/hughmadden/hyperflare-inference/pull/12) · [`pr/dsf-b026-oversized-input`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b026-oversized-input) `d36e1fae` | 782 passed, 2 ignored; T026 | PASS / PASS |
| DSF-B027 | Pooled Selene store double-counts inbound_in_flight on local fallback; announcement hints not trimmed on shrink | inference | [#13](https://github.com/hughmadden/hyperflare-inference/issues/13) · [#14](https://github.com/hughmadden/hyperflare-inference/pull/14) · [`pr/dsf-b027-pool-inbound-announce`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b027-pool-inbound-announce) `f889585a` | 784 passed, 2 ignored; T027 | PASS-WITH-FIXES / PASS |
| DSF-B030 | EXIF orientation as LONG or out-of-range value rejects valid JPEG vision requests | inference | [#15](https://github.com/hughmadden/hyperflare-inference/issues/15) · [#16](https://github.com/hughmadden/hyperflare-inference/pull/16) · [`pr/dsf-b030-exif`](https://github.com/hughmadden/hyperflare-inference/tree/pr/dsf-b030-exif) `fd1197db` | 55 passed, 1 ignored; T030 | PASS-WITH-FIXES / PASS |
| DSF-B051 | Greedy (temperature <= 0) speculative draft proposals still add Gumbel noise and emit non-one-hot Q | recipes | [#1](https://github.com/hughmadden/hyperflare-recipes/issues/1) · [#2](https://github.com/hughmadden/hyperflare-recipes/pull/2) · [`pr/dsf-b051-greedy-sampling`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b051-greedy-sampling) `531dc6e0` | 35 SM89 greedy GPU; T051 3 passed; baseline 2 failed | PASS / PASS |
| DSF-B052 | mHC Sinkhorn join custom op omits dependency from mutates_args, allowing Inductor DCE to drop the join | recipes | [#3](https://github.com/hughmadden/hyperflare-recipes/issues/3) · [#4](https://github.com/hughmadden/hyperflare-recipes/pull/4) · [`pr/dsf-b052-mhc-sinkhorn-join`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b052-mhc-sinkhorn-join) `28263d14` | T052 1 passed; baseline failed | PASS-WITH-FIXES / PASS |
| DSF-B053 | host_cache_isolation repeats reuse one nonce, never verify a host restore hit, and gate only the last repeat | recipes | [#5](https://github.com/hughmadden/hyperflare-recipes/issues/5) · [#6](https://github.com/hughmadden/hyperflare-recipes/pull/6) · [`pr/dsf-b053-host-cache-isolation`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b053-host-cache-isolation) `f93f1902` | 19 upstream + T053 4 passed; baseline 4 failed | PASS / PASS |
| DSF-B054 | metric_delta drops Prometheus counters that first appear during the measured window | recipes | [#7](https://github.com/hughmadden/hyperflare-recipes/issues/7) · [#8](https://github.com/hughmadden/hyperflare-recipes/pull/8) · [`pr/dsf-b054-metric-delta`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b054-metric-delta) `9578e6b3` | 49 reference + T054 3 passed; baseline 3 failed | PASS / PASS |
| DSF-B056 | DeepSeek-1214 1-bit CSF scale-compressed device budget stale by 5.04 GB | recipes | [#9](https://github.com/hughmadden/hyperflare-recipes/issues/9) · [#10](https://github.com/hughmadden/hyperflare-recipes/pull/10) · [`pr/dsf-b056-csf-budget`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b056-csf-budget) `30cda6b3` | T056 1 passed; baseline failed | PASS / PASS |
| DSF-B057 | Engram compressed token map keys unreachable tokenizer IDs as a phantom empty token | flashinfer | [#1](https://github.com/hughmadden/flashinfer/issues/1) · [#2](https://github.com/hughmadden/flashinfer/pull/2) · [`pr/dsf-b057-engram-token-map`](https://github.com/hughmadden/flashinfer/tree/pr/dsf-b057-engram-token-map) `7157aa745` | T057 2 passed; baseline failed | PASS / PASS |
| DSF-B058 | Empty vocabulary-parallel draft allocation when active_steps == 0 leaves drafts/valid uninitialized | recipes | [#11](https://github.com/hughmadden/hyperflare-recipes/issues/11) · [#12](https://github.com/hughmadden/hyperflare-recipes/pull/12) · [`pr/dsf-b058-empty-draft`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b058-empty-draft) `56c8059a` | 20 + T058 3 passed; baseline failed | PASS / PASS |
| DSF-B059 | record_routed_expert_tensors crashes with AttributeError on TrellisMX/EXL3 routed experts | recipes | [#13](https://github.com/hughmadden/hyperflare-recipes/issues/13) · [#14](https://github.com/hughmadden/hyperflare-recipes/pull/14) · [`pr/dsf-b059-routed-expert-device`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b059-routed-expert-device) `eaa8de8d` | T059 1 passed; baseline failed | PASS / PASS |
| DSF-B060 | FLARE_SM89_P2P_KV_GATHER=1 silently reinterprets legacy sync opt-in as overlap mode | recipes | [#15](https://github.com/hughmadden/hyperflare-recipes/issues/15) · [#16](https://github.com/hughmadden/hyperflare-recipes/pull/16) · [`pr/dsf-b060-p2p-gather-legacy`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b060-p2p-gather-legacy) `fb395a18` | T060 1 passed + P2P mode test; baseline failed | PASS / PASS |
| DSF-B068 | QuantizedProjection omits expected_m, bypassing b12x blockscaled M-regime tile selection | recipes | [#17](https://github.com/hughmadden/hyperflare-recipes/issues/17) · [#18](https://github.com/hughmadden/hyperflare-recipes/pull/18) · [`pr/dsf-b068-expected-m`](https://github.com/hughmadden/hyperflare-recipes/tree/pr/dsf-b068-expected-m) `443580c1` | 23 + T068 4 passed; 4 SM89 CUDA; baseline 3 failed | PASS / PASS-WITH-FIXES |
| DSF-B078 | SourceDependencies resolves lazy exports through sys.modules, diverging cold/warm compile closures | flashinfer | [#3](https://github.com/hughmadden/flashinfer/issues/3) · [#4](https://github.com/hughmadden/flashinfer/pull/4) · [`pr/dsf-b078-source-deps`](https://github.com/hughmadden/flashinfer/tree/pr/dsf-b078-source-deps) `67f80f7e9` | 22 + T078 passed; baseline failed | PASS-WITH-FIXES / PASS |
| DSF-B079 | MXFP8 row quantizers leave padded M-tail/K-tail scale_mma bytes uninitialized and lack MTAIL_127 capability | flashinfer | [#5](https://github.com/hughmadden/flashinfer/issues/5) · [#6](https://github.com/hughmadden/flashinfer/pull/6) · [`pr/dsf-b079-mxfp8-tails`](https://github.com/hughmadden/flashinfer/tree/pr/dsf-b079-mxfp8-tails) `a0b961131` | 27 passed / 7 Blackwell-only skipped; T079 6 GPU; baseline failed | PASS / PASS |
| DSF-B082 | Sm89ReadOnlyFnPartial hardcodes two k-tiles/CTA; B12X_MHC_SPLIT_W11B env parsing fails open on typos | flashinfer | [#7](https://github.com/hughmadden/flashinfer/issues/7) · [#8](https://github.com/hughmadden/flashinfer/pull/8) · [`pr/dsf-b082-mhc-env-failopen`](https://github.com/hughmadden/flashinfer/tree/pr/dsf-b082-mhc-env-failopen) `45efe3c2f` | T082 1 passed; baseline failed | PASS / PASS |
| DSF-B091 | W4A8 SM89 module docstring claims decode/verify threshold default 96; code/default is 256 | flashinfer | [#9](https://github.com/hughmadden/flashinfer/issues/9) · [#10](https://github.com/hughmadden/flashinfer/pull/10) · [`pr/dsf-b091-w4a8-doc`](https://github.com/hughmadden/flashinfer/tree/pr/dsf-b091-w4a8-doc) `594ffb637` | T091 1 passed; baseline failed | PASS / PASS |

**Review notes.** B014, B027, B030, B052 and B078 were approved **with fixes/qualifications**: their scope or follow-up caveats are recorded on the linked issues (for example, B014 must not promote newly exported cores until B012 lands, and B030 applies only to EXIF-enabled profiles). B068's Neon P1 (a mocked `query_from_call` signature) was resolved by verifying the real fork signature and adding a non-mocked assertion; no separate re-review packet was run. B053's final review round was PASS/PASS after nine hardening rounds.

---

## Independent review and integrity disclosure

- **Astra 6.3 high** ran through `codex exec` in read-only sandbox mode, pinned to `gpt-6.3-astra` at high reasoning effort.
- **Gemini 4 Neon XHigh** ran on the same `google/gemini-4-neon` model at `xhigh` reasoning. The default route was quota-limited, so the reviews used an alternate provider; returned model metadata was verified, and those reviews had no tool access (combined packets were inlined).
- **Attestation limitation:** Astra's early self-reports matched the pinned model/effort, but later harness self-reports omitted the exact variant and effort. The pinned command was never changed and no fallback route was used. This is recorded as a residual review-attestation limitation rather than claimed as perfect attestation.
- Reviews were source/read-only and did not execute tests or GPU workloads. Test evidence was produced and logged separately; transcripts, verdicts and adjudications are retained in the private campaign ledger.
- All reported test counts are from the recorded runs. We do not claim unrun hardware gates (see below).

---

## B061: a withdrawn fix

B061 looked like a clean SM89 shape-contract fix, but two independent reviewers blocked it. The test premise conflated the SM103 logical depth-budget catalogue with the SM89 physical catalogue; the proposed clamp also broke valid TP configurations and cap-disabled behavior. The fix was withdrawn, not committed, and the test remains an investigation item. It is counted among the 85 baseline failures but is **not** counted among the 84 confirmed defects.

---

## Limitations and what remains unproven

- **SM89 only.** All campaign tests and GPU runs target the SM89 stack (8× RTX 4090 D; focused runs used local SM89 hardware). Fixes are based on `sm89-ds41-1214`.
- **GPU gates still open:** B015/B030 SM89 end-to-end replay; B052 Inductor capture/replay on SM89; the full B068 CUDA file (needs the native qualification Cargo feature); a live host-cache qualification run for B053; and the remaining GPU-gated FlashInfer poison tests. Focused SM89 runs did pass for B014 (non-VMM host guard), B051 (35 greedy tests + T051), B068 (4 targeted `expected_m` CUDA tests), and B079 (27 passed/7 Blackwell-only skipped + T079 6).
- **B014 × B012 interaction:** B014 is independently sound, but adding a guard page can shift a non-VMM allocation across a 512 MiB registration boundary and expose the unresolved B012 replay defect. Do not promote newly exported cores until B012 is fixed.
- **Test gaps:** T018, T023 and T064 were not built; B055 is a private/public profile-sync decision and was not patched in the public tree; the remaining 62 confirmed defects have tests and fix plans but no reviewed patch yet.
- **Fixes are fork-local.** Nothing here has been submitted upstream; upstream maintainers may prefer different scopes or follow-ups.

---

## Next: SM120 and SM121

**Delivered 2026-12-20:** this follow-on was executed. See [EXTENSION.md](EXTENSION.md) for the SM120/SM121 portability matrix, Blackwell fixes, remaining SM89 fixes, branch heads, review dispositions and open blockers. The original scoping notes are retained below as history.

The same infrastructure is ready to expand to Blackwell, but this is a follow-on campaign, not a rerun:

- **Existing material:** 47 of the 240 raw survey leads already touch SM120/SM121/Blackwell/TMA/NVFP4; 28 are in the catalogue and 19 are on the watchlist.
- **Branches have diverged:** the SM89 target is 27 commits ahead of the common L0 base; the SM120 Tier-2 layer is 21 commits ahead and the SM121 layer is 9 commits ahead (both from 15 Dec, versus 19 Dec for SM89). The 22 SM89 PRs will not cherry-pick cleanly; common scheduler/Selene/API fixes should land in L0, while SM120/SM121 kernel and recipe work belongs in their architecture layers.
- **Hardware preflight:** in the 09:15 AEDT check, the SM120 4× RTX PRO 6000 GPUs were idle and had no active booking (the legacy standing production record is marked `released`), but the host note still designates it as a production service and DC-host policy requires explicit owner approval plus a registered booking before use. SM121 DGX Spark nodes are shared and booked. SM120 remains the recommended first target because it is closer to the discrete-GPU SM89 model and its GPUs are currently unreserved.
- **Proposed sequence:** (0) converge/pin SM120 and SM121 branches and check hardware windows; (1) run a portability matrix of the 91 entries and 22 fixes across both architectures; (2) run a targeted Blackwell survey (SM120 lossless stack/NVFP4/MXFP8, SM121 UMA/HugeTLB/RoCE/persistent kernels); (3) test, fix and review with the same gates.

---

## Full 91-entry catalogue

| Test | Entry | Area | Finding | Baseline outcome | Fix |
|---|---|---|---|---|---|
| T001 | DSF-B001 | scheduler | Pipelined errored request can be resurrected and pollutes speculative forecasts | Reproduced | [issue #1](https://github.com/hughmadden/hyperflare-inference/issues/1) · [PR #2](https://github.com/hughmadden/hyperflare-inference/pull/2) |
| T002 | DSF-B002 | scheduler | Post-TTL partial-prefill sample extrapolates to full-chunk cost and locks out smaller prefill graphs | Reproduced | — |
| T003 | DSF-B003 | scheduler | Speculative acceptance UCB conditionals are non-monotone and wakeup probes do not rank by value rate | Reproduced | — |
| T004 | DSF-B004 | scheduler | Cold-start single-sample speculative cost spike and contradicted narrow siblings lock out faster shapes | Reproduced | — |
| T005 | DSF-B005 | scheduler | Narrow speculative rounds skip GPU-confidence forecast updates beyond lane.tokens-1 | Reproduced | — |
| T006 | DSF-B006 | scheduler | Retracted requests requeued at back / long-prefill starvation under shorter arrivals | Reproduced | — |
| T007 | DSF-B007 | scheduler | GPU prefix-hit accounting counts one-token matches and double-counts rescinded requeues | Reproduced | — |
| T008 | DSF-B008 | scheduler | Request-level prefix-cache hit ratio saturates at 100% while prefill tokens keep growing | Reproduced | — |
| T009 | DSF-B009 | scheduler | No cache_salt prefix-cache namespace isolation across tenants/benchmark arms | Reproduced | — |
| T010 | DSF-B010 | scheduler | No admission wait for a shared in-flight prefix checkpoint (redundant cold prefill) | Reproduced | — |
| T011 | DSF-B011 | stack | CUDA vprintf in DSF cores rejected by fail-closed stack sizing | Reproduced | — |
| T012 | DSF-B012 | stack | MappedHost allocations split across 512 MiB registration chunks and Node::Copy hardcodes device memory type | Reproduced | — |
| T013 | DSF-B013 | stack | Declared integer/byte weights are pointer-scanned during export and >44-bit retained allocations are not rejected | Reproduced | — |
| T014 | DSF-B014 | stack | Non-VMM CoreStorage host regions abut, coalescing zero ranges across cuMemHostRegister mappings | Reproduced | [issue #3](https://github.com/hughmadden/hyperflare-inference/issues/3) · [PR #4](https://github.com/hughmadden/hyperflare-inference/pull/4) |
| T015 | DSF-B015 | stack | All-zero preferred cluster attribute 11 sent to libcuda on replay (R580 rejection) | Reproduced | [issue #5](https://github.com/hughmadden/hyperflare-inference/issues/5) · [PR #6](https://github.com/hughmadden/hyperflare-inference/pull/6) |
| T016 | DSF-B016 | selene | Shutdown copyout flush deadline bypassed while store progress events keep arriving | Reproduced | — |
| T017 | DSF-B017 | selene | Selene 2 MiB HugeTLB slab fit check undercounts TP8 non-split demand and ignores per-node free pages | Reproduced | — |
| T018 | DSF-B018 | selene | HugeTLB overcommit skips free-page precheck and can SIGBUS; unmap tracking lost on munmap error | Test not built | — |
| T019 | DSF-B019 | selene | MemoryStore outbound_in_flight omits async-compressing records so drains report early | Reproduced | [issue #7](https://github.com/hughmadden/hyperflare-inference/issues/7) · [PR #8](https://github.com/hughmadden/hyperflare-inference/pull/8) |
| T020 | DSF-B020 | selene | CompositeStore child published during in-flight parent copy misses delta chaining and duplicates ancestor pages | Reproduced | — |
| T021 | DSF-B021 | selene | Selene warm-L1 retirement pins ancestor chains and livelocks on Retry(Slabs) under cascade saturation | Reproduced | — |
| T022 | DSF-B022 | selene | Outbound host-cache transfer pins VRAM pages; reset_prefix_cache leaves pins; VRAM-fitting prompts spill | Reproduced | — |
| T023 | DSF-B023 | selene | Selene NVMe prefix restore has no per-I/O deadline (hung device stalls instead of MISS) | Test not built | — |
| T024 | DSF-B024 | selene | selene-manager row-only matches filtered from non-root buckets; pin deadline uses ClaimState not ExportState | Reproduced | [issue #9](https://github.com/hughmadden/hyperflare-inference/issues/9) · [PR #10](https://github.com/hughmadden/hyperflare-inference/pull/10) |
| T025 | DSF-B025 | selene | Selene disk ENOSPC streamed captures: no shared 50 ms backoff, retry storm evicts committed records | Reproduced | — |
| T026 | DSF-B026 | selene | Oversized prepared input evicts a valid disk record before being rejected at the 4096-record cap | Reproduced | [issue #11](https://github.com/hughmadden/hyperflare-inference/issues/11) · [PR #12](https://github.com/hughmadden/hyperflare-inference/pull/12) |
| T027 | DSF-B027 | selene | Pooled Selene store double-counts inbound_in_flight on local fallback; announcement hints not trimmed on shrink | Reproduced | [issue #13](https://github.com/hughmadden/hyperflare-inference/issues/13) · [PR #14](https://github.com/hughmadden/hyperflare-inference/pull/14) |
| T028 | DSF-B028 | selene | Sharded Selene recovery agrees on unreadable packed checkpoints and unlinks them locally | Reproduced | — |
| T029 | DSF-B029 | selene | DRAM-only prefix parent is skipped when linking delta children, forcing full-chain root copy-outs | Reproduced | — |
| T030 | DSF-B030 | api | EXIF orientation as LONG or out-of-range value rejects valid JPEG vision requests | Reproduced | [issue #15](https://github.com/hughmadden/hyperflare-inference/issues/15) · [PR #16](https://github.com/hughmadden/hyperflare-inference/pull/16) |
| T031 | DSF-B031 | api | Custom Lark tool grammars stall streaming Responses until max_output_tokens on DSML closing delimiters | Reproduced | — |
| T032 | DSF-B032 | api | tool_choice=none drops offered tools from rendered prompt, losing prefix cache | Reproduced | — |
| T033 | DSF-B033 | api | tool_choice=none leaks raw DSML tool markup into message content | Reproduced | — |
| T034 | DSF-B034 | api | DeepSeek thinking mode required/named tool_choice not grammar-enforced; off-topic forced call returns HTTP 500 | Reproduced | — |
| T035 | DSF-B035 | api | Client stop strings match inside reasoning and truncate thinking responses (incl. Anthropic stop_sequences) | Reproduced | — |
| T036 | DSF-B036 | api | Anthropic context_management rejects clear_thinking_20250929 / keep:none with non-retryable 400 | Reproduced | — |
| T037 | DSF-B037 | api | Anthropic /v1/messages omitting thinking defaults to thinking ON instead of disabled | Reproduced | — |
| T038 | DSF-B038 | api | Anthropic thinking.budget_tokens >= max_tokens silently disables hard budget cut | Reproduced | — |
| T039 | DSF-B039 | api | Responses API rejects Codex configuration_update input items with HTTP 400 | Reproduced | — |
| T040 | DSF-B040 | api | Chat thinking shorthands (thinking:false / disabled / reasoning.enabled:false) silently ignored | Reproduced | — |
| T041 | DSF-B041 | api | DeepSeek V4.1 natural EOS with unclosed reasoning returns empty completed answer | Reproduced | — |
| T042 | DSF-B042 | api | DSML/custom tool call truncated by max_tokens/stop yields empty turn or lost generated input | Reproduced | — |
| T043 | DSF-B043 | api | Replayed DeepSeek V4.1 tool arguments lose visual-grounding token IDs | Reproduced | — |
| T044 | DSF-B044 | api | DSML parser core defects: unspaced function_calls, missing string attr, JSON-style opener, delimiter-in-JSON, literal closing tag, nested closers | Reproduced | — |
| T045 | DSF-B045 | api | DSML orphan/prose/wrapper handling: headless markup leaks to content, prose opener swallows answer, wrapper recovery | Reproduced | — |
| T046 | DSF-B046 | api | Developer/mid-conversation system message rendering and reserved-token injection (regression guards) | Guard / no repro | — |
| T047 | DSF-B047 | api | Strict tools Pydantic Decimal look-ahead regex rejected by llguidance 1.9.1 | Reproduced | — |
| T048 | DSF-B048 | api | Anthropic Messages rejects empty mcp_servers/container arrays | Reproduced | — |
| T049 | DSF-B049 | api | Responses streaming emits whitespace-only assistant message before tool calls | Reproduced | — |
| T050 | DSF-B050 | api | Multi-image DeepSeek-1214 solid-color answers flip without 1 px border (#1116) | Guard / no repro | — |
| T051 | DSF-B051 | recipes | Greedy (temperature <= 0) speculative draft proposals still add Gumbel noise and emit non-one-hot Q | Reproduced | [issue #1](https://github.com/hughmadden/hyperflare-recipes/issues/1) · [PR #2](https://github.com/hughmadden/hyperflare-recipes/pull/2) |
| T052 | DSF-B052 | recipes | mHC Sinkhorn join custom op omits dependency from mutates_args, allowing Inductor DCE to drop the join | Reproduced | [issue #3](https://github.com/hughmadden/hyperflare-recipes/issues/3) · [PR #4](https://github.com/hughmadden/hyperflare-recipes/pull/4) |
| T053 | DSF-B053 | recipes | host_cache_isolation repeats reuse one nonce, never verify a host restore hit, and gate only the last repeat | Reproduced | [issue #5](https://github.com/hughmadden/hyperflare-recipes/issues/5) · [PR #6](https://github.com/hughmadden/hyperflare-recipes/pull/6) |
| T054 | DSF-B054 | recipes | metric_delta drops Prometheus counters that first appear during the measured window | Reproduced | [issue #7](https://github.com/hughmadden/hyperflare-recipes/issues/7) · [PR #8](https://github.com/hughmadden/hyperflare-recipes/pull/8) |
| T055 | DSF-B055 | recipes | Private DSF sm89-tp8 profile and bench telemetry still emit W2C-era config (chunk 4096, BF16 draft head, 256 GiB RAM, disk off) | Reproduced | — |
| T056 | DSF-B056 | recipes | DeepSeek-1214 1-bit CSF scale-compressed device budget stale by 5.04 GB | Reproduced | [issue #9](https://github.com/hughmadden/hyperflare-recipes/issues/9) · [PR #10](https://github.com/hughmadden/hyperflare-recipes/pull/10) |
| T057 | DSF-B057 | recipes | Engram compressed token map keys unreachable tokenizer IDs as a phantom empty token | Reproduced | [issue #1](https://github.com/hughmadden/flashinfer/issues/1) · [PR #2](https://github.com/hughmadden/flashinfer/pull/2) |
| T058 | DSF-B058 | recipes | Empty vocabulary-parallel draft allocation when active_steps == 0 leaves drafts/valid uninitialized | Reproduced | [issue #11](https://github.com/hughmadden/hyperflare-recipes/issues/11) · [PR #12](https://github.com/hughmadden/hyperflare-recipes/pull/12) |
| T059 | DSF-B059 | recipes | record_routed_expert_tensors crashes with AttributeError on TrellisMX/EXL3 routed experts | Reproduced | [issue #13](https://github.com/hughmadden/hyperflare-recipes/issues/13) · [PR #14](https://github.com/hughmadden/hyperflare-recipes/pull/14) |
| T060 | DSF-B060 | recipes | FLARE_SM89_P2P_KV_GATHER=1 silently reinterprets legacy sync opt-in as overlap mode | Reproduced | [issue #15](https://github.com/hughmadden/hyperflare-recipes/issues/15) · [PR #16](https://github.com/hughmadden/hyperflare-recipes/pull/16) |
| T061 | DSF-B061 | recipes | SM89 packed proposal depth floor can exceed logical width; width-2 packed shapes untested | Disputed — fix withdrawn | withdrawn (premise invalid) |
| T062 | DSF-B062 | recipes | SM89 verify-extend threshold (96) disagrees with wide-extend verify rule (128/192) | Reproduced | — |
| T063 | DSF-B063 | recipes | Shared MXFP8 target+draft head absent from tuning/core identity and reference qualification binding | Reproduced | — |
| T064 | DSF-B064 | recipes | Host KV extension sizing subtracts already-resident Engram tables twice | Test not built | — |
| T065 | DSF-B065 | recipes | AOT unbacked_sources regex misses indexed *_handles lists causing GuardManager mismatch | Reproduced | — |
| T066 | DSF-B066 | recipes | DSpark production confidence head drops checkpoint bias and per-step temperature | Reproduced | — |
| T067 | DSF-B067 | recipes | Published 2.5 bpw mcg EXL3 DSF-1214 packs refused with BadMarker; mixed MTP routed/shared widths untested | Reproduced | — |
| T068 | DSF-B068 | recipes | QuantizedProjection omits expected_m, bypassing b12x blockscaled M-regime tile selection | Reproduced | [issue #17](https://github.com/hughmadden/hyperflare-recipes/issues/17) · [PR #18](https://github.com/hughmadden/hyperflare-recipes/pull/18) |
| T069 | DSF-B069 | recipes | MXFP8 prompt-logprobs scoring retains standalone QuantizedProjection scratch; shared-head path untested | Reproduced | — |
| T070 | DSF-B070 | recipes | Unpriced host-sync MTP allowed into shared rounds; snapshot/resume state edge | Guard / no repro | — |
| T071 | DSF-B071 | kernels | SM89 PCIe DMA i8/e4m3 codecs: subnormal-scale NaN, missing Inf clamp, min-scale floor wipes small blocks, max-scale clip | Reproduced | — |
| T072 | DSF-B072 | kernels | SM89 W4A8 MoE decodes UE8M0 byte 0 as 0.0 instead of 2^-127; FC1 zero block writes byte 0 | Reproduced | — |
| T073 | DSF-B073 | kernels | SM89 DSA MXFP4 quantizer drops NaN lanes / cannot emit 0xFF or byte 0; dense UE8M0 0xFF differs | Reproduced | — |
| T074 | DSF-B074 | kernels | DSA/MXFP4 indexer top-k cutoff ties have no stable winner across CTA arrivals | Reproduced | — |
| T075 | DSF-B075 | kernels | SM89 compressed-MLA decode split count changes non-monotonically with batch rows | Reproduced | — |
| T076 | DSF-B076 | kernels | SM89 MoE router switches Triton to native CuTe at 1024 rows with different sqrtsoftplus math | Reproduced | — |
| T077 | DSF-B077 | kernels | Spin-barrier DSA/Stream-K/MoE kernels launch without require_min_compute_sms or capture-floor recording | Reproduced | — |
| T078 | DSF-B078 | kernels | SourceDependencies resolves lazy exports through sys.modules, diverging cold/warm compile closures | Reproduced | [issue #3](https://github.com/hughmadden/flashinfer/issues/3) · [PR #4](https://github.com/hughmadden/flashinfer/pull/4) |
| T079 | DSF-B079 | kernels | MXFP8 row quantizers leave padded M-tail/K-tail scale_mma bytes uninitialized and lack MTAIL_127 capability | Reproduced | [issue #5](https://github.com/hughmadden/flashinfer/issues/5) · [PR #6](https://github.com/hughmadden/flashinfer/pull/6) |
| T080 | DSF-B080 | kernels | SM89 fork keeps split-lagged mHC capped at 256 tokens; upstream lifts to 4096 with active-SM hardening | Reproduced | — |
| T081 | DSF-B081 | kernels | SM89 DSA FP16-MMA default ON is not FP32-exact; 0-ULP parity only proven with F16=0 | Reproduced | — |
| T082 | DSF-B082 | kernels | Sm89ReadOnlyFnPartial hardcodes two k-tiles/CTA; B12X_MHC_SPLIT_W11B env parsing fails open on typos | Reproduced | [issue #7](https://github.com/hughmadden/flashinfer/issues/7) · [PR #8](https://github.com/hughmadden/flashinfer/pull/8) |
| T083 | DSF-B083 | kernels | SM89 MXFP8 A16 dequant lowering lacks minimum-row gate and expands full weight at M=1 | Reproduced | — |
| T084 | DSF-B084 | kernels | SM89 DSV4.1 sparse MLA IO accepts positive out-of-range KV indices without upper bound | Reproduced | — |
| T085 | DSF-B085 | kernels | DSA indexer .cs K-pool streaming threshold hardcoded to 96 MiB for SM120's 128 MiB L2 (AD102 has 72 MiB) | Reproduced | — |
| T086 | DSF-B086 | kernels | PCIe DCP A2A residency gate checks static _MAX_BLOCKS (64), not actual launched grid | Reproduced | — |
| T087 | DSF-B087 | kernels | Open upstream PCIe DMA PR defers trailing done-flag wait; fork fused_wait RS hang remains default-off | Reproduced | — |
| T088 | DSF-B088 | kernels | prefill_mg idle-IO-warp empty-mbarrier waits (SWA32/GLM/DSV4.1 pipes) unfixed | Reproduced | — |
| T089 | DSF-B089 | kernels | PCIe DMA add3 defaults non-streaming, DMA_COPY_MAX_GRID=64, prepared states never reinstall launchers | Reproduced | — |
| T090 | DSF-B090 | kernels | Interleaved KV-slab / storage_offset views not validated across compressed MLA, FP8 DSA indexer and cache layout | Reproduced | — |
| T091 | DSF-B091 | kernels | W4A8 SM89 module docstring claims decode/verify threshold default 96; code/default is 256 | Reproduced | [issue #9](https://github.com/hughmadden/flashinfer/issues/9) · [PR #10](https://github.com/hughmadden/flashinfer/pull/10) |

---

## Inspect and reproduce

- **Fix branches:** `pr/dsf-*` in [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference), [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes), and [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer), open as issues and PRs labelled `dsf-bug-campaign` / `potential-pr`.
- **Campaign tests:** branch `campaign/dsf-bugfix-20261219` in each fork; the [test matrix](test_matrix.tsv) lists each entry, baseline outcome, fix commit, issue and PR.
- **Scope:** SM89 baseline `sm89-ds41-1214`; each fix branch is based on it. The test branch and fix branches are local-only in the public forks and have not been merged or submitted upstream.

*Generated from the completed DSF Flare bug campaign, 2026-12-20 (Australia/Sydney).*

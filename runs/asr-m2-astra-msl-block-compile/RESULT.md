---
slug: asr-m2-astra-msl-block-compile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in full-state, numerical or semantic checks; comparative performance unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 1654.3027330096575
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-block-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The complete explicit-state decoder block executes with unchanged TG256 MSL and preserves full hidden/KV state across advancing positions and capacity growth; the capability-only contract forbids performance admission and source integration.
direction_evidence: RESULT.md,runs/asr-m2-astra-msl-block-compile/evidence/block-after.json,runs/asr-m2-astra-msl-block-compile/evidence/execution-production.json,runs/asr-m2-astra-msl-block-compile/evidence/execution-lifted.json,runs/asr-m2-astra-msl-block-compile/evidence/final-commands.json
direction_reopen_trigger: A separately registered gain task with qualified A/A, ten-quartet paired-log positive confidence and 3percent per-case guardrails, followed by fresh independent confirmation.
summary: Correct explicit-state decoder-block capability with complete state, graph, primitive and model evidence; STOP archive-only default-off without performance admission.
---

Completed the bounded trial on candidate **fa1b6cca64d4d1cd578a7dbe91b4708eab370d8c**, from immutable dispatch base **ddc2f47903777c0898971b9ce48b2e0bce3855f1**. The configured correctness capability anchor is satisfied. The mandatory disposition is **STOP / archive_only / default OFF**. Only the three allowed runtime files are committed; `RESULT.md` and `runs/**` remain uncommitted for supervisor collection. `Engine` defaults to stock `public`; explicit `candidate` selects this prototype. No source integration or target delivery is claimed.

Evidence paths below are relative to `runs/asr-m2-astra-msl-block-compile/` unless an absolute or archived source is named.

**1. Memory → source and mechanism boundaries.** Read the compiled contract first, TASK, philosophy/architecture, campaign `REPLAN-THREE-MSL-TRIALS.md`, recipe index, `EXPERIENCE.md`, the prior consumer RESULT and its manager audit. Memory supplied failed-calibration and handoff cautions; current evidence establishes this run's outcome. `evidence/consulted-evidence.json` records the exact consulted files and hashes. Applied the archived three-file c279dac patch to the specified dispatch base, then verified each runtime file against that exact Git object before capture. The entire `msl_residual_rms.py` remains byte-identical to ceffcb74; no TG32, geometry or precision change was made.

Used the installed Metal KernelWiki skill, README and workflow, retrieving `msl-programming`, `msl-optimization`, `mlx-custom-rms`, `mlx-execution`, `mlx-kv-cache`, and `mlx-cache-mask-alignment` with registered source metadata. `evidence/wiki-*.txt` retains actual content, source IDs, URLs, versions and unpublished `artifact_ref` limitations; `wiki-applicability.json` records applicability. The versioned [MLX compilation guide](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/usage/compile.rst) was checked. Installed MLX 0.31.2 signatures in `installed-api.log` confirm array-valued RoPE offsets, `slice_update`, and Boolean SDPA masks. No dependency was installed or modified. M4 local results, newer documentation and MSL4.1-only features are not M2 performance evidence.

Recipe `compile-fusion-of-parity-mandated-seams` is **NOT_APPLICABLE** to its original performance rule: this task does not establish the recipe's parity-mandated elementwise seam or dispatch-bound GPU share. Its explicit-state M4 transfer, capacity specialization and negative wider-scope results informed the implementation. That structural transfer works here, but does not transfer M4 gains. No new recipe is needed: this trial adds bounded evidence for an existing mechanism, without a new validated performance rule.

**2. Evidence → real complete block before refinement.** The fixed target is Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g, 17179869184-byte unified memory, macOS15.7.3, MLX0.31.2/torch2.12.1/transformers4.57.6/qwen-asr0.0.6. The six real clips retain supplied language hints, empty context, greedy generation, max256, EOS151643/151645, fresh request KV and frozen official trajectories. The specified venv/snapshot and only leased `CUDA_VISIBLE_DEVICES=0` were used. `environment.json` and corpus validation bind these identities.

Every device process ran under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; the trusted semantic collector acquired its own lock without nesting. One Engine was live at a time. No running experiment, package or system state was changed.

Before new block code, `capture-block.py` replayed the exact prior prototype and captured **252 real layer states**: all28 layers at each of six first-decode positions (73,90,74,214,161,132) and qwen-en offsets255,256,257. Actual native growth at offset256 occurred in all28 layers, from capacity256 to512. Each capture saves input hidden, complete input K/V and complete output hidden/K/V externally; offsets, capacities, audio/prompt bindings, URI, size, hash, producer and reproduction are recorded. Diagnostic calls used independent cache clones and never advanced production request state.

For each capture the prior complete block ran three warmups and five measured calls. Median construction cost ranged **0.029166–0.321334ms**, and synchronized complete-block cost **1.585458–3.154792ms**. The medians across all252 capture medians were **0.0426245ms construction** and **1.7527085ms completion**. These observed host envelopes motivate the construction hypothesis; they are not GPU-busy attribution or additive recoverable E2E share. All2016 baseline calls remain in `evidence/block-before.json`.

**3. Hypothesis.** One immutable-weight compiled callable per layer can cover the complete single-token block while passing full KV arrays and a moving tensor offset explicitly. That may remove repeated Python graph construction without freezing the first position. Full-capacity attention must mask exactly the live prefix including the current token; its cost and state equivalence must be measured. `evidence/decision.json` fixed the real-state set and A–B–B–A draw before implementation.

**4. Try → one implementation and full-state checks.** The compiled body includes input norm, Q/K/V projections, Q/K norm, array-offset RoPE, dynamic slice updates, masked native SDPA, output projection, unchanged authored TG256 residual/postnorm, existing MLP and final residual. It returns hidden plus complete updated K/V. Immutable loaded norm/attention/MLP weights are bound once after strict load and evaluation. Shape specialization is enabled; no per-position lambda, Python-cache capture, frozen integer offset, silent eager fallback or full-step implementation exists.

The host validates supported prefilled single-token state, grows capacity by the native256-token increment, constructs the tensor offset, publishes returned K/V and increments the request offset. These operations remain in ordinary request timing. Multi-token prefill keeps native cache flow and the prior compiled post-attention consumer. Separate prefill/decode arithmetic is confined to this required trial boundary and the public rollback; no new selection authority was introduced.

All252 prechecks compared complete hidden and K/V arrays against the exact prior prototype at identical captured inputs. Every hidden and KV element was **exact**, with maximum absolute error0, finite outputs and matching shapes/dtypes. Offsets and capacities matched. A poisoned-unused-slot check on every capture wrote finite37/-29 sentinels into unwritten K/V slots: hidden remained exact and complete resulting K/V matched native live-prefix behavior. This covers prefix visibility, current-slot replacement and untouched suffix storage, including the actual capacity transition. Full-trajectory fresh-request/reset checks below extend that state evidence.

Only after all states passed, the fixed local draw ran three warmups/path, then **A B B A, five fresh calls/slot**, on each of all252 captures: **1512 warmups + 5040 timed calls**. A is the prior compiled-postconsumer/eager-attention block; B is the new complete block. Every hidden and full-KV comparison was exact. Clone preparation/evaluation is outside each isolated interval. Timing includes the entire layer call, host growth/position preparation, returned hidden/KV evaluation and synchronization; construction is separately recorded at Python return. One extra untimed reference call per capture is explicit in the diagnostic script. No sample was redrawn, trimmed or added to improve the outcome.

The table reports medians of the28 layer medians for each fixed state, in milliseconds. It is a compact projection of every raw sample in `block-after.json`, not the registered E2E metric.

| Real state | Input offset | Build A | Build B | Completion A | Completion B |
|---|---:|---:|---:|---:|---:|
| qwen-zh | 73 | 0.049156 | 0.029583 | 1.697844 | 1.679489 |
| funasr-zh | 90 | 0.058115 | 0.033677 | 1.761927 | 1.733271 |
| wenet-aishell-zh | 74 | 0.057167 | 0.033240 | 1.794760 | 1.786083 |
| qwen-en | 214 | 0.047979 | 0.028990 | 1.710719 | 1.693875 |
| qwen-en | 255 | 0.053125 | 0.032156 | 1.710041 | 1.721156 |
| qwen-en | 256 | 0.069708 | 0.041010 | 1.775979 | 1.748760 |
| qwen-en | 257 | 0.067218 | 0.038823 | 1.847896 | 1.800760 |
| whisper-jfk-en | 161 | 0.060823 | 0.034459 | 1.788896 | 1.720761 |
| wenet-librispeech-en | 132 | 0.055406 | 0.032365 | 1.795333 | 1.730969 |

B completed faster in170/252 capture medians; the other82 remain retained. All-capture median construction was **0.0570105→0.03312475ms**, while median completion was **1.7634585→1.73138525ms**. These isolated observations do not admit a gain. The first B call returned after0.998375ms and completed after482.431416ms, including deferred compilation; the first layer0 capacity512 call was0.443000/2.852750ms. Every first call and warmup is retained. Local diagnostic peak was4698463496bytes. First-call envelopes do not isolate compiler-only device time.

No source compiler, kernel, numerical or state failure occurred, and no source repair or second candidate was tried. CPU smoke passed before reuse, after reuse, after implementation and on the final commit. Guard passed against `.task-base`. An initial guard help probe was unsupported by that CLI, and a subsequent invocation without `--worktree` used an unrelated merge-base; `guard-wrong-baseline.log` retains that invocation failure. The canonical invocation with this worktree selected immutable ddc2f479 and passed. No judge/oracle was edited to address it.

**Actual compiled execution, state publication and MSL evaluation.** `execution-proof.py` ran two separate complete six-trajectory diagnostic passes on exact commit fa1b6cca64d4d1cd578a7dbe91b4708eab370d8c; neither substituted eager production or disabled compilation. Each pass evaluated **3780 actual production layer outputs**:168 prefill consumer calls and3612 full decoder-block calls. Independent clones evaluated the exact prior-prototype block at the same input/state. All3780 complete hidden arrays and7560 complete K/V arrays per pass were byte-exact, maximum error0, with matching offsets/capacities. Every fresh request began with28 empty caches. Returned K/V publication was checked at all layers and positions73…257, including growth.

Each Engine had28 stable full-block callables, each with exactly two traces (capacity256/512), plus28 prefill consumers, each with six prefill shapes. That is **224 traces and3556 reuse calls per pass**; Python trace counts are not GPU dispatch counts. Prefill T values remain73,90,74,214,161,132. Actual runtime graphs showed both authored `CustomKernel` output dependency paths reaching the returned hidden result, which was then evaluated, synchronized, checked finite and hashed. There are224 representative graphs per pass,448 total, with per-call checks retained.

The separate lifted pass used installed `mx.compile(outputs=...)` to expose actual MSL residual/normalized arrays and the actual decode mask. It evaluated **7560 MSL result arrays** and checked all3612 masks against the exact complete live-prefix Boolean vector. This intentionally extends intermediate lifetime. All production-only and lifted hidden/KV shapes, dtypes and hashes match; lifting is execution evidence, not ordinary timing. Both passes scored134/135 and peaked at4698463496bytes. Export, per-layer synchronization, clone comparison and hashing make these durations diagnostic only. Physical dispatch counts, traffic, register/spill and occupancy remain unknown; the graph is not claimed to be one GPU kernel.

After commit, unchanged TG256 primitive checks covered18 original real captures plus zero, finite, cancellation, mixed magnitude and step-two views: **23/23 PASS**, sums exact, normalized maximum0BF16 ULP (within the fixed<=1 rule), both outputs evaluated, finite and shape/dtype correct. `primitive-final.log` retains generated MSL/signature/template/grid/threadgroup. `external-objects.json` manifests311 hash-verified external tensor objects (36 reused originals,252 complete block captures,23 final primitive outputs), totaling699847646bytes; no tensor/device binaries enter Git.

**5. Judge → exact-commit quality and terminal disposition.**

| Requirement | Outcome and evidence |
|---|---|
| Registered gate | **GATE PASS134/135**, zh27/27, en107/108; `gate.log` |
| Numerical before→after | Prior qualified prototype134/135→candidate134/135; same qwen-en step0 mismatch; not a paired latency comparison |
| Corrupt control | **CONTROL PASS**, corrupted predictions0/135 rejected; `control.log` |
| Primitive quality |23/23 PASS, exact sums, normalized max0ULP; `primitive-final.json` |
| Complete state and visibility |252 captured screens,6552 fixed-draw calls,3780 full-trajectory layer comparisons/pass,3612 actual masks; block/execution JSON |
| Frozen original transcripts |All six complete outputs identical; named review and **SEMANTIC REVIEW ACCEPTED**; `semantic/`, `semantic-check.log` |
| Registered benchmark |Five repetitions, all30 samples and unchanged six-case warmup/scorer; `benchmark.json` |
| Scope, provenance and handoff |Source guard/smoke logs, `completion-audit.json`, canonical `handoff.log` |

The **candidate-only**, unaccepted complete-request metric is **1654.302733009657ms**, with measured peak MLX memory **4307249840bytes**. All five repetition scores pass. The registered command and timing boundary are unchanged: audio decode/features through encoder, prefill, fixed-trajectory decoding and completion synchronization; asset validation, model loading and original warmup are excluded. A fresh benchmark Engine performs its own six-case warmup. Host state preparation and synchronization remain inside the trusted interval; no runtime work was manually pre-staged. `final-commands.json` records exact argv, commit, timestamps and exit status. No E2E baseline is fabricated, and no cross-task latency ratio is derived.

| Case | Complete-request candidate median, ms |
|---|---:|
| qwen-zh | 783.452334 |
| funasr-zh | 1061.916959 |
| wenet-aishell-zh | 842.343625 |
| qwen-en | 3706.585084 |
| whisper-jfk-en | 2503.670541 |
| wenet-librispeech-en | 3151.710667 |

Trusted-main `orchestrate/semantic_compare.py` collected runtime `qwen3-asr-mlx`, baseline ddc2f479/public and exact candidate fa1b6cca64d4d1cd578a7dbe91b4708eab370d8c/candidate against the fixed suite/snapshot and `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/campaigns/qwen3-asr-m2-astra-msl-3h-20261008/original-output`. Originals were never regenerated. Reviewer **Codex /root worker asr-m2-astra-msl-block-compile** read every complete transcript pair, token list, raw text and EOS. The Chinese near-stagnation qualifier, Damo Academy invitation and Guangzhou association phrase are preserved. The English interjections/negations/solo-career contrast, both JFK clauses and country/you roles, and sorrow/cotton/fantasy/hopes/dreams contrast are unchanged. Complete excerpts and case-specific reasoning are in `semantic/review.json`; original ASR truth was not independently rescored. No new omission, contradiction, unreadability or truncation was found.

The correctness capability implementation is correct for this task. **STOP/defaultOFF/archive_only remains mandatory**, with no calibrated performance or source admission. Seven failed A/A controls remain preserved. Reopening gain admission requires a separate qualified A/A arrangement, registered ten-quartet paired-log positive confidence and3percent per-case guardrails, then fresh independent confirmation. Full decode-step compilation remains a separate unresolved scope. This task does not close the campaign frontier, claim saturation, integrate source, publish a target or self-dispatch.

The source is committed once; RESULT/evidence are left for the supervisor. The final requirement audit and canonical worker handoff are retained as `evidence/completion-audit.json` and `evidence/handoff.log`. They do not substitute for the supervisor's later independent verification/archive decision.

TASK-DONE asr-m2-astra-msl-block-compile

---
slug: asr-m2-astra-msl-single-simd
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in registered numerical and semantic checks
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 1217.4458924376077
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: asr-m2-astra-msl-single-simd
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: TG32 executed and passed exact-candidate quality; its fixed primitive decode median exceeded archived TG256 in all 12 captures, and performance admission is unavailable.
direction_evidence: RESULT.md,runs/asr-m2-astra-msl-single-simd/evidence/diagnostic-after.json,runs/asr-m2-astra-msl-single-simd/evidence/execution-proof.json,runs/asr-m2-astra-msl-single-simd/evidence/final-commands.json
direction_reopen_trigger: A separately registered investigation with device evidence explaining retained-state cost; any gain trial requires qualified A/A, the prospective ten-quartet paired-log positive-confidence rule and 3percent per-case guardrails, then fresh independent confirmation.
summary: Correct default-off TG32 decode capability; all prescribed diagnostic samples retained, complete quality passed, archive-only STOP with no E2E gain admission.
---

Candidate commit: **995216b76af1b9d3186a323c3a2d4c84d2d9954a**. Dispatch base: **ddc2f47903777c0898971b9ce48b2e0bce3855f1**. Only the three contract-declared runtime files are committed. Public/default stock is preserved; explicit `variant=candidate` selects the experiment. RESULT and runs remain uncommitted. All evidence paths below are relative to `runs/asr-m2-astra-msl-single-simd/`.

The correctness capability anchor is met. This result remains **STOP / archive_only / default OFF**, as required by TASK. The TG32 decode primitive was slower than archived TG256 in this fixed local draw. The separate complete-request number is unaccepted candidate context, with no E2E before/after ratio. A correct implementation is not performance admission.

**1. Memory and reuse.** Read the task contract first, repository philosophy/architecture, `recipes/INDEX.md`, EXPERIENCE, the profiling skill, and installed Metal KernelWiki SKILL/README/workflow. Retrieved `msl-programming`, `msl-optimization` and `mlx-custom-rms` with complete registered sources, URLs, revision notes and external `artifact_ref` values retained in `evidence/wiki-*.txt`. `evidence/retrieval-notes.json` records used/rejected mechanisms and M2 applicability. Memory supplied the calibration and handoff cautions; all current conclusions below were checked against this task's live evidence.

Consulted `residual-add-norm-fusion` (retained as `evidence/consulted-recipe.md`): its warning held that local fusion or fewer source operations does not establish a product speedup. Prior M1/M4 results were not transferred as M2 measurements. Formal TASK recipe IDs are `none`. No recipe was added: this trial does not identify a validated general cause for the observed slowdown. Thread arrays do not prove register residency, and M5 profiler facilities do not establish M2 capability.

Reused the exact archived three-file patch from `runs/asr-m2-astra-msl-residual-rms/diff.patch`, source **ceffcb74fcde411a3ce0253f93d8b32f7ef5f7cb**, on this immutable dispatch base. Read the prior RESULT and trusted-main `manager-evidence/msl-rms-audit.json` (independent verification/archive events 105/106). The archive remains a verified capability baseline, not accepted runtime. `evidence/archived_tg256.py` equals the committed original module; `evidence/tg256-preservation.json` and the completion audit verify unchanged TG256 source body and kernel-factory AST. No campaign ref or old evidence was mutated. `evidence/candidate.diff` records the whole candidate; `evidence/refinement.diff` separates the new TG32 refinement from reused code.

**2. Evidence before refinement.** Fixed target: Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2 `applegpu_g14g`, 17,179,869,184 bytes memory, macOS 15.7.3 and MLX 0.31.2. Used only the specified venv and checkpoint, and dispatch-leased `CUDA_VISIBLE_DEVICES=0`. Device commands ran serially under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; trusted semantic collection acquired that lock itself without nesting. No installation, system change, unrelated process intervention or competing model Engine occurred.

The cited real consumer is the attention residual plus post-attention RMSNorm in TextDecoderLayer, BF16 D2048/epsilon1e-6; the residual remains live for the subsequent MLP addition. Original synchronized capture envelopes were decode 0.322917–0.961000 ms and prefill 0.694000–1.646916 ms. Those identify a consumer, not additive recoverable E2E time or GPU-busy share. The archived TG256 body has two threadgroup barriers and cross-SIMD shared storage. Physical traffic, register/spill behavior and GPU-duration attribution remain unknown.

Restored and verified 106 original evidence files, including 36 tensor objects, outside Git at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor-artifacts/asr-m2-astra-msl-single-simd/restored`. `evidence/restore_external.py`, `external-objects.json` and `restore.log` retain the producer, hashes, sizes and restoration command. Before the new refinement, `diagnostic.py before` verified every capture's original source/file hashes, source equality to dispatch, audio hash, prompt tokens, epsilon and tensor-file hashes. All 18 actual BF16 x/r/w/native-s/y captures were reused. LibriSpeech prefill is **T132**, confirmed from actual tensor shapes; the earlier T108 prose is a typo.

The exact pre-refinement protocol was three warmups/path, then **A B B A**, five fresh calls/slot/capture: **360 timed calls plus 108 warmups**. A is native dual-output residual/RMSNorm; B is exact archived TG256. Inputs were evaluated once before timing. Each timer starts before the callable, includes ordinary materialization/allocation, evaluates both complete outputs and synchronizes before ending. Quality checks and stride metadata probes are outside the timer. All samples, checks and metadata are in `evidence/diagnostic-before.json`; none were trimmed or redrawn. All output checks passed.

| Pre-refinement path | Decode capture-median range, ms | Prefill capture-median range, ms |
|---|---:|---:|
| A native dual output | 0.166521–0.276646 | 0.250292–0.383813 |
| B archived TG256 | 0.171688–0.321604 | 0.276230–0.392563 |

These synchronized host envelopes contain host/runtime costs and do not isolate barrier time. The observed cost and uncertainty were recorded before editing in `evidence/pre-edit-hypothesis.json`.

**3. Hypothesis.** For T1 only, one actual 32-lane SIMD with 64 retained BF16 sums/lane and stride32 column access can remove the archived cross-SIMD storage and both barriers. The longer live state and reduced parallelism may cost more than the removed work. No register-residency, no-spill or speed claim was assumed. Multirow prefill retains exact TG256/8-elements-per-thread behavior; no second geometry or mechanism was attempted.

The separate installed-runtime metadata proof evaluated all 32 lanes and reported `threads_per_simdgroup=32`, `threads_per_threadgroup.x=32`, one SIMD group, lanes 0–31 and group0 on Apple M2 (`evidence/simd-proof.json`). The first metadata-only compile failed because `thread_execution_width` and synonymous `threads_per_simdgroup` attributes cannot coexist in one signature. Its source and full exception remain in `simd-proof-v1.py/.log`; the bounded repair queried width once plus actual group size. This was not a candidate numerical failure and did not consume or repeat a diagnostic draw. The runtime rejects unsupported non-M2 single-row use explicitly.

**4. Try.** CPU smoke passed before edits (initial tool session 43871; receipt in `dispatch.json`), after restoring archived source (`smoke-restored.log`), and after TG32 (`smoke-after-tg32.log`). The source guard passed. The candidate preserves BF16 residual-add rounding, FP32 square/reduction, precise rsqrt, BF16 normalized cast before BF16 weight multiplication and both independent output lifetimes. D2048 exactly equals 32x64; every lane participates uniformly and writes all its columns. Shape, dtype, weight shape and epsilon failures remain explicit. `ensure_row_contiguous=True` preserves installed materialization behavior inside the ordinary path.

Launch selection is `grid=(32,1,1)`, `threadgroup=(32,1,1)` for T1, else the unchanged `grid=(256,T,1)`, `threadgroup=(256,1,1)`. Template is `T=bfloat16`, header empty. Full actual generated signatures and MSL are retained in `primitive-v1.log` and `primitive-final.log`; committed source contains both exact bodies. No compile options or new toolchain were required. The actual TG32 candidate compiled and passed on its first attempt; there was no candidate repair or subsequent tuning.

Primitive quality passed **28/28**: all 18 real captures plus zero, finite random, cancellation, mixed magnitude and step-two views at both T1 and T3. Residuals were bit-exact; normalized maximum difference was **0 BF16 ULP**, within the unchanged one-ULP per-element limit. Both outputs were evaluated. Actual input stride metadata confirms step-two X/R/W views, not just slice syntax. Six invalid-input cases were rejected. The same quality-only checks were repeated on exact committed source in `primitive-final.json`. All 56 exploratory/final tensor objects live outside Git with URIs, hashes, sizes, producer and replay commands in `candidate-external-objects.json`. The CPU completion audit independently checks each saved output pair and all object hashes.

After implementation, exactly three warmups/path then **A B C C B A**, five fresh calls/slot, ran on all 18 captures: **540 timed calls plus 162 warmups**. C is the shape-selecting candidate; B/C use identical implementation for T>1. All online quality checks passed; every sample remains in `diagnostic-after.json`. No alternate TG, repeat draw, trimming or optional stopping occurred.

| Post-refinement path | Decode capture-median range, ms | Prefill capture-median range, ms |
|---|---:|---:|
| A native dual output | 0.170334–0.201208 | 0.232542–0.308292 |
| B archived TG256 | 0.172792–0.211417 | 0.235438–0.317062 |
| C shape-selecting candidate | 0.222708–0.288958 | 0.237459–0.307854 |

C exceeded B in **12/12 decode capture medians**, with observed C/B 1.240262–1.449592. This draw provides no local timing support for the improvement hypothesis. Identical-implementation prefill control C/B ranged 0.970958–1.086894 (C slower in 2/6 captures), illustrating variation even without a different MSL body. These labels and ratios are descriptive diagnostic evidence, not a confidence interval, calibrated A/A result or admitted E2E comparison. Register spill or another cause cannot be assigned from these envelopes.

**5. Judge and handoff.** Source-only commit was made before final quality collection. The separate all-six-clip real-model proof wrapped actual kernel invocations, recorded their real grid/threadgroup/template/output arguments, and evaluated both returned outputs. It contains **3,612 TG32 decode calls + 168 TG256 prefill calls = 3,780 calls / 7,560 evaluated outputs**, with source, case/audio/phase, shapes/dtypes and logical BF16 hashes. Every clip had 28 prefill calls. These are actual evaluated authored-MSL results, not merely factory construction or intended branch labels. This diagnostic hook existed only in `execution-proof.py`; fresh gate/control/benchmark processes imported no hook.

| Required check on commit 995216b | Result |
|---|---|
| Source guard and smoke | PASS; oracle/judges untouched; only three declared runtime files committed |
| Exact-commit primitive quality | 28/28 PASS; maximum normalized difference 0 BF16 ULP |
| Actual-model MSL execution | 3,780 calls, both outputs evaluated; actual TG32/TG256 dispatch arguments recorded |
| Registered numerical gate | **GATE PASS: 134/135**, zh **27/27**, en **107/108** |
| Baseline→candidate numerical quality | **134/135 → 134/135**, unchanged language counts and qwen-en step0 mismatch |
| Registered corrupt-output control | **CONTROL PASS**, corrupted predictions **0/135**, rejected |
| Complete-request benchmark | Five repetitions, all 30 samples, original warmup/order/boundary; each repetition passes unchanged scoring |
| Frozen-original semantic comparison | Six complete identical transcript/token/EOS pairs; named review and trusted `--check-review` |

The unchanged registered benchmark reports **1217.4458924376077 ms**, equal-language geometric mean of per-case median fixed-trajectory request latency. Timing includes audio decode/features, encoder, prefill, frozen-official-trajectory decode and completion synchronization; it excludes asset validation, model loading and the original warmup. The result is candidate-only unaccepted context. `metric_before` is intentionally unset: TASK prohibits comparative E2E timing/gain admission here, including cross-day or previous-task comparison.

Per-case medians: qwen-zh 614.874917 ms; funasr-zh 826.163125 ms; wenet-aishell-zh 529.757625 ms; qwen-en 2851.620208 ms; whisper-jfk-en 1900.047541 ms; wenet-librispeech-en 2233.120000 ms. Peak MLX memory is 4,307,249,672 bytes. The untouched scorer, all predictions and 30 raw samples remain in `benchmark.json`. `final-commands.json` records exact argv, source commit, return codes and timestamps for every final device/semantic collection command.

Trusted-main semantic collection used `qwen3-asr-mlx`, baseline `ddc2f479.../public`, candidate `995216b.../candidate`, existing six-clip suite/checkpoint and the campaign's frozen `original-output`. Originals were reused, never regenerated. Reviewer **Codex /root worker asr-m2-astra-msl-single-simd** read all complete original/candidate outputs and recorded full excerpts and substantive reasons in `semantic/review.json`: near-stagnation qualifier preserved; Damo Academy invitation preserved; Guangzhou association phrase preserved; English interjections/negations/solo-music versus writing contrast preserved; JFK country/you roles preserved; sorrow/cotton/fantasy/hopes/dreams contrast preserved. All raw/decoded text, tokens and EOS finishes match, with no replacement characters or unexpected controls. This is introduced-regression review, not a new factual ASR gold standard. `evidence/semantic-check.log` contains **SEMANTIC REVIEW ACCEPTED**.

Seven prior failed calibration controls remain historical evidence. Qualified A/A, the registered ten-quartet paired-log confidence/positive-direction test with 3% per-case guardrails, and fresh independent confirmation are absent by design. No source integration, hardware-qualified delivery, scientific saturation or completion of untested graph scopes is claimed. The worker does not self-dispatch. Future reopening requires the separately registered evidence stated in front matter; this observed slowdown does not prove the direction impossible.

`evidence/completion-audit.py/.json` validates the current source/evidence binding, fixed diagnostic counts, saved primitive arrays, complete benchmark and archive boundary. `evidence/handoff.log` is the canonical worker handoff receipt. The deterministic supervisor owns subsequent independent verification and archival. The maintained runtime has one explicit candidate selection and two contract-required shape branches; the archived comparison copy exists only under runs, with no duplicate live configuration authority.

TASK-DONE asr-m2-astra-msl-single-simd

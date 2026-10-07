---
slug: asr-m2-astra-msl-residual-rms
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_after: 1247.3549383223976
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=NOT_APPLICABLE
direction_id: asr-m2-astra-msl-residual-rms
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Authored MSL executed with both outputs in the real six-clip ASR forward and passed fixed quality checks; this capability-only contract forbids performance admission and source integration.
direction_evidence: RESULT.md,runs/asr-m2-astra-msl-residual-rms/evidence/primitive-final.json,runs/asr-m2-astra-msl-residual-rms/evidence/execution-proof.json,runs/asr-m2-astra-msl-residual-rms/evidence/gate.log,runs/asr-m2-astra-msl-residual-rms/evidence/benchmark.json,runs/asr-m2-astra-msl-residual-rms/evidence/semantic-check.log
direction_reopen_trigger: A separately registered task with qualified A/A, prospective ten-quartet paired-log confidence and 3 percent per-case guardrails, followed by fresh independent confirmation.
summary: Correctness capability anchor satisfied on exact committed candidate; STOP archive-only default-off, with no accepted gain.
---

Candidate **ceffcb74fcde411a3ce0253f93d8b32f7ef5f7cb** implements and executes the authored MSL residual-plus-RMSNorm primitive. All required quality checks pass. The required disposition remains **STOP / archive_only / default_on:false**. The task explicitly requires this outcome even when capability is demonstrated. The metric above is unaccepted candidate timing context, not a comparative result. No performance regression or improvement is inferred. `regressions: none` refers to the registered correctness and semantic checks.

The source-only commit changes exactly the three permitted paths: `engine.py`, `mlx_model.py`, and new `msl_residual_rms.py` under `enginetailor/models/qwen3_asr/`. `Engine` still defaults to `public`; only explicit `variant=candidate` selects MSL, without an environment switch. No judge, reference, suite, original corpus, package, main branch, or target delivery is changed. `RESULT.md` and this task's `runs/**` remain uncommitted for supervisor archival.

All paths below are relative to `runs/asr-m2-astra-msl-residual-rms/` unless stated otherwise.

## 1. Memory

Consulted the prior ASR/M2 calibration and handoff guidance in `/Users/haiyan-infiniai/.codex/memories/MEMORY.md` and the required Metal KernelWiki skill, README, workflow and measurement page. Historical calibration failures are not new evidence of speed, nor a reason to alter this successor's explicitly authorized capability trial. No new A/A or paired timing was run.

Consulted recipe `residual-add-norm-fusion` before coding. Its direct FlashInfer/CUDA launch-bound precondition does not apply to this Apple M2 target, hence `NOT_APPLICABLE`. It supplied a conditional portability analogy and the warning that local fusion does not prove E2E gain; it did not supply an M2 speed result. The native installed MLX fast RMSNorm remains the comparison primitive. No new recipe is warranted by this single correctness capability result.

Preserved the actual query and all requested complete page/source-metadata outputs in `evidence/wiki-query.txt`, `wiki-msl-programming.txt`, `wiki-msl-optimization.txt`, and `wiki-mlx-custom-rms.txt`. Commands used the required installed launcher:

```sh
python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MSL residual RMSNorm' --limit 5
python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py get msl-programming --follow-sources
python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py get msl-optimization --follow-sources
python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py get mlx-custom-rms --follow-sources
```

Relevant source identities and applicability:

- `mlx-custom-metal-guide-0312`: [MLX v0.31.2 custom kernel guide](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/dev/custom_metal_kernels.rst), archived as `evidence/upstream-custom-guide.rst`. Used for generated signatures, grid semantics, output contract and automatic contiguous preparation. Installed signatures were checked separately; the tag is not a binary-source identity proof.
- `mlx-rms-metal-0312`: [MLX v0.31.2 RMSNorm implementation](https://github.com/ml-explore/mlx/blob/v0.31.2/mlx/backend/metal/kernels/rms_norm.metal), archived as `evidence/upstream-rms_norm.metal`. Confirms the source-level BF16 cast before weight multiplication and FP32 reduction/precise rsqrt pattern; not a measured M2 dispatch claim.
- `mlx-custom-metal-impl-0312` and `mlx-normalization-0312`: source links and version notes are preserved in the full wiki outputs. Generated addresses and the installed API, rather than assumptions about current documentation, govern this implementation.
- `apple-msl-spec-41`, `apple-msl-generic-pointers`, and the Apple threadgroup/profiling sources are documented context. No MSL 4.1-only interface, generic pointers, M3/M5 counter or newer toolchain feature is required or claimed on M2.
- `local-mlx-custom-rms-20261007`, artifact_ref `2026-10-07-mlx-custom-rms/derived/summary.json`, and `local-msl-usage-20261007`, artifact_ref `2026-10-07-msl-usage/derived/summary.json`, are unpublished M4 observations, not locally replayed raw evidence or M2 performance evidence. They informed explicit dtype, layout, synchronization and output-lifetime checks only.

## 2. Evidence

Fixed target: Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2 `applegpu_g14g`, 17179869184 bytes unified memory, MLX 0.31.2, macOS 15.7.3. The venv and snapshot are the exact task-supplied paths, recorded in `evidence/environment.json`. Every device job ran under `orchestrate.lock_run` with `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; semantic collection owned the same lock itself, without nesting. Only `CUDA_VISIBLE_DEVICES=0` was used. Model jobs were serial.

Dispatch began `2026-10-07T21:57:31Z` at immutable source `ddc2f47903777c0898971b9ce48b2e0bce3855f1`. The trusted bootstrap's gate was 134/135 (zh 27/27, en 107/108), corrupt control 0/135, and its separate stock timing context was 1157.486996097131 ms. These archived results are copied under `evidence/bootstrap/`; `baseline-binding.json` verifies Git source equality from the capture producer `67687ff...` to dispatch over runtime, suite and oracle scopes. No new stock timing or baseline answer generation was performed. No ratio or paired comparison is derived from these separate contexts.

The task's bottleneck evidence is the original TextDecoderLayer attention residual followed by post-attention RMSNorm: BF16 D2048, epsilon 1e-6, with residual still consumed by the MLP addition. The cited 18 native synchronized envelopes span decode 0.322917–0.961000 ms and prefill 0.694000–1.646916 ms. They identify the real consumer, not its additive E2E recoverable share, physical bytes or GPU duration.

The trusted `restore_external.py` restored and verified 106 files, including 36 tensor objects, outside Git at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor-artifacts/asr-m2-astra-msl-residual-rms/restored`. The producer manifest and restoration helper are retained as `evidence/external-objects.json` and `restore_external.py`; `restore.log` records success. Primitive checks additionally verified all 18 capture operand/output hashes, capture source file hashes against Git, capture-to-dispatch source equivalence, and each original audio and prompt binding. Tensors were never copied into Git or runs.

## 3. Hypothesis

A fixed one-row-per-threadgroup MSL primitive can compute BF16 residual sum once, retain each thread's rounded sums, and return both that sum and the BF16 normalized output without changing the real ASR consumer contract. This tests executable correctness capability. Avoiding a source-level reread is a proposed mechanism; register residency, spill, actual buffer traffic, fusion dispatch count and E2E gain remain unknown.

## 4. Try

One mechanism and one launch geometry were used: `grid=(256, rows, 1)`, `threadgroup=(256,1,1)`, eight retained BF16 elements per thread. Source header is empty; the template is `T=bfloat16`. The complete authored body lives in the committed module and `candidate.diff`; `primitive-final.log` preserves the installed call signature and full verbose generated MSL including buffer address spaces and template instantiation. No `compile_options`, package installation or toolchain change was used.

Arithmetic preserves FP32 input addition followed by BF16 residual rounding, FP32 squares and reduction, `precise::rsqrt`, BF16 normalized cast before the BF16 weight product, and independent complete BF16 outputs. SIMD partials are published through threadgroup barriers. D2048 exactly divides 256x8, so every column is written with no tail; other dimensions, dtype, epsilon or batch are explicitly rejected. Scalar addressing has no vector-alignment assumption. MLX's `ensure_row_contiguous=True` owns any needed input materialization; its cost remains in ordinary request timing. A step-two input-view case exercises this path. The later MLP consumes the returned residual, preserving both lifetimes.

CPU smoke passed before and after the source edits (`smoke-before.log`, `smoke-after-v1.log`). The first real saved-input compile/evaluation succeeded, followed by all 18 real captures and five cases: zero, finite random, exact cancellation, mixed magnitude and step-two views. Both outputs were evaluated. All 23 checks passed; residual was bit-exact and normalized output had **maximum 0 BF16 ULP difference** against native, within the fixed per-element one-ULP rule. No compile failure or numerical repair occurred and no alternate geometry was tried. The same checks were rerun after the exact source commit, with the committed source identity in `primitive-final.json`.

All exploratory and final primitive inputs/outputs remain outside Git with URI, byte size, SHA-256, producer and reproduction command in `candidate-external-objects.json` (46 objects). The early uncommitted-source run is distinguished from the final committed-source run. The file `primitive.py` is the reproducible evidence script; no tolerance was changed.

A separate diagnostic pass through the actual Engine and all six complete frozen trajectories evaluated both MSL outputs in **3,780 calls / 7,560 outputs**. Each clip had 28 prefill calls; total prefill calls were 168 and decode calls 3,612. `execution-proof.json` retains every evaluated call's shapes, dtypes, canonical BF16 input/output hashes, case/phase/step, audio hash, committed source and source file hashes. `execution-proof.py` is external instrumentation under runs, never imported by the gate or benchmark. It restores its hook and exits before those fresh processes run. This is stronger than factory creation or Python selection evidence; it is not a device-profiler record.

## 5. Judge

| Required check | Result on committed candidate |
|---|---|
| Source guard | PASS; only the three declared runtime paths changed |
| CPU smoke | PASS before and after source edits |
| Restored capture binding | PASS; source, audio, prompt and tensor hashes checked |
| Primitive comparison | 23/23 PASS; both outputs exact on these inputs |
| Actual real-model execution | 3,780 evaluated calls; both outputs, all six clips, prefill and decode |
| Registered numerical gate | GATE PASS, **134/135**; zh **27/27**, en **107/108** |
| Before→after numerical gate | **134/135 → 134/135**; identical per-case mismatches and language results |
| Registered corrupt control | CONTROL PASS; deliberately corrupted output **0/135**, rejected by scorer |
| Registered benchmark | All **30** samples retained; exactly five repeats, original warmup, scorer and summary |
| Frozen-original semantics | All six complete outputs identical; named review and **SEMANTIC REVIEW ACCEPTED** |

The single teacher-forced mismatch remains qwen-en step 0, as in bootstrap. Canonical gate/control logs, all command argv/return codes/timestamps, exact source bindings and the complete benchmark outputs are in `evidence/final-commands.json` and the named logs. The trusted gate is the numerical authority; primitive or diagnostic results do not replace it.

The candidate-only registered metric is **1247.3549383223976 ms**. It includes audio file decode/features, encoder, prefill, fixed-trajectory decode and final synchronization; it excludes asset validation, model loading and original warmup. Raw samples and predictions are in `evidence/benchmark.json`; all five repetitions passed its unchanged numerical score. Per-case request medians are 633.815958 ms (qwen-zh), 826.928375 ms (funasr-zh), 562.942708 ms (wenet-aishell-zh), 2897.871083 ms (qwen-en), 1893.848625 ms (whisper-jfk-en), and 2326.058958 ms (wenet-librispeech-en). Peak MLX memory was 4,307,249,672 bytes. These are unaccepted context, with no calibrated comparative or causal claim.

Semantic collection used trusted-main `orchestrate/semantic_compare.py`, runtime `qwen3-asr-mlx`, baseline `ddc2f479.../public`, candidate `ceffcb74.../candidate`, the fixed six-clip suite and the existing successor `original-output` reference. Originals were reused, never regenerated. Reviewer **Codex /root worker asr-m2-astra-msl-residual-rms** read all six complete pairs and recorded individual reasons in `semantic/review.json`:

- qwen-zh: the complete near-stagnation statement is unchanged.
- funasr-zh: invitation and Damo Academy attribution are unchanged.
- wenet-aishell-zh: the complete Guangzhou association phrase is unchanged.
- qwen-en: all interjections, negation, solo-career/writing contrast and original disfluencies are unchanged.
- whisper-jfk-en: both clauses, negation and country/you roles are unchanged.
- wenet-librispeech-en: sorrow, cotton loss, fantasy, hopes and dreams are unchanged.

All tokens, complete raw/decoded text and EOS stops match the originals, with no replacement characters or unexpected controls. Complete excerpts, assessments and reasons are saved for each pair. This assesses introduced regression, not independent ground-truth transcription accuracy. `semantic-check.log` contains the trusted accepted receipt validation. Existing tokenizer regex warnings were retained in logs; no package, tokenizer or reference semantics were altered.

Capability is demonstrated for this fixed trial. **Performance admission is missing by design**: seven prior failed calibration controls remain historical evidence, and neither qualified A/A, a registered ten-quartet paired-log confidence result with 3% per-case guardrails, nor fresh independent confirmation exists here. Source integration, launch/byte savings, scientific saturation and graph-floor completion are not claimed. This result does not justify marking the direction impossible. A future gain trial requires the separately registered reopen conditions in the front matter.

`evidence/completion-audit.json` verifies current source, allowed paths, clean source-only commit, bound primitive/execution/gate/benchmark/semantic evidence and all 46 external object hashes. Canonical worker handoff is recorded in `evidence/handoff.log`. The supervisor owns later independent verification and archival; this worker has not performed those manager actions. No unsupported recipe or extra runtime selection surface was added beyond the one bounded candidate.

TASK-DONE asr-m2-astra-msl-residual-rms

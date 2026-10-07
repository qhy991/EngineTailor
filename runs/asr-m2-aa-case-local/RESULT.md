---
slug: asr-m2-aa-case-local
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1418.860545836212
metric_after: 1395.902949312526
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: asr-m2-aa-case-local
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The fixed case-local same-source set is complete but fails the unchanged per-case neutrality band for qwen-en and whisper-jfk-en; zero source candidates, no calibrated source-search anchor or gain admission.
direction_evidence: RESULT.md,runs/asr-m2-aa-case-local/evidence/analysis.json,runs/asr-m2-aa-case-local/evidence/audit.json,runs/asr-m2-aa-case-local/evidence/lifecycle.json,runs/asr-m2-aa-case-local/semantic/receipt.json
direction_reopen_trigger: A manager-owned prospective apparatus decision supported by concrete new evidence and a separately registered bounded task; no unchanged redraw, threshold relaxation or self-dispatch.
calibration_status: FAIL
measurement_validity: complete fixed case-local control
summary: Forty logical arms and all 480 requests complete with one Engine and unchanged dispatch HEAD; two case bands fail while gate/control/six complete semantic reviews/smoke pass.
---

# Case-local A/A control — STOP, calibration FAIL

The single prospective set is complete. Aggregate B/A is **0.983819694902**,
with 90% ratio interval **[0.952322960576, 1.016358139145]**.
The interval includes 1 and aggregate absolute deviation is below 3%, but
qwen-en and whisper-jfk-en fail the required **[1/1.03, 1.03]** case band.
Case-local temporal pairing is insufficient under these observed conditions.
The failure cause remains unknown. All observations are retained without
trimming, normalization, extra quartets or a redraw. The five prior failed
controls remain immutable. This same-source measurement does not establish an
optimization gain, a calibrated source-search anchor or a hardware ceiling.
TASK requires STOP for a complete zero-source-candidate control.

## Fixed contract and source custody

Branch `task/asr-m2-aa-case-local`; dispatch/final HEAD
`67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`, tree `fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`. Tracked source and index are
unchanged. TASK forbids source/recipe commits, so there is no worker-owned
source to commit. Only the allowed untracked collector, evidence and RESULT were
authored. No oracle, scorer, benchmark, suite, original answer, checkpoint,
package, knowledge checkout, system setting or unrelated application was edited.

Target: Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16; Apple M2,
`applegpu_g14g`, one Metal GPU and 17179869184 bytes unified memory, macOS15.7.3.
Observed packages: MLX/MLX-Metal0.31.2, Torch2.12.1, Transformers4.57.6,
qwen-asr0.0.6, NumPy2.4.3. Python is the existing venv at
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`;
weights remain at
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`.
Only dispatch-owned `CUDA_VISIBLE_DEVICES=0` was retained; no CUDA/vendor probe
or alternative GPU selection ran.

Workload remains offline ASR batch1, six real clips (zh3/en3), supplied language
hint, empty context, greedy generation, max_new_tokens256, EOS151643/151645,
fresh request KV and frozen official teacher trajectories. The intake hash is
`65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0`;
selected ecosystem candidates are none. Numerical corpus hash is
`6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite hash is `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`.
Canonical checkpoint-file manifest hash is
`c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`.
Compiled contract hash is `1b8ec31e3d7f413a58eca627fd4705e07926b1e1b271d3c70198571ea2d7ebd9`;
collector hash is `97deb2dba09c488294114ead78029f970ee961eadd68ef0791ad27e26e21db58`. Full function/file/input/environment
identities are in `evidence/provenance.json` and `evidence/validation.json`.
Paths below are relative to `runs/asr-m2-aa-case-local/`.

## Five-step decision record

**Memory:** consulted recipes/INDEX.md, EXPERIENCE.md and the task's first-touch
recipe; prior archive-only guidance reinforces distinct timing, correctness and
handoff evidence. **Evidence:** read philosophy/architecture, the trusted-main
case-local protocol, prior observer RESULT, both owner Wiki/MSL requirements
and the repository profiling skill. Prior D/S blocks drifted from
1164.354625/1168.233105 to1700.093950/1709.772307ms with mixed effects.
Observer causality and recoverable source headroom are unknown. CUDA Qwen3
profilers are a different lane; TASK forbids extra stock/profiler measurements.
**Hypothesis:** four serial requests for the same case within a quartet might
reduce temporal mismatch while preserving dense observation and all timing
semantics. **Try:** one fixed ten-quartet set with zero source candidates.
**Judge:** two case bands fail, so this apparatus is not a valid calibration
anchor. No second unchanged set or source trial follows this STOP.

## Actual schedule, execution and observations

The original `contract.validate_corpus` ran once before model loading.
`balance-proof.json` proves the schedule before loading: ten quartets, evenABBA,
oddBAAB, forty logical arms at positions0..3. Every arm warms ORIGINAL canonical
S once; all four full warmups finish before ANY measured request in that quartet.
The measured case order is O_i=left_rotation(S,i mod6), shared by all four arms.
For each case, positions0,1,2,3 run consecutively. There is no reversed arm order.
A/B logical case slots match exactly; each label occupies every physical
position five times across ten quartets.

One candidate Engine (`6110100464`) and one model
(`4399583056`) remain identical across all 480 rows.
No reload, copy/pack, second Engine, cache clearing, overlapping request or
retained audio/features/answer/KV occurred between arms. The unchanged
`bench.measure_case` creates a fresh Session/KV for each request and retains the
original scalar predictions and synchronization. Audio decoding/features,
encoder, prefill and complete fixed-trajectory decode remain inside its timer;
immutable asset validation, loading and warmup retain their original exclusions.
No timing/scoring code was copied or patched. Each arm's primary is the original
`bench.summarize` on six measured rows; original `gate.score` was applied to both
its warmup and measured predictions.

`raw.jsonl` retains exactly240 warmup and240 measured rows with physical sequence,
logical arm, case slot/label, UTC/elapsed, predictions, phases and provenance
bindings. Forty `arm-*.json` files retain all row data, primary/phase summaries,
scores and four full snapshots: before warmup, after warmup, before its first
measured request, after its last. Dense vm_stat/sysctl remains before/after EVERY
row. Full snapshots retain the original order: vm_stat; sysctl vm.swapusage;
memory_pressure -Q; pmset -g batt; pmset -g therm; ps -axo
pid,ppid,%cpu,%mem,rss,etime,comm. All observation commands run outside the
protected request timer.

`chronology-audit.json` and the CPU-only `audit.json` verify exact actual/planned
chronology, serial requests, four completed warmups first, raw-to-arm equality,
all80 numerical scores, exact original summaries and estimator, observer placement
and unchanged function/source hashes. There are960 dense row snapshots,
160 full arm snapshots and2 full global snapshots. All2892 observer commands
plus1 hardware-report command returned0. `commands-observer.json` retains full
argv/stdout/stderr, order and timestamps. One-minute load min/median/max is
[4.6435546875, 8.45068359375, 21.3955078125]; swap-used MiB min/median/max is
[9437.06, 10500.44, 11161.56]. These are associations, not causes.
GPU temperature/frequency, physical-page attribution and non-cooperating GPU
activity remain unknown; no environment, thread, power or memory intervention ran.

The Engine closed once in finally at `2026-10-07T17:44:09.004990+00:00` before separate
quality jobs and lock release, with model=None and26 active MLX bytes.
`lifecycle.json` binds the one validation/load/close lifecycle;
`terminal.json` records a successful collection-process completion.

## Exact estimator and decision

Each quartet contributes mean(log two B primaries) minus mean(log two A primaries).
Across n10, df9, t=1.8331129326536335, mean log ratio is
-0.016312635608411695, sample SD 0.05613157954092604, SE 0.017750364001223488.
The 90% log interval is [-0.048851057418363965, 0.016225786201540575].
Front-matter before/after values are descriptive label geometric means,
A=1418.860545836ms and B=1395.902949313ms;
both labels execute identical source. They are not baseline/candidate speedup.

- `ninety_percent_two_sided_log_interval_contains_zero`: **PASS**.
- `absolute_geomean_ratio_deviation_le_0_03`: **PASS**.
- `every_case_median_ratio_in_band`: **FAIL**.
- `every_measured_arm_numerical_pass`: **PASS**.
- `every_warmup_arm_numerical_pass`: **PASS**.

Every case uses median20 B / median20 A. Exact band is
[0.970873786407767,1.03]; no per-case exception applies.

| Case | Median A ms | Median B ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 701.683437 | 690.360230 | 0.983862797854 | PASS |
| funasr-zh | 935.822396 | 930.166166 | 0.993955872897 | PASS |
| wenet-aishell-zh | 627.330292 | 635.449625 | 1.012942676381 | PASS |
| qwen-en | 3424.919312 | 3314.214708 | 0.967676726390 | FAIL |
| whisper-jfk-en | 2150.723563 | 2080.409979 | 0.967307010161 | FAIL |
| wenet-librispeech-en | 2674.481229 | 2687.430479 | 1.004841780299 | PASS |

All ten paired observations are retained:

| Quartet | Order | A primary ms | B primary ms | B/A |
|---|---|---:|---:|---:|
| 0 | ABBA | 1158.329476 | 1123.178198 | 0.969653472189 |
| 1 | BAAB | 1402.198400 | 1479.454136 | 1.055096151697 |
| 2 | ABBA | 1440.424693 | 1352.740288 | 0.939126005560 |
| 3 | BAAB | 1359.897194 | 1468.698282 | 1.080006847840 |
| 4 | ABBA | 1478.696830 | 1393.384126 | 0.942305480270 |
| 5 | BAAB | 1415.649538 | 1444.892742 | 1.020657092740 |
| 6 | ABBA | 1434.494850 | 1390.180386 | 0.969107965739 |
| 7 | BAAB | 1484.580762 | 1457.931642 | 0.982049396528 |
| 8 | ABBA | 1611.335913 | 1443.767721 | 0.896006666963 |
| 9 | BAAB | 1446.888657 | 1444.251913 | 0.998177645117 |

`analysis.json` retains all unrounded phases, criteria and arm/quartet values.
A favorable aggregate with failed case guardrails cannot qualify the apparatus.
This is a complete measured STOP, not an incomplete collection or source reject.

## Wiki applicability and recipe scope

Before collector authoring, actually executed installed wiki.py queries for
measurement, mlx execution and cache lifecycle (limit3), then get measurement,
mlx-execution and mlx-cache-lifecycle, each with --follow-sources.
`metal-kernelwiki/commands.json` and numbered text outputs preserve exact commands
and full outputs. Saved reads include SKILL.md, linked README, workflow,
measurement and both trusted-main owner requirements.
`metal-kernelwiki/provenance-applicability.json` records pages/source IDs,
URLs/artifact_refs, revisions, device/runtime/scope/evidence class, M2 applicability
and used/rejected mechanisms for every source reference. Knowledge revision is
3187b040f81d98873446cd7e9a8e1ea919eb802a; no knowledge write occurred.

- `measurement`: use completion/phase distinction and retain all samples/warmups;
  mlx-eval-api and mlx-synchronize-api describe live0.32.3, not installed0.31.2
  qualification. Apple M5 research and llama-bench use different boundaries.
- `mlx-execution`: preserve installed0.31.2 original scalar/default-stream
  boundaries. Reject compile/async/custom-kernel/API substitutions. Versioned
  mlx-compile-fusion-0312 source is context, not observed dispatch or M2 gain.
  Linked M4 primitive records are external unpublished artifact_refs; no replay,
  M2 numerical/timing transfer or model claim is made.
- `mlx-cache-lifecycle`: use request-ownership caution only. MLX-LM v0.31.3
  merge/extract/source issues and M4 cache probes are different paths; original
  ASR Session/new_caches govern here. Reject reuse/rotation/merge and policy changes.

`growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE`: B200 cuDNN/cuBLAS
bounded growing-window shape first-touch was not reproduced on this ASR lane.
Its prewarm-every-arm warning is a useful methodological analogy, followed
exactly; it does not prove first-touch attribution or transfer the B2002.8x
result to M2. No recipe edit/draft is justified by this apparatus outcome.
The owner's actual MSL-forward requirement remains unfulfilled by this read-only
task. Graph/common optimization coverage remains open. Any MSL execution,
source optimization or apparatus intervention needs its own manager-registered
bounded task and valid independent acceptance evidence; no scientific closure
or target delivery is claimed here.

## Independent registered quality and complete semantic review

Separate unchanged registered `python -m enginetailor.models.qwen3_asr.gate
--variant=candidate` printed **GATE PASS**:134/135=99.259259%,
zh27/27=100%, en107/108=99.074074%. All40 warmup and40 measured scores match
that unchanged result. The sole qwen-en teacher step0 mismatch was already
reported for the unchanged source in the prior observer gate. Separate
`--variant=candidate --control` printed **CONTROL PASS**: corrupted actual
predictions0/135 rejected by the unchanged scorer. Neither threshold changed.
`evidence/gate.log` and `control.log` retain source/suite/reference/model hashes.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, configured suite and
snapshot, baseline67687ff/public, unchanged candidate67687ff/candidate and the
exact frozen original-output directory. Only the candidate ran; originals were
verified/copied and never regenerated. All six COMPLETE decoded/raw pairs,
token IDs, EOS/readability records were read. Named reviewer:
`Codex worker /root, task/asr-m2-aa-case-local`. Every case's full matching excerpts,
verdict and reasoning are in `semantic/review.json`; trusted `--check-review`
printed **SEMANTIC REVIEW ACCEPTED**.

| Case | Verdict | Complete-pair reasoning |
|---|---|---|
| qwen-zh | identical | The complete trading-almost-stalled statement preserves its qualifier, claim and ending exactly; no added statement, omission, refusal or truncation. |
| funasr-zh | identical | The complete invitation preserves Damo Academy, the offered speech-recognition model and the invitation to try it exactly; no institution or action changed. |
| wenet-aishell-zh | identical | The complete Guangzhou real-estate intermediary association statement and analysis wording are identical, including the original phrasing and ending. |
| qwen-en | identical | The entire conversational passage preserves its disfluency, starting-listening chronology, solo-music negation and success writing for other people. Nothing is dropped, contradicted or added. |
| whisper-jfk-en | identical | Both complete sentences preserve the address to fellow Americans, the ask-not clause and the ask-what clause with their original direction and negation. |
| wenet-librispeech-en | identical | Both complete sentences preserve the first-sorrow statement and the contrast between loss of cotton and the fantasy, hopes and dreams built around it, including the ending. |

All six finish at EOS, with zero replacements/unexpected controls. Free-running
qwen-en preserves its original46-token transcript; the official frozen teacher
trajectory separately has45 tokens. No output shortening occurred. Existing
tokenizer-regex/deprecation warnings remain unchanged. Review establishes parity
with frozen originals, not independent ASR transcription accuracy. Hash checks
bind the named reviewer's judgment; they do not prove its semantic truth.

## Reproduction, evidence custody and handoff

Expanded exact argv/environment and job timestamps are in `evidence/commands.json`.
Collection, gate and control each used
`python -m orchestrate.lock_run --lock
/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <command>`.
Semantic collection owns that same explicit lock itself, without nesting.
The registered inner benchmark command is
`python runs/asr-m2-aa-case-local/evidence/collect.py`. Its outputs are create-only;
do not rerun over them or redraw this failed unchanged set. CPU audit recomputed
existing evidence without another model/primitive run.

Initial, after-collector-edit and final CPU smoke all print SMOKE PASS.
`evidence/evidence-manifest.json` binds every retained scientific raw/derived
artifact and the finished RESULT. All scientific outputs here are JSON/text;
no model/tensor/profiler binary product was generated. Existing input weights
and audio remain external and pinned by the validation/suite manifests.
RESULT.md and runs/** remain uncommitted for supervisor custody. No source or
recipe commit was made, as required by this immutable measurement task.
`evidence/handoff.log` retains the worker_handoff receipt. The supervisor's
independent verification/archive remains its authority; this worker does not
advance campaign phase or integrate source.

Task started2026-10-07T17:18:44Z; collection closed2026-10-07T17:44:09Z.
This report and handoff complete within45minutes and before the absolute
2026-10-07T21:45:56Z deadline. Reopening requires a manager-owned prospective
apparatus decision with concrete new evidence and a separately bounded task.
No self-dispatch, unchanged redraw, threshold relaxation, source admission or
performance acceptance follows this result.

TASK-DONE asr-m2-aa-case-local

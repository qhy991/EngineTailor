---
slug: asr-m2-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1165.8924986873933
metric_after: 1165.8924986873933
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: asr-m2-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact unchanged integration67687ff passes registered quality/control and all six frozen-original semantic reviews; original five-repeat benchmark is retained as uncalibrated context, with zero source candidates or gain admission.
direction_evidence: RESULT.md,runs/asr-m2-final-qualification/evidence/guard.log,runs/asr-m2-final-qualification/evidence/gate.json,runs/asr-m2-final-qualification/evidence/control.json,runs/asr-m2-final-qualification/evidence/bench.json,runs/asr-m2-final-qualification/evidence/benchmark-audit.json,runs/asr-m2-final-qualification/semantic/receipt.json,runs/asr-m2-final-qualification/semantic/review.json
direction_reopen_trigger: A changed qualified integration tip needs a new exact-tip qualification; optimization source search still needs a prospectively qualified anchor or an explicit dated owner amendment and a new bounded task.
integration_policy: archive_only
measurement_validity: original complete-request benchmark context only
calibration_status: unqualified; seven failed controls retained
summary: Unchanged exact-tip numerical/control/semantic/source checks pass; all thirty original benchmark samples retained; STOP/defaultOFF/archive_only with unresolved optimization and public-delivery frontier.
---

## Outcome and authority

The exact dispatch/integration source `67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`
passes this worker's original registered numerical gate, corrupt-output control,
source guard and six complete frozen-original transcript reviews. The trusted
review validator prints `SEMANTIC REVIEW ACCEPTED`. The one authorized original
five-repeat benchmark completes and retains all 30 measured requests.

This is **STOP / defaultOFF / archive_only**, as required for a zero-candidate,
read-only qualification. The before/after fields intentionally contain the
**same single exact-tip datum**; they do not describe an A/B comparison, source
gain, performance parity or source integration. Supervisor independent
verification and archival decide whether exact-source qualification is durably
green. This report is not a public-entry `hardware_qualified` receipt.

## Fixed contract and source custody

Branch is `task/asr-m2-final-qualification`; HEAD equals `.task-base` and the
required integration commit. Source tree is
`fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`. Tracked source, index and HEAD are
unchanged. No runtime, oracle, gate, benchmark, suite, corpus, recipe, package,
checkpoint, system setting, application or Wiki source was edited. There is no
worker-owned code to commit; the measurement contract explicitly forbids any
source or recipe commit, and no empty/report-only commit was made. RESULT.md
and runs/** remain uncommitted for supervisor custody.

The existing Python is
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv/bin/python`
(3.12.14), and the snapshot is
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`.
`CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease` and was retained unchanged; this
task uses Metal and performed no CUDA vendor/device probe. The installed package
inventory matches every pinned environment.lock entry, including MLX/mlx-metal
0.31.2, qwen-asr 0.0.6, Torch 2.12.1 and Transformers 4.57.6, with no drift.
The trusted semantic collector's existing preflight observes Apple M2,
`applegpu_g14g`, 17179869184 bytes unified memory; macOS is 15.7.3.

Target remains original BF16 Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, batch one, three Chinese and three
English real clips, supplied language hint, empty context, greedy generation,
max_new_tokens256, checkpoint EOS151643/151645, and fresh per-request Session/KV.
Ecosystem candidate selection is `none`; intake SHA256 is
`65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0`.

Canonical source/model/input/environment identities are in evidence/provenance.json
and semantic/request.json. The registered gate and comparator validate checkpoint
file contents, original processor prompts and audio hashes. Important anchors:

| Binding | SHA256 |
|---|---|
| Frozen official teacher corpus | `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e` |
| Six-clip suite | `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b` |
| Checkpoint file manifest | `c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301` |
| Frozen original MLX outputs | `b1b567eceab5489554cbe4909952ab242ba1ffcf7a3347001449d98e90834f41` |
| Semantic fixed inputs | `7756727772b7787df3c41ba6f36ca1ccafa0ecc72855d5c3d2fd0cb92c7d6f09` |
| Complete transcript pairs | `d91575247a6445e91d649736ad0806c878a84ca4138e4acae6397da09de37072` |

## Five-step decision protocol

**Memory:** read recipes/INDEX.md, the declared first-touch recipe and the
source-bound prior control reports. No ASR-specific global-memory entry was
found. The historical controls and their original verdicts remain immutable.
**Evidence:** read philosophy/architecture, compiled TASK, trusted-main
REPLAN-20261007-SEVEN-CONTROLS.md and both owner Wiki/MSL requirements; actually
read the installed skill, workflow and measurement guide and executed its
query/get commands. Initial CPU smoke passes; environment and exact source are
bound before judging results. **Hypothesis:** unchanged integration67687ff
preserves the pinned numerical/control and full original-output contract while
the canonical benchmark preserves its complete request boundary. **Try:** one
registered gate, one separate corrupt control, one original full-suite warmup
and five-repeat benchmark, and one frozen-original semantic comparison, with
zero source candidates. **Judge:** original gate/control, complete semantic
review, clean source and final CPU smoke govern exact-source quality; STOP
retains the benchmark only as uncalibrated context. No retry, redraw or altered
acceptance rule follows this result. evidence/decision.json retains the decision.

## Registered numerical and corrupt-output checks

Separate original command
`python -m enginetailor.models.qwen3_asr.gate --variant=candidate`
prints **GATE PASS**:

| Scope | Matched / total | Agreement |
|---|---:|---:|
| Overall | 134 / 135 | 99.259259% |
| Chinese | 27 / 27 | 100% |
| English | 107 / 108 | 99.074074% |

All required overall and language thresholds remain >=98%. The sole mismatch
is qwen-en teacher step0, also present in the unchanged prior source. The task
does not impose a separate per-case98% threshold. Separate original
`--variant=candidate --control` prints **CONTROL PASS**, rejecting corrupted
actual predictions at0/135. The built-in negative control is also rejected.
Full stdout and structured measurement objects remain in evidence/gate.log,
gate.json, control.log and control.json. The source guard prints
`guard: PASS — judges and oracle untouched by this branch.`

## Original complete-request benchmark context

The exact front-matter inner command ran once:

```sh
python -m enginetailor.models.qwen3_asr.bench --variant=candidate --repeats=5 --output=runs/asr-m2-final-qualification/evidence/bench.json
```

It uses the original measure_case and run functions unchanged: validate immutable
assets outside timing, one untimed full-suite warmup, then five complete suite
repeats with alternating forward/reverse case order. Audio decoding and features,
audio encoder, LM prefill and complete frozen-trajectory decode remain inside
the request timer; loading, validation and warmup retain their original
exclusions. Every request creates fresh Session/KV. No audio, answer or KV cache,
custom timing helper, scalar-wait change, profiler, additional pair or second
context draw was used. The original command does not emit its warmup samples;
all30 emitted measured phase/case samples and predictions are retained without
instrumenting the judge.

Equal-language geometric mean request latency is **1165.8924986873933 ms**:
Chinese623.3929318178166 ms, English2180.4952368192467 ms. Peak MLX memory is
4307249672 bytes. Per-case phase columns below are their respective medians,
so phase-column medians need not sum to the latency-column median.

| Case | Latency ms | Prepare ms | TTFT ms | Decode ms |
|---|---:|---:|---:|---:|
| qwen-zh | 563.706208 | 5.367250 | 209.290041 | 353.776958 |
| funasr-zh | 786.631792 | 7.359667 | 236.877959 | 555.161791 |
| wenet-aishell-zh | 546.337875 | 6.378042 | 233.750250 | 298.430208 |
| qwen-en | 2745.518041 | 31.353166 | 502.103667 | 2207.932792 |
| whisper-jfk-en | 1777.532291 | 32.452166 | 481.369791 | 1300.390250 |
| wenet-librispeech-en | 2124.338041 | 11.014792 | 369.367000 | 1745.081791 |

evidence/bench.log contains full original stdout; bench.json contains all30 raw
samples and the original summary. benchmark-audit.json uses canonical
bench.summarize and gate.score to confirm five samples per case, original order,
valid phase boundaries, matching stdout/JSON and green scores in each of the
five repeats. Each measured repeat is134/135 overall,27/27 Chinese,107/108 English.
No historical or unpaired timing ratio was used as an improvement.

The seven failed immutable control reports remain at their trusted-main archive
paths, bound in evidence/prior-control-references.json: aa-calibration,
aa-persistent-process, aa-resident-engines, aa-shared-engine, aa-case-balanced,
aa-case-local and aa-position-balanced. Their noise conclusions are not replaced
by this single context measurement. The latest position-balanced control's
qwen-en ratio0.9699333980588544 missed the fixed lower band0.970873786407767.
Noise/performance remains unqualified; root cause and source-recoverable headroom
remain unknown. This task establishes no hardware ceiling or saturation.

## Complete frozen-original semantic review

Trusted-main orchestrate/semantic_compare.py ran with runtimeqwen3-asr-mlx,
configured suite/snapshot, baseline67687ff/public, candidate67687ff/candidate,
and the configured frozen original-output directory. The comparator owns its
Metal lock; it was not nested under lock_run. Only candidate generation ran;
original outputs were verified and copied byte-for-byte, never regenerated.

Reviewer: **Codex worker /root, task/asr-m2-final-qualification**. I read all six
complete original/candidate decoded and raw texts, all token arrays, finish
reasons and character diagnostics. All pairs are identical, end with151645,
finish at EOS and contain zero replacement characters or unexpected controls.
The named review records full excerpts and substantive case reasoning in
semantic/review.json. Trusted `--check-review` prints
**SEMANTIC REVIEW ACCEPTED**. Full paired evidence and source/model/input hashes
remain in semantic/pairs.json, pairs.md, original.json, candidate.json,
request.json and receipt.json.

| Case | Tokens | Verdict | Complete-pair reasoning |
|---|---:|---|---|
| qwen-zh | 8 | identical | Emphasis甚至, qualifier几乎 and the trading-stagnation claim remain intact, with the complete sentence and ending unchanged. |
| funasr-zh | 12 | identical | The invitation to try达摩院's released speech-recognition model preserves the named institution, action and model type. |
| wenet-aishell-zh | 7 | identical | 广州市房地产中介协会 and分析 remain exactly as in the full original sentence, without added clauses or changed subject. |
| qwen-en | 46 | identical | All acknowledgments and chronology, the solo-music negation, originalbut and disfluency and later success writing for others are preserved. |
| whisper-jfk-en | 27 | identical | Both sentences preserve fellow Americans and the complete ask-not/ask-what contrast, including negation and direction of each action. |
| wenet-librispeech-en | 36 | identical | The first-great-sorrow statement and the cotton-versus-fantasy/hopes/dreams contrast remain complete. |

The free-running qwen-en answer retains46 tokens; the distinct frozen official
teacher trajectory has45. There is no output shortening. Existing tokenizer
regex and library-deprecation warnings remain in raw logs and were not repaired
or hidden by modifying pinned preprocessing. Review assesses preservation of
original behavior, not broad ASR accuracy or factual gold labels. Hash validation
binds evidence; the reviewer remains responsible for semantic judgment.

## Wiki applicability, recipe and unresolved frontier

Installed metal-kernelwiki was actually read and used. Knowledge revision is
`3187b040f81d98873446cd7e9a8e1ea919eb802a`, with a clean checkout. Actual query
`MLX measurement RMSNorm --limit3` and get measurement, mlx-async-evaluation,
mlx-residual-rms with `--follow-sources` retain full outputs in evidence/wiki/.
applicability.json preserves every consulted page/source ID, URL or artifact_ref,
revision, evidence class, device/runtime/scope and use/rejection. Read skill,
README, workflow, measurement and both owner requirements are copied as text.

measurement supplies completion/phase/warmup discipline; live mlx-eval-api and
mlx-synchronize-api describe0.32.3, so they do not override installed0.31.2
execution. Apple M4/M5 research and llama-bench have other devices/boundaries.
mlx-async-evaluation distinguishes submission from completion; its
mlx-eval-implementation-0312 is source context and its
local-mlx-boundaries-20261007 is scoped M4 host timing, with external unpublished
artifact_ref2026-10-07-mlx-boundaries/summary.json. Async/tail execution changes
are outside this task and were not tried. mlx-residual-rms warns about BF16
rounding, output lifetime and compilation scope. Its v0.31.2 fast/compile/Metal
source references and local-mlx-residual-rms-20261007 D4096 y-only primitive
observations do not establish M2 ASR D2048 dual-output benefit or fused dispatch.
The linked local-mlx-custom-rms-20261007 artifact is also unpublished external
evidence, not a replay or gain claim here. No Wiki/package writes occurred.

`growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE`: the original recipe
requires a repeated bounded growing-window shape ladder with a measured
first-touch effect, demonstrated on B200/cuDNN/cuBLAS. This M2 task does not test
or reproduce that mechanism. Following the original full-suite warmup is a
methodological analogy; it does not transfer the B2002.8x result or establish
noise causality. No recipe draft or edit is justified or permitted.

Actual owner-required MSL execution remains **unfulfilled**. The replan retains
blocked local-subgraph, decoder-block and full-decode-step graph directions,
plus the MSL trial. Failed calibration does not falsify those mechanisms or
permit abandonment/saturation. A separately registered prototype needs the
manager's recorded prerequisite/owner exception; this read-only task cannot
perform it or self-dispatch. Source frontier and common optimization coverage
remain incomplete.

Public ASR delivery remains unsupported: current portable target_entry.py
accepts textual --prompt/--questions, target_publish requires a reviewed
delivery adapter/spec, and the ASR target has no such delivery spec/adapter or
public-entry exact-commit receipt. Family CLI quality checks do not substitute
for that delivery path. No hardware_qualified, optimized-default, scientific
completion, remote publication or target promotion is claimed.

## Execution, evidence and handoff

Gate, control and benchmark each ran in a separate bounded process through
`python -m orchestrate.lock_run --lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <original command>`.
Original engine.close finally paths release each model before process exit;
all model jobs completed serially. The semantic comparator owns the same lock
itself and uses its original bounded isolated worker. No service remained
resident between jobs. Commands/environment, lifecycle boundaries, exit results
and evidence hashes are retained under runs/asr-m2-final-qualification/.

Initial and final CPU smoke print **SMOKE PASS**. Reports and produced evidence
are compact JSON/text only; no binary tensor or profiler output was generated.
Existing checkpoint/audio binaries remain external, bound by the original
manifest and suite URLs/hash/size records and semantic snapshot/inputs. No
binary was placed in Git. evidence-manifest.json binds this completed report and
retained evidence for supervisor custody.

Task start is2026-10-07T19:29:09Z. Benchmark ran19:37:19Z–19:38:22Z and semantic
collection19:39:42Z–19:40:16Z. Completion stays within30minutes and before the
absolute2026-10-07T21:45:56Z deadline. Final handoff is
`python -m orchestrate.campaign.worker_handoff --slug asr-m2-final-qualification`;
its `HANDOFF READY` receipt is retained in evidence/handoff.log. The supervisor
owns independent verification/archive and any later campaign state transition.

TASK-DONE asr-m2-final-qualification

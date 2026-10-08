---
slug: asr-m2-24h-host-envelope
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3462.858688743841
metric_after: 1775.53647909457
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prestage-across-the-guard-drain=NOT_APPLICABLE
direction_id: asr-m2-24h-host-schedule
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Fixed DSSD diagnostic completed with actual MLX command-buffer coverage and unchanged outputs; exposed gaps are not causal removable host time and no dependency-safe overlap is proved.
direction_evidence: RESULT.md,runs/asr-m2-24h-host-envelope/evidence/analysis.json,runs/asr-m2-24h-host-envelope/evidence/collection/completed.json,runs/asr-m2-24h-host-envelope/evidence/observer-quality-review.json,runs/asr-m2-24h-host-envelope/semantic/receipt.json
direction_reopen_trigger: Separately registered bounded consumer/dependency diagnosis with a concrete harmless pre-drain work item; any subsequent source admission also requires the campaign stability protocol and independent confirmation.
calibration_status: not attempted
measurement_validity: complete fixed diagnostic set; bounded observer coverage verified; apparatus unqualified
summary: All48stock timing-path calls and12observer-on greedy checks retained; actual M2 queue coverage, gate, corrupt control and semantic review pass; mandatory archive-only STOP, no source change or speed claim.
---

# Stock host scheduling and Metal execution envelopes

Completed the bounded diagnostic with **STOP / TESTED_STOP / archive_only / defaultOFF**. All four serial DSSD contexts and all48timing-path requests completed. Two D contexts additionally completed12full greedy outputs. This task has zero source candidates. No source gain, stable observer overhead, A/A neutrality, performance admission, source promotion, hardware qualification or campaign saturation is claimed.

The front-matter numbers describe **S=3462.858688744ms and D=1775.536479095ms**, each the geometric mean of two context-level equal-language metrics. Both execute identical stock source. Their descriptive D/S=0.512737203186 is not a before/after optimization or a causal observer effect. D0 to D3 itself changes from1227.891897to2567.432685ms; the fixed sample set cannot separate time/order/system state from instrumentation. No rows were redrawn, trimmed, normalized or dropped. Historical failed/incomplete controls remain unchanged.

## Source, target and custody

Branch `task/asr-m2-24h-host-envelope`, immutable dispatch/final HEAD `b63d5d6f236303834d81efe21fad8ef46ecc9a3a`. `.task-contract.json` was read first. This measurement TASK explicitly forbids all tracked edits and all source/empty commits. Accordingly **no commit was created**; root RESULT and all runs evidence remain uncommitted. The only authored code is reproducible diagnostic/analysis code under `runs/asr-m2-24h-host-envelope/evidence/`. No runtime, judge, suite, original corpus, package, Wiki checkout, model bytes, system setting or unrelated process was changed.

Pinned model Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16. Apple M2/appgpu path `applegpu_g14g`, one Metal GPU,17179869184bytes unified memory, macOS15.7.3 build24G419. Installed Python venv is `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`; checkpoint `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`; only dispatch `CUDA_VISIBLE_DEVICES=0`. Device control observed MLX/MLX-Metal0.31.2, Torch2.12.1, Transformers4.57.6, qwen-asr0.0.6 and NumPy2.4.3. Compiler Apple clang17.0.0, SDK15.5. No package installation or CUDA probe was run.

Workload remains zh3/en3 six real clips, batch1, language hints, empty context, greedy/max256, EOS151643/151645, fresh request KV and official fixed trajectories. Corpus, suite and checkpoint manifest hashes are respectively `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`, `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`, `c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`. Intake remains `65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0`, selected candidate mlx only.

All device/model commands use the existing global `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. The registered `python runs/asr-m2-24h-host-envelope/evidence/diagnose.py` launches one lock_run coordinator holding that lock throughout the serial set. D/S children never overlap and each owns one original `Engine(snapshot,variant='public')`. Gate/control use lock_run after all four children exit. The trusted semantic tool owns that same lock itself; no nested locks. Complete commands, PIDs, start/end/exit records are in `evidence/collection/lifecycle.jsonl` and `evidence/checks-receipt.json`.

## Five-step decision and actual skill use

**Memory:** consulted recipes/INDEX.md, EXPERIENCE.md, `prestage-across-the-guard-drain`, prior ASR handoff guidance, trusted-main campaign OBJECTIVE/PLAN, path-profile RESULT and actual diagnostic.py/diagnostic.json, observer-boundary-profile RESULT, and the manager's pinned MLX timestamp feasibility/source. Existing profile raw data contains135`host_scalar_item` events per pass:6prefill+129decode, without per-layer scalar waits. Old nested synchronized durations are nonadditive and are not used as GPU time here.

**Evidence:** read project philosophy/architecture and the repository profiling skill; its CUDA-specific tools do not substitute for this ASR/Metal task. Read installed metal-kernelwiki SKILL, knowledge README and optimization-workflow. Actual query `MLX host GPU command buffer profiling async --limit 5` retrieved metal-profiling and mlx-async-evaluation. Executed `get --follow-sources` for metal-profiling, measurement, mlx-execution and mlx-async-evaluation. Complete command/output/source-ID records are under `evidence/metal-kernelwiki/`. Observed Wiki revision `3187b040f81d98873446cd7e9a8e1ea919eb802a`; no updates.

Used documented command-buffer endpoint semantics, pinned-source MLX submission behavior and locally measured M2 controls. Sources include apple-metal-tools/command-buffers/gpu-counters, mlx-eval-api/synchronize-api/lazy-evaluation/async-eval-api and mlx-eval-implementation-0312. Newer MLX0.32.3 documentation and the local-mlx-boundaries M4 records are applicability cautions, not M2 measurements or speed evidence. No M5 capability or newer API was adopted.

**Hypothesis:** a delegating process-local Objective-C observer can account for real MLX command-buffer execution, preserving unchanged complete requests; these envelopes may reveal exposed gaps but cannot establish a removable host fraction.

**Try:** one frozen helper, one fixed DSSD set, exact original `contract.validate_corpus`, `bench.measure_case`, `bench.summarize` and `gate.score`. No copying/replacement of the judge and no extra model contexts. Original phase times and every prediction remain in context result/per-row files.

**Judge:** observation-route controls, model accounting and quality pass within the stated scope. Scheduling applicability remains unproved; mandatory STOP. `evidence/source-assessment.json` records the dependency analysis and one prospective next lever. No new recipe is warranted by this target-specific observation.

## Observer preparation, delegation and limitations

Three attempts, all preserved, no model requests during preparation. Attempt1 failed compilation on enum boxing and Objective-C dictionary subscript syntax. Attempt2 built and passed its one arithmetic GPU positive and one CPU negative. Source review then identified a possible teardown lifetime defect: global mutex/map destructors could precede late callbacks. Attempt3 allocates those objects for process lifetime and repeats the same bounded controls; it is the final frozen helper. No further compile/probe trials occurred. Preparation/freeze elapsed 578.855s, below30minutes.

The final arithmetic result and CPU reference are both16777216. Exactly one compute-bearing and one no-compute/blit synchronization buffer were committed/completed in the positive; CPU negative attributed zero buffers. Both status/clock/accounting checks passed. See `probe-attempt3.json`, its raw traces and preserved earlier attempts.

The helper calls installed `mlx::core::metal::device` and reads its actual device pointer. It delegates the concrete `AGXG14GDevice.newCommandQueue`, `AGXG14GFamilyCommandQueue.commandBufferWithUnretainedReferences`, and `AGXG14GFamilyCommandBuffer` commit/compute/blit encoder methods to their original IMPs. It records actual queue identity; it neither relies on MTLCreateSystemDefaultDevice interposition nor uses a synthetic queue as model coverage. Submission tags are copied **at commit**, and callbacks write to that immutable record. Original IMP addresses and queue/stream pointers are in each snapshot. No extra shader, encoder command, commit, flush, batching change or GPU synchronization is inserted into measure_case.

Overhead includes a65536-entry/7340032-byte record array, bounded reserved pointer map, completion blocks, mutex operations, clock reads and encoding/issuance counters. Completion metadata waits and cumulative JSON dumps happen after the unchanged timed call. These costs can perturb both the request and inter-request state; four contexts cannot establish their neutrality. Model buffers are not retained as trace payloads. State/library lifetime extends through process exit.

Actual D0 accounting:20246issued,20245committed,20245callbacks. D3:19024issued,19023committed,19023callbacks. Both have zero overflow/error/pending callbacks; all submitted records have one commit, one completion and status4. Observed queues equal the actual default GPU-stream queues from the installed C++ accessor. Every real request has compute-bearing buffers with valid timestamps. D0/D3 per-case measured compute-buffer counts agree: qwen-zh259,funasr383,aishell228,qwen-en1424,JFK865,librispeech1143. This proves observed encoding coverage, not shader/kernel dispatch counts.

Each D final snapshot retains one **current unsubmitted buffer with no compute/blit encoding**, matched to the stream's current buffer pointer. It is not a missing measured callback. Normal process teardown may submit that spare after the final snapshot; no post-snapshot teardown interval is claimed. All child processes exited0. Hook coverage is limited to the observed concrete classes and pinned stock API path; different devices/classes/APIs, Metal4/rendering and other processes are not covered.

Raw `encoding_empty_buffers` means *no compute/blit encoder observed*. Such buffers may contain synchronization/events; it does not prove complete command emptiness. All nonzero endpoint intervals, including these buffers, remain in sums/unions. No unmatched, unassigned or invalid compute-bearing record was found.

## Clocks and complete request envelopes

Installed MTLCommandBuffer.h specifies GPUStartTime/GPUEndTime as host seconds; CABase.h specifies CACurrentMediaTime as mach_absolute_time converted to seconds. The positive control brackets GPU intervals and satisfies submit<=GPUStart<=GPUEnd<=callback. Its constant-offset consistency interval is approximately[-36.667,+10.042]microseconds. These local API/control observations support a common host-clock interpretation; the API does not specify zero-error endpoint precision. Per-request empirical bracket bounds are retained in analysis.json.

D and S both record an outer CACurrentMediaTime envelope immediately around unchanged measure_case. D uses the helper's clock entry; S loads only the system QuartzCore clock and **never loads the helper**, verified from both dyld image inventories. The outer envelope includes asset validation, initial synchronization and final validation, unlike the benchmark's original inner latency. No direct subtraction of unvalidated Python perf_counter and GPU endpoints is used. All measured GPU intervals lie inside their own outer envelopes, so raw and clipped unions agree. Native interval gaps do not depend on a constant common-clock offset.

Command-buffer execution spans include intra-buffer stalls and synchronization. They are not ALU-busy time, per-kernel timing, bandwidth saturation, physical launch count or a roofline. Small reported overlaps are endpoint-envelope observations, not evidence of parallel shader execution. Uncovered outer wall time is not a causal or removable host cost.

## Fixed set and measurements

Collection started `2026-10-08T19:51:17.373386+00:00` with 5107.627s before the95minute cutoff (required>=2700s), and finished `2026-10-08T19:55:55.736754+00:00`. Each child warms the canonical six once and measures six once, fresh KV each call; forward at0/1 and reverse at2/3. All24warmup+24measured rows and12extra greedy quality calls remain. No cached features, replayed greedy outputs, host snapshot subprocesses per row, extra sample contexts or continuation of incomplete draws were used.

| Context | Observer | Measured order | Equal-language metric ms | Process lifetime s |
|---|---|---|---:|---:|
| 0 | D | forward | 1227.891897 | 45.273 |
| 1 | S | forward | 3707.895608 | 67.409 |
| 2 | S | reverse | 3234.015076 | 76.805 |
| 3 | D | reverse | 2567.432685 | 88.877 |

| Case | D0 ms | S1 ms | S2 ms | D3 ms | Descriptive D/S |
|---|---:|---:|---:|---:|---:|
| qwen-zh | 550.106833 | 2795.716291 | 793.954666 | 822.223250 | 0.451413 |
| funasr-zh | 833.724375 | 2357.293875 | 1832.339000 | 2024.747083 | 0.625154 |
| wenet-aishell-zh | 538.958917 | 1979.942166 | 6985.954166 | 1656.620458 | 0.254068 |
| qwen-en | 2950.286542 | 9255.398750 | 6930.732625 | 5752.292125 | 0.514358 |
| whisper-jfk-en | 1899.685583 | 3712.279333 | 3718.259625 | 3997.787584 | 0.741755 |
| wenet-librispeech-en | 2473.942917 | 5796.553917 | 4368.236292 | 4515.961083 | 0.664251 |

All measured command-buffer envelope rows below are milliseconds. Buffers shows total/compute-bearing. Union includes all nonzero submitted intervals, including synchronization/event envelopes; gap is span minus union. Each clipped union equals the displayed union. Interval overlap ranges0.003458–0.048792ms; exact sum/union/span/overlap/counts/clock bounds and all warmup/quality traces are in analysis.json and immutable raw snapshots.

| Context | Case | Buffers total/compute | Inner | Outer | Interval sum | Union/clipped | Span | Gaps | Max gap | Outer uncovered |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D0 | qwen-zh | 425/259 | 550.107 | 551.178 | 506.068 | 506.059 | 550.038 | 43.978 | 11.134 | 45.118 |
| D0 | funasr-zh | 597/383 | 833.724 | 834.426 | 729.555 | 729.547 | 833.659 | 104.112 | 16.060 | 104.880 |
| D0 | wenet-aishell-zh | 367/228 | 538.959 | 540.155 | 486.144 | 486.140 | 538.947 | 52.808 | 12.353 | 54.016 |
| D0 | qwen-en | 2183/1424 | 2950.287 | 2955.920 | 2514.429 | 2514.380 | 2950.273 | 435.894 | 19.225 | 441.540 |
| D0 | whisper-jfk-en | 1385/865 | 1899.686 | 1902.390 | 1619.785 | 1619.769 | 1899.644 | 279.876 | 24.323 | 282.622 |
| D0 | wenet-librispeech-en | 1778/1143 | 2473.943 | 2475.393 | 1986.957 | 1986.938 | 2473.903 | 486.966 | 43.081 | 488.456 |
| D3 | wenet-librispeech-en | 1717/1143 | 4515.961 | 4520.823 | 3374.410 | 3374.388 | 4516.582 | 1142.194 | 102.951 | 1146.435 |
| D3 | whisper-jfk-en | 1273/865 | 3997.788 | 4002.689 | 2912.551 | 2912.539 | 3997.802 | 1085.263 | 105.900 | 1090.150 |
| D3 | qwen-en | 2154/1424 | 5752.292 | 5760.519 | 4509.711 | 4509.683 | 5752.308 | 1242.626 | 112.055 | 1250.836 |
| D3 | wenet-aishell-zh | 348/228 | 1656.620 | 1658.541 | 1085.687 | 1085.683 | 1656.801 | 571.118 | 57.358 | 572.857 |
| D3 | funasr-zh | 574/383 | 2024.747 | 2026.729 | 995.083 | 995.078 | 2024.826 | 1029.747 | 200.994 | 1031.651 |
| D3 | qwen-zh | 414/259 | 822.223 | 823.642 | 714.512 | 714.508 | 822.268 | 107.759 | 31.671 | 109.133 |

Original prepare/TTFT/decode values and raw predictions are retained per row and in analysis.json. The benchmark owns its inner latency and summaries; observer envelopes do not replace it. The D/S association and larger D3 gaps show uncertainty in observation/operating context, not an explanation of the prior A/A failures or a host-scheduling gain.

## Quality and full semantic review

After all four contexts exited, the exact registered candidate gate printed **GATE PASS**,134/135 overall99.2593%, Chinese27/27 and English107/108. The corrupt-output command printed **CONTROL PASS**,0/135. All eight warmup/measured six-case scores are also134/135. The single teacher-forced mismatch is qwen-en step0; its fixed official trajectory remains45tokens. Its frozen original greedy answer remains46tokens, and every observer-on/canonical greedy answer preserves that distinct46token output.

The trusted-main semantic tool collected fresh candidate outputs against this campaign's frozen originals, bound to exact HEAD, audio, prompts, generation and checkpoint. All six complete canonical pairs plus all twelve observer-on pairs were read; raw text, token IDs and EOS match. Reviewer: Codex worker asr-m2-24h-host-envelope. Canonical `--check-review` printed **SEMANTIC REVIEW ACCEPTED**. Evidence is in `semantic/` and `evidence/observer-quality-review.json`; hashes prove custody, while semantic judgment remains the agent's responsibility.

| Case | Verdict in all three collections | Complete-pair reasoning |
|---|---|---|
| qwen-zh | identical | The complete sentence retains the assertion that transactions nearly stagnated, including the degree qualifier 几乎. Text, punctuation, all8tokens and EOS match; no additional claim or omission. |
| funasr-zh | identical | The entire invitation to try the speech recognition model retains 达摩院 as the named institution and 推出 as the relation. All12tokens, punctuation and EOS match; no new entity or missing clause. |
| wenet-aishell-zh | identical | The complete phrase preserves 广州市房地产中介协会 and 分析. Its fragmentary form is present in the original; the candidate adds no conclusion or fabrication. All7tokens and EOS match. |
| qwen-en | identical | Both complete transcripts preserve the opening Uh huh / Oh yeah, the statement that he was not yet big, the weak solo performance, and the contrast with successful writing for other people. Original awkward wording but and is unchanged. All46greedy tokens and EOS match. This does not replace the separate45token teacher trajectory. |
| whisper-jfk-en | identical | Both full sentences preserve the address to fellow Americans, the ask not negation, and the reversed citizen/country relation in the second sentence. All27tokens and EOS match; no reversal or truncation. |
| wenet-librispeech-en | identical | Both full sentences preserve first great sorrow and the not so much contrast between cotton loss and the fantasy, hopes and dreams built around it. All36tokens and EOS match; neither contrast nor ending is omitted. |

## Recipe disposition and next evidence

`prestage-across-the-guard-drain=NOT_APPLICABLE` to adoption in this stock task. The necessary scalar-drain precondition holds. Real greedy next-token embeddings, projections and EOS continuation depend on the previous prediction, so the known teacher trajectory cannot justify issuing them early. Current `.item()` combines lazy evaluation and waiting; the unchanged path has no explicit host window between prediction submission and that drain.

The KV growth source has shape/dtype-only zero-padding operands. At a known capacity transition these operands are independent of the token value. This does **not** prove that zeros materialize independently, that pre-materialization preserves allocator/copy behavior, that work can overlap the previous request step, or that the unused-EOS branch remains harmless. Thus no concrete *useful and safe* prestaging work has been proved by this measurement. No removable percentage is assigned and the host-scheduling direction is not abandoned.

At most one next bounded lever is proposed: separately diagnose the complete qwen-en KV growth consumer at offset256, testing whether original zero-padding actually materializes and can safely be prepared before the required drain. Preserve exact cache contents, real greedy token/EOS decisions and full-request quality; do not implement or self-dispatch here. This is a manager-owned prospective task, not a claim that the idea will improve latency.

## Reproduction, archive boundary and handoff

`evidence/build-attempt{1,2,3}.json` records exact compiler argv, exit, versions, source/header/libmlx/binary hashes. Earlier source is preserved in observer-attempt1.mm/observer-attempt2.mm; final source is observer.mm. Binary products stay outside Git under `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/asr-m2-24h-host-envelope/`. Final observer-attempt3.dylib is57080bytes, SHA256`dcc15938221fc201118f0c2fd31d558a3a094f446ac672337c160404f291b5a7`. Rebuild from the manifest's argv and matching attempt source into a new external destination; do not overwrite the frozen helper or collected set. No runtime apparatus is qualified for installation.

`freeze.json` binds helper/plan/source/target/original hashes before collection. `diagnose.py` is the exact registered benchmark entry and refuses a second collection directory. Model-free probe, full source, all raw records, command logs, lifecycle, numerical scores and complete output pairs are retained. `analyze.py` recomputes interval statistics and accounting using every request; no new device work is needed. `checks.py` and checks-receipt.json document fresh quality commands. The supervisor owns independent verification/archive; this worker does not run the supervisor or claim its result.

Guard PASS and final smoke PASS are required; completion-audit.json checks the actual source/evidence/lease, sample count/order, frozen identities, limits, processes, quality and final marker. Canonical `python -m orchestrate.campaign.worker_handoff --slug asr-m2-24h-host-envelope` runs after this report and audit; its actual output is retained in evidence/worker-handoff.log. All work fits the120minute worker budget with the independent-verification margin and campaign final reserve intact. No source candidate exists to commit, and no empty commit or recipe padding is appropriate.

TASK-DONE asr-m2-24h-host-envelope

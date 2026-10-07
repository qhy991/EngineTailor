---
slug: asr-m2-aa-position-balanced
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1443.7369314147331
metric_after: 1449.8321793784467
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: asr-m2-aa-position-balanced
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact per-case position balance and repeat2 complete with unchanged source, but qwen-en B/A0.969933398059 fails the fixed lower case band0.970873786408; no calibrated source-search anchor or source gain.
direction_evidence: RESULT.md,runs/asr-m2-aa-position-balanced/evidence/analysis.json,runs/asr-m2-aa-position-balanced/evidence/audit.json,runs/asr-m2-aa-position-balanced/evidence/lifecycle.json,runs/asr-m2-aa-position-balanced/semantic/receipt.json
direction_reopen_trigger: Manager-owned prospective apparatus decision supported by concrete new evidence and a separately registered bounded task; no unchanged redraw, threshold relaxation or worker self-dispatch.
calibration_status: FAIL
measurement_validity: complete fixed repeat2 position-balanced control
summary: Forty logical arms and all720 requests complete; exact case-position balance, numerical gate, corrupt control, six semantic reviews and smoke pass, but one fixed case-neutrality band fails.
---

# Exact position-balanced A/A — STOP, calibration FAIL

The single fixed prospective set is complete. Aggregate B/A is
**1.004221854987**, with the 90% ratio interval
**[0.984252212863, 1.024596664203]**.
The interval includes1 and aggregate deviation is below3%, but qwen-en
**0.969933398059** fails the unchanged lower case bound **1/1.03=0.970873786408**.
Exact physical-position balance within every case group is insufficient under
these observed conditions. The cause remains unknown. This complete control
is STOP under TASK, with zero source candidates. It establishes neither a
calibrated source-search anchor nor an optimization gain. All observations
remain retained without trimming, normalization, optional stopping, extra
quartets or redraw. The six prior failed controls remain immutable.

## Contract, source custody and five-step decision

Dispatch/final branch is task/asr-m2-aa-position-balanced; HEAD
`67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`, tree `fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`. Tracked source and index are
unchanged. This immutable measurement task explicitly forbids source/recipe
edits and commits. There is no worker-owned source to commit; no empty or
report-only commit was made. Only the permitted untracked collector and its
JSON/text evidence plus RESULT were authored. No oracle, timing/scoring body,
suite, original answer, checkpoint, package, system setting, application or
knowledge checkout was changed.

**Memory:** read recipes/INDEX.md, EXPERIENCE.md and the declared first-touch
recipe. Measurement-only prior guidance supports a separate STOP/calibration
judgment and a mandatory handoff. **Evidence:** read philosophy/architecture,
compiled TASK, trusted-main prospective amendment, prior case-local RESULT,
both owner Wiki/MSL requirements and enginetailor-profiling/SKILL.md. The manager
found case-dependent position associations: first/other3 median1.282712 qwen-zh,
1.136296 JFK and0.958028 qwen-en. These are associations, not thermal, GPU-ramp,
paging or observer causality. Source-recoverable headroom remains unknown. The
profiling skill's CUDA Qwen3 tools describe another lane; no extra profiler or
stock measurement is authorized here. **Hypothesis:** two counterbalanced
four-request halves per case might neutralize that association without changing
request computation or dense observation. **Try:** one fixed ten-quartet set,
zero source candidates, original functions and the prospective repeat2 schedule.
**Judge:** qwen-en fails the declared band, so exact case-position balance is
not a valid calibration anchor here. No unchanged retry or source admission
follows this STOP. The manager owns any prospective replan and subsequent task;
the amendment requires the third-STOP replan before another dispatch.

Target: Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,
original BF16, Apple M2/applegpu_g14g, one Metal GPU,17179869184 bytes unified
memory and macOS15.7.3. Observed packages: `{"mlx": "0.31.2", "mlx-metal": "0.31.2", "numpy": "2.4.3", "qwen-asr": "0.0.6", "torch": "2.12.1", "transformers": "4.57.6"}`.
Python/weights use the existing requested venv and Qwen3-ASR-1.7B snapshot;
exact paths and environment are in provenance.json and commands.json. Only
`.gpu-lease` CUDA_VISIBLE_DEVICES=0 was retained. No other GPU/vendor probe ran.
The workload stays batch1, six real clips zh3/en3, supplied language hint, empty
context, greedy max_new_tokens256, EOS151643/151645, fresh request KV and frozen
official teacher trajectories. Selected ecosystem candidates are none; intake
hash65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0.

Corpus hash `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite hash `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`;
checkpoint-file manifest hash `c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`;
compiled contract hash `344830456c8076d88de0bee32f456ea0ac1866f7da41f888e87da34e1bb4c3b8`; collector hash
`2299e833858e796435e6884f7770474dba3523dca116af68adb39b058f206130`. Full function/file/runtime/model/input identities
stay in provenance.json, validation.json and consulted-evidence.json.

## Prospective schedule and actual execution

The trusted-main AA-POSITION-BALANCED-PROTOCOL-20261007.md amendment changes
sampling repeat1 to2 and exact within-case physical balance, without changing
thresholds, inputs, generation, timing semantics or historical outcomes.
Original contract.validate_corpus ran once. balance-proof.json was written
before model load and proves ten quartets,40 logical arms and720 rows.

Every quartet has fixed logical A1/A2/B1/B2 arms. Each arm warms original S
once, even ABBA/odd BAAB order, with all four full warmups completed before any
measured request. O_i is left_rotation(S,i mod6). Each case executes exactly
8 serial fresh requests: even A1,B1,B2,A2 then B1,A1,A2,B2; odd reverses these
halves. A and B each occupy positions0,1,2,3 exactly once in every case group.
Every arm receives two rows per case. Half, position, logical arm, repeat,
chronological sequence, UTC/elapsed, phases and scalar predictions are retained.

One candidate Engine `6035043440` and model
`6375437280` stayed identical across all720 rows.
No reload, second Engine, weight copy/pack, cache clear, cached audio/features/
answers, concurrent request or retained request KV occurred between arms.
Original bench.measure_case owns preparation, fresh Session/KV, prefill/decode,
scalar predictions and synchronization. Audio decoding/features through encoder,
prefill and complete fixed trajectory stay inside its timer. Validation,
loading and warmup retain their original exclusions. No timing or scorer code
was copied, patched or moved outside its boundary.

raw.jsonl contains exactly240 warmup and480 measured rows. The40 arm files
retain all samples, original bench.summarize per-case median2 and equal-language
primary/phase summaries. Original gate.score ran on warmup plus BOTH measured
repeat sets separately for every arm:120 checks, with no dictionary overwrite
between repeats. All pass. The CPU-only audit independently recomputed all120
scores, every original summary, paired estimator, raw/arm equality and schedule.
It verified unchanged source/function/collector/contract hashes and one
validation/load/close. chronology-audit.json and audit.json retain these checks.

Four full logical-arm snapshots are retained before/after warmup and before
first/after last measured request. Every row retains dense before/after
vm_stat then sysctl vm.swapusage. Full snapshots use original order vm_stat;
sysctl vm.swapusage; memory_pressure -Q; pmset -g batt; pmset -g therm;
ps -axo pid,ppid,%cpu,%mem,rss,etime,comm. All observation runs outside the
protected request timer. There are1440 dense row snapshots,160 full arm
snapshots and2 full global snapshots. All3852 observer commands plus the
original hardware-report command returned0; full argv/stdout/stderr/order/
timestamps stay in commands-observer.json. No sparse substitute or new probe ran.

Observed one-minute load min/median/max is `[5.2236328125, 11.5791015625, 21.1318359375]`;
swap-used MiB is `[9974.38, 10691.62, 11013.0]`. These describe host
conditions, not causes. GPU temperature/frequency, physical-page attribution
and non-cooperating Metal activity are unknown. No thread/power/memory/setting
intervention occurred. The Engine closed once in finally at
`2026-10-07T18:54:52.645020+00:00`, before quality jobs and lock release, with model=None
and26 active MLX bytes.
lifecycle.json and terminal.json retain closure and successful process exit.

## Exact estimator and every neutrality criterion

Each quartet contributes mean(log two B arm primaries)-mean(log two A primaries).
n10,df9,t1.8331129326536335; mean log ratio `0.00421296796154218`,
sample SD `0.03465019839837799`, SE `0.010957354831559287`;
90% log interval `[-0.015873100887863926, 0.024299036810948287]`.
Front-matter A=1443.736931415ms and
B=1449.832179378ms are descriptive identical-source
label geometric means, not a source before/after speedup. No cross-protocol
speed claim is made.

- `ninety_percent_two_sided_log_interval_contains_zero`: **PASS**.
- `absolute_geomean_ratio_deviation_le_0_03`: **PASS**.
- `every_case_median_ratio_in_band`: **FAIL**.
- `every_measured_arm_numerical_pass`: **PASS**.
- `every_warmup_arm_numerical_pass`: **PASS**.

Case guard uses median20 B arm-case summaries / median20 A arm-case summaries,
each supplied by original summarize from its two samples. Band is
[0.970873786407767,1.03], without per-case exception.

| Case | Median A ms | Median B ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 731.202364521 | 723.570302012 | 0.989562311504 | PASS |
| funasr-zh | 963.163083012 | 987.865208241 | 1.025646877112 | PASS |
| wenet-aishell-zh | 665.239374735 | 662.043874996 | 0.995196466324 | PASS |
| qwen-en | 3525.069958239 | 3419.083082990 | 0.969933398059 | FAIL |
| whisper-jfk-en | 2250.931843737 | 2200.937833200 | 0.977789638244 | PASS |
| wenet-librispeech-en | 2593.409833498 | 2656.284906523 | 1.024244171597 | PASS |

All ten paired observations remain included:

| Quartet | Warmup order | A primary ms | B primary ms | B/A |
|---|---|---:|---:|---:|
| 0 | ABBA | 1207.048612658 | 1197.010317046 | 0.991683602875 |
| 1 | BAAB | 1429.289066886 | 1518.738684796 | 1.062583294019 |
| 2 | ABBA | 1511.944350019 | 1496.615821755 | 0.989861711336 |
| 3 | BAAB | 1491.725994485 | 1483.736270330 | 0.994643973368 |
| 4 | ABBA | 1498.721836103 | 1473.841550598 | 0.983398997128 |
| 5 | BAAB | 1475.393828381 | 1486.156070888 | 1.007294487953 |
| 6 | ABBA | 1459.991461044 | 1440.503810036 | 0.986652215764 |
| 7 | BAAB | 1422.498895081 | 1523.694828285 | 1.071139551358 |
| 8 | ABBA | 1504.363883299 | 1440.982972765 | 0.957868630564 |
| 9 | BAAB | 1463.614873803 | 1467.380974672 | 1.002573150175 |

analysis.json retains unrounded values and every phase. A favorable aggregate
cannot override a failed case guardrail.

## Wiki retrieval, applicability and recipe scope

Before helper authoring, actually ran installed wiki.py queries for measurement,
mlx execution and cache lifecycle, then get measurement, mlx-execution and
mlx-cache-lifecycle with --follow-sources. metal-kernelwiki/commands.json and
numbered text outputs retain exact commands and full output. Saved SKILL,
README, workflow, measurement and both trusted-main owner requirements record
actual reading. provenance-applicability.json records every consulted page/
source id, URL or external artifact_ref, revision, device/runtime/scope/evidence
class and used/rejected mechanism. Knowledge revision
3187b040f81d98873446cd7e9a8e1ea919eb802a remains unchanged.

measurement supports distinct completion/phase boundaries, prewarming and
retaining all samples. Live mlx-eval-api/mlx-synchronize-api are0.32.3
context, not installed0.31.2 qualification. Apple M4/M5 research and llama-bench
have other devices/boundaries. mlx-execution supports respecting original
scalar/default-stream completion; compile, async, custom-kernel and API changes
are rejected in this immutable task. Versioned0.31.2 implementation references
are source context, not observed fused dispatch. Its linked M4 primitives use
external unpublished artifact_refs; none was replayed or transferred as M2 ASR
correctness, timing or noise attribution. mlx-cache-lifecycle supplies request-
ownership caution only: MLX-LM0.31.3 rotating merge/extract and M4 cache probes
are different paths. Fresh original ASR Session/new_caches govern this run;
reuse, rotation, merge and keep-policy changes are rejected.

growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE. Its B200 cuDNN/cuBLAS
bounded growing-window first-touch mechanism was not reproduced on M2 ASR.
Its warning to prewarm every arm is a methodological analogy followed exactly;
it does not establish first-touch causality or transfer the B2002.8x result.
No recipe edit/draft is justified or permitted here. Actual owner-required MSL
execution remains unfulfilled by this read-only task. Source/graph/common
optimization coverage remains open; no scientific saturation or target delivery
is claimed. Manager-owned legal source work retains its separate requirements.

## Independent quality and complete semantic review

Separate unchanged registered `python -m enginetailor.models.qwen3_asr.gate
--variant=candidate` printed GATE PASS:134/135=99.259259%,
zh27/27=100%, en107/108=99.074074%. The warmup and both measured repeat scores
match. The sole qwen-en teacher step0 mismatch is unchanged from the prior
control source. Separate `--variant=candidate --control` printed CONTROL PASS:
corrupted actual predictions0/135 were rejected by the original scorer.
No threshold, judge or oracle changed. gate.log/control.log retain exact results.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, configured suite/
snapshot, baseline67687ff/public, unchanged candidate67687ff/candidate, and
frozen original-output. Only candidate answers ran; originals were verified and
copied, never regenerated. I read ALL six complete decoded/raw pairs, tokens,
EOS and readability. Named reviewer `Codex worker /root, task/asr-m2-aa-position-balanced`.
All six are identical, EOS-complete, with zero replacements/unexpected controls.
Full excerpts and independent case reasoning are in semantic/review.json;
trusted --check-review printed SEMANTIC REVIEW ACCEPTED.

| Case | Verdict | Complete-pair reasoning |
|---|---|---|
| qwen-zh | identical | The complete utterance keeps the qualifier almost and the claim that trading stalled; the ending and punctuation match, with no added or omitted material. |
| funasr-zh | identical | The full invitation preserves Damo Academy, its offered speech-recognition model and the invitation to experience it; no institution, model or action changes. |
| wenet-aishell-zh | identical | The complete Guangzhou real-estate intermediary association analysis statement preserves the named association and original phrasing exactly. |
| qwen-en | identical | The entire passage preserves the listening chronology, the disfluency but and, the negation about solo-music success, and the later success writing for others. No clause is dropped or contradicted. |
| whisper-jfk-en | identical | Both full sentences preserve the address to fellow Americans and both directions of the ask-not and ask-what clauses, including negation and the ending. |
| wenet-librispeech-en | identical | Both complete sentences preserve the first-great-sorrow claim and the contrast between losing cotton and losing the fantasy, hopes and dreams built around it. No contrast or ending is omitted. |

Free-running qwen-en preserves its original46-token answer while the frozen
teacher trajectory separately has45 tokens; no output shortening occurred.
Existing tokenizer-regex/deprecation warnings remain unchanged. Review proves
parity with frozen originals, not independent transcription accuracy. Receipt
hash checks bind the review, not the truth of the reviewer's semantic judgment.

## Reproduction and handoff custody

Exact expanded commands, environment and job timestamps are in commands.json.
Collector, gate and control each ran through `python -m orchestrate.lock_run
--lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <command>`.
The registered benchmark inner command is
`python runs/asr-m2-aa-position-balanced/evidence/collect.py`. The comparator
owns the same explicit Metal lock itself, without nesting. Collector outputs
are create-only; do not rerun or overwrite this fixed failed set. The audit only
recomputed existing evidence and ran no model/primitive workload.

Initial, after-collector-edit and final CPU smoke all print SMOKE PASS.
All scientific outputs are JSON/text; no tensor/profiler binary product was
generated. Existing model and audio inputs remain external, hash-bound in the
validation/suite manifests. evidence-manifest.json binds retained scientific
evidence and this finished RESULT. RESULT.md and runs/** remain uncommitted
for supervisor archival. The terminal worker_handoff command is
`python -m orchestrate.campaign.worker_handoff --slug asr-m2-aa-position-balanced`;
its receipt remains in evidence/handoff.log. Supervisor independent verification
and archive remain its authority; this worker does not advance campaign state.

Task started2026-10-07T18:20:15Z; collection closed18:54:52Z; report written
2026-10-07T19:04:48.073310+00:00. Complete within45minutes
and before the absolute2026-10-07T21:45:56Z deadline. Reopening requires the
manager-owned prospective apparatus decision and a separately bounded task.
No self-dispatch, unchanged redraw, threshold relaxation, source admission or
performance acceptance follows this measured STOP.

TASK-DONE asr-m2-aa-position-balanced

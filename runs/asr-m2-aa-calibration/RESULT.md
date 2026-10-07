---
slug: asr-m2-aa-calibration
verdict: STOP
gate: PASS
control: PASS
semantic_review: PASS
smoke: PASS
calibration_status: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1566.5460223535179
metric_after: 1638.3412647453301
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: asr-m2-aa-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Same-source A/A rejected all three prospective calibration criteria; gate, control and complete frozen-output review passed; no optimization gain or source integration.
direction_evidence: RESULT.md,runs/asr-m2-aa-calibration/analysis.json,runs/asr-m2-aa-calibration/collection-complete.json,runs/asr-m2-aa-calibration/gate.json,runs/asr-m2-aa-calibration/control.json,runs/asr-m2-aa-calibration/semantic/receipt.json,runs/asr-m2-aa-calibration/semantic/review.json,runs/asr-m2-aa-calibration/semantic-review-check.log
direction_reopen_trigger: A separately registered bounded calibration task with a prospectively reviewed causal measurement change; retain this set and the fixed model, suite, oracle and original-output corpus.
summary: Forty valid same-source serial arms; A/A calibration FAIL, numerical and semantic correctness PASS, unchanged HEAD; STOP without a gain claim.
---

# RESULT: ASR M2 A/A calibration

The valid immutable ten-quartet A/A set **failed calibration**. Numerical gate,
corrupt control, complete semantic review and CPU smoke passed. This is a
measurement STOP, not a correctness failure or dependency blocker. There is no
optimization candidate or performance-gain claim. `default_on=false`,
`strategic_merge=false`; no source is eligible for integration.

## Contract and source custody

Branch `task/asr-m2-aa-calibration`; dispatch base and final HEAD both
`67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`. Zero source candidates, tracked edits and commits. TASK explicitly
requires unchanged HEAD and forbids source/recipe/environment/suite/oracle/
benchmark/original-output edits or commits. Therefore no worker-source commit
is applicable. RESULT.md and runs evidence remain uncommitted. No downloads,
package changes, host-setting changes or next-task dispatch occurred.

Model Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, one Apple M2 Metal
GPU with 17179869184 bytes unified memory. Workload
`offline-asr-b1-zh3-en3-o256`: six fixed real clips, three Chinese and three
English, batch/concurrency one, supplied language hints, empty context, greedy,
max 256 new tokens, checkpoint EOS 151643/151645, fresh request KV. The numerical
benchmark uses frozen official trajectories. Free-running semantic originals
are a separate corpus: e.g. qwen-en numerical trajectory has 45 tokens, whereas
both frozen original and candidate semantic outputs have 46. Neither corpus was
replaced or regenerated.

Numerical oracle SHA256 `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite SHA256
`fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`; snapshot manifest SHA256
`c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`. Compiled task SHA256
`9b68b5b7a7250a81d8ab4e5c929de7190af615aa4439cc68f442d4c4fb6fce9d`. Source/contract bindings are
retained in the collection plan, environment, every arm receipt and completion
record.

## Five-step decision record

1. **Memory:** consulted `growing-window-ramp-cost-is-first-touch`. Transfer
   HELD as measurement discipline: each arm performs one untimed pass over the
   whole actual six-case trajectory and its distinct shapes before timing.
   This task does not compare cold/warm paths or prove a Metal first-touch
   mechanism. Prior A/A experience reinforced preserving failed control data
   and prospective boundaries. No recipe source draft.
2. **Evidence:** task-cited stock synchronized phase shares are decode
   66.1703%, encoder plus LM prefill 32.4377%, preparation 1.3920%. These are
   phase shares, not kernel attribution or measured recoverable savings. The
   current trusted five-repeat baseline is below. Public/candidate builders
   share the same unoptimized loader on this seed.
3. **Hypothesis:** same source/variant with whole-trajectory warmup should
   produce a neutral paired A/A ratio within the exact registered overall and
   per-case boundaries.
4. **Try:** one five-repeat baseline, then forty fresh bounded serial
   processes; even quartets ABBA, odd quartets BAAB. Every arm invokes
   `python -m enginetailor.models.qwen3_asr.bench --variant=candidate --repeats=1`.
   Trusted benchmark owns a full-suite warmup and numerical trajectory checks.
   No redraw, trimming, discarded sample, optional stopping or concurrent load.
5. **Judge:** exact n10 paired log estimator, df9 Student-t and per-case
   medians reject all three calibration requirements. Gate/control and the
   complete semantic comparison pass independently. Record STOP / TESTED_STOP /
   MEASURED_STOP, retain everything and make no gain claim.

## Calibration decision

Current stock baseline, one process with five repetitions and trusted per-case
median/equal-language geometric mean: **1160.9029055102537 ms**.
All forty arms completed with exit zero. A-label geometric mean
**1566.5460223535179 ms**, B-label geometric mean
**1638.3412647453301 ms**. Front-matter before/after
fields refer only to these A/A labels, not different implementations or a gain.

For each quartet,
`log_ratio = mean(log(two B primary observations)) - mean(log(two A primary observations))`.
Mean of ten log ratios: `0.0448110959916753`; sample SD
`0.045931824605709937`; SE `0.01452491828414088`.
n=10, df=9, critical t=`1.8331129326536335`.

| Prospective requirement | Observed | Decision |
|---|---|---|
| 90% two-sided log interval contains 0 | [0.018185280439279427, 0.071436911544071169] | FAIL |
| Absolute geometric mean ratio deviation <= 0.03 | B/A=1.0458302797155936; deviation=0.045830279715593614 | FAIL |
| Every case median B/A in [1/1.03, 1.03] | qwen-zh, qwen-en, whisper-jfk-en violate bounds | FAIL |

90% ratio interval **[1.0183516395505743,
1.0740503883832335]**. One-sided 95% upper log bound
`0.071436911544071169`, upper ratio bound
`1.0740503883832335`. Interval excludes neutrality;
overall ratio deviation is **4.5830279715593614%**; three case ratios fail.
These are the precise calibration blockers; a causal host mechanism is unknown.

Per-case ratio is median(all twenty B latencies) / median(all twenty A latencies).
Bounds: [0.970873786407767, 1.03]. All samples are retained.

| Case | Median A ms | Median B ms | Median B/A | Bound result |
|---|---:|---:|---:|---|
| qwen-zh | 866.5207494632341 | 1082.8446460072882 | 1.2496465280006923 | FAIL |
| funasr-zh | 1041.5246249758638 | 1066.5256459615193 | 1.0240042533667746 | PASS |
| wenet-aishell-zh | 726.41862498130649 | 733.76795853255317 | 1.0101172151959015 | PASS |
| qwen-en | 3498.526020499412 | 3388.8697920483537 | 0.96865644908497639 | FAIL |
| whisper-jfk-en | 2377.3035620688461 | 2456.693833519239 | 1.0333950921191164 | FAIL |
| wenet-librispeech-en | 2753.526791522745 | 2769.331771065481 | 1.0057399040355788 | PASS |

Columns 0–3 preserve physical position and the labels specified by order.

| Quartet | Order | Position 0 ms | Position 1 ms | Position 2 ms | Position 3 ms | Log B/A | B/A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ABBA | 1193.7098457696097 | 1287.8875488407264 | 1693.9817047576369 | 1658.012125016362 | 0.048699884148575734 | 1.0499052102569753 |
| 1 | BAAB | 1833.5400196052462 | 1645.6469996819369 | 1549.715804349908 | 1586.435477691281 | 0.065766507474677383 | 1.0679773233291165 |
| 2 | ABBA | 1573.9586273188238 | 1632.8323910328413 | 1907.8891164153583 | 1628.3647801615975 | 0.097571726389321434 | 1.102490516391418 |
| 3 | BAAB | 1558.1904860984137 | 1618.9128909860108 | 1562.0287827577795 | 1543.8509274146779 | -0.024967623306486608 | 0.97534148984962499 |
| 4 | ABBA | 1577.3242787082822 | 1826.9051095504788 | 1634.0386618629886 | 1600.5399571203257 | 0.08380351637240846 | 1.0874152135313226 |
| 5 | BAAB | 1528.9152727711603 | 1625.7979627097252 | 1514.3793594381057 | 1656.8540687861275 | 0.014237368217964175 | 1.0143392022538062 |
| 6 | ABBA | 1610.040005627792 | 1590.0471858450476 | 1571.4809460596889 | 1536.8729144957122 | 0.0048866705041765712 | 1.0048986297508486 |
| 7 | BAAB | 1658.2621183347992 | 1549.6169242029332 | 1679.6171716023398 | 1596.3818579337624 | 0.0084681094787377731 | 1.0085040653388684 |
| 8 | ABBA | 1501.1664429926261 | 1669.0653321068435 | 1768.4172336301417 | 1553.2200578724246 | 0.11788802467707349 | 1.1251181188487589 |
| 9 | BAAB | 1574.4331406983863 | 1608.2933141690664 | 1613.2633746945057 | 1756.0217598548061 | 0.031756775960304573 | 1.0322664027647468 |

## Environment, timing, memory and anomalies

Python 3.12.14 (main, Aug 25 2026, 13:50:33) [Clang 22.1.3 ]; executable `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv/bin/python`; macOS 15.7.3, arm64.
Packages: mlx=0.31.2, mlx-metal=0.31.2, torch=2.12.1, transformers=4.57.6, qwen-asr=0.0.6, numpy=2.4.3, soundfile=0.14.0.

Metal/MPS availability true, CUDA availability false on this Apple box.
Dispatch-leased `CUDA_VISIBLE_DEVICES=0` preserved. Fixed model path:
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`.
No alternative device was selected.

All benchmark and gate/control model loads used `orchestrate.lock_run` holding
`/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Collection held
one lock around all serial processes; gate/control acquired it separately.
Trusted main semantic_compare.py acquired the same lock itself using
`ENGINETAILOR_ACCELERATOR_LOCK`; no nested lock. Exact commands, UTC starts,
elapsed times, exit codes and observations are in receipts.

Collection elapsed **1540.0029616670217 seconds**, including
baseline/preflight. Forty arm processes total **1469.2059029579395
seconds**. Task started 2026-10-07T10:08:47+00:00, report time 2026-10-07T10:43:41.258471+00:00,
elapsed 2094.258 seconds, within the 60-minute budget and campaign deadline.
Peak measured MLX memory **4307249672 bytes**, max arm maximum
resident set size **2689744896 bytes**, max OS peak
memory footprint **7008793792 bytes**. These are distinct counters; raw
`/usr/bin/time -l` output is retained.

Every case preparation/TTFT/decode/full-request latency sample and prediction is
saved in the arm JSONs. analysis.json additionally retains all primary samples,
full-precision log/ratio values, twenty-sample label/case medians for each phase,
elapsed times, memory and before/after-arm power/thermal records.

Observed primary range **1193.7098457696097 to
1907.8891164153583 ms**. Stock baseline is lower than later
arms despite unchanged source. This is absolute drift/variation, not a speedup.
Before/after-arm observations consistently report AC power, 100% charged battery
and no recorded thermal/performance warning. Temperature and instantaneous GPU
frequency were not measured; absence of a warning does not prove absence of
throttling. Source of the label-associated discrepancy is unknown. Environment
probe emitted an mx.metal.device_info deprecation warning. Transformers also
emitted its tokenizer regex warning in model/review logs; the frozen tokenizer,
prompt IDs and outputs were left unchanged and validated by trusted commands.
No environment or oracle adjustment was made in response. All logs and samples
remain intact.

## Correctness and complete-output review

CPU smoke first and last: **SMOKE PASS**. Numerical command
`python -m enginetailor.models.qwen3_asr.gate --variant=candidate`:
**GATE PASS**, overall 134/135 (99.259259259259%),
Chinese 27/27
(100.000000000000%), English
107/108
(99.074074074074%). Sole mismatch: qwen-en
teacher-forced step 0. Every registered aggregate language threshold passes;
no additional per-case 98% threshold was substituted.

Corrupt command
`python -m enginetailor.models.qwen3_asr.gate --variant=candidate --control`:
**CONTROL PASS**, corrupted quality 0/135. The unchanged scorer rejects it;
`passed=false` is the expected corrupted prediction outcome.

Trusted main semantic comparison: runtime qwen3-asr-mlx, baseline `67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b` /
public, candidate same commit / candidate, fixed main suite, local snapshot,
and pinned `ENGINETAILOR_SEMANTIC_REFERENCE`. Frozen original bytes were copied,
not regenerated or overwritten. Collection receipt completed and CPU-only
`--check-review` printed **SEMANTIC REVIEW ACCEPTED**. Trusted collector SHA256
`d8c58bab93dd5e7c36608c0fe1c981d8b30216cace4aa8dbf8e094a63c437369`; pairs SHA256 `d91575247a6445e91d649736ad0806c878a84ca4138e4acae6397da09de37072`;
copied original SHA256 `b1b567eceab5489554cbe4909952ab242ba1ffcf7a3347001449d98e90834f41`. Receipt validation
proves binding and review coverage; semantic judgments belong to the reviewer.

Reviewer: **Codex worker asr-m2-aa-calibration (/root)**. Read all complete original/candidate
transcripts and raw decoded text. All six outputs are identical and finish at
EOS. No changed-answer excerpts are needed. No changed meaning, contradiction,
omission, unreadability or damaging truncation was found. Any original ASR error
remains unchanged and is not an optimization regression.

| Case | Verdict | Recorded reasoning |
|---|---|---|
| qwen-zh | identical / PASS | Both complete transcripts state that trading nearly stagnated. The same words, degree and punctuation are preserved, with EOS and no omitted or added material. |
| funasr-zh | identical / PASS | Both complete transcripts invite listeners to try the speech-recognition model released by Damo Academy. The institution, invitation and model description are identical; no added claim or truncation. |
| wenet-aishell-zh | identical / PASS | Both complete transcripts retain the same Guangzhou real-estate intermediary association analysis phrase. The original short fragment is unchanged; the candidate neither repairs nor damages the baseline. |
| qwen-en | identical / PASS | Read both full conversational transcripts. Fillers, the negation about the musician not yet being big, the solo-music outcome and later success writing for other people are identical. The original awkward but-and wording is unchanged, with no omission or new contradiction. |
| whisper-jfk-en | identical / PASS | Read both full JFK passages. The ask-not contrast, country-to-citizen and citizen-to-country directions, address to fellow Americans and final sentence are identical. Negation is preserved and both finish at EOS without truncation. |
| wenet-librispeech-en | identical / PASS | Read both full passages. The first great sorrow, the not-so-much contrast with loss of cotton, and the fantasy, hopes and dreams built around it are identical. Any original recognition error remains unchanged; no new claim, omission or truncation. |

## Raw evidence and reproduction

All paths below are under `runs/asr-m2-aa-calibration/`:

- `collect.py`, `collection-plan.json`, `environment.json`, `collection.log`,
  `collection-complete.json`: fixed serial plan and source/contract bindings.
- `baseline-five-repeat.json/.log/-receipt.json`: one five-repeat baseline.
- Every `arm-<quartet>-<position>-<label>.json/.log/-receipt.json`: all forty
  measured arms, order, primary/case samples, predictions, process timing,
  source binding and power/thermal observations.
- `analyze.py`, `analysis.json`, `analysis.log`: exact prospective estimator,
  all full-precision ratios, raw samples, phase medians, anomalies and decision.
- `run_checks.py`, `check-receipts.json`, `checks.log`, `gate.json/.log/-receipt.json`,
  `control.json/.log/-receipt.json`, `smoke-before.log`, `smoke-after.log/-receipt.json`:
  trusted terminal checks. `write_result.py` reproduces this report from them.
- `semantic/`: immutable frozen original copy, candidate outputs, complete
  pairs, request/receipt and named review; `semantic-collection.log/-receipt.json`
  and `semantic-review-check.log` retain collection and validation output.

The collector is create-only. Do not rerun it against this evidence directory
or redraw the failed set. Reopening requires a separately registered bounded
calibration with a prospective causal measurement change that passes its own
fixed control set; do not rescue this record by trimming, relaxed bands or
post-hoc reaggregation. No source integration, gain claim, recipe draft or
self-dispatch.

TASK-DONE asr-m2-aa-calibration

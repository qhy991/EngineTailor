---
slug: asr-m2-op-head-consumer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: complete_output_head_consumer_latency_ms
metric_before: 28.2159323125
metric_after: 28.2159323125
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE
direction_id: asr-m2-op-head-consumer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Completed unchanged-source head consumer diagnostic; all outputs exact but 7 of 12 local neutrality bands failed, so no stable local latency or gain is admitted.
direction_evidence: RESULT.md,runs/asr-m2-op-head-consumer/evidence/capture.json,runs/asr-m2-op-head-consumer/evidence/analysis.json,runs/asr-m2-op-head-consumer/evidence/collection-audit.json,runs/asr-m2-op-head-consumer/evidence/NATIVE-REVIEW.md,runs/asr-m2-op-head-consumer/semantic/receipt.json
direction_reopen_trigger: Manager may register one new bounded TM8/BM4 mapping experiment and its prospective control from these complete-consumer observations; require exact full-output correctness and valid local stability before any local gain claim, then separate E2E and independent confirmation for integration.
integration_policy: archive_only
local_control: FAIL
incomplete_requirements: none
summary: All 12 real captures and 4224 complete native calls are exact; fixed local control fails 7 state bands; fresh gate, corrupt control and six complete semantic judgments pass; unchanged source remains default.
---

# Completed native output-head diagnostic

**STOP / defaultOFF / archive_only.** This bounded measurement task is complete.
There is no source candidate, optimization delta, accepted performance gain, or
integration nomination. The numerical/semantic quality chain passes, while the
new head-scope eight-call block control fails its unchanged per-state criterion.
This is not evidence that the future mapping is impossible or that the campaign
is saturated. It does not change any previous failed or incomplete control.

HEAD and index remain at immutable dispatch `5be0df6839ed6bceebcf290a5d40d73a1602598c` on
`task/asr-m2-op-head-consumer`. No tracked source, oracle, gate, suite, frozen
originals, dependency, Wiki, or environment was edited. The compiled contract
declares `change_class: measurement` and `source_change_paths: []`; TASK explicitly
forbids source and empty commits. Accordingly **no commit was made**. RESULT and
all runs artifacts remain uncommitted for the supervisor; evidence scripts are
task-local artifacts rather than maintained runtime source.

## Decision protocol and scope

**Memory → evidence.** Read the actual compiled contract before TASK, campaign
OBJECTIVE/PLAN, manager native GEMV review and hashes, historical actual-path
profile RESULT/analysis, recipe index, and both declared recipes. The old profile
counts 6 prefill and 129 decode tied-head calls, and 72–76% decode share of observed
request sums; it does not isolate the complete head or establish device time.
The current ASR source is byte-identical to that profile's source. Prior MLP and
whole-request failed controls remain preserved. Eight-call arithmetic blocks for
this new head scope were fixed by the manager before dispatch, not selected after
seeing this data. Memory guidance was used for protocol and handoff discipline;
fresh files and receipts determine this result.

**Hypothesis.** Actual final-hidden captures can reproduce the complete native
norm/head/full-logits/argmax consumer exactly, and the fixed eight-call arrangement
can be tested for same-source neutrality. A future TM8/BM4/TG128 mapping may trade
fewer repeated input loads for more live accumulators than native TM4/BM8/TG256;
no speed sign is assumed, and no mapping is implemented in this task.

**Try.** Reuse the original installed modules and selected stock source. Run all
six complete official trajectories once with bounded capture observers, prove
12 complete replays, then execute exactly 528 blocks / 4224 calls, including
384 warmup and 3840 measured calls. Run fresh registered quality and canonical
frozen-original collection. No extra pilot, redraw, trim, discarded sample,
normalization, precision change, shortlist, or argmax-only substitute was used.

**Judge.** Capture/replay and every timed output are exact. Aggregate neutrality
and confidence interval criteria pass; seven per-state bands fail. Preserve all
rows and conclude STOP with descriptive completed walls only. No stable local
speed, end-to-end gain, DRAM ceiling, or recoverable bandwidth is established.

## Exact target, real states and custody

Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2
`applegpu_g14g`, 17179869184 unified-memory bytes, macOS 15.7.3. Installed versions:
MLX/MLX-Metal 0.31.2, Torch 2.12.1, Transformers 4.57.6, qwen-asr 0.0.6,
NumPy 2.4.3. The required existing venv and checkpoint were used, with only
dispatch-owned `CUDA_VISIBLE_DEVICES=0`. `environment.json` records actual paths,
device and process identity. Every model command used the shared
`/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; collect/gate/control
used `orchestrate.lock_run`, and canonical semantic collection owned its own lock.
No nested lock, parallel model residency, package installation, system tuning,
unrelated-app termination or remote work occurred.

The workload is unchanged: six real clips in suite order (zh3/en3), batch one,
supplied language hint, empty context, greedy generation, max 256, EOS
151643/151645, fresh request KV, and frozen official teacher trajectories.
`capture.json` retains all 135 official-trajectory predictions scored by the
original `gate.score`: 134/135, zh27/27 and en107/108. It records audio URI/hash,
prompt IDs, suite/oracle/model identities and all 12 prefill/first-decode states.
The official trajectory is distinct from the frozen free-running semantic corpus.

Each original last-row input is `[1,1,2048]` BF16 and each captured full head output
is `[1,1,151936]` BF16. Snapshot observers invoke original module operations
unchanged and retain distinct `copy.copy` wrappers. Same-itemsize CPU uint16 views
and DLPack expose original BF16 storage bits; no numeric FP32 export is labeled
BF16. `reuse-binding.json` and `observer-source-hashes.json` bind reused observer
and snapshot proofs to pinned source and the installed header; `prechecks.json`
adds fresh real-array bit roundtrips, wrapper-mutation checks, actual pointers
and strides, and all-logit/scalar exact replay. Original retained input views,
not restored contiguous approximations, are timed. `postchecks.json` proves
input bits/backing/layout and captured original logits remain unchanged afterward.

`external-objects.json` names 12 external NPZ objects, total 3704784 bytes, with
URI, SHA256, size, producer hash and reproduction instructions. They contain
original uint16 input/logit bits and scalar predictions. Every object's hash and
shape was checked again during CPU analysis. Weights remain in the existing
checkpoint; `weight-custody.json` records its manifest and single tied embedding
owner. No additional weight artifact was saved. Full timed outputs were checked
in memory after each block; all 4224 hashes and exactness/scalar judgments are in
`output-checks.jsonl`. Those timed tensors are not separately persisted, and the
CPU audit verifies the retained hashes/records rather than reexecuting GPU work.

## Fixed measurement and complete result

For each of 12 states: four warmup blocks in ABBA order, followed by ten quartets,
even ABBA / odd BAAB. Each block contains eight serial independent complete calls.
Each call includes graph construction, original norm, complete tied head, full
logits, original argmax/item and explicit completion. Inputs are already evaluated;
every call synchronizes. Eight full outputs are retained equally per block, then
checked and released outside timing. No metadata/export/scoring work is inside
the timed callable. `local-plan.json` fixes this boundary and lifetime. A and B
invoke exactly the same callable, input and weights; they are labels, not versions.

All 528 block arithmetic means recompute from all 4224 individual times.
`calls.jsonl`, `blocks.jsonl` and `output-checks.jsonl` retain the full set, including
all warmups, state/source labels, quartet/order/position, predictions and times.
`collection-audit.json` verifies exact counts, order, means, hashes and scalar
parity. Peak recorded MLX memory was 4698463496 bytes.

For each state/quartet, compute mean(log B block means) − mean(log A block means),
then average equally across the 12 states for each q. With n10, df9 and
t=1.8331129326536335, mean±t·SD/√10 gives:

- Mean log B/A: `0.009494911954955098`.
- B/A: **1.009540131637**; aggregate 3% band passes.
- 90% log interval: `[-0.049684076144886895, 0.0686739000547971]`;
  contains zero. Ratio interval: `[0.9515299880426958, 1.0710868708219548]`.
- Per-state band: **5 pass / 7 fail**; all criteria are conjunctive, so control FAIL.

The exact primary metric is `complete_output_head_consumer_latency_ms`, L1.
The pooled measured native block median is **28.215932313 ms**. Required before
and after fields both contain that same native datum. It is a descriptive summary
of this completed, unstable control; it is not an A/B source improvement.

| State | A median [min,max] ms | B median [min,max] ms | Median B/A | 3% band |
|---|---:|---:|---:|---|
| qwen-zh-prefill | 25.236094 [20.344833,34.325208] | 24.687023 [19.505109,35.701719] | 0.978242654 | PASS |
| qwen-zh-firstdecode | 27.978271 [21.772292,41.640068] | 26.437719 [22.255479,35.643911] | 0.944937559 | FAIL |
| funasr-zh-prefill | 24.973396 [10.112313,39.793687] | 25.941787 [10.179974,88.709885] | 1.038776895 | FAIL |
| funasr-zh-firstdecode | 28.030794 [25.920948,32.978229] | 28.689135 [26.057177,33.781531] | 1.023486360 | PASS |
| wenet-aishell-zh-prefill | 27.929213 [23.604453,34.987151] | 27.899568 [24.997891,32.364396] | 0.998938542 | PASS |
| wenet-aishell-zh-firstdecode | 13.668982 [9.418448,82.024558] | 16.739513 [9.272307,72.605573] | 1.224634960 | FAIL |
| qwen-en-prefill | 25.295940 [10.354135,33.291224] | 26.064813 [10.225526,129.161120] | 1.030395095 | FAIL |
| qwen-en-firstdecode | 13.526450 [10.582052,87.162891] | 17.901651 [11.338333,243.341036] | 1.323455191 | FAIL |
| whisper-jfk-en-prefill | 34.687656 [24.904609,46.472057] | 32.739635 [24.490823,40.756932] | 0.943841091 | FAIL |
| whisper-jfk-en-firstdecode | 33.102750 [14.748958,135.369287] | 33.243703 [17.052865,42.058563] | 1.004258047 | PASS |
| wenet-librispeech-en-prefill | 36.668552 [20.093177,58.153297] | 35.689287 [22.060589,42.899349] | 0.973294126 | PASS |
| wenet-librispeech-en-firstdecode | 31.575326 [13.696844,138.718437] | 29.438615 [13.523115,54.280823] | 0.932329728 | FAIL |

These are completed host walls, including host/queue/sync effects. They are not
pure GPU time or an additive request share. Logical 622329856-byte head payload
does not measure actual DRAM traffic; no payload/wall roofline or saved-work claim
is made. The cause of the variation was not isolated, and no failed sample is removed.

## Native dispatch and the bounded future mechanism

Actual installed `Embedding.as_linear` is `x @ weight.T`; the tied weight is
`[151936,2048]`, strides `[2048,1]`, and its transpose has strides `[1,2048]` and
the same pointer. The original head already applies last-row normalization, so
there is no full-prompt logits computation to remove. Prefill singleton leading
strides retain prompt backing; decode is `[2048,2048,1]`. Exact per-state layouts
are preserved in capture/precheck files and explained in `NATIVE-REVIEW.md`.

Pinned MLX `68cf2fddd8de5edd8ab3d926391772b2e2cedad8` native source, verified against
manager hashes, conditionally selects non-transposed GEMV for this M1/N151936/K2048
layout: BM8/BN1/SM1/SN32/TM4/TN4, TG256, 32 outputs per group, K128 schedule.
The evidence is source routing plus installed Python/version/layout observations;
there is no trace, binary instruction proof or independently verified binary-source
mapping. The CUDA file from the manager inventory is explicitly excluded.

The prospective TM8/BM4/TG128 mechanism keeps all 32 output rows/group and K128,
all vocabulary logits, FP32 accumulation structure and BF16 output seams. More
reuse across rows may reduce repeated input-fragment work but increases live
per-thread accumulators and can hurt throughput or spill. Head weight extent
remains unchanged. No geometry variant or geometry benchmark was authored.
The failed control blocks a stable local claim; it does not prove this mapping
cannot help. A manager-owned new task must specify correctness and stability
before implementation; any integration still needs E2E and independent evidence.

## Actual skill and recipe use

Read installed `metal-kernelwiki/SKILL.md`, knowledge README and optimization
workflow. Queried `GEMV output head --limit 3`; retrieved `gemm-moe`, `measurement`,
`msl-programming`, `msl-optimization`, and `msl-matrix`, all with `--follow-sources`.
Observed Wiki revision `3187b040f81d98873446cd7e9a8e1ea919eb802a`, unchanged.
`wiki-retrieval.json` and `wiki-*.txt` preserve commands, full outputs and hashes;
`wiki-applicability.json` retains page/source IDs, versions and evidence classes.
Relevant IDs include `mlx-splitk-pr`, `mlx-eval-api`, `mlx-synchronize-api`,
`mlx-custom-metal-guide-0312`, `mlx-msl-unary-v0312`, and the registered Steel/MSL sources.
Documented/source-reported mechanisms and experimental tradeoffs guide inspection;
M4 local experiments, M5/NAX, CUDA/SASS and quantization results do not transfer
performance or numerical conclusions to this M2 target.

- `single-launch-bytes-set-the-bandwidth-roofline=HELD`: retain its diagnostic
  discipline, not its CUDA numbers. Actual traffic and size-specific attainable
  bandwidth are absent, so payload cannot establish headroom; complete consumer
  walls and the failed local control remain the bounded evidence.
- `vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE`: this head is
  one tied projection, with no multiple sibling head projections over a shared
  input to concatenate. Its requirement to inspect the incumbent helped the
  source review, but the recipe's actual reshape precondition does not hold.

No generalizable new causal hardware result is established, so no recipe or live
variant was added. The two CPU custody-preparation errors were checker mistakes
(basename collision, then expecting supplemental review files in a narrower
historical freeze), corrected using exact paths and explicit coverage in
`reuse-binding.json`. They did not restart or alter any model collection.

## Fresh quality and full semantic review

CPU smoke first and last: PASS. Oracle guard: PASS. Fresh exact registered
`python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: **GATE PASS**,
134/135 (99.259259%), zh27/27 and en107/108. The single disagreement is qwen-en
teacher step 0. Fresh same command plus `--control`: **CONTROL PASS**, 0/135
corrupted predictions accepted. Complete stdout and actual command/exit receipts
are in `gate.log`, `control.log`, and `quality-commands.json`. The capture's
quality score and these fresh canonical receipts are separate evidence layers.

Canonical trusted `semantic_compare.py` collected against THIS campaign's frozen
original-output, baseline/public and exact unchanged dispatch candidate/candidate.
Originals were reused with exact hashes and never regenerated. All six complete
decoded/raw transcripts, tokens and stopping boundaries were reviewed; all are
identical. `semantic/pairs.md` and `pairs.json` retain full pairs. Reviewer:
Codex /root worker asr-m2-op-head-consumer. The judgments below concern introduced
regression; original ASR truth is not independently certified.

- **qwen-zh — identical**: Both complete utterances preserve the qualification 几乎 and the emphasis 甚至: transactions nearly stagnate. There is no new absolute claim, omitted qualifier, added content or changed ending.
- **funasr-zh — identical**: The complete invitation to try the speech recognition model released by 达摩院 is identical. The institution, invitation, model type and sentence ending are preserved without additions or omissions.
- **wenet-aishell-zh — identical**: The full short attribution to 广州市房地产中介协会 followed by 分析 is unchanged. Its fragmentary wording is already present in the original; the candidate introduces no new truncation or entity substitution.
- **qwen-en — identical**: Read both entire transcripts, including the opening Uh huh and Oh yeah, the timing of becoming a listener, the negative assessment of solo success, and the contrasting success writing for others. All clauses, negations and the awkward original but and phrase remain identical; no new contradiction, omission or damage occurs. Both greedy outputs have 46 tokens and the same EOS, separate from the 45-token official teacher trajectory.
- **whisper-jfk-en — identical**: Both complete clauses preserve the appeal to fellow Americans, ask not about what the country does for you, and the converse question about what you do for the country. Negation and agent roles are unchanged, with neither clause dropped.
- **wenet-librispeech-en — identical**: Both complete sentences preserve the first great sorrow and the contrast between cotton itself and the fantasy, hopes and dreams built around it. The negation not so much and the final clause are intact; no added interpretation or truncation appears.

The trusted canonical `--check-review` prints **SEMANTIC REVIEW ACCEPTED**;
`semantic-check-command.json` records the real command and exit. Source/model/
suite/audio/frozen-output hashes remain bound by the receipt. No quality receipt
from an older task was substituted. Numerical and semantic PASS do not override
the failed local timing criterion or turn this diagnostic into an optimization.

## Finalization and reproduction

Registered benchmark: `python runs/asr-m2-op-head-consumer/evidence/collect.py`,
through `python -m orchestrate.lock_run --lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock --`.
Use the existing pinned environment, checkpoint and exact dispatch source.
The collector refuses existing raw/external artifacts; do not resume or redraw
this terminal set. A new measurement needs a manager-authorized, separately
identified contract and artifact destination. `quality.py` records exact fresh
gate/control/semantic commands; canonical semantic collection owns its lock.

All required diagnostic work completed before the 25-minute cutoff, leaving the
reserved quality/report/handoff window intact. All owned model processes exited.
No required task evidence is incomplete. Missing instruction/DRAM attribution and
unqualified E2E performance are stated evidence boundaries, not claimed results.

The complete report is prepared privately before its terminal marker is published.
Finalization invokes the canonical worker_handoff with actual stdout saved to
`evidence/worker-handoff.log`, then `final_audit.py` in the same uninterrupted
execution. `evidence/completion-audit.json` is the actual post-handoff audit of
required files, unchanged source/index, all counts, quality, custody, process
closure, timing deadline and incomplete flags. Independent supervisor verification
and archival remain the manager's subsequent lifecycle responsibility.

TASK-DONE asr-m2-op-head-consumer

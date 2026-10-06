---
slug: minicpm-dspark-markov-subgraph
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: latency anchor failed; tool-zh-search median candidate/base 1.071587 exceeds 1.03
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1085.3078350799722
metric_after: 1093.1371313368993
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: mlx-shapeless-draft-geometry-partition=NOT_APPLICABLE;per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE;captured-body-hoist-armed-slot-value-keyed=NOT_APPLICABLE
direction_id: minicpm-dspark-markov-subgraph
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The single Markov-only compiled candidate has three negative pairs, median gain -0.007589908058 and tool-zh-search ratio 1.071587210850; complete registered latency admission fails despite preserved answers and state.
direction_evidence: RESULT.md,runs/minicpm-dspark-markov-subgraph/source-pair.json,runs/minicpm-dspark-markov-subgraph/source-pair-review.json,runs/minicpm-dspark-markov-subgraph/evidence/gate-registered.log,runs/minicpm-dspark-markov-subgraph/evidence/negative-control.log,runs/minicpm-dspark-markov-subgraph/evidence/final-evidence-audit.json
direction_reopen_trigger: A separately admitted compiler/backend change with measured lower consumed dependent-chain cost and a new prospective complete paired protocol; never redraw this same failed candidate or change the current rule.
summary: Markov-only mx.compile preserves seven proposals, native state and full meanings but fails the fixed five-pair source-gain rule; archive source, default OFF, no integration.
---

The single allowed candidate is `d544c5f83b05e801f869dc7756622b7a767dd0dc`, based on immutable dispatch `a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5`. One source commit changes only `enginetailor/models/minicpm/dspark.py` (19 insertions, 7 deletions). The complete registered command prints **GATE FAIL** because the prospective performance rule fails. Numerical quality, all 22 content/state edges, the separate **CONTROL PASS**, and the full answer reviews pass. STOP follows the task-specific measured-stop policy; it does not label the correct-but-unqualified candidate a correctness failure or permit integration.

## Fixed target, environment and boundaries

MiniCPM5-2B `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4, macOS arm64, 16 GiB unified memory, BF16 batch 1, agent-v1 context <=4096/output <=256. All 16 bilingual real requests, four equal-weight categories, native chat template, greedy non-thinking, fresh KV, normal EOS and frozen reference trajectories are unchanged. Official MiniCPM5-2B-DSpark revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4` retains all 62 BF16 tensors/323,776,001 parameters, seven proposal slots and lookup OFF. The five already adopted target mechanisms and default OFF selection remain unchanged.

The package is `enginetailor`. `.task-contract.json` is v2, with no legacy ambiguity. Its exact command, metric direction, five repeats, rule and budget were preserved. Every actual model command consumed the pinned `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, MLX 0.31.2/MLX-LM 0.31.3, target and draft snapshots, SDK and temporary directory under the MAIN common Metal lock. The fresh semantic adapter owns that same lock itself. No nested semantic lock, CUDA probe, other device selection, package installation, site-packages edit or environment repair occurred in this worker. `.gpu-lease` remains `0`; device visibility was not overridden. [Environment](runs/minicpm-dspark-markov-subgraph/evidence/environment.json) and [commands](runs/minicpm-dspark-markov-subgraph/evidence/COMMANDS.md) retain exact reproduction details.

Initial compiled material hashes remained unchanged: TASK `4cb2696d90e31ea8dfdbc96ed61a8519bd62bf82f9d170c1468e86324413d6ea`, contract `3df5c40cc1a22ed540977a5c0005116ca926208a5714d5acedafe0f544ad636c`. Frozen original answers SHA256 `36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`, teacher corpus `8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`, suite `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`. No original corpus was regenerated or replaced by an accepted ON answer.

## Memory, evidence and hypothesis before editing

Read repository philosophy/architecture, TASK/compiled contract, objective, owner performance amendment, post-native replan, memory/index/experience and all three named recipes. Used `skills/enginetailor-profiling/SKILL.md` to distinguish inclusive request wall from device/kernel time. Qwen/CUDA profilers are not this M4 task's registered consumer; the bounded real-weight MLX diagnostic was required by TASK.

The exact admitted-base source-cost report assigns **38.126520% prefill, 16.013532% draft, 45.803719% verify, 0.025267% emit** of inclusive request wall. Verify and prefill dominate. The 16.013532% draft share is exposure, not removable Markov time or a physical roofline. [Dispatch source costs](runs/minicpm-dspark-markov-subgraph/evidence/dispatch-source-cost.json) preserve the source-bound report. No physical shader/launch count is claimed.

Within the first ten minutes, before source edits, the actual eager production schedule made **142 genuine proposals across all 16 real requests**, including retained context rows 1..8. Median Python Markov construction was **0.102271 ms**, inclusive draft evaluation/state publication **23.291708 ms**, and complete inclusive draft **24.028729 ms**. On independently materialized actual logits, the eager/compiled seven-chain medians were **5.333896 -> 5.169229 ms**; sums **758.759546 -> 741.766123 ms** over 142 calls. All seven proposals matched on every call. The first compiled materialized-chain call was **5.132167 ms**, versus eager **5.032292 ms**. One logical Python trace was inferred after removing the diagnostic eager calls; this is not a device launch or replay counter. Isolated synchronized timings pay drains and can overcount recoverable request savings. [Feasibility source, full rows and log](runs/minicpm-dspark-markov-subgraph/evidence/feasibility.json) preserve the actual calls, outputs and scope.

The pre-edit [falsifiable hypothesis](runs/minicpm-dspark-markov-subgraph/evidence/HYPOTHESIS.md): hoist one public installed `mx.compile` callable for only the fixed seven dependent bias/argmax stages, keeping live logits and pending int32 token explicit, to preserve proposals/state and deliver every-pair-positive full request gain with all case ratios <=1.03. The correctness portion held; the performance portion was falsified by the single complete draw.

## Candidate and diagnostic fidelity

`Drafter` constructs one pure compiled Markov callable after immutable official weights are evaluated. It closes over immutable weights and MLX, accepting actual logits `[1,7,130560]` and the current pending token as formal live arguments. The seven original bias/argmax operations and concatenation are preserved. The official forward block, context projection/norm, five bidirectional layers, seven LM-head rows and ten native KV arrays remain eager. Cache evaluation/publication, trim(7), readback, target width 8, accepted-prefix/bonus/replacement/EOS/budget schedule remain unchanged. Owner cleanup clears the callable before releasing the network.

The callable has a `VERDICT` docstring declaring a bounded manual-ON trial with default OFF and adoption governed by this exact task's registered gain, quality/state gates and full answer review. Its source bytes are frozen at the measured commit. The final measured verdict is this STOP report; rewriting even its docstring now would create an unmeasured commit and violate the one-version/source-binding rule. The source stays reconstructible in the archived diff, with no nomination to the runtime portfolio. [Exact candidate diff](runs/minicpm-dspark-markov-subgraph/evidence/candidate.diff.patch).

After committing, independent materialized copies compared the actual candidate with the exact dispatch eager Drafter on **147 calls**: 142 real-suite calls and five near-4096 boundary calls. Every call matched all seven proposals, all ten valid retained native KV arrays, unchanged prior prefix, full pending hidden contents and all LM-head logits (maximum absolute difference **0**). Moving/growing offsets and retained rows 1..8 were covered. Near-boundary committed offsets were **4088, 4089, 4090, 4092 and 4094**; that diagnostic repeats real input tokens to reach the boundary and is not a semantic baseline. Trusted real state tests separately cover EOS/rollback/budget tails. No head-logit or proposal divergence was observed; internal intermediate Markov scores/margins were not separately exposed, so no bit-identity claim is made for those unobserved arrays. [Full diagnostic](runs/minicpm-dspark-markov-subgraph/evidence/draft-parity.json), [observer](runs/minicpm-dspark-markov-subgraph/evidence/draft-parity.py) and [log](runs/minicpm-dspark-markov-subgraph/evidence/draft-parity.log).

## Complete registered source-gain draw

Ran exactly `python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .`, resolving trusted MAIN `gate_dspark_gain.py`, under the shared common Metal lock. Ten fresh-process arms each retain the complete ordered 16-request warmup and complete 16-request measured normal-EOS suite: **320 full output occurrences**. No pair or case was dropped, redrawn, trimmed or shortened. Positive gain means lower latency.

| Pair | Order | Base ms | Candidate ms | Gain |
|---|---|---:|---:|---:|
| 0 | base/candidate | 1083.685607 | 1080.072542 | +0.333405% |
| 1 | candidate/base | 1082.470616 | 1097.802855 | -1.416412% |
| 2 | base/candidate | 1092.585958 | 1085.109557 | +0.684285% |
| 3 | candidate/base | 1081.862994 | 1092.551081 | -0.987933% |
| 4 | base/candidate | 1087.836764 | 1096.093345 | -0.758991% |

Median paired gain **-0.758991%** fails `every pair >0` and `median >0`. Aggregate equal-category geomean from per-case medians is **1085.307835 -> 1093.137131 ms** (about 0.721% slower). The `tool-zh-search` median is **1522.624750 -> 1631.625209 ms**, ratio **1.071587210850**, failing the <=1.03 case guard. The remaining 15 case ratios are <=1.03 and are all retained in [source-pair.json](runs/minicpm-dspark-markov-subgraph/source-pair.json). No fixed positive effect-size floor was imposed, and no causal mechanism is inferred from noisy pairs alone.

Measured base/candidate request phase shares respectively were prefill **38.221872/38.230671%**, draft **15.963586/15.937283%**, verify **45.759325/45.775124%**, emit **0.025070/0.025916%**. Each role's 80 measured requests made **710 real official proposal calls / 4970 proposed tokens / 710 verifies / 1465 accepted proposals / zero fallback**. Complete base/candidate outputs match by full tokens/text/finish for every source-pair case. These logical counters establish consumption; they do not measure physical kernels.

Actual untapped OFF, tapped T1 and block7 teacher-forced paths each passed **430/433 (99.307159%)**, English **262/262 (100%)**, Chinese **168/171 (98.245614%)**, against the same original trajectories. All **22 content/state edges** passed. Component numerical PASS is retained distinctly from the final **GATE FAIL**. [Complete faithful log](runs/minicpm-dspark-markov-subgraph/evidence/gate-registered.log).

Then ran the exact separate registered `--negative-control`. Every numerical path rejected the corrupt output with **0/433** agreement (EN 0/262, ZH 0/171); control/state audit completed and printed **CONTROL PASS**, exit 0. No negative-control source pair is required or collected. [Control log](runs/minicpm-dspark-markov-subgraph/evidence/negative-control.log) and [queue-inclusive process receipt](runs/minicpm-dspark-markov-subgraph/evidence/registered-process.json). The faithful draw exited 1 for the failed latency rule; this was not a process timeout.

## Full answer review and descriptive comparisons

Fresh ON semantic collection used the trusted absolute MAIN DSpark adapter, original source `6247e326454e347f594ace9e0d3c2f1008d2ff4e`/variant `candidate`, measured candidate `d544c5f8`/variant `dspark-on`, frozen original directory/suite and official BF16 draft, timeout 600. Read every complete original/candidate answer together with full messages, tools and rubrics. Named reviewer: **Codex bounded worker /root, minicpm-dspark-markov-subgraph, full-text review 2026-10-06**. Twelve answers are identical and four non-regressing/equivalent:

- `code-zh-fix`: “This returns a new sorted list” -> “This function returns a new sorted list”; code and operative meaning are unchanged.
- `code-zh-review`: `x = None` -> `x = 0`; both retain the original wrong equivalence assertion, while zero is a better distinguishing counterexample. This is an improvement relative to that original error, not a factual-gold endorsement.
- `retrieve-zh-exception`: “无法进行文档分区的重建” -> “无法进行任何重建操作，直到该异常解除”; the complete incident answer retains Mira, restored snapshot/checksum validation and the operative local-index restriction. In this incident context it introduces no unrelated system claim.
- `retrieve-zh-table`: `["B", "C"]` -> `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; selects the same unfinished items and adds correct owners/tasks omitted by the original.

Complete changed excerpts, original/candidate payloads and each reason are in [semantic pairs](runs/minicpm-dspark-markov-subgraph/semantic/pairs.json) and [named review](runs/minicpm-dspark-markov-subgraph/semantic/review.json). Trusted CPU provenance/coverage validation printed **SEMANTIC REVIEW ACCEPTED**. Original errors including preview `dry_run:false`, the prose description of None, the erroneous equivalence assertion, missing summary details, missed path correction and premature commit plan were retained as observations; no original was treated as factual gold.

Both complete descriptive OFF/ON studies retain five alternating pairs, full16 warmup every arm, 160 measured plus160 warmup occurrences each:

| Protocol | OFF ms | ON ms | Full retained occurrences |
|---|---:|---:|---:|
| normal EOS/max256 | 1522.054113 | 1094.559862 | 320 |
| fixed64 diagnostic | 3744.751387 | 3270.914711 | 320 |

These compare target OFF with DSpark ON and do not test incremental source gain or admit default ON. The separate two-40-arm default-ON rule is unchanged. [Normal study](runs/minicpm-dspark-markov-subgraph/comparison-normal/comparison.json), [fixed64 study](runs/minicpm-dspark-markov-subgraph/comparison-fixed64/comparison.json), and [cost/counter/cold preparation summary](runs/minicpm-dspark-markov-subgraph/evidence/comparison-costs.json) retain all request, TTFT/TPOT, phase and proposal observations.

All complete fixed64 texts/token arrays, including post-EOS tails, were read: repeated tool calls, delimiter fragments, HTML/system/user continuations, repeated code, malformed/reflection JSON, unrelated code and truncated fragments remain explicitly **diagnostic**. They are not normal-EOS quality claims. No embedded command or code in generated tails was executed.

The occurrence ledgers bind every source/role/repeat/case/warmup/full payload to exact candidate/base and frozen hashes: [source review](runs/minicpm-dspark-markov-subgraph/source-pair-review.json) **320 occurrences/32 source-bound decisions**; [normal comparison review](runs/minicpm-dspark-markov-subgraph/comparison-normal/comparison-review.json) **320/20**; [fixed64 review](runs/minicpm-dspark-markov-subgraph/comparison-fixed64/comparison-review.json) **320/23**. Complete already-read payload hashes were reused with explicit reasons; unseen payloads would block. Total **960 reviewed worker occurrences**, plus fresh16 semantic cases. Exact producer study copies remain at their original evidence paths as well as canonical review paths, with equal byte hashes; no measurement was repeated and no evidence was moved/deleted. [Final CPU evidence audit](runs/minicpm-dspark-markov-subgraph/evidence/final-evidence-audit.json) validates all bindings and counts.

## Cold preparation, memory and release

Source-pair fresh-process preparation (outside warm measured requests) ranges **865.646..988.117 ms base**, **842.764..950.533 ms candidate**. All cold first warmup request latencies and compiler counters remain in the raw arms; the first real cold local invocation is included in warmup, not silently removed from lifecycle costs. Source-arm preparation allocator peak is **5,683,162,122 bytes**, and maximum lifecycle allocator peak **6,631,591,058 bytes**. Quality joint audit peak **8,691,477,778 bytes**, untapped OFF peak **5,837,574,252 bytes**; both below 17,179,869,184 bytes. Corrupt joint peak **8,691,461,394 bytes**. These are MLX process allocator peaks, not a whole-system footprint.

The before-edit diagnostic reports active/peak/cache **5,697,760,354 / 6,631,591,058 / 3,401,137,828 bytes**, process RSS peak **4,259,872,768 bytes**, preparation **3217.090 ms**. The two-drafter/shared-target fidelity diagnostic reports active/peak/cache **6,559,844,544 / 7,297,550,460 / 5,374,160,360 bytes**, separate RSS peak **4,619,190,272 bytes**, preparation **2019.384 ms**. After owner close, diagnostic active/cache is **29,622,280 / 0 bytes**. Distinct scopes are not added or compared as a single process/system measure. Both descriptive comparison lifetime maxima are **6,631,591,058 bytes**.

## Consulted recipes, dispatch repair and terminal boundary

- `mlx-shapeless-draft-geometry-partition`: **NOT_APPLICABLE** to this narrower fixed-logit/no-KV callable. Its complete-proposal empty/nonempty and geometry partition mechanism was not copied or retried. Its warning that callable success/fidelity does not establish gain determined the full real-state checks and unchanged paired decision; the earlier whole-proposal/native-attention rejects remain rejected.
- `per-call-orchestration-cache-fixed-contract`: **NOT_APPLICABLE** as a data cache: this autoregressive pending token/logits change on every call, and there is no invariant observation-layout/mask rebuild to reuse. Its measurement-before-cache and synchronization-accounting cautions kept live data explicit and component timing exploratory. Only callable construction was hoisted.
- `captured-body-hoist-armed-slot-value-keyed`: **NOT_APPLICABLE** to installed MLX compilation: no fixed-address CUDA replay slot or timestep table is involved. Its value/counter warning ruled out scheduling/counter-keyed request data and prompted full materialized state checks. No CUDA source or vendor package was changed.

No new recipe is drafted: the measured STOP establishes this exact composition's failed latency anchor but does not isolate a new compiler/hardware mechanism predicting transfer. The existing conditional recipe already records the applicable fidelity-versus-gain lesson. No speculative recipe or extra maintained runtime variant was added outside the sole authorized path.

The first registered runner refusal was pre-model: the immutable seed lacked the newly referenced `mlx-shapeless-draft-geometry-partition` recipe. Its exact failure is retained in [gate.log](runs/minicpm-dspark-markov-subgraph/evidence/gate.log) and [blocker record](runs/minicpm-dspark-markov-subgraph/evidence/dispatch-blocker.json). Manager-controlled trusted lookup commit **bdcd147b** resolves recipe knowledge from controller authority; it did not change this task/contract, source, acceptance argv, suite, intake, deadline or environment. [Repair binding](runs/minicpm-dspark-markov-subgraph/evidence/lookup-repair-binding.json) and [projection review](runs/minicpm-dspark-markov-subgraph/evidence/trusted-lookup-projection-review.json). No failed model draw was restarted: that first refusal never scheduled one.

Initial smoke passed before source work; post-edit and final smoke passed. Trusted worker guard printed **PASS — judges and oracle untouched**. Exactly one allowed source commit remains, `git diff --check` passes and all worker-owned source is committed. RESULT and runs remain untracked/ignored and orchestrator-owned; no forced add, evidence commit, move or deletion occurred. Source/corpus hashes and all960 reviews pass the CPU audit. No local model process remains from the completed bounded collectors.

The wrapper preserved final15 minutes with a queue-inclusive collection cutoff **2026-10-06T22:34:13Z** and hard worker deadline **2026-10-06T22:49:13Z**. Complete faithful collection and separate control finished before that cutoff. Source is unqualified; independent complete five-pair/320-output supervisor verification and archive are still required under TASK after handoff. This worker does not dispatch, integrate, promote, publish, close graph coverage or claim campaign saturation. The reopen trigger requires new source-bound mechanism evidence and a separately registered task, not rerunning or relabeling this failed draw.

TASK-DONE minicpm-dspark-markov-subgraph

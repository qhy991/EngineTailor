---
slug: minicpm-dspark-native-bringup
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: multirow Chinese teacher-forced agreement97.660819percent is below98percent
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1566.0461773357752
metric_after: 1189.796790751555
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;batch-token-independent-projections-around-causal-state=DID_NOT_HOLD
direction_id: minicpm-dspark-native-bringup
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: Actual official draft/state edges passed, but composed multirow verification misses the registered Chinese numerical floor167of171; no source admission.
direction_evidence: RESULT.md,runs/minicpm-dspark-native-bringup/evidence/gate-canonical-v2.json,runs/minicpm-dspark-native-bringup/evidence/control-canonical-v2.json,runs/minicpm-dspark-native-bringup/semantic/review.json,runs/minicpm-dspark-native-bringup/evidence/measurement-summary.json,runs/minicpm-dspark-native-bringup/comparison-normal/review.json,runs/minicpm-dspark-native-bringup/comparison-fixed64/review.json
direction_reopen_trigger: A new manager-registered bounded task must isolate actual multirow numerical drift and pass unchanged98percent overall/per-language gate with fresh exact-source reviews and complete comparisons.
summary: FAIL archive-only; real BF16 DSpark state edges pass but Chinese numerical gate fails; full outputs and measured cost retained.
---

# Native official BF16 DSpark bring-up — rejected numerical candidate

Final source is a68c7955fbddab0fdb2630b00e08a5b19edb9a40, from immutable dispatch base6247e326454e347f594ace9e0d3c2f1008d2ff4e. Worker-owned commits14a632f and a68c795 change only engine.py/candidate.py/dspark.py. The two-version cap is exhausted; no third runtime version was attempted. The selected no-draft Engine remains the default. This candidate is FAIL/archive only, strategic_merge=false. It is not qualified selectable support, a speedup, a default change, or a source-integration recommendation.

The target is exactly MiniCPM5-2B f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16GiB, BF16 B1, native greedy non-thinking agent-v1/ctx4096/output256, sixteen bilingual real requests/four equal-weight categories/fresh native KV. The v2 contract has no warnings or unresolved model/hardware/metric/repeats/gate ambiguity. Canonical dispatch06:22:23Z on2026-10-06 controls the120-minute task budget, including queues; collection cutoff08:07:23Z reserves15 minutes before08:22:23Z. .task-started06:22:25Z is two seconds later and does not extend the budget. The campaign's next-day source cutoff/hard end are also retained without self-extension.

## Memory, evidence, hypothesis, try, judge

Memory: read recipes/INDEX.md and EXPERIENCE.md. Older SGLang/MPS DSpark, fresh-prefill compilation, projection/storage/attention/residual misses were not retried. Consulted required native-fragment-reachability-gates-fuse and batch-token-independent-projections-around-causal-state. Reuse was selective pinned mlx-dspark d6042f38f0aa7dd3e03a2a406111d725056d45a3, official DSpark114a20fdbf53220712c7fbdd7dccddbf1dedebb4 and DeepSpec algorithm reference005e03b81cec38b7da6399833d609ee89a2587f2; public installed MLX/MLX-LM Linear, RMSNorm, RoPE, SiLU, SDPA, KVCache and mx.compile are used. MIT copyright/full permission text/NOTICE attribution are embedded in dspark.py. Apache-2.0 official weights remain external and strictly pinned. No wholesale package, MLX-VLM import, quantization, lookup/ngram, adaptive parking or server was added.

Evidence: read skills/enginetailor-profiling/SKILL.md and the task's archived stock profile/measurement summary at dispatch. Actual selected compiled decode415/417 calls/four capacity traces, zero compiled-block hits; complete EOS1709.351995ms/TTFT301.313242ms/TPOT60.057994ms/peak5837574252bytes. The archived registered primary was1668.582429409ms from80 samples. This is explicit dispatch-baseline evidence, not a new paired DSpark gain or a physical kernel/bandwidth/removable-time ceiling. Qwen3/CUDA/vendor probes/nsys/ncu do not match this M4 task and were not run. dispatch-evidence.json binds unchanged source/profile/original/reference and consulted memory hashes before edits.

H1: actual official seven-slot BF16 backbone, shared target embedding/head, post-layer taps[1,10,20,30,39], hidden_norm(fc(context)), five q/k-normalized Qwen3 GQA layers, bidirectional block and sequential rank256 Markov correction can produce real proposals and preserve exact target/draft committed-prefix content/offsets for every registered boundary. This mechanism passed the gate's real runtime audit, including forced fixtures only after the genuine backbone runs.

H2: actual causal multirow target verification, preserving the accepted packed per-row BF16 residual/norm arithmetic and position tables, meets98% teacher-forced agreement overall AND each language. This is falsified: block429/433 overall but Chinese167/171=97.660819% is below98%. T1 retains430/433, English262/262 and Chinese168/171=98.245614%. Numerical root remains unisolated; the evidence does not prove hardware/compiler impossibility. Semantic judgments cannot override this registered numerical failure.

Try: smoke passed before and after source edits. Initial14a632f was rejected when the public audit counted internal prefill as verification. a68c795 separates that internal call from observed public verification; raw initial failure is retained. All final evidence binds a68c795. Exact declared runtime diff, source hashes, bounded process records, raw stdout/stderr and CPU guard PASS are retained. No extra candidate was tested.

Judge: FAIL/TESTED_FAIL/CORRECTNESS_FAIL, default_on=false, strategic_merge=false, no source admission. The concrete future consumer remains manual native agent inference, but current source cannot be integrated as qualified support. Reopen only through a manager-registered new bounded task that diagnoses the actual multirow numerical drift and achieves>=98% overall AND EN/ZH under the unchanged judge, with fresh exact-commit gate/control/reviews and complete studies. No self-dispatch, source promotion, main/base/target write, cleanup or remote push occurred.

Recipe outcomes: native-fragment-reachability-gates-fuse=HELD as reachability discipline; observed139 proposal/backbone/verify calls and actual arrays replace flags, while no physical numeric ceiling is imported. batch-token-independent-projections-around-causal-state=DID_NOT_HOLD for admission on this target: causal state and prefix identities passed, but numerical prerequisite failed in the composed multirow consumer; no transferred CUDA gain or accepted batching optimization. There is no new recipe: an unresolved composed numerical result without an isolated predictive cause is an outcome, not a transferable mechanism.

## Registered gate, control and real state

Canonical MAIN acceptance_runner under one common Metal lock returned GATE FAIL on exact a68c795. Off/T1:430/433=99.307159%, EN262/262=100%, ZH168/171=98.245614%. Actual block:429/433=99.076212%, EN262/262=100%, ZH167/171=97.660819%. Block mismatches are code-zh-review step17, retrieve-zh-exception steps19/22, history-zh-plan step27. T1 mismatches are code-zh-fix step14, retrieve-zh-exception step22, history-zh-plan step27. These are independent same-reference-trajectory checks, not free-running token-bit acceptance.

Separate canonical --negative-control returned CONTROL PASS:0/433 in both paths and independent corrupt control convicted. The new original/reference corpus is not regenerated: original SHA36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412, oracle SHA8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443, historical original collector1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497. Main judge/benchmark/adapter bytes match the reviewed manifest, recorded in trusted-tooling-binding.json.

All22 real model edges completed: accepted prefixes0/3/7; independently derived replacement EOS0/3 and full-accept bonus EOS; budgets1..9; distinct model-derived anchor/first/middle/final draft EOS; reversed/repeated fresh requests; actual valid4096span and overflow rejection. The instrumented audit observed139 proposals/973 proposed tokens/139 actual target verifications/285 accepted proposals across16 complete requests. All42 target and five draft KV prefixes were materialized and checked exactly, and actual pending/consumed BF16 target-tap content matched; terminal target offset is prompt+emitted-1. No ordinary ON request silently disabled drafting. Canonical peak8692804838bytes (<17179869184). Instrumented gate generation latency includes judge snapshots and is not benchmark speed evidence.

The first canonical runner failed before model loading because its resolver required the main-only judge inside the immutable seed. A diagnostic absolute main invocation then revealed local profile.py shadowing stdlib profile in Transformers/cProfile. This was an invocation collision, not a missing package. No package/judge/seed edit was made by the worker. The manager fixed registered trusted gate resolution and safe-path environment in main commit4f942f6b56de425101c0f461fcc8a8024905c34a; all judge bytes and original collector stayed unchanged. The final canonical gate/control were rerun through that repaired runner. Earlier failure logs remain alongside direct supplementary gate evidence.

## Complete real-answer review

Trusted MAIN gate_semantic_dspark.py collected dspark-on versus frozen original candidate, then --check-review returned SEMANTIC REVIEW ACCEPTED on a68c795. pairs.json SHA9a1db7e3be02f87130e1116e1fb18c89a87282bf869b65e3394cb6e4c1c09ddd. Reviewer: Codex /root, minicpm-dspark-native-bringup worker. All16 complete raw pairs/messages/tools/rubrics/finish reasons were read;13 are identical and3 changed without an introduced regression. Every output finishes native EOS, with no replacement characters, unexpected controls, refusal or damaging truncation.

Changed excerpts/reasons are explicit in semantic/review.json: code-zh-fix adds "function" to "This returns a new sorted list" while keeping valid nonmutating sorted(items); retrieve-zh-exception changes 后可继续 to 后即可继续, retaining Mira/checksum/no-rebuild claims; code-zh-review changes "x = None" to "x = 0". The last is a nonregressing correction of the counterexample, not literal content equivalence:0 distinguishes is None from not x, while the original false equivalence claim stays unchanged. Adapter status equivalent denotes a changed passing nonregression case; it is not a claim the factual answer is wholly correct. Original mistakes remain explicitly recorded: dry_run=false, false None/falsy equivalence, missing requested B/C owners, missing roots/constraints and stale docs correction. Frozen outputs are regression references, not factual gold. Semantic review PASS does not change gate FAIL.

## Full normal-EOS and fixed64 measured cost

Both trusted studies completed with all320 outputs each:80 measured and80 warmup records per OFF/ON mode, five fresh-model counterbalanced mode pairs, sixteen real requests per whole-suite pass. Every warmup/measured output was retained and reviewed; exact duplicate contents link each occurrence to its fully read case/mode answer. No shortening, redraw, dropped anomaly or default-ON stability admission occurred.

| Study / scope | OFF | ON |
|---|---:|---:|
| Normal EOS max256: primary request ms | 1566.046177336 | 1189.796790752 |
| Normal EOS max256: geometric median TTFT ms | 288.713703338 | 298.427311654 |
| Normal EOS max256: geometric median TPOT ms | 54.316927593 | 37.840580878 |
| Normal EOS max256: measured emitted tokens | 2165 | 2175 |
| Normal EOS max256: timing-arm peak bytes | 5837574252 | 6631591038 |
| Normal EOS max256: lifecycle peak upper bound bytes | 6631591038 | 6631591038 |
| Fixed64 noEOS diagnostic: primary request ms | 3944.897370534 | 4276.449137338 |
| Fixed64 noEOS diagnostic: geometric median TTFT ms | 293.811074767 | 305.935149174 |
| Fixed64 noEOS diagnostic: geometric median TPOT ms | 55.135547686 | 59.589590875 |
| Fixed64 noEOS diagnostic: measured emitted tokens | 5120 | 5120 |
| Fixed64 noEOS diagnostic: timing-arm peak bytes | 5837574252 | 6631591038 |
| Fixed64 noEOS diagnostic: lifecycle peak upper bound bytes | 6631591038 | 6631591038 |

Normal-EOS ON/OFF descriptive latency ratio is0.759745662657; fixed64 ratio is1.084045726837. These are cost point estimates on the rejected candidate, not a qualified speedup or stable/default-ON admission. Archived dispatch baseline1668.582429409ms is separate historical teacher-trajectory timing; the measured normal-EOS before/after fields here are current same-source OFF/ON1566.046177336->1189.796790752ms. All later two independent40-arm stability requirements remain unchanged and unrun.

Normal-EOS phase sums as shares of total measured wall: OFF prefill27.013448% / verify72.969282%; ON prefill34.954355% / draft14.680764% / verify50.310075% / emit0.022009%. These are synchronized runtime wall phases, not physical shader busy shares or additive recoverable ceilings. Compiler cold/after-warmup/after-measured counters and preparation timings are retained for all10 arms in each comparison. Normal ON actual278 full-step calls/four traces per warmup+measured arm, OFF830/four traces plus4 native growth fallbacks; all modes keep fresh KV. ON measured695 actual proposals/4865 proposed tokens/1425 accepted proposals/695 verifications, zero reported speculation fallback. Publication and actual committed consumption are separated in publication-consumption.json.

Normal output review covers all320 rows and32 unique case/mode outputs,10 copies each. OFF exactly reproduces all frozen-original full raw outputs, tokens and EOS; ON exactly reproduces the final semantic collection (13 identical/3 nonregressing changed pairs). ON has435 tokens per suite versus OFF433, so shorter output did not create the headline reduction. Per-case costs are retained: Chinese exception retrieval is OFF4601.875750ms->ON5755.508083ms (ratio>1.25), and five-token correction requests also cost more ON. No per-case anomaly was removed.

Fixed64 review covers all320 rows and full64-token outputs. All natural-EOS prefixes match the reviewed normal mode outputs. Eleven full64 case pairs are identical; five have explicitly recorded diagnostic continuation differences: code-zh-fix marker tails/wording; code-en-fix restarted text; code-zh-review unrelated filter_even code after EOS; retrieve-zh-exception wording in repeated fragment; retrieve-zh-table truncated restarted descriptions. No equivalence of these complete64-token continuations is claimed. Repeated markers, restarts, incomplete fragments, additional reasoning/code and post-EOS truncation remain visible. This intentionally EOS-disabled diagnostic is distinct from normal complete-answer correctness and never becomes a replacement gold corpus or a reason to reward shorter answers.

Preparation process peaks can include a preceding arm; lifecycle values are upper bounds, with that scope stated in raw receipts. Models are released before each next mode. Both datasets retain actual raw texts/tokens/output hashes, EOS or forced length finish, TTFT/TPOT/phase stats, preparation/warmup, logical compiler counters, measured-arm and lifecycle peaks. Every peak remains below16GiB.

Reproduction uses the TASK canonical MAIN bench with --runtime-worktree . --repeats=5 and its required output path, then the separate --fixed64/new-output invocation. Actual pinned-interpreter argv (including the equivalent parsed --repeats 5 spelling), source, process groups and terminal codes are recorded in comparison-normal-v2.process.json and comparison-fixed64-v2.process.json. PYTHONSAFEPATH=1 avoids the documented script-directory profile shadow; there is exactly one outer lock_run for each bench.

## Environment and delivery boundary

Pinned immutable /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv: MLX0.31.2, MLX-LM0.31.3, Torch2.12.1, Transformers5.4.0. No pip install/uninstall/upgrade/site-packages mutation. SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk, model/draft paths and TMPDIR are task-pinned. Inherited dispatch CUDA_VISIBLE_DEVICES=0 is never changed and no other GPU is inspected/selected. Every actual Metal/MPS model command uses exactly one /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock: external lock_run for gate/control/bench; semantic collector owns its lock without nesting. Each process group is bounded before the strict task collection cutoff and terminal evidence is retained. Models are loaded/released one mode at a time, with no idle server.

Source commits own only three runtime files. RESULT.md and all runs/** are left present and untracked/ignored; none is forced-added, committed, moved or deleted. Final archive/source admission/independent verification belong to the supervisor. Final RESULT is written with the exact task marker after complete evidence review; the canonical worker_handoff is checked afterwards, and stdout completion is printed only after HANDOFF READY.

## Exact evidence binding

| Artifact under runs/minicpm-dspark-native-bringup | SHA256 |
|---|---|
| evidence/candidate-source.json | 3c096927f939b139cf36c02b342f7c71a56a61ceb5ed297f77f455c5218be0c7 |
| evidence/candidate.diff | e85250df7f6664b41c5e2a6ff8a60eb7e2a62e172cccb20e72beda8a7fe7feba |
| evidence/guard-final.log | 5f1d6a1086ef78679aff0b62c76bc0d529a21b64a76c369f32a583e7b454ba9c |
| evidence/smoke-v2.log | 799f368257532b23faa419e6b4150c2a9ed9883246490c264586121ddf205baa |
| evidence/gate-canonical-v2.json | a118846f25438c657a02776afbec2cdf67c72fffc923c659610252bc5f7f22ae |
| evidence/control-canonical-v2.json | fda3a0967eebc68ac7b35cfcf480339d7ab9a8979a0a18d8909a4c08a6830cac |
| semantic/receipt.json | 37b3ff3eaa8cc4d841731f4f261098003f368901da6d1c6fd45d003ff87681b4 |
| semantic/pairs.json | 9a1db7e3be02f87130e1116e1fb18c89a87282bf869b65e3394cb6e4c1c09ddd |
| semantic/review.json | 2c5061b0846b757881293895553c316bdc75dadf1425c6e05cc120ee00e19605 |
| comparison-normal/comparison.json | 7ae5f646713de35ae603b4a55e2887a59a1c150a8979791e2acda931acce3270 |
| comparison-normal/review.json | e82b4c46039a47fcb4e51adaf6a2e0ba05357dc943afbd2f335aeab9af61a53b |
| comparison-fixed64/comparison.json | ea7a301a9e87df84ccf574ed15388a197ab23d7b3c3cecbf198ae1c75feeebea |
| comparison-fixed64/review.json | a109afb4de81e848e982107c037eb8c3aca7cfb0226e78af4dbfe19aa844542d |
| evidence/measurement-summary.json | ce39dc5862ce6bf318eec17cc23fb15e41b06323f31372108b35496b102ffa42 |
| evidence/environment-before.json | 6418397eb3360c6ba1f6a768f33e5a586c7fdb530b7804abcb83a33887f42815 |
| evidence/environment-after.json | 6418397eb3360c6ba1f6a768f33e5a586c7fdb530b7804abcb83a33887f42815 |
| evidence/oracle-invariance.json | 3d7d844738200d1ddcbad1e5d06dec7af8c32b7b73c66e83cc72bcd086d12b79 |
| evidence/trusted-tooling-binding.json | 691c2b48d14fbb0398dfe26db566fad0c7386a9a7a5384dbc171172baa7f8f5b |

The complete evidence manifest and completion audit are adjacent. Final report/source remain within canonical task budget, with all worker-owned code committed and all evidence uncommitted. Canonical handoff result is recorded after writing this marker.

TASK-DONE minicpm-dspark-native-bringup

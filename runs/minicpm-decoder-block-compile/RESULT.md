---
slug: minicpm-decoder-block-compile
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1655.756134688531
metric_after: 1621.655048664296
metric_direction: lower
metric_level: L2
benchmark_repeats: 1
cell: minicpm5-m4-agent-v1
campaign_phase: path_bringup
floor_item: 1.2
lifecycle_policy_version: 1
target_id: minicpm5-2b-m4-bf16-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE;torch-compile-fusion-reopens-graph-replay-stop=HELD
direction_id: minicpm-decoder-block-compile
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Complete explicit-state decode-block compilation yields stable 2.059548 percent worker gain; independent manager timing remains required.
direction_evidence: RESULT.md,runs/minicpm-decoder-block-compile/pairs-candidate1/receipt.json,runs/minicpm-decoder-block-compile/timing-audit.json,runs/minicpm-decoder-block-compile/probe.json,runs/minicpm-decoder-block-compile/semantic/review.json
direction_reopen_trigger: none; eligible pending independent confirmation
summary: Complete explicit-state decode-block compilation yields stable 2.059548 percent worker gain; independent manager timing remains required.
---

Final source candidate: `a2f600c9226836f5bc11c8391423216634f2017f`.
Immutable dispatch base: `b2b69a712be0799776a6e271b7fccc5bdc96c47f`.
Frozen semantic original: `92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`.

## Contract and environment

The machine v2 contract has no warnings or unknown fields. The target is
openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
BF16, Apple M4 GPU with 16 GiB unified memory, macOS arm64. Workload is
agent-v1-b1-ctx4096-o256: sixteen bilingual real requests, four equally weighted
categories, native checkpoint chat template, greedy non-thinking generation,
fresh KV per request and frozen-original teacher trajectories. Primary metric
is lower equal_category_geomean_request_latency_ms. The registered benchmark is
`python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1`.
The quality authority is `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`;
the corrupt guardrail appends `--negative-control`.

The v2 protocol prospectively fixes ten counterbalanced ABBA/BAAB quartets,
40 complete arms, one untimed whole-suite pass followed by one measured pass
per arm. For each quartet B/A=sqrt(B1*B2/(A1*A2)); geometric ratio<1 and
upper one-sided95% Student bound<1, df9, and each case median quartet ratio<=1.03
are mandatory. No trimming, redraw, optional stopping or post-hoc threshold
change is permitted. A fresh manager set on the same exact source pair is
required before integration. Any admitted positive gain can ENABLE; >=5% is
only the optional WIN label. Supervisor quality green alone cannot integrate.

Pinned Python/venv: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`;
Python3.14.3, MLX0.31.2, mlx-lm0.31.3, Torch2.12.1, Transformers5.4.0.
The model path is the supplied local snapshot. TMPDIR is the supplied Mac
temporary directory. CUDA_VISIBLE_DEVICES remains the dispatch lease0; this
task targets Metal, so CUDA vendor probes, Nsight and broker jobs do not apply.
Every model command used the shared Metal lock. The trusted semantic and
balanced collectors own their locks and were not wrapped. No dependency
install/download, stock site-packages mutation, oracle/judge/corpus/template/
generation/synchronization change, campaign edit or worker dispatch occurred.

Budget is90minutes from `.task-started`2026-10-04T16:57:27Z, hence the worker
must finish before18:27:27Z; the separately registered campaign hard deadline
2026-10-05T04:54:24Z does not extend that worker budget. Exactly one final source
candidate and one40-arm admission set are used. Runtime source is committed;
RESULT.md and runs/** remain uncommitted for orchestrator archival.

## Memory -> evidence -> hypothesis

Read docs/PHILOSOPHY.md and ARCHITECTURE.md, machine contract then TASK,
recipes/INDEX.md, relevant EXPERIENCE entries, campaign OBJECTIVE/current PLAN,
the prospective timing amendment and BLOCK-REUSE-REVIEW. Consulted all three
task recipes. Prior CUDA/Qwen numbers, error bars and quality thresholds were
not transferred. The profiling skill selected this target's existing MLX
wall-attribution tools; the Qwen-only CUDA profilers do not apply to this target.

The dispatch-base selected-tip profile is copied unchanged to profile-base.json.
Its two real frozen342/2029-token cases have median decode57.098666/53.404104ms,
host construction8.664899%/2.566163%; instrumented long-prefill decoder/full-head
2603.450959/312.800166ms. Local traces1 norm/32 rotations were already reused.
These barriered, case-specific construction/evaluation measurements identify
the repeated-block host boundary as a hypothesis; they are not GPU-busy shares,
additive recovery, a calibrated bandwidth roofline or an aggregate performance
claim. The unchanged pre-edit registered benchmark exploratory observation was
1694.375398ms with peak6318714932bytes, recorded in baseline-filter.json/log.
That one unpaired observation is not the admission baseline.

Falsifiable claim: reuse installed mx.compile around a COMPLETE repeated decode
block with explicit full native-capacity K/V and a moving array index. This can
remove repeated Python dispatch and let the compiler schedule/fuse the ordered
norm/projection/RoPE/KV/native-SDPA/output/residual/norm/SwiGLU/residual body.
Preserve MiniCPM's cast-before-BF16-weight multiply, separate Q/K/V projections
and BF16 residual intermediates. The candidate is falsified by stale state,
excessive retracing, failed registered quality/semantic review, or failure of
the entire prospective stable-gain rule. No QKV/gate-up weight fusion,
quantization, custom attention or prefix-serving contract is tested.

## Source boundary, reuse and ownership

Only authorized engine.py/candidate.py changed. The implementation adapts the
reviewed main M4 `_decoder_block_body/call` explicit-array mechanism, not its
Qwen Q/K norm arithmetic. MiniCPM uses2048 hidden width,16 query/2 KV heads,
128 head dimension and42 layers. It has no Q/K norms; its FP32 RMS reduction
casts normalized values to BF16 BEFORE multiplying BF16 weights. Existing
instance-owned LocalSeams tables remain the position source.

One pure compiled body per geometry belongs to the engine's LocalSeams owner.
All weights and request arrays are explicit inputs; no mutable cache object,
Python offset, tokens, expected answers or request outputs are captured.
DynamicSliceUpdate returns full K/V; cache offset/array publication occurs
only after successful construction. The mask is computed from the current
array index and native capacity. This uses masked full-capacity attention,
not the accepted unmasked live-prefix consumer. Capacity grows natively in256
token increments; it is not padded indiscriminately to4096.

Single-token B1/BF16 allocated native KV with None mask and offset below4096
selects the compiled block. Prefill, allocation/growth, other shapes/dtypes,
alternate caches/masks and unsupported state use the accepted block fallback.
This is complete repeated ARITHMETIC plus KV writes; native growth, table-row
selection and Python state publication stay outside. It is not a captured full
decode step, and it does not close that separate coverage direction.

Engine and owner/block docstrings contain VERDICT and the provisional selection
reason. Public remains the unchanged original; exact dispatch-base candidate
is the incremental rollback. Rejected source is only an archived experiment;
it must not enter the maintained campaign portfolio without both timing sets
and independent quality verification.

## Numerical, consumer and lifecycle filters

Initial/following-edit/final CPU smoke PASS; trusted-main guard PASS. Final
source is committed before quality/profile/timing evidence. Before final
commit, executable-body diagnostics tested layers0/14/41 at offsets0,1,254,255,
256,257,511,512,1023,2048,4095,4096; native growth and unsupported conditions
were exercised. All45 complete synthetic hidden comparisons and36 full K/V
comparisons per buffer are bit-exact; shapes and offsets are checked. The
4096-offset condition falls back; offset4095 compiles within supported4096.

Task-owned DOT exports show the selected block's actual DynamicSliceUpdate,
capacity mask and native ScaledDotProductAttention consumer together with
compiled norm/rotation/SwiGLU arithmetic. These prove graph reachability and
consumer inputs, not a GPU shader name, GPU-busy measurement or kernel-count
speedup. Allocation/growth remains visibly outside the pure compiled body.

Across all16 real frozen trajectories, two fresh request caches were driven by
the same tokens through accepted-local vs complete-block dispatch. There are
433 steps and431 accepted-local/candidate top matches,17454 compiled hits and
six compiler traces. Complete live-KV bit equality does not hold on every real
case despite synthetic boundary exactness; no bit-exactness claim is made.
Both paths retain current offsets/capacities. This diagnostic is not the
numerical acceptance judge. See probe.py/json and selected/accepted-block.dot.

The observed specializations are native capacities256/512/1024/2048/2304/4096;
moving offsets and layer weights do not each retrace. Probes also compare B2,
multi-token/causal-mask paths, Float32, rotating cache, explicit boolean mask,
unallocated KV, all16 consecutive fresh sessions, short/long prefill-to-decode
and two loaded engines. Closing the first restores its classes and clears its
tables/functions while the second still decodes. Weak references prove request
cache release. Injecting pure-body construction failure leaves request arrays
and offset unchanged. Native growth and fallback counters are retained.

Probe preparation is10.048625ms; first-use diagnostic walls include eager
comparison, compilation, evaluation and checks, so they are not isolated compile
costs. Probe peak10100304956bytes includes two loaded engines/diagnostic arrays;
it is not the one-engine benchmark peak. Every timing arm warms all actual
suite programs before its single measured pass. The trusted benchmark does
not separately time compiler preparation or warmup; arm timestamps include
startup/warmup and full raw request timings are retained without alteration.

Final registered GATE PASS is432/433 (99.769053%), Chinese170/171 (99.415205%),
English262/262 (100%). Final corrupt control convicts0/433, CONTROL PASS.
The inherited independently reviewed local path was430/433; the new gate is
not a factual-quality improvement claim. See final-gate/control.log/json.

Final exact-source selected-tip profile records median decode55.887708/56.306083ms
and construction5.169538%/4.217302%, short/long prefill516.325333/2994.092792ms.
Long barriered decoder/full-head sections2702.524875/333.478167ms. These two
unpaired diagnostic cases have mixed changes; fewer Python boundaries alone
do not establish a primary gain. The full40-arm prospective set is decisive.

## Frozen complete answer review

Trusted semantic_compare collected canonical semantic/ against the unchanged
frozen original92b318d/public corpus, final a2f600c/candidate, exact target suite
and pinned snapshot. `--check-review` prints SEMANTIC REVIEW ACCEPTED. Codex
read all complete raw answer pairs, native XML, rubric context and finish/token/
replacement/control records. Fourteen pairs are identical; two are equivalent.
All32 original/candidate answers finish at EOS, with no replacement characters
or unexpected controls. No generated tool calls were executed.

Changed code-zh-fix: original “This returns a new sorted list without modifying
the original.” becomes “This function returns a new sorted list without modifying
the original.” Both use exactly `return sorted(items)`; input immutability and
the explanation remain correct and complete.

Changed history-zh-plan: original “3. 输出路径：docs/cache.md。” becomes
“3. 输出完整路径：docs/cache.md。” The same three steps and relative destination
remain. Both already omit the requested absolute project-root prefix and do
not restate offline/proposal constraints. The added destination-label qualifier
does not change the path or plan; the original incomplete absolute-path answer
remains a recorded limitation, not a new operation or loss of information.

Content-specific assessments and complete excerpts for every case are in
semantic/review.json. Original mistakes remain explicitly identified: dry_run
false for preview; wrong None/not-x equivalence; inaccurate None terminology;
missing owners in B/C array; omitted root/ignored docs->guides correction in
Chinese; incomplete English proposal-before-edit phrasing. The optimization
does not repair these original model failures and they are not relabeled as
correct factual gold answers.

## Recipe outcomes and scope

- fixed-contract-vla-megagraph-ladder: complete block is the next measured
  boundary after accepted local seams. Preserve the current target's protocol;
  fewer graph boundaries are not an acceptance metric. Final outcome awaits
  the complete stable timing decision.
- fused-expert-glue-kernel-count-floor-sm87: native tiny-pointwise fusion is
  relevant conceptually, but CUDA replay/Orin fixed in-graph floor and GPU
  kernel-count bottleneck are not established on this Metal workload. Do not
  transfer3.5us, Triton kernels or Pi05 numerical thresholds. NOT_APPLICABLE.
- torch-compile-fusion-reopens-graph-replay-stop: compiler fusion remains a
  separate hypothesis from replay. Use installed MLX complete-body compilation
  and preserve the current BF16 quality judge. Final transfer disposition
  depends on this target's complete timing evidence; no Torch/CUDA API is used.

Only worker source is committed; recipe source edits were disallowed by TASK.
Any reusable transfer curation belongs to the manager using archived evidence.
Campaign phase remains path_bringup/floor1.2. No phase advancement, broader
optimization saturation, integration, publication or target-delivery claim is
made by this bounded worker.

## Complete prospective timing decision

Worker verdict **ENABLE**. The primary raw arm geometric means are
**1655.756134689 -> 1621.655048664ms**.
The registered ten-quartet ratio is **0.979404523825**,
upper one-sided95% **0.983880568033**, gain **2.059548%**.
The worst case median quartet ratio is **1.012379106241**.
The full worker rule PASSES.
ABBA subgroup ratio **0.980182193841**; BAAB subgroup ratio
**0.978627470806**. No samples were redrawn, trimmed or discarded.

The CPU audit recomputed all40 metrics from all640 raw case samples, checked
all80 raw artifact hashes, source/corpus/checkpoint
bindings, actual alternating quartet order and chronological timestamps,
then independently recomputed every quartet/case ratio, df9 bound and decision.
Receipt SHA256 `4663a903c3f5760716d3f12e21c192e2c028b80133194f5ff25c3e62ede8841b`. All raw arms and logs remain under
pairs-candidate1/. Temporary exact-source worktrees were cleaned by the trusted
collector; cleanup_errors is empty. Collection wall **47.402591min**;
individual full arm durations **69.081181–75.621806s**
include startup, whole-suite warmup and measurement.

Quartet results (four complete arms per independent statistical unit):

| quartet | order | A ms | B ms | B/A |
|---:|:---:|---:|---:|---:|
| 0 | ABBA | 1676.998844 | 1645.852349 | 0.981427241 |
| 1 | BAAB | 1706.485109 | 1638.443267 | 0.960127492 |
| 2 | ABBA | 1651.882111 | 1616.343963 | 0.978486269 |
| 3 | BAAB | 1647.895757 | 1618.353747 | 0.982072889 |
| 4 | ABBA | 1652.421855 | 1615.552133 | 0.977687464 |
| 5 | BAAB | 1650.825418 | 1632.211586 | 0.988724530 |
| 6 | ABBA | 1650.047074 | 1620.868131 | 0.982316296 |
| 7 | BAAB | 1638.256927 | 1614.524459 | 0.985513586 |
| 8 | ABBA | 1640.606179 | 1609.437614 | 0.981001800 |
| 9 | BAAB | 1643.292634 | 1605.429983 | 0.976959276 |

All16 case diagnostics below are geometric means across the twenty arms per
role; the final column is the registered median of ten within-quartet ratios.
Complete request wall consumes frozen trajectories; shortened candidate
free-running answers cannot improve this metric. TTFT/decode values are
diagnostic components, not independent acceptance metrics.

| case | request A/B ms | TTFT A/B ms | decode A/B ms/token | median quartet B/A |
|:---|---:|---:|---:|---:|
| tool-zh-search | 1865.523/1829.255 | 515.343/515.322 | 56.246/54.743 | 0.980159715 |
| tool-en-read | 1651.496/1614.413 | 527.512/514.677 | 56.021/54.982 | 0.981699057 |
| tool-zh-json | 1209.028/1156.928 | 182.221/167.703 | 56.073/54.951 | 0.974387725 |
| tool-en-route | 1556.134/1543.140 | 165.391/165.090 | 55.629/55.118 | 0.982268940 |
| code-zh-fix | 1579.521/1533.590 | 176.039/165.025 | 55.760/54.741 | 0.976163879 |
| code-en-fix | 2567.857/2509.977 | 172.997/167.099 | 55.577/54.485 | 0.972506771 |
| code-zh-review | 1255.803/1204.345 | 180.870/166.749 | 55.699/54.608 | 0.977172249 |
| code-en-test | 2640.193/2550.817 | 173.532/167.315 | 56.013/54.169 | 0.970113478 |
| retrieve-en-exception | 5384.792/5360.512 | 3017.867/3030.079 | 57.676/56.824 | 0.992553302 |
| retrieve-zh-exception | 4892.357/4878.161 | 3055.278/3060.268 | 57.361/56.795 | 0.992556652 |
| retrieve-en-summary | 2432.190/2367.656 | 190.408/190.843 | 56.044/54.420 | 0.973295924 |
| retrieve-zh-table | 525.399/509.499 | 185.563/184.775 | 56.619/54.117 | 0.973401197 |
| history-zh-plan | 2230.119/2173.700 | 267.144/267.009 | 56.084/54.476 | 0.972322835 |
| history-zh-correction | 489.089/486.041 | 265.995/267.101 | 55.762/54.728 | 0.999080035 |
| history-en-plan | 2327.767/2278.755 | 264.144/264.496 | 55.772/54.439 | 0.972867040 |
| history-en-correction | 478.958/483.094 | 261.372/263.503 | 54.367/54.894 | 1.012379106 |

One-engine timing peak ranges: A **6318714932–6318714932bytes**;
B **6318714980–6318714980bytes**.
The final profile one-engine peak is6317453412bytes. Some unpaired profile
components moved in opposite directions; they were not used to choose samples
or change acceptance. The approximate independent-normal quartet-log-ratio
assumption and thermal/order dependence remain limitations. Timestamps/raw
cases permit subsequent audit; no thermal cause or bias correction is asserted.

Recipe final outcomes: fixed-contract-vla-megagraph-ladder=HELD;
fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE;
torch-compile-fusion-reopens-graph-replay-stop=HELD.
The full target result, rather than CUDA mechanism memory or graph count,
determines these transfer dispositions. The middle recipe's measured CUDA
in-graph kernel floor remains inapplicable even if this combined MLX boundary
gains. No separate fusion-only causal effect is identified by this trial.

This is worker eligibility, pending independent supervisor quality
verification AND one fresh manager ten-quartet/40-arm timing set on the same
exact source pair. auto_merge=false; quality green alone does not authorize
integration. The measured value is reduced request latency from coarser
explicit-state block scheduling with bounded fallbacks and preserved answers.
Manager must record this Metal result on the target progress board;
scripts/bench_progress.sh is CUDA/Qwen tooling and is not this target's benchmark.

Evidence closed 2026-10-04T17:58:36.564164+00:00, elapsed61.159403min
of90. Source remains the single final commit a2f600c9226836f5bc11c8391423216634f2017f.
Root report and all runs/** evidence remain untracked/ignored. Canonical handoff
must report HANDOFF READY before the terminal marker is printed in the TUI.

TASK-DONE minicpm-decoder-block-compile

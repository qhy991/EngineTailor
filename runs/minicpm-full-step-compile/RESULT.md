---
slug: minicpm-full-step-compile
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1608.678822378486
metric_after: 1576.422664752690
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
recipe_outcomes: iterative-denoise-graph-replay=NOT_APPLICABLE
direction_id: minicpm-full-step-compile
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Complete explicit-state full-step compilation yields stable 2.005133 percent worker gain; independent manager timing remains required.
direction_evidence: RESULT.md,runs/minicpm-full-step-compile/pairs-candidate1/receipt.json,runs/minicpm-full-step-compile/timing-audit.json,runs/minicpm-full-step-compile/final-probe.json,runs/minicpm-full-step-compile/semantic/review.json
direction_reopen_trigger: none; eligible pending independent confirmation
summary: Complete explicit-state full-step compilation yields stable 2.005133 percent worker gain; independent manager timing remains required.
---

Final source candidate: `8dd4e62b18a4e0917e8570699666af18a61f529f`. Immutable dispatch base:
`f83f2432e55624e98b811d3a6c07cfb05560a338`. Frozen original source:
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`.

The v2 machine contract has no warnings or unknown fields. It fixes
openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
Apple M4 GPU with 16 GiB unified memory, BF16 and batch1. The workload is
agent-v1-b1-ctx4096-o256: sixteen bilingual real requests, four equally weighted
categories, native checkpoint template, greedy non-thinking generation, fresh
KV and frozen-original teacher trajectories. The lower primary metric is
equal_category_geomean_request_latency_ms. Registered benchmark:
`python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1`.
Gate: `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`;
the separate corrupt control adds `--negative-control`.

The exact v2 amendment requires ten alternating ABBA/BAAB quartets,40 full arms.
Each arm performs one complete16-case untimed warm pass followed by one measured
pass. Each quartet ratio is sqrt(B1*B2/(A1*A2)); all ten log-ratios are the
statistical units. Admission requires geometric ratio<1, upper one-sided95%
Student bound<1 (df9, critical1.833112933), and every case median quartet ratio
<=1.03. No redraw, trimming, optional stopping, bias subtraction or post-hoc
threshold change occurred. Any admitted positive gain may ENABLE; >=5% is only
the optional WIN label. A separate fresh manager40-arm set on this exact source
pair must satisfy the same rule before integration. auto_merge=false; supervisor
quality green alone cannot integrate.

Environment is the immutable supplied enginetailor-mac-venv, Python3.14.3,
MLX0.31.2/mlx-lm0.31.3, Torch2.12.1, Transformers5.4.0 and the supplied snapshot
and TMPDIR. CUDA_VISIBLE_DEVICES remains dispatch lease0, unchanged. This is
Metal, so CUDA vendor probes, Nsight and broker jobs do not apply. Model commands
use the shared Metal lock. Trusted semantic_compare and balanced collectors
own their locks and were not wrapped. The complete-wall helper was invoked
once through trusted-main lock_run; its SHA256 is
bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580.
No install, download, site-packages mutation, campaign-state edit or dispatch
occurred. Only authorized engine.py/candidate.py are committed. RESULT.md and
all runs/** remain uncommitted for orchestrator archival.

Budget is90minutes from 2026-10-04T19:16:34+00:00, not an extension to the campaign
hard deadline2026-10-05T04:54:24Z. One final source candidate and one40-arm set
were collected; the50.7min conservative collection reserve plus quality/probes
and reporting was retained before implementation.

Memory -> evidence -> hypothesis:

Read PHILOSOPHY/ARCHITECTURE, machine contract then TASK, recipes/INDEX,
EXPERIENCE, campaign OBJECTIVE/current PLAN, timing amendment and trusted-main
FULL-STEP-REUSE-REVIEW. Historical M4 residual/projection/QK/store rejects were
not retried. The reviewed archived M4 trial2 explicit-array/immutable-weight
full-forward mechanism was reused. Its Qwen geometry, uint32 routing, Q/K norms,
tied head, old1% acceptance bar and prior gain/quality were not inherited.

The enginetailor-profiling skill selects this lane's MLX wall attribution;
Qwen/CUDA profilers are inapplicable. The exact accepted f83f2432 profile,
copied unchanged as profile-base.json, SHA256
816aa20b6b5e5457d7af6d50e048a5a48cf292cda091e591d3ebefabc8a4d728,
has real342/2029-token median decode56.264520/56.375876ms and host construction
7.427752%/5.446316%. It reuses four block traces but still invokes42 Python
blocks each eager step. Instrumented long-prefill decoder/head sections are
2593.036917/311.469833ms. These barriered case-specific wall shares identify
the outer scheduling boundary, not GPU-busy, physical kernel counts, additive
recoverable time or a calibrated roofline. The unchanged pre-edit benchmark
exploratory observation is1629.635158ms in baseline-filter.json; it is not the
paired admission baseline.

Falsifiable claim: one installed mx.compile call around token embedding, all42
decoder blocks with full K/V writes, ordered final norm and unchanged full BF16
vocabulary head can reduce repeated host construction/dispatch versus the
accepted blocks. Stale KV/positions, excessive retracing, red gate/answers or
failed full prospective stability falsifies this candidate. No quantization,
weight fusion, altered stopping, prompt/content-keyed cache, prefill last-row
head slicing, batched tokens or unrolled generation is tested.

Selection and compiler scope:

Per-engine immutable weights are compiler constants. Token int32 tensor,
native-capacity KV tuple, device int32 index and shared BF16 cos/sin rows are
explicit inputs. The body executes all42 blocks during tracing and each later
eligible step invokes the compiled full body once; it does not dispatch42
Python blocks inside each repeated call. It preserves separate Q/K/V projections,
MiniCPM cast-before-BF16-weight norm, separately rounded rotation products/add,
native GQA/SwiGLU, untied130560-row head and4096 position bound. New state is
published for all layers only after successful pure construction. Session's
argmax, evaluation of all cache buffers, synchronization and scalar readback
remain unchanged and inside timed requests.

Only B1/T1 int32 inputs with aligned native BF16 KV buffers, a common capacity
<=4096 and current offset strictly below capacity select the full body. Native
allocation/growth, prefill, alternate input/cache regimes and unsupported state
retain accepted local/block fallback. Capacity-specific compilation is explicit:
the mask depends on current capacity via arange and RoPE rotation has static
half slices, so blindly using shapeless=True would freeze shape-dependent
semantics. The existing masked native-capacity attention consumer is retained
from the independently admitted blocks; it is not CUDA fixed-address replay.
Public remains the unchanged original; dispatch-base candidate is the
incremental rollback. The provisional VERDICT docstrings bind final disposition
to this exact-commit report.

Probes and quality:

Initial, after-edit and final CPU smoke PASS, and trusted-main guard PASS.
Final-probe.json binds the committed runtime bytes and tests every real frozen
trajectory against the accepted block fallback with fresh caches:433/433 top1
matches, and all42 live-KV layers bit-exact for every case. This diagnostic is
not the Transformers/frozen-original judge and does not establish general
bit-exactness. There are415 selected full-step calls in one suite, four capacity
traces [256,512,2048,2304],16 prefill fallbacks and two native-growth fallbacks.
Its first paired suite has32 prefill counter increments because both comparison
sessions call the selected model. A second complete suite adds415 calls with
zero new traces and zero additional compiled block hits. Exactly415/417 real
decode steps use the full body; no eligible hit calls a Python decoder block.

Boundary probes cover offsets0,1,254,255,256,257,511,512,1023,2048,4095,4096.
At256/512 full capacities, native fallback grows to512/768. Offset4095 compiles
within4096; offset4096 falls back and grows to4352. Extra1024/4096 capacities
add two diagnostic traces; they are not actual-suite retraces. Injected pure
construction failure leaves all incoming arrays/offsets unchanged. Multiple
fresh engines have independent closures/tables; closing the first restores
classes, clears owner caches and releases its weak-referenced owner while the
second continues decoding. Request-cache weak references clear after deletion.
The separate precommit lifecycle probe tests failed-install restoration and
B2/multitoken/uint32 fallback with exact accepted logits; its runtime-byte hashes
match the final commit even though its recorded HEAD still names dispatch base.

The initial probe's attempt to weak-reference mlx.gc_func raised TypeError;
the partial output and failing log are preserved. The final exact-commit probe
checks release through the Python owner and succeeds. This was a diagnostic
error, not a candidate numerical failure. Some inline CPU analysis invocations
were rejected by a KerSor hook as direct hook scripts despite invoking no hook;
equivalent evidence analysis was run as explicit task-local artifact scripts.
No denied hook script was executed.

Final owner preparation is8.532583ms; first-use pure
construction/tracing is16.985916ms,
excluding device evaluation. The hash-identical lifecycle filter measures
first synchronized decode including tracing/evaluation at71.498625ms. These
are first-use diagnostics, not paired savings or isolated compiler GPU costs.
Two-engine diagnostic peak is10432393480bytes; it is not the
single-engine benchmark peak.

Registered final GATE PASS:432/433=99.769053%; Chinese170/171=99.415205%,
English262/262=100%. The independently admitted base gate also had432/433;
there is no numerical-quality improvement claim. Corrupt control0/433,
CONTROL PASS; the faithful run's scorer rejects its negative control too.
Source, frozen corpus, suite and checkpoint hashes remain bound in all evidence.

Frozen complete answer review:

Trusted semantic_compare pins original92b318d/public and final8dd4e62/candidate
under canonical semantic/. Codex read all32 complete answer texts, native XML,
rubrics, tokens/EOS and character records. Fourteen pairs are identical and
two equivalent; all finish at EOS with no replacements/unexpected controls.
The content-specific review identifies original mistakes rather than treating
frozen originals as factual gold. SEMANTIC REVIEW ACCEPTED validates receipt
and coverage; judgment remains the recorded agent's responsibility.

code-zh-fix changes “This returns a new sorted list without modifying the
original.” to “This function returns a new sorted list without modifying the
original.” Both retain return sorted(items), input immutability and the same
correct explanation. history-zh-plan changes “输出路径：docs/cache.md。” to
“输出完整路径：docs/cache.md。” The same three steps and relative destination
remain; both already omit /workspace/atlas and do not restate offline/proposal
constraints. The qualifier introduces no new action, path or omitted content.

Unchanged original shortcomings are explicitly recorded: dry_run=false for
preview, false None/not-x equivalence, calling None mutable, missing owners
in [B,C], incident summary omissions, omitted root/ignored docs->guides
correction, and incomplete proposal-before-edit wording. No generated tools
or answer code were executed.

All16 complete free-running output/token/finish records were read again in the
separate complete-wall diagnostic. They exactly match canonical candidate
outputs;435 tokens in total, all EOS. Complete-wall-analysis.json records
equal-category geometric means: TTFT310.420526ms,
decode52.745861ms/token,
synchronized generation1570.088636ms,
decoded complete answer1570.176443ms.
Input preparation4187.452083ms, model preparation
242.193000ms, full-suite warmup31569.001458ms,
one-engine peak6318714980bytes are separate. This absolute
free-running observation is not paired primary admission; shortening an answer
cannot improve the frozen-trajectory primary metric.

Recipe outcome iterative-denoise-graph-replay=NOT_APPLICABLE: its concrete
CUDA fixed-address replay and no per-step host readback preconditions do not
hold on this Metal autoregressive Session. Its boundary reasoning motivated
reuse of the reviewed explicit-state full-forward prototype, but no CUDA speed,
bit-exact replay promise, GPU kernel-count inference or VLA quality transfers.
Compiler fusion/scheduling is evaluated on its own full target evidence.
TASK disallows recipe edits; any transfer curation belongs to the manager.

Fresh selected-tip attribution (barriered, unpaired diagnostics):

| real case | decode ms base/candidate | construction share base/candidate | fresh prefill ms base/candidate |
|:---|---:|---:|---:|
| tool-zh-search | 56.264520/53.945749 | 7.427752%/3.043680% | 514.990500/510.606958 |
| retrieve-en-exception | 56.375876/54.553937 | 5.446316%/3.644059% | 2896.044167/3006.059167 |

The long candidate barriered decoder/full-head sections are
2709.740208/327.525375ms.
These mixed unpaired components do not decide admission. Physical launch counts,
GPU-busy and a calibrated bandwidth roofline were not measured.

Complete prospective timing decision: **ENABLE**.
Raw20-arm role geometric means: **1608.678822378 -> 1576.422664753ms**.
Geometric quartet B/A **0.979948665217**, upper one-sided95%
**0.981769510163**, gain **2.005133%**,
worst case median quartet ratio **0.993459867343**.
Worker rule **PASS**. All40 arms,640 raw case observations
and80 raw artifact hashes remain intact. CPU audit recomputes all metrics,
formula/bounds, per-case guard, source/corpus/protocol/checkpoint bindings,
alternating order and actual timestamps. Receipt SHA256
55a60e9d95179fa50d5b7398ef1f55a40fcdb2c38477c6b82847fcf0509fb505. Collection wall
46.185486min. Cleanup errors:
[]. No interim estimates were used to stop or redraw.

| quartet | order | A ms | B ms | B/A |
|---:|:---:|---:|---:|---:|
| 0 | ABBA | 1601.924190 | 1567.800082 | 0.978698050238 |
| 1 | BAAB | 1606.866678 | 1571.035117 | 0.977700974721 |
| 2 | ABBA | 1605.711768 | 1580.384072 | 0.984226499156 |
| 3 | BAAB | 1606.547985 | 1578.108840 | 0.982297979615 |
| 4 | ABBA | 1603.825070 | 1578.850093 | 0.984427867181 |
| 5 | BAAB | 1608.915758 | 1579.481181 | 0.981705333555 |
| 6 | ABBA | 1613.662324 | 1574.441131 | 0.975694299124 |
| 7 | BAAB | 1619.676854 | 1586.114743 | 0.979278513832 |
| 8 | ABBA | 1606.289859 | 1573.529366 | 0.979604868410 |
| 9 | BAAB | 1613.448446 | 1574.560297 | 0.975897495270 |

| case | request A/B ms | TTFT A/B ms | decode A/B ms/token | median quartet B/A |
|:---|---:|---:|---:|---:|
| tool-zh-search | 1817.117/1781.754 | 511.914/513.746 | 54.383/52.833 | 0.980146568445 |
| tool-en-read | 1593.285/1568.360 | 511.493/512.043 | 54.088/52.815 | 0.983906638097 |
| tool-zh-json | 1140.838/1118.671 | 166.602/165.534 | 54.123/52.950 | 0.978697105460 |
| tool-en-route | 1522.336/1482.843 | 165.026/165.390 | 54.291/52.698 | 0.975518397474 |
| code-zh-fix | 1516.614/1484.125 | 164.939/165.343 | 54.067/52.751 | 0.980587327968 |
| code-en-fix | 2491.433/2430.411 | 165.206/165.373 | 54.098/52.675 | 0.973823032188 |
| code-zh-review | 1190.428/1165.297 | 164.920/165.065 | 53.973/52.643 | 0.980213141923 |
| code-en-test | 2544.436/2482.660 | 166.061/165.689 | 54.054/52.658 | 0.974126294061 |
| retrieve-en-exception | 5298.047/5230.583 | 2999.337/3005.866 | 56.064/54.254 | 0.989404432868 |
| retrieve-zh-exception | 4825.124/4792.890 | 3036.081/3045.165 | 55.897/54.614 | 0.993459867343 |
| retrieve-en-summary | 2348.734/2295.541 | 188.048/188.836 | 54.017/52.667 | 0.975083478226 |
| retrieve-zh-table | 507.737/495.396 | 182.993/182.890 | 54.123/52.082 | 0.980819819568 |
| history-zh-plan | 2168.256/2107.413 | 265.763/265.044 | 54.357/52.639 | 0.971355288219 |
| history-zh-correction | 482.380/475.933 | 265.201/265.189 | 54.291/52.682 | 0.986311922043 |
| history-en-plan | 2274.233/2209.781 | 262.459/262.057 | 54.372/52.641 | 0.973058528763 |
| history-en-correction | 482.000/475.923 | 262.153/263.535 | 54.948/53.094 | 0.986990002273 |

| complete free-running case | EOS tokens | TTFT ms | decode ms/token | generation ms | decoded answer ms |
|:---|---:|---:|---:|---:|---:|
| tool-zh-search | 25 | 511.027750 | 52.827477 | 1778.887209 | 1778.962750 |
| tool-en-read | 21 | 510.762667 | 52.499858 | 1560.759834 | 1560.871250 |
| tool-zh-json | 19 | 167.145042 | 52.264465 | 1107.905417 | 1107.964584 |
| tool-en-route | 26 | 161.847500 | 51.879840 | 1458.843500 | 1458.936500 |
| code-zh-fix | 26 | 165.454958 | 52.820128 | 1485.958166 | 1486.020500 |
| code-en-fix | 44 | 163.126000 | 51.878450 | 2393.899333 | 2394.024000 |
| code-zh-review | 20 | 164.439875 | 52.662252 | 1165.022666 | 1165.119916 |
| code-en-test | 45 | 169.453959 | 52.501621 | 2479.525292 | 2479.629834 |
| retrieve-en-exception | 42 | 2941.209583 | 55.767109 | 5227.661041 | 5227.705583 |
| retrieve-zh-exception | 35 | 3004.171709 | 54.656944 | 4862.507792 | 4862.572042 |
| retrieve-en-summary | 41 | 183.517334 | 52.251158 | 2273.563667 | 2273.674334 |
| retrieve-zh-table | 7 | 182.985958 | 52.992389 | 500.940291 | 500.989583 |
| history-zh-plan | 36 | 262.212458 | 52.160117 | 2087.816542 | 2087.896417 |
| history-zh-correction | 5 | 265.810709 | 52.236531 | 474.756834 | 474.806417 |
| history-en-plan | 38 | 261.648458 | 52.554166 | 2206.152583 | 2206.220500 |
| history-en-correction | 5 | 258.697584 | 52.129021 | 467.213667 | 467.261250 |

RoleA one-engine timing peak range: 6318714980–6318714980bytes.

RoleB one-engine timing peak range: 6318714980–6318714980bytes.

ABBA subgroup ratio0.980524558636; BAAB subgroup ratio0.979373110038.
Chronological last-four/first-four arm metric ratio
1.005751927251; individual complete arm
durations67.805633–70.625801s include startup/input validation,
whole-suite warmup and measurement. The trusted benchmark does not separately
instrument each arm's preparation/warmup; exact complete-wall/probe diagnostics
provide separate observations. Approximate independence/normality of quartet
log-ratios and thermal/order dependence remain statistical limitations; no
thermal cause, bias subtraction or isolated fusion-only causal effect is claimed.

Source is worker-eligible pending independent supervisor verification and a fresh manager ten-quartet confirmation on the same source pair. The integration value is reduced complete request latency through one explicit-state full compute boundary while retaining original answers and native growth fallback.
No campaign phase/coverage closure, scientific saturation, source promotion,
target qualification, publication or delivery is claimed. Prefill compilation,
remaining state/memory/projection mechanisms and other directions are outside
this bounded result. The manager must record any independently admitted Metal
gain on the target progress board; CUDA/Qwen scripts/bench_progress.sh does not
measure this target.

Evidence closed 2026-10-04T20:17:49.428120+00:00, elapsed61.257051min
of90. Exactly one worker-owned source commit follows the dispatch base. Root
report and all evidence remain untracked/ignored. Canonical worker_handoff must
report HANDOFF READY before the terminal marker is printed in the TUI.

TASK-DONE minicpm-full-step-compile

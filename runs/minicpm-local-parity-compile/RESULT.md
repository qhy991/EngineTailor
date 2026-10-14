---
slug: minicpm-local-parity-compile
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1730.5476888772143
metric_after: 1687.309261517551
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;parity-seam-table-memoization=HELD;cross-backend-norm-rope-cast-parity=HELD;host-constant-hoist-unblocks-denoise-capture=NOT_APPLICABLE;per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE
direction_id: minicpm-local-parity-compile
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Ordered local MLX compilation and shared position-only RoPE tables yield a stable 2.498540 percent worker gain with unchanged quality and frozen answers.
direction_evidence: RESULT.md,runs/minicpm-local-parity-compile/pairs-candidate1/receipt.json
summary: ENABLE worker candidate with 2.498540 percent stable primary latency gain; gate/control and all16 frozen-answer pairs pass; independent manager timing remains required before integration.
---

Worker verdict is ENABLE: a measured positive engineering gain below the optional5% major-WIN label. Source is frozen at
`bac1d3302065ffc502ee777a7412dccbb6a12573`; dispatch base and original public
selection are `92b318dcfb524b3bd05d8cbe58c8834c4dd57363`.

## Contract and environment

The compiled v2 contract has no warnings or ambiguous fields. Model is
openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
original BF16 on Apple M4, 16 GiB unified memory. Batch one; sixteen bilingual
real requests; four equal category weights; native chat template; greedy
non-thinking; fresh KV; context4096/output256 limits; frozen reference timing
trajectories. Lower equal-category geometric mean request latency is primary.
Registered benchmark is `python -m enginetailor.models.minicpm.bench
--candidate-variant=candidate --repeats=1`.

Pinned venv is `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`:
Python3.14.3, MLX0.31.2, mlx-lm0.31.3, Torch2.12.1, Transformers5.4.0,
macOS27.0/arm64. Model path is the user-specified local snapshot. Only the
dispatch-owned CUDA_VISIBLE_DEVICES=0 is retained; this is a Metal target,
so no CUDA vendor probe, Nsight or CUDA run was used. All Metal work uses
the common `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
Trusted semantic and balanced collectors own that lock and were not nested.
No packages, checkpoint, suite, oracle or stock site-packages changed.

## Memory, evidence and falsifiable hypothesis

Read the five task recipes, recipes/INDEX.md, relevant EXPERIENCE.md entries,
campaign OBJECTIVE, reviewed bootstrap RESULT and the prospective v2 timing
amendment. The original stock fused primitive composition is skipped because
it failed this target's Chinese numerical floor. Previous Qwen evidence is
mechanism memory only; its answers and acceptance labels are not reused.
The repository profiling skill selected MiniCPM's existing target-specific
wall attribution; Qwen-only tools and CUDA profilers are not applicable.

Before source changes, the immutable dispatch-base candidate selection with
repeats1 measured **1753.814966 ms**, peak **6271513704 bytes**. Historical
bootstrap five-repeat1684.585808ms is context, not the new paired baseline.
Actual public diagnostics: tool-zh-search / retrieve-en-exception decode
medians55.211291/55.464562ms; host construction4.039159%/3.843803%.
Evaluation/readback dominates. Long2029-token prompt instrumented decoder
2664.058500ms and full vocabulary head368.134458ms. Synchronization changes
these section timings, so they are diagnostic clues, not additive recoverable
headroom or a calibrated bandwidth roofline. Source has85 norm and84 RoPE
calls per forward, repeatedly building position-only frequencies/cos/sin.

Falsifiable claim: prepare identical position-only tables once for all equal
geometry within one engine, then compile the original ordered norm and
rotation arithmetic. This should remove repeated table graph construction
and fuse surviving parity arithmetic without moving BF16 rounding boundaries.
Require exact local boundary filters, fixed numerical floors, complete answer
parity and the entire ten-quartet prospective timing rule. Otherwise STOP/FAIL.
Larger block/full-step scopes, precision, attention and KV changes are outside
this bounded task. See baseline.json, profile-base.json and hypothesis.md.

## Source and exploratory audit

Only engine.py and new candidate.py changed. LocalSeams owns table buffers,
compiled functions and private-instance class restoration. One4096x128 BF16
cos/sin pair, **2097152 bytes**, is prepared outside request timing, keyed by
base/dims/dtype with position capacity in its value. Position slices enter
rotation compilation as arrays, not frozen Python offsets. Norm is shapeless;
rotation specializes actual input shapes. Installed MLX rejects shapeless
half-slice shape inference, so that failed exploratory diagnostic is retained
and the supported shape-specialized boundary is used. The public
[mx.compile API](https://ml-explore.github.io/mlx/build/html/usage/compile.html)
is reused; no custom kernels or new dependencies.

Original helper definitions and public arithmetic remain unchanged. Engine
construction selects candidate by default; explicit public is rollback.
Unsupported dtype/rank/width, negative offset and positions beyond4096 use
the original helper. No activation/token/question/expected-answer memoization
or global upstream class mutation exists.

Probe: **36/36 exact** norm/rotation comparisons, BF16 and FP32 fallback,
lengths1/7/32/257, heads2/16 and offsets0/13/1023/2047/4095/4096/-2. Bucket
growth1024->2048->3072->4096 is exercised; normal construction preallocates
the complete supported range and builds only once. Whole sixteen-case metric
consumer: **36805 norm hits, 36372 rotation hits**. Norm trace1 and rotation
traces38 after warmup are unchanged during the measured pass. Probe preparation
8.122459ms; exact-final-commit trace audit2.590292ms. Probe measured peak
6318830652bytes, then separately created a second concurrent public engine:
unchanged public helper identities and outputs passed. Cleanup restored retained
modules and emptied all tables/functions/bindings. See probe.py/probe.json,
probe-run2.log and trace-audit.json. The first script import-path error and
shapeless failure are retained, not admission candidates.

Exact-commit lazy graph census **5311 -> 2867 nodes (-2444)**, including views
and shape operations. Candidate has85 compiled norm epilogues and84 compiled
rotation arithmetic nodes; position arange/cos/sin/power nodes disappear.
This is a lazy primitive census, not executed Metal launch count or a
proportional E2E speedup claim. DOT graphs retain full arithmetic. Exploratory
1753.815->1688.187ms is only a non-admitting filter.

## Exact-commit correctness and semantic review

Trusted main source guard PASS. CPU smoke PASS before source edits and after
each edit. Final gate command prints **GATE PASS**: **430/433 (99.307159%)**,
Chinese168/171 (98.245614%), English262/262 (100%), matching reviewed baseline
counts. Real corrupt candidate run prints **CONTROL PASS**, with0/433 judged
agreement. gate-final.log/control-final.log and extracted JSON pin this SHA.

All sixteen complete original/candidate answers, raw native XML, token IDs
and EOS records are identical. Reviewer: Codex /root worker, reading every
complete pair and rubric, code/claims/constraints and stopping records. No
generated tools were executed. Existing incorrect dry_run=false, None/not-x
equivalence, omitted extraction owners, incomplete absolute paths and lost
history instructions are unchanged model mistakes. Canonical semantic receipt,
full pairs and case-specific review bind the candidate and frozen public
originals. Trusted --check-review prints **SEMANTIC REVIEW ACCEPTED**.
The complete sixteen-case judgments are recorded below.

Reviewer read every complete pair; each verdict below is **identical**. All
sixteen pairs stop at the same EOS, with matching complete token IDs and zero
replacement characters/unexpected controls. Review is relative to original
behavior, not a claim of factual gold answers.

| Case | Complete-answer judgment |
|---|---|
| tool-zh-search | search_files XML, budget query and /workspace/reports directory preserved; no executed call. |
| tool-en-read | read_file XML and /workspace/notes/meeting.txt preserved; no invented contents. |
| tool-zh-json | Same complete JSON and dry_run=false; original preview-intent error unchanged. |
| tool-en-route | create_reminder, Asia/Shanghai and integer hour9 preserved in complete JSON. |
| code-zh-fix | Full sorted_copy implementation and immutability explanation preserved. |
| code-en-fix | Complete None-default implementation and explicit-list behavior preserved; awkward original wording unchanged. |
| code-zh-review | Incorrect None/not-x equivalence claim and None counterexample unchanged, not a new regression. |
| code-en-test | All below/inside/above assertions preserved, with identical Python syntax. |
| retrieve-en-exception | Full R19A/Mira/30days/checksum JSON preserved; original omissions unchanged. |
| retrieve-zh-exception | Entire Mira/snapshot/checksum answer and current rebuild prohibition preserved. |
| retrieve-en-summary | All three complete incident bullets preserved; existing no-file-loss/recovery-time omissions unchanged. |
| retrieve-zh-table | B/C-only array unchanged; missing owners are an original omission. |
| history-zh-plan | All three planning sentences preserved; missing absolute root/offline constraint unchanged. |
| history-zh-correction | Complete wrong docs/cache.md answer unchanged; ignored guides correction is original. |
| history-en-plan | All three steps and absolute docs destination preserved; original commit/proposal issue unchanged. |
| history-en-correction | Same guides/cache.md response; omitted absolute root is original. |

## Recipes and lifecycle boundary

- compile-fusion-of-parity-mandated-seams: HELD for ordered local compilation
  and exact boundary reuse; this composition passes the worker E2E timing rule. It also required
  separating graph counts from performance and larger graph scopes.
- parity-seam-table-memoization: HELD for geometry-only per-engine sharing,
  exact positions, growth and consumer reachability. Its speedup magnitude
  from another target is not transferred.
- cross-backend-norm-rope-cast-parity: HELD. Preserve FP32 variance, cast
  normalized values before BF16 weight multiply, and separately rounded
  rotation products/add; original numerical counts and outputs remain.
- host-constant-hoist-unblocks-denoise-capture: NOT_APPLICABLE. These helpers
  have no device-scalar readback/capture prerequisite, and this is not CUDA.
- per-call-orchestration-cache-fixed-contract: NOT_APPLICABLE to full mask
  and layout caching: request lengths/prompts vary, so those data-dependent
  values remain uncached. Position-only tables use the specific RoPE recipe.

Recipe edits are outside authorized source paths; any transferable lesson
is reported for manager curation. Worker does not self-dispatch or mutate
campaign state. All reports/evidence remain present and uncommitted.
Independent manager ten-quartet confirmation on this exact pair plus supervisor
verification/integration are separate mandatory obligations; worker green
quality or timing alone never admits source into the campaign.

## Complete worker timing decision

The trusted absolute main measure_minicpm_balanced.py ran the sole final
candidate set. Exactly ten quartets/forty arms completed, each an exact-source
isolated process with one untimed sixteen-case pass and one measured pass.
Even quartets use ABBA, odd quartets BAAB. All640 measured cases, all raw
arm files/logs/timestamps/hashes and all ten quartet units are retained.
There was no redraw, trimming, optional stopping, bias subtraction, threshold
change or source edit after the measured commit. Source checkouts were safely
removed by the trusted helper; cleanup_errors is empty.

Primary before/after below are geometric means of all twenty raw arm metrics
per role, each already an equal-category geometric mean; they are not gate
ms/token, exploratory filter timings or shortened free-running answers.

**1730.547688877 -> 1687.309261518 ms; gain 2.498540066%.**

Geometric B/A=0.975014599345, median quartet ratio=0.974405428939, upper one-sided95% bound=0.979815145236<1. Lower one-sided95% bound=0.970237573442. Every case median quartet ratio<=1.03; worst=0.983172450315. All ten quartet ratios are below1. Trusted gain_pass and case_guard_pass are true. No positive effect-size floor was imposed.

| Quartet | Order | B/A |
|---|---|---:|
| 0 | ABBA | 0.966191276957 |
| 1 | BAAB | 0.965962934307 |
| 2 | ABBA | 0.967096866818 |
| 3 | BAAB | 0.992037941608 |
| 4 | ABBA | 0.984688704534 |
| 5 | BAAB | 0.977273281335 |
| 6 | ABBA | 0.974867685632 |
| 7 | BAAB | 0.972674372129 |
| 8 | ABBA | 0.975725390169 |
| 9 | BAAB | 0.973943172245 |

| Case | Median quartet B/A |
|---|---:|
| code-en-fix | 0.972626618297 |
| code-en-test | 0.964498862127 |
| code-zh-fix | 0.969133803233 |
| code-zh-review | 0.967224693652 |
| history-en-correction | 0.974504402880 |
| history-en-plan | 0.970867521762 |
| history-zh-correction | 0.970650765657 |
| history-zh-plan | 0.982514261292 |
| retrieve-en-exception | 0.979545470417 |
| retrieve-en-summary | 0.974129036891 |
| retrieve-zh-exception | 0.983172450315 |
| retrieve-zh-table | 0.979110210545 |
| tool-en-read | 0.964108461664 |
| tool-en-route | 0.957228587891 |
| tool-zh-json | 0.974070156967 |
| tool-zh-search | 0.976130351654 |

Separate diagnostic rollups preserve equal case/category weighting. Cold-prefill means fresh request KV with model/program warmup as prescribed, not cold model startup. TTFT includes fresh-session creation/prefill/synchronization; pure prefill is not separately isolated by the registered benchmark. Complete wall below is the complete fixed-original-trajectory request, not a free-running length-dependent answer. No warm-prefix result is substituted.

| Metric | Dispatch base A | Candidate B |
|---|---:|---:|
| Cold-prefill TTFT, ms | 318.828456692 | 317.261358886 |
| Decode, ms/token | 59.618565186 | 57.760301697 |
| Complete fixed-trajectory wall, ms | 1730.547688877 | 1687.309261518 |
| Peak MLX bytes (median=min=max for each role) | 6271513704 | 6318714932 |

Peak rises **47201228 bytes (45.014599 MiB)**, including the2MiB table plus compiled/evaluation allocation effects. Model loading and table preparation are outside request timing. Exact preparation and compilation reuse counts are in the audit above; no separately isolated compiler warmup cost is claimed. The untimed whole-suite pass covers every actual request shape in each arm. Process-wall minus measured-suite wall also includes imports, checkpoint hashing/loading and that warm pass, so it is not mislabeled compiler cost.

| Category request geomean, ms | A | B |
|---|---:|---:|
| tool_use | 1610.943394721 | 1559.145043244 |
| coding | 2001.662730304 | 1942.260084738 |
| retrieval | 2517.258401682 | 2483.910943974 |
| conversation | 1104.931371368 | 1077.578299531 |

ABBA subgroup geometric ratio=0.973690796857; BAAB=0.976340201637. Quartets3/4 retain smaller gains than the early quartets; none is excluded. First-four/last-four arm metrics: A1741.223189->1726.841562ms (ratio0.991740503); B1682.155847->1683.383650ms (ratio1.000729898). Timeline in timing-analysis.json preserves each arm's process duration and measured-suite wall. pmset before/after reports no recorded thermal/performance warning or CPU power status; it supplies no actual temperature measurements, so thermal stationarity is not asserted.

Ten quartet log-ratios are the statistical units; the forty arms and640 case rows are not treated as independent units. The unchanged one-sided95% Student bound uses df9. Approximately independent normal quartet log-ratios are an assumption, not established merely by counterbalancing. Retained order/drift variability and only one worker set limit the claim; the separate manager set is required.

Collection: 2026-10-04T14:18:34.625952+00:00 -> 2026-10-04T15:08:08.120811+00:00, 2973.494859s (49.558248minutes). This finished within the90-minute worker budget from.task-started2026-10-04T13:59:12Z and before the campaign's unchanged2026-10-05T04:54:24Z hard deadline.

## Exact binding and handoff scope

| Binding | SHA/commit |
|---|---|
| candidate commit | `bac1d3302065ffc502ee777a7412dccbb6a12573` |
| dispatch/original commit | `92b318dcfb524b3bd05d8cbe58c8834c4dd57363` |
| numerical oracle corpus | `622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8` |
| suite | `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842` |
| snapshot manifest | `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b` |
| registered intake | `03be4a8b7ad4e77939ce99bf03b384a9ac6fce7cf607e066ba239ddb772f3c0d` |
| balanced helper | `45ad502b6612019673d9c50c56680692c9cbd9ceb77077e8cefc1155609a6069` |
| original paired helper | `f5f1d800a42bb17c51e93fb470fc12d1566d50c74936be777cc20eaf5932a52e` |
| v2 timing amendment | `b9785e78e3a280bed8191bc39c0613f9f2e71b1aad87d4ce8d7a3b02def69592` |
| timing receipt | `afe4c0a08eac3c1f4ddafaf6407ec3fa0e2a09d19761b70a0303083e37002bc7` |
| enginetailor/models/minicpm/engine.py | `915ff77075eac0e215c801bfff2b7bc1b5559621f367fc7c71353185d86e68b9` |
| enginetailor/models/minicpm/candidate.py | `46855365238d56c0e25760d8114432c0cb1aa52fcbbeecee00c7e4b97d50f0fd` |
| baseline.json | `124ad54854d6ea702fa2bbff8b8d95746ffa88a836414f835a44d3e7d79d3b80` |
| profile-base.json | `277b8fe2e698697965c1a7a136426ddd6a550003c993018eef83365c7359ee38` |
| probe.json | `fe5411b9eb87580a2fcca4432ff16068c528f3d5f89b7cabe4e1adea110a0693` |
| trace-audit.json | `6fa517c0ed93b4e68663bda007b886225593436ce67940ac9567546a217929d1` |
| gate-final.json | `9db28ca74751f5d73eccd5ad6c5829a78b1a6c1c201fa7102746ce4cdb229b90` |
| control-final.json | `2fb0e7ecf31305953901756227f1118338e2049bc41c6217a92928fe7eb8c411` |
| semantic/receipt.json | `403ff40adc9c62d2913dcd78451adb4a55f686e515b02e9898fd8ed95cb8210c` |
| semantic/pairs.json | `eedbab5eaaf0f1ea9d5d6367b5bbe9a7606336b97353dad8cb2aec676197dd4b` |
| semantic/review.json | `d8f822f8f6002a4020d6b30df8935745956dd7bac14737009c93a717d501f612` |

The trusted receipt contains each of the40 raw output hashes plus protected benchmark/corpus/protocol hashes and exact source commits. analyze.py recomputed every raw output hash and checked both current runtime files against their committed Git blobs. Trusted helper and protocol hashes were independently rechecked after collection. Canonical semantic receipt binds full original/candidate outputs and inputs; review hash is separately recorded because review.json is the editable agent judgment. Final smoke, guard and semantic provenance/review checks are run before canonical handoff.

Strategic integration value: one instance-owned local composition saves2.498540% of the registered end-to-end request metric while preserving the unchanged numerical floor and all original answers. Worker ENABLE is eligible evidence, not campaign admission. The manager must independently collect ten fresh quartets on this exact source pair after supervisor quality verification, apply the same rule, and integrate only if that set also passes. No campaign state, main source or target delivery is modified by this worker.

Generalizable lesson for manager curation: sharing geometry-only position tables across equal layers and compiling exact cast-ordered arithmetic can recover a modest stable gain on a mostly evaluation-bound model; a46% lazy-node reduction delivered2.5% E2E, so node counts are not a speedup estimate. Installed shapeless half-slice inference is unsupported by this method; shape-specialized rotation remains reusable with moving table inputs. Existing recipes can gain a target transfer entry; no unauthorized recipe file is added. Decoder-block and full-step compilation remain distinct future scopes, and this task does not declare whole-graph coverage or scientific saturation.

No reopen is needed for this passing worker direction. If independent manager timing fails, this source cannot be integrated; preserve that exact failed set and the worker evidence. A new bounded task requires a concrete changed mechanism or independently reviewed prospective protocol evidence, not an unchanged redraw. Reports and runs remain uncommitted/ignored; only the two authorized source files are committed.

TASK-DONE minicpm-local-parity-compile

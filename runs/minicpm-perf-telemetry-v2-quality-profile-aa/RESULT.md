---
slug: minicpm-perf-telemetry-v2-quality-profile-aa
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1141.7079872897527
metric_after: 1136.2233958270863
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD; cross-backend-norm-rope-cast-parity=HELD; autoregressive-rollout-compounds-fusion-drift=HELD
direction_id: minicpm-perf-telemetry-v2-quality-profile-aa
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Unchanged dispatch source passes own quality, complete semantic coverage and full40 v2 ON A/A worker calibration; selected consumer diagnostics are retained; independent manager full40 confirmation and source admission remain pending.
direction_evidence: RESULT.md,runs/minicpm-perf-telemetry-v2-quality-profile-aa/aa-audit.json,runs/minicpm-perf-telemetry-v2-quality-profile-aa/quality-audit.json,runs/minicpm-perf-telemetry-v2-quality-profile-aa/aa-semantic-review.json,runs/minicpm-perf-telemetry-v2-quality-profile-aa/profile-summary-input-ready.json,runs/minicpm-perf-telemetry-v2-quality-profile-aa/final-audit.json
summary: Successful archive-only measurement STOP; zero source candidates or commits; default remains OFF; complete40 A/A calibration and own gate/control/meaning reviews pass.
---

The bounded read-only task is complete at unchanged full HEAD
`df22b0b8cf10bd820643a0b5325a33b53b99b32b`, equal to `.task-base`, on
`task/minicpm-perf-telemetry-v2-quality-profile-aa`. Source/index diffs are empty. This task has zero authorized
source paths, candidates or commits; the compiled measurement/archive_only
contract overrides the generic source-commit addendum. All evidence and helpers
remain untracked under `runs/minicpm-perf-telemetry-v2-quality-profile-aa/`; root RESULT.md remains uncommitted.
No source qualification, default-ON admission, main/calibration write, delivery,
hardware qualification or scientific saturation is claimed.

The exact target is MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4/16GiB,
BF16 B1, agent-v1 ctx4096/o256, sixteen bilingual real requests in four equal
categories, native checkpoint chat template, greedy nonthinking, natural EOS
and fresh KV per request. Manual ON uses the official BF16 DSpark drafter
`114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, seven proposals and lookup=False;
OFF is the current untapped candidate, not the public rollback. The 41-package
Python3.14 portable venv, MLX0.31.2/MLX-LM0.31.3 and 577 installed source,
extension/header/shader files are unchanged. No dependency/vendor/weight change,
CUDA probe, GPU selection/override, new kernel or source variant was attempted.
The dispatch-owned CUDA_VISIBLE_DEVICES=0 is preserved; actual Metal/MPS jobs
each acquired the common Metal lock exactly once.

There are no legacy-contract warnings or unresolved benchmark parameters.
Dispatch started 2026-10-07T10:27:36Z. The user-pinned worker deadline
2026-10-07T11:42:34Z is earlier than the campaign source cutoff14:02:09Z and
hard deadline16:02:09Z. Model jobs used an earlier11:37:34Z cutoff to reserve
five minutes for report, cleanup, handoff and a supervisor poll; clocks and
acceptance sets were not extended or shortened.

Memory was consulted before measurement: recipes/INDEX.md, EXPERIENCE.md,
the three registered recipes, skills/enginetailor-profiling/SKILL.md, and the
metal-kernelwiki skill with measurement, mlx-custom-rms, mlx-swiglu,
metal-memory-threadgroups, msl-programming and msl-optimization pages and
their primary sources. The registered lessons held: production-length/state
coverage cannot be shortened; qualified BF16 casts/reductions cannot be
silently reassociated; independent teacher forcing and complete real-answer
review remain necessary together. Existing packed residual/norm, compiled
SwiGLU, native SDPA and padded-M1 projection are baselines. Unchanged row-grid,
norm-padding, tap-reuse and whole-prefill/Markov rejects were not replayed.
No new generalizable source mechanism was tested, so no recipe/source draft is
invented. Consultation and primary links are in
`runs/minicpm-perf-telemetry-v2-quality-profile-aa/knowledge-sources.md` and the saved wiki page copies.

The prospective primary hypothesis was that SAME-source manual ON A/A would
satisfy the registered noise anchor after own quality checks. It was falsifiable
by the fixed interval, median/case/timing guards, invalid telemetry, memory,
quality or incomplete semantic coverage. The second diagnostic question was
how actually reached, separately called drafter norm/RoPE/state boundaries
compare with native BF16 M1/small-M projections and the target compiled step.
The worker measured existing consumers only and chose no source candidate.

Own canonical gate prints GATE PASS; the separately executed canonical corrupt
control prints CONTROL PASS. Trusted acceptance_runner supplied this worktree
to the unchanged MAIN authority under one lock per job. The new own MPS corpus
was bound; historical numerical results were not adopted. All three paths have
the following own result (OFF→tapped T1→block retains the same aggregate score):

| Path | Overall | English | Chinese | Corrupt control |
|---|---:|---:|---:|---:|
| Untapped OFF | 430/433 = 99.307159% | 262/262 = 100% | 168/171 = 98.245614% | 0/433 |
| Tapped T1 | 430/433 = 99.307159% | 262/262 = 100% | 168/171 = 98.245614% | 0/433 |
| Multirow block | 430/433 = 99.307159% | 262/262 = 100% | 168/171 = 98.245614% | 0/433 |

All22 genuine state edges pass: accepted-prefix0/3/7; replacement/bonus/model-
derived EOS; budgets1..9; fresh/reversed/repeated request isolation; valid4096
span and context-overflow rejection. Real drafter participation, rollback,
offsets and pending state are retained in the raw gate/control JSON. Gate peak
is8,691,526,926bytes, below16GiB. The control is convicted by the unchanged
registered scorer/thresholds. Full logs and raw measurement JSON are
`gate.log`, `gate.json`, `control.log`, `control.json`; `quality-audit.json`
records their exact hashes and actual statuses, not a replacement judge.

Both canonical complete32 original/candidate pairs were read with their full
input, tools/rubric, texts and finish behavior, using frozen own originals.
OFF16 are identical. ON12 are identical and4 are non-regressing equivalents:
code-zh-fix adds an explanatory word around the unchanged sorting function;
code-zh-review changes the None counterexample to0 (a valid counterexample)
while preserving the original incorrect equivalence assertion;
retrieve-zh-exception paraphrases the local-index rebuild prohibition under
the input's exception scope; retrieve-zh-table adds the previously omitted
B/C descriptions and owners, consistent with the input. Full changed excerpts,
case-specific reasons, original errors/omissions and named reviewer are saved.
Unchanged incorrect dry_run, mutable-default explanation, history constraints
or other frozen-model mistakes are not relabelled as optimization failures.
The trusted --check-review accepts both bound named reviews. The original
failure evidence under semantic-off remains present; successful OFF recovery
is semantic-off/complete, and primary ON is exactly semantic/.

The exact registered benchmark command was executed ONCE, with its caller-owned
single lock wrapper, selection=on, --calibrate and the required aa.json output.
The complete argv/clock/status are in draw-process.json and draw-terminal.json.
It ran10 counterbalanced ABBA/BAAB quartets,40 fresh model arms. Every arm ran
all16 warmup plus16 measured requests:1280 full occurrences,640 warmup and640
measured,80 per case. Both A and B are the same immutable full commit and ON
selection, never an old seed, peer receipt or two source candidates. The sole
draw ran 2026-10-07T10:38:11.081586Z through 2026-10-07T11:15:53.835812Z and exited0.
No arm was trimmed, redrawn, replaced, suppressed or retrospectively re-labelled.

Every raw arm/row was rebound and recomputed with the unchanged trusted reducer.
The full emitted draw equals aa.json byte-derived data, all40 arm records match,
all runtime/source/producer/environment/data/checkpoint identities bind, and
every reducer output agrees. The whole1280 occurrence map references raw log
line/arm/row, warmup flag, case, role, source, selector and full token/text/finish
content hash. Each maps to one of16 fully read unique ON pairs with an explicit
named verdict/reason and complete frozen original/input/candidate texts.
`aa-semantic-review.json` has no pending/uncertain/regressed occurrence. Hash
validation establishes provenance; the meaningful judgments remain the named
worker review rather than a keyword or token-hash test.

| Registered A/A observation | Exact result |
|---|---:|
| SAME-source A absolute metric,20 arms | 1141.707987289753ms |
| SAME-source B absolute metric,20 arms | 1136.223395827086ms |
| B/A geometric quartet ratio | 0.995196152148 |
| Median quartet ratio | 0.997862586526 |
| Registered df9 lower/upper95 one-sided bounds | 0.988710951940 / 1.001723890391 |
| Worst case median ratio | 1.014334371855, code-zh-review |
| Aggregate internal TTFT ratio | 0.997766163264 |
| Aggregate internal TPOT proxy ratio | 0.991546889668 |
| Lifecycle allocator peak | 6631591054bytes |
| ABBA / BAAB geometric ratios | 1.001111504424 / 0.989315752414 |

Calibration PASS: registered bounds contain1; abs(median-1)<=.03; each case
median<=1.03; TTFT/TPOT guards<=1.03 with all16 cases available; peak<=16GiB;
all required host Swapins/Swapouts are nonnegative and monotonic within and
between arms. Whole-host counters increase from {'Swapins': 48632120, 'Swapouts': 61292576} to
{'Swapins': 48906792, 'Swapouts': 61566108}. They remain retained v2 telemetry, without process attribution,
zero-swap veto, paging threshold or causal claim. The same-source point estimate
is noise, not an optimization gain. Native TPOT is exactly
`(complete request latency including EOS handling and tokenizer decoding -
internal first-token time)/(visible output tokens - 1)`, excluding final EOS;
undefined for zero/one visible token. It is not emission spacing, HTTP or client
TTFT/TPOT. All individual ratios and available cases remain in the raw receipt.

Canonical mode absolute observations are OFF=1577.816165875021ms
from a separate fresh16-case warmup+16-case measured diagnostic arm, and manual
ON=1138.962390231245ms as the geometric absolute metric over the complete40
registered A/A arms. The OFF arm is clearly labelled off-absolute and never
mixed into calibration, gain/default admission or a shortened paired set. Its32
complete answers are reviewed; the two line-observer, two dependency-inclusive
and two input-ready ON diagnostic requests also match complete reviewed pairs.
`diagnostic-semantic-review.json` covers36 occurrences and
`input-ready-semantic-review.json` covers the additional2. Different collection
scopes mean these OFF/ON numbers cannot establish an admitted paired mode gain.

Fresh selected OFF attribution reused unchanged trusted profile_selected.py at
this exact source. Its historical registered teacher trajectories are auxiliary
diagnostics only, not this experiment's originals or numerical acceptance.
Local graph scope: norm traces1, rotation32. Decoder-block scope:0 hits/traces,
with prefill shape and growth/state fallback reasons recorded. Full target
decode-step scope:415 warmup hits,454 after diagnostics,4 traces, capacity
buckets256/512/2048/2304. The separate own OFF absolute arm reaches830 hits
after both full suites. ON full-suite warmup reaches142 target-step hits/4
traces and161 after two traced requests, with no step fallback in that observer;
separate verify_* counters are absent (null), not claimed as extra coverage.
Native prefill/final-row projection and local seams remain selected. Target
full-step computation is compiled; whole drafter/proposal, rollback, emission
and complete generation scheduling are not captured as a single whole-step
graph. Five-layer drafter calls retain public/native boundaries; compiled silu
is not evidence of whole-FFN/proposal compilation. Common-optimization/search
coverage and same-schedule removable headroom remain unresolved, not saturation.

OFF two-case median decode completion is55.881125/56.401270ms and construction
share5.132911%/3.188103%; those shares can overlap dependent work and cannot be
called isolated CPU busy or removable latency. Full-vocabulary prefill-head
probes63.804958/582.459167ms deliberately project all prompt rows, unlike the
selected last-row head, so they are not its cost. ON line residence ranks
dependent target evaluation/prefill and verification above proposal and state
trim: tool-zh-search prefill496.177542ms, draft329.382541ms, verify856.635667ms;
retrieve-en-exception prefill2769.885792ms, draft238.164333ms, verify575.594084ms.
The actual schedule proposes84/49 tokens in12/7 calls and accepts12/34 with0
fallback calls. Python residence is inclusive/nested and nonadditive, including
waits, tracing and formatting; these values are not physical shader busy or
recoverable phase shares.

The first consumer observer retained dependency-inclusive call→completion
scopes. Its first shared-head call included lazy prefill input evaluation
(487.691625/2754.552833ms), so attributing its family total to projection would
be wrong. A separately labelled input-ready observer then evaluated explicit
array inputs BEFORE the timed interval and retained input-materialization time
separately. No existing result was overwritten, no alternative runtime math was
introduced, and no primary acceptance timing was repeated. Complete amended
script/diff rationale/terminal status are in input-ready-observer-amendment.json
and input-ready-terminal.json. This changes materialization/scheduling and is
still a diagnostic, not acceptance timing.

Input-ready consumer ranking (calls / sum host construction+forced completion ms):

| Complete request | Native projections | Separately called draft norms | Separately called draft RoPE | Compiled target verify step |
|---|---:|---:|---:|---:|
| tool-zh-search | 649 / 509.385762 | 324 / 90.516748 | 180 / 50.940716 | 12 / 895.763417 |
| retrieve-en-exception | 379 / 331.002548 | 189 / 45.953291 | 105 / 24.066125 | 7 / 570.525625 |

tool-zh-search: native shared output-head M1=6.302667ms (one prefill occurrence), M7 median=9.693499ms (12 calls); Markov M1 median=1.051125ms/84 calls. These are input-ready host completion observations, not isolated shader cycles.
retrieve-en-exception: native shared output-head M1=23.548042ms (one prefill occurrence), M7 median=9.736167ms (7 calls); Markov M1 median=0.982166ms/49 calls. These are input-ready host completion observations, not isolated shader cycles.

Projection completion exceeds the sum of separately called norm/RoPE completion
in both instrumented requests. Norm+RoPE has a serial diagnostic upper envelope
of141.457464ms and70.019416ms if every observed completion cost could vanish;
the lower recoverable bound is0. Native shared-head totals have analogous
upper completion envelopes122.303374ms/90.972586ms; Markov89.898082ms/
50.338000ms. These are bounds within the deliberately altered serial schedule,
not removable E2E shares or an implementation ceiling. No shader capture,
instruction/dispatch counts, measured bandwidth, occupancy, spill, SIMD vector
load/coalescing proof or same-schedule decomposition was collected. Thus the
actual model-gain envelope remains unknown. A future mechanism hypothesis
would be falsified by failed preserved BF16/state quality or the prospectively
registered independent full paired stability test; neither host primitive cost
nor old inclusive phase shares alone can admit it. Manager chooses any next
source-distinct consumer only after all independent/prerequisite evidence.

Reached geometry is concrete: target traced padded batched-M1 views for
(1,8,2048)/(1,8,6144) use explicit strides(2049,2048,1)/(6145,6144,1), shared
weight transpose/batch view and owned row padding. Last read
`(rows-1)*(K+1)+(K-1) < rows*(K+1)` stays inside owned storage. The native shared
head receives BF16(1,1,2048)/(1,7,2048), with N130560; Markov receives BF16
(1,256), N130560. Context projection reaches BF16342/2029-row prefill and
1..8-row pending contexts, K10240→2048. Drafter input/post norms reach
(1,7,2048), q_norm reaches(1,7,16,128), k_norm reaches context/block two-KV-head
rows, and RoPE receives transposed BF16 Q(1,16,7,128) and context/block K rows.
Public array strides are unavailable and recorded null; explicit as_strided
API geometry does not prove physical shader dispatch or SIMD coalescing.
tool-zh-search: pending context [1, 1, 10240], retained full taps [1, 8, 10240], first target KV shape [1, 2, 512, 128], first draft KV shape [1, 2, 512, 128].
retrieve-en-exception: pending context [1, 3, 10240], retained full taps [1, 8, 10240], first target KV shape [1, 2, 2304, 128], first draft KV shape [1, 2, 2292, 128].

The existing target packed kernel remains fixed2048/TG256, eight elements per
thread, FP32 squares/reduction, eight SIMD partials and explicit threadgroup
barriers. It rounds residual x+delta to BF16 before the reduction, normalizes
in FP32, casts the normalized value to BF16 before BF16 weight multiplication,
and owns the rounded residual plus normalized outputs in one packed allocation.
Target norm/RoPE order, state publication/trim ownership and native drafter
BF16 boundaries are unchanged. Source expressions do not prove vector loads,
bank behavior or register pressure. Actual mx.device_info is Apple M4,
applegpu_g16g,17,179,869,184bytes physical unified memory; recommended working
set12,713,115,648bytes. Installed metal_kernel signature has name/input_names/
output_names/source/header/ensure_row_contiguous/atomic_outputs and no
compile_options. The [version-pinned API](https://github.com/ml-explore/mlx/blob/v0.31.2/python/src/fast.cpp)
and [Apple capabilities](https://developer.apple.com/metal/capabilities/) were
checked; no M5 TensorOps or absent newer API is assumed. All primary-source
mechanism links and limitations remain in knowledge-sources.md.

Launch and audit ambiguities are retained. Initial OFF semantic collection
failed before inference because nearby profile.py shadowed Python's stdlib
profile, surfacing as a Transformers AutoTokenizer import error. Safe-path
import succeeds in the identical frozen venv. Trusted direct scripts and
children now use -P/PYTHONSAFEPATH=1; CPU -m smoke/handoff unset that variable
because the repository package is not installed. No missing dependency was
patched or installed. All failed evidence remains under semantic-off; its
successful nested complete/ collection is within the required OFF root. The
ON observer differs from archived seed_profile.py only in worktree/evidence
paths; trusted-tool-copies.json and copied producer bytes preserve its hash.
The cleanup helper initially included an unrelated lock wrapper by filename;
cleanup-audit-scope-note.md records the correction to task producers/exact common
Metal lock scope. No foreign process was terminated or device changed.

CPU full package smoke and MiniCPM scorer smoke PASS before collection, after
profiles and after the input-ready diagnostic. These are import/scorer checks,
not target qualification. All owned model jobs exit0, the primary draw's lock
is released, task model processes and temporary baseline worktrees are gone,
and the common lock was nonblocking-acquired/released in final-audit.json.
Input-ready observer's post-close active allocator report5,681,065,050bytes
includes still-live observer/compiled-function references inside that process;
it is not asserted zero. The process subsequently exited before its lock job
returned, and the final process/lock audit proves no task model remains resident.

Exact key hashes:

| Artifact | SHA256 |
|---|---|
| Own frozen original | 118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3 |
| Own fixed inputs | 1699362543cd3ec34e7eaceb8c1d24312cb5bb7d87e84510a85ea8869c7730a4 |
| Original receipt / request | a47e0c9a0b598b86b1a9a706d02fb1d9730f3ea83119b2bad12d4fb75451c663 / 75c622275c6126bdfa5d5024019e5d480ee27b64234da274facb6a603ac3d600 |
| Independent MPS oracle / receipt | 0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c / 090ce8195f0c3740c98e18c4c01aa3a351e9694b9278d3414db742185c218c2e |
| Suite | 9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842 |
| Target snapshot manifest | c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b |
| Trusted benchmark | d63e65ae7d85fbb5fadcf31d1100c999c7560b1f53e77babe4d32064df073297 |
| Trusted performance pins | 8c01bcbd0353a58819710f7bf89b15e24e9c87550f2307ab19f981ac94fe3936 |
| Local / linked owner amendments | beafc59003045cacad1fa0ff60420746a459072a334d790e524dac7b2183e149 / 73f962e868da201402017da02e0c3b6fa1fe2861fbf9c5993ff28a4b2b68dade |
| Exact completed aa.json | 0886f5434c531384d7b379e62add1fec20821815eccf2daf2d2d901fc18b1bad |
| Raw aa.log | d30229e230c0c4f7064a6934ccbf96e0a606beed7a282d66ad4dc069dcf4d9e4 |
| Full1280 semantic mapping | d2ebac02c2d1ca473cba47ae0114f918354037021cc55d6e42b82c52bdff86f7 |
| Initial environment / installed-runtime inventory | 79ca7d9292c7e91ea76b9f10a8121f7ac104f698cf215545d69438ac1a004ff3 / 1aee2bc2244b12f4b674b4c75af8dd742e6571ef0f6a754c3fd6eb7e0fe221e7 |
| Durable evidence inventory | 8361fb70c329bc1d8770cd8062cf901992698c4a75de9024eceedadfc02523fe |

environment-initial.json binds full package/platform/source/task/producer pins
and byte-identical frozen provenance copies. installed-runtime-pins.json binds
the577 installed MLX/MLX-LM source/binary/header/shader bytes; final-audit.json
rechecks them. evidence-manifest.json inventories every existing durable run
file and hash, including complete outputs, named reviews, original failed
collection, observer scripts, raw profiles, producer copies and full arm logs.
The temporary checkout/cache area is excluded from that durable inventory,
retained locally and proved to contain no registered leftover worktree.

Verdict STOP is the TASK-mandated successful archive-only outcome. The primary
hypothesis passed at worker scope; it does not authorize gain/source/default
admission or a direction saturation/abandonment claim. Independent manager
full40 raw/pin/environment/semantic verification and complete fresh40 confirmation
are still pending. Reopen only through manager-owned exact proof archival,
the prospective independent confirmation and remaining floor/headroom
prerequisites, followed by a separately registered bounded source TASK if
appropriate; never by repeating this unchanged draw or retrofitting thresholds.
Canonical worker_handoff must report HANDOFF READY before the TUI completion
marker; its log and supervisor-observation evidence are saved after this report.

TASK-DONE minicpm-perf-telemetry-v2-quality-profile-aa

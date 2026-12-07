---
slug: clef-mlx-cache-1g-v2
verdict: FAIL
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: inventory-064-zh latency +0.3520105945%; all-six-positive rule failed; no output regression
metric_name: screen6_geomean_request_ms
metric_before: 6567.117948480863
metric_after: 6096.935947397898
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater=NOT_APPLICABLE;prefill-fp8-board-8gb-weightprep-cpu-stage-defrag=NOT_APPLICABLE;growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: clef-layout-memory
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The fixed cache cap reduced retained free buffers but one of six paired requests regressed, so the unchanged all-positive latency rule rejected the combined candidate.
direction_evidence: RESULT.md,runs/clef-mlx-cache-1g-v2/gate.log,runs/clef-mlx-cache-1g-v2/saved-evidence-audit.json,runs/clef-mlx-cache-1g-v2/observer-summary.json
summary: GATE FAIL on the all-six-positive rule despite exact outputs and a 7.159639963% aggregate reduction; reject and archive.
---

The single authorized gate rejected candidate `c508902f46c26d9871311d0fda320bd18b3f23cd`.
The six-case geometric mean improved, but `inventory-064-zh` regressed by
0.3520105945%. The task prospectively requires every pair to improve. No source
integration is eligible. `default_on: true` describes this isolated candidate
branch only. The dispatch baseline `a12463d0fb7a303a72cf5329095e8eab570a7488` remains the rollback.
`TESTED_STOP` records a measured performance rejection rather than a correctness
failure. This result does not close the campaign direction as impossible.

The target remained Clef-Flash 9B at revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`, Apple M1 Pro 16 GiB, MLX 0.32.3,
MLX-LM 0.32.0 and MLX-VLM 0.7.4. The affine Q4/group64 backbone, BF16 joint
schema head and original vision weights were unchanged. Requests were serial
text-only batch 1, max input 4096, `truncate=False`, with complete raw
probabilities. Inference used the pinned `clef-flash-env` and supplied external
model snapshot. Dispatch-owned `CUDA_VISIBLE_DEVICES=0` was retained.

Memory and evidence preceded the edit. I read the campaign objective and
request-cap-v2 amendment, recipes/INDEX.md and the Clef experience record, the
three declared recipes, the registered focused intake, and owner Metal
KernelWiki at `8e3f14dbc198a9379e55dee5a31938dde085101f`. Relevant wiki entries
were `mlx-qmm-path-comparison` and `quantized-matmul-validation`. The exact
archived prior RESULT, diff, saved-evidence audit, VM deltas and complete-MLP
probe were consulted. The prior candidate remains FAIL: it had exact outputs,
but two requests regressed over 3% and aggregate gain missed the noise floor.

The stock profile, SHA256
`eeaddc9c5c18ffe1a7d30ac7e3be1c3887a4b63ebaf1af43141e1c62a12e099b`, recorded
32-MLP diagnostic totals of 2220.36, 9722.90 and 18506.99 ms at
T=405, 1873 and 3514. These synchronized intervention times rank consumers;
they are not additive GPU shares or a calibrated recoverable ceiling. The old
isolated dense-MLP medians were lower at all six layer/shape points with exact
outputs, but each operation added 288 MiB peak active memory. No isolated
filter, new profile, activation capture or extra model preflight ran here.

The [prospective hypothesis](runs/clef-mlx-cache-1g-v2/HYPOTHESIS.md) was that
limiting free-buffer retention could make the existing dense route useful
under this session's memory pressure. This comparison tests the combined MLP
route and memory policy against stock. It does not isolate the cache cap's
causal contribution or prove why the previous round slowed.

`engine.py` was restored exactly from
`8bf803e4e50c331bda28b22dc9c7e77af3ab1b0f`, whose file SHA256 was
`2fcf61c4630456ca443242539d6ecb0161b573d1ffbfb22670cdf551c4b8df86`.
The only additions to that source were `mx.set_cache_limit(1 << 30)` before
`load_stock` and one log of the returned old limit. The candidate SHA256 is
`f4e1893c23380279a09f56febb6f4d56c052ddf34c82a643b28c5de857a32fbb`.
The arm logged `old=16320875724 new=1073741824` exactly once before its first
request. The PerCallDenseMLP arithmetic, original packed projection objects,
existing compiled SwiGLU and all 32 replacements remain byte-for-byte unchanged.
No dense weights persist across calls. The baseline has no cache setter.

The [pinned allocator source](https://github.com/ml-explore/mlx/blob/64ea011cb65f14d9ce2737e60db9a4ae91ed7441/mlx/backend/metal/allocator.cpp)
and installed type stub support the reviewed free-cache semantics. The cap
controls free cached buffers, not active tensors, RSS, wired memory or swap.
It trims during allocation rather than flushing immediately, and recycling
one buffer can overshoot. No memory/wired limit, per-request flushing, CPU
staging, environment, weight, oracle or gate change was made. Source provenance
and the exact diff are in [provenance.json](runs/clef-mlx-cache-1g-v2/provenance.json)
and [candidate.diff.patch](runs/clef-mlx-cache-1g-v2/candidate.diff.patch).
The bound arm imported this engine and executed its constructor. No GPU trace
identifies generated Metal pipeline names.

Both [before](runs/clef-mlx-cache-1g-v2/smoke-before.log) and
[after](runs/clef-mlx-cache-1g-v2/smoke-after.log) CPU smoke passed with
`qwen-tts-env/reference-venv`. The actual branch
[guard](runs/clef-mlx-cache-1g-v2/guard.log) passed with warnings treated as
errors. An earlier attempt to request guard help treated `--help` as a branch
and failed argument resolution; it did not inspect this candidate. The proper
branch/worktree invocation produced the recorded PASS.

The candidate was committed before the single invocation of
`python -m enginetailor.models.clef_flash.explore_gate`. The
[launcher](runs/clef-mlx-cache-1g-v2/run_gate.sh) held
`/tmp/enginetailor-metal.lock`, then used the external campaign runner with a
1800-second deadline bound. The gate exited 1 with
`GATE FAIL: ValueError exploratory paired gain or independent anchor confirmation failed`.
[Gate log](runs/clef-mlx-cache-1g-v2/gate.log). Source has not changed since.

| Case | Input tokens | Baseline ms | Candidate ms | Latency reduction |
|---|---:|---:|---:|---:|
| eligibility-01-en | 405 | 3194.935708 | 2640.373875 | 17.357527152% |
| incidents-06-zh | 434 | 3493.6685 | 3122.595209 | 10.621307975% |
| inventory-008-en | 448 | 3365.996375 | 2990.526792 | 11.154782750% |
| inventory-064-zh | 1873 | 13329.499375 | 13376.420625 | -0.352010595% |
| inventory-128-en | 3514 | 25051.212875 | 24785.542625 | 1.060508532% |
| inventory-024-zh | 853 | 6393.64975 | 6283.514667 | 1.722569851% |

`screen6_geomean_request_ms` was **6567.117948480863 ms to
6096.935947397898 ms**, a reduction of `0.0715963996339869`.
This exceeds the frozen A/A drift `0.04074596377288886`. The largest
regression is below 3%, but the independent all-six-positive requirement fails.
These are six distinct paired cases with one timed sample per arm, not five
repeated blocks or a reproducible deployment speedup claim. The immutable
request-cap amendment controls the schedule. The report does not remove the
losing sample or reinterpret the bar after measurement.

Both arms warmed on `inventory-064-zh`: 13301.763 ms for baseline and
10791.192042 ms for candidate. The candidate's two correctness-only calls were
`routing-06-en` at 2684.506917 ms and `tools-05-zh` at 3011.628917 ms. They are
excluded from the six-case metric. Every actual request succeeded. The shared
ledger contains **worker=16, verifier=0, total=16/20**, with seven baseline and
nine candidate calls. The four supervisor calls remain unspent. There is no
independent warmed-anchor confirmation and no sealed worker PASS receipt,
because the gate stopped at performance rejection. No redraw is permitted.
The ledger, complete outputs, source bindings and arm logs remain in
[runs/clef-mlx-cache-1g-v2/request-protocol](runs/clef-mlx-cache-1g-v2/request-protocol).

The saved-data audit found every one of the 16 observations exactly equal to
its frozen original, including encoded inputs, logits, full vectors and
SystemOne fields. The eight selected cases contain 20 decisions and 52
probability entries. Maximum and mean probability error are both 0.0, all
language/type labels agree, and no deterministic rule or category worsened.
I read all complete request states and original/candidate answers. The English
routing case retains its stock error: severity level 1 has probability
0.47217249870300293 versus level 0 at 0.4576452672481537, although the payment
system works. The score remains 0.6125. The refund denial, Chinese incident
routing, all four inventory decisions and tool-approval answers retain their
meaning without dropped fields or truncation. The exact
[pairs](runs/clef-mlx-cache-1g-v2/failed-gate-pairs.jsonl) and
[case-specific review](runs/clef-mlx-cache-1g-v2/failed-gate-review.json) bind this
judgment to the measured commit and original corpus. This post-failure review
does not replace gate acceptance or 542-case qualification.

CPU-only corrupt-output controls rejected a probability swap, NaN and a missing
case ID for their intended numerical or coverage reasons. The unchanged trusted
comparison functions produced [fidelity.json](runs/clef-mlx-cache-1g-v2/fidelity.json)
and [corruption-controls.json](runs/clef-mlx-cache-1g-v2/corruption-controls.json).
`python3 runs/clef-mlx-cache-1g-v2/audit_saved.py` replays the saved-data checks,
review/source binding and metrics without model calls. Its
[audit](runs/clef-mlx-cache-1g-v2/saved-evidence-audit.json) explicitly retains FAIL.

| MLX memory, bytes | Baseline | Candidate |
|---|---:|---:|
| Retained active after every request | 6194253310 | 6194253310 |
| Lifetime peak | 7137068316 | 7381487218 |
| Minimum sampled end-of-request cache | 1135390292 | 992404512 |
| Maximum sampled end-of-request cache | 5352250724 | 1073453416 |
| Final free cache | 5352250724 | 1066134050 |

The cache reduction is observed. Active memory did not grow across worker
requests, but the independent repeated-anchor memory guard was not run. Lifetime
peaks were not reset per case and cannot identify a case's transient allocation.
They do not establish fragmentation or paging causality.

The bounded [observer source](runs/clef-mlx-cache-1g-v2/observe_gate.py) and
[raw samples](runs/clef-mlx-cache-1g-v2/observer/samples.jsonl) preserve UTC and
monotonic clocks, arm PID/start time, RSS/pageins, VM counters, swap usage,
ledger claims and newly observed arm-log text. There were 168 samples over
167.00461525 seconds, with median interval 0.999981291 seconds and range
0.9722725 to 1.027655416 seconds. There were no command errors or gaps over
1.25 seconds. All 16 claims and completions were observed. Gate, both arm
processes and the observer exited; no observer service remains.

During the sampled baseline PID window, system-wide swap-ins increased by
2457812992 bytes and swap-outs by 9311158272 bytes. During the candidate PID
window, they increased by 3221372928 and 3882450944 bytes. These windows include
loading and request work and exclude unsampled boundary slivers. They have
unequal request inventories. They are not per-process swap measurements or
exact request intervals. RSS maxima were 826192 KiB and 1053648 KiB; ps pageins
reported zero throughout both arms. RSS omits parts of Metal accounting and
must not replace MLX active memory. Other applications remained resident and
were recorded at arm boundaries. No unrelated process was killed or system
cache flushed. Observer overhead, thermal state and temporal drift are not
isolated. The [summary](runs/clef-mlx-cache-1g-v2/observer-summary.json) records
these limits and all raw-source associations.

All three recipe mechanisms are NOT_APPLICABLE literally to this target.
`prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater` motivated measuring
retained free buffers, but its CUDA/WSL2 empty-cache and PCIe-spill mechanism is
not established on MLX. `prefill-fp8-board-8gb-weightprep-cpu-stage-defrag`
prevented conflating cache with fragmentation; its FP8 CPU-staging mechanism
was neither applicable nor permitted. `growing-window-ramp-cost-is-first-touch`
warned against attributing shape-order effects to a cache policy. This workload
has no growing rollout, and its fixed warmup/order schedule was preserved.
No new recipe is proposed because this trial has not identified the causal
mechanism behind its mixed request timings.

Floor 1.8 received a bounded native-backend memory-policy trial. This rejected
result does not close host synchronization, compiler, full-block or whole-forward
graph coverage. A future manager-authorized task would need new measured evidence
supporting a distinct memory/consumer mechanism and a prospective contract.
This round is terminal and must not be redrawn. Only `engine.py` is committed;
RESULT.md and runs/** stay untracked for supervisor archival. Final full-suite
quality, independent confirmation and target delivery remain unqualified.

TASK-DONE clef-mlx-cache-1g-v2

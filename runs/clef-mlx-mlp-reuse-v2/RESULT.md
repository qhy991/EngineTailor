---
slug: clef-mlx-mlp-reuse-v2
verdict: FAIL
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: inventory-128-en latency +9.31099339%; inventory-024-zh latency +8.84298239%; no output regression
metric_name: screen6_geomean_request_ms
metric_before: 6876.060880066752
metric_after: 6597.467937425788
metric_direction: lower
metric_level: L1
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: clef-same-precision-gemm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Two of six paired requests regressed beyond 3% and the geometric-mean reduction missed the fixed A/A floor despite exact saved outputs.
direction_evidence: RESULT.md,runs/clef-mlx-mlp-reuse-v2/gate.log,runs/clef-mlx-mlp-reuse-v2/saved-evidence-audit.json
summary: GATE FAIL on performance; eight outputs exact; reject this candidate and archive only.
---

The single authorized gate draw rejected candidate `8bf803e4e50c331bda28b22dc9c7e77af3ab1b0f`.
Do not integrate it. `verdict: FAIL` records the red acceptance gate;
`TESTED_STOP` records a measured performance rejection rather than a correctness
failure. The candidate is default-on only in this isolated experiment branch,
which preserves its exact measured source for archival. No campaign or main
source was changed. The protected stock loader and dispatch base
`a12463d0fb7a303a72cf5329095e8eab570a7488` remain the rollback.

The fixed target was Clef-Flash 9B revision
`b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`, Apple M1 Pro 16 GiB, original affine
Q4/group64 backbone and BF16 joint head. Requests remained serial text-only B1,
with max input 4096 and `truncate=False`. The pinned clef-flash-env, external
model snapshot and dispatch-owned `CUDA_VISIBLE_DEVICES=0` were retained.
MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4 were unchanged.

Memory and evidence preceded implementation. I read the two declared recipes,
the focused intake/review, the campaign objective and request-cap-v2 amendment,
and owner Metal KernelWiki at `8e3f14dbc198a9379e55dee5a31938dde085101f`.
The relevant wiki entries were `mlx-qmm-path-comparison` and
`quantized-matmul-validation`. The stock profile, SHA256
`eeaddc9c5c18ffe1a7d30ac7e3be1c3887a4b63ebaf1af43141e1c62a12e099b`, recorded
32 complete MLP diagnostic totals of 2220.36/9722.90/18506.99 ms at
T=405/1873/3514. These synchronized interventions rank consumers; they do not
establish additive GPU shares or a recoverable roofline ceiling.
Source and evidence hashes are in [provenance.json](runs/clef-mlx-mlp-reuse-v2/provenance.json).

The hypothesis, recorded in [HYPOTHESIS.md](runs/clef-mlx-mlp-reuse-v2/HYPOTHESIS.md),
was that native dense matmul would amortize per-call dequantization inside the
complete gate/up, existing compiled SwiGLU, and down consumer. The admitted
[MLX issue 4621](https://github.com/ml-explore/mlx/issues/4621) motivated this
route on another device; its threshold and percentages were not transferred.
`engine.py` replaces all 32 MLP modules, reusing the exact original projection
objects and their packed weights/scales/biases. Each call materializes decoded
weights, then discards them. It adds no quantization, resident dense portfolio,
custom Metal kernel, head change or activation-only compilation wrapper.

The actual selected Python route is
`enginetailor.models.clef_flash.engine.load.<locals>.PerCallDenseMLP.__call__`,
which calls MLX `dequantize`, matmul and the installed compiled `swiglu`.
[Wiring evidence](runs/clef-mlx-mlp-reuse-v2/wiring.json) confirms all 32 modules
share their original projection objects and exercises selected layers 0 and 31.
There is no shape or environment fallback. This establishes the selected library
path; no GPU trace was collected to identify generated Metal pipeline names.

The isolated filter used real checkpoint weights from layers 0 and 31 with
seeded synthetic BF16 inputs, not captured real activations. It evaluated all
output rows, used two warmups per route, then five alternating AB/BA pairs.
Per-call conversion and temporaries were inside synchronized timings.

| Layer | T | Stock MLP median ms | Per-call dense median ms |
|---|---:|---:|---:|
| 0 | 405 | 61.858333 | 54.434167 |
| 0 | 1873 | 275.852542 | 212.426042 |
| 0 | 3514 | 515.840292 | 386.857666 |
| 31 | 405 | 61.742792 | 53.100375 |
| 31 | 1873 | 272.278 | 213.545333 |
| 31 | 3514 | 522.724583 | 388.609 |

All six output comparisons were exact and finite. Each dense operation raised
peak active memory by 301989888 bytes, or 288 MiB, while retained active memory
was unchanged. Full samples, ranges and memory fields are in
[probe_mlp.json](runs/clef-mlx-mlp-reuse-v2/probe_mlp.json); the runnable diagnostic
is [probe_mlp.py](runs/clef-mlx-mlp-reuse-v2/probe_mlp.py). This filter was not
accepted as evidence of a complete-request gain.

The unchanged gate ran once under `/tmp/enginetailor-metal.lock`, with the
campaign's external `run-bounded.py --seconds 1800` timeout after lock acquisition.
It exited 1 with `GATE FAIL: ValueError exploratory paired gain or independent
anchor confirmation failed`. Both CPU smoke runs and the protected-source guard
passed. Logs: [before smoke](runs/clef-mlx-mlp-reuse-v2/smoke-before.log),
[after smoke](runs/clef-mlx-mlp-reuse-v2/smoke-after.log),
[guard](runs/clef-mlx-mlp-reuse-v2/guard.log), and
[gate](runs/clef-mlx-mlp-reuse-v2/gate.log).

The six-case geometric means were **6876.060880066752 ms ->
6597.467937425788 ms**. The reduction was
`0.040516357766492095`, below the frozen noise floor
`0.04074596377288886`. Four paired cases improved, but two regressed by
more than the 3% limit. This is one fixed screening sample, not repeated-block
performance evidence or final qualification.

| Case | Tokens | Baseline ms | Candidate ms | Latency reduction |
|---|---:|---:|---:|---:|
| eligibility-01-en | 405 | 3424.626875 | 3041.46 | 11.18857292% |
| incidents-06-zh | 434 | 3629.330041 | 3257.253042 | 10.25194719% |
| inventory-008-en | 448 | 3471.102084 | 3243.648375 | 6.55278075% |
| inventory-064-zh | 1873 | 14166.15825 | 12472.48525 | 11.95576789% |
| inventory-128-en | 3514 | 25939.136125 | 28354.327375 | -9.31099339% |
| inventory-024-zh | 853 | 6666.894333 | 7256.446625 | -8.84298239% |

The gate fails before sealing `worker.json` or requesting semantic review when
this performance rule fails. There is therefore no sealed worker PASS receipt.
The exact metric values above were recomputed, without inference, by the
unchanged gate's `performance(..., require_gain=False)` function from the bound
arm outputs. [saved-evidence-audit.json](runs/clef-mlx-mlp-reuse-v2/saved-evidence-audit.json)
records that diagnostic and explicitly retains `gate: FAIL`.

All 16 actual worker requests succeeded: 7 baseline and 9 candidate. The shared
ledger has **worker=16, verifier=0, total=16/20**. Four verifier requests remain
unspent; independent confirmation was not obtained. No additional full-model
preflight, activation capture, standalone benchmark, redraw, legacy full gate
or 542-output recollection ran. The ledger, scope, inputs, raw complete outputs
and arm logs are mirrored under
[runs/clef-mlx-mlp-reuse-v2/request-protocol](runs/clef-mlx-mlp-reuse-v2/request-protocol).
Do not reset this round or rerun its worker gate.

After the performance failure I used only saved data to finish correctness and
semantic review. All eight inputs, 20 decisions, 52 probability entries, logits
and SystemOne answers exactly match the frozen originals. Probability max/mean
absolute error is 0.0; every language/type label agrees. I read all complete
records and output pairs. The routing case retains the stock severity error:
level 1 has probability 0.47217249870300293 versus level 0's 0.4576452672481537,
although the payment system works. Its score remains 0.6125. The other cases
retain denial, incident routing, inventory and tool-approval behavior without
omissions or truncation. This unchanged stock mistake is not a candidate failure.

The bound [review](runs/clef-mlx-mlp-reuse-v2/failed-gate-review.json) and
[complete pairs](runs/clef-mlx-mlp-reuse-v2/failed-gate-pairs.jsonl) preserve that
judgment. CPU corruption controls rejected swapped probabilities, NaN and a
missing ID. [audit_saved.py](runs/clef-mlx-mlp-reuse-v2/audit_saved.py) replays the
checks, validates the semantic review and claim/source binding, and confirms
that performance remains failed. Run it with Python from this checkout; it
issues no model requests. [Audit output](runs/clef-mlx-mlp-reuse-v2/saved-evidence-audit.log).

Retained model active memory was 6194253310 bytes after every request in both
arms. Lifetime peak was 7152667244 bytes for baseline and 7323913986 for candidate;
these are not independently reset per-case peaks. Final allocator cache was
5352236394 and 3889076202 bytes, respectively. System-wide counters increased by
7630946304 bytes of swap-ins and 12778356736 bytes of swap-outs across the gate
window. [VM snapshots/deltas](runs/clef-mlx-mlp-reuse-v2/vm-delta.json) show memory
pressure in this session, but cannot assign it to an arm, request or process.
No trace proves why the two cases slowed. This uncertainty does not overturn the
prospective rejection or justify another draw.

Recipe outcomes: `single-launch-bytes-set-the-bandwidth-roofline` is
NOT_APPLICABLE to its literal CUDA small-M bandwidth mechanism; no calibrated
M1 Pro bandwidth ceiling was claimed. Its measurement warning kept the profile
from becoming a promised speedup. `native-fragment-reachability-gates-fuse` HELD
as a reachability requirement: the selected complete consumer and original
parameters were checked before timing, and the full request decided acceptance.
Its CUDA fragment-specific zero-ceiling conclusion was not transferred.
No new recipe is proposed: the isolated gain and full-request failure are
observed, but the failure's causal mechanism is unresolved. Claiming an ANTI
mechanism from this sample would overstate the evidence.

A separately authorized task could reopen the direction after process/case-bound
memory or timing evidence explains the failure and supports a prospective test.
The current task is terminal. The rejected source stays on its isolated branch
for archival only, and its exact diff is also saved with the evidence. Full-suite
quality, independent confirmation and target delivery remain unqualified.
Only `engine.py` was committed; this report and every `runs/**` artifact remain
uncommitted. The source was not changed after the gate.

TASK-DONE clef-mlx-mlp-reuse-v2

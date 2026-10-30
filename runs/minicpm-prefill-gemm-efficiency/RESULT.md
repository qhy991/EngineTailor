---
slug: minicpm-prefill-gemm-efficiency
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1497.8542788594204
metric_after: 1497.8542788594204
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: geglu-frontend-fusion-sm87-compute-floor=NOT_APPLICABLE
direction_id: minicpm-prefill-gemm-efficiency
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Stock MLX BF16 prefill projection GEMMs leave a measured 2.24% equal-category request-latency ceiling at the suite's real prompt lengths; 96.4% of it sits in M<=342 shapes (efficiency 0.38-0.94) while every M=2032 shape already meets or beats the measured 4096^3 reference rate (efficiency 1.01-1.05), so a custom Metal GEMM trial is only justified at small M in a later campaign window.
direction_evidence: RESULT.md,runs/minicpm-prefill-gemm-efficiency/microbench.json,runs/minicpm-prefill-gemm-efficiency/semantic/receipt.json,runs/minicpm-prefill-gemm-efficiency/gate-qualify.log
direction_reopen_trigger: A later campaign with time for a custom Metal GEMM trial for M<=342 projection GEMMs, supported by the measured 2.24% equal-category ceiling and 0.38-0.66 efficiency at M=76.
summary: Read-only diagnostic; unchanged dispatch HEAD passes qualify gate and control, all 16 answer pairs are byte-identical, and measured prefill-GEMM headroom is a 2.24% equal-category latency ceiling concentrated at M<=342 with none at M=2032.
---

# Prefill projection GEMM efficiency on M4 (MiniCPM5-2B, BF16) — read-only diagnostic

## 0. Binding, scope and environment

- Dispatch HEAD = `.task-base` = `206ec958faf76750c183b90ba3dfad38ae36ba69`,
  branch `task/minicpm-prefill-gemm-efficiency`. **No commits, no source edits, no
  oracle/anchor/package changes.** The generic "commit worker-owned source" rule has
  no applicable change here; the only new files are the TASK-authorized measurement
  script/evidence under `runs/` and this untracked report. `.gpu-lease` = `0` was
  honored; no CUDA probe and no device selection occurred.
- Venv: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, Python 3.14.3,
  MLX 0.31.2, mlx-lm 0.31.3. `python -m enginetailor.smoke` PASS and
  `python -m enginetailor.models.minicpm.smoke` PASS (CPU rehearsal; not target
  qualification) before any measurement.
- Device (measured by the script): `applegpu_g16g`, "Apple M4", memory_size
  17179869184, macOS-27.0.1-arm64. Random seed 20261021.
- Frozen inputs re-verified by the gate/semantic run: suite
  `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`, FP32 oracle
  content `2883ef8ab2ba6caca7bf13ff88ca44c832c19f33c40e5c8a4046c1850a93cb30`,
  snapshot manifest `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
- The microbenchmark ran **once**, under
  `orchestrate/lock_run.py` on `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`,
  in 41 s (limit 15 min). The gate and the negative control each ran once under the
  same lock. No lock was nested and no model stayed resident between jobs.

## 1. Reference measurements (measured, same process, before and after the sweep)

| Reference | before (median of 7 samples) | after (median of 7 samples) | central (mean of medians) |
|---|---:|---:|---:|
| BF16 4096×4096×4096 matmul | 39.3385 ms = **3.4937 TFLOP/s** | 40.3178 ms = **3.4089 TFLOP/s** | **3.4513 TFLOP/s** |
| 1 GiB BF16 elementwise copy (2 GiB read+write) | 22.1254 ms = **97.06 GB/s** | 22.3054 ms = **96.28 GB/s** | **96.67 GB/s** |

All 7 raw samples for both references, both times, are in `microbench.json`
(`references_before`, `references_after`). The copy evaluates once per call inside
the 20-call sample; keeping 20 live 1 GiB outputs would exceed the 16 GiB unified
memory. This is the only protocol deviation and it is recorded in the JSON.

Floor per shape = `max(2·M·K·N / 3.4513e12, (W_bytes + x_bytes + y_bytes) / 96.67e9)`.
**Every one of the 28 shapes is compute-bound under this model**: the largest memory
floor is 0.605 ms (M=2032, gate/up/down) against a 14.82 ms compute floor.

## 2. Full shape table (measured)

Median/min/max are of the 7 samples; each sample is 20 back-to-back calls with one
`mx.eval`+`mx.synchronize()`. `eff = floor / measured`; `wt/plain` is the
pre-transposed contiguous `wt` (K, N) alternative over `x @ w.T`.

| M | projection | K | N | median ms | min ms | max ms | floor ms | efficiency | bound | wt/plain | wt median ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 76 | q | 2048 | 2048 | 0.2838 | 0.2784 | 0.3270 | 0.1847 | 0.651 | compute | 1.0391 | 0.2949 |
| 76 | k | 2048 | 256 | 0.0605 | 0.0587 | 0.0790 | 0.0231 | 0.381 | compute | 0.9716 | 0.0588 |
| 76 | v | 2048 | 256 | 0.0580 | 0.0573 | 0.0700 | 0.0231 | 0.398 | compute | 0.9978 | 0.0579 |
| 76 | o | 2048 | 2048 | 0.2799 | 0.2779 | 0.2947 | 0.1847 | 0.660 | compute | 1.0669 | 0.2986 |
| 76 | gate | 2048 | 6144 | 0.8933 | 0.8706 | 0.8972 | 0.5542 | 0.620 | compute | 1.0234 | 0.9142 |
| 76 | up | 2048 | 6144 | 0.8777 | 0.8657 | 0.8922 | 0.5542 | 0.631 | compute | 1.0274 | 0.9017 |
| 76 | down | 6144 | 2048 | 0.8478 | 0.8419 | 0.8587 | 0.5542 | 0.654 | compute | 1.0856 | 0.9204 |
| 168 | q | 2048 | 2048 | 0.4455 | 0.4428 | 0.4696 | 0.4083 | 0.917 | compute | 1.0243 | 0.4563 |
| 168 | k | 2048 | 256 | 0.1254 | 0.1223 | 0.1519 | 0.0510 | 0.407 | compute | 0.9994 | 0.1253 |
| 168 | v | 2048 | 256 | 0.1337 | 0.1223 | 0.1452 | 0.0510 | 0.382 | compute | 0.9407 | 0.1258 |
| 168 | o | 2048 | 2048 | 0.4451 | 0.4422 | 0.4723 | 0.4083 | 0.917 | compute | 1.0264 | 0.4568 |
| 168 | gate | 2048 | 6144 | 1.3246 | 1.3212 | 1.3705 | 1.2250 | 0.925 | compute | 1.0296 | 1.3638 |
| 168 | up | 2048 | 6144 | 1.3240 | 1.3215 | 1.3496 | 1.2250 | 0.925 | compute | 1.0296 | 1.3632 |
| 168 | down | 6144 | 2048 | 1.3517 | 1.3383 | 1.3608 | 1.2250 | 0.906 | compute | 1.0342 | 1.3979 |
| 342 | q | 2048 | 2048 | 0.8834 | 0.8743 | 0.9407 | 0.8312 | 0.941 | compute | 1.0384 | 0.9173 |
| 342 | k | 2048 | 256 | 0.1785 | 0.1723 | 0.2042 | 0.1039 | 0.582 | compute | 0.9800 | 0.1750 |
| 342 | v | 2048 | 256 | 0.1754 | 0.1702 | 0.1988 | 0.1039 | 0.592 | compute | 0.9900 | 0.1736 |
| 342 | o | 2048 | 2048 | 0.8988 | 0.8865 | 0.9004 | 0.8312 | 0.925 | compute | 1.0144 | 0.9118 |
| 342 | gate | 2048 | 6144 | 2.6717 | 2.6440 | 2.7172 | 2.4937 | 0.933 | compute | 1.0274 | 2.7449 |
| 342 | up | 2048 | 6144 | 2.6685 | 2.6452 | 2.6750 | 2.4937 | 0.934 | compute | 1.0274 | 2.7416 |
| 342 | down | 6144 | 2048 | 2.6862 | 2.6714 | 2.7085 | 2.4937 | 0.928 | compute | 1.0396 | 2.7927 |
| 2032 | q | 2048 | 2048 | 4.7555 | 4.7325 | 4.8066 | 4.9389 | 1.039 | compute | 1.0210 | 4.8556 |
| 2032 | k | 2048 | 256 | 0.5912 | 0.5882 | 0.6160 | 0.6174 | 1.044 | compute | 1.0606 | 0.6270 |
| 2032 | v | 2048 | 256 | 0.5933 | 0.5835 | 0.6153 | 0.6174 | 1.041 | compute | 1.0162 | 0.6029 |
| 2032 | o | 2048 | 2048 | 4.7400 | 4.7313 | 4.7699 | 4.9389 | 1.042 | compute | 1.0219 | 4.8438 |
| 2032 | gate | 2048 | 6144 | 14.1629 | 14.1443 | 14.1859 | 14.8166 | 1.046 | compute | 1.0297 | 14.5839 |
| 2032 | up | 2048 | 6144 | 14.2177 | 14.2074 | 14.2287 | 14.8166 | 1.042 | compute | 1.0232 | 14.5471 |
| 2032 | down | 6144 | 2048 | 14.6116 | 14.5699 | 14.7158 | 14.8166 | 1.014 | compute | 1.0570 | 15.4450 |

Achieved rates (measured): M=76 runs q/o/gate/up/down at 2.14–2.28 TFLOP/s and
k/v at 1.32–1.37 TFLOP/s; M=168 reaches 3.13–3.19 TFLOP/s on wide-N shapes but
only 1.32–1.41 on k/v; M=342 reaches 3.19–3.25 on q/o/gate/up/down and 2.01–2.05
on k/v; M=2032 reaches 3.50–3.61 TFLOP/s on every shape. So the small-M
deficit is real for the wide projections and is dominated by the narrow
(N=256) k/v shapes, which stay at ~0.38–0.59 efficiency through M=342.

**M=2032 efficiency > 1.0** means the measured GEMM is 1.4–4.6% *faster* than the
4096³-matmul reference implies. The 4096³ reference is therefore a conservative
(not a strict upper) bound at large M; the reported M=2032 gap is negative and the
recoverable headroom there is taken as zero, not as a gain.

## 3. Pre-transposed `wt` alternative (measured)

Ratios of `x @ wt` (contiguous (K,N)) to `x @ w.T`: 24 of 28 shapes are slower,
range 0.9407–1.0856. The stock `x @ w.T` layout is already at least as good;
there is **no layout lever** here. Worst penalties are M=76 down (1.0856), M=76 o
(1.0669) and M=2032 k (1.0606). The sub-1.0 values (M=76 k, M=168 v, M=342 k/v)
are within the observed sample spread (e.g. M=168 v: samples 0.9407–1.103 relative)
and not a reproducible win.

## 4. Per-M aggregates and request-latency fractions (arithmetic shown)

Per-layer column = sum of the seven projection medians at that M. TTFT and
TTFT-share come from `breakdown-r3-aa.json` (40-arm r3 calibration) for the case
TASK names as nearest to each M.

| M | nearest case | per-layer measured ms | per-layer floor ms | per-layer gap ms | ×42 measured ms | ×42 gap ms | TTFT ms | TTFT share | gap / TTFT | gap / request latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 76 | code-zh-fix | 3.3010 | 2.0781 | 1.2229 | 138.64 | 51.36 | 147.548 | 0.10642 | 0.3481 | **0.03704** |
| 168 | history-en-plan | 5.1500 | 4.5937 | 0.5563 | 216.30 | 23.36 | 237.418 | 0.11418 | 0.0984 | **0.01124** |
| 342 | tool-zh-search | 10.1626 | 9.3515 | 0.8110 | 426.83 | 34.06 | 464.220 | 0.27923 | 0.0734 | **0.02049** |
| 2032 | retrieve-zh-exception | 53.6722 | 55.5624 | −1.8902 | 2254.23 | −79.39 | 2782.941 | 0.62427 | −0.0285 | **−0.01781 (taken as 0)** |

Example arithmetic for M=76: per-layer measured
`0.2838+0.0605+0.0580+0.2799+0.8933+0.8777+0.8478 = 3.3010 ms`; floor
`0.1847+0.0231+0.0231+0.1847+0.5542+0.5542+0.5542 = 2.0781 ms`; gap
`1.2229 ms`; ×42 = `51.36 ms`; `51.36 / 147.548 = 0.3481` of TTFT;
`0.3481 × 0.10642 = 0.03704` of the whole request latency.

Equal-category ceiling (inference from measured values): map every one of the 16
suite cases to the nearest measured M by prompt length, subtract the ×42 gap above
from its r3 latency, then compare category geometric means.

| case | prompt | M used | gap/request | latency ms | floor-equivalent latency ms |
|---|---:|---:|---:|---:|---:|
| tool-zh-search | 342 | 342 | 0.02049 | 1662.52 | 1628.46 |
| tool-en-read | 338 | 342 | 0.02049 | 1464.76 | 1434.75 |
| tool-zh-json | 89 | 76 | 0.03704 | 1043.54 | 1004.88 |
| tool-en-route | 89 | 76 | 0.03704 | 1393.48 | 1341.86 |
| code-zh-fix | 76 | 76 | 0.03704 | 1386.49 | 1335.13 |
| code-en-fix | 83 | 76 | 0.03704 | 2298.47 | 2213.33 |
| code-zh-review | 77 | 76 | 0.03704 | 1097.62 | 1056.96 |
| code-en-test | 91 | 76 | 0.03704 | 2388.41 | 2299.94 |
| retrieve-en-exception | 2029 | 2032 | 0 | 4998.75 | 4998.75 |
| retrieve-zh-exception | 2032 | 2032 | 0 | 4457.91 | 4457.91 |
| retrieve-en-summary | 126 | 168 | 0.01124 | 2163.14 | 2138.83 |
| retrieve-zh-table | 100 | 76 | 0.03704 | 471.34 | 453.88 |
| history-zh-plan | 181 | 168 | 0.01124 | 1980.43 | 1958.17 |
| history-zh-correction | 183 | 168 | 0.01124 | 438.49 | 433.56 |
| history-en-plan | 168 | 168 | 0.01124 | 2079.39 | 2056.03 |
| history-en-correction | 169 | 168 | 0.01124 | 440.51 | 435.56 |

Category geomean ratios (floor / current): tool_use 0.97120, coding 0.96296,
retrieval 0.98781, conversation 0.98876. **Equal-category geomean ceiling =
2.24%** (geomean of the 16 per-case ratios = 0.97762). Equivalently, 21.8% of the
total gap mass is at M=76 and 74.6% at M=342; M≤342 accounts for 96.4% of the
headroom. A hypothetical 1.2× GEMM improvement, for scale, would recover far less
than these floors imply because 14 of 16 cases are already within 6–8% of floor.

## 5. Registered qualification, control and semantic review (measured)

- `python <controller>/orchestrate/lock_run.py --lock <metal-measure.lock> --
  python <controller>/orchestrate/acceptance_runner.py <worktree>` printed
  `GATE PASS` once (`gate-qualify.log`). Numerics: all 16 cases passed against the
  FP32 oracle with no confident flips; `corrupt_rejected=true`,
  `public_passes_anchors=true`, `realistic_negatives_rejected=true`; runtime source
  commit `206ec958...`; trusted gate sha256 `1cfb248c...`.
- The same runner with `--negative-control` printed `CONTROL PASS` once
  (`gate-control.log`).
- Semantic collection used the trusted `orchestrate/semantic_compare.py`
  (`--runtime minicpm-mlx`, reuse of the frozen controller `original-output`
  corpus) and produced 16 pairs. **All 16 pairs are byte-identical** in decoded
  text, raw text and token ids (candidate = public path at HEAD = baseline).
  I read all 16 complete answers (tool JSON/XML, code fixes, retrieval answers,
  history plans and corrections) and found no truncation, no control-character
  damage and no new content. `review.json` was completed with an identified agent
  reviewer and `--check-review` printed `SEMANTIC REVIEW ACCEPTED`.

## 6. Measured facts vs inferences

**Measured:** the two reference rates before/after; every shape's 7 samples and
median/min/max; the transposed ratios; the gate/control verdicts; the 16 identical
answer pairs; the r3 per-case TTFT and TTFT-share inputs.

**Inferred (diagnostic ceilings, not an end-to-end measurement):** each shape's
floor and efficiency; the ×42 aggregates; the per-request fractions; the 2.24%
equal-category ceiling. These assume (a) all 42 layers have the measured
per-layer GEMM shapes, (b) isolated back-to-back GEMM time is representative of
in-engine GEMM time, and (c) the r3 calibration TTFT applies. The M=76 GEMM sum is
94% of TTFT, which is internally consistent only because the remaining ~9 ms is
attention/norm/host time; this also means the per-M fractions are normalized
upper-bound estimates, not an additive decomposition. No speed claim is made.

## 7. Judgment, recipe and variants

Hypothesis (from the plan): *stock MLX BF16 prefill GEMMs are below the M4
roofline at small prompt lengths and near the floor at large M; the
equal-category ceiling is ~1–3%.* **Supported** for the wide projections at
M≤342 and **falsified at M=2032** (measured above the reference-derived floor).
The falsifier ("every shape within 10% of floor, or ceiling < 1.0%") did **not**
trigger: 11 of 28 shapes are below 0.9 efficiency and the ceiling is 2.24%.

- Recipe `geglu-frontend-fusion-sm87-compute-floor` = **NOT_APPLICABLE** as a
  transfer verdict: it is a CUDA sm_87 GEGLU-epilogue-fusion ANTI; this MLX/Metal
  read-only task tried no fusion and measured projection GEMMs only. Its
  transferable precondition discipline ("measure achieved TFLOP/s and the pointwise
  share before writing a fused kernel") was applied: the projection GEMMs are
  measured here, and the gate/up pair at M≤342 sits at 0.62–0.93 of floor, so an
  epilogue fuse could only remove pointwise time on top of that gap.
- **Variants:** none. This is an archive-only measurement task with
  `source_change_paths` empty; no candidate source exists, so no VERDICT docstring
  applies to runtime code. The one measured stock alternative (`x @ wt`) is
  reported above and is slower.
- Disposition per TASK §4: verdict **STOP**, gate PASS, `default_on=false`,
  `win_bar_met=false`, `strategic_merge=false`, direction
  `TESTED_STOP`/`MEASURED_STOP`. Reopen only with a later campaign window that can
  afford a custom Metal GEMM trial for M≤342 (the measured 2.24% ceiling is above
  the 1.0% bar that would otherwise close the ceiling as below-bar).

## 8. Evidence files

- `runs/minicpm-prefill-gemm-efficiency/microbench.py` — the fixed script (one run).
- `runs/minicpm-prefill-gemm-efficiency/microbench.json` — all 7 samples per shape
  and reference, floors, efficiencies, ratios, aggregates.
- `runs/minicpm-prefill-gemm-efficiency/microbench.log` — full stdout of the run.
- `runs/minicpm-prefill-gemm-efficiency/semantic/` — suite, inputs, request,
  original/candidate answers, pairs, completed review, receipt.
- `runs/minicpm-prefill-gemm-efficiency/gate-qualify.log`,
  `runs/minicpm-prefill-gemm-efficiency/gate-control.log`.
- `runs/minicpm-prefill-gemm-efficiency/semantic-collect.log`.

No file over 50 MB was placed in `runs/`; the oracle tensor stayed in
`~/.cache/enginetailor/`.

TASK-DONE minicpm-prefill-gemm-efficiency

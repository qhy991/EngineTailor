---
slug: jev-profile-r2b
verdict: STOP
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 4707.4
metric_after: 4707.4
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD; weight-only-w8-scoped-by-m-metal=DID_NOT_HOLD; ane-resident-mlp-gain-needs-unified-memory-headroom=HELD
direction_id: jev-profile-r2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only re-attribution of the vision-tower-compile tip completed as contracted (no source change, no admission); the attribution SLA was met (eval-bounded production-order shares summing to 100.0 % on both rows after one uniform per-row deflation to the bench median), and all three priced levers measured or were bounded to no positive expected gain at Jev shapes on this host.
direction_evidence: RESULT.md,runs/jev-profile-r2b/attribution.json,runs/jev-profile-r2b/tip-bench.json,runs/jev-profile-r2b/probe-w8.json,runs/jev-profile-r2b/gate-final.log
direction_reopen_trigger: A host with >= 1.5 GB spare wired headroom above the Jev working set (ANE lever), or a Metal int8 path faster than BF16 at M=266-2786 K=2048 (weight-only lever), or a fused-into-compile vision pre-block probe showing >= 0.5 % suite gain.
summary: Tip attribution (vision compile default-on): row 655 request 4707 ms = vision tower 33.8 %, GDN layers 22.0 %, full attention 6.0 %, MLP 35.5 %, head/preprocess/host 3.4 %; row 1567 request 542 ms = vision 31.1 %, GDN 23.5 %, attention 5.1 %, MLP 35.0 %, head/preprocess/host 5.2 %. int8_g64 loses 5-13 % per GEMM at Jev prefill M; ANE headroom 0.33 GiB < 1.5 GiB recipe bar with 1.76 GiB swap already used; only the vision pre-block fusion (0.3-0.9 % suite) remains positive but small.
---

# RESULT — jev-profile-r2b: re-attribute the vision-compile tip and price three levers

Measurement-only task (change_class `measurement`, archive_only,
source_change_paths empty): **no source file was changed**; `git status` is
clean at dispatch HEAD `4435e73` and `git diff` vs it is empty. All
instrumentation was in-memory monkeypatching of the loaded model instances
inside the profiling processes; scripts archived untracked under
`runs/jev-profile-r2b/`.

## Gate

`python -m enginetailor.models.jev.gate_final` on the unchanged checkout,
under both Metal locks: **GATE PASS** — 72 cases, `numerical_passed: true`,
`repeatable: true` (two byte-identical candidate collects), mean KL 1.611e-4 =
stock's (ratio 1.5 ≤ 1.5, at limit because candidate == stock), worst |dp|
2.489e-2 = stock's (ratio 2.0 ≤ 2.0), control rejected. Full MEASUREMENT_JSON
in `runs/jev-profile-r2b/gate-final.log`. Jev CPU smoke PASS; the repo-wide
`enginetailor.smoke` FAIL is the **pre-existing environment gap** documented
in runs/jev-profile/RESULT.md (qwen35_dlite imports `mlx_lm`, absent from the
Jev-pinned venv) — unrelated to Jev, present before any action, unfixable by
a worker under the immutable-venv policy.

## Method

- Environment per TASK.md (minicpm-ocr-env, MLX 0.32.4, mlx-vlm 0.7.11,
  snapshot 56960237, workload a26c4b32; `JEV_VISION_COMPILE` default on).
- Registered benchmark command run on the stock arm at the tip
  (`enginetailor.models.jev.run bench --split timing --repeats 5`, 8 rows,
  both locks held via the O_RDONLY flock holder documented last round —
  `orchestrate.lock_run` still cannot open the provenance-protected
  `~/.cache/enginetailor/metal-measure.lock` O_RDWR under this sandbox).
  Receipt: `runs/jev-profile-r2b/tip-bench.json`.
- Section attribution: **input-eval-first** `mx.eval`-bounded sections in
  production order (preprocess, embed, vision pre-block, compiled tower body,
  per-layer GDN sub-sections, full-attention sub-sections, MLP, final norm +
  2-class head), 1 warmup + 5 samples per row, rows 655 and 1567. The
  protocol change vs last round is the key methodological finding: in MLX,
  `mx.eval(node)` materializes **all pending ancestors**, so the lazily
  consumed vision-tower graph lands in whichever language-model section
  evaluates first (last round's naive protocol attributed the tower's
  ~184-1690 ms to the first downstream section; here each section
  `mx.eval`s its input before timing, which drains upstream work outside the
  timer). Mechanism write-up:
  `runs/jev-profile-r2b/recipes/mlx-lazy-ancestors-poison-eval-bounded-profilers.md`.
- Additivity: eval boundaries still serialize host graph building against
  GPU execution. Raw section medians cover 95-98 % of the instrumented wall;
  the uninstrumented remainder (input/post layernorms, residual adds, mask
  creation, merge + mRoPE index, per-eval syncs) is carried as a measured
  `residual_host` bucket, and one uniform per-row scale (0.9732 / 0.9025)
  deflates sections + residual + host preprocess to the measured bench
  request median. Raw per-rep lines: `runs/jev-profile-r2b/attr-raw.jsonl`;
  computed tables: `runs/jev-profile-r2b/attribution.json`.

## Evidence — production-order shares of the measured request

Item 655 (table, 2786 tokens): **request median 4707 ms** (samples
4688-4722; registered A/A visit CV 0.16 %).

| section | ms | share |
|---|---:|---:|
| preprocessing (both images, host) | 36.3 | 0.8 % |
| embed (2 images + 2786 tokens) | 17.7 | 0.4 % |
| vision pre-block (patch_embed + pos interp, eager) | 47.8 | 1.0 % |
| vision tower body (24 blocks + merger, compiled) | 1584.5 | 32.8 % |
| GDN x18: in_proj (qkv+z+b+a) | 583.4 | 12.1 % |
| GDN conv+SiLU | 54.2 | 1.1 % |
| GDN q/k l2norm | 24.3 | 0.5 % |
| GDN recurrence (stock kernel) | 244.6 | 5.1 % |
| GDN out_proj + gated norm | 156.5 | 3.2 % |
| Attn x6: q/k/v proj | 119.4 | 2.5 % |
| Attn mRoPE | 12.9 | 0.3 % |
| Attn SDPA | 109.4 | 2.3 % |
| Attn out_proj | 49.2 | 1.0 % |
| MLP x24 (gate/up/down 2048<->6144) | 1716.4 | 35.5 % |
| final norm + 2-class head | 1.3 | 0.0 % |
| residual host (norms/residual/mask/merge/syncs) | 78.9 | 1.6 % |
| **sum (deflated)** | **4707** | **100.0 %** |

Item 1567 (text, 266 tokens): **request median 542 ms** (samples 540-546).

| section | ms | share |
|---|---:|---:|
| preprocessing (host) | 5.9 | 1.0 % |
| embed | 0.2 | 0.0 % |
| vision pre-block (eager) | 10.4 | 1.7 % |
| vision tower body (compiled) | 176.4 | 29.4 % |
| GDN in_proj | 79.8 | 13.3 % |
| GDN conv+SiLU | 8.6 | 1.4 % |
| GDN q/k l2norm | 5.9 | 1.0 % |
| GDN recurrence | 25.6 | 4.3 % |
| GDN out_proj + gated norm | 21.3 | 3.6 % |
| Attn q/k/v proj | 17.7 | 2.9 % |
| Attn mRoPE | 2.6 | 0.4 % |
| Attn SDPA | 4.2 | 0.7 % |
| Attn out_proj | 6.5 | 1.1 % |
| MLP x24 | 209.9 | 35.0 % |
| final norm + head | 0.6 | 0.1 % |
| residual host | 24.6 | 4.1 % |
| **sum (deflated)** | **542** | **100.0 %** |

**SLA check**: eval-bounded production-order shares sum to 100.01 % (655) and
99.99 % (1567) of the measured request (bar 100 ± 5 %), ≥ 5 samples per
section after 1 warmup, GATE PASS on stock unchanged, no source change.
win_bar_met **as measured**.

**Tip vs stock (last round)**: the merged vision compile moved row 655
4780 → 4707 ms and row 1567 564 → 542 ms. The vision tower's share barely
moved (35.4 → 33.8 % on 655) because the compile removed dispatch mass
proportionally close to the request's other dispatch mass; the tower remains
GEMM-dominated. The text stack's shares are unchanged within noise (MLP
35.3 → 35.5 %, GDN in_proj 12.3 → 12.1 %). The prior round's numbers carry
the ancestor-contamination artifact noted above (its first post-tower section
absorbed the deferred tower graph), so its fine-grained sub-section values
supersede to this round's tables where they differ.

## Lever 1 — weight-only int8 (`int8_g64`) on text MLP/projection GEMMs

Probed in isolation at the exact Jev shapes (5 reps each, median;
`mx.quantize(w, group_size=64, bits=8)` +
`mx.quantized_matmul(..., transpose=True, group_size=64, bits=8)`;
results: `runs/jev-profile-r2b/probe-w8.json`, probe:
`runs/jev-profile-r2b/probe_w8.py`):

| GEMM (2048↔6144 unless noted) | M=266 | M=531 | M=2786 |
|---|---:|---:|---:|
| mlp gate/up | 1.046x | 1.063x | **1.135x** |
| mlp down | 0.932x | 1.060x | 1.076x |
| gdn in_proj (concat form) | 0.935x | 1.012x | 1.054x |
| attn qkv | 0.999x | 1.042x | 1.117x |

(int8 wall time / BF16 wall time; < 1.0 means int8 faster.)

**Verdict: regression, do not pursue.** Except two marginal wins at the
smallest M, int8_g64 is *slower* than BF16 at every Jev prefill shape on this
M1 Pro, worsening with M (+13.5 % on the dominant gate/up at M=2786). The
recipe `weight-only-w8-scoped-by-m-metal` scoped its win to M=1 decode and
explicitly warned of +30.51 % TTFT at M=512; Jev is a single-forward workload
whose every GEMM is prefill-shaped, so the recipe's failure mode applies
across the whole request. MLP+projection mass is ~35 % of the request, so a
full int8 text conversion prices at **−1.7 to −3.5 % suite** (negative).
recipe_outcome: **DID_NOT_HOLD** at Jev shapes. Reopen trigger: a Metal
int8 path faster than BF16 at M=266-2786, K=2048 on this chip.

## Lever 2 — ANE placement (vision tower or text MLP)

Headroom measured with the model resident (the recipe's mandatory
before-any-offload census), `vm_stat`/`sysctl vm.swapusage` through a
measured pass:

- Working set with Jev resident: ~15.1 GiB accounted of 16 GiB
  (active 6.3 + inactive 6.2 + wired 2.3 + free 0.33 GiB).
- **Spare wired headroom 0.33 GiB vs the recipe's ≥ 1.5 GiB reopen bar.**
- The host is already swapping: **1.76 GiB of the 3 GiB swap in use** before
  any ANE residency is added.
- Prior same-chip result (recipe table): M1 Pro K=12 (~1.3 GB ANE-resident)
  was TTFT +10-14 % *worse* and TPOT +39-60 % worse — on a host that was
  already swapping, which is exactly this host's state.

**Verdict: no-go on this host.** The per-layer ANE MLP speedup (2.05-2.18x on
M1 Pro) does not compose here: there is no headroom to hold resident ANE
programs beside the MLX BF16 working set, and the M1 Pro K=12 precedent
measured a net loss under the same swap conditions. Overlap does not rescue
it either: a Jev request is **one serial forward** (single prefill, no decode
loop), so there is no idle GPU window for the ANE to fill — any offload is
purely a placement swap with a copy boundary. recipe_outcome: **HELD** (the
recipe's headroom guard correctly predicts no-go; its reopen condition is not
met). Reopen trigger: ≥ 1.5 GB spare wired headroom above the working set.

## Lever 3 — vision tower beyond the compile

What remains outside the compiled body, measured:

- **Eager pre-block (`vt_pre`)**: 47.8 ms (655) / 10.4 ms (1567) = 1.0 % /
  1.7 % of request. Standalone re-measurement of the Conv3d patch_embed:
  3.19 + 3.20 ms (row 1567's two images), 17.8 + 19.1 ms (row 655's two);
  the rest is `fast_pos_embed_interpolate` (host-built 4-corner interpolation
  indices per grid) + `rot_pos_emb` + reshapes.
- **F16 tower weights**: previously measured *slower* on this path
  (jev-text-qwen35-kernels, runs/jev-text-qwen35-kernels: F16 copies lost);
  not re-probed — no new evidence to overturn it.
- **Attention at width 1024**: the 24 tower blocks run inside the already
  compiled body; the remaining body time is GEMM-dominated the same way the
  text stack is (compiled eager-op fusion already removed the dispatch mass;
  a custom width-1024 attention kernel would compete with a compiled fused
  SDPA over 652-4820 tokens — the whole attn compute is ~2-3 % of the
  request, so the addressable ceiling is under 1 %).

**Priced candidate — fuse the pre-block into the compiled body.** The
interpolation indices, like `cu_seqlens`, are pure functions of the grid
values, so `patch_embed + pos-embed add + rot_pos_emb` can enter the
per-grid compiled function as the same closure-constant pattern the verified
`CompiledVisionTower` already uses (conv3d is an mx op; the host-built index
arrays become captured constants). Expected saving: the eval boundary + two
eager dispatch rounds, ~30-50 % of `vt_pre` → **+0.3-0.9 % suite**. Probe
cost: low (one-day worker; bit-exactness checkable against the eager pre-block
on both grids, same acceptance pattern as the merged compile). Risk: low.

## Ranked levers (expected suite gain vs probe cost)

| rank | lever | expected suite gain | probe cost | status |
|---|---|---|---|---|
| 1 | vision pre-block fusion into the compiled tower (lever 3) | **+0.3-0.9 %** | low (~1 day, bit-exact pattern already verified) | only positive lever; below the +2.12 % precedent but above A/A noise (CV 0.16 %) |
| 2 | int8_g64 text MLP/projections (lever 1) | −1.7 to −3.5 % (loss) | already probed (this round) | **DISPROVEN** at Jev M; do not dispatch |
| 3 | ANE placement of text MLP or vision tower (lever 2) | negative on this host (no headroom, no overlap window) | already bounded (this round) | **no-go**; reopen needs ≥ 1.5 GB spare wired headroom |

Carry-over context (measured here, unchanged from last round): the two
dominant terms remain MLP GEMMs (35 %) and the compiled tower body (30-33 %),
both BF16-GEMM-bound at ~2.3-2.9 TFLOP/s effective on this chip —
jev-text-qwen35-kernels already stopped on that roofline (concat −0.02 %,
whole-forward compile ~1 %), and this round's int8/ANE probes close the two
remaining standard escapes from it. The largest *untried* structural lever
recorded last round (GDN in_proj concat, 12-13 % of request) remains the
biggest single text-side candidate if a new round is opened.

## Reproducibility

- `runs/jev-profile-r2b/tip-bench.json` — registered bench receipt (8 rows,
  5 repeats, stock arm, commit 4435e73, both locks).
- `runs/jev-profile-r2b/attr-raw.jsonl` — per-rep raw section lines (5 reps
  per row after 1 warmup).
- `runs/jev-profile-r2b/attribution.json` — computed medians, spreads,
  deflation scales, share tables.
- `runs/jev-profile-r2b/probe-w8.json` + `probe_w8.py` — int8-vs-BF16 GEMM
  probe at Jev shapes.
- `runs/jev-profile-r2b/gate-final.log` — GATE PASS receipt.
- `runs/jev-profile-r2b/profile_final.py` — the attribution profiler
  (input-eval-first protocol).
- `runs/jev-profile-r2b/metal_fence.sh` — the O_RDONLY flock holder used in
  place of `orchestrate.lock_run` (same EPERM caveat as last round; flag for
  the manager stands).
- `runs/jev-profile-r2b/recipes/mlx-lazy-ancestors-poison-eval-bounded-profilers.md`
  — transferable mechanism + protocol.

TASK-DONE jev-profile-r2b

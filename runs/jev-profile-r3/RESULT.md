---
slug: jev-profile-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 2538.4
metric_after: 2538.4
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;compile-fusion-of-parity-mandated-seams=HELD
direction_id: jev-profile-r3
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The post-FP16 re-attribution completed as contracted (read-only, no source change, GATE PASS on the unchanged tip): eval-bounded production-order shares sum to 100.02 % (row 655) and 99.99 % (row 1567) of the measured bench request, >= 5 samples per section, and every candidate lever the task listed was measured or bounded below the actionable bar on this tip — MLP GEMMs (34-36 %) and the compiled vision body (29-32 %) both sit at the measured ~3.5 TFLOP/s FP16 GEMM roofline, SDPA dtype/regression is a 2.9 % section with a measured per-shape crossover that nets ~+0.1 % suite, GDN in_proj concat re-measured at FP16 gains only +0.34 % suite, and host gaps did not grow (preprocess 0.8-1.0 %, norms/residuals 1.2-4.5 %).
direction_evidence: RESULT.md,runs/jev-profile-r3/attribution.json,runs/jev-profile-r3/tip-bench.json,runs/jev-profile-r3/probe-levers.json,runs/jev-profile-r3/gate-final.log
direction_reopen_trigger: a Metal FP16 GEMM path materially above ~3.5 TFLOP/s at M=266-2786 K=2048-6144 on this chip (would reopen the MLP/tower GEMM ceiling), an MLX SDPA kernel choice that beats the measured fp16/bf16 per-shape crossover without per-op promotion, or a vision-body restructuring (pre-block fusion into the compiled closure) if the +0.3-0.9 % r2b estimate is judged worth a dispatch.
summary: Read-only attribution of the FP16 tip (20252-ms class): row 655 = vision 34.2 % (pre 1.7, body 32.1, merge 0.4), GDN 20.4 %, attention 6.9 %, MLP 36.1 %, head/preprocess/host 2.4 %; row 1567 = vision 32.4 %, GDN 25.3 %, attention 5.3 %, MLP 34.3 %, host 5.6 %; all listed levers measured or bounded <= +0.5 % suite.
---

# RESULT — jev-profile-r3: re-attribute the FP16 tip and rank the next levers

Measurement-only task (`change_class: measurement`, `integration_policy:
archive_only`, `source_change_paths` empty): **no source file was changed**.
`git status` is clean at dispatch HEAD `f87fc87`; `git diff` vs it on
source/tests/recipes is empty. All instrumentation ran as standalone scripts
under `runs/jev-profile-r3/` (untracked, orchestrator-owned). The task branch
retains its dispatch HEAD per the read-only handoff rule.

## Knowledge sources used

- Skills: `skills/enginetailor-profiling/SKILL.md` (altitude ladder — this is
  an op-role/wall attribution question; no kernel work was started),
  `skills/metal-profile-report/SKILL.md` (attribution discipline:
  measured/inferred/unknown kept separate; no capture was needed),
  `skills/enginetailor-measurement-design/SKILL.md` +
  `references/metal.md` (timed unit = the production call; one `mx.eval` per
  section with input-eval-first; lock discipline; median + spread per cell;
  swap census not contaminated — no swap-outs observed during any pass).
- Metal KernelWiki (CPU-only `mwiki query`): queries "SDPA fp16 slower than
  bf16 MLX scaled dot product attention", "MLX fast scaled dot product
  attention kernel selection head dimension", "eval bounded section timing
  lazy graph drain MLX profiling". Pages used: `wiki/mlx-execution.md`
  (lazy-eval timing discipline; `force_fused` documented as an experimental
  variable that "may be slower"; prefer fast primitives before custom MSL),
  `wiki/attention.md` (SDPA GQA semantics, mask alignment, candidate
  structure), `wiki/mlx-quantized-attention.md` (reviewed, no transfer). No
  wiki page covers the fp16/bf16 SDPA per-shape crossover measured below —
  recorded as a knowledge gap, consistent with prior jev rounds.
- Recipes (contract `recipe_ids`): `ceiling-estimates-expire-when-the-tip-moves`
  (HELD — the whole reason this task exists; outcomes below),
  `compile-fusion-of-parity-mandated-seams` (HELD — the compiled vision body
  is the surviving instance of that win; its discipline governed the
  pre-block-fusion pricing).
- Prior evidence consumed: `runs/jev-profile-r2b/RESULT.md` (protocol + BF16
  shares), `runs/jev-fp16-compute/RESULT.md` + its archived evidence
  (`sections-*-fp16.json`, `probe-gemm.json` — the FP16 GEMM roofline numbers
  cited below), `runs/jev-vision-tower-2-enable/RESULT.md`,
  `runs/jev-ane-overlap-probe` (archived at main `57e0b6e2`; its stage-1 GPU
  MLP and in-forward drain receipts are reused for the ANE/eval-boundary
  pricing), `campaigns/jev-m1pro-20261101f/OBJECTIVE.md`,
  `targets/minicpm-ocr-jev-m1pro-bf16-v1/README.md`.

## Gate

`python -m enginetailor.models.jev.gate_final` on the unchanged checkout
under both Metal locks: **GATE PASS** — 72 cases, `numerical_passed: true`,
`repeatable: true` (two candidate collects), mean KL 1.350e-5 vs stock
1.611e-4 (0.084 × stock, budget 1.5 ×), worst |dp| 0.01035 vs stock 0.02489
(0.42 × stock, budget 2.0 ×), no failures. Full MEASUREMENT_JSON in
`runs/jev-profile-r3/gate-final.log`; candidate collects preserved as
`runs/jev-profile-r3/gate-candidate-{1,2}.json`. Jev CPU smoke PASS before
any measurement. (The repo-wide `enginetailor.smoke` FAIL on
qwen35_dlite/`mlx_lm` is the documented pre-existing environment gap,
present at the dispatch base, unrelated to Jev, unfixable under the
immutable-venv policy.)

## Registered benchmark (tip reference)

Exact contract command, one run, stock arm, 8 timing rows × 5 repeats, under
both Metal locks via `orchestrate.lock_run` (both locks opened O_RDWR from
this executor; the r2b EPERM caveat did not reproduce). Receipt:
`runs/jev-profile-r3/tip-bench.json` (commit `f87fc87`).

| row | tokens | median ms | samples ms |
|---|---:|---:|---|
| 673 text-en | 318 | 453.5 | 457.5/452.4/453.5/453.4/454.4 |
| 1567 text-zh | 266 | 461.7 | 461.7/462.2/461.4/462.0/460.7 |
| 357 formula-en | 531 | 897.8 | 900.5/898.3/896.0/896.4/897.8 |
| 323 formula-zh | 272 | 465.0 | 468.7/464.5/465.5/465.0/464.2 |
| 1177 table-en | 2288 | 4055.8 | 4055.8/4537.5/3994.0/3939.8/4167.1 |
| 1481 table-zh | 2676 | 5834.0 | 6123.2/5837.3/5799.8/5832.0/5834.0 |
| 655 table-en | 2786 | 3981.7 | 4102.4/4007.2/3981.7/3962.2/3971.3 |
| 1196 table-en | 2733 | 4157.8 | 4168.8/4124.6/4157.8/4187.1/4113.8 |

Suite mean 2538.4 ms — the FP16-tip class (the 20261101e registered 12-block
twin mean was 20252.0 across 12 blocks; the overlap probe's fresh stock draw
was 20266.6; this visit reproduces the same class under current desktop
load). This is the request-median reference the shares below are deflated to.

## Method

Same input-eval-first protocol as runs/jev-profile-r2b: each section
`mx.eval`s its **input** before timing (draining lazy ancestors outside the
timer), then the section is timed around `mx.eval(section_output)` +
`synchronize`, in production order. 1 warmup + 5 samples per row, rows 655
and 1567, in one process per row pair with the MLX buffer cache capped at
1 GiB (matching the registered bench), under both Metal locks. The vision
tower is the installed production candidate (memoized pos/rpe + compiled
body); the first-sight memoization/compile happens in the warmup rep, so all
reported samples are the warm production path. Raw per-rep lines:
`runs/jev-profile-r3/attr-raw.jsonl` (216 sections/rep); profiler:
`runs/jev-profile-r3/profile_final.py`; computed tables:
`runs/jev-profile-r3/attribution.json` (medians, min/max spreads, uniform
per-row deflation 0.9631 / 0.8818 to the bench request medians).

Raw section medians cover 96.3 % (655) and 88.2 % (1567) of the instrumented
wall; the gap is eval-boundary serialization (host graph building against GPU
execution), carried by the uniform deflation exactly as r2b did.

## Evidence — production-order shares of the measured request (FP16 tip)

Item 655 (table, 2786 tokens): **request median 3981.7 ms**.

| section | ms (deflated) | share | raw spread (5 reps) |
|---|---:|---:|---|
| preprocessing (host, both images) | 31.7 | 0.80 % | 31.9-48.4 |
| embed | 15.4 | 0.39 % | 14.2-38.3 |
| vision pre-block (patch_embed + pos add, eager) | 67.5 | 1.70 % | 69.4-84.5 |
| vision tower body (24 blocks + merger, compiled) | 1279.2 | 32.13 % | 1325.5-1335.6 |
| merge + mRoPE index | 14.7 | 0.37 % | 12.9-15.8 |
| GDN ×18: in_proj (qkv+z+b+a) | 493.8 | 12.40 % | 509.6-524.7 |
| GDN conv+SiLU | 45.2 | 1.14 % | 42.9-48.1 |
| GDN q/k l2norm | 20.3 | 0.51 % | 20.9-23.1 |
| GDN recurrence (fused kernel) | 122.2 | 3.07 % | 124.5-129.4 |
| GDN out_proj + gated norm | 131.0 | 3.29 % | 134.6-138.6 |
| Attn ×6: q/k/v proj | 101.1 | 2.54 % | 104.4-105.4 |
| Attn mRoPE | 12.0 | 0.30 % | 11.5-13.0 |
| Attn SDPA | 116.4 | 2.92 % | 120.2-122.5 |
| Attn out_proj | 44.9 | 1.13 % | 45.7-48.9 |
| MLP ×24 (gate/up/down 2048↔6144) | 1436.1 | 36.07 % | 1483.8-1500.4 |
| norms/residuals/mask (host bucket) | 49.1 | 1.23 % | 50.2-52.7 |
| final norm + 2-class head | 1.0 | 0.03 % | 1.0-2.0 |
| **sum (deflated)** | **3981.7** | **100.02 %** | |

Vision tower total 34.2 % (pre 1.70 + body 32.13 + merge 0.37); GDN layers
total 20.4 %; attention total 6.9 %; MLP 36.1 %; head/preprocess/host 2.4 %.

Item 1567 (text, 266 tokens): **request median 461.7 ms**.

| section | ms (deflated) | share | raw spread (5 reps) |
|---|---:|---:|---|
| preprocessing (host) | 4.8 | 1.03 % | 5.2-6.2 |
| embed | 0.3 | 0.06 % | 0.3-0.6 |
| vision pre-block (eager) | 9.7 | 2.09 % | 10.7-11.1 |
| vision tower body (compiled) | 135.0 | 29.25 % | 152.8-154.5 |
| merge + mRoPE | 5.0 | 1.07 % | 4.9-6.0 |
| GDN in_proj | 55.9 | 12.11 % | 58.7-65.9 |
| GDN conv+SiLU | 8.2 | 1.77 % | 8.0-10.9 |
| GDN q/k l2norm | 6.2 | 1.35 % | 6.4-8.0 |
| GDN recurrence | 14.2 | 3.07 % | 15.9-16.3 |
| GDN out_proj + gated norm | 18.4 | 3.99 % | 20.1-22.1 |
| Attn q/k/v proj | 11.9 | 2.59 % | 12.9-16.1 |
| Attn mRoPE | 3.5 | 0.76 % | 3.3-6.9 |
| Attn SDPA | 3.3 | 0.71 % | 3.6-5.4 |
| Attn out_proj | 5.8 | 1.25 % | 6.5-7.3 |
| MLP ×24 | 158.6 | 34.34 % | 178.8-182.7 |
| norms/residuals/mask | 20.6 | 4.47 % | 22.6-24.6 |
| final norm + head | 0.4 | 0.08 % | 0.4-0.5 |
| **sum (deflated)** | **461.7** | **99.99 %** | |

Vision tower total 32.4 %; GDN 25.3 %; attention 5.3 %; MLP 34.3 %;
head/preprocess/host 5.6 %.

**SLA check**: eval-bounded production-order shares sum to 100.02 % (655)
and 99.99 % (1567) of the measured request (bar 100 ± 5 %), ≥ 5 samples per
section after 1 warmup, both Metal locks held, GATE PASS on the unchanged
tip, no source change. win_bar_met **as measured** (read-only attribution
SLA).

**vs the expired r2b (BF16) shares** (row 655): MLP 35.5 → 36.1 %, tower body
32.8 → 32.1 %, GDN in_proj 12.1 → 12.4 %, GDN recurrence 5.1 → 3.1 % (the
+76 % FP16 kernel speedup), attention SDPA 2.3 → 2.9 % (the FP16 SDPA
regression), residual host 1.6 → 1.2 %. The FP16 win moved the sections
roughly proportionally on this row, so the *ranking* survived, but the
absolute ceilings all shrank with the request (4707 → 3982 ms); on the short
text row the GDN recurrence and conv shares compressed more.

**Roofline anchoring** (from the jev-fp16-compute archived `probe-gemm.json`,
re-cited): every large text GEMM family runs at **3.34-3.60 TFLOP/s** in FP16
at M=2786 (e.g. mlp gate 19.62 ms for 70.1 GFLOP = 3.57 TFLOP/s; vision fc1
at M=4820 = 3.60 TFLOP/s). These are measured device rates on this chip, not
nominal peaks.

## Lever probes (isolated, this round)

All probes: 1 warmup + 5 samples, medians + spreads, both Metal locks, real
Jev shapes. Receipts: `runs/jev-profile-r3/probe-levers.json` (probe:
`probe_levers.py`).

### Lever 1 — attention SDPA at FP16 on long rows (kernel choice / layout)

Measured at the exact text geometry (8 q heads / 2 kv heads, head_dim 256,
causal, B=1), fp16 vs bf16:

| T | fp16 ms | bf16 ms | fp16/bf16 |
|---:|---:|---:|---:|
| 2786 | 20.54 | 17.78 | **1.156 (slower)** |
| 2733 | 19.22 | 16.69 | 1.151 (slower) |
| 2676 | 18.09 | 16.38 | 1.104 (slower) |
| 2288 | 9.15 | 11.96 | **0.766 (faster)** |
| 531 | 2.64 | 3.04 | 0.867 (faster) |
| 266 | 0.73 | 0.74 | 0.978 (par) |

The regression is real but **shape-dependent with a crossover between 2288
and 2676 tokens** — there is no single "fp16 SDPA is slow" rule on this
MLX/Metal build, which is why the e2e rows still improved. A mixed-dtype
attention (bf16 SDPA on the three longest rows) prices at **+0.11 % suite**
net of nothing (the per-op casts q/k/v→bf16 at every one of 6 layers would
eat most of the 10-17 ms/row difference, and risk the exact per-op promotion
failure that sank the first FP16 attempt; `attn_sdpa` is 2.9 % of the long
request). KernelWiki `wiki/mlx-execution.md` documents `force_fused` as an
experimental "possibly slower" variable on newer MLX; the installed 0.32.4
signature does not expose it, so no kernel-choice probe was possible without
custom MSL — out of scope for a measurement task and bounded by the 2.9 %
section. **Verdict: not actionable on this tip** (ceiling ≈ +0.4 % on the
best single row, ~+0.1 % suite, with promotion risk).

### Lever 2 — GDN in_proj after FP16 (fused / reordered projections)

Concatenating the four in_proj weight matrices (qkv N=6144, z N=2048, b/a
N=16 each) into one N=8224 GEMM, FP16, real M values:

| M | separate ms | concat ms | speedup |
|---:|---:|---:|---:|
| 2786 | 27.94 | 27.34 | 1.022 |
| 2676 | 26.61 | 26.38 | 1.009 |
| 2288 | 23.11 | 22.84 | 1.012 |
| 531 | 6.48 | 6.34 | 1.022 |
| 266 | 3.31 | 3.15 | 1.051 |

GDN in_proj is 12.1-12.4 % of each request, so the section speedup prices at
**+0.34 % suite**. The BF16-era closure of projection concatenation
(−0.02 %, jev-text-qwen35-kernels) is confirmed post-FP16: the GEMM engine is
already at its roofline and the concat only removes a few launches. Attention
q/k/v concat (N=4096+512+512): +0.10 % suite (a 1.25 × section win exists
only at M=531 where the section is 2.6 % of the request). **Verdict: below
the actionable bar; the cheap variant to watch is compiling the whole GDN
block (the compile-fusion recipe's tool), not weight concat.**

### Lever 3 — vision tower body beyond compile + FP16

The compiled FP16 body is 1279 ms (32.1 %) on row 655. The four per-block
GEMM families at M=4820 (qkv N=3072, proj N=1024, fc1 N=4096, fc2 N=1024)
sum to ~816 ms (~61 % of the body) at 3.5-3.6 TFLOP/s — the FP16 GEMM
roofline. The non-GEMM remainder is ~512 ms = **12.9 % of the row-655
request** (LayerNorms, per-split fused SDPA at width 1024, rotary, residuals
— already inside the compiled graph). A fused patch embedding (the eager
pre-block, 1.7-2.1 % of request) remains the r2b-priced +0.3-0.9 % candidate
(not re-measured; no new evidence). A custom width-1024 attention kernel
competes with the compiled fused SDPA inside that 512 ms remainder and needs
MSL work — priced from the r2b analysis at under 1 % suite. **Verdict: the
only above-noise vision lever remains the pre-block fusion into the compiled
closure (+0.3-0.9 %, low risk, bit-exactness checkable).**

### Lever 4 — host gaps and preprocessing

Preprocessing (PIL open/resize/normalize on the host): 31.7 ms (0.80 %) on
655, 4.8 ms (1.03 %) on 1567. Merge + mRoPE index build: 0.4 % / 1.1 %.
Norms/residual/mask bucket (real GPU elementwise + eval syncs): 1.23 % /
4.47 %. **The FP16 speedup did not push the request into a host-bound
regime** — every host bucket is smaller as a share than the GEMM sections,
and the largest (norms/residuals on the short row) is mostly in-graph
elementwise work already covered by the compile. The ANE-overlap probe's
in-forward falsifier additionally bounds any host-side restructuring that
forces early evals: the first in-layer `mx.eval(x)` drains the whole lazy
upstream graph (4.9 s at row 655 layer 12 — `inforward-decompose.json`), so
"materialize activations per layer to shrink host gaps" is measured to cost
more than it saves on this single-eval forward. **Verdict: no actionable
host lever on this tip.**

## Ranked levers (expected suite gain vs probe/dispatch cost)

| rank | lever | measured section | mechanism | expected suite gain | cost | status |
|---|---|---|---|---|---|---|
| 1 | vision pre-block fusion into the compiled tower closure | vt_pre 1.7-2.1 % | patch_embed + pos-add + rpe reshape inside the per-grid compiled function (closure-constant pattern, bit-exactness checkable) | **+0.3-0.9 %** | low (~1 worker day; r2b priced, not re-measured) | the only positive lever above the 0.16 % A/A noise; below the +2.12 % precedent |
| 2 | GDN in_proj weight concat (FP16) | gdn_in_proj 12.1-12.4 % | one N=8224 GEMM replaces four | **+0.34 %** (measured this round) | trivial | marginal; only worth folding into a larger GDN-block compile candidate |
| 3 | per-shape bf16 SDPA on the three longest rows | attn_sdpa 2.9 % (655) | bf16 SDPA kernel is 10-15 % faster at T≥2676 on this MLX build | +0.11 % net of casts (measured) | low | **not actionable**: promotion risk (the first FP16 attempt's failure mode) for a sub-noise-at-suite gain |
| 4 | attention q/k/v concat | attn qkv 2.6 % | one N=5120 GEMM replaces three | +0.10 % (measured) | trivial | below noise at suite level |
| 5 | custom width-1024 vision attention / deeper tower compile | vt_body non-GEMm ~12.9 % (655) | MSL kernel vs compiled fused SDPA | <1 % (priced) | high (MSL) | parked; needs a kernel-writing task |
| — | host/preprocess restructuring | all host buckets ≤4.5 % | n/a | negative (measured drain falsifier) | — | **DISPROVEN** for any per-layer materialization; preprocessing is 1 % |

Do-not-reprice list honored: projection concatenation (re-measured once here
post-FP16 because the task listed it — confirmed marginal), whole-forward
compile (~1 %, prior round), int8_g64 weights (r2b DISPROVEN at Jev M), ANE
MLP offload (this window's separate probe owns it; its receipts show the
lazy-graph drain falsifier, consistent with my lever-4 finding).

## Recipe outcomes (contract recipe_ids)

- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: this task is the
  recipe applied — the r2b BF16 shares were expired by the FP16 win, and the
  fresh attribution re-anchored every ceiling to the 3982/462 ms request
  (e.g. the GDN recurrence ceiling fell from 244.6 to 122.2 ms and its share
  from 5.1 to 3.1 %). The re-measured concat and SDPA levers confirm the
  recipe's warning that dispositions do not auto-reopen: concat was closed at
  BF16 and is *still* marginal at FP16, but only a measurement could say so.
- `compile-fusion-of-parity-mandated-seams` — **HELD**: the compiled vision
  body (32 % of the request) is the surviving instance of this win on this
  target; its discipline (compile the ops in the order given, keep parity
  seams eager) governs the top-ranked pre-block fusion lever, and the
  measured launch-vs-math split (concat gains ≤5 % of a GEMM section while
  compile removed the tower's dispatch mass wholesale) re-confirms the
  recipe's mechanism on the FP16 tip.

## Deviations / notes

- `lock_run` worked O_RDWR from this executor for both locks (the r2b EPERM
  caveat did not reproduce; no fence workaround was needed).
- A concurrent manager-launched root-cause probe (ANE MLP drain decomposition,
  `/tmp/jev-rootcause`) held the measure lock for ~4 minutes during this
  window; my bench and profiler queued on the lock and ran after it — no
  timing overlap occurred (verified via `lsof` on both locks before and
  during).
- The `vt_pre` section uses the memoized pos/rpe (production warm path). The
  cold first-sight cost (interpolation + compile) landed in the warmup rep
  and is excluded, matching the bench's warmup-then-time structure.
- The fp16-compute probe's section medians (archived) used slightly different
  sub-section boundaries (its `gdn_conv` included the concat; its
  `gdn_norm_qk` included the split/reshape). Where the two disagree, this
  round's r2b-consistent boundaries are authoritative for the share tables;
  the probe's *dtype ratios* remain valid.
- Budget: setup+reading ~25 min, bench ~4 min (queued ~4 more), attribution
  ~7 min, probes ~2 min, gate ~5 min, report ~25 min — well inside the
  180-minute wall.

## Reproducibility

- `runs/jev-profile-r3/tip-bench.json` — registered bench receipt (8 rows,
  5 repeats, stock arm, commit `f87fc87`, both locks).
- `runs/jev-profile-r3/attr-raw.jsonl` — per-rep raw section lines (5 reps
  per row after 1 warmup, 216 sections/rep).
- `runs/jev-profile-r3/attribution.json` — medians, spreads, deflation
  scales, share tables. `profile_final.py` (profiler), `aggregate.py`.
- `runs/jev-profile-r3/probe-levers.json` + `probe_levers.py` + log — SDPA
  dtype table, GDN in_proj and attn qkv concat tables at real shapes.
- `runs/jev-profile-r3/gate-final.log` + `gate-candidate-{1,2}.json` — GATE
  PASS receipts.
- `runs/jev-profile-r3/recipes/fp16-tip-attribution.md` — transferable
  mechanism notes (dtype-uneven share movement; SDPA per-shape crossover;
  small-N concat; tower GEMM roofline; host-gap non-growth).
- Environment: minicpm-ocr-env (MLX 0.32.4, mlx-vlm 0.7.11), snapshot
  56960237, workload a26c4b32, `JEV_VISION_COMPILE` default on,
  `JEV_FP16_COMPUTE` default on.

TASK-DONE jev-profile-r3

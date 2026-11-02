---
slug: minicpm5-wf-probe-1
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_latency_ms
metric_before: 4948.4
metric_after: 4948.4
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-program-cache-content-addressed-and-sealed=HELD;ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;cpu-gpu-prefill-column-split-needs-join-below-saving=HELD;decode-retirement-overlap-device-feedback=NOT_APPLICABLE;error-ranked-neuron-split-across-ane-and-gpu=NOT_APPLICABLE;fused-gpu-ane-handoff-and-merge=HELD;growing-window-ramp-cost-is-first-touch=HELD;macos-compressor-first-touch-voids-cross-process-ttft=HELD;metal-profiler-enablement-needs-recorded-device-evidence=NOT_APPLICABLE;metal-shader-registration-history=NOT_APPLICABLE;mlx-cache-limit-bounds-reuse-not-residency=HELD;mlx-defer-prefix-wait-to-first-token=NOT_APPLICABLE;mlx-explicit-state-compile-boundaries=NOT_APPLICABLE;mlx-foreign-provider-ordering-and-array-lifetime=HELD;mlx-lazy-node-construction-is-not-submission=HELD;mlx-token-lookahead-presized-kv=NOT_APPLICABLE;native-control-family-alarm-is-not-hardware-diagnosis=HELD;resident-dense-layer-gain-needs-model-lifetime-bound=HELD;semantic-review-catches-what-numeric-gate-passes=HELD;shape-scoped-fast-path-ships-stock-fallback=NOT_APPLICABLE;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;qwen3-token-lookahead-kv-presizing=NOT_APPLICABLE
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: NO-GO on the M4 transfer as probed: the M1-Pro GPU/ANE overlap does not reproduce (composed mixer+blocking-ANE-predict unit equals the serial sum, no concurrency discount on M4) and GPU-only K=2 chunking is not bit-exact at the boundary (layer-0 KV diverges by one BF16 ULP from shape-dependent matmul reduction order and amplifies through 42 layers); ANE fit, placement and FP16-vs-FP64 numerics all PASS, so the per-unit speed exists (ANE MLP ~1.9x the GPU BF16 MLP at PAD1024) but the wavefront's overlap precondition and exactness bar fail.
direction_evidence: RESULT.md,runs/minicpm5-wf-probe-1/evidence/fresh-baseline.json,runs/minicpm5-wf-probe-1/evidence/ane-fit-numerics.json,runs/minicpm5-wf-probe-1/evidence/overlap-pricing.json,runs/minicpm5-wf-probe-1/evidence/gpu-chunking.json,runs/minicpm5-wf-probe-1/evidence/aa-calibration.json,runs/minicpm5-wf-probe-1/evidence/aa-admission-power.json
direction_reopen_trigger:
summary: Archive-only MiniCPM5-2B/M4 wavefront transfer probe: GATE/CONTROL PASS and ANE placement+numerics PASS, but overlap pricing shows no GPU/ANE concurrency on M4 (composed = serial sum) and K=2 chunking breaks bit-exactness at the boundary (1-ULP layer-0 rounding amplified over 42 layers, top1/decode preserved); NO-GO with mechanisms recorded.
---

# MiniCPM5-2B/M4 wavefront transfer probe — RESULT

Archive-only measurement task at dispatch HEAD `7670382` (branch
`task/minicpm5-wf-probe-1`, worktree `enginetailor-minicpm5-wf-probe-1`).
No runtime source changed; all diagnostic code lives under
`runs/minicpm5-wf-probe-1/scripts/` and every receipt under
`runs/minicpm5-wf-probe-1/evidence/`. This task cannot and does not claim
WIN/ENABLE; its deliverable is the GO/NO-GO evidence pack per OBJECTIVE
steps 1–5.

## Environment and identity

- Interpreter `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`
  (torch-free by design), python 3.12.10, mlx 0.32.3, mlx-lm 0.32.0,
  coremltools 9.0 (rev 428d4b2), numpy 2.5.4, transformers 5.19.0,
  macOS 27.0.1, Apple M4 16 GiB.
- Model snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`
  (`ENGINETAILOR_MODEL_DIR`), BF16 weights (engine-verified), Llama-style
  42 layers, hidden 2048, intermediate 6144, 16 Q / 2 KV heads, untied
  130560-vocab head, **no QK-norm** (verified against the checkpoint).
- Every device stage ran under
  `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock`
  from the worktree root after the host release receipt
  (`campaigns/minicpm5-wavefront-transfer-m4-20261102/host-release.json`,
  released 02:13:29Z, task started 02:15:17Z).
- One-time model load: **0.68 s** (fresh process, weights mapped and
  evaluated once; excluded from every per-case timing below).
- Resource caps: MLX cache limit 1 GiB; process footprint, swap growth,
  thermal and free disk recorded before/after every stage. No stage hit a
  device stop (4 GiB new-swap / thermal / <8 GiB disk). Swap across the
  session stayed in the 2.3–3.4 GB band (≈1.1 GB growth over the whole
  baseline stage, well under the 4 GiB stop); free disk 35.6–36.3 GiB
  throughout.

## Step 1 — fresh sixteen-case natural baseline + gate/control/bench: PASS

Evidence: `evidence/fresh-baseline.json` (cold per-case pass, natural
answers, gate, control, bench, layer-20 capture all in one receipt).

- **GATE PASS** (`python -m enginetailor.models.minicpm.gate`): overall
  agreement **0.99307** (en 262/262 = 1.000, zh 168/171 = 0.98245), ≥98% bar
  met, gate_exit 0.
- **CONTROL PASS** (negative control): agreement 0.0, control rejected,
  control_exit 0.
- **Natural free-running answers** (operator-forward evidence, natural
  `prefill_top1`/`decode_top1` loop, EOS/256 cap): 13/16 cases
  token-identical to the frozen oracle; 3 differ in wording only
  (`code-zh-fix` “This returns”/“This function returns”,
  `retrieve-zh-exception` reworded Chinese blocker statement with the same
  facts and owner, `history-zh-plan` 输出路径/输出完整路径), all finish
  reason eos, lengths ±1. Semantic review verdict: meaning-preserving
  equivalents; no fact, structure or finish-reason change. (Gate score()
  teacher-forced trajectory comparison is not re-runnable free-running and
  was replaced by this common-prefix/semantic report; the authoritative
  teacher-forced gate above is unchanged and PASS.)
- **Bench** (3 repeats, warm, bench.py boundary, frozen original
  trajectories): category geomean **1569.5 ms**; peak MLX memory
  **10.13 GiB**.

Per-case warm bench (latency / TTFT / decode ms per token):

| case | latency_ms | ttft_ms | decode_ms |
|---|---|---|---|
| tool-zh-search | 1768.9 | 463.5 | 54.32 |
| tool-en-read | 1548.5 | 471.2 | 53.99 |
| tool-zh-json | 1109.6 | 159.5 | 53.22 |
| tool-en-route | 1497.3 | 158.1 | 53.50 |
| code-zh-fix | 1497.2 | 153.6 | 53.60 |
| code-en-fix | 2478.2 | 158.9 | 53.92 |
| code-zh-review | 1188.0 | 156.9 | 54.27 |
| code-en-test | 2526.0 | 159.3 | 53.92 |
| **retrieve-en-exception** | **4948.4** | **2642.3** | **56.07** |
| **retrieve-zh-exception** | **4455.7** | **2640.8** | **56.71** |
| retrieve-en-summary | 2330.7 | 182.6 | 53.70 |
| retrieve-zh-table | 502.4 | 173.1 | 54.88 |
| history-zh-plan | 2125.6 | 240.9 | 53.85 |
| history-zh-correction | 469.0 | 248.7 | 55.09 |
| history-en-plan | 2248.2 | 249.4 | 54.02 |
| history-en-correction | 462.2 | 246.4 | 54.93 |

Cold first-request pass recorded separately (first case ttft 1085 ms,
long cells 4988.2 / 4529.8 ms — within ~1% of warm, so first-touch ramp is
bounded; see recipe `growing-window-ramp-cost-is-first-touch`).

**Layer-20 capture** (for steps 2–4): real request state from
`retrieve-en-exception` — 2029 rows of MLP input (rms 0.6090, absmax
3.2969) plus post-prefill native KV `[1,2,2048,128]`, saved as BF16 bits in
`evidence/capture-L20.npz`.

## Step 2 — one-layer ANE fit/placement/numerics at PAD1024: PASS

Evidence: `evidence/ane-fit-numerics.json`.

- Program: fused FP16 whole-MLP MIL program (gate/up 1×1 convs 2048→6144,
  SiLU as x·inverse(1+exp(−x)), down as 2×3072 K-split convs), input scale
  s_in=8 and down scale s_down=8 (power-of-two prescale from captured
  maxima; lessons L3/L18), iOS18, CPU_AND_NE, built+sealed in a
  content-addressed cache (build 0.27 s, compile 0.02 s, load 0.23 s,
  package 75.5 MB ≈ logical FP16 weight bytes 75.5 MB).
- **Placement (MLComputePlan, the supported mechanism):
  `all_on_neural_engine: true`, off-ANE ops `[]`** — 12 ops across
  conv/mul/exp/add/inverse/split all on `MLNeuralEngineComputeDevice`.
- **Numerics vs FP64 oracle of the exact stored weights and captured
  inputs** (windows rows[0:1024] and rows[1005:2029]):
  ANE FP16 rel-RMSE **7.34e-4 / 7.12e-4** vs GPU BF16 incumbent
  **4.32e-3 / 4.24e-3** — the ANE program is ~6× *closer* to the FP64
  oracle than the incumbent GPU BF16 path at the same shapes; abs-max
  8.7e-3 / 6.7e-3 vs 8.5e-2 / 4.1e-2. Same error class (strictly better),
  conjunct (c) numerics PASS.

## Step 3 — matched computation controls

Evidence: `evidence/overlap-pricing.json` (same layer, same captured
windows, one process, prewarmed, medians of 10 runs after 3 warmups).

- **GPU-FP16 control** (matched-computation, labels BF16→FP16 arithmetic
  isolated): 25.27 / 25.70 ms — *slower* than the BF16 incumbent
  (22.25 / 22.68 ms) on this M4. So the ANE unit's advantage is not an
  FP16-labeling artifact of the GPU comparator.
- **GPU BF16 main comparator**: 22.25 ms (chunk0, rows 0–1024) and
  22.68 ms (chunk1, rows 1005–2029).

## Step 4 — actual overlap pricing with prepare/predict/service/join separated: NO-GO mechanism #1

Evidence: `evidence/overlap-pricing.json`. All intervals separated, no
double-counted nesting (prepare = transpose+scale+cast to the FP16 conv
feed; predict_wall = blocking `CompiledMLModel.predict`; join = FP16→BF16
cast + residual add-back on GPU; after-idle-60ms row for cold-ANE
behavior).

Per-unit pricing (medians, ms):

| arm | chunk0 | chunk1 |
|---|---|---|
| GPU BF16 MLP (incumbent) | 22.25 | 22.68 |
| GPU FP16 MLP (control) | 25.27 | 25.70 |
| GPU mixer (attention half) | 9.33 | 12.38 |
| ANE MLP unit total (prepare+predict+join) | 11.94 (1.07+9.72+1.12) | 11.25 (0.84+9.40+0.97) |
| ANE unit after 60 ms idle | 13.41 | 13.83 |
| **composed unit** (mixer submit → blocking predict → join) | **21.74** | **24.66** |
| serial sum (mixer + ANE unit) | 21.27 | 23.63 |

Findings:

1. **The ANE MLP unit is genuinely faster than the GPU BF16 MLP at
   PAD1024** — 11.9/11.3 ms vs 22.3/22.7 ms (~1.9×), consistent with the
   prior 20261028 probe (0.47×→~2× per-unit at T=8192 vs PAD1024 shape
   change) and the Jev per-unit economics.
2. **But the composed unit shows no overlap discount on M4**: composed
   21.74/24.66 ms vs serial sum 21.27/23.63 ms. On M1 Pro the Jev
   wavefront's premise was that the GPU mixer submission overlaps the
   blocking ANE predict (async submission, ~real concurrency); here the
   composed unit equals (slightly exceeds) the serial sum —
   `mixer_submit_complete_ms` (9.62/12.69) ≈ the full mixer time, i.e. the
   GPU work does not retire under the ANE predict on this M4/MLX 0.32.3
   stack. Without overlap, replacing GPU MLP (22.3/22.7) with ANE unit +
   mixer serially buys at most ~10 ms per (layer, chunk) — and the
   prepare+join bridge (≈2 ms/unit) plus per-layer K=2 scheduling eats
   most of it (see the Jev stage tables: bridge 1.5–3 ms/unit,
   chunking +1–2.2%).
3. The M4’s 60 ms-idle ANE penalty is small (13.4/13.8 vs 11.9/11.3 ms),
   so residency ramps are cheap — the blocker is concurrency, not ramp.

**Conjunct (d) fails as a *GO*: there is no measured overlap gain to
distinguish from noise — the overlap itself is absent on M4.** (The A/A
calibration below shows the apparatus would have resolved a ≥0.5% effect
at ≥98.6% probability; the effect is simply not there.)

## Step 5 — GPU-only K=2 chunking exact at boundaries: NO-GO mechanism #2

Evidence: `evidence/gpu-chunking.json` (schema v2). Full-T prefill vs
K=2 chunked prefill ([1024, rest]) with the session's actual native
KVCache objects, original RoPE offsets (cache.offset), all 42 layers,
residual/norm order preserved; chunk 1 enters through the same
`engine.model(...)` step contract as any multi-token continuation.

- **Comparator validated first**: two fresh full-T prefills are bit-exact
  (top1 repeat, logits bit-exact, KV bit-exact) on both cells — the
  comparison apparatus has zero intrinsic noise.
- **Results (both long cells)**: top1 match **true**, decode continuation
  top1 match **true**, logits max-abs-diff 0.625 / 0.75 (top-5 overlap
  5/5 and 4/5) — generation is preserved at the boundary.
- **But KV is not bit-exact**: at the K=2 boundary, layer-0 keys already
  differ from the full pass's first 1024 positions at **one BF16 ULP**
  (max_abs 0.0078, 0.04% of elements), and the divergence grows
  monotonically with depth (layer 1: 0.0625 / 30% of elements; layer 20:
  4.29 / 93%; layer 41: 4.34 / 88%; final KV fp32 max 9.2–10.7, mean
  0.05, no NaNs).
- **Mechanism (recorded as the strongly supported hypothesis, per the
  owner's direction)**: shape-dependent BF16 matmul reduction order — the
  1024-row chunk-0 GEMMs and the 2029-row full-prefill GEMMs pick
  different GPU tilings, so the first already-computed layer rounds a
  fraction of outputs one ULP differently, and 42 layers of residual
  amplification grow it to the observed magnitudes. The layer-0
  one-ULP onset and monotone depth growth are exactly this signature; a
  mask/offset defect would produce garbage at all layers including
  layer 0, which is not observed (and the continuation's top1/decode
  outputs match).

**Conjunct (e) fails the pre-registered bit-exact bar.** Per the owner's
mid-task direction: the bitwise KV mismatch alone does not establish
model quality failure and does not by itself rule out the research
direction — top1, decode continuation and (per step 1's natural loop)
whole answers are preserved here. It fails this task's pre-registered
exactness conjunct, and whether a K=2-chunked engine can be accepted
under a numerical/state/answer protocol is a question for a later,
independently reviewed bounded task; this probe records the mechanism and
the per-layer evidence for that review. (Related recipe:
`mlx-foreign-provider-ordering-and-array-lifetime` — same class of
BF16 rounding non-determinism across provider orders; here it is shape,
not provider.)

## A/A calibration and admission power (paired-wrapper-design.md)

Evidence: `evidence/aa-calibration.json` (raw blocks),
`evidence/aa-admission-power.json`. Baseline-vs-baseline, single process,
shared weights, ABBA/BAAB alternating, 20 blocks (design floor ≥20), both
long cells scored, prewarmed, arm-blind prospective invalidation
(`rank_stats.contaminated`), pinned scripts by sha256
(rank_stats `f355f307…`, admission_power `16010ce5…`).

- 20/20 valid blocks, zero contamination, swap flat (2442→2426 MB).
- Within-arm CV 1.05–1.62%; workload gain −0.20% (p_faster 0.97,
  p_slower 0.029 — healthy A/A); calibration `usable: true`.
- Admission power (wilcoxon, 2000 draws, seed 0):
  **false-admission rate 4.65%** (≤α=0.05); admission probability
  **98.6% at a true 0.5% gain**, 100% at ≥1%;
  `calibration_usable_rate` 0.9645 (target ≈0.95).

The apparatus is therefore sound and sensitive; the NO-GO mechanisms
above are apparatus-independent facts (no-overlap composition;
bit-level boundary divergence), not noise.

## GO/NO-GO per OBJECTIVE steps 2–5

| step | verdict | evidence |
|---|---|---|
| 2. ANE fit/placement/numerics at PAD1024 | **GO** | all_on_neural_engine true; ANE FP16 rel-RMSE 7.3e-4 vs GPU BF16 4.3e-3 class (strictly better vs FP64 oracle) |
| 3. matched controls | **GO** (controls run; GPU FP16 control slower than BF16 incumbent) | overlap-pricing.json |
| 4. overlap pricing | **NO-GO** — no overlap on M4: composed unit = serial sum (21.74 vs 21.27 ms chunk0; 24.66 vs 23.63 chunk1) | overlap-pricing.json |
| 5. GPU-only K=2 chunking exact | **NO-GO** — not bit-exact: layer-0 one-ULP shape-dependent rounding amplified over 42 layers; top1/decode preserved | gpu-chunking.json |

Overall: **NO-GO for the wavefront transfer as probed** (conjuncts (d)
and (e) fail; (a),(b),(c) pass). The per-unit ANE speed is real (~1.9×
the GPU BF16 MLP at PAD1024) but the M1-Pro overlap premise does not
transfer to this M4 stack, and the pre-registered bit-exact chunking bar
fails. No WIN/ENABLE claim; no runtime admission; nothing merged.

## Evidence classes kept distinct

- **Operator evidence**: one-layer MLP/mixer unit pricing (steps 3–4) at
  captured shapes — nominates design only.
- **Forward evidence**: step-2 numerics (FP64 oracle vs ANE FP16 vs GPU
  BF16 on captured inputs).
- **Fixed-trajectory evidence**: teacher-forced gate (0.99307) and
  bench.py frozen-original timing (the authoritative timing boundary).
- **Natural-generation evidence**: the sixteen complete free-running
  answers with semantic review (step 1) and the step-5 top1/decode
  continuation checks.

A representative-layer win is not model transfer; the per-unit ~1.9× is
reported as such and no whole-model claim is made.

## Recipe outcomes (all 22 ids, exactly once)

Held (directly exercised or confirmed by this probe):
`ane-program-cache-content-addressed-and-sealed` (content-addressed
sealed cache reused across stages), `ane-resident-mlp-gain-needs-unified-
memory-headroom` (16 GiB rule respected; per-layer 75.5 MB program,
no paging), `cpu-gpu-prefill-column-split-needs-join-below-saving` (join
+ prepare ≈2 ms/unit priced), `fused-gpu-ane-handoff-and-merge` (bridge
mechanism priced; the merge/overlap precondition fails on M4),
`growing-window-ramp-cost-is-first-touch` (prewarm every arm; cold vs
warm long cells within ~1%), `macos-compressor-first-touch-voids-cross-
process-ttft` (post-release hygiene; no cross-process TTFT confound),
`mlx-cache-limit-bounds-reuse-not-residency` (1 GiB cap set),
`mlx-foreign-provider-ordering-and-array-lifetime` (BF16 rounding
non-determinism class, here shape-dependent),
`mlx-lazy-node-construction-is-not-submission` (mixer submit completes
only at full mixer time — no retirement under the ANE predict),
`native-control-family-alarm-is-not-hardware-diagnosis` (GPU FP16
control run; its slowdown is a control result, not a diagnosis),
`resident-dense-layer-gain-needs-model-lifetime-bound`,
`semantic-review-catches-what-numeric-gate-passes` (3/16 answers changed
wording under a passing numeric gate; reviewed as equivalent),
`teacher-forced-tokens-do-not-freeze-stage-conditioning` (free-running
natural baseline recorded alongside the teacher-forced gate).

Not applicable (decode-path or other-target recipes this prefill probe
did not exercise): `decode-retirement-overlap-device-feedback`,
`error-ranked-neuron-split-across-ane-and-gpu`,
`metal-profiler-enablement-needs-recorded-device-evidence`,
`metal-shader-registration-history`,
`mlx-defer-prefix-wait-to-first-token`,
`mlx-explicit-state-compile-boundaries`,
`mlx-token-lookahead-presized-kv`,
`shape-scoped-fast-path-ships-stock-fallback`,
`qwen3-token-lookahead-kv-presizing`.

## Remaining work (for the manager, not self-dispatched)

- The M4 no-overlap finding is specific to this stack (M4, MLX 0.32.3,
  coremltools 9.0, CPU_AND_NE blocking predict). A later bounded task
  could test async ANE submission (callback / new-in-MLX async APIs) or
  a different chunk schedule before the direction is closed; the
  per-layer pricing here is the design input.
- The chunking bit-exactness question needs an independently reviewed
  numerical/state/answer acceptance protocol (e.g. FP32-boundary or
  per-case answer-equivalence bar) if K=2 chunked prefill is ever to be
  admitted; this probe's per-layer divergence profile is the evidence
  base.

TASK-DONE minicpm5-wf-probe-1

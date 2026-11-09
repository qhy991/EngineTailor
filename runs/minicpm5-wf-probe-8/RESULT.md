---
slug: minicpm5-wf-probe-8
verdict: GO
gate: PREDICTED_PASS_NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: 2666.0
metric_after: 1921.7
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: fp16-ane-mlp-rescaled
fp8_baseline_attr:
recipe_outcomes: fused-gpu-ane-handoff-and-merge=HELD;ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;resident-dense-layer-gain-needs-model-lifetime-bound=HELD;ane-program-rotation-costs-wavefront-throughput=HELD;macos-compressor-first-touch-voids-cross-process-ttft=HELD;int8-ane-mlp-semantics-transfer-from-mlx-simulation=CONFIRMED_REFUTED
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: GO_PENDING_OWNER_IMPLEMENTATION_APPROVAL
direction_reason_code: MEASURED_GO
direction_reason: Round 29 of issue #252. The owner's step-1 (fp16 semantics PASS, same hour) reframed the round: the rescue paths presupposed a failing precision, and fp16 does not fail. This run measured what deliverability still needed. (1) Per-layer attribution on the real programs: int8 is broken at 27 of 42 layers (rel-RMSE 23-577, outputs saturated at fixed 512/257 ceilings), so probe-4 section 2's single-layer 1.73e-2 landed on one of the 15 good layers and never described the lane; fp16 is broken at exactly 5 layers (L01/07/08/40/41, rel-RMSE 0.07-0.94) on outlier activation rows only, by saturation of the SiLU(g)*u intermediate carried at the fixed 2**8 down-side scale. (2) The saturation is fixed by fitting that scale per layer (s_down 6/1/6/4/4): all five re-scaled programs measure 0.0002-0.0005, better than the standard fp16 layers' ~0.0007, same bytes, same placement. (3) The candidate - 42 fp16 programs with those five re-scaled - predicts the registered gate at EXACTLY the baseline's own agreement: teacher-forced en 42/42, zh 32/33 (the one mismatch is baseline's own pre-existing divergence on this cell), giving zh 168/171, en 262/262, overall 430/433 against floors 166/259/424, and free-running output on both long cells is readable and fact-preserving (the zh answer is now baseline's own text). (4) Clean timing: steady-state swapout-flat rounds give 1921.7 ms vs 2666.0 ms production on the usable English cell, -27.92%; the first wavefront after program load pays a one-time +17k-page decompression (+0.75 s). (5) Residency: a paced 0.2 s/program load holds all 42 programs with swapouts flat; a tight loop swaps. Verdict: GO with the implementation plan in section 8, awaiting owner approval per the round's own rule.
direction_evidence: RESULT.md,READING-RULES.md,runs/minicpm5-wf-probe-8/evidence/attr-table.json,runs/minicpm5-wf-probe-8/evidence/attr-fp16.json,runs/minicpm5-wf-probe-8/evidence/attr-int8.json,runs/minicpm5-wf-probe-8/evidence/attr-f16rs.json,runs/minicpm5-wf-probe-8/evidence/config-f16_rs5.json,runs/minicpm5-wf-probe-8/evidence/config-f16_rs5_timing.json,runs/minicpm5-wf-probe-8/evidence/config-all_i8.json,runs/minicpm5-wf-probe-8/evidence/config-all_f16.json,runs/minicpm5-wf-probe-8/evidence/fit-sweep-fp16.json,runs/minicpm5-wf-probe-8/evidence/capture.json
direction_reopen_trigger: Owner approval of the section-8 implementation plan, or a measured refutation of its premises: the stability prediction (registered gate on the wired engine disagrees with the two-cell prediction), the clean-latency reading (swapouts not flat in a production-shaped run), or the saturation mechanism (a workload whose 2**8-scale act_s exceeds ~2**15 on MORE layers, i.e. the five-layer re-scale set does not generalize - the compile-time fit in the plan covers this by fitting every layer from a calibration capture).
summary: Round 29 resolves. The int8 ANE wavefront's failure is per-layer quantization saturation at 27 of 42 layers, not a mild uniform error (probe-4 measured one of the 15 good layers). The fp16 lane's only defect is 5 layers whose 2**8-scaled SiLU(g)*u intermediate saturates on outlier rows; re-fitting that scale per layer fixes all five (0.0002-0.0005 rel-RMSE). The resulting 42-program fp16 wavefront predicts the registered gate at baseline's own 430/433 and runs the English long cell at 1921.7 ms vs 2666.0 ms production, -27.92%, steady-state swapout-flat, with a paced-load residency recipe and a bounded first-touch page-in. GO with an implementation plan; owner approval is the next step.
---

# MiniCPM5-2B/M4 — round 29: why int8 broke, how fp16 is fixed, and the deliverable config

Archive-only measurement. No runtime source changed. Reading rules were
written and committed before any number existed (`READING-RULES.md`, commit
`a40a7d2`); the owner's same-hour step-1 result (fp16 semantics PASS)
redirected the round mid-flight, and every place this receipt departs from
the pre-registered plan says so explicitly.

## What this run answers

The round opened with three named fix paths for a failing int8 lane (mixed
precision, hybrid placement, residual correction) and a per-layer error table
as their input. The owner's step-1 then measured the un-quantized fp16
wavefront's free-running output as language (15/16 token-identical to
`gpu_k2`, the one divergence fluent and fact-preserving) and declared the
rescue premise void: fp16 does not need rescuing. What deliverability still
needed, and what this run measures:

1. **Why** the int8 lane failed — per-layer, on the real programs, not the
   MLX simulation (the round's original task 1, completed as evidence);
2. whether **fp16** has its own per-layer defects on the real programs
   (it does — five layers — and they are fixable);
3. the candidate's **registered-gate prediction** (stability + semantics on
   the two cells the lever can touch);
4. **clean timing** under the owner's residency guard (swapouts move → the
   round is void), and the **residency** recipe that makes it hold.

## Environment

- Apple M4, 16 GiB. `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`,
  mlx 0.32.3, mlx-lm 0.32.0, coremltools 9.0.
- Snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, 42 layers,
  hidden 2048, intermediate 6144, no sliding-window layers (asserted).
- Both Metal locks via `orchestrate.lock_run` for every device stage, queued
  behind foreign jobs; compile stages outside the locks (house convention).
- 84 programs compiled fresh this run (42 fp16 at exactly 75,517,159 B,
  42 int8 at exactly 37,802,092 B, per-layer size guards) plus 5 re-scaled
  fp16 programs (75,517,174 B) for the saturation fix.
- Captures: every layer's production MLP input on both long cells, BF16 bits,
  exact (`evidence/capture-all-*.npz`, on disk), top-1 of both capture
  prefills matches the frozen trajectories' first tokens.

## 1. The per-layer table: int8 is broken at 27 of 42 layers

`evidence/attr-table.json`. Per layer, on the captured production MLP inputs
of `retrieve-en-exception` (T=2029), against the FP64 oracle of the exact
stored weights, through the real compiled programs fed exactly as the
wavefront feeds them (input ×2⁸, PAD-1024 tiles):

| group | layers | ANE fp16 rel-RMSE | ANE int8 rel-RMSE |
|---|---|---|---|
| clean | 37 (fp16) / 15 (int8) | 0.0006–0.0008 | 0.007–0.021 |
| saturated | **5 (fp16)** / **27 (int8)** | **0.073–0.936** | **23.5–576.6** |

The incumbent GPU BF16 MLP measures 0.0021–0.0047 per layer, so the op-level
budget (1.05× the better of GPU BF16 and ANE fp16) is ~4.5e-3 everywhere:
**all 42 int8 layers are over budget — 15 mildly (2–5×), 27 catastrophically
(5000–130000×)** — while 37 of 42 fp16 layers sit at 0.16× budget.

Three facts that change the campaign's understanding of this lane:

- **probe-4 §2 measured layer 20, which is one of the 15 good int8 layers**
  (0.0173 here, matching its 1.7335e-2). The int8 lane was never "1.7e-2 of
  mild uniform error"; it is 27 of 42 programs whose outputs saturate at
  fixed ceilings (exactly 512.0, or 256.8–264.8) with rel-RMSE 23–577.
  probe-7's non-language output is what 27 saturated MLPs do, not what
  compounding 1.7% errors do.
- No measured statistic separates the 27 from the 15: not weight maxima
  (good layers reach gate 1.195 / up 1.203 / down 1.461; broken layers go as
  low as 0.467 / 0.482 / 0.828), not input or intermediate activation maxima
  (L16's are among the smallest and it saturates at 257). The saturation is
  internal to the ANE's quantized conv pipeline; this harness cannot see
  deeper, and the receipt does not pretend to.
- The 15 good layers are listed for any future residency-driven int8 swap:
  {0,2,3,4,5,12,15,17,18,19,20,21,23,24,25}. Even those are 2–5× the
  op-level budget, and their end-to-end compounding was never measured —
  int8's registered-gate failure (427/433, MLX-simulated) and probe-7's
  non-language are the only end-to-end int8 readings, and both are negative.

## 2. fp16's five saturation layers, and the fix

Same table, fp16 column: 37 layers at 0.0006–0.0008, and **five layers —
L01 0.0726, L07 0.9358, L08 0.3128, L40 0.6308, L41 0.2644** — broken with a
distinct signature: no NaN/Inf, 100% of the squared error in the worst 1% of
rows (≤20 of 2029).

The mechanism is the SiLU(g)×u intermediate, which the program carries at the
fixed 2⁸ down-side scale. Computed offline in FP32, that intermediate's
maximum (`act256`) is 60,844 / 1,078,404 / 34,431 / 215,085 / 132,500 at the
five layers — and the clean layers' max is 16,945 (L09). **Every layer with
act256 above ~2¹⁵ is broken; every layer below is clean.** The hot rows are
the massive-activation outlier rows — primarily the `<s><|im_start|>`
attention-sink positions (L07 row 0 input absmax 30.4; L41 row 0, 69.0) —
which is why the un-fixed fp16 wavefront still answered correctly end to end:
the corruption lands mostly on sink tokens, and the owner's step-1 measured
the consequence (fluent, one divergence at token 3 on the Chinese cell).

The fix is a per-layer fit of the down-side scale, `s_down =
power_of_two_scale(act_max)` — the same rule probe-1 used to pick the fixed
8, applied per layer. Re-scaled programs (s_down = 6/1/6/4/4 for
L01/L07/L08/L40/L41, `evidence/attr-f16rs.json`):

| layer | fp16 rel-RMSE | re-scaled rel-RMSE |
|---|---|---|
| L01 | 0.0726 | **0.00037** |
| L07 | 0.9358 | **0.00017** |
| L08 | 0.3128 | **0.00053** |
| L40 | 0.6308 | **0.00045** |
| L41 | 0.2644 | **0.00052** |

All five land **better than the standard fp16 layers' ~0.0007**, at identical
compiled size and placement, with the I/O contract unchanged (input still
×2⁸, output still true-scale). The implementation plan fits every layer this
way at compile time, so the five-layer set here is the measured
demonstration, not the proposed surface.

## 3. The candidate's registered-gate prediction

Candidate `f16_rs5`: 42 fp16 ANE programs, the five saturation layers
re-scaled. The registered gate is two layers with independent vetoes; the
lever is length-gated at T≥1024, so only the two long cells can move
(probe-7 verified all 14 short cases bit-identical across arms; this run's
V2 re-verified the all-GPU map bit-exact against the production prefill in
all 42 KV layers and logits on both cells).

**Stability layer, teacher-forced top-1** (`evidence/config-f16_rs5.json`):

| cell | candidate | floor | short-case contribution | predicted total |
|---|---|---|---|---|
| retrieve-en-exception | **42/42** | ≥39/42 | en short = baseline's 220/220 | **en 262/262** (floor 259) |
| retrieve-zh-exception | **32/33** | ≥30/33 | zh short = baseline's 136/138 | **zh 168/171** (floor 166) |

Predicted overall **430/433 (floor 424) — exactly the baseline's own
agreement.** The single zh mismatch (step 22) is baseline's own pre-existing
divergence on this cell (probe-4's gate-baseline also misses exactly one
there); with the saturation fixed, the wavefront's trajectory *is* the
baseline's trajectory at the resolution teacher forcing can see. For
contrast, the pre-fix all-fp16 run measured zh 29/33 — one token under the
floor — with mismatches at [3, 19, 22, 30]; the re-scale recovered three of
the four. Determinism check: two independent teacher-forced passes on the
English cell reproduce token-identically.

**Semantic layer, free-running greedy**: both cells' texts are readable
(`unreadable()` clean) and preserve the rubric's required facts. The English
cell returns the exact frozen JSON. The Chinese cell — which the un-fixed
fp16 wavefront answered with a divergent (but fluent) paraphrase — now
returns **the baseline's own answer verbatim**: "唯一的阻塞项由 owner Mira
负责，在恢复快照并通过校验和验证后可继续。目前由于该异常未解除，无法进行文档分区的重建。"

This is a prediction of the gate from the two cells the lever can touch, not
a run of it; the implementation plan names the real two-layer gate run on
the wired engine as the acceptance step.

## 4. Clean timing under the residency guard

`evidence/config-f16_rs5_timing.json`. Design: timing-only process (no
comparator co-residency during wavefront rounds), per-round page ledgers, a
round void if swapouts moved across it (the owner's rule), 8 wavefront
rounds then 8 production rounds per cell.

`retrieve-en-exception` (the campaign's usable cell):

| arm | rounds (swapout-flat) | median |
|---|---|---|
| wavefront | 1719.0, 1897.5, 1906.2, 1921.7, 1986.5, 2023.6, 2098.6 | **1921.7 ms** |
| production `full` | 2632.9, 2642.5, 2662.4, 2666.0, 2666.5, 2668.2, 2745.9 | **2666.0 ms** |

**−27.92%.** (First rounds of each arm paid one-time page-ins and are void:
wavefront round 0, +17,472 pages and +756 ms; production round 0, +122,076
pages and 8853.8 ms. The remaining seven rounds per arm are flat.)
Against probe-5's documented production 2620.2 ms the same median is
−26.6%; against the owner's arithmetic estimate for fp16 (~1886 ms, −28%)
the measurement agrees. The Chinese cell reads −35.05% with both arms
internally consistent; per probe-5's cross-run-drift convention the English
cell is the headline.

So the fp16 lane costs about 4.6 points of the int8 lane's −32.53% and buys
a candidate that produces language.

## 5. Residency: the recipe that holds, and the one-time cost

- **Paced load holds; tight loop swaps.** Loading 42 fp16 programs in a
  tight loop moved swapouts (+252 pages by layer 22 under a pressured
  machine, guard fired). The same load at 0.2 s/program held **swapouts
  flat** with the engine resident (`evidence/fit-sweep-fp16.json`, and
  repeated inside both config runs). The mechanism: the compressor absorbs
  program pages if given wall time; a fast allocation forces it to swap.
- **Steady-state wavefront operation is flat.** After the one-time page-in,
  seven consecutive wavefront rounds move zero pages. The ANE predict path
  pulls program pages back to wired on first touch (wired +4.3 GiB across
  the first wavefront), then holds them.
- **First touch costs ~+0.75 s.** Wavefront round 0 after program load pays
  +17.5k pages of decompression. Between sessions the kernel re-compresses
  program pages, so this is a per-idle-period cost, the
  `macos-compressor-first-touch-voids-cross-process-ttft` recipe's shape. A
  production engine that cares about first-token latency after idle pins or
  pre-touches the programs; the implementation plan notes it.
- **What does NOT hold: co-resident full-prefill transients.** The
  production arm's single-eval 2029-token forward (~2–3 GiB of transients)
  on top of 42 resident programs forces ~3 GiB of swapouts — the earlier
  all_f16 run's timing was voided by exactly this, and the timing-only
  design exists because of it. A production engine never runs the two
  shapes co-resident; a measurement harness that compares them in one
  process must separate them, as this run does.

## 6. The three original fix paths, disposed

Per the owner's redirect, all three presupposed a failing precision:

- **(a) mixed precision** — superseded. The precision mix that passes is
  fp16 everywhere with re-scaled scales where fp16 saturates; no int8 layer
  is needed, and int8 brings the 27-layer saturation with it.
- **(b) hybrid placement** — dead on the residency-gain arithmetic as a fix
  for numerics, and unnecessary once fp16 passes. (Keeping it as a
  residency lever would cost ~45 ms of GPU-serial per GPU layer per cell;
  at the measured −27.92% the ≤5-layer version costs ~4–5 points for
  nothing, and the ~20-layer version the int8-era fit math implied falls
  under the −20% floor.)
- **(c) residual correction** — reduces to (b): fp16's five-layer errors
  are row-sparse (100% in ≤20 rows, mostly sink tokens) so correction would
  be cheap, but the re-scale makes it unnecessary; int8's broken layers are
  error-dense (top-10% share 1.0 at 21 of 27 layers), so correcting them is
  a full GPU MLP per corrected layer — the work the wavefront exists to
  remove.

## 7. Reading the table against the gate — the round's discipline note

The round asked that "gate 失败" and "误差超预算" be kept distinct, and the
measurements force exactly that distinction, three ways:

- int8's op-level budget failure (42/42 over) and its end-to-end failure
  are *different measurements of the same dead candidate*; the gate was
  amended to admit its MLX-simulated shadow (166/171) while the real lane
  produced non-language. **The gate was never the blocker; the program was.**
  The `all_i8` control this run adds makes the failure total on both layers:
  teacher-forced top-1 on the long cells is **0/42 and 0/33** — the real
  int8 wavefront fails the stability layer as catastrophically as the
  semantic one, deterministically (two passes, token-identical). Its exact
  garbage is engine-version-dependent: probe-7's texts and this run's share
  the prefixes `30)040p` / `ractable` and diverge after, because probe-7 ran
  the `et-arm-residency` engine and this run runs this checkout's. The
  pre-registered V1 asked for exact-text reproduction; what holds is the
  substance (both cells non-language, reproducibly), and the exact-byte
  variance is itself recorded as the finding.
- fp16's five broken layers are *over the op-level budget* (0.07–0.94 ≫
  4.5e-3) and yet the un-fixed end-to-end candidate produced fluent,
  fact-preserving answers, failing only the stability prediction by one
  Chinese token. **Over-budget per-layer error is not an end-to-end verdict.**
- The re-scaled candidate is within budget at 42/42 layers *and* predicts
  the gate at baseline's own agreement. **The two readings agree only once
  the program is right.**

## 8. Implementation plan — for owner approval (not implemented this round)

1. **Compile-time per-layer scale fit.** Extend the program builder to fit
   `s_down` per layer from a calibration capture (the production MLP
   activations of a long real request), `power_of_two_scale(act_max)` per
   layer; keep `s_in = 8`; keep the compiled-size guards. Measured
   demonstration: this run's five re-scaled programs.
2. **Wire the wavefront into the candidate engine** for T ≥ 1024: probe-2's
   K=2 schedule with pinned k/v projections, per-layer fp16 programs,
   **paced program load (0.2 s/program)** at engine init, rollback = the
   production prefill below the split and on any ANE failure.
3. **Acceptance** (the deliverable bar): the registered two-layer gate
   (`enginetailor.models.minicpm.gate` + `gate_semantic_agent`) on the wired
   engine, unmodified corpus; timing vs the production prefill on both long
   cells under the swapout guard (void a round that moves swapouts);
   residency receipt (paced load, steady-state ledger); the first-touch
   page-in measured and written into the delivery notes.
4. **Production notes to carry:** first wavefront after an idle period pays
   ~+0.75 s of program page-in (mitigate by pre-touching programs on idle
   if TTFT-after-idle matters); decode and sub-1024-token prompts are
   untouched; the 15-good-layer int8 set is the documented fallback if
   residency ever demands a smaller lane — with its compounding unmeasured
   and its own task.

## Not claimed

- **That the registered gate was run.** It was not; the candidate is not
  wired into the engine. The prediction rests on the verified length-gating
  (14 short cases bit-identical) plus measured long-cell teacher forcing and
  free-running text, and it predicts *exactly baseline's own* 430/433.
- **That −27.92% is the delivered number.** It is the clean steady-state
  median of this candidate on the usable cell; the delivered engine's number
  comes from its acceptance run.
- **A mechanism for the int8 saturation below "the ANE's quantized conv
  pipeline saturates at fixed ceilings."** No weight, input, or intermediate
  statistic this harness sees separates the 27 from the 15; the empirical
  table stands, the deeper cause is unobserved.
- **That the five-layer saturation set is closed.** It is the set on this
  corpus's long cells. The compile-time fit in the plan fits every layer
  from a calibration capture, so a workload with different outlier rows is
  covered by construction; a fixed five-layer allowlist would not be.
- **Decode, or cells below the K=2 split.** Untouched by the lever and not
  re-measured here.
- **zh headline status.** The zh cell reads −35.05% with internally
  consistent arms, but cross-cell comparison convention (probe-5) keeps the
  English cell as the headline.

## Recipes consulted and drafted

Consulted: `fused-gpu-ane-handoff-and-merge` (HELD — the join is unchanged),
`ane-resident-mlp-gain-needs-unified-memory-headroom` (HELD — fp16's extra
1.6 GiB over int8 is exactly the residency cliff edge),
`resident-dense-layer-gain-needs-model-lifetime-bound` (HELD),
`ane-program-rotation-costs-wavefront-throughput` (HELD — same lane shape),
`macos-compressor-first-touch-voids-cross-process-ttft` (HELD — the +0.75 s
first touch),
`int8-ane-mlp-semantics-transfer-from-mlx-simulation` (CONFIRMED in its
REFUTED form — the MLX simulation admitted what the real lane destroys, and
this run's table shows why per layer).

Drafted (this run): `ane-mlp-silu-intermediate-saturates-at-fixed-scale`
(the 2⁸-scale SiLU(g)×u saturation, the ~2¹⁵ boundary, the per-layer
power-of-two fit that fixes it), `int8-ane-conv-saturation-is-per-layer`
(single-layer op-level numerics do not transfer across layers on the
quantized ANE path; 27/42 with fixed output ceilings, no observable
separator), `ane-program-paced-load-avoids-swapout` (tight-loop load swaps;
0.2 s/program pacing lets the compressor absorb the lane).

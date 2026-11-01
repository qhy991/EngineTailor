---
slug: jev-ane-wavefront
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: bench contamination rule voided every block (host swapouts counter, not the candidate); no per-row guard violation
metric_name: suite_ms
metric_before: 2533.0
metric_after: 2240.3
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-ane-wavefront-candidate
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The integrated K=2 PAD=1408 GPU/ANE diagonal wavefront reproduced the probe mechanism end to end (16-block paired medians: suite 2533.0 -> 2240.3 ms = -11.6%, HL -12.63%, p 1.5e-5, long rows +9.5..+16.6%, twin A/A -0.02% usable, GATE PASS + CONTROL PASS under the coreml interpreter) but the registered bench admitted 0 of 16 blocks because the host-wide vm_stat swapouts counter rose during every block of the run window, so the automatic BENCH ADMIT never fired and the win bar's "registered A/A twin bench" clause is not formally satisfied.
direction_evidence: RESULT.md,runs/jev-ane-wavefront/bench/bench.json,runs/jev-ane-wavefront/stage2-numerics.json,runs/jev-ane-wavefront/gate/gate.json,runs/jev-ane-wavefront/fallback-smoke.json
direction_reopen_trigger: rerun the same registered twin bench on this host in a window where vm_stat swapouts stay flat across blocks (the pre-bench baseline was ~1.16e8 swapouts with 2.1 GB swap already used and free swap < 1 GB; every prior admitted Jev bench this campaign ran at ~9.2e7 swapouts with +0 per block)
summary: Wavefront reproduced and GATE PASS with -11.6% suite medians over 16 blocks, but 0 blocks were valid under the swapouts contamination rule, so the registered bench verdict is REJECT and the win bar is not formally met.
---

# Jev GPU/ANE wavefront candidate — RESULT

Worker branch `task/jev-ane-wavefront`, commits `3b46632` (implementation + tests + README)
and `9f8b7e0` (gate-split envelope fix) on dispatch base `.task-base` = `f87fc87`
(parent verified best: `0671a83`, the FP16 tip, suite 20252.0 ms). Both the FP16-compute
WIN and the vision pre-block memoization ENABLE are default-on in this tree; the wavefront
is installed beside them exactly as dispatched.

## Verdict: STOP (mechanism verified, admission blocked by the environment)

The candidate did everything the task asked of the code:

- **Stage 1** — `enginetailor/models/jev/ane.py` implements the probe schedule verbatim
  (two-lane diagonal, K=2, PAD=1408, real per-layer `ArraysCache`/`KVCache`, 3D
  position slicing, full-T concatenated output, `mx.async_eval` pre-submission of the
  next unit's mixer, zero-padded conv-layout feeds built on the GPU, lazy ~20 s
  one-time program load, content-addressed r3 packages with in-place recompile).
  `engine.py` installs it env-gated (`JEV_ANE_WAVEFRONT`, default on) with the
  coremltools import guard; committed as soon as it ran end to end
  (`runs/jev-ane-wavefront/stage1-run.json`: warm row 655 ON 3361/3223/3268 ms vs
  probe 3265 ms; guard row 673 stock).
- **Stage 2** — numerics vs the stock arm in one process, ABBA x3
  (`runs/jev-ane-wavefront/stage2-numerics.json`): row 655 max|dp| 0.0012 (+19.1%),
  row 1481 2.6e-05 (+11.8%), row 1196 0.0011 (+16.8%), row 1177 0.0073 (+8.3%);
  guard row 673 bit-exact (0.0). All in the probe classes (<= 0.0073 vs gate stock
  scale 0.0249). Committed immediately after this passed.
- **Stage 3** — the registered twin bench ran to its `--max-blocks 16` cap under the
  coreml interpreter with both arms and the lock wrapper on that interpreter. Every
  visit completed, every arm's probabilities were byte-identical across all visits
  (`all_stable: true`), no thermal pressure, swap_used flat — but **0 of 16 blocks
  were valid** under the arm-blind contamination rule, because the host-wide
  `vm_stat` swapouts counter (already at ~1.16e8 before the bench, page-granular)
  rose by 26k-70k during every block. `bench.json` therefore reports
  `BENCH REJECT` with `valid_blocks: 0` and no verdicts.
- **Stage 4** — `gate_final` under the coreml interpreter: **GATE PASS**
  (`runs/jev-ane-wavefront/gate/gate.json`, candidate commit `9f8b7e0`): 72 cases,
  mean candidate KL 1.371e-5 = **0.085x stock**, worst candidate error 0.01035 =
  **0.42x stock**, byte-identical across the two collection runs. **CONTROL PASS**
  (`runs/jev-ane-wavefront/gate-control/`): the class-reversed control is convicted
  on every rule.
- **Stage 4b** — stock-interpreter fallback smoke
  (`runs/jev-ane-wavefront/fallback-smoke.json`): under
  `minicpm-ocr-env/bin/python` (no coremltools) the import guard logged once
  ("JEV_ANE_WAVEFRONT: coremltools unavailable; using the stock path"), the engine
  ran the stock path, and probabilities on rows 673 and 655 are **bit-identical**
  (max|dp| 0.0) to the stage-2 stock arm.

The formal win bar requires the registered bench verdict, and the registered bench
rejected with zero valid blocks. Per the task's own stop rule that is a STOP, with
the numbers preserved.

## The measured evidence (16 blocks, all visits, contamination aside)

Because every block was voided by the same environmental condition, the paired data
is reported descriptively (this is *not* the registered verdict):

- Suite (8-row mean of per-row medians): baseline 2533.0 / twin 2532.6 / candidate
  **2240.3 ms** = **-11.56%**; Hodges-Lehmann over the 16 paired blocks:
  **-12.63%**, Wilcoxon p = 1.5e-5.
- Per-row medians (baseline -> candidate, gain): 655: 3981.0 -> 3320.4 (**+16.6%**);
  1196: 4130.0 -> 3541.7 (**+14.3%**); 1177: 3984.2 -> 3431.7 (**+13.9%**); 1481:
  5829.1 -> 5276.6 (**+9.5%**); short rows stock-path class: 673 +1.3%, 1567 -0.9%,
  357 -0.6%, 323 -0.9% (all inside the twin spread; per-cell rank_stats: no cell
  significantly slower by more than 1%, Bonferroni over 8).
- A/A twin: HL -0.018%, p 0.63, `usable: true` — the apparatus itself was healthy
  in-flight; only the swapouts counter voided the blocks.

The contamination is host-wide, not candidate-caused: swapouts rose in blocks
containing only baseline and twin visits as much as in candidate blocks, the
pre-bench baseline (swapouts ~1.16e8, swap_used ~1.9-2.2 GB of 3 GB, free swap
< 1 GB) differs from every earlier admitted Jev bench this campaign (e.g.
jev-fp16-compute, jev-vision-tower-2-verify: ~9.2e7 swapouts, +0 per block), and
the swap file is fixed at 3 GB with ~1.1 GB of desktop-agent residency (this
session's driver process alone measures ~1.16 GB RSS). The wavefront adds
~1.7-2 GB of resident ANE programs (probe stage-1 receipt), which the 16 GB host
carried swap-clean in the probe and in stage 1/2 here — but the host entered this
window with materially less swap headroom than the probe window had.

## Why the numbers should still be trusted (and what would formally reopen it)

The same mechanism, same code path, same arms and same interpreter were measured
twice: the read-only probe (10 samples/arm, ABBA, +10.0..+17.9% on all four long
rows, suite projection -13.1%) and this integration (96 visits, +9.5..+16.6%,
suite -11.6%). The gate and control are green. The reopen trigger is mechanical:
rerun the identical registered bench command when the host's swapouts counter is
flat (reboot or freed residency), which per the fp16/vision-tower receipts earlier
today is the normal state of this host.

## The one deviation from the probe design (recorded)

`9f8b7e0`: the gate split contains rows up to T=3038; their K=2 chunks (1519)
exceed PAD=1408, so the first gate collection aborted on the chunk-geometry
assert. Fix: rows with T > 2*PAD (2816) take the stock path. No timing row is
longer than 2786, so the benched envelope (1600 < T <= 2816) is exactly the
probe's, and the longer gate rows run the stock path (numerically stock, within
budget — the gate passed after the fix on the same collection rule).

## Wall share context

FP16 tip attribution (runs/jev-profile-r3, row 655): MLP 36.1%, vision 34.2%,
GDN 20.4%, attention 6.9%. The wavefront attacks the MLP share on long rows
only; the residual gap to the CORRECTION.md ceiling (-27% row 655) is the
serialized mixer + host bridge, in line with the probe's per-unit pricing
(ANE predict T1408 26.5 ms b2b vs GPU MLP 31.2 ms, bridge ~1.5-3 ms/unit).

## Recipes and knowledge used

- Skills: `apple-ane/SKILL.md` + lessons (L4 residency, L6 GPU/ANE overlap, L11
  tanh-form SiLU, L14 ~2.4 GB ANE resident limit, L16 GPU-side transposes),
  `enginetailor-measurement-design` + `references/metal.md` (ABBA, both Metal
  locks, 1 GiB MLX buffer cache, census per block, arm-blind invalidation),
  `enginetailor-profiling`, `metal-profile-report`, `enginetailor-engine-design`.
- Wiki (mwiki, CPU-only): `runtime-measurement`, `metal-profiling`,
  `mlx-async-evaluation`, `fusion`, `llamacpp-metal-tuning`, `mlx-execution`.
- Recipes: `ane-resident-mlp-gain-needs-unified-memory-headroom` — **HELD**: the
  24-program PAD=1408 resident set (~1.7-2 GB) ran swap-clean beside the engine in
  the probe and in stages 1-2 here; the unified-memory bridge is the residual cost
  the diagonal schedule minimizes; the contamination that voided the bench blocks
  is host-wide swap pressure the recipe warns to size for, and it is the recorded
  reopen trigger. `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: the
  -27% row-655 ceiling was derived against the pre-FP16 tip; against the FP16 tip
  this candidate measures +16.6% on row 655, and the r2b attribution it was based
  on is expired.

## VERDICT docstrings

Every runtime variant carries its VERDICT docstring at the top of its module:
`enginetailor/models/jev/ane.py` (the wavefront runtime: schedule, interpreter
requirement, numerics class, rollback), `enginetailor/models/jev/engine.py`
(candidate header updated with the wavefront paragraph), and the README boundary
record (`enginetailor/models/jev/README.md`, "GPU/ANE wavefront path").

## Front-matter field notes

- `default_on: true` — the wavefront is default-on in the committed source
  (`JEV_ANE_WAVEFRONT` unset = on) with rollback `JEV_ANE_WAVEFRONT=0` and the
  import guard both proven to restore the stock path.
- `win_bar_met: false` — the win bar requires the registered bench verdict; the
  registered bench admitted 0 valid blocks. The measured effect sizes (probe
  +10.0..+17.9% per long row; this integration -11.6% suite medians, HL -12.63%,
  p 1.5e-5, twin usable, GATE PASS) all clear the >= 5% WIN threshold
  descriptively, but the formal admission is the orchestrator's to redraw on a
  clean-host rerun.
- `strategic_merge: true` (ENABLE-class value): the committed substrate is
  durable — an in-process Core ML lane for the Jev text stack with the two-lane
  overlap scheduler, the r3 content-addressed program cache with in-place
  recompile, and a bit-exact stock fallback — whose concrete consumer is the
  clean-host rerun of this exact bench (and any later K=4/second-shape-family
  follow-up, which the probe priced but did not build).
- `direction_outcome: TESTED_STOP` / `MEASURED_STOP`: the direction's mechanism
  is measured and real; the stop is an admission-rule block, not a falsified
  mechanism. Reopen trigger: a window with flat vm_stat swapouts (see above).

TASK-DONE jev-ane-wavefront

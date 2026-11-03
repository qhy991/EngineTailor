---
slug: minicpm5-wf-probe-2
verdict: STOP
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: 2661.2
metric_after: 1749.7
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: mlx-foreign-provider-ordering-and-array-lifetime=REVISED_BY_L49;mlx-lazy-node-construction-is-not-submission=REVISED_BY_L49;fused-gpu-ane-handoff-and-merge=HELD;ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The two mechanisms that closed probe-1 are overturned with receipts, and the schedule's prefill gain is measured and large (34.25% / 31.72% below the production prefill on the two long cells, medians of 6 interleaved rounds). The closure now rests on a different falsifier clause that probe-1 never reached: residency. The wavefront needs a compiled ANE MLP program per layer; one layer's program is 75.5 MB compiled, so 42 of them are 2.95 GiB on top of a 10.13 GiB MLX peak on a 16 GiB machine with a 12 GiB process-footprint cap. This probe priced the schedule with a single layer-20 program standing in for all 42, which is valid for timing (identical 2048-6144-2048 shape and tile) but is not a runnable engine. STOP until a footprint design exists; the gain and the bit-exactness mechanism are now measured facts, not hypotheses.
direction_evidence: RESULT.md,runs/minicpm5-wf-probe-2/evidence/wavefront.json,runs/minicpm5-wf-probe-2/evidence/scripts/probe2_wavefront.py,runs/minicpm5-wf-probe-1/evidence/evidence/ane-fit-numerics.json
direction_reopen_trigger: A per-layer ANE program footprint design that fits the 12 GiB process cap alongside the 10.13 GiB MLX peak, measured rather than argued. Candidates not evaluated here: int8 or palettized MLP weights, a swap-in schedule that keeps k programs resident and pays load cost for the rest, a single dynamic-weight program, or fewer wavefront layers chosen by measured per-layer benefit. Any of these needs its own fit/placement/numerics pass before the schedule is re-priced, because this probe's timing assumed a resident program with zero load cost per predict.
summary: Archive-only re-pricing of the K=2 GPU/ANE wavefront on MiniCPM5-2B/M4 after the L49 root cause reopened the cell. Both probe-1 closure mechanisms are overturned - GPU/ANE concurrency holds on M4 (attention waits 2.85/1.96 ms total after 83 ANE predicts per cell) and the wavefront-order GPU arm is bitwise equal to the production prefill in all 42 KV layers and in the logits once k/v_proj are pinned off MLX split-K. Wavefront prefill is 34.25%/31.72% below the production prefill. STOP on a newly reached falsifier: 42 resident ANE programs are 2.95 GiB against a 12 GiB process cap already carrying a 10.13 GiB MLX peak.
---

# MiniCPM5-2B/M4 K=2 wavefront re-pricing — RESULT

Archive-only measurement task in the reopened `minicpm5-wf-prefill-transfer`
direction (owner reopen 2026-11-02, `events.jsonl` id 302, after graft lesson
L49). No runtime source changed. Script and receipts live under
`runs/minicpm5-wf-probe-2/evidence/`.

## What this task was for

Probe-1 closed this direction NO-GO on two mechanisms. L49 root-caused both as
artifacts of the probe rather than properties of the M4:

1. The overlap arm called `mx.eval` on the GPU mixer *before* the blocking ANE
   `predict`, so the two were serialized by construction. The arm measured a
   serial sum because it was a serial program.
2. The K=2 layer-0 KV drift was MLX 0.32.3 split-K GEMM dispatch, not an
   inherent chunking rounding. `k_proj`/`v_proj` (N=256, K=2048) take
   `steel_gemm_splitk_axpby` when `ceil(M/16)*ceil(N/16) <= 1024` and
   `K >= max(M,N)`, so M=1024 and M=1005 chunks reduce in a different order
   than the M=2029 full prefill.

This task re-prices the schedule with both artifacts removed, on the real
forward rather than a synthetic mixer.

## Environment

- Interpreter `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`, mlx
  0.32.3, mlx-lm 0.32.0, coremltools 9.0, Apple M4 16 GiB.
- Model snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, 42 layers,
  hidden 2048, intermediate 6144, 16 Q / 2 KV heads, no sliding-window layers
  (asserted in the script, so one causal mask serves every layer).
- Ran under both Metal locks via `orchestrate.lock_run`, queued behind the
  foreign job rather than competing with it.
- MLX cache cap 1 GiB. Swap unchanged across the run (2447.19 MB before and
  after), free disk 36.27 GiB, `device_stop_reason: null`.

## Schedule under test

Two chunks `c0 = ids[:1024]`, `c1 = ids[1024:]` walk all 42 layers in wavefront
order. Per layer L: GPU attention of `c1` at layer L runs against the ANE MLP of
`c0` at layer L; then GPU attention of `c0` at layer L+1 runs against the ANE MLP
of `c1` at layer L. `c0`'s KV at every layer is written before `c1`'s, exactly as
a sequential prefill would. `k_proj`/`v_proj` inputs are padded to 1025 rows so
every chunk GEMM takes the regular kernel.

Three arms, 6 interleaved rounds per cell, arm order rotated each round:

| arm | what it is |
|---|---|
| `full` | production prefill: one `model.model` call, one eval |
| `gpu_k2` | wavefront order, MLP on the GPU, one eval per pair, k/v pinned |
| `wavefront` | same order, attention via `mx.async_eval`, MLP on the ANE |

## Result 1 — the wavefront order is bitwise equal to the production prefill

`gpu_k2` against `full`, both cells:

| check | retrieve-en-exception | retrieve-zh-exception |
|---|---|---|
| KV layers differing (of 42) | 0 | 0 |
| logits bit-exact | yes | yes |
| logits max abs diff | 0.0 | 0.0 |
| top-1 match | yes | yes |

This is the L49 mechanism-2 fix confirmed on the real schedule, not on a causal
test. Probe-1 reported layer-0 KV divergence amplifying through 42 layers; with
the k/v GEMMs pinned off split-K there is no divergence to amplify.

## Result 2 — GPU/ANE concurrency holds on M4

Per cell the wavefront arm issues 83 ANE predicts. Summed over all 83, the GPU
attention that was submitted with `mx.async_eval` still needed:

| cell | total ANE predict (ms) | total attention wait after predict (ms) |
|---|---|---|
| retrieve-en-exception | 1033.3 | 2.85 |
| retrieve-zh-exception | 1058.3 | 1.96 |

The GPU work retires essentially entirely underneath the blocking ANE predict.
Probe-1's "composed = serial sum" was the `mx.eval` artifact.

## Result 3 — prefill latency

Medians over 6 rounds, milliseconds:

| cell | full | gpu_k2 | wavefront | wavefront vs full | gpu_k2 vs full |
|---|---|---|---|---|---|
| retrieve-en-exception (T=2029) | 2661.2 | 2715.9 | 1749.7 | **-34.25%** | +2.06% |
| retrieve-zh-exception (T=2032) | 2652.5 | 2712.3 | 1811.0 | **-31.72%** | +2.25% |

All six rounds of every arm are in `evidence/wavefront.json`. The arms do not
overlap: `full` spans 2638-2685, `gpu_k2` 2704-2732, `wavefront` 1623-1905. The
`gpu_k2` arm prices the schedule's own cost (per-pair eval instead of one eval
for the whole prefill) at about 2%, so the ANE lane is worth roughly 36% / 33%
against the like-for-like GPU schedule.

Per predict the ANE MLP costs 12.45 / 12.75 ms at PAD 1024, consistent with
probe-1's standalone 15.1 ms measurement of the same program.

## Why this is still a STOP

The timing arm used **one** compiled program (layer 20's weights) for all 42
layers. That is sound for timing: every layer's MLP has the identical
2048-6144-2048 shape at tile 1024, so the per-predict cost transfers. It is not a
runnable engine, and the wavefront arm's KV and logits differ from `full`
accordingly (41 of 42 KV layers, logits max abs 29.3 / 28.2, top-1 changed) --
~~expected and not a defect of the schedule.~~

**That attribution is wrong; see probe-5 §4.** probe-5 ran the same schedule with
**42 distinct per-layer programs**, each layer on its own weights, and measured
the same divergence magnitude: 41 of 42 KV layers differing, first at layer 1,
logits max abs 24.10 / 56.03. The stand-in weights were not the cause. The
divergence belongs to the ANE MLP path itself, consistent with probe-4 §2
measuring ANE MLP rel-RMSE over the oracle budget. The `gpu_k2` arm's
bit-exactness is unaffected and reproduced exactly in probe-5.

Also superseded for timing: probe-5 measured that reusing one program
understates the ANE lane by **6.82%** against rotating 42 distinct programs at
the same precision. The 12.45 / 12.75 ms per predict below is a
single-hot-program figure, and a real engine pays more.

A real wavefront needs 42 programs. From probe-1's fit receipt one program is
**75,517,159 bytes compiled** (75.5 MB), so:

- 42 programs: **2.95 GiB**
- plus the measured MLX peak for this target: **10.13 GiB**
- total **13.08 GiB**, against a **12 GiB process-footprint cap** on a 16 GiB
  machine

The campaign's own falsifier names "program footprint is unsafe" as a closure
condition, and probe-1 never reached it because it closed on overlap and
exactness first. This probe reaches it. The arithmetic above uses the compiled
program size as a proxy for resident cost, which is a bound rather than a
measurement -- what a real 42-program engine actually holds resident has not been
measured, and that measurement is the first step of any reopen.

**Superseded by probe-3 and then probe-5.** probe-5
(`runs/minicpm5-wf-probe-5/RESULT.md`) is the one that settles it: 42 per-layer
int8 programs and the MLX engine hold in **one process with zero swapouts** on
the 16 GiB M4, and the wavefront runs end to end at 1767.9 ms against 2620.2 ms
production prefill (-32.53%). The residency falsifier this section rests on is
cleared. It holds by compressing 2.130 GiB, which is not free: the same probe
measured the rotation cost at +6.82% on the ANE lane and found that only the
42-program configuration drives the compressor, where a one-program control
moves it by zero. The STOP now rests solely on the registered gate, which
`int8_all` fails 427/433, an owner decision documented in
`runs/minicpm5-wf-probe-4/INT8-DECISION.md`.

probe-3 (`runs/minicpm5-wf-probe-3/RESULT.md`) built
all 42 real-weight programs and measured them. Both terms of the arithmetic
above are wrong. The task footprint is 373 MB, not 2.95 GiB, so the 12 GiB
process cap is not what binds. The weights become system **wired** memory --
+4916.8 MB, free pages 1771.9 -> 78.6 MB on the 16 GiB machine -- which is 66%
worse than the proxy and binds against physical RAM rather than a per-process
limit. Read the reopen trigger accordingly: a design that fits the process cap
is not sufficient, because wired memory cannot be split across processes,
swapped, or compressed.

## What is now settled and what is not

Settled, with receipts:

- GPU/ANE concurrency on M4. Measured.
- K=2 chunking can be bitwise exact against the production prefill. Measured, in
  all 42 KV layers and in the logits, on both long cells.
- The schedule's own overhead is about 2%. Measured.
- The ANE lane is worth 31.7-34.3% of prefill at 42 layers. Measured, with the
  resident-program assumption stated above.

Not settled:

- ~~Resident footprint of 42 programs. Not measured; bounded at 2.95 GiB by
  compiled size.~~ **Measured in probe-3 (`runs/minicpm5-wf-probe-3`), and the
  bound pointed the wrong way on both axes.** Task `phys_footprint` is 373 MB,
  one eighth of the bound, so the 12 GiB per-process cap is not the binding
  constraint. The weights land in system **wired** memory instead: +4916.8 MB,
  taking a 16 GiB machine's free pages from 1771.9 to 78.6 MB. Wired memory is
  neither swappable nor reclaimable, so no process split escapes it. The STOP
  stands; its reason changes, and the per-layer target for any reopen is 117 MB
  wired per program, not 72 MB compiled.
- ~~Whether real per-layer weights change the predict cost. Not measured; the
  shape is identical so the expectation is no, which is a guess until run.~~
  **Measured in probe-3: no.** Steady-state predict across all 42 real-weight
  layers is 9.54-14.23 ms, median 10.65 ms, with no trend in layer index; the
  spread is run-to-run noise on a ~10 ms call.
- Gate, control and free-running answers on a wavefront candidate. Not run; this
  lane is archive-only and no candidate exists to gate.
- Decode-side and non-long-cell effects. Not measured; the other 14 cases are
  76-342 tokens and do not reach the K=2 split.

---
slug: minicpm-ane-ctx-mlp-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: ane_prefill_ms_per_layer_at_workload_T
metric_before: 176.499
metric_after: 82.992
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-ctx-mlp-probe
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Fused FP16 ANE MLP programs place every op on the Neural Engine and run at 0.47x the incumbent MLX BF16 GPU MLP per layer at the workload's 8192-token tier (82.99 vs 176.50 ms) with 0.58-0.62x the GPU's own float64 error, and the first K=8/12/21 FP16 resident sets are swap-clean; per-channel int8 is falsified (2.9-6.9x the GPU error, no resident-memory or speed gain), and K=42 and the K=21/K=42 int8 arms paged.
direction_evidence: RESULT.md,runs/minicpm-ane-ctx-mlp-probe/probe.json,runs/minicpm-ane-ctx-mlp-probe/summary.json,runs/minicpm-ane-ctx-mlp-probe/timing/unit-timing.json,runs/minicpm-ane-ctx-mlp-probe/numerics/numerics.json,runs/minicpm-ane-ctx-mlp-probe/census/K21-fp16.json,runs/minicpm-ane-ctx-mlp-probe/logs/A-gate.log
direction_reopen_trigger: A census whose exercise window includes a real 8192-token prefill with the K programs bound (this one exercised the ANE programs without MLX KV growth), or a host/engine whose long-context peak leaves more headroom; K=42 FP16 (3.17 GB) and every int8 arm need that evidence before reuse.
summary: All 116 FP16/per-channel-int8 fused MLP programs placed every non-const op on the ANE and passed GATE PASS at the unchanged HEAD; FP16 is 0.47x the GPU MLP per layer at T=8192 with lower error than the incumbent, K=8/12/21 FP16 resident sets were swap-clean, int8 was 2.9-6.9x the GPU error with no memory or speed win, and K=42 or any int8 arm at K>=21 paged.
---

# RESULT — ANE MLP probe on long-context prompts (int8/FP16 x K in {8,12,21,42})

Read-only diagnostic (`change_class: measurement`, `integration_policy: archive_only`). No
engine source was changed; HEAD == `.task-base` == `4c01ced66a942333167c51b7711ebc7468d3baf4`,
tracked tree clean before and after. `python -m enginetailor.smoke` PASS before the probe.
Registered acceptance `python -m enginetailor.models.minicpm.gate_ane --variant=public` →
**GATE PASS** on the unchanged HEAD (`logs/A-gate.log`: agreement 1.0 overall, per-case
rms/budget 0.02051/0.02156 and 0.01996/0.02116, confident flips none, control rejected).

Host: Apple M4, 16 GiB unified memory, macOS 27.0 (Darwin 27.0.0), load 3.09 before the run
(< 4.0, not load-contended), swap already used 1.44 GB and free 576 MB before the first
device stage. Interpreter `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv`
(CPython 3.13.3, immutable, nothing installed), coremltools 9.0, mlx 0.31.2, mlx-lm 0.31.3,
torch 2.12.1. Model `openbmb/MiniCPM5-2B` revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`. Every device stage ran as its own process under
both Metal locks (`orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock
~/.cache/enginetailor/metal-measure.lock`); the lock was never nested. Compiled Core ML
packages live outside `runs/` at `$TMPDIR/minicpm-ane-ctx-mlp-probe-cache` (11 GiB);
`runs/minicpm-ane-ctx-mlp-probe/` is 688 KiB (largest file far below the 50 MB rule).

Scripts (task-owned, `runs/minicpm-ane-ctx-mlp-probe/scripts/`): `probe_lib.py`,
`capture_stats.py`, `build_cache.py`, `census_k.py`, `unit_timing.py`, `numerics.py`,
`summarize.py`, `probe.py` (the contract benchmark driver). Raw receipts: `capture/`,
`build/`, `census/`, `timing/`, `numerics/`, `probe.json`, `summary.json`, `logs/`.

## Headline metric

`ane_prefill_ms_per_layer_at_workload_T`, lower is better, one repeat. At the workload's
largest tier **T=8192** (mean of layers 0, 1, 20, 41):

| path | ms per layer | vs incumbent |
|---|---|---|
| incumbent MLX BF16 GPU MLP | **176.50** | 1.00 |
| fused FP16 ANE MLP, one tile-8192 program | **82.99** | **0.470** |

`metric_before` is the incumbent GPU per-layer MLP; `metric_after` is the ANE path measured
here. There is no source change, so this is not an admitted win: it is the unit saving the
candidate task would price.

## Stage P — programs and placement (116/116 ANE)

`build/build.json`: 116 programs = 42 layers x tile 2048 (census set) + 4 layers x
tiles {1024,4096,8192} x 2 precisions (timing set), each in FP16 and per-channel int8.
The FP16 program is the 20261021 fused design: gate/up 1x1 convs (2048→6144), SiLU in the
`x*inverse(1+exp(-x))` form, multiply, down as 2x3072 K-split convs, fixed per-layer
power-of-two scales. int8 is the same program post-converted with
`coremltools.optimize.coreml.linear_quantize_weights` (`linear_symmetric`, `per_channel`) —
the documented per-channel format that stays on the ANE (L5/L34); the compiled package
halves (75.5 MB → 37.8 MB). Weights are an exact BF16→FP16 cast (no requantization) for the
FP16 arm.

**Placement: all 116 programs accepted, zero off-ANE non-const ops** (MLComputePlan,
`all_on_neural_engine: true`, `off_ane_ops: []` in every record). T=8192 single-tile
programs build, load, place and predict; a tile-2048 program repeated over 8192 rows also
places and runs. Per-layer real activation statistics were captured on the frozen
documents-8192 and documents-1024 cells (`capture/activation-stats.json`); the derived
power-of-two scales match the 20261021 table for 41 of 42 layers — layer 14 moves from
s_down 8 to 6 because its long-context down-input max exceeds 64. Real MLP-input RMS is
0.161-0.850 and down-input RMS 0.024-1.689 over those layers.

## Stage C — system-wide census per K (one attempt each)

Each arm is a fresh process: incumbent `Engine(variant="candidate")` (GPU, 5.4 GB idle),
then the first K compiled programs at tile 2048, settle, then a fixed exercise window of
5 predicts per program. `delta` is the change in wired+active+compressor pages (the K=21
census method); `own` is the compiled program bytes on disk.

| K | prec | own | system delta | delta/program | sys/own | swap-outs (window) | swap used MB | verdict |
|---|---|---|---|---|---|---|---|---|
| 8 | fp16 | 604.1 MB | 824.8 MB | 103.1 MB | 1.37 | 0 | 1440→1440 | clean |
| 8 | int8 | 302.4 MB | 1402.5 MB | 175.3 MB | 4.64 | 0 | 1440→1440 | clean |
| 12 | fp16 | 906.2 MB | 1116.8 MB | 93.1 MB | 1.23 | 0 | 1440→1440 | clean |
| 12 | int8 | 453.6 MB | 1810.3 MB | 150.9 MB | 3.99 | 0 | 1440→1432 | clean |
| 21 | fp16 | 1585.9 MB | 1464.1 MB | 69.7 MB | 0.92 | **0** | 1432→1424 | **clean** |
| 21 | int8 | 793.8 MB | 1498.5 MB | 71.4 MB | 1.89 | **71,448** | 1424→2524 | **paged** |
| 42 | fp16 | 3171.7 MB | 3233.1 MB | 77.0 MB | 1.02 | **66,092** | 2460→3429 | **paged** |
| 42 | int8 | 1587.7 MB | 2932.8 MB | 69.8 MB | 1.85 | **270,096** | 2180→6344 | **paged** |

Measured facts:
- **int8 halves disk bytes but not resident memory.** K=42 int8 costs 2.93 GB of system
  delta versus 3.23 GB for FP16 (9% less, not 50%), and at K<=12 int8 costs *more* resident
  memory than FP16 (1.40 vs 0.82 GB at K=8; 1.81 vs 1.12 GB at K=12) because the compiled
  program inflates the per-channel weights at load (int8 load 12-67 s versus 1.3-6.3 s for
  FP16). The memory motive for int8 does not survive the census on this stack.
- **The per-program cost is not linear under pressure.** Marginal cost falls from
  ~103 MB/program (K=8) to ~70-77 MB/program at K=21/42, and K=21 FP16 shows a delta
  *below* its own bytes (0.92x), consistent with the prior campaign's finding that macOS
  compresses and recycles rather than growing "used" pages once free memory is gone.
- Arms ran sequentially and the host swap reservoir persisted (swap used 1.44 GB at the
  first arm, 2.46 GB before the K=42 FP16 arm); each arm's verdict uses its own window's
  swap-out delta, which is the pre-registered void rule.
- **K=21 FP16 is the largest swap-clean census point** (1.46 GB system delta, zero
  swap-outs in load and exercise). K=21 int8, K=42 FP16 and K=42 int8 are falsified by
  swap-outs and are recorded and skipped, not retried.

Scope limitation (measured): the exercise window ran the ANE programs themselves; it did
not run a full 8192-token model prefill with the programs bound. The same host measured a
documents-8192 prefill at 18.02 s with peak MLX 7.76 GB (versus 5.38 GB at 1024 tokens), so
the true long-context deployment footprint is larger than this idle-engine census. The
prior campaign's census prefill did page at K=39; this probe's clean arms therefore bound
the resident program cost, not the full long-prefill peak.

## Stage C — unit prefill timing and Stage N — numerics

Mean of layers 0, 1, 20 and 41; 3 warmups + 10 timed predicts per arm; the ANE wall includes
the two GPU handoffs (transpose + scale/cast in, cast + transpose out) and one synchronize
per call, exactly the V33 per-call structure. `shape_T` is one program at tile T;
`tile2048_repeated` is the deployed tile-2048 program run ceil(T/2048) times.

| prec | variant | T | ANE ms/layer | predict-only | GPU ms/layer | ANE/GPU | saving/layer | calls | handoff ms |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | shape_T | 1024 | 11.92 | 9.94 | 22.17 | 0.538 | 10.24 | 1 | 1.99 |
| fp16 | shape_T | 2048 | 22.05 | 18.41 | 43.96 | 0.502 | 21.91 | 1 | 3.64 |
| fp16 | shape_T | 4096 | 45.75 | 35.01 | 88.07 | 0.519 | 42.32 | 1 | 10.74 |
| fp16 | shape_T | 8192 | **82.99** | 69.92 | **176.50** | **0.470** | **93.51** | 1 | 13.08 |
| fp16 | tile2048 | 4096 | 43.12 | 37.76 | 88.07 | 0.490 | 44.95 | 2 | — |
| fp16 | tile2048 | 8192 | 89.99 | 73.58 | 176.50 | 0.510 | 86.51 | 4 | — |
| int8 | shape_T | 8192 | 82.76 | 70.10 | 176.50 | 0.469 | 93.74 | 1 | 13.10 |
| int8 | tile2048 | 8192 | 89.30 | 72.78 | 176.50 | 0.506 | 87.20 | 4 | — |

- The ANE advantage is already present at T=1024 (0.54x) and grows slightly with T; int8
  and FP16 are timing-equivalent (within noise) at every T, i.e. the ANE is not
  bandwidth-bound on these weights.
- Per-layer saving exceeds the V33 call cost at every T (10.2 ms vs ~1 ms at T=1024;
  93.5 ms vs 1 call, or 86.5 ms vs 4 calls, at T=8192). The task's timing falsifier is not
  triggered at any T for either precision.
- Shape-specific T programs and repeated tile-2048 programs are within 3-8 ms at T=8192;
  the single-tile program is never worse than the repeated deployed tile.

Numerics (seeded Gaussian at the layer's real MLP-input RMS, versus a float64 MLP of the
same BF16 weights; the GPU BF16 MLP error is recomputed on the same input for context):

| precision | relative RMSE min / median / max | vs GPU BF16 error (min-max) |
|---|---|---|
| fp16 ANE | 2.88e-3 / 2.98e-3 / 3.06e-3 | **0.58 - 0.62x** (better than the incumbent) |
| int8 per-channel ANE | 1.44e-2 / 1.69e-2 / **3.26e-2** | **2.92 - 6.85x** (layer 41 worst) |

FP16 error is flat in T (no drift from 1024 to 8192), so the long-context tier does not
degrade the arithmetic. Per-channel int8 is 3-7x the incumbent's own error and, with no
resident-memory or speed gain, is **not admissible** for this design.

## Paying-K verdict and recommendation

- **Paying (measured, census-clean)**: K=8, K=12 and K=21 in FP16; K=8 and K=12 in int8.
  **Falsified**: K=21 int8, K=42 FP16, K=42 int8 (swap-outs in the exercise window).
  **Rejected on numerics**: every int8 arm (2.9-6.9x the GPU error), independent of memory.
- **Recommended for the candidate task: FP16 at K=21** — the largest swap-clean census point
  (1.46 GB system-wide beside the 5.4 GB idle engine) carrying the same 0.47x per-layer
  saving; use **FP16 K=12** (1.12 GB) if the candidate's ABBA screen must be swap-clean with
  margin, because the 20261021 campaign saw one K=21 ABBA arm contaminated in 12 of 30 gate
  B arms.
- Inferred, not measured end to end (unit medians x K, against the 18.02 s documents-8192
  prefill): K=8 saves ~0.75 s (4.2%), K=12 ~1.12 s (6.2%), K=21 ~1.96 s (10.9%), K=42 ~3.93 s
  (21.8%) of 8K TTFT if every selected layer runs on the ANE; these are forecasts for a
  candidate task, not TTFT measurements.
- The census decides only residency, never layer choice: layers were the first K (0..K-1),
  as pre-registered for this diagnostic.

## Hypothesis: what held, what did not

- **HELD** — for some K and one precision the system-wide cost fits with no swap-out (K=8,
  12, 21 FP16) **and** the unit prefill saving at every T exceeds the per-call cost (0.47-0.54x
  the GPU per layer, plus 10-94 ms/layer against ~1 ms/call). The falsifier as stated is not
  met at any tested T.
- **HELD** — every op of every program is ANE-executed (MLComputePlan, 116/116, no
  off-ANE non-const op), including single-tile T=8192 programs and the per-channel int8 form.
- **HELD** — FP16 numerics beat the incumbent GPU BF16 MLP against float64 (0.58-0.62x) and
  do not drift with T.
- **DID NOT HOLD (int8)** — the premise that per-channel int8 buys resident memory or speed:
  resident cost is 0.91-0.91x of FP16 at K=42 but 1.7x at K<=12, timing is identical, and
  error is 2.9-6.9x the incumbent. int8 is not a paying arm on this stack.
- **DID NOT HOLD (K=42)** — 42 FP16 programs (3.17 GB) page on this host; 3.23 GB system
  delta plus the engine does not fit.
- **NOT MEASURED** — a full 8192-token prefill with programs bound, and TTFT end to end.
  The census exercised the programs, not the model's long-KV peak; the per-K TTFT numbers
  above are unit forecasts. This is the reopen trigger.

## Recipe outcome

`resident-dense-layer-gain-needs-model-lifetime-bound` = **HELD**. The recipe's prescription
— bound the prepared representation's lifetime and total payload, keep cold setup and peak
lifetime in the transfer, and do not multiply a warm resident-layer percentage across all
layers — is exactly what the census measured: 42 FP16 programs (3.17 GB) page, 21 (1.46 GB)
do not, per-program cost is sublinear under pressure, and int8's type-level size halving
does not translate into a resident-memory gain because the program inflates at load.

## Failures, retries, and other measured facts

- One script smoke preceded the measured stages (two build/placement/timing smokes and one
  K=1 census smoke, K=1 not in the registered ladder; one capture smoke on documents-1024).
  The registered stages then ran once: `probe.py` completed in 21 min 41 s, 13/13 stages
  returncode 0. Census arms were attempted once each and were not retried.
- A dtype bug in my first numerics conversion (MLX bfloat16 → numpy via the buffer
  protocol) produced no numbers in the timing receipt; numerics was then run as its own
  pre-registered stage (`numerics.py`, 32/32 arms ok) with the corrected `astype(float32)`
  path. No timing or census arm was redrawn.
- The build stage took 14 min (842.8 s) for 116 programs, dominated by 58 int8
  conversions/loads; cache 11 GiB, outside `runs/`.
- Swap used persisted across sequential arms (1.44 → 2.46 GB) and the host was already
  compressed at the first arm; no arm was load-contended (load 3.09 < 4.0).
- Core ML caches were kept outside `runs/`; no frozen oracle, anchor, original, gate or
  benchmark input was modified.

## Verdict

**STOP** — read-only diagnostic, no source admission (`archive_only`), `default_on: false`,
`win_bar_met: false`, `strategic_merge: false`, `GATE PASS` on the unchanged HEAD. The probe
direction itself is `TESTED_WIN` at unit level: FP16 ANE MLP is 0.47x the GPU per layer at
the workload's 8192-token tier with lower error than the incumbent, and K=8/12/21 FP16
resident sets are swap-clean; int8 is measured out (numerics, memory continuity) and K=42
pages. The candidate task should use FP16 K=21 (or K=12 with margin) and must verify the
full long-prefill footprint, which this census did not run.

TASK-DONE minicpm-ane-ctx-mlp-probe

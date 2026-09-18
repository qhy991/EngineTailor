# OMoE optimization trajectory — Figure-4-style visualization

Layout (2026-08-01): **2 rows × 4 columns**. Panels (a)–(d) are paper
cross-target histories; (e)–(f) local RTX 5070 Qwen3.5; **(g) local Thor
Wall-OSS**; (h) Oasis-500M / B200 archive.

This directory renders the current OMoE optimization history:

- the x-axis is the sequence of validated milestones;
- all panels map their native metric to **speedup versus a fixed peer**, so
  `1.0x` is parity and higher is better;
- blue checkpoints passed the target correctness gate;
- the Llama panel keeps one OMoE trajectory and reports the fresh BF16
  VibeSys comparison as an endpoint callout, avoiding two unsynchronized
  milestone axes;
- the Qwen B=1 panel uses the fixed fresh SGLang anchor; the matched VibeSys
  endpoint and both VibeSys c16 histories are reported in the results table and
  companion figure rather than mixed into the OMoE trajectory;
- the Llama panel excludes all OMoE and VibeSys FP8 checkpoints; the excluded
  rows remain preserved in `excluded_fp8_points.csv` with links to their
  original run artifacts;
- callout deltas are same-session causal A/B measurements;
- a gray segment exposes an environment repair without attributing it to the
  optimization agent;
- a red `X` exposes a faster branch that is blocked by the stock correctness
  gate.

The figure is deliberately **not** a waterfall. Historical checkpoints span
different sessions, so their medians drift and their local gains are not
additive. `local_ab.csv` is the attribution authority; `trajectory_points.csv`
is the historical trend.

## Headline reading

| panel | internal start → current | total internal change | current vs fixed peer |
|---|---:|---:|---:|
| (a) Pi0.5 / Orin action latency | 870.3 → 313.27 ms | 2.777x faster | 1.066x vs matched 333.88 ms PhyAI |
| (b) Llama-3.1-8B / B200 exact c16, BF16 | 1429.14 → 2787.36 tok/s | 1.950x throughput | 0.6706x vs fresh BF16 4156.70 tok/s SGLang |
| (c) Qwen3-4B / B200 B=1 decode | 364.8 → 2.669 ms/tok | 136.68x faster | 1.324x vs fresh 3.533 ms/tok SGLang |
| (d) Wall-OSS-0.5 / B200 batch-one | 684.920 → 80.212 ms | 8.539x faster | 8.539x vs official/profile anchor |
| (e) Qwen3.5-2B / RTX 5070 decode (local) | 32.8 → 91.4 tok/s | 2.787x throughput | 1.030x vs SGLang fp8 88.73 tok/s |
| (f) Qwen3.5-2B / RTX 5070 prefill FP8 (local) | 9488 → 11315.5 tok/s | 1.193x throughput | 0.804x vs SGLang fp8 14066 tok/s |
| (g) Wall-OSS-0.5 / Thor **local** | 610.316 → 280.748 ms | 2.174x faster | vs Phase-0 BF16 baseline; SLA 275 ms still open |
| (h) Oasis-500M / B200 | 612.48 → 29.53 ms/frame | 20.74x faster | vs Stage-1 saturated baseline |

The main figure is now **2×4**. Panels (e)–(f) are the local consumer-GPU
trajectories; panel (g) is the local Thor Wall-OSS campaign; panel (h) is the
Oasis archive from remote main.

## Where the gain came from

### Pi0.5

The same-session local improvements sum to 592.05 ms, while the observed
endpoint changes by 566.39 ms. The mismatch is expected from session drift and
interactions.

| class | local contribution | share of summed local deltas | main mechanism |
|---|---:|---:|---|
| capture / launch structure | 385.3 ms | 65.1% | replay the ten-step A denoise loop |
| compile + GEMM + quantization | 121.79 ms | 20.6% | L/A compile, large-K BF16 down kernel, A W8A16 |
| attention + cache + fusion | 84.96 ms | 14.3% | SDPA, Ada table, orchestration reuse, A glue fusion |

The optional L-stage W8A8 branch reaches 260.8 ms and passes the owner's `2e-2`
quantization bar, but its `1.37e-2` action error fails the stock `8e-3` gate. It
therefore remains a visible red branch rather than becoming part of the blue
trajectory.

### Llama c16

The local VibeSys from-scratch **BF16** trajectory is retained in the
companion VibeSys figure:
`476.4 → 668.0 → 1371.7 → 1560.3 → 2038.7 → 2408.8 tok/s`, or
**5.06x internal**. Its largest early lift is full decode CUDA graphs
(`668.0 → 1371.7`, +105.3% historically). A failed BF16
prefill/decode-overlap branch is shown as a red rejected point around
`2125 tok/s`. FP8 checkpoints are not plotted or included in the attribution
totals.

VibeSys raw points, A/B samples, commits, gate scope, and local source paths
are recorded in
`../llama31-b200-comparison-audit-20260726/vibesys_trajectory.csv`,
`vibesys_ab_runs.csv`, and `VIBESYS_LOCAL.md`.

The protocol-matched fresh BF16 board is the comparison authority:
**OMoE 2786.36 vs VibeSys 2394.53 tok/s = 1.1636x (+16.36%)**. Both arms use
the same `c16`, 20-second, 128-output-token workload and report the median of
five retained runs after one discarded warmup. Raw samples and accuracy
results are in
`../llama31-b200-omoe-vs-vibesys-bf16-c16-20260726/SCOREBOARD.{md,json}`.

Using only the BF16 same-session local throughput deltas as a decomposition:

| class | share | wins |
|---|---:|---|
| host / serving structure | 70.0% | G=1 admission, retirement overlap, async SSE |
| GPU decode structure | 30.0% | batched RoPE, context-bucket attention |

Retirement overlap is the dominant single BF16 lever: it collapses the
host-serialized inter-graph gap from 3.726 to 0.306 ms/step and yields +51.3%
in the paired c16 experiment. Async-native SSE is the final BF16 milestone,
adding +12.03% in its own paired experiment.

### Qwen B=1 decode

CUDA-graph decode removes about **94.9% of the full endpoint absolute latency
reduction**. Projection and normalization fusion become useful after capture,
but are second-order compared with eliminating eager per-token execution.
The 13.22 → 2.79 ms runtime/capture repair is shown in gray because the paper's
audited history does not count it as an agent optimization win.

The fresh local VibeSys direct harness reproduces its historical endpoint:
`6.986 ms/token` at depth 4096 (range `6.965–6.990`, historical median
`6.914`). No per-round B=1 VibeSys history exists, so this comparison remains
an endpoint in the results table. The complete Qwen VibeSys exact-c16 ascent
and its rejected FP8 branch are rendered in
`../vibesys-rerun-20260726/fig_vibesys_c16_trajectory.{png,pdf}`.

## Reproduce

```bash
cd $HOME/Agents-Native-Engine
conda run -n sglang python \
  runs/omoe-optimization-trajectory-20260726/plot_trajectory.py
```

Outputs:

- `fig_omoe_optimization_trajectory.png`
- `fig_omoe_optimization_trajectory.pdf`
- `trajectory_points.csv`
- `local_ab.csv`
- `excluded_fp8_points.csv` — provenance-only archive; not plotted or counted
- `figure.tex` — integration-ready LaTeX wrapper and caption

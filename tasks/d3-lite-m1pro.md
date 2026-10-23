---
task_contract_version: 2
change_class: candidate
source_change_paths: "enginetailor/models/d3lite/engine.py,enginetailor/models/d3lite/kernels.py,enginetailor/models/d3lite/native/gdn_fused_prep.metal"
integration_policy: automated
model: "vllm-sr/d3-lite (Qwen3.5-0.8B backbone, BF16, 255-code FP32 readout)"
hardware: "1x Apple M1 Pro GPU, 16 GB"
accelerator_count: 1
workload: "enginetailor/models/d3lite/testdata/workload.json: 48 gate cases in buckets 150/400/1000/2400 tokens; 8 timing cases (2 per bucket); one forward per question, batch 1"
primary_metric: "suite_ms"
metric_direction: lower
benchmark_command: "python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- python -m enginetailor.models.d3lite.bench --model $ENGINETAILOR_MODEL_DIR --out runs/d3lite-bench --baseline {} --candidate promoted --twin --blocks 12 --max-blocks 16 --calls 5"
benchmark_repeats: 12
noise_budget: "A/A twin usable under rank_stats calibration (2026-10-23: -0.04 %, 12/12 valid blocks)"
metric_level: L2
win_bar: "ENABLE: rank_stats.timing_verdict admitted against the dispatch baseline (one-sided exact Wilcoxon p <= 0.05 over >= 12 valid ABBA/BAAB blocks, Hodges-Lehmann gain > 0, no case slower by > 1 % at Bonferroni), A/A twin usable, every call byte-stable vs warmup, and GATE PASS"
headroom_citation: "graft reports/t2-20261023-d3/TASK-gaps.md: gemm 67.8 % at eta 0.93; gdn 6.9 % (eta 0.26), norm 7.3 % (eta 0.07), elementwise 7.0 % (eta 0.17), conv1d 2.9 %; layer-23 last-row pruning ~1/24"
budget_limit: "one worker session, <= 6 h wall, <= 5 candidates"
gate_module: enginetailor.models.d3lite.gate_final
gate_command: "python -m enginetailor.models.d3lite.gate_final"
precision: bf16
---

# TASK: d3-lite on the Apple M1 Pro GPU, 48-case decision suite

## 1. Target (fixed)

- Model: `vllm-sr/d3-lite`, local package `models/d3-lite-9c10703`
  (`MODEL_MANIFEST.json` identity `fda5cfc7…1992`). Text path only: 24 layers
  (18 Gated DeltaNet, 6 non-causal full attention at 3, 7, …, 23), final
  RMSNorm, FP32 readout `[255, 1024]` at the last position. The vision tower is
  not loaded.
- Hardware: Apple M1 Pro (`applegpu_g13s`), 16 GB. Both Metal locks for every
  model process; 8 GiB MLX limit and 1 GiB cache per process.
- Workload: `enginetailor/models/d3lite/testdata/workload.json` (48 cases built
  from the checkpoint README's quickstart and local documents, 12 per bucket).
  It is not the public Jev Decision Index suite.
- Metric: synchronized ms per call from token ids to the FP32 option
  probabilities (tokenization excluded), median of 5 calls per visit, summed
  over the 8 timing cases.
- Out of scope: images and video, batching, serving, quantization, other chips.
  An M4 run is its own lane with its own baseline.

## 1b. Gate

`enginetailor.models.d3lite.gate_final` runs the FP32 oracle, stock and the
candidate over the 48 gate cases, then applies Graft COMPOSITION 8.6 unchanged:

- R1: where stock's decision equals the oracle's, the candidate's must too.
- R2: worst `max|p - p_FP32|` at most 2x stock's (floor 1e-4), mean
  `KL(p_FP32 || p)` at most 2x stock's (floor 1e-7).
- R3: finite, rows sum to 1 within 1e-6, two runs byte-identical.

`--control` reverses the candidate's probabilities and must be rejected.
Measured 2026-10-23: stock `passed (exact)`; the promoted point passes within
budget (worst `|dp|` 2.51e-2 vs stock 2.32e-2).

## 1c. Starting point

`engine.PROMOTED` (Graft `2e54f7f`): F16 projections, whole-forward
`mx.compile`, ApxInf GDN eight-lane recurrence, causal conv and RoPE, and
Graft's `gdn_fused_prep`. Paired bench (contended, load <= 4.6): 3529 -> 2808
ms, +25.8 %, p 2.4e-4. Remaining directions by measured share: a chunked or
parallel-scan GDN recurrence (6.9 %), last-row pruning of layer 23 (~4 %),
attention at head 256 (<= ~2 % expected). GEMMs are at 93 % of the MLX F16
peak; the rule layer has no applicable record left on this chip.

## 2. Ground rules

- `collect.py`, `vendor/`, the gate, bench, smoke and `testdata/` are
  protected; candidates change only `source_change_paths`.
- A new kernel ships as a pinned file in `native/` with its SHA-256 in
  `kernels.SHA256`, and must keep `stock` and the oracle byte-identical.
- Records stay on the host; delete raw outputs after each step.

# Jev optimization task proposal

This is preparation material, not a compiled TASK and not a dispatch entry.
The earlier executable proposal did not contain the policy-1 coverage matrix,
used moving main rather than the dispatch frontier, and lacked a complete
campaign admission binding. Its original bytes remain in PR history.

Before creating a task under tasks/, the owner must obtain a Jev-specific
profile, declare production cases and resource protocols, bind the frozen
original corpus, pin the measurement-design skill, and complete the campaign
intake/direction/frontier bindings. Performance admission must consume the
paired benchmark verdict, a usable A/A twin and the independent numerical gate.
The registered numerical gate alone is insufficient. Validate the resulting
TASK with --strict --require-workload-coverage before dispatch.

The commands below are proposed protocol choices. The output directory must
be unique per run; .task-base is the canonical immutable worker dispatch base.
They do not authorize collection or a campaign launch.

## Proposed task metadata

```yaml
task_contract_version: 2
change_class: candidate
source_change_paths: "enginetailor/models/jev/engine.py,enginetailor/models/jev/kernels.py"
integration_policy: automated
model: "openbmb/MiniCPM-OCR-Jev 56960237 (Qwen3.5-2B vision + hybrid GDN text, BF16, two-class head)"
hardware: "1x Apple M1 Pro GPU, 16 GB"
accelerator_count: 1
workload: "JevOCRBench a26c4b32, 3072-token cap: 72 gate rows (6 per category x language x label), 8 timing rows; one forward per request, batch 1"
primary_metric: "suite_ms"
metric_direction: lower
benchmark_command: "python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- python -m enginetailor.models.jev.bench --model $ENGINETAILOR_MODEL_DIR --workload $ENGINETAILOR_JEV_WORKLOAD --out $ENGINETAILOR_JEV_BENCH_OUT --baseline-ref $(cat .task-base) --twin --blocks 12 --max-blocks 16 --calls 3"
benchmark_repeats: 12
noise_budget: "A/A twin usable under rank_stats calibration on the M1 Pro (see targets/minicpm-ocr-jev-m1pro-bf16-v1/CALIBRATION.md)"
metric_level: L2
win_bar: "ENABLE, a stable paired positive-gain anchor: rank_stats.timing_verdict admitted against the dispatch baseline (one-sided exact Wilcoxon p <= 0.05 over >= 12 valid ABBA/BAAB blocks, Hodges-Lehmann gain > 0, no timing row slower by > 1 % at Bonferroni), A/A twin usable, every visit's probabilities byte-stable, and GATE PASS"
headroom_citation: "d3-lite (Qwen3.5-0.8B) on this chip: ApxInf GDN/conv/RoPE + F16 projections + whole-forward compile +25.8 % HL, p 2.4e-4; Clef (Qwen3.5 VL) language part 1.8-2.0x on image requests while its vision tower became 25-30 % of a request; Jev scores two images per request"
budget_limit: "one worker session, <= 3 h wall, <= 5 candidates"
gate_module: enginetailor.models.jev.gate_final
gate_command: "python -m enginetailor.models.jev.gate_final"
precision: bf16
```


# TASK: MiniCPM-OCR-Jev on the Apple M1 Pro GPU, complete-request scoring latency

## 1. Target (fixed)

- Model: `openbmb/MiniCPM-OCR-Jev` revision `56960237f0569eed11983fccfdc411c97d5db906`,
  local snapshot `$ENGINETAILOR_MODEL_DIR`. Qwen3.5 vision tower (24 layers, width 1024,
  patch 16, merge 2) and Qwen3.5-2B hybrid text backbone (24 layers: 18 Gated DeltaNet, 6
  causal full attention, hidden 2048, head 256), trained two-class `score` head at the
  last non-padding position. Original path: `enginetailor.models.jev.engine` over
  mlx-vlm 0.7.11.
- Hardware: Apple M1 Pro (`applegpu_g13s`), 16 GB. Both Metal locks for every model
  process. One model process at a time; each benchmark visit limits its process-local MLX buffer cache to 1 GiB.
- Workload: `targets/minicpm-ocr-jev-m1pro-bf16-v1/README.md` (JevOCRBench `a26c4b32`,
  72 gate rows, 8 timing rows, 3072-token cap, images outside the repository at
  `$ENGINETAILOR_JEV_WORKLOAD`).
- Metric: complete-request ms (image opening, hashing, preprocessing, token-limit check,
  forward, probabilities, synchronization), median of 3 calls per visit, summed over the
  8 timing rows. Model load is excluded.
- Out of scope: other chips, batching, serving, rendering, quantization and the ANE.

## 1b. Gate

`enginetailor.models.jev.gate_final` collects the candidate twice over the 72 gate rows
and judges it against the frozen FP32 CPU oracle and stock BF16 receipt in
`$ENGINETAILOR_JEV_ANCHORS`: mean KL at most 1.5 x stock, worst per-case probability
error at most 2 x stock, no change to a stock-supported decision, two byte-identical
runs. `--control` swaps every case's class order and must be rejected. Calibration and
known answers: `targets/minicpm-ocr-jev-m1pro-bf16-v1/CALIBRATION.md`.

## 1c. Starting point

Stock is the unchanged mlx-vlm path. On the timing rows it takes 0.57-0.61 s for short
text and formula rows and 4.8-7.3 s for the 2288-2786-token tables (one visit, contended).
Reusable, already measured on this chip:

- `enginetailor/models/d3lite/kernels.py` and `native/`: ApxInf GDN eight-lane
  recurrence, causal depthwise conv, half-split RoPE, `gdn_fused_prep`; with F16
  projection copies and whole-forward `mx.compile` they gave d3-lite +25.8 %. They were
  sized for hidden 1024 and noncausal attention: re-check shapes and causality first.
- `enginetailor/models/clef_flash/` (C14/A04): Metal GDN mixer and full-attention
  projection kernels for the same Qwen3.5 family, reading Q4 weights; Jev is BF16.
- The vision tower has never been optimized in either lane and runs twice per Jev
  request.

Profile one long table and one short text row before choosing a lever, and cite the
measured share in RESULT.md.

## 2. Ground rules

- `contract.py`, `reference.py`, `gate.py`, `gate_final.py`, `bench.py`, `run.py`,
  `smoke.py`, `tests/test_jev.py`, the anchors and the corpus are protected; candidates
  change only `source_change_paths`.
- Keep the prompt, image preprocessing, multimodal positions, pooling and two-class head
  exactly as the original path defines them.
- A new Metal kernel lives as source text in `kernels.py` (compiled with
  `mx.fast.metal_kernel`), and must leave the stock path selectable and byte-identical.
- Records stay on the host. Preserve original receipts, every raw block, failed evidence and complete output pairs. Use a distinct output directory for each candidate and confirmation run.

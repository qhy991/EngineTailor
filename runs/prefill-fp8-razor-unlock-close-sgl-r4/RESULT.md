---
slug: prefill-fp8-razor-unlock-close-sgl-r4
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 10689.0
metric_after: 11315.5
metric_direction: higher
sla_target: 13362.7
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-widen-unblocked-by-triton-actquant=HELD;prefill-fp8-role-layer-mask-razor-recovery=HELD;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;selective-lm-head-fp8-decode=NOT_APPLICABLE;prefill-fp8-onecopy-decode-reuse-drop-bf16=HELD
direction_id: close-sgl-fp8-pp
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: C7 plus mlp_down fp8 on layers 12-23 passes 127/128 and improves paired PP@4k by 5.35-5.86%; Board B remains 0.80x SGLang fp8.
direction_evidence: RESULT.md,runs/prefill-fp8-razor-unlock-close-sgl-r4/board_a_tip_c7.log,runs/prefill-fp8-razor-unlock-close-sgl-r4/board_a_c1_mlp_down_12_23.log,runs/prefill-fp8-razor-unlock-close-sgl-r4/gate_final_mlp_down_12_23.log
direction_reopen_trigger:
summary: A re-bisected upper-half mlp_down fp8 mask widens C7 at gate 127/128 and clears the Board A win bar in both orderings; Board B reaches 0.80x same-day SGLang fp8.
---

# RESULT — Prefill FP8 razor unlock to close Board B (C13r4)

## Outcome

**WIN on the TASK's Board A clause.** Reusing the existing per-role layer-mask
seam, the exact C7 board plus `mlp_down` FP8 on layers **12-23** passes the
faithful gate at **127/128 = 99.2%** and improves PP@4k in both paired
orderings:

- **10689.0 -> 11315.5 prompt tok/s = +5.86%**
- **10719.1 -> 11293.0 prompt tok/s = +5.35%**

The same-day Board B stretch remains open: candidate **11315.5** versus SGLang
FP8 median **14066.0** is **0.80x**, below the required 0.95x. The Board A
clause is disjunctive and cleared in both orderings, so candidate search stopped
after the first mechanism instead of spending the budget on the more expensive
selective-repair and wider-margin candidates.

The board remains opt-in and the BF16 default is unchanged. Exact candidate:

```bash
ANE_QWEN35_PREFILL_GEMM=fp8 \
ANE_FP8_GEMM=rowwise \
ANE_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up,gdn_out,gdn_qkv,mlp_down \
ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23 \
ANE_QWEN35_PREFILL_FP8_MLP_DOWN_LAYERS=12-23
```

Environment: base `b2b1765`, conda `ane`, torch 2.13.0+cu130, RTX 5070
Laptop 8GB WSL2 `sm_120`, model snapshot
`15852e8c16360a2fea060d615a32b45270f8a8fc`, and only the leased
`CUDA_VISIBLE_DEVICES=0`. Every GPU command ran under
`flock /tmp/ane-rtx5070-gpu.lock`.

## Five-step decision protocol

### 1. Memory

Read `recipes/INDEX.md` and all five TASK-declared recipes before measurement.
Their concrete effects on the candidate choice were:

- `prefill-fp8-role-widen-unblocked-by-triton-actquant` = **HELD**. Its
  post-C6 measurement says rowwise FP8 `mlp_down` is about 1.9x BF16 at M=4096;
  this reopened a role that the older torch-quant measurements had rejected.
- `prefill-fp8-role-layer-mask-razor-recovery` = **HELD**. The prescribed
  cheapest-first role-local bisect transferred from `mlp_gate_up` to
  `mlp_down`: the lower half contains the razor-hot contribution, while layers
  12-23 compose at 127/128.
- `fp8-b1-stage1-razor-rejects-faithful-fusion` = **HELD**. The single-prefill
  KV razor remains decisive: `full_o` skip-L15 still failed when composed with
  C7, and exact subset composition—not per-role accuracy—decided acceptance.
- `selective-lm-head-fp8-decode` = **NOT_APPLICABLE**. Its tiny BF16 repair was
  the registered second candidate only if masking could not clear the bar.
  Candidate 1 passed correctness and performance, so no repair code was added.
- `prefill-fp8-onecopy-decode-reuse-drop-bf16` = **HELD**. It predicts that
  residency reduction alone is PP-flat after low-memory prep and that the
  remaining Board B gap is projection/kernel efficiency. This round therefore
  widened a measured hot projection role rather than reopening one-copy.

### 2. Evidence

The TASK headroom citation and C7 recipe identify the still-BF16 `mlp_down`,
`full_o`, and gate-up L15 projections as the remaining recoverable share.
Current-tip evidence confirmed:

- Exact C7 baseline: **GATE PASS 127/128**.
- C7 + `full_o` except L15 (`0-14,16-23`): **125/128 FAIL**.
- C7 + `full_o` layers `3,7,11`: **126/128 PASS**, but PP is flat/regressed
  **10689.0 -> 10513.1 (-1.6%)**.
- C7 + `mlp_down` layers `12-23`: **127/128 PASS** and clears Board A in both
  run orders.

This names the bottleneck attacked: the upper-half `mlp_down` projection work
was recoverable with the existing fast rowwise FP8 path, while the `full_o`
subset was too small to produce an end-to-end gain.

### 3. Hypothesis

The falsifiable candidate-1 hypothesis was: *the previously localized
`mlp_down` razor lies in layers 0-11, so adding FP8 only for layers 12-23 to the
exact C7 board will preserve at least 98% teacher-forced agreement and recover
at least 5% PP@4k, without a decode regression.*

Expected signal: gate at least 126/128 and paired PP ratio at least 1.05.
Risk: non-monotonic role composition could consume C7's one-token margin even
when the isolated mask passes.

### 4. Try

No new kernel was warranted. Candidate 1 reused the already merged rowwise
`torch._scaled_mm` + Triton activation-quant path and the generic
`ANE_QWEN35_PREFILL_FP8_<ROLE>_LAYERS` seam.

Gate re-bisect:

| exact composition | top-1 | verdict |
|---|---:|---|
| C7 tip | 127/128 | PASS |
| C7 + `full_o` except L15 | 125/128 | FAIL |
| C7 + `full_o` at 3,7,11 | 126/128 | PASS, PP-flat reject |
| C7 + `mlp_down` at 12-23 | 127/128 | PASS, PP WIN |

Both attempted masks remain runnable through the existing env seam. A
`VERDICT` block in `omoe/model_qwen35.py` records the accepted `mlp_down` mask
and the rejected-but-kept `full_o` mask. The transferable result was appended
to the existing layer-mask recipe rather than creating a duplicate recipe.

### 5. Judge

The `mlp_down` upper-half mask is a **WIN** because it clears the configured
Board A bar in both pair orderings with faithful gate and control green. It is
not a Board B close: SGLang remains about 24% faster. The BF16 default path and
runtime semantics are unchanged; this is a measured opt-in board assembled
through the existing role/mask substrate.

## Board A — exact same-session paired metric

Contract benchmark:

```bash
python -m omoe.bench_ollama_std \
  --engine omoe --omoe-engine graph --depths 4096 \
  --n-gen 64 --repeats 3 --warmup 1
```

| order | board | raw PP@4k prompt tok/s | median | gen tok/s |
|---|---|---|---:|---:|
| forward 1 | C7 | 9733.3 / 10689.0 / 10980.8 | **10689.0** | 80.4 |
| forward 2 | C7 + `mlp_down` 12-23 | 10246.4 / 11315.5 / 11614.8 | **11315.5** | 81.8 |
| reverse 1 | C7 + `mlp_down` 12-23 | 10181.0 / 11293.0 / 11932.9 | **11293.0** | 83.0 |
| reverse 2 | C7 | 9567.6 / 10719.1 / 10937.3 | **10719.1** | 83.2 |

Ratios are **+5.86%** and **+5.35%**. Decode changes are +1.7% and -0.2%;
there is no regression beyond the 3% guardrail.

The passing `full_o` subset was correctly rejected on performance:
9702.2 / 10513.1 / 10575.9, median **10513.1**, or **-1.6%** versus the
paired C7 median.

## Board B — same-day unloaded SGLang FP8

SGLang 0.5.15 in `ane-anchors`, torch 2.11.0+cu130:

```bash
python measure_sglang.py \
  --model "$ANE_MODEL_DIR" --batch 1 \
  --input-len 4096 --output-len 64 \
  --dtype bfloat16 --quantization fp8 \
  --mem-fraction-static 0.5
```

Independent process PP samples after omoe unload:

- 15160.92 prompt tok/s
- 13502.34 prompt tok/s
- 14066.01 prompt tok/s

Median = **14066.01**. The 0.95 threshold is **13362.71**; candidate
**11315.51 / 14066.01 = 0.804x**, so Board B is **not met**. No VRAM-thrash
sample was observed; SGLang reported its expected 3.16GB FP8 model residency.

## Acceptance authority

- Pre-edit and post-edit `python -m omoe.smoke`: **SMOKE PASS**.
- Final faithful candidate gate: **127/128 = 99.2% PASS**, Paris PASS, graph
  decode 12.15 ms/tok median-of-5.
- Final negative control: broken kernel **110/128 = 85.9% REJECTED**,
  `CONTROL PASS`.
- Task contract strict validation: **PASS (v2)**.

Raw evidence is uncommitted under
`runs/prefill-fp8-razor-unlock-close-sgl-r4/`. `RESULT.md` and `runs/**` are
left uncommitted for supervisor archival.

## Delivery

Worker-owned commit contains only:

- the runnable variant verdict in `omoe/model_qwen35.py`;
- the reverified transfer evidence in
  `recipes/prefill-fp8-role-layer-mask-razor-recovery.md`;
- the matching `recipes/INDEX.md` update.

No oracle, gate, harness, benchmark, fixture, `forward`, `_full_attn`, or `_gdn`
semantics changed.

TASK-DONE prefill-fp8-razor-unlock-close-sgl-r4

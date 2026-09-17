---
slug: prefill-fp8-preset-consumer-r2
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 10779.6
metric_after: 11308.1
metric_direction: higher
sla_target:
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-layer-mask-razor-recovery=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=HELD;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;prefill-fp8-onecopy-decode-reuse-drop-bf16=HELD
direction_id: close-sgl-fp8-pp-preset-consumer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact r1 source recovery selects C13 and gates 127/128, but its reverse-order fresh pair improves PP@4k over explicit C7 by only 4.9028%, below the strict 5% task bar.
direction_evidence: RESULT.md,runs/prefill-fp8-preset-consumer-r2/evidence/board_a_forward_1_c7.log,runs/prefill-fp8-preset-consumer-r2/evidence/board_a_forward_2_preset.log,runs/prefill-fp8-preset-consumer-r2/evidence/board_a_reverse_1_preset.log,runs/prefill-fp8-preset-consumer-r2/evidence/board_a_reverse_2_c7.log,runs/prefill-fp8-preset-consumer-r2/evidence/gate_faithful.log
direction_reopen_trigger:
summary: Exact C13 preset recovery passes every correctness and decode guard, but one required fresh paired ordering measures +4.9028% and therefore misses the strict integration win bar.
---

# RESULT — exact C14 integration recovery

## Outcome

**STOP.** The worker-owned commit `ec7d223` recovers the archived r1 selector
change exactly. With only:

```bash
ANE_QWEN35_PREFILL_GEMM=fp8 \
ANE_FP8_GEMM=rowwise
```

the explicit-FP8 board selects C13:

```text
roles = mlp_gate_up,gdn_out,gdn_qkv,mlp_down
mlp_gate_up layers = 0-14,16-23
mlp_down layers = 12-23
```

The configured gate passes at **127/128 = 99.2%**, but the fresh paired
performance contract does not clear the 5% bar in both orderings:

- forward: 10721.3 -> 11855.6 prompt tok/s = **+10.5799%**
- reverse: 10779.6 -> 11308.1 prompt tok/s = **+4.9028%**

The two-order pooled medians are 10750.5 -> 11581.9 prompt tok/s (+7.7336%),
but the TASK explicitly says a genuine paired result below 5% is `STOP`.
The reverse result is therefore recorded as the headline before/after pair;
it is not rounded or replaced by the pooled context. `sla_target` is blank as
required because Board B is not this recovery's SLA.

Environment: conda `ane`, torch 2.13.0+cu130, RTX 5070 Laptop 8GB WSL2
`sm_120`, model snapshot `15852e8c16360a2fea060d615a32b45270f8a8fc`,
and only leased `CUDA_VISIBLE_DEVICES=0`. GPU commands used
`flock /tmp/ane-rtx5070-gpu.lock`.

## Five-step decision protocol

### 1. Memory

`recipes/INDEX.md`, the relevant `EXPERIENCE.md` entries, archived r1
`RESULT.md` and `diff.patch`, and all four task-declared recipes were read
before editing:

- `prefill-fp8-role-layer-mask-razor-recovery` = **HELD**. C13 retains the
  verified role-local gate-up mask that skips razor-hot layer 15.
- `prefill-fp8-role-widen-unblocked-by-triton-actquant` = **HELD**. The
  existing Triton activation quantizer plus rowwise `_scaled_mm` remains the
  measured basis for widening C7 with upper-half `mlp_down`.
- `fp8-b1-stage1-razor-rejects-faithful-fusion` = **HELD**. The exact
  composition was gated rather than inferring correctness from component
  behavior, and the forbidden residual search was not reopened.
- `prefill-fp8-onecopy-decode-reuse-drop-bf16` = **HELD**. Its evidence says
  residency work is PP-flat after low-memory preparation, so this exact
  integration recovery did not reopen residency or decode implementation work.

### 2. Evidence

The task-pinned archived evidence measured still-BF16 projection GEMMs at
**38.8% of FP8-board GPU busy** before role widening. C7 measured the
M=4096, K=6144, N=2048 `mlp_down` rowwise-FP8 path at **1.93-1.99x BF16**,
and archived C13 independently measured +5.35%/+5.86% over C7 at 127/128.
Archived r1 then independently passed source verification and measured
+5.26%/+5.54%; its only integration failure was the incorrect optional Board B
`sla_target`. That evidence justified copying the one existing source
candidate instead of profiling or searching for a new mechanism.

### 3. Hypothesis

If the exact archived selector makes a no-override explicit
`ANE_QWEN35_PREFILL_GEMM=fp8` request select C13, then it will gate at least
98% and reproduce at least +5% PP@4k over explicit C7 in both fresh paired
orderings, without changing global BF16, `auto`, explicit role/mask overrides,
or the documented legacy rollback.

### 4. Try

Only `omoe/model_qwen35.py` changed, and its committed diff is byte-for-byte
identical to archived r1. Deterministic selector checks cover:

- no-env global BF16 = legacy BF16 policy;
- `auto` = legacy single-role policy;
- no-override explicit FP8 = exact C13 roles and masks;
- explicit C7 role/mask variables remain authoritative;
- a global layer-mask override remains authoritative;
- `ANE_QWEN35_PREFILL_FP8_PRESET=legacy` restores the historical policy.

The existing `_prefill_fp8_preset` `VERDICT` docstring remains the runnable
variant record: archived C13 is KEPT, while the three r1 residual masks remain
REJECTED at 125/128. No residual search, new kernel, dependency change, oracle
change, or scope expansion was attempted.

### 5. Judge

Correctness and guardrails support the candidate, but acceptance is conjunctive.
The faithful gate, negative control, BF16 default, selector checks, decode
guardrail, smoke, and strict oracle guard all pass. The reverse-order paired
performance result is nevertheless **4.9028%**, below the exact 5% bar, so the
task-mandated judgment is **STOP / MEASURED_STOP**. This session discovered no
new transferable mechanism beyond the four existing recipes, so it adds no
duplicate recipe.

## Fresh paired Board A

Exact contract benchmark:

```bash
flock /tmp/ane-rtx5070-gpu.lock env \
  ANE_QWEN35_PREFILL_GEMM=fp8 ANE_FP8_GEMM=rowwise \
  python -m omoe.bench_ollama_std \
  --engine omoe --omoe-engine graph --depths 4096 \
  --n-gen 64 --repeats 3 --warmup 1
```

Explicit C7 additionally sets
`ANE_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up,gdn_out,gdn_qkv` and
`ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23`.

| order | board | raw PP@4k prompt tok/s | median | gen tok/s |
|---|---|---|---:|---:|
| forward 1 | explicit C7 | 9877.1 / 10721.3 / 10915.2 | **10721.3** | 82.7 |
| forward 2 | no-override preset | 10091.4 / 11855.6 / 11899.8 | **11855.6** | 84.3 |
| reverse 1 | no-override preset | 10391.1 / 11308.1 / 11870.1 | **11308.1** | 82.2 |
| reverse 2 | explicit C7 | 10080.3 / 10779.6 / 11011.2 | **10779.6** | 81.7 |

Gen changes are +1.93% and +0.61% for the preset, so neither ordering exceeds
the 3% regression guardrail.

## Verification and delivery

- Pre-edit, post-edit, and final smoke: **SMOKE PASS**.
- Task contract strict validation: **PASS (v2)**.
- Committed strict oracle guard with warnings as errors: **PASS**.
- Faithful configured gate: **127/128 = 99.2% PASS**, Paris PASS, graph decode
  11.81 ms/tok median-of-5 (84.7 tok/s).
- Negative control: broken kernel **110/128 = 85.9% REJECTED**,
  `CONTROL PASS`.
- BF16-default gate: **127/128 = 99.2% PASS**, Paris PASS, graph decode
  12.04 ms/tok median-of-5 (83.1 tok/s).
- Selector check: **PASS** for all six required policy/override cases.
- Worker-owned commit: `ec7d223`; final source diff is only
  `omoe/model_qwen35.py`.
- `RESULT.md` and all `runs/**` evidence remain uncommitted for supervisor
  archival.

TASK-DONE prefill-fp8-preset-consumer-r2

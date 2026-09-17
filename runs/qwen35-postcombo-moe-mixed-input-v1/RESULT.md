---
slug: qwen35-postcombo-moe-mixed-input-v1
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: higher
sla_target: 1.03
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD;register-budget-requires-occupancy-limiter-match=NOT_APPLICABLE;walloss-b200-m32-gemm-portfolio=HELD
direction_id: postcombo-moe-mixed-input-down-bmm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Installed FlashInfer 0.6.14 and DeepGEMM 0.1.4.post1 expose FP8-pair or BF16-pair B200 expert paths but no BF16-activation checkpoint-block-FP8 down-BMM ABI; the archived Bfloat16_E4m3E4m3 label denotes BF16 output, so TASK step 2 stops before model load.
direction_evidence: RESULT.md,runs/qwen35-postcombo-moe-mixed-input-v1/static-api-audit.json,runs/qwen35-postcombo-moe-mixed-input-v1/static-api-audit.md,runs/qwen35-postcombo-moe-mixed-input-v1/vendor-env.md
direction_reopen_trigger:
summary: Exact source and ABI inspection found no installed B200 BF16-input checkpoint-block-FP8 down-BMM seam; accepted A remains unchanged and no model load was performed.
---

# Result: source-backed STOP before model load

## Outcome and distilled vertical slice

The requested outcome was to test whether a mature installed mixed-input expert
down BMM could consume the BF16 SwiGLU result directly, preserve the native
E4M3 checkpoint weights/scales and BF16 output contract, and remove the accepted
path's internal activation quantization seam. The smallest lawful slice was:

1. prove one exact callable/source ABI on B200;
2. only then recover real B16/B32 routed operands and measure it;
3. only after a >=3% complete-path projection, integrate a reversible selector;
4. only after paired e2e admission, run the unchanged full FP8 gate.

The first boundary failed. No later stage can establish a result for a primitive
that is absent, and TASK step 2 explicitly requires a source-backed STOP without
a model load in this case.

Non-goals were honored: no oracle, judge, benchmark, profile tool, dependency,
site-package, completed norm direction, or model semantics were changed. There
is no alternative writable authority: accepted dispatch-base A remains the
only runtime path and rollback/default.

## Five-step decision protocol

### 1. Memory

The five declared recipes, the additional `blockscaled-fp8-scope-by-M` memory,
the campaign objective/plan/directive, and all exact prior artifacts were read.
All prerequisite SHA256 values match TASK.md. HEAD and `.task-base` were both
`77c88f4e7002eb660d2b03e59eedb345eb156a72`, tree
`d252d8a5c8c4dae5fd73406cdb634954d26051cd`. The archived norm candidate is not
an ancestor and its source is absent.

### 2. Evidence

The initial smoke and required vendor probe passed under literal leased
`CUDA_VISIBLE_DEVICES=2`. The pinned stack is PyTorch 2.11.0+cu130,
FlashInfer 0.6.14, DeepGEMM 0.1.4.post1, Triton 3.6.0, and sgl-kernel 0.4.4.

The accepted B16 capture attributes 3.072985 ms/step to expert GEMM1,
0.429320 ms/step to the DeepSeek activation/quantization kernel,
1.735553 ms/step to expert GEMM2/down, and 0.428508 ms/step to finalize, each at
6,144 role launches over 128 steps where applicable. These are overlapping
profiler self-time buckets, not additive wall savings. The external activation
quantizer's 0.536777 ms/step covers 348 calls/forward and cannot all be assigned
to the down role.

The apparent mixed-input evidence was a naming error. Installed launcher source
requires E4M3 hidden states and E4M3 expert weights; it allocates the post-SwiGLU
activation as E4M3 plus FP32 scale and only the down output as BF16. Therefore
`bmm_Bfloat16_E4m3E4m3_Fp32...` is E4M3 x E4M3 -> BF16, not
BF16 x E4M3 -> BF16.

The complete source/symbol table, exact line references, prerequisite hashes,
and audited file hashes are in:

- `runs/qwen35-postcombo-moe-mixed-input-v1/static-api-audit.md`
- `runs/qwen35-postcombo-moe-mixed-input-v1/static-api-audit.json`
- `runs/qwen35-postcombo-moe-mixed-input-v1/vendor-env.md`

### 3. Hypothesis

If an installed B200 grouped/dynamic-M primitive accepted BF16 packed
post-SwiGLU A, checkpoint E4M3 B with existing 128x128 FP32 scales, and produced
fresh BF16 D with explicit stable graph-safe workspace, then the real routed
B16/B32 operand screen could determine whether removing activation
materialization/quantization cleared the 3% e2e bar.

Falsifier: no exact callable or runnable internal source seam with that contract.

### 4. Try

The bounded try was the required read-only installed API/source/ELF-symbol
audit. It found:

| candidate | result |
|---|---|
| FlashInfer TRTLLM-gen block-FP8 MoE | B200-capable, but E4M3 activation and E4M3 weight only. |
| FlashInfer BF16 MoE | BF16 activation and BF16 weights; incompatible with checkpoint bytes/scales. |
| FlashInfer dense BF16/FP8 block-scale GEMM | Exact scalar dtype/scale idea, but hard-gated to SM90/90a, dense-only, and no caller-owned grouped workspace seam. |
| installed CUTLASS SM100 block-scaled MoE generation | F4/F6/F8 operand pairs; BF16 only as D. The legacy BF16/E4M3 template has no runnable SM100 implementation. |
| DeepGEMM grouped low-bit/BF16 APIs and `_C.so` exports | Scaled low-bit A+B or unscaled BF16 A+B; no mixed registration. |
| cached `Bfloat16_E4m3E4m3` cubin | C/D=BF16, A/B=E4M3; a profiler artifact, not a mixed callable. |

No source candidate was written. No model load, production operand capture,
CUDA operator benchmark, custom Triton path, SASS inspection, or roofline was
performed after the falsifier.

### 5. Judge

`TESTED_STOP / MEASURED_STOP`. The exact ABI contract fails before performance
or correctness can be measured. Projection, paired benchmark, and full gate are
`n/a` by the TASK's pre-model-load stop rule; they are not claimed as passes.
Accepted A and its default remain byte-for-byte unchanged. There is no retained
variant and thus no `Op.variants` `VERDICT` docstring to curate.

Reopen only if an admitted installed stack gains an sm_100 grouped dynamic-M
BF16-A/E4M3-B primitive with the native 128x128 FP32 checkpoint scales, fresh
BF16 output, caller-owned stable workspace, and graph support. Its existence
would reopen measurement, not establish a win.

## Recipe outcomes

- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: no executable
  candidate existed, so inventing bytes/time or a cold-L2 roofline would not be
  evidence.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: exact dispatch identity,
  prior hashes, current package versions, and current installed source were
  revalidated; the stale role label was not treated as an API fact.
- `native-fragment-reachability-gates-fuse=HELD`: source and exact dtype/cubin
  selection proved the desired native path unreachable before flags or
  integration were added.
- `register-budget-requires-occupancy-limiter-match=NOT_APPLICABLE`: there was no
  custom kernel, executed SASS, or register-limited occupancy claim.
- `walloss-b200-m32-gemm-portfolio=HELD`: vendor TCGen/CUTLASS/DeepGEMM paths were
  audited before considering Triton; the task's ABI falsifier stopped a custom
  path.

Additional `blockscaled-fp8-scope-by-M` assessment: dynamic expert M remains a
real admission variable, and the archives lack exact B16/B32 per-expert M rows.
The task deliberately orders ABI proof before the bounded model load needed to
recover them. Because the ABI failed first, M sensitivity cannot rescue or rank
this nonexistent candidate and was not fabricated from uniform routing.

## Delivery state

- runtime/source diff versus dispatch base: none
- rejected runtime source retained: none
- default/rollback: exact accepted A
- model load: not performed
- configured paired benchmark: not performed (`n/a` after static falsifier)
- configured FP8 gate: not performed (`n/a` after static falsifier)
- large external trace produced: none

TASK-DONE qwen35-postcombo-moe-mixed-input-v1

# OBJECTIVE — guard-clean redelivery of Qwen3.5 activation quantization

## Owner authorization

The owner authorized modifying the rejected activation-quant delivery after its
measured kernel cleared the performance and correctness bars but failed the
independent AST oracle guard. This is a surgical redelivery campaign, not a new
optimization search. It must reuse the archived four-group `rcp.rn.f32`
mechanism and remove the delivery-form violation before spending a full model
load.

Managers and workers use Codex `gpt-5.6-sol`, reasoning effort `high`, Fast
disabled, with observable `/goal` state. Work occurs only in lifecycle-managed
campaign/task worktrees. Independently verified source may enter the campaign
integration lane; nothing is promoted to `main` without final qualification.

## Fixed target and acceptance

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B-FP8`, revision `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Runtime | native OMoE text backbone |
| Hardware | exactly one NVIDIA B200 `sm_100`, physical GPU2 for the protected gate |
| Forbidden | GPU3; no package installation or stock site-package mutation |
| Workload | post-32768 decode state, B16/B32, 128 sync-free graph steps, five repeats |
| Baseline | frozen `762.3336563817749 tok/s` |
| Prior candidate | paired `762.837207 -> 929.432545 tok/s` (`+21.8389%`), configured benchmark `929.792216 tok/s`, exact FP8 gate PASS |
| Win bar | guard PASS, exact FP8 gate PASS, aggregate `>=785.203666 tok/s`, neither B16 nor B32 regresses over 2% |

Acceptance commands:

```bash
python -m omoe.smoke
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8
python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

## The single bounded direction

Re-deliver the archived exact four-group SM100 activation quantizer while
keeping the ambient AST of `omoe/backends/qwen35_moe.py` unchanged:

- no new/removed/renamed top-level function, import, assignment, or constant in
  `qwen35_moe.py`;
- no class data or `__init__` change;
- only the body/docstring of the existing `quantize_activation` function may
  change;
- local imports are allowed inside that function;
- the original PyTorch fallback remains inline in the same function;
- all new symbols, environment rollback policy, Triton kernel, and SM100/shape
  gates live in `omoe/backends/qwen35_quant.py`;
- tests define their own reference helper and must not require a new helper
  binding in `qwen35_moe.py`.

Before any full model load, compare the base/candidate AST using the same
`orchestrate.guard` ambient and frozen-function logic. After committing the
candidate, run the real guard with warnings as errors. Any guard warning or
violation is a delivery failure and must be repaired before GPU acceptance.

Reuse the archived binary/kernel evidence, but rerun focused exactness, captured
op A/B, same-model-load paired E2E, exact gate, and the configured benchmark on
the guard-clean commit. TokenSpeed PR #189 remains the scale-layout risk anchor;
SGLang #17449 and vLLM #18778 remain supporting SM100 FP8 implementation/tuning
evidence. Do not pivot into attention, MoE tactic selection, or a new kernel.

## Completion

The campaign is complete only after the guard-clean worker has a terminal
independent verification result. A verified WIN may merge into the campaign
lane and must then receive an exact-tip read-only qualification before any
promotion. A second guard rejection is terminal and must preserve the diff and
diagnosis without promotion.

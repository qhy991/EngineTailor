# RESULT - qwen35-2b-rtx5070-decode-next-survey

## Summary

Post-megakernel tip survey (orchestrator completed after Codex
`INSUFFICIENT_BALANCE`). **gemm/fp8 still 86.8%** of GPU-busy @4k. bf16
GEMV/megakernel arms stay STOP. Ranked next levers:

1. **DISPATCH** `decode-body-bytes` — only path that cuts weight bytes/token.
2. **DISPATCH** `sglang-decode-diff` when SGLang env is available (Board B hole
   on this box: no `sglang` in `ane`; cite prior fair board ~4–6% behind).
3. **STOP** reopening Triton/FlashInfer bf16 GEMV / layer megakernels
   (`decode-m1-gemv-vs-e2e-hbm`).
4. **WAIT** B200 SGL rope_store transplant to Qwen3.5 decode — prefill/batched
   win on dense Qwen3; hybrid GDN + sm_120 needs explicit applicability proof
   after Board-B kernel names exist.

No engine code changed.

## Tip numbers (this session)

| check | result |
|---|---|
| smoke | PASS |
| `gate_qwen35 128` | PASS 127/128, graph decode 12.55 ms/tok (79.7 tok/s short) |
| omoe gen@4k | **70.8** gen t/s (noisy vs recent clean ~83; treat as floor, not regression claim) |
| omoe gen@8k | **71.3** gen t/s |
| profile @4k leaf busy | gemm/fp8 **86.8%**, elementwise 7.1%, attn 2.1%, gdn 2.0%, repair 1.1% |

Top leaves: bf16 `gemvx` 9.51 ms; fp8 lm_head Cutlass 1.85 ms.

## Board B

**Hole this session:** `import sglang` fails in conda `ane`. Last precision-matched
record remains fair-decode (~omoe 85–87 vs SGLang fp8 **89.4/89.2**, ~4–6%
behind). Sibling `sglang-decode-diff` must use `ane-anchors` / documented SGLang
install or STOP with setup ledger.

## B200 transfer read

| B200 lever | holds on Qwen3.5-2B / 5070 decode? |
|---|---|
| SGL rope_store / qknorm prelude (prefill) | Unknown for hybrid GDN decode; WAIT until kernel-diff names a matching hole |
| fp8 SwiGLU+quant epilogue | Prefill/batched story; decode body already has compose fp8 opt-in — fold into body-bytes, do not reopen blind |
| bf16 nongemm megakernel | ANTI under graph when GEMM dominates (already held) |
| fp8 GEMM backend swap | STOP (B200 + 5070 library maps) |

## Ranked plan

| rank | lever | decision |
|---:|---|---|
| 1 | Selective body weight bitwidth + gate-safe masks/repair | **DISPATCH** `decode-body-bytes` |
| 2 | Board-B SGLang kernel attribution | **DISPATCH** `sglang-decode-diff` (needs SGLang env) |
| 3 | Prefill-only B200 rope_store port to Qwen3.5 | WAIT / secondary (PP board, not Board-B decode) |
| 4 | Custom/library bf16 GEMV remaps | **STOP** |

## Files

Measurement only; logs under `/tmp/next-survey-*.log`.

TASK-DONE qwen35-2b-rtx5070-decode-next-survey

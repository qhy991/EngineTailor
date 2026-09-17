# RESULT: qwen3-4b-b200-fp8-widen-linears

## Verdict

PARTIAL WIN / STOP. I widened the fp8 prefill Linear coverage from q/o/gate_up/down to q/k/v/o/gate_up/down plus last-token lm_head, all behind fp8 prefill mode and independently switchable with `ANE_PREFILL_FP8_KV=0` and `ANE_PREFILL_FP8_LM_HEAD=0`.

The change is accepted for correctness: `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` prints GATE PASS, and the default bf16 path also prints GATE PASS. It improves every requested omoe guardrail cell versus the prior q-only fp8 baseline, but it does not reach the primary target of B16x512 <= 41.0 ms and remains behind same-day SGLang fp8 on the primary cells.

## What changed

- Reused `omoe/backends/fp8_gemm.py` and the existing per-token activation quant path.
- Quantized k_proj and v_proj weights once in `Qwen3.__init__` and reused q's `xq/xs` for q/k/v in `forward_prefill` and `forward_prefill_batched`.
- Quantized `lm_head.weight` once and use fp8 only for the last-token lm_head matmul on optimized prefill paths.
- Kept the old variants live: `ANE_PREFILL_FP8_KV=0` restores q-only k/v-bf16, and `ANE_PREFILL_FP8_LM_HEAD=0` disables the lm_head candidate.
- Extended `measure_sglang.py` with `--quantization fp8` so same-day SGLang fp8 anchors are reproducible.

No reference oracle semantics were edited (`forward`, `_attn`, harness/oracle paths untouched).

## Recipes and reuse

- `projection-weight-fusion`: consulted. It held as a caution, not an implementation lever: at prefill-M the split q/k/v path is still preferable because q_norm/k_norm need contiguous inputs; this task reused that split path and widened dtype coverage instead of re-fusing projections.
- KernelWiki query for Blackwell fp8 GEMM returned SM100/CUTLASS fp8 GEMM references (`pr-vllm-27284`, `pr-vllm-20447`, `pr-vllm-14383`, `pr-vllm-19757`, `pr-cutlass-2946`). No new custom kernel was justified; the local path already uses torch/CUTLASS-backed scaled-mm through the repo fp8 backend.

No new recipe was added: the lesson is target-specific coverage accounting rather than a new transferable mechanism beyond the existing fp8 and projection-fusion recipes.

## Validation

Commands used the requested environment and GPU lock.

| Check | Result |
|---|---|
| initial `python -m omoe.smoke` | PASS |
| after edits `python -m omoe.smoke` | PASS |
| final `python -m omoe.smoke` after report/docs | PASS |
| `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` | GATE PASS, top-1 127/128 = 99.2%, graph decode 2.73 ms/tok median of 5 |
| default `python -m omoe.gate 128` | GATE PASS, top-1 127/128 = 99.2%, graph decode 2.73 ms/tok median of 5 |
| `scripts/bench_progress.sh --omoe-only --note qwen3-4b-b200-fp8-widen-linears` | DONE, appended `docs/progress.jsonl`, rendered `docs/PROGRESS.md` |

The progress ledger run recorded: sdpa 3.92 ms/tok PASS, fi_norm 2.74 ms/tok PASS, fi_both 2.90 ms/tok PASS.

## Scoreboard

Median-of-5 unless noted. omoe baseline is the previous fp8 q-only variant (`ANE_PREFILL_FP8_KV=0`, no fp8 lm_head). Final is k/v + lm_head enabled.

| Cell | omoe q-only fp8 before | omoe final fp8 after | Delta | SGLang fp8 same-day | Status |
|---|---:|---:|---:|---:|---|
| B16 T128 | 11.924 ms | 11.672 ms | -2.1% | 12.818 ms | guardrail pass, omoe ahead |
| B16 T512 | 44.324 ms | 43.138 ms | -2.7% | 39.425 ms | improved, misses <=41.0 ms |
| B64 T128 | 45.495 ms | 44.342 ms | -2.5% | 40.557 ms | improved, still behind SGLang |
| B1 T4096 | 25.352 ms | 24.949 ms | -1.6% | 24.259 ms | guardrail pass |
| B1 T8192 | 57.477 ms | 56.305 ms | -2.0% | 52.895 ms | guardrail pass |

Additional A/B:

| Variant | B16 T512 | B64 T128 | B1 T4096 | B1 T8192 | Verdict |
|---|---:|---:|---:|---:|---|
| q-only fp8 baseline | 44.324 ms | 45.495 ms | 25.352 ms | 57.477 ms | previous baseline |
| k/v fp8, lm_head bf16 | 43.335 ms | 44.382 ms | 25.053 ms | 55.679 ms | kept; clear small win |
| k/v fp8 + lm_head fp8 | 43.138 ms | 44.342 ms | 24.949 ms | 56.305 ms | kept; best primary, B1 8192 worse than k/v-only but still within guardrail |

## Profile and stop reason

Final B16 T512 profile (`scratch/fp8-widen/profile_final_b16_t512.log`): total GPU self-time 43.368 ms/prefill, with GEMM 30.882 ms (71.2%), attention 6.755 ms (15.6%), other 4.025 ms (9.3%), copy/elementwise 1.705 ms (3.9%). Top residual kernels are fp8 CUTLASS GEMMs, FlashInfer SwiGLU, per-token fp8 quant, rotary/norm, and cuDNN SDPA.

After q/k/v/o/MLP/lm_head coverage, there is no remaining large bf16 Linear on the optimized prefill path. The primary gap to SGLang fp8 is now ~3.7 ms at B16 T512, while the measured profile is dominated by already-fp8 GEMMs, activation quantization, attention, norm/rope, and SwiGLU. I stopped rather than adding a speculative non-Linear rewrite, which is outside this task's scope.

## Artifacts

- omoe A/B logs: `scratch/fp8-widen/omoe_*.log`
- SGLang fp8 anchors: `scratch/fp8-widen/sglang/*.log`
- final gates: `scratch/fp8-widen/final/gate_fp8.log`, `scratch/fp8-widen/final/gate_bf16.log`
- progress ledger log: `scratch/fp8-widen/final/bench_progress_omoe_only.log`
- profile: `scratch/fp8-widen/profile_final_b16_t512.log`

## Cost

Wall: about 12.5 hours from `.task-started` to final report, including long same-day SGLang fp8 anchor loops. Candidates: 2 main candidates (k/v fp8, lm_head fp8) plus the preserved q-only baseline. Gate runs: fp8 acceptance gates 2 successful plus one failed during development before the contiguous lm_head slice fix; default bf16 gate 1 successful; `bench_progress --omoe-only` ran 3 additional PASS gate configs.

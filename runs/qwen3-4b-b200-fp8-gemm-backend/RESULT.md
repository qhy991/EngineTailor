# RESULT: qwen3-4b-b200-fp8-gemm-backend

## Verdict

STOP / NO WIN. I probed installed fp8 GEMM backends for the Qwen3-4B B200
batched-prefill hot shapes. No alternate backend satisfied the task acceptance
criteria.

The default fp8 path remains `torch._scaled_mm`: it is the only path here with
`ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` printing **GATE PASS**. I kept the
only numerically close drop-in backend as a runnable rejected variant behind
`ANE_FP8_GEMM_BACKEND=sgl`, but it is not accepted: it missed the primary
B16x512 latency cell and its gate failed at 125/128 top-1.

## What Changed

- Added `ANE_FP8_GEMM_BACKEND=torch|sgl` for the fp8 prefill GEMM implementation.
- Default stays `torch`, so the accepted engine path is unchanged.
- `sgl` calls `sgl_kernel.fp8_scaled_mm` from `omoe.backends.fp8_gemm.mm_prequant`.
- Added a task-local hot-shape filter at `scratch/bench_fp8_gemm_backends.py`.

No oracle or judge semantics were edited (`Qwen3.forward`, `_attn`, gate/harness
paths untouched).

## Recipes And Reuse

- `projection-weight-fusion`: consulted. It held as a caution: at prefill-M, the
  existing split q/k/v layout is still preferable because q_norm/k_norm need
  contiguous inputs; this task only tested GEMM backend substitution.
- `selective-lm-head-fp8-decode`: consulted. It held as a numerics warning:
  rowwise fp8 variants can pass microbench filters and still fail the teacher-
  forced gate.
- KernelWiki query: `Blackwell fp8 GEMM scaled_mm DeepGEMM rowwise per channel`
  returned DeepGEMM/CUTLASS/vLLM SM100 references (`kernel-deepgemm`,
  `pr-vllm-27284`, `pr-vllm-19566`, `pr-vllm-15587`, `pr-vllm-20087`,
  `pr-sglang-16622`). I reused installed libraries rather than writing a custom
  CUDA kernel, per task scope.

No new recipe was added: the result is a target-specific backend reject, not a
new transferable mechanism beyond the existing fp8/projection recipes.

## Backend Inventory

Environment: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, GPU `NVIDIA B200`, torch `2.11.0+cu130`.

| Backend | Import | Relevant API |
|---|---|---|
| `sgl_kernel` 0.4.4 | OK | `fp8_scaled_mm`, `fp8_blockwise_scaled_mm`, `bmm_fp8`, fused fp8 act quant |
| FlashInfer 0.6.12 | OK | `bmm_fp8`, `mm_fp8`, `gemm_fp8_nt_groupwise`, `grouped_mm_fp8` |
| DeepGEMM 0.1.4 | OK | `fp8_gemm_nt`, `per_token_cast_to_fp8`, `per_block_cast_to_fp8` |
| CUTLASS Python 4.5.2 | OK | installed, but no direct row/channel scaled-mm wrapper found |

## Hot-Shape Microbench

Exploratory filter only. Shapes are the four task hot GEMMs at N=B*T=8192 for
B16x512, using layer-0 real Qwen3-4B weights. Baseline is current
`torch._scaled_mm` with rowwise activation scale and per-output-channel weight
scale.

| Role | Shape MxKxN | `torch._scaled_mm` | Best compatible alt | Speedup | Verdict |
|---|---:|---:|---:|---:|---|
| q | 8192x2560x4096 | 0.0780 ms | `sgl_kernel.fp8_scaled_mm` 0.0734 ms | 1.06x | below 1.15x |
| o | 8192x4096x2560 | 0.0676 ms | `sgl_kernel.fp8_scaled_mm` 0.0696 ms | 0.97x | slower |
| gate_up | 8192x2560x19456 | 0.3805 ms | `sgl_kernel.fp8_scaled_mm` 0.3799 ms | 1.00x | flat |
| down | 8192x9728x2560 | 0.1511 ms | `sgl_kernel.fp8_scaled_mm` 0.1678 ms | 0.90x | slower |

Other probes were faster on selected shapes but not compatible with the current
scale contract:

| Candidate | Fastest-looking cells | Why rejected |
|---|---|---|
| FlashInfer `bmm_fp8/cublas` | q 1.37x, o 1.17x, gate_up 1.47x | numerically incompatible with current row/channel scale layout; max_abs 7.27 to 69.88 on hot roles |
| FlashInfer `bmm_fp8/cutlass` | none overall | slower and same scale mismatch |
| FlashInfer `mm_fp8/trtllm_alpha_outer` | none | much slower and same scale mismatch |
| DeepGEMM blockscale | none | slower with different blockscale quantization; not a drop-in |

Artifacts: `scratch/fp8-gemm-backend/microbench_with_deepgemm.json`,
`scratch/fp8-gemm-backend/microbench_initial.json`.

## E2E Scoreboard

Median-of-5 with `scratch/bench_batched_prefill.py`, distinct prompts, same model
load methodology. These are not acceptance by themselves; gate results below are
the authority.

| Variant | B16 T128 | B16 T512 | Primary status |
|---|---:|---:|---|
| `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM_BACKEND=torch` | 12.099 ms | 43.928 ms | GATE PASS but misses <=41.5 ms |
| `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM_BACKEND=sgl` | 11.812 ms | 44.139 ms | regresses primary and gate FAIL |

The primary task win condition was B16x512 <= 41.5 ms, or >=1.15x isolated GEMM
speedup on all four hot shapes plus >=2% e2e with gate PASS. Neither condition
held.

## Gate And Smoke

Commands used the requested `sglang` conda env and `ANE_MODEL_DIR`.

| Check | Result |
|---|---|
| initial `python -m omoe.smoke` | PASS |
| after patch `python -m omoe.smoke` | PASS |
| `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM_BACKEND=torch python -m omoe.gate 128` | **GATE PASS**, top-1 127/128 = 99.2%, graph decode 2.74 ms/tok median of 5 |
| `ANE_PREFILL_GEMM=bf16 python -m omoe.gate 128` | **GATE PASS**, top-1 127/128 = 99.2%, graph decode 2.73 ms/tok median of 5 |
| `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM_BACKEND=sgl python -m omoe.gate 128` | **GATE FAIL**, top-1 125/128 = 97.7%, graph decode 2.74 ms/tok median of 5 |

Gate logs: `scratch/fp8-gemm-backend/gate_fp8_torch.log`,
`scratch/fp8-gemm-backend/gate_bf16.log`,
`scratch/fp8-gemm-backend/gate_fp8_sgl.log`.

## Stop Reason

`sgl_kernel.fp8_scaled_mm` was the only backend that matched the existing
rowwise/channelwise scale contract closely enough to wire as a drop-in, but it
did not produce a hot-shape win and then failed the acceptance gate. FlashInfer
and DeepGEMM expose useful SM100 fp8 GEMM kernels, but the installed APIs tested
here require different prepared/block/group scale layouts, so they are not safe
substitutes for this model path without a larger quantization-layout rewrite.
That rewrite is outside this task, and faster-but-wrong is a reject.

## Artifacts

- Hot-shape bench script: `scratch/bench_fp8_gemm_backends.py`
- Microbench JSON: `scratch/fp8-gemm-backend/microbench_with_deepgemm.json`
- E2E A/B log: `scratch/fp8-gemm-backend/e2e_b16_torch_vs_sgl.log`
- Smoke log: `scratch/fp8-gemm-backend/smoke_after_patch.log`
- Gate logs listed above

## Cost

Candidates: 5 backend families/APIs (`sgl_kernel.fp8_scaled_mm`, FlashInfer BMM
cublas/cutlass, FlashInfer TRTLLM low-latency MM, DeepGEMM blockscale) across
the four hot shapes. Gate runs: 2 PASS (`fp8 torch`, `bf16`) and 1 FAIL (`fp8
sgl`).

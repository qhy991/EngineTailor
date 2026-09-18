# RESULT: Qwen3-4B / B200 fused gated MLP

## Verdict

PARTIAL, not WIN.

The best reusable candidate was `ANE_MLP_BACKEND=flashinfer-swiglu`, a standalone
SiLU-and-mul replacement after the existing `gate_up` GEMM. It cleared the
primary fair distinct B64 short row, but missed the secondary B64 long row:

- B=64, in=64, out=256: 3.638 -> 3.479-3.484 ms/step, target <=3.50 met.
- B=64, in=2048, out=64: 6.365 -> 6.209-6.211 ms/step, target <=6.15 missed.

Default remains `ANE_MLP_BACKEND=torch`. The opt-in variants are kept for future
re-scoring; no true gated dual-GEMM epilogue fusion was accepted.

## Setup

- Model: Qwen3-4B bf16, `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
- Hardware: NVIDIA B200, `sm_100`
- Environment: conda `sglang`, torch `2.11.0+cu130`
- Prompts: seeded distinct prompts, `identical_batch=False`
- Commands used the task environment:
  - `CUDA_VISIBLE_DEVICES=0`
  - `TMPDIR=$HOME/ane-data/tmp`

## Baseline

Required smoke before edits passed.

`python -m omoe.gate 128` on default torch path:

- GATE PASS
- top-1 agreement: 128/128 = 100.0%
- graph decode: 2.80 ms/tok median of 5

`python -m omoe.gate --negative-control` on default torch path:

- CONTROL PASS
- broken-kernel control rejected at 18/128 = 14.1%

Fair distinct decode baseline:

| B | in | out | ms/step | distinct | identical_batch | buckets | first_unique |
|---:|---:|---:|---:|---|---|---:|---:|
| 1 | 64 | 256 | 2.660 | True | False | 0 | 1 |
| 1 | 2048 | 64 | 2.780 | True | False | 0 | 1 |
| 16 | 64 | 256 | 3.152 | True | False | 0 | 9 |
| 16 | 2048 | 64 | 3.802 | True | False | 0 | 8 |
| 64 | 64 | 256 | 3.638 | True | False | 8 | 25 |
| 64 | 2048 | 64 | 6.365 | True | False | 0 | 14 |

## Reuse Survey

Installed primitives checked:

- `sgl_kernel.silu_and_mul`: present.
- `flashinfer.silu_and_mul`: present.
- DeepGEMM BF16/FP8 GEMM: present.
- CUTLASS DSL package: importable as `cutlass`; no direct ready gated BF16
  epilogue primitive was exposed.

KernelWiki consulted:

- `kernel-gated-dual-gemm`
- Artifact bundle: `$HOME/.claude/skills/KernelWiki/artifacts/kernels/gated-dual-gemm/`

Caveat: the cited gated-dual result is NVFP4 at a different shape. It was used
as technique context only, not acceptance evidence.

Recipe consulted:

- `projection-weight-fusion`: held. Current `gate_up_w` already combines gate/up
  weights into one GEMM; this task targeted the remaining activation/materialized
  intermediate, not the already-merged projection fusion.

## Gated MLP Microbench

Command:

```bash
python scratch/bench_gated_mlp.py
```

CUDA graph timing, bf16, Qwen layer-0 real gate/up weights, shapes M={1,16,64},
K=2560, N=9728. This is an exploratory filter only.

| M | candidate | ms | max_err | mean_err | top1_proxy |
|---:|---|---:|---:|---:|---:|
| 1 | torch-gateup+torch-swiglu | 0.0208 | 0 | 0 | 1.000 |
| 1 | torch-gateup+sgl-swiglu | 0.0038 | 6.25e-2 | 6.17e-4 | 1.000 |
| 1 | torch-gateup+flashinfer-swiglu | 0.0029 | 6.25e-2 | 6.17e-4 | 1.000 |
| 1 | deepgemm-bf16-gateup+torch-swiglu | 0.0222 | 1.953e-3 | 6.516e-7 | 1.000 |
| 1 | deepgemm-fp8-runtime-quant+torch-swiglu | 0.0693 | 6.25e-1 | 2.589e-2 | 1.000 |
| 16 | torch-gateup+torch-swiglu | 0.0196 | 0 | 0 | 1.000 |
| 16 | torch-gateup+sgl-swiglu | 0.0039 | 6.25e-2 | 6.587e-4 | 1.000 |
| 16 | torch-gateup+flashinfer-swiglu | 0.0030 | 6.25e-2 | 6.587e-4 | 1.000 |
| 16 | deepgemm-bf16-gateup+torch-swiglu | 0.0223 | 0 | 0 | 1.000 |
| 16 | deepgemm-fp8-runtime-quant+torch-swiglu | 0.0704 | 6.562e-1 | 2.595e-2 | 0.938 |
| 64 | torch-gateup+torch-swiglu | 0.0234 | 0 | 0 | 1.000 |
| 64 | torch-gateup+sgl-swiglu | 0.0039 | 1.25e-1 | 6.426e-4 | 1.000 |
| 64 | torch-gateup+flashinfer-swiglu | 0.0030 | 1.25e-1 | 6.426e-4 | 0.984 |
| 64 | deepgemm-bf16-gateup+torch-swiglu | 0.0254 | 0 | 0 | 1.000 |
| 64 | deepgemm-fp8-runtime-quant+torch-swiglu | 0.0732 | 1.50 | 2.584e-2 | 0.875 |

Microbench interpretation:

- FlashInfer and SGL standalone activation kernels are much faster than the
  PyTorch pointwise activation stage in isolation.
- DeepGEMM BF16 gate-up was slower than torch for this shape in this filter.
- DeepGEMM FP8 with runtime activation quantization was slower and had worse
  proxy agreement; rejected for e2e scoring.
- None of these is true gated dual-GEMM epilogue fusion; the 2*N gate_up tensor
  is still written.

## Candidate Ledger

| backend | correctness | B64 64:256 | B64 2048:64 | decision |
|---|---|---:|---:|---|
| `torch` | GATE PASS 128/128 | 3.638 | 6.365 | baseline/default |
| `sgl-swiglu` | not gate-scored after e2e miss | 3.519 | 6.251 | KEPT reject/partial; misses both targets |
| `flashinfer-swiglu` | GATE PASS 126/128; CONTROL PASS | 3.479-3.484 | 6.209-6.211 | KEPT PARTIAL; primary clears, secondary misses |
| `deepgemm-bf16` | microbench proxy ok | op slower than torch | op slower than torch | REJECTED filter |
| `deepgemm-fp8-runtime-quant` | proxy degradation at M=16/64 | op slower than torch | op slower than torch | REJECTED filter |

Full regression for `ANE_MLP_BACKEND=flashinfer-swiglu`:

| B | in | out | ms/step | baseline | regression |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 256 | 2.641 | 2.660 | -0.7% |
| 1 | 2048 | 64 | 2.754 | 2.780 | -0.9% |
| 16 | 64 | 256 | 3.012 | 3.152 | -4.4% |
| 16 | 2048 | 64 | 3.660 | 3.802 | -3.7% |
| 64 | 64 | 256 | 3.484 | 3.638 | -4.2% |
| 64 | 2048 | 64 | 6.209 | 6.365 | -2.5% |

All rows used distinct prompts and `identical_batch=False`. The B={1,16}
regression rows did not regress.

## Gate Manifest

`ANE_MLP_BACKEND=flashinfer-swiglu python -m omoe.gate 128`:

- GATE PASS
- top-1 agreement: 126/128 = 98.4% (bar 98%)
- Paris probe: PASS
- batched decode regression: PASS
- prefix cache regression: PASS
- graph decode: 2.76 ms/tok median of 5

`ANE_MLP_BACKEND=flashinfer-swiglu python -m omoe.gate --negative-control`:

- CONTROL PASS
- broken-kernel control rejected at 20/128 = 15.6%

Final smoke after edits passed.

## Notes

This task did not produce a general recipe draft. The useful lesson is an outcome
for this target: standalone SwiGLU activation fusion helps, but without true
gate/up GEMM epilogue fusion it is not enough to clear the long-context B64 SLA.


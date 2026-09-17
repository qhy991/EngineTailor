# RESULT: qwen3-4b-b200-gemm-headroom

## Verdict

STOP / no accepted speedup. The default graph path remains the accepted engine:
`python -m omoe.gate 128` prints **GATE PASS** at **2.79 ms/tok**.

The task target was <=2.43 ms/tok (>=1.15x vs 2.79) or a roofline stop. I did
not find a reusable GEMM backend that survives the full graph gate. The measured
roofline also does **not** justify saying every large GEMM is within ~1.2x of the
memory roof: qkv/gate_up/down/o_proj still show ideal headroom. The practical
stop is narrower: installed reuse candidates on this box do not convert that
ideal headroom into an accepted e2e win at batch=1, M=1.

## Environment Manifest

```text
ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
python 3.12.13  torch 2.11.0+cu130  cuda 13.0
gpu NVIDIA B200  178 GiB  sm_100
```

Measured roofline calibration:

```text
python -m omoe.roofline calibrate --gib 2.0
HBM bandwidth: 7037 GB/s achievable
bf16 GEMM: 1622 TFLOP/s achievable
ridge point: 230.5 FLOP/byte
artifact: runs/calibrate/b200.json
```

## Acceptance Gate

Baseline / final default path:

```text
python -m omoe.gate 128
GATE PASS
top-1 agreement 128/128 = 100.0% (bar 98%)
Paris / batched / prefix checks PASS
graph decode 2.79 ms/tok median of 5 (min 2.78 / max 2.79), 358.6 tok/s
```

Negative control:

```text
python -m omoe.gate --negative-control
CONTROL PASS
broken-kernel top-1 agreement 18/128 = 14.1% (bar 98%)
```

Smoke:

```text
python -m omoe.smoke
SMOKE PASS
```

## Measured Decode Roofline

Refreshed with measured B200 peaks:

```text
python -m omoe.profile_ops --regime decode --tag measured-b200-gemm-stop
artifact: runs/profile/qwen3-4b-b200/measured-b200-gemm-stop/
total GPU-busy 3.223 ms, coverage 90%
peaks: measured:b200, HBM 7037 GB/s, bf16 1622 TFLOP/s, ridge 231 FLOP/byte
```

Large decode GEMM roles:

| role | measured ms | share | achieved GB/s | roof ms | headroom |
|---|---:|---:|---:|---:|---:|
| mlp.gate_up | 0.80695 | 25.04% | 4444.1 | 0.50962 | 1.58x |
| mlp.down | 0.51495 | 15.98% | 3482.0 | 0.25481 | 2.02x |
| attn.o_proj | 0.31851 | 9.88% | 2370.3 | 0.10729 | 2.97x |
| attn.qkv_proj | 0.29163 | 9.05% | 3883.2 | 0.16093 | 1.81x |
| lm_head | 0.12691 | 3.94% | 6129.4 | 0.11055 | 1.15x |

Interpretation: all projection GEMMs are memory-bound at decode AI=1. `lm_head`
is at the task's ~1.2x stop criterion; the per-layer projection GEMMs are not.
The remaining gap is real in the ideal roofline model, but the installed reuse
paths below did not close it under the e2e gate.

## Candidates Tried

### FlashInfer TinyGEMM BF16

Microbench at Qwen decode M=1 shapes:

| role | torch.mm | tinygemm_bf16 | result |
|---|---:|---:|---|
| attn.qkv_proj K=2560 N=6144 | 0.0106 ms | 0.0126 ms | reject, 0.84x |
| attn.o_proj K=4096 N=2560 | 0.0149 ms | 0.0129 ms | local win, 1.15x |
| mlp.gate_up K=2560 N=19456 | 0.0172 ms | 0.0268 ms | reject, 0.64x |
| mlp.down K=9728 N=2560 | 0.0149 ms | 0.0128 ms | local win, 1.16x |
| lm_head K=2560 N=151936 | benchmark hung in backend setup | reject |

I wired a kept opt-in graph variant, `ANE_GEMM_BACKEND=tinygemm-narrow`, only for
`attn.o_proj` and `mlp.down` in `forward_static`. Full e2e result:

```text
ANE_GEMM_BACKEND=tinygemm-narrow python -m omoe.gate 128
loaded model, then stalled during graph correctness/timing; timed out at 360s
even after changing the candidate to use persistent output buffers
```

Verdict: REJECTED for this task. The variant is kept in
`omoe/backends/gemm.py` with a VERDICT docstring for future re-scoring.

### Torch / SGL FP8 and SGL int8

Prequantized-only FP8 can make selected GEMMs look faster, but that omits the
activation quantization required on the graph path. Including installed SGL
activation quantization gives:

| role | torch.mm | SGL quant_fp8 + fp8_mm | result |
|---|---:|---:|---|
| attn.o_proj | 0.01543 ms | 0.01644 ms | reject, 0.94x |
| mlp.down | 0.01481 ms | 0.01636 ms | reject, 0.91x |
| attn.qkv_proj | 0.01017 ms | 0.01642 ms | reject, 0.62x |
| mlp.gate_up | 0.01603 ms | 0.01671 ms | reject, 0.96x |

Torch dynamic FP8 was slower still (about 0.067-0.073 ms per GEMM). SGL int8
reported `No implemented int8_scaled_mm for current compute capability` on
sm_100 for valid scale layouts. No FP8/int8 path was wired into the model.

### Torch `mm(..., out=...)`

I kept an opt-in `ANE_GEMM_BACKEND=torch-out` candidate to test whether persistent
cuBLAS output buffers reduce graph decode time. E2e gate results:

| variant | gate | graph decode | verdict |
|---|---|---:|---|
| narrow o_proj/down only | PASS 128/128 top-1 | 2.79 ms/tok | flat, reject |
| all single-token decode projections | PASS 128/128 top-1 | 2.81 ms/tok | regression, reject |

The all-projection version is scoped to `forward_static` only; eager `forward`
remains on plain `linear`.

## Files Touched

- `omoe/backends/__init__.py`: add `ANE_GEMM_BACKEND` registry.
- `omoe/backends/gemm.py`: kept TinyGEMM and torch-out candidates with VERDICT docstrings.
- `omoe/model.py`: opt-in GEMM candidates only in single-token `forward_static`;
  oracle `forward`, optimized `forward_prefill`, and batched decode remain on `linear`.
- `runs/calibrate/b200.json`: measured roofline calibration.
- `runs/profile/qwen3-4b-b200/measured-b200-gemm-stop/`: measured decode profile.

## Recipes Consulted / Drafted

- Consulted `projection-weight-fusion`: still holds. Existing qkv and gate_up
  weight fusion is already present, so there was no new fusion work to apply.
- Consulted `attention-decode-kernel-swap`: still holds as out-of-scope; attention
  swap was not retried.
- No new recipe drafted. The result is specific negative evidence about this
  environment's installed TinyGEMM/FP8/int8 reuse paths, not a general mechanism
  beyond the existing decode-M=1 memory/latency-bound lesson.

## Cost

- Wall: one worker session, dominated by gate/profiling plus failed backend stalls.
- Candidates: 5 families (`flashinfer` BF16 TinyGEMM, FlashInfer `mm_bf16`
  backend sweep, Torch/SGL FP8, SGL int8, torch-out preallocated cuBLAS).
- Gate runs: 6 (`baseline/final default`, TinyGEMM timeout reject, torch-out
  narrow, torch-out all-projection, negative control).

## Finish Token

TASK-DONE qwen3-4b-b200-gemm-headroom

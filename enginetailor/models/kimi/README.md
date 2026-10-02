# Kimi-K3 SiTU operator adapter

[gate_k3_situ.py](gate_k3_situ.py) owns **operator correctness and ABI
reachability**, not a Kimi model engine. It calls the external pinned SGLang
`situ_and_mul` and `situ_and_mul_masked_post_quant` operators and compares them
with an independent local FP32 definition. It does not load model weights or
measure model quality, generation throughput or latency.

The authoritative constants in that file bind SGLang commit
`8d050dd880b8d176d6fa374f8663b6ee4560dc42`, model revision
`9f62e4e9fffbd0a83ddd60e1c209d828994b3569`, and a SHA-256-bound lab target JSON.
Environment paths `ENGINETAILOR_K3_PYTHON`, `ENGINETAILOR_K3_SGLANG_ROOT` and `ENGINETAILOR_K3_LAB_TARGET`
identify the interpreter, clean checkout and lab target; defaults derive from
`ENGINETAILOR_K3_ROOT` (or the home directory). Faithful admission checks those identities,
imports from the pinned source, FP8 mode, and the historical single B200 GPU-0
lease. Setting a different path does not change the accepted target identity.
`ENGINETAILOR_MODEL_DIR` and `ENGINETAILOR_CONDA_ENV` are forbidden for this weight-free gate.

The faithful entrypoint, inside the required GPU-broker job with the pinned
interpreter/source and `ENGINETAILOR_PREFILL_GEMM=fp8`, is:

```bash
python -m enginetailor.models.kimi.gate_k3_situ \
  --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128
```

Do not select devices by hand: the broker supplies visibility. This historical
B200 contract has not been relabeled for B300-M2 by the organization refactor.
Plain cases cover BF16, strided rows and FP32 input; the routed case checks
MXFP8 group-128 outputs/scales, empty experts, untouched invalid rows and input
immutability against the SiTU oracle. Results are JSON events followed by
GATE PASS/FAIL.

The sensitivity control is CPU-only and bypasses external provider admission:

```bash
python -m enginetailor.models.kimi.gate_k3_situ \
  --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128 --negative-control
```

It deliberately corrupts an output and emits CONTROL PASS only if the numerical
judge rejects it. That result verifies the judge's sensitivity, not the external
GPU implementation. No full Kimi runtime is supplied by this package.

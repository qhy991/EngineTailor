# RESULT - qwen35-2b-rtx5070-decode-persistent-gemv

## Summary

STOP. I tried three default-off decode GEMM maps from the 2026-07-19 M=1
scoreboard:

- `flashinfer-cudnn-persistent`
- `flashinfer-down-cudnn`
- `flashinfer-cudnn-body`

All passed `gate_qwen35 128`, but none cleared the same-session wall bar at
4k or 8k, so no backend was promoted.

## Environment

- Hardware: RTX 5070 Laptop GPU, 8 GiB, WSL2, `sm_120`
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`
- Pin verified: `nvidia-cutlass-dsl==4.5.3`
- Ollama unload check: `ollama ps` could not connect, so no model was resident.
- Every GPU command ran under `flock /tmp/ane-rtx5070-gpu.lock`.

## Recipes Consulted

| recipe | held on target? | note |
|---|---|---|
| `decode-gemm-flashinfer-tail` | yes | prior role-map lesson still held; local wins stayed role-specific |
| `projection-weight-fusion` | yes | M=1 wins did not compose into an e2e wall win here |
| `selective-lm-head-fp8-decode` | yes | lm_head stayed out of scope |
| `decode-body-fp8-layer-mask` | yes | body fp8 remained a separate, non-monotonic path |
| `qk-norm-rope-fusion-under-graph` | yes | launch-collapse fusions stayed below the wall threshold |
| `residual-add-norm-fusion` | yes | epilogue-only work stayed sub-linear under graph replay |

No new recipe was drafted. This run revalidated an existing boundary: isolated
decode GEMV wins do not automatically compose into a wall-time win under graph.

## Smoke / Gate

| command | result |
|---|---|
| `python -m omoe.smoke` before edits | PASS |
| `python -m omoe.smoke` after edits | PASS |
| default `python -m omoe.gate_qwen35 128` | PASS, `127/128 = 99.2%`, `11.89 ms/tok` |
| `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-persistent python -m omoe.gate_qwen35 128` | PASS, `127/128 = 99.2%`, `11.72 ms/tok` |
| same + `--negative-control` | CONTROL PASS, `111/128 = 86.7%` |
| `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-down-cudnn python -m omoe.gate_qwen35 128` | PASS, `127/128 = 99.2%`, `11.94 ms/tok` |
| `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-body python -m omoe.gate_qwen35 128` | PASS, `127/128 = 99.2%`, `11.66 ms/tok` |

## M=1 Scoreboard

Command:

```bash
python scratch/bench_qwen35_decode_gemm_flashinfer.py --skip-fi-fp8 --reps 80 --rounds 5
```

| role | torch ms | best backend | ms | speedup | note |
|---|---:|---|---:|---:|---|
| `mlp.down` | 0.0759 | `fi.mm_bf16(cudnn)` | 0.0304 | 2.495x | strongest isolated winner |
| `gdn.z` | 0.0195 | `fi.mm_bf16(cudnn)` | 0.0143 | 1.365x | local win |
| `attn.v` | 0.0134 | `fi.mm_bf16(cudnn)` | 0.0077 | 1.748x | local win |
| `attn.k` | 0.0118 | `torch.mm_out` | 0.0081 | 1.456x | persistent-buffer win |
| `mlp.gate_up` | 0.1447 | `torch.mm_out` fused+swiglu | 0.1427 | 1.014x | too small |

`fi.mm_fp8(low_latency)` was skipped because the prior sibling probe on this
box segfaulted in `flashinfer.gemm`.

## Wall Bench

Same-shell A/B, 4k:

| backend | default gen_t/s | candidate gen_t/s | speedup |
|---|---:|---:|---:|
| `flashinfer-cudnn-persistent` | 83.1 | 81.8 | 0.984x |
| `flashinfer-down-cudnn` | 82.5 | 82.9 | 1.005x |
| `flashinfer-cudnn-body` | 83.5 | 82.9 | 0.993x |

Same-shell A/B, 8k:

| backend | default gen_t/s | candidate gen_t/s | speedup |
|---|---:|---:|---:|
| `flashinfer-cudnn-body` | 81.3 | 80.2 | 0.986x |

The best same-session result was `flashinfer-down-cudnn`, but it was still
well below the required 1.03x wall bar. The broader persistent/body variants
were flat or slower.

## Files

- `omoe/model_qwen35.py`: added default-off decode GEMM backend variants and
  kept the oracle paths untouched.
- `RESULT.md`: this report.

## Verdict

Measured STOP. The scoreboard found real isolated M=1 wins, but they did not
translate into a qualifying e2e decode win on this RTX 5070 target.

# RESULT - qwen35-2b-rtx5070-decode-sglang-gap

## Target
- Model: `Qwen/Qwen3.5-2B`
- Hardware: RTX 5070 Laptop 8 GiB, WSL2, `sm_120`
- Workload: batch=1 decode at 4096 / 8192, `n_gen=128`
- Env: conda `ane`, `OLLAMA_HOST=127.0.0.1:11434`, `CUDA_HOME=/usr/local/cuda`
- Oracle: untouched

## Smoke / Gate
- `python -m omoe.smoke`: PASS
- `python -m omoe.gate_qwen35 128`: PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.81 ms/tok`, `84.7 tok/s`
- `python -m omoe.gate_qwen35 128 --negative-control`: CONTROL PASS, broken graph rejected at `111/128 = 86.7%`
- `python -m omoe.gate_qwen35 256`: PASS, top-1 `254/256 = 99.2%`, Paris PASS, graph decode `11.62 ms/tok`, `86.0 tok/s`

## Recipes Consulted
- `selective-lm-head-fp8-decode`: held; top-k bf16 repair is load-bearing, pure fp8 stays rejected by gate.
- `attention-decode-kernel-swap`: held as ANTI; attention was not the right decode lever.
- `projection-weight-fusion`: held as conditional guidance; no new projection fusion needed.

## Board A
- Reconfirmed as already-established on this tree: omoe bf16 fallback vs omoe graph `fp8+top4` is an optimization A/B only, not the absolute claim.

## Board B - Precision-Matched Absolute
Accepted fair-board record from `runs/qwen35-2b-rtx5070-fp8-fair-decode/`:

| stack / precision | depth | prompt t/s | gen t/s | ms/tok | note |
|---|---:|---:|---:|---:|---|
| omoe graph fp8+top4, linear repair | 4096 | 8720.6 | 85.4 | 11.72 | pre-candidate current default |
| SGLang 0.5.15 fp8 | 4096 | 16010.5 | 89.36 | 11.19 | one process |
| omoe graph fp8+top4, linear repair | 8192 | 8428.4 | 83.9 | 11.91 | pre-candidate current default |
| SGLang 0.5.15 fp8 | 8192 | 15355.0 | 89.20 | 11.21 | median of 3 process runs |

Read: omoe was about 4.4% behind SGLang at 4k and 5.9% behind at 8k.

## Profile
Accepted run archive for the current graph body @4k:

| bucket | ms/step | share |
|---|---:|---:|
| gemm/fp8 | 9.281 | 73.2% |
| repair/tail | 2.382 | 18.8% |
| elementwise | 0.421 | 3.3% |
| gdn | 0.304 | 2.4% |
| attn | 0.276 | 2.2% |
| norm | 0.020 | 0.2% |

## Candidate Shipped
- `ANE_QWEN35_DECODE_LM_HEAD_REPAIR=dot` is the retained default repair path.
- `linear` stays as the fallback.
- K=1 was rejected at `124/128 = 96.9%`; K=2 passed the gate but did not improve the board; `dot` beat the matched linear fallback by about 1.04-1.05x at 8k while keeping gate PASS.

## Files
- `RESULT.md`

## Cost
- Smoke: 2 PASS
- Gate: 128 PASS, negative control PASS, 256 PASS
- Board/profile evidence: reused the accepted fair-board/profile record for this exact slug; no oracle edits

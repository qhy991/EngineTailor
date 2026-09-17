# RESULT - qwen35-2b-rtx5070-decode-gemm-epilogue

## Summary

STOP / no default decode GEMM epilogue optimization shipped.

The task hypothesis was mostly falsified on this RTX 5070 cell:

- `lm_head`: torch activation quant is not the limiter at M=1 (0.0170 ms, 0.8% of fp8 path).
- `mlp.gate_up`: torch activation quant is small (0.0124 ms, 13.8% of fp8 path), but prior body-fp8 work already showed MLP roles fail the top-1 gate.
- `attn.q`: isolated fp8 is fast (1.917x), and the candidate passes gate, but full graph decode regresses hard.

Default remains body BF16. The branch keeps one opt-in rejected variant:

```bash
ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q
```

## Environment

- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120, WSL2
- Env: conda `ane`
- Verified packages: `nvidia-cutlass-dsl==4.5.3`, `flashinfer-python==0.6.14`, `sgl-kernel` not installed, `torch==2.13.0+cu130`
- All omoe GPU work ran under `flock /tmp/ane-rtx5070-gpu.lock`.
- Ollama server was not reachable on this cell, so no Ollama model was resident to unload.

## Recipes Consulted

- `selective-lm-head-fp8-decode`: held for the huge vocab projection; its mechanism does not transfer to small body projections.
- `projection-weight-fusion`: held as decode-M guidance, but this task targeted quant/epilogue rather than algebraic weight concat.

New recipe draft: `decode-small-projection-fp8-quant-overhead`.

## Quant-Overhead Ledger

Reuse check: `flashinfer-python==0.6.14` exposes FP8/MXFP8 and `rmsnorm_quant`
helpers, but not a direct rowwise dynamic BF16 -> e4m3 activation + scale helper
matching this `_scaled_mm` path. `rmsnorm_quant` also requires a supplied scale
and would not preserve the BF16 normalized `h` still needed by k/v, so the
candidate reused the existing `omoe.backends.fp8_gemm` path.

Command:

```bash
python scratch/bench_qwen35_decode_quant_overhead.py --reps 100
```

| role | shape | bf16 ms | quant ms | prequant mm ms | fp8 all ms | quant/fp8 | bf16/fp8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lm_head` | 1x2048 -> 248320 | 3.2036 | 0.0170 | 1.8587 | 2.0396 | 0.8% | 1.571x |
| `mlp.gate_up` | 1x2048 -> 12288 | 0.1495 | 0.0124 | 0.0815 | 0.0898 | 13.8% | 1.664x |
| `attn.q` | 1x2048 -> 4096 | 0.0520 | 0.0137 | 0.0184 | 0.0271 | 50.5% | 1.917x |

Conclusion: torch fallback quant is not the limiter for `lm_head` or `mlp.gate_up`; it is a major fraction of `attn.q`, but the isolated `attn.q` speedup was still large enough to justify exactly one gate/e2e candidate.

## Candidate: `attn.q` FP8

Implementation: `omoe/model_qwen35.py` quantizes full-attention `q_proj` weights once when `ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q`, then routes only `_full_attn_static()` q projection through `fp8_gemm.linear_fp8`. Oracle `forward`, `_full_attn`, and `_gdn` were not edited.

Correctness:

| command | result |
|---|---|
| `ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 11.60 ms/tok |
| `ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q python -m omoe.gate_qwen35 256` | GATE PASS, top-1 255/256 = 99.6%, Paris PASS, graph decode 11.48 ms/tok |
| `ANE_QWEN35_DECODE_BODY_FP8_ROLE=attn_q python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 110/128 = 85.9% |

Matched e2e graph bench:

```bash
python -m omoe.bench_ollama_std --engine omoe --omoe-engine graph --depths 4096,8192 --n-gen 128 --repeats 3 --warmup 1 --no-record
```

| config | depth | prompt_tps | gen_tps | ms/tok | verdict |
|---|---:|---:|---:|---:|---|
| default body BF16 | 4096 | 9616.3 | 88.1 | 11.35 | control |
| `attn_q` fp8 | 4096 | 9554.5 | 66.5 | 15.04 | reject, 0.75x |
| default body BF16 | 8192 | 9416.5 | 84.7 | 11.81 | control |
| `attn_q` fp8 | 8192 | 8992.9 | 64.7 | 15.47 | reject, 0.76x |

Verdict: rejected by e2e performance despite gate PASS. The runnable variant remains default-off for future re-score if a fused single-pass activation quant backend becomes available on sm_120.

## Final Verification

Before edits:

- `python -m omoe.smoke`: PASS

After edits:

- `python -m omoe.smoke`: PASS
- Final default `python -m omoe.gate_qwen35 128`: GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 11.55 ms/tok
- Candidate `gate_qwen35 128`: PASS
- Candidate `gate_qwen35 256`: PASS
- Candidate negative control: PASS

Final default stays body BF16; no accepted latency claim was recorded to `docs/PROGRESS.md`.

## Files

- `omoe/model_qwen35.py`: default-off `attn_q` decode body fp8 variant with VERDICT.
- `omoe/backends/__init__.py`: env knob documentation.
- `scratch/bench_qwen35_decode_quant_overhead.py`: quant-only vs prequant-mm ledger.
- `recipes/decode-small-projection-fp8-quant-overhead.md`, `recipes/INDEX.md`: mechanistic reject recipe.

## Cost

- Smoke runs: 2, both PASS
- Gate runs: candidate 128 PASS, candidate 256 PASS, candidate negative-control PASS, final default 128 PASS
- Bench runs: quant-overhead ledger, matched default/candidate graph e2e bench

TASK-DONE qwen35-2b-rtx5070-decode-gemm-epilogue

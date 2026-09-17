# RESULT — qwen35-2b-rtx5070-prefill-fp8

## Summary

Accepted an opt-in / auto Qwen3.5 prefill fp8 path for RTX 5070:

```bash
ANE_QWEN35_PREFILL_GEMM=auto
ANE_QWEN35_PREFILL_FP8_MIN_T=1024
# default fp8 role: mlp_gate_up
```

Default with no env stays bf16. Decode and `lm_head` fp8 were not touched.

The win is role-filtered: only MLP `gate_proj|up_proj` is fp8 by default. Full-attn q/o,
MLP down, and most GDN projections were rejected by RTX 5070 microbench; GDN qkv was
kept runnable but rejected by e2e correctness when composed with the accepted role.

## Baseline / Final

Commands:

- baseline: `python -m omoe.gate_qwen35 128`
- metric baseline: `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note prefill-fp8-baseline`
- final metric: `ANE_QWEN35_PREFILL_GEMM=auto ANE_QWEN35_PREFILL_FP8_MIN_T=1024 python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note prefill-fp8-auto-mlp-gate-up`

| row | depth | omoe prompt_tps | speedup | omoe gen_tps | decode guard |
|---|---:|---:|---:|---:|---:|
| bf16 baseline | 4096 | 6684.6 | 1.000x | 76.4 | baseline |
| auto fp8 gate_up | 4096 | 7118.6 | 1.065x | 75.1 | -1.7% |
| bf16 baseline | 8192 | 6129.6 | 1.000x | 73.8 | baseline |
| auto fp8 gate_up | 8192 | 6669.7 | **1.088x** | 78.4 | +6.3% |

Success criterion met at 8192. Ollama placement was GPU in both long-depth runs.

Same-session Ollama rows:

| row | depth | ollama prompt_tps | ollama gen_tps |
|---|---:|---:|---:|
| baseline session | 4096 | 4536.1 | 70.9 |
| baseline session | 8192 | 4435.4 | 69.2 |
| final session | 4096 | 4474.0 | 71.1 |
| final session | 8192 | 4315.7 | 68.2 |

## Correctness

| command / candidate | result |
|---|---|
| pre-edit `python -m omoe.smoke` | PASS |
| post-edit `python -m omoe.smoke` | PASS |
| final `python -m omoe.smoke` | PASS |
| baseline `gate_qwen35 128` | PASS, top-1 126/128 = 98.4%, Paris PASS, graph decode 12.81 ms/tok |
| forced accepted fp8 role `gate_qwen35 128` | PASS, top-1 126/128 = 98.4%, Paris PASS, graph decode 12.62 ms/tok |
| forced accepted fp8 role `gate_qwen35 256` | PASS, top-1 254/256 = 99.2%, Paris PASS, graph decode 13.10 ms/tok |
| forced accepted fp8 role `gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 109/128 = 85.2% |
| `mlp_gate_up,gdn_qkv` forced fp8 `gate_qwen35 128` | REJECTED, 125/128 = 97.7% |

## Microbench

One-shot role microbench using `omoe/backends/fp8_gemm.py` on loaded Qwen3.5 weights.
Times are ms per projection; fp8 includes activation quantization and `_scaled_mm`.

| role | M | bf16 ms | fp8 ms | speedup | verdict |
|---|---:|---:|---:|---:|---|
| full.q_proj(q+gate) | 64 | 0.0384 | 0.1025 | 0.375x | reject |
| full.q_proj(q+gate) | 4096 | 1.4843 | 1.6936 | 0.876x | reject |
| full.o_proj | 64 | 0.0194 | 0.1020 | 0.190x | reject |
| full.o_proj | 4096 | 0.7784 | 1.0888 | 0.715x | reject |
| mlp.gate_up(cat) | 64 | 0.1487 | 0.1341 | 1.109x | kept, thresholded by e2e |
| mlp.gate_up(cat) | 4096 | 5.1068 | 3.3182 | 1.539x | accepted default fp8 role |
| mlp.down | 64 | 0.0507 | 0.1057 | 0.479x | reject |
| mlp.down | 4096 | 2.5038 | 3.7070 | 0.675x | reject |
| gdn.in_proj_qkv | 64 | 0.0477 | 0.1247 | 0.382x | reject short |
| gdn.in_proj_qkv | 4096 | 2.3209 | 2.0750 | 1.118x | e2e reject in composition |
| gdn.in_proj_z | 4096 | 0.7937 | 1.1193 | 0.709x | reject |
| gdn.in_proj_b | 4096 | 0.0280 | 0.7057 | 0.040x | reject |
| gdn.in_proj_a | 4096 | 0.0501 | 0.6880 | 0.073x | reject |
| gdn.out_proj | 4096 | 0.7834 | 1.0879 | 0.720x | reject |

## Short Prompt Check

At depth 64, `auto` stays bf16 because `T < 1024`.

| row | prompt_tps | gen_tps |
|---|---:|---:|
| bf16 default | 2187.0 | 81.8 |
| auto threshold | 2217.0 | 81.7 |

## Files

- `omoe/model_qwen35.py`: Qwen3.5 prefill-only fp8 role filter, weight preparation,
  and `forward_prefill` helpers. Oracle `forward`, decode `forward_static`, and
  decode `lm_head` remain bf16.
- `docs/progress.jsonl`, `docs/PROGRESS.md`: benchmark ledger rows from the
  required metric runs.

## Recipe / Experience Notes

- Consulted `EXPERIENCE.md` `qwen3-4b/b200/pp-absolute-fp8`: partially held. The
  reused `fp8_gemm.py` path is graph-capturable and correct, but RTX 5070 only
  benefits on the large MLP gate/up projection.
- Consulted `EXPERIENCE.md` `qwen3.5-2b/rtx5070/prefill-PP` and
  `prefill-bucket`: held as the current graph prefill surface to optimize.
- Consulted `recipes/INDEX.md`; no new recipe drafted. This run is a target-specific
  role filter for the existing fp8 prefill lesson, not a new general mechanism.

## Manifest / Cost

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120
- Python 3.12.13, torch 2.13.0+cu130, CUDA 13.0
- Conda env: `ane`
- `OLLAMA_HOST=127.0.0.1:11434`
- Cost: smoke x3, gate128 baseline, gate128 accepted fp8, gate256 accepted fp8,
  negative-control, one rejected GDN composition gate, long-depth bench baseline/final,
  short-depth bf16/auto checks, one role microbench.

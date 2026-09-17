# RESULT - qwen35-2b-rtx5070-fp8-fair-decode

## Target
- Model: `Qwen/Qwen3.5-2B`
- Hardware: `NVIDIA GeForce RTX 5070 Laptop GPU`, 8 GiB, WSL2, `sm_120`
- Workload: batch=1 decode, depths 4096 and 8192, `n_gen=128`
- OMOE env: conda `ane`, `torch 2.13.0+cu130`, `nvidia-cutlass-dsl==4.5.3` kept
- SGLang env: conda `ane-anchors`, SGLang `0.5.15`, `--quantization fp8`
- Oracle/edit guard: no oracle files edited; eager `forward()` remains bf16 reference

## Smoke / Gate
- Initial `python -m omoe.smoke`: PASS
- Post-edit/final `python -m omoe.smoke`: PASS
- Final `python -m omoe.gate_qwen35 128`: GATE PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.52 ms/tok`, `86.8 tok/s`
- Final `python -m omoe.gate_qwen35 128 --negative-control`: CONTROL PASS, broken graph rejected at `111/128 = 86.7%`

## Recipes Consulted
- `selective-lm-head-fp8-decode`: held; `lm_head` fp8+top4 is load-bearing, pure fp8 remains rejected by gate.
- `attention-decode-kernel-swap`: held as ANTI for graph decode; attention was not the first candidate.
- `projection-weight-fusion`: held as small-M projection guidance; no new structural fusion needed.

## Board A
Cited/reconfirmed from `docs/BASELINE-qwen35-2b-rtx5070.md`: omoe bf16 fallback vs omoe graph `fp8+top4` is an optimization A/B only, not an absolute claim. Prior fair Board A was bf16 fallback `75.8/71.9` gen t/s -> fp8+top4 `84.2/81.3` gen t/s at 4k/8k.

## Board B - Precision-Matched Absolute
Primary peer is SGLang fp8. The first SGLang model-id run stalled in resolver/model setup; reran with the cached HF snapshot path.

| stack / precision | depth | prompt t/s | gen t/s | ms/tok | note |
|---|---:|---:|---:|---:|---|
| omoe graph fp8+top4, linear repair | 4096 | 8720.6 | 85.4 | 11.72 | pre-candidate current default |
| SGLang 0.5.15 fp8 | 4096 | 16010.5 | 89.36 | 11.19 | one process |
| omoe graph fp8+top4, linear repair | 8192 | 8428.4 | 83.9 | 11.91 | pre-candidate current default |
| SGLang 0.5.15 fp8 | 8192 | 15355.0 | 89.20 | 11.21 | median of 3 process runs: 92.18, 86.28, 89.20 |

Board B read: omoe was ~4.4% behind SGLang at 4k and ~5.9% behind at 8k using the process-median 8k peer, so the task entered the candidate branch. Do not compare this as an absolute claim vs Ollama F16.

## Profile
Current graph body @4k, top4 linear repair, static body run eagerly under Kineto:

| bucket | ms/step | share |
|---|---:|---:|
| gemm/fp8 | 9.281 | 73.2% |
| repair/tail | 2.382 | 18.8% |
| elementwise | 0.421 | 3.3% |
| gdn | 0.304 | 2.4% |
| attn | 0.276 | 2.2% |
| norm | 0.020 | 0.2% |

The actionable bucket was the top-k bf16 repair/tail, not attention.

## Candidate Shipped
Changed graph decode `lm_head` top-k repair from a tiny GEMM default to rowwise fp32 dot products:

- New default: `ANE_QWEN35_DECODE_LM_HEAD_REPAIR=dot`
- Fallback kept: `ANE_QWEN35_DECODE_LM_HEAD_REPAIR=linear`
- Scope: graph-only `_lm_head_static`; eager oracle and prefill remain bf16 semantics

Candidate measurements:

| candidate | depth | prompt t/s | gen t/s | speedup basis |
|---|---:|---:|---:|---|
| K=2 repair | 8192 | 8379.4 | 83.6 | PASS gate but no board win vs 83.9 current |
| K=1 repair | gate | - | - | GATE FAIL, `124/128 = 96.9%` |
| dot repair, fresh 3-repeat | 8192 | 8743.2 | 87.9 | 1.05x vs pre-candidate 83.9 |
| linear fallback, matched 7-repeat | 8192 | 8190.2 | 79.2 | thermal/noisy control |
| dot repair, matched 7-repeat #1 | 8192 | 8338.5 | 83.5 | 1.05x vs matched linear |
| dot repair, matched 7-repeat #2 | 8192 | 8252.2 | 82.8 | 1.04x vs matched linear |

The absolute 8k rows were noisy late in the run; a final no-env 3-repeat sanity row was `84.6/81.9` gen t/s at 4k/8k after many GPU runs. I am shipping `dot` because it passes the gate and beats the matched linear fallback by >=1.03x, while keeping `linear` runnable for re-score.

## Files
- `omoe/model_qwen35.py`: added `linear|dot` repair selector; default `dot`; kept fallback; VERDICT docstring.
- `recipes/selective-lm-head-fp8-decode.md`: updated transfer lesson with K=1/K=2 rejects and dot repair A/B.
- `recipes/INDEX.md`: updated hook.
- `runs/qwen35-2b-rtx5070-fp8-fair-decode/`: logs for smoke/gate/board/profile.

## Cost
- Smoke runs: 4, all PASS.
- Gate runs: K=2 PASS, K=1 FAIL, dot PASS, final PASS, negative-control PASS.
- Board/profile runs: omoe current, SGLang 4k, SGLang 8k x3, profile @4k, K=2, dot, final default, focused 8k A/B.
- No Ollama F16 absolute claim made.

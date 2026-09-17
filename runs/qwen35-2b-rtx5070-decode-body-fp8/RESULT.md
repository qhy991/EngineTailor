# RESULT - qwen35-2b-rtx5070-decode-body-fp8

## Summary

STOP / no default body-fp8 optimization shipped.

Two body roles cleared the isolated M=1 speed filter, but both failed the
acceptance gate:

- `mlp_gate_up`: local 1.329x, `gate_qwen35 128` FAIL at 124/128 = 96.9%.
- `mlp_down`: local 1.473x, `gate_qwen35 128` FAIL at 125/128 = 97.7%.

The branch keeps both as opt-in, default-off variants through:

```bash
ANE_QWEN35_DECODE_BODY_FP8_ROLE=mlp_gate_up|mlp_down|bf16
```

Default remains body bf16. The existing current-main decode `lm_head` fp8+top4
dot repair remains unchanged.

## Environment

- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120, WSL2
- Env: conda `ane`, `CUDA_HOME=/usr/local/cuda`, `OLLAMA_HOST=127.0.0.1:11434`
- Pin verified: `nvidia-cutlass-dsl==4.5.3`
- All omoe GPU work ran under `flock /tmp/ane-rtx5070-gpu.lock`.
- Ollama models were stopped before omoe GPU work.

## Recipes Consulted

- `selective-lm-head-fp8-decode`: held. `lm_head` fp8 can be top-k repaired; body
  fp8 cannot be repaired after hidden-state error has entered the residual stack.
- `projection-weight-fusion`: partially held. Fused gate/up is the right decode-M
  shape to probe, but speed did not imply acceptance.
- `attention-decode-kernel-swap`: held as ANTI context. I did not reopen attention
  kernels; `attn.o` fp8 was measured and rejected locally.

New recipe draft: `decode-body-fp8-top1-boundary`.

## Control Metrics

Current-tip/default body-bf16 control before wiring:

| depth | prompt_tps | gen_tps | ms/tok |
|---:|---:|---:|---:|
| 4096 | 9364.7 | 83.9 | 11.92 |
| 8192 | 4507.0 | 64.8 | 15.44 |

Same-code rerun after adding the default-off selector:

| depth | prompt_tps | gen_tps | ms/tok |
|---:|---:|---:|---:|
| 4096 | 8925.2 | 81.1 | 12.33 |
| 8192 | 4076.4 | 22.0 | 45.45 |

The second 8k control row was noisy/slow, but it did not affect the verdict
because both body fp8 candidates failed the correctness gate.

## M=1 Role Microbench

Command:

```bash
python scratch/bench_qwen35_decode_body_fp8.py --reps 100
```

Loaded Qwen3.5 weights, current tip settings, one-token decode shapes:
`hidden=2048`, `inter=6144`, first full-attn layer `3`, first GDN layer `0`.

| role | bf16 ms | fp8 ms | speedup | verdict |
|---|---:|---:|---:|---|
| `mlp.down` | 0.0759 | 0.0515 | 1.473x | local WIN, e2e gate reject |
| `mlp.gate_up` | 0.1497 | 0.1127 | 1.329x | local WIN, e2e gate reject |
| `attn.o` | 0.0217 | 0.0284 | 0.764x | reject by hard stop |

## Candidate Results

`ANE_QWEN35_DECODE_MLP_GATE_UP=fp8` / selector alias `mlp_gate_up`:

- Bench: 4k `95.7 gen_tps`, 8k `92.7 gen_tps` in the candidate run.
- Gate: `python -m omoe.gate_qwen35 128` FAIL, top-1 124/128 = 96.9%, Paris PASS.
- Graph decode in failed gate: 10.89 ms/tok median, 91.9 tok/s.
- Verdict: rejected, kept opt-in only.

`ANE_QWEN35_DECODE_BODY_FP8_ROLE=mlp_down`:

- Gate: `python -m omoe.gate_qwen35 128` FAIL, top-1 125/128 = 97.7%, Paris PASS.
- Graph decode in failed gate: 11.54 ms/tok median, 86.6 tok/s.
- Verdict: rejected, kept opt-in only.

No body role is default-on.

## Final Verification

Default body-bf16 branch state:

| command | result |
|---|---|
| `python -m omoe.smoke` | PASS |
| `python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 11.36 ms/tok |
| `python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 111/128 = 86.7% |
| `python -m omoe.gate_qwen35 256` | GATE PASS, top-1 254/256 = 99.2%, Paris PASS, graph decode 12.04 ms/tok |

## Files

- `omoe/model_qwen35.py`: decode-only `_mlp_static()` selector for kept rejected
  body fp8 variants; oracle `forward`, `_full_attn`, and `_gdn` were not edited.
- `scratch/bench_qwen35_decode_body_fp8.py`: task-local M=1 role microbench.
- `recipes/decode-body-fp8-top1-boundary.md`, `recipes/INDEX.md`: mechanistic
  reject recipe.
- `docs/progress.jsonl`: recorded control/candidate bench rows.

## Cost

- `.task-started`: `2026-07-18T04:01:48Z`
- Report written: `2026-07-18T04:45Z`
- Wall-clock to report: about 44 minutes
- Smoke runs: 8, all PASS
- Gate runs: `mlp_gate_up` reject, `mlp_down` reject, final default 128 PASS,
  default negative-control PASS, default 256 PASS
- Bench runs: current-tip control, `mlp_gate_up` candidate, same-code control rerun

## Verdict

Measured STOP. The task's correctness law rejected the fast body fp8 roles, so
the branch keeps the runnable variants default-off and ships no default body
decode fp8 role.

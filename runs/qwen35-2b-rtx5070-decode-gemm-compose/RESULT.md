# RESULT - qwen35-2b-rtx5070-decode-gemm-compose

## Summary

Accepted opt-in decode body fp8 layer mask:

```bash
ANE_QWEN35_DECODE_FP8_ROLES=mlp_gate_up
ANE_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS=even
```

Default remains body bf16. The opt-in mask composes with the existing default
`lm_head` fp8+top4 dot repair and clears the required Qwen3.5 gates.

## Environment

- Model: `Qwen/Qwen3.5-2B`
- Hardware: `NVIDIA GeForce RTX 5070 Laptop GPU`, 8 GiB, WSL2, `sm_120`
- Env: conda `ane`, `CUDA_HOME=/usr/local/cuda`, `OLLAMA_HOST=127.0.0.1:11434`
- Pin verified: `nvidia-cutlass-dsl==4.5.3`
- Ollama was not serving before omoe GPU work.
- All omoe GPU commands ran under `flock /tmp/ane-rtx5070-gpu.lock`.

## Recipes Consulted

- `selective-lm-head-fp8-decode`: held. The existing default `lm_head` fp8 repair
  stays in place; this task only touched decode body projections.
- `projection-weight-fusion`: held as decode-M projection guidance; role/mask
  e2e validation still decides.
- `attention-decode-kernel-swap`: held as ANTI; no attention kernel swap retried.
- `decode-body-fp8-top1-boundary` draft from the sibling archive: held. All-layer
  MLP body fp8 remained too lossy, so this task tried layer masks instead.

New recipe draft: `decode-body-fp8-layer-mask`.

## Implementation

- Added decode-static fp8 body role selector:
  `ANE_QWEN35_DECODE_FP8_ROLES=attn_q,mlp_gate_up,mlp_down`.
- Added global and role-specific layer masks:
  `ANE_QWEN35_DECODE_FP8_LAYERS`,
  `ANE_QWEN35_DECODE_FP8_ATTN_Q_LAYERS`,
  `ANE_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS`,
  `ANE_QWEN35_DECODE_FP8_MLP_DOWN_LAYERS`.
- Supported masks: `all`, `even`, `odd`, `full`, `linear`, individual layers,
  and inclusive ranges like `0-11`.
- The eager oracle `forward`, `_full_attn`, and `_gdn` were not edited.

## M=1 Role Microbench

Command:

```bash
python scratch/bench_qwen35_decode_body_fp8.py --reps 100
```

| role | bf16 ms | fp8 ms | speedup | verdict |
|---|---:|---:|---:|---|
| `mlp.down` | 0.0763 | 0.0592 | 1.289x | local WIN, e2e reject |
| `mlp.gate_up` | 0.1452 | 0.1142 | 1.271x | local WIN, masked e2e WIN |
| `attn.o` | 0.0294 | 0.0300 | 0.980x | reject |
| `gdn.out` | 0.0296 | 0.0304 | 0.974x | reject |
| `gdn.qkv` | 0.0722 | 0.0784 | 0.921x | reject |
| `gdn.z` | 0.0266 | 0.0287 | 0.928x | reject |
| `gdn.b` | 0.0066 | 0.0290 | 0.228x | reject |
| `gdn.a` | 0.0113 | 0.0265 | 0.426x | reject |
| `attn.q` | 0.0495 | 0.0309 | 1.605x | local WIN, e2e no-win |
| `attn.k` | 0.0083 | 0.0268 | 0.310x | reject |
| `attn.v` | 0.0071 | 0.0265 | 0.269x | reject |

## Composition Ledger

Exploratory command:

```bash
python scratch/sweep_qwen35_decode_fp8_compose.py --n 128 --repeats 3
```

| case | top-1 | rough ms/tok | verdict |
|---|---:|---:|---|
| default | 127/128 | 11.16 | PASS |
| `attn_q` on full-attn layers | 127/128 | 11.19 | pass, no e2e win |
| `mlp_gate_up` even layers | 127/128 | 11.17 | finalist |
| `mlp_gate_up` odd layers | 123/128 | 11.07 | reject |
| `attn_q + mlp_gate_up_even` | 125/128 | 11.17 | reject |
| `mlp_down` even layers | 125/128 | 11.33 | reject |
| `mlp_down` odd layers | 125/128 | 11.33 | reject |
| `mlp_gate_up_even + mlp_down_even` | 124/128 | 11.20 | reject |
| `attn_q + mlp_gate_up_even + mlp_down_even` | 124/128 | 10.72 | reject |

Additional targeted sweep (`--repeats 1`) tried adding one odd `mlp_gate_up`
layer to the even mask. Layers `1`, `19`, and `23` still passed, but rough
timing was slower (`11.30` to `11.47 ms/tok`); all other odd additions failed
at `124/128` or `125/128`.

## E2E Timing

Same-session locked benchmark:

```bash
python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 \
  --engine omoe --omoe-engine graph --repeats 3 --warmup 1 --no-record
```

| config | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| default body bf16 | 4096 | 9717.1 | 87.8 | 11.39 |
| default body bf16 | 8192 | 9672.0 | 85.8 | 11.65 |
| `mlp_gate_up` even fp8 | 4096 | 10401.9 | 91.1 | 10.98 |
| `mlp_gate_up` even fp8 | 8192 | 9846.0 | 89.9 | 11.12 |

Speedup vs same-session default:

| depth | speedup |
|---:|---:|
| 4096 | 1.04x |
| 8192 | 1.05x |

## Acceptance

Candidate env:

```bash
ANE_QWEN35_DECODE_FP8_ROLES=mlp_gate_up
ANE_QWEN35_DECODE_FP8_MLP_GATE_UP_LAYERS=even
```

| command | result |
|---|---|
| `python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 10.90 ms/tok |
| `python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, broken path rejected at 110/128 = 85.9% |
| `python -m omoe.gate_qwen35 256` | GATE PASS, top-1 255/256 = 99.6%, Paris PASS, graph decode 10.84 ms/tok |
| `python -m omoe.smoke` | PASS after edits |

Default control after wiring remained green:

| command | result |
|---|---|
| `python -m omoe.gate_qwen35 128` | GATE PASS, top-1 127/128 = 99.2%, Paris PASS, graph decode 11.25 ms/tok |

## Progress Note

I did not run `scripts/bench_progress.sh --omoe-only` because that script still
uses the Qwen3-4B `python -m omoe.gate` stack in non-matrix mode. This task's
required Qwen3.5 e2e timing is recorded above from `bench_ollama_std`.

## Files

- `omoe/model_qwen35.py`: opt-in decode-static body fp8 roles and layer masks;
  `forward_static` routes MLP through the selector.
- `scratch/sweep_qwen35_decode_fp8_compose.py`: task-local composition sweep.
- `recipes/decode-body-fp8-layer-mask.md`, `recipes/INDEX.md`: transferable
  layer-mask lesson.
- `RESULT.md`: this report.

## Verdict

Accepted opt-in win. Even-layer decode `mlp_gate_up` fp8 passes gate128,
negative-control, and gate256, and improves same-session 4k/8k graph generate
throughput by `1.04x` / `1.05x`. It remains opt-in because broader body fp8
compositions are not numerically monotonic.

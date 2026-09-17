# RESULT - qwen35-2b-rtx5070-decode-lmhead-fp8

## Target
- Model: `Qwen/Qwen3.5-2B`
- Hardware: `NVIDIA GeForce RTX 5070 Laptop GPU`, 8 GiB, `sm_120`
- Env: conda `ane`, `OLLAMA_HOST=127.0.0.1:11434`
- Constraint: `nvidia-cutlass-dsl==4.5.3` kept; `sgl-kernel` not installed
- Workload: batch=1 graph decode, depths 4096 and 8192, `n_gen=128`
- Acceptance authority: `python -m omoe.gate_qwen35 128`

## Baseline before edits
- `python -m omoe.smoke`: PASS
- `python -m omoe.gate_qwen35 128`: GATE PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `13.31 ms/tok` median, `75.1 tok/s`
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note qwen35-lmhead-fp8-baseline`

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4288.1 | 69.4 | 14.41 |
| omoe graph bf16 | 4096 | 8623.7 | 77.5 | 12.90 |
| ollama | 8192 | 4104.0 | 69.6 | 14.37 |
| omoe graph bf16 | 8192 | 8406.6 | 73.3 | 13.64 |

## Recipes consulted
- `projection-weight-fusion`: held as regime guidance for small-M projection work, but this task targets quantizing the single huge output projection rather than structural concat.
- `attention-decode-kernel-swap`: held as ANTI; did not retry attention kernels because this is a graph decode path and the measured lever is `lm_head`.
- `residual-add-norm-fusion`: held as non-primary launch-count context; no new norm fusion attempted.
- Prior ref `runs/ref-ceiling/selective-lm-head-fp8-decode.md`: held mechanically, but pure fp8 reproduced the stale post-rebase failure at `125/128`; current main needs the top-k bf16 repair.
- New recipe: `selective-lm-head-fp8-decode`.

## Candidate - graph decode lm_head fp8 + top4 bf16 repair
- Implementation: quantize only `lm_head.weight` once with `omoe.backends.fp8_gemm.quantize_weight`; use it only in `Qwen35.forward_static()`.
- Fallback: `ANE_QWEN35_DECODE_LM_HEAD=bf16`.
- Repair knob: `ANE_QWEN35_DECODE_LM_HEAD_TOPK_BF16` defaults to `4`; after the fp8 full-vocab projection, graph code recomputes those top fp8 candidates against bf16 weights and scatters the exact logits before argmax.
- Oracle/eager `forward()`, `_full_attn()`, `_gdn()`, and optimized prefill `forward_prefill()` stay bf16.

Microbench filter, M=1 loaded Qwen3.5 weights:

| role | bf16 ms | fp8 ms | speedup | verdict |
|---|---:|---:|---:|---|
| `mlp.gate_up(cat)` | 0.1439 | 0.1230 | 1.17x | not pursued; out of scope and prior wider quant composition failed |
| `mlp.down` | 0.0754 | 0.1235 | 0.61x | rejected |
| `lm_head` | 2.8690 | 1.7432 | 1.65x | wired |

Pure fp8 result:
- `python -m omoe.gate_qwen35 128`: FAIL, top-1 `125/128 = 97.7%`, Paris PASS, graph decode `11.41 ms/tok`, `87.6 tok/s`
- Direct K sweep on the same teacher-forced trajectory: K=0 `125/128`; K=4/8/16/32/64 all `127/128`
- Mechanism: top-k repair fixes close fp8 argmax flips while preserving almost all of the `lm_head` bandwidth win.

## Acceptance
- Post-edit `python -m omoe.smoke`: PASS
- Final `python -m omoe.smoke`: PASS
- `python -m omoe.gate_qwen35 128`: GATE PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `12.06 ms/tok` median of 5, `82.9 tok/s`
- `python -m omoe.gate_qwen35 128 --negative-control`: CONTROL PASS, broken graph rejected at `111/128 = 86.7%`
- Second lossy probe: graph-greedy `Answer only the name. Who wrote Hamlet?` contains `William Shakespeare` with `max_new=128`
- Extended calibration `python -m omoe.gate_qwen35 256`: GATE PASS, top-1 `254/256 = 99.2%`, Paris PASS, graph decode `12.00 ms/tok`, `83.3 tok/s`

## Final metrics
Final requested command:

`python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph --note qwen35-lmhead-fp8-topk4`

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| ollama | 4096 | 4210.4 | 66.1 | 15.13 |
| omoe graph fp8+top4 | 4096 | 8251.0 | 84.2 | 11.88 |
| ollama | 8192 | 3996.1 | 68.0 | 14.71 |
| omoe graph fp8+top4 | 8192 | 8321.4 | 81.3 | 12.30 |

Same-code fallback:

`ANE_QWEN35_DECODE_LM_HEAD=bf16 python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine omoe --omoe-engine graph --note qwen35-lmhead-bf16-fallback`

| stack | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| omoe graph bf16 fallback | 4096 | 8335.7 | 75.8 | 13.20 |
| omoe graph bf16 fallback | 8192 | 8351.7 | 71.9 | 13.92 |

Speedup vs original bf16 graph baseline:

| depth | baseline gen_tps | final gen_tps | speedup | prompt guard |
|---|---:|---:|---:|---:|
| 4096 | 77.5 | 84.2 | 1.09x | 8623.7 -> 8251.0 = -4.3% |
| 8192 | 73.3 | 81.3 | 1.11x | 8406.6 -> 8321.4 = -1.0% |

Speedup vs same-code bf16 fallback:

| depth | bf16 fallback gen_tps | final gen_tps | speedup |
|---|---:|---:|---:|
| 4096 | 75.8 | 84.2 | 1.11x |
| 8192 | 71.9 | 81.3 | 1.13x |

## Files touched
- `omoe/model_qwen35.py`: graph-only `lm_head` fp8 selector, top-k bf16 repair, fallback env knobs, VERDICT docstring.
- `recipes/selective-lm-head-fp8-decode.md`: transferable lesson for large-vocab decode `lm_head` fp8 with top-k repair.
- `recipes/INDEX.md`: recipe index entry.
- `docs/progress.jsonl`: recorded baseline, final, and bf16 fallback `bench_ollama_std` rows.

## Progress ledger note
The generic `scripts/bench_progress.sh --omoe-only` path is hardwired to the Qwen3-4B `omoe.gate` / `bench_matrix` stack, so I did not run it for this Qwen3.5-specific task. The required Qwen3.5 `bench_ollama_std --omoe-engine graph` rows are recorded in `docs/progress.jsonl`.

## Cost
- `.task-started`: `2026-07-17T13:24:35Z`
- Report written: `2026-07-17T13:50:00Z`
- Wall-clock to report: ~25 min
- Smoke runs: 3, all PASS
- Gate runs: baseline 128, pure-fp8 128 reject, final 128, negative-control 128, final 256
- Bench runs: baseline full, final full, bf16 fallback omoe-only; one interrupted final bench attempt after the first 4k try was discarded

## Verdict
Accepted for this branch. The default graph decode path (`fp8` + top4 bf16 repair) clears `gate_qwen35 128`, passes `gate_qwen35 256`, keeps prompt throughput within the guardrail, and lifts gen_tps by at least 1.05x at both 4k and 8k versus the bf16 graph baseline.

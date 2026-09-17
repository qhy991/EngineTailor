# RESULT — Qwen3-4B / B200 prefill TTFT: bucketed CUDA-graph prefill

**Verdict: WIN.** Captured fixed-length `GraphDecoder.prefill` buckets as CUDA
graphs after the existing fused `forward_prefill` path. The graph writes KV
directly into the decoder buffers through a KVCache-shaped view, so steady-state
replay avoids the eager launch stream and the post-prefill DtoD KV mirror copies.

## Acceptance

Commands used the task environment:
`ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`, conda env `sglang`.

| check | result |
|---|---|
| `python -m omoe.smoke` before edits | SMOKE PASS |
| `python -m omoe.smoke` after edits | SMOKE PASS |
| `python -m omoe.gate 128` | GATE PASS, top-1 128/128 = 100.0% |
| decode floor | 2.79 -> 2.80 ms/tok, +0.4% (within 3% limit) |
| Paris / batch / prefix regressions | PASS / PASS / PASS |
| `python -m omoe.gate --negative-control` | CONTROL PASS, broken kernel rejected at 18/128 = 14.1% |

## Prefill Metric

`python -m omoe.time_prefill` now warms capture before timing; graph rows are
replay-only median-of-5 wall times.

| prompt | task baseline ms | eager fused ms (`ANE_PREFILL_EAGER=1`) | graph replay ms | speedup vs eager | speedup vs task baseline |
|---:|---:|---:|---:|---:|---:|
| 64 | 15.614 | 15.356 | **3.790** | **4.05x** | **4.12x** |
| 128 | 15.818 | 15.540 | **4.245** | **3.66x** | **3.73x** |
| 256 | 15.507 | 15.501 | **5.000** | **3.10x** | **3.10x** |

The 64-token target was <=12.0 ms for >=1.30x; this run lands at 3.790 ms.
128/256 improve by the same mechanism and exceed the requested relative bar.

Oracle comparison through the same call site:

| prompt | oracle `ANE_PREFILL_ORACLE=1` ms | graph replay ms | speedup |
|---:|---:|---:|---:|
| 64 | 25.032 | 3.790 | 6.60x |
| 128 | 25.032 | 4.245 | 5.90x |
| 256 | 25.069 | 5.000 | 5.01x |

## Evidence and Candidates

Baseline fused prefill was already using FlashInfer norm/add-norm/RoPE. The
remaining issue was launch overhead around the path:

| path @128 | device kernels / prefill | GPU-busy ms |
|---|---:|---:|
| oracle `forward` | 2286 | 9.132 |
| fused `forward_prefill` | 941 | 4.784 |
| full `GraphDecoder.prefill` before graph capture | 1813 | 5.020 |

The full decoder path had more launches than raw `forward_prefill` because it
mirrored KV from a temporary cache into graph decode buffers after prefill. The
captured path uses `_StaticKVCache` over those buffers, removing the mirror and
submitting the prefill body as one replay.

Candidate ledger:

| candidate | result | deciding numbers |
|---|---|---|
| Existing fused `forward_prefill` | KEPT baseline | 15.356 / 15.540 / 15.501 ms @64/128/256; GATE PASS before task at 2.79 ms/tok |
| Norm fallback (`ANE_NORM_BACKEND=reference`) | REJECTED | 23.852 / 24.188 / 24.559 ms; confirms FlashInfer norm path fires |
| RoPE fallback (`ANE_ROPE_BACKEND=reference`) | REJECTED | 18.812 / 18.265 / 18.196 ms; confirms fused RoPE path fires |
| Bucketed CUDA-graph prefill | WINNER | 3.790 / 4.245 / 5.000 ms; GATE PASS, decode 2.80 ms/tok |

## SGLang Anchor

Required anchor command:
`python -m sglang.benchmark.one_batch --model-path "$ANE_MODEL_DIR" --batch-size 1 --input-len 64 --output-len 256 --dtype bfloat16 --mem-fraction-static 0.5`

| stack | prefill | decode | total |
|---|---:|---:|---:|
| SGLang one_batch | 6.786 ms, 9430.9 tok/s | 3.093 ms/tok, 323.3 tok/s | 0.797 s, 401.3 tok/s |

## Files Touched

- `omoe/graph_decode.py` — added fixed-length graph prefill replay, `_StaticKVCache`, and `ANE_PREFILL_EAGER=1` fallback.
- `omoe/time_prefill.py` — clarified replay-only timing contract and labels graph/eager/oracle paths.
- `recipes/prefill-bucket-graph-capture.md` and `recipes/INDEX.md` — draft transferable lesson.
- `docs/progress.jsonl` and `docs/PROGRESS.md` — appended `scripts/bench_progress.sh --omoe-only --note qwen3-4b-b200-prefill-ttft` row.

Oracle `Qwen3.forward` and judges were not edited.

## Recipes Consulted

- `rmsnorm-fused-kernel-substitution` — HELD; fused norm remained essential.
- `residual-add-norm-fusion` — HELD as prerequisite but not sufficient; launch gap remained outside the fused kernels.
- `sdpa-layout-dispatch` — HELD as a caution; attention stayed on measured sdpa path.
- `prefill-bucket-graph-capture` — DRAFTED from this run.

## Cost

- Wall clock: about 64 minutes from `.task-started` to final report and progress row.
- Candidates: 4 families (status quo eager fused, norm fallback, RoPE fallback, bucketed graph prefill).
- Gate runs: 6 in this task window (baseline gate, final gate, negative control, plus 3 `bench_progress --omoe-only` rows).

TASK-DONE qwen3-4b-b200-prefill-ttft

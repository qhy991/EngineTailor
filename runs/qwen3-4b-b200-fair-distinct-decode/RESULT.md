# RESULT — Qwen3-4B / B200 fair distinct-prompt batched decode

**Verdict: STOP / no accepted WIN.** The branch preserves the interrupted WIP
and adds a task-local distinct-prompt benchmark plus re-scoreable variants, but
the best measured distinct B=64 rows still miss `TASK.md` thresholds. No
identical-prompt number is claimed as success.

## Recipes consulted

- `attention-decode-kernel-swap` — ANTI mostly held: FlashInfer decode remained
  slower in this CUDA-graph batched path despite long-KV attention share.
- `projection-weight-fusion` — already merged baseline context; further
  `torch-out` GEMM allocation reuse did not improve B=64 distinct e2e.
- `prefill-bucket-graph-capture` — not the bottleneck for the measured decode
  metric; useful only as background because timing excludes prefill.

## Fair distinct baselines and proofs

Command shape: `CUDA_VISIBLE_DEVICES=1`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, conda `sglang`, `python scratch/bench_distinct_decode.py --batch 1,16,64 --shape 64:256,2048:64 --repeats 3 --warmup 1 --seed 20260715`.

| B | input:output | ms/step | tok/s | proof |
|---:|---:|---:|---:|---|
| 1 | 64:256 | 2.667 | 375.0 | distinct=True, identical_batch=False |
| 1 | 2048:64 | 2.772 | 360.7 | distinct=True, identical_batch=False |
| 16 | 64:256 | 3.133 | 5106.5 | distinct=True, identical_batch=False |
| 16 | 2048:64 | 3.777 | 4236.3 | distinct=True, identical_batch=False |
| 64 | 64:256 | 3.610 | 17727.0 | distinct=True, identical_batch=False, buckets=8 |
| 64 | 2048:64 | 6.349 | 10080.8 | distinct=True, identical_batch=False |

Task audit anchors from `TASK.md`: B=64 short target <=3.55 ms, B=64 long target
<=6.10 ms; B=16 and B=1 no-regression budgets are satisfied by the measured
default path, but B=64 is not.

Wall ledger on B=64 showed this is captured GPU graph work, not host overhead:

| B | input:output | full step | graph replay | host gap |
|---:|---:|---:|---:|---:|
| 64 | 64:256 | 3.614 | 3.707 | -0.093 |
| 64 | 2048:64 | 6.347 | 6.344 | 0.003 |

## Candidates

| candidate | B=64 64:256 | B=64 2048:64 | verdict |
|---|---:|---:|---|
| default WIP uniform-index + auto buckets | 3.610 | 6.349 | PARTIAL, misses 3.55/6.10 |
| buckets off | 3.704 | 6.348 | REJECTED; short regresses |
| exact decode buckets (`ANE_DECODE_EXACT=1`) | 3.560 | 6.270 | PARTIAL; best short/long partial, still misses both thresholds and expensive capture |
| FlashInfer attention (`ANE_ATTN_BACKEND=flashinfer`) | 4.041 | 6.762 | REJECTED; regresses both rows |
| batched `torch-out` buffers (`ANE_GEMM_BACKEND=torch-out`) | 3.622 | 6.354 | REJECTED/KEPT opt-in; flat/regresses |
| exact buckets + earlier `torch-out` partial | 3.564 | 6.271 | REJECTED; same miss, not better than exact buckets |

All timing rows above used seeded distinct prompts and reported
`identical_batch=False`; the proven-identical fast path did not engage.

## Files changed

- `scratch/bench_distinct_decode.py` — task-local distinct-prompt measurement
  helper, now runnable directly from the repo.
- `omoe/graph_decode.py` / existing WIP commit — uniform-index decode for
  fixed-length distinct batches and exact-bucket probes preserved.
- `omoe/model.py` — kept opt-in batched `torch-out` buffer variant with VERDICT;
  default path unchanged.

## Verification

- `python -m omoe.smoke` — PASS after final code edit.
- `python -m omoe.gate 128` — GATE PASS, top-1 128/128 = 100.0%, graph decode
  2.78 ms/tok median of 5 (min 2.78 / max 2.79), 359.3 tok/s.
- `python -m omoe.gate --negative-control` — CONTROL PASS, broken kernel
  correctly rejected at 18/128 = 14.1% top-1.

## Cost and finish

- `.task-started`: 2026-07-15T07:14:03Z.
- Candidates tried: default WIP, buckets off, exact buckets, FlashInfer decode,
  batched `torch-out`, exact+`torch-out` interaction.
- Outcome: STOP, no WIN. Do not merge as a performance win; keep variants for
  future re-score.

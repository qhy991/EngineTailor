# TASK: FP8 fairness anchors — omoe vs SGLang dual scoreboard — Qwen3-4B / B200

> Prior wins (batched-prefill-fp8, pp-absolute-fp8) used **omoe fp8** vs **SGLang
> bf16**. Reviewers will ask whether the gap is “algorithm” or “quantization”.
> This task adds the missing **SGLang fp8** anchor and publishes two boards:
> **Fair (bf16 vs bf16)** and **Best-of (fp8 vs fp8)**.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main** (includes merged batched-prefill-fp8).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Primary deliverable: `runs/fp8-fairness/<ts>/RESULT.md` with both scoreboards.
- Cells (prefill wall, median):
  - B=16, T=128 / 512
  - B=64, T=128
  - B=1, T=4096 / 8192 (long prefill; fair board for pp story)
- Four configs per cell:
  1. omoe bf16 (default)
  2. omoe fp8 (`ANE_PREFILL_GEMM=fp8`)
  3. SGLang bf16 (`measure_sglang.py`, dtype=bfloat16)
  4. SGLang fp8 (`measure_sglang.py --quantization fp8`, same checkpoint)
- WIN criteria:
  - **Fair board** documents omoe bf16 vs SGLang bf16 (no regression vs prior ledger).
  - **Best-of board** documents omoe fp8 vs SGLang fp8 with same methodology.
  - If omoe fp8 still ahead on B16×512 after SGLang fp8, claim stands on **quant parity**.
  - If omoe fp8 only wins vs SGLang bf16 but loses to SGLang fp8, downgrade claim to
    “mixed-precision engineering” not “beats production fp8”.

## 2. Ground rules
- Use `scripts/bench_fp8_fairness.sh` (do not hand-roll divergent shapes).
- SGLang: `sglang.benchmark.one_batch`, `prefill_latency`, mem-fraction-static=0.5,
  output-len=8 (same as batched-prefill-fp8 anchor).
- omoe: `scratch/bench_batched_prefill.py`, repeats=5, warmup=3, distinct prompts.
- Do **not** merge SGLang fp8 as omoe default; this is measurement-only unless WIN
  on best-of board AND gate-green.
- Exclusive GPU; record SGLang version + git sha in RESULT.

## 3. Loop
1. Run full fairness script → inspect RESULT.md.
2. If SGLang fp8 fails to load / OOM: try mem-fraction 0.45, document blocker.
3. Optional: `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` if not already green.
4. Append one-line summary to EXPERIENCE.md (measurement-only unless code change).

## 4. Done
`runs/fp8-fairness/*/RESULT.md`, commit script/task changes if any, print
`TASK-DONE qwen3-4b-b200-fp8-fair-anchors`.

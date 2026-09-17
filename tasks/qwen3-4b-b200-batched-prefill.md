# TASK: Batched prefill (B>1) — close vs SGLang on B200

> Campaign follow-up after PP/TG@4k/8k (`docs/CAMPAIGN-2026-07-17-pp-tg-4k8k.md`).
> omoe prefill for B>1 is still largely sequential/eager; SGLang wins batched
> prefill cells. Optimize **true batched prefill** without regressing B=1 graph
> prefill or decode gate.

## 1. Target (fixed)
- Model: Qwen/Qwen3-4B bf16, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware: 1x NVIDIA B200, **exclusive** GPU + `flock /tmp/ane-b200-gpu-$N.lock`
- Primary shapes (median-of-5 wall TTFT / prefill ms, distinct prompts OK):
  - `B=16, prompt=128`
  - `B=16, prompt=512`
  - `B=64, prompt=128` (stretch if time)
- Success (WIN requires all):
  1. On each primary shape: omoe ≤ SGLang same-day same-GPU
     (`--engine both` or paired `time_prefill` / SGLang one_batch prefill).
  2. B=1 graph prefill @64/128/256 does not regress >3% vs current main.
  3. `python -m omoe.gate 128` → GATE PASS; decode ms/tok regress ≤3%.
  4. Negative-control still convicts.
- Out of scope: weight quant; multi-GPU; pretending B=1 wins count as batched WIN.

## 2. Ground rules
- Work only in this worktree. Never edit the reference oracle.
- REUSE: FlashInfer / sgl-kernel / existing `forward_prefill` / graph buckets
  before writing new kernels.
- Prefer extending bucketed graph prefill to **batched** capture or a true
  batched fused prefill path over host-side B sequential loops.
- Exclusive GPU; paste environment manifest into RESULT.md.

## 3. Loop
1. Baseline omoe vs SGLang on primary shapes → table in RESULT.md.
2. Profile where batched prefill wall goes (per-row loop? attn? GEMM?).
3. One candidate → smoke → gate → batched scoreboard → keep/discard.
4. STOP with closed roofline if residual is out of scope.

## 4. Done
Write `RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-batched-prefill`.

# TASK: Absolute PP@4k/8k vs SGLang — reopen with fp8 / tighter fusion — Qwen3-4B / B200

> Prior `pp-tg-4k8k` cut PP −18–20% and closed most of the gap (now ~3% @4k /
> ~7% @8k behind SGLang) under a **roofline WIN**: GEMM+attn already at B200
> peak on bf16 cuBLAS/cudnn. RESULT explicitly named the next lever:
> **fp8 weight quant** (moves the GEMM roofline) or deeper non-GEMM fusion.
> User re-opens this absolute-beat cell.

## 1. Target (fixed)
- Model: Qwen/Qwen3-4B, start from **integrated** pp-tg `forward_prefill`
  (commits `01e4828` + friends). Weights path `ANE_MODEL_DIR=.../Qwen3-4B`.
- Hardware: 1× B200 exclusive + flock.
- Harness (mandatory):
  ```bash
  python -m omoe.bench_pp_tg --engine both --depths 4096,8192 --n-gen 128 \
    --repeats 5 --warmup 2 --json
  ```
- WIN (all):
  1. **PP@4096 and PP@8192**: omoe ≤ SGLang same-day median-of-5 (absolute,
     not roofline-excuse).
  2. TG@4k/8k no regress >2% vs post-pp-tg baseline (~2.84 / ~2.97 ms/step).
  3. `python -m omoe.gate 128` GATE PASS; short prefill B=1 not regress >3%.
- Allowed new scope (previously out of scope — now in): **opt-in fp8 / NVFP4 /
  weight-only quant** behind env flag; must keep bf16 path correct and default
  gate-green. Deeper fused epilogues OK if reuse-first fails with numbers.
- Out of scope: multi-GPU; changing the teacher-forced oracle.

## 2. Ground rules
- Work only in this worktree. Start by ensuring pp-tg + batched-prefill +
  fair-v2 commits are present (cherry-pick `01e4828`, `853f8be`, `eaef8dd` if
  missing).
- Never edit reference oracle `forward` / gate judges.
- Every fp8/quant path: correctness via gate (≥98% top-1) before claiming PP.
- Keep rejects with VERDICT docstrings; document MFU / bitwidth.

## 3. Loop
1. Remeasure bf16 baseline PP/TG@4k/8k vs SGLang (after cherry-picks).
2. Prototype opt-in quant/fp8 GEMM path → gate → PP scoreboard.
3. If still behind: profile residual (still GEMM? fused tail?) → one more
   fusion candidate or STOP with updated roofline under the new bitwidth.
4. Default shipping path: prefer auto-dispatch best-of (bf16 vs quant) if both
   gate-pass; document env overrides.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-pp-absolute-fp8`.

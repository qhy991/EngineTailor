# TASK: Board-B SGLang decode kernel-diff — Qwen3.5-2B / RTX 5070

> **CLOSED (2026-07-22).** Board B ~1% @4k; archive `runs/qwen35-2b-rtx5070-sglang-decode-diff/`. Next: cutedsl-gdn.
>

> Close the **attribution** hole for the ~4–6% gen gap vs SGLang fp8.
> B200 showed SGLang’s advantage was **kernel choice**, not a mysterious
> megakernel (`runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md`).
> Do the same for Qwen3.5 hybrid decode on sm_120: name the kernels that own
> the residual ms, then DISPATCH only source-grounded ports (or STOP if the
> gap is irreducible HBM / unavailable APIs).

## 1. Target (fixed)
- Model / HW / flock / env / gate: same as next-survey sibling.
- Primary WIN (measurement):
  1. Same-session Board B: omoe graph (default fp8 lm_head+top4+dot) vs
     SGLang `--quantization fp8` gen@4k and @8k (or document SGLang unblock).
  2. Profiler / Nsight / Kineto attribution of the delta (top kernels both
     stacks). Map to transferable ports (SGL JIT rope/store, fused quant
     epilogue, etc.) **or** prove residual is weight-bandwidth with no
     library port on this hybrid model.
  3. Ranked DISPATCH list for follow-on tasks (may reinforce or replace
     `decode-body-bytes`).
- Out of scope: implementing the ports in this arm (survey/diff only);
  bf16 GEMV remaps; oracle edits.

## 2. Ground rules
- Dual scoreboard only. Cite B200 opt-survey transfer table; mark each row
  applicable / N/A for GDN layers.
- Prefer reuse of existing omoe SGLang bench scripts if present
  (`measure_sglang.py`, fair-decode archives).
- If SGLang cannot load Qwen3.5-2B fp8 on 8GB, STOP with setup ledger — still
  a valid outcome.

## 3. Loop
1. Tip omoe alone numbers.
2. SGLang alone numbers (unload between).
3. Kernel diff writeup + DISPATCH/STOP table.
4. RESULT.md, commit, `TASK-DONE qwen35-2b-rtx5070-sglang-decode-diff`.

## 4. Done
Orchestrator curates which DISPATCH arm to spawn.

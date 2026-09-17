# TASK: Post-megakernel decode next-lever survey — Qwen3.5-2B / RTX 5070

> **CLOSED (2026-07-20).** Survey done; archive `runs/qwen35-2b-rtx5070-decode-next-survey/`. Next: `decode-body-bytes`.
>

> bf16 GEMV / megakernel arms are closed (`decode-m1-gemv-vs-e2e-hbm` ANTI;
> custom-gemv e2e 1.012×). Board B still ~4–6% behind SGLang fp8 on gen.
> This arm is **measurement + ranked plan only** — no engine win required.
> Output decides which of `decode-body-bytes` / `sglang-decode-diff` / STOP-all
> to spawn next.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **current `main`** (merged tip with B200 SGL-prelude).
- Hardware: 1× RTX 5070 Laptop 8GB WSL2. **Exclusive GPU:**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, keep `nvidia-cutlass-dsl==4.5.3`.
  Acceptance: `python -m omoe.gate_qwen35` (not `omoe.gate`).
- Primary WIN (survey WIN):
  1. Fresh tip numbers: gate128 + omoe gen@4k/8k + **Board B** vs SGLang
     `--quantization fp8` if SGLang can run on this box; else cite last fair
     board and mark hole.
  2. Corrected GPU-busy buckets @4k (reuse
     `scratch/profile_qwen35_decode_lmhead.py`) — confirm gemm still ≳80%.
  3. Ranked next-lever table with DISPATCH / WAIT / STOP, citing recipes
     `decode-m1-gemv-vs-e2e-hbm`, `selective-lm-head-fp8-decode`,
     `decode-body-fp8-layer-mask`, and B200
     `runs/qwen3-4b-b200-opt-survey/RESULT.md` (what transfers / what does not
     on hybrid GDN + sm_120).
- Out of scope: shipping engine changes; reopening Triton/FlashInfer bf16 GEMV
  maps as the primary bet; Ollama F16 absolute claims; oracle edits.

## 2. Ground rules
- Work only in this worktree. Unload Ollama before omoe GPU work.
- Dual scoreboard hygiene: Board B peer = SGLang fp8.
- If @8k thrash (`make_resident -12`), prefer @4k + explicit note.
- Consult B200 SGL rope_store merge only as **transfer hypothesis** for
  Qwen3.5 full-attn layers — do not assume prefill prelude APIs exist for GDN.

## 3. Loop
1. Tip smoke + gate128 control.
2. Profile + optional SGLang Board B (or document why unavailable).
3. Write go/no-go for sibling task cards; STOP-list known losers.
4. RESULT.md + commit + `TASK-DONE qwen35-2b-rtx5070-decode-next-survey`.

## 4. Done
No recipe unless a new transferable mechanism appears; otherwise EXPERIENCE line
only after orchestrator archive.

# TASK: Survey next optimization levers — Qwen3-4B / B200 (evidence-bound)

> **Not** an open exploration. You are a planning agent: ingest the evidence
> pack below, produce a **ranked next-move plan** and draft 0–3 concrete
> `tasks/*.md` proposals. Prefer reuse over invention. Do **not** claim a
> latency WIN; measurement is only allowed to fill a named evidence hole.

## 1. Target (fixed)
- Model / HW: Qwen3-4B on 1× B200; env `conda activate sglang`,
  `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`.
- Deliverable: `RESULT.md` = survey report (see §6). Optional: draft task
  files under `tasks/` (not spawned by you).
- Success: a ranked lever table the orchestrator can dispatch tomorrow, with
  each row citing **measured evidence** (file + number), not vibes.
- Out of scope: merging to main; rewriting attention from scratch; inventing
  CUTLASS fused-epilogue GEMMs unless evidence says tier-1 cannot close the gap;
  claiming absolute SGLang wins from mixed-precision boards.

## 2. Mandatory evidence pack (read first, cite in RESULT)
1. `runs/profile/qwen3-4b-b200/tip-20260718/BOTTLENECK-REPORT.md` — tip walls +
   **§5 SGLang kernel diff** (decisive: SGLang has no megakernel; 4 kernel gaps).
2. `runs/fp8-fairness/20260717T123147Z-omoe-rerun/RESULT.md` — dual scoreboard.
3. STOP/ACCEPT archives:
   - `runs/qwen3-4b-b200-fp8-gemm-backend/RESULT.md` (STOP)
   - `runs/qwen3-4b-b200-fair-bf16-prefill/RESULT.md` (STOP)
   - `runs/qwen3-4b-b200-fp8-epilogue-fuse/RESULT.md` (STOP, latency yes / gate no)
   - branch `task/qwen3-4b-b200-fp8-epilogue-numerics` RESULT (ACCEPTED: batched
     fuse gate-green, B16×512 ~44.7→41.9 ms) — read via
     `git show task/qwen3-4b-b200-fp8-epilogue-numerics:RESULT.md` if present,
     else worktree `$HOME/ane-qwen3-4b-b200-fp8-epilogue-numerics/RESULT.md`.
4. `EXPERIENCE.md` last ~20 qwen3-4b/b200 lines; `recipes/INDEX.md` for op-class.
5. In-flight: `task/qwen3-4b-b200-bf16-nongemm-megakernel` (shopping list:
   fused_qknorm_warp, store_kvcache-style write, merged-qkv if strided OK,
   faster act_and_mul). Do not duplicate that work — plan **around** it.

## 3. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn` / judges.
- Dual scoreboard hygiene: Fair = bf16↔bf16; Best-of = fp8↔fp8. Never mix.
- Known LOSERS (default-skip unless preconditions flipped): fp8 GEMM backend
  swap; merged single-kernel qk_norm_rope on prefill k; flashinfer ragged
  prefill attn vs cudnn SDPA; blind megakernel/CUTLASS epilogue GEMM.
- GPU: only for **named holes** (e.g. SGLang fp8 B16×512 kernel profile if
  missing). Use `flock /tmp/ane-b200-gpu-$N.lock` and prefer GPU 2/3.
  Cap: ≤2 profile/bench sessions. No optimization coding beyond tiny probes.

## 4. Analysis questions (answer all)
1. After merging fp8-epilogue-numerics, what is the **remaining** best-of gap
   at B16×512 (~41.9 vs SGLang ~39.5)? Which kernels likely own the 2+ ms?
2. Which of the bf16 shopping-list items are still open, done, or contradicted
   by the in-flight worker? What is the residual if all four land?
3. Is there any lever outside the shopping list with ≥2 ms expected value
   (decode fair board? B=1 PP@4k/8k? lm_head? graph capture?) worth a task?
4. What should be **STOP / do-not-dispatch** for the next week?
5. Propose 0–3 next tasks with: slug, board (fair/best-of), primary metric +
   bar, 3 reuse-first candidates, reopen/STOP criteria, estimated GPU hours.

## 5. Optional measurement (only if needed)
- SGLang fp8 prefill profile B16×512 (`measure_sglang.py --quantization fp8`
  + `--profile --profile-stage prefill`) → append a short kernel table to
  RESULT if it changes ranking. Skip if you can argue from bf16 homology.

## 6. Report (`RESULT.md`)
- Executive verdict: top 3 next moves (1 sentence each).
- Ranked lever table: lever | board | expected ms | evidence | risk | suggest
  (DISPATCH / WAIT-ON-INFLIGHT / STOP).
- Evidence holes filled (or “none”).
- Draft task paths if written.
- Cost: wall time, GPU sessions used.
- Print `TASK-DONE qwen3-4b-b200-opt-survey` when committed.

## 7. Environment
- `conda activate sglang`; torch/cuda on B200. Analysis-first; GPU optional.

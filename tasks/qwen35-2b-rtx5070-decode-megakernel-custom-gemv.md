# TASK: Custom persistent M=1 GEMV megakernel — Qwen3.5-2B / RTX 5070

> **CLOSED / STOP (2026-07-19).** Triton M=1 wins, e2e 1.012×. Engine not merged.
> Archive: `runs/qwen35-2b-rtx5070-decode-megakernel-custom-gemv/`.
> Recipe: `decode-m1-gemv-vs-e2e-hbm` (ANTI).
>

> Prior arms closed the **library** path: FlashInfer `mm_bf16` role maps won
> locally (`mlp.down` 2.50×) but e2e ≤1.005×
> (`runs/qwen35-2b-rtx5070-decode-persistent-gemv/`). Survey still says the only
> ≥80% bucket is body GEMV — and the **largest** role `mlp.gate_up` (~0.145 ms)
> got only **1.014×** from library backends. This arm writes a **custom**
> Triton/CUDA (or Cutlass DSL) persistent / specialized M=1 GEMV aimed at that
> weight stream — not epilogue fusion, not layer megakernels (NO-GO).

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **current `main`** (≥ `7ba63b7`).
- Hardware: 1× RTX 5070 Laptop 8GB WSL2. **Exclusive GPU:**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`. Keep `nvidia-cutlass-dsl==4.5.3`.
  Acceptance: `python -m omoe.gate_qwen35` (not `omoe.gate`).
- Priors (do not re-run as the goal):
  - Survey: `runs/qwen35-2b-rtx5070-decode-megakernel-survey/` — layer/epilogue NO-GO.
  - Library maps STOP: `runs/qwen35-2b-rtx5070-decode-persistent-gemv/`.
  - Optional compose/FlashInfer env knobs already on main — default OFF; not this goal.
- Primary WIN (any):
  1. Graph-capturable custom GEMV (opt-in env) where **at least one large role**
     (`mlp.gate_up` preferred; else `mlp.down` / large GDN/attn proj by byte
     share) shows M=1 ≥ **1.15×** vs tip `torch.nn.functional.linear` **and**
     same-session e2e gen ≥ **1.03×** @4k or @8k with gate128 PASS +
     `--negative-control` (+256 if lossy) → ship default-OFF env
     (`ANE_QWEN35_DECODE_CUSTOM_GEMV=…` / role map).
  2. Or STOP with a closed ledger: custom kernel ≤1.10× M=1 on gate_up **or**
     M=1 win but e2e ≤1.02× — mechanism note (already at HBM floor / occupancy /
     graph overhead). Success if it honestly kills greenfield GEMV on this box.
- Out of scope: whole-model MegaQwen grid sync; layer/epilogue megakernels;
  re-promoting library-only FlashInfer maps from the STOP arm; host-gated
  repair; oracle `forward`/`_full_attn`/`_gdn`; Ollama F16 absolute claims.

## 2. Ground rules
- Work only in this worktree. Graph path only (`_decode_linear_static` /
  `_mlp_static` portfolio). Keep losers as named VERDICT variants.
- **Prove M=1 first** under mini CUDA-graph replay (cuda events), not eager
  Python timing. Shape = real Qwen3.5-2B weights (M=1, exact N/K).
- Prefer Cutlass DSL 4.5.3 / Triton with constexpr dims; must capture under
  `GraphDecoderQwen35` (no host sync inside the replay path).
- Do **not** spend the arm on `mlp.down` library maps again unless the custom
  kernel also covers `mlp.gate_up` (the library miss).
- Recipes: survey RESULT; `qk-norm-rope-fusion-under-graph` (held); B300
  full-model int8 decode ANTI; `decode-gemm-flashinfer-tail`.
- Helpers: `scratch/bench_qwen35_decode_gemm_flashinfer.py`,
  `scratch/profile_qwen35_decode_lmhead.py`, `scratch/count_qwen35_launches.py`.
- Unload Ollama before GPU work. @8k thrash → @4k + note.
- Smoke before/after edits.

## 3. Loop
1. Tip control: smoke + gate128 + short e2e @4k.
2. Reconfirm M=1 table: torch vs best library on `mlp.gate_up` / `mlp.down`
   (expect gate_up ~flat, down ~2× — cite prior RESULT if reproduced).
3. Implement **one** custom kernel candidate for `mlp.gate_up` (or fused
   gate+up single weight read if that is the residency bet).
4. Isolation numerics vs torch linear; M=1 speedup under graph replay.
5. Wire opt-in → gate + control → e2e. If miss: one pivot (e.g. `mlp.down`
   custom, or different tiling) **or** STOP.
6. No third greenfield rewrite — ledger and done.

## 4. Done
`RESULT.md`, commit, `TASK-DONE qwen35-2b-rtx5070-decode-megakernel-custom-gemv`.
Draft recipe only if a transferable sm_120 M=1 GEMV mechanism appears.

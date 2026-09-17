# TASK: Persistent / backend M=1 body GEMV — Qwen3.5-2B / RTX 5070

> **CLOSED / STOP (2026-07-19).** Worker `67a4355` measured STOP — M=1 wins, no ≥1.03× e2e. Engine **not merged**. Archive: `runs/qwen35-2b-rtx5070-decode-persistent-gemv/`.
>

> Megakernel survey (`runs/qwen35-2b-rtx5070-decode-megakernel-survey/`) ranked
> this as the **only GO** arm: corrected GPU-busy is still **~84% gemm/fp8**,
> dominated by body `gemvx` (~8–10 ms/tok) + fp8 `lm_head` (~1.5–1.8 ms). Layer /
> epilogue megakernels are NO-GO under CUDA Graph. Attack the **weight stream**
> with library-first M=1 GEMV backends, persistence, or selective bitwidth —
> not activation fusion.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **current `main`** (includes survey archive +
  profile/count helpers).
- Hardware: 1× RTX 5070 Laptop 8GB WSL2. **Exclusive GPU:**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`. Keep `nvidia-cutlass-dsl==4.5.3`.
  Acceptance: `python -m omoe.gate_qwen35` (not `omoe.gate`).
- Baseline (survey tip, same box): wall ~**83.0 / 80.3** gen t/s @4k/8k
  (12.04 / 12.45 ms/tok); gate128 127/128, ~12.37 ms/tok. Re-measure tip
  control in-session before claiming speedups.
- Primary WIN (any):
  1. Opt-in graph decode path where **body** M=1 GEMV (one or more roles) uses
     a better backend / persistent kernel / selective bitwidth, with
     `gate_qwen35 128` PASS + `--negative-control` (+ `256` if lossy) **and**
     same-session e2e gen ≥ **1.03×** vs tip default @4k **or** @8k → ship
     env (e.g. `ANE_QWEN35_DECODE_GEMV_BACKEND=…` / role map; **default OFF**
     unless both depths win and gate green).
  2. Or STOP with an honest M=1 scoreboard: every probed backend/role &lt;1.10×
     or e2e ≤1.02× / gate-fail — success if the ledger closes the arm.
- Out of scope:
  - Layer / MLP **activation** megakernels (survey NO-GO).
  - Re-default-on all-layer `mlp_gate_up` / `mlp_down` fp8 (gate history).
  - Host-gated lm_head repair (`REPAIR_MAX_TOP1`).
  - Whole-model cooperative MegaQwen grid.
  - Oracle `forward` / `_full_attn` / `_gdn`.
  - Ollama F16 as absolute (Board B = SGLang fp8).

## 2. Ground rules
- Work only in this worktree. Graph path only
  (`_decode_linear_static` / `_mlp_static` / projections — extend existing
  portfolio knobs; do not rewrite oracle).
- **Library-first scoreboard before greenfield CUDA.** Try in order; skip with
  note if missing on sm_120:
  1. Existing portfolio: `ANE_QWEN35_DECODE_GEMM_BACKEND` FlashInfer maps,
     compose fp8 layer-masks — only as baselines, not the goal.
  2. Torch / cuBLASLt / TinyGEMM / FlashInfer `mm_bf16` role microbench at
     **real** Qwen3.5-2B shapes (M=1, exact N/K per role).
  3. Cutlass DSL 4.5.3 persistent or specialized GEMV if a small harness wins
     ≥1.15× M=1 on a **large** role (prefer `mlp.gate_up`, `mlp.down`, big
     GDN/attn projections by byte share).
  4. At most **one** custom Triton/CUDA persistent GEMV candidate if (2)–(3)
     miss — fixed dims constexpr; must be graph-capturable.
- lm_head is already fp8+top4+dot; do not spend the arm re-tuning repair unless
  a body win is already in hand and repair becomes the new ≥5% tail.
- Recipes / priors: survey RESULT; `qk-norm-rope-fusion-under-graph` (held);
  `decode-body-fp8-layer-mask`; `decode-gemm-flashinfer-tail`;
  `selective-lm-head-fp8-decode`; B300 full-model int8 decode ANTI (only large
  roles sometimes win).
- Helpers: `scratch/profile_qwen35_decode_lmhead.py`,
  `scratch/count_qwen35_launches.py`,
  `scratch/bench_qwen35_decode_body_fp8.py` / flashinfer benches — extend.
- Unload Ollama before GPU work. @8k thrash → prefer @4k + explicit note.
- Smoke before/after edits.

## 3. Loop
1. flock → smoke → tip gate128 + short e2e @4k control.
2. Build / refresh M=1 role×backend table (ms and speedup vs torch linear).
3. Wire **one** ≥1.15× M=1 winner (or best ≥1.10× if nothing larger) behind
   env → gate + control → e2e @4k (and @8k if stable).
4. If no e2e ≥1.03×: STOP with table + mechanism (BW-bound cuBLAS already near
   floor / quant gate / graph overhead).
5. Keep losers as named VERDICT variants.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen35-2b-rtx5070-decode-persistent-gemv`.
Draft recipe only if a transferable M=1 GEMV mechanism appears.

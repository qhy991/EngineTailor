# TASK: Close decode body GEMV residual — Qwen3.5-2B / RTX 5070

> Post-dot re-profile (corrected buckets): **body bf16 GEMV dominates ~74%+** of
> GPU-busy; true lm_head top-k repair after `REPAIR=dot` is small; attn/gdn ≲3%.
> Board B still ~4–6% behind SGLang fp8. Prior arm `decode-body-fp8` already
> REJECTED default-on `mlp_gate_up` / `mlp_down` (gate <98%). This arm probes
> **remaining roles + any ≥1.15× M=1 reuse**, then ships **one** opt-in or STOP.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **origin/main** (includes archive `67f16dc` or newer).
- Hardware: 1× RTX 5070 Laptop 8GB WSL2. **Exclusive GPU:**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `CUDA_HOME=/usr/local/cuda`,
  `OLLAMA_HOST=127.0.0.1:11434`. Keep `nvidia-cutlass-dsl==4.5.3`.
  Acceptance: `python -m omoe.gate_qwen35` (not `omoe.gate`).
- Primary WIN (any):
  1. New role (not already rejected) with M=1 ≥ **1.15×** **and** e2e gen ≥
     **1.03×** @4k or @8k with `gate_qwen35 128` PASS + `--negative-control`
     (+ `256` if lossy) → ship **opt-in env** (default ON only if both depths
     improve and gate green).
  2. Or STOP after probing remaining roles (GDN projections, attn q/k/v if
     separate) with an honest microbench table — all <1.1× or gate-fail = success.
- **Do not re-default-on** `mlp_gate_up` / `mlp_down` / `attn.o` fp8 (EXPERIENCE
  rejects). Opt-in keep-only is OK if already on a prior branch tip, but not the
  goal of this task.
- Out of scope: host-gated lm_head repair (`REPAIR_MAX_TOP1`); attention kernel
  swap; oracle `forward`/`_full_attn`/`_gdn`; Ollama F16 absolute claims.

## 2. Ground rules
- Work only in this worktree.
- REUSE: `omoe/backends/fp8_gemm.py`, `scratch/bench_qwen35_decode_body_fp8.py`
  (extend for GDN roles), `scratch/profile_qwen35_decode_lmhead.py` (fixed
  buckets: `enable_3x` → `gemm/fp8`).
- Recipes: `selective-lm-head-fp8-decode`; archive
  `runs/qwen35-2b-rtx5070-decode-body-fp8/decode-body-fp8-top1-boundary.md`.
- Unload Ollama before GPU work. If @8k thrash (`make_resident -12`), prefer
  @4k + gate evidence with an explicit note.

## 3. Loop
1. flock → smoke → corrected profile @4k (confirm gemm dominates; repair small).
2. Extend M=1 microbench to GDN roles (`gdn_qkv/z/a/b/out` as applicable) +
   reconfirm prior mlp/attn.o numbers.
3. Wire **at most one** ≥1.15× role behind env → gate → e2e; else STOP + table.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen35-2b-rtx5070-decode-body-gemv`.

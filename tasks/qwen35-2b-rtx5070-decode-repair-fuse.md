# TASK: Fuse/slim lm_head top-k repair (post-dot) — Qwen3.5-2B / RTX 5070

> After Board B + `REPAIR=dot`, omoe is still ~4–6% behind SGLang fp8. Prior
> **linear** profile had repair/tail **18.8%** @4k; **dot has no fresh profile**.
> Re-profile default fp8+top4+dot, then ship **one** repair-path fuse/slim.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **origin/main** (`bc4c105` or newer).
- Hardware: 1× RTX 5070 Laptop 8GB (WSL2). **Exclusive GPU via**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `OLLAMA_HOST=127.0.0.1:11434`, `CUDA_HOME=/usr/local/cuda`.
  Keep `nvidia-cutlass-dsl==4.5.3`. Acceptance: `python -m omoe.gate_qwen35`
  (not `omoe.gate`).
- Primary WIN (any):
  1. ≥ **1.03×** gen_tps vs same-session tip control at 4k or 8k (`n_gen=128`), OR
  2. repair/tail GPU-busy share cut by ≥**30% relative** with e2e gen ≥ **1.02×**
     and gate PASS → ship default-on (keep `linear`/`dot` fallbacks).
  Plus always: `gate_qwen35 128` PASS + `--negative-control` after engine change;
  lossy → also `gate_qwen35 256`.
- Stretch: close Board-B gap vs last SGLang fp8 (~89.4/89.2) to ≤3%.
- Out of scope: body MLP/GDN fp8; attention swap; K=1; oracle edits; Ollama F16
  absolute claims; co-resident Ollama.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_full_attn` / `_gdn`.
- REUSE FIRST: `_lm_head_static` portfolio; `scratch/profile_qwen35_decode_lmhead.py`;
  recipe `selective-lm-head-fp8-decode`.
- Known LOSERS: pure fp8; TOPK=1; TOPK=2 (no board win); attention swaps.
- Unload Ollama (`keep_alive:0`) before benches. If WSL `make_resident -12`, cool
  VRAM and prefer @4k evidence with an explicit note.

## 3. Loop
1. flock → smoke → post-dot Kineto profile @4k → tip control bench @4k/8k.
2. ONE candidate (fused gather+dot / fewer launches / margin-gated skip) → smoke → gate → control → bench.
3. Else STOP with profile ledger (repair already <5% and no ≥1.03× path).

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen35-2b-rtx5070-decode-repair-fuse`.

# TASK: Body decode fp8 (one role, microbench-gated) — Qwen3.5-2B / RTX 5070

> Board B: omoe graph lm_head is already fp8+top4+dot; **body GEMVs still bf16**
> (~73% of prior GPU-busy). SGLang `--quantization fp8` quantizes more of the
> stack. Probe **decode M=1** fp8 per role; wire **at most one** role that wins.

## 1. Target (fixed)
- Model: Qwen/Qwen3.5-2B on **origin/main** (`bc4c105` or newer).
- Hardware: 1× RTX 5070 Laptop 8GB (WSL2). **Exclusive GPU via**
  `flock /tmp/ane-rtx5070-gpu.lock -c '…'` for every GPU command.
- Env: `conda activate ane`, `OLLAMA_HOST=127.0.0.1:11434`, `CUDA_HOME=/usr/local/cuda`.
  Keep `nvidia-cutlass-dsl==4.5.3`. Acceptance: `python -m omoe.gate_qwen35`.
- Primary WIN (any):
  1. Isolated M=1 microbench ≥ **1.15×** on a body role **and** e2e gen ≥ **1.03×**
     at 4k or 8k with gate PASS → ship behind `ANE_QWEN35_DECODE_*` env (default ON
     only if e2e wins; else opt-in).
  2. Or STOP after ≥3 roles probed with all M=1 <1.1× (honest ledger = success).
- Hard stops: any role with M=1 ≤1.0× must not be wired; prior **MLP M=1 fp8
  decode regressed** — re-measure, do not assume transfer from prefill.
- Plus: `gate_qwen35 128` + `256` + `--negative-control` if anything ships.
- Out of scope: rewriting lm_head repair (other arm); attention kernels; oracle;
  dual-resident bf16+fp8 weights (free/replace or single-copy); Ollama F16 claims.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_full_attn` / `_gdn`.
- REUSE: `omoe/backends/fp8_gemm.py`, prefill `_prepare_prefill_fp8_weights` patterns.
- VRAM: 8GB WSL — unload Ollama; avoid keeping full bf16+fp8 duplicates.
- EXPERIENCE losers: decode MLP fp8 0.52–0.60×; pure lm_head fp8 gate fail.

## 3. Loop
1. flock → smoke → tip control @4k/8k.
2. Microbench roles (priority): `mlp.down`, `mlp.gate_up`, `attn.o`, `gdn` projections
   — stop at first ≥1.15× candidate or after 3 fails.
3. Wire ONE winner → gate → e2e; else STOP with table.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen35-2b-rtx5070-decode-body-fp8`.

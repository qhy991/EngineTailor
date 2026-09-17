# TASK: Qwen3.5-2B / RTX 5070 decode throughput — flashinfer gemma RMSNorm

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`89db226`). Lever 4 of 7 — the single biggest win
            of the campaign.
- Metric:   gen@4k **62.8 → 67.1** t/s, gen@8k **57.4 → 61.3** t/s;
            gap vs ollama-F16 0.92 → **0.98** @4k (near parity), 0.88 → **0.94** @8k.
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts (84.4%).
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Collapse the ~6-op torch `gemma_rmsnorm` (fires at **49 sites/step** —
             2/layer × 24 + q_norm + k_norm on attn layers + final norm) into a
             single-kernel flashinfer gemma norm. These are occupancy-bound tiny
             kernels, so fusion recovers real GPU time EVEN under the CUDA graph
             (the graph hides launch gaps, not exec time).
- Candidate family (this task): **flashinfer `gemma_rmsnorm` substitution** in the
             graph paths (`gemma_rmsnorm_fast`).
- Out of scope: oracle `gemma_rmsnorm` / `forward` / `_full_attn`; other models.

## 2. Ground rules (non-negotiable)
- Graph path only: `forward_static`, `_full_attn_static` (q/k norm), final norm use
  `gemma_rmsnorm_fast`. Oracle `gemma_rmsnorm` stays untouched.
- Substitution must be byte-identical to the oracle formula (verify max abs err 0.0).
- Guard the flashinfer import (`HAVE_FI_NORM`), smoke must pass without it.
- Teacher-forced top-1 gate (≥98%) + negative control convicts.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke`; `python -m omoe.gate_qwen35 128` (+ `--negative-control`).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`.
- Kineto profile of `forward_static` to confirm the norm bucket size before wiring.
- FIRST record the post-GDN-recurrent baseline (62.8 / 57.4).

## 4. The loop (repeat per candidate)
1. Verify flashinfer `gemma_rmsnorm` is byte-identical, then swap the 3 static sites.
2. Measure gen@4k/8k vs baseline.
3. Verify GATE PASS + control convicts.
4. Keep or discard — log numbers.
5. Stop when the norm bucket is collapsed.

## 5. Option space (what shipped + rejected)
- SHIPPED: `gemma_rmsnorm_fast` = `flashinfer.norm.gemma_rmsnorm` (one launch,
  verified 0.0 err vs the torch expansion), used at all graph-path norm sites.
- REJECTED (recorded, reverted): folding the residual add into the norm via
  `gemma_fused_add_rmsnorm` hit **73 t/s** short-ctx BUT **GATE FAIL 125/128** —
  the fused kernel normalizes the fp32 (x+residual) sum while the oracle rounds
  `residual+h` to bf16 FIRST; ~1-ULP/site over 48 sites flips one argmax. Same
  faithful-vs-oracle precision boundary as the bf16-matmul reject. Not worth a
  custom bf16-rounding kernel for +2 t/s.

## 6. Report (write to RESULT.md) — summary
- Baseline: 62.8 / 57.4. Winner: flashinfer gemma norm → 67.1 / 61.3; gap vs ollama
  0.98 / 0.94. GATE PASS 126/128, Paris, control 84.4%. Add-fusion REJECTED (125/128).
- Files: `omoe/model_qwen35.py` (`gemma_rmsnorm_fast` + swap at 3 static sites,
  guarded import).
- Roofline note: GPU-busy ≈ 78% cuBLAS GEMV (irreducible bf16 weight bandwidth =
  ollama's F16 floor too) + tiny-kernel tail; this collapsed the norm slice of the tail.

## 7. Finish (completion protocol)
Done: merged to main (`89db226`); EXPERIENCE line recorded.

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.

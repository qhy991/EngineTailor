# TASK: Qwen3.5-2B / RTX 5070 decode throughput — fused GDN gated RMSNorm

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`4cf6498`). Lever 5 of 7 — first lever to EXCEED
            ollama at 4k.
- Metric:   gen@4k **67.1 → 67.7** t/s, gen@8k **61.3 → 62.4** t/s.
            Head-to-head **omoe 67.7 vs ollama 66.9 @4k → 1.01× (EXCEEDS)** (confirmed
            over 2 runs). @8k 62.4 vs 65.7 = 0.95× (still behind — full-attn cost
            scales with max_len; closed later by lever 6).
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts.
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Collapse the GDN output gated-RMSNorm — `rmsnorm_gated` expands to ~8
             torch ops and fires once per GDN layer (18 layers) — into ONE Triton
             kernel per layer.
- Candidate family (this task): **fused Triton `rmsnorm_gated`** (`fused_rmsnorm_gated`
             in `_gdn_static`).
- Out of scope: oracle `rmsnorm_gated` / `_gdn` / `forward`; other models.

## 2. Ground rules (non-negotiable)
- Graph path only (`_gdn_static`). Oracle `rmsnorm_gated` untouched.
- Byte-identical to the oracle (verify 0.0 err) — the gate holds the bf16-exactness
  line (see lever 4's add-fusion reject).
- Teacher-forced top-1 gate (≥98%) + negative control convicts.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke`; `python -m omoe.gate_qwen35 128` (+ `--negative-control`).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`
  (run at least twice for the near-parity @4k call).
- FIRST record the post-flashinfer-norm baseline (67.1 / 61.3).

## 4. The loop (repeat per candidate)
1. Micro-test `fused_rmsnorm_gated` vs `rmsnorm_gated` (0.0 err), then wire into `_gdn_static`.
2. Measure gen@4k/8k vs baseline.
3. Verify GATE PASS + control convicts.
4. Keep or discard — log numbers.
5. Stop when the GDN gated-norm is one kernel.

## 5. Option space (what shipped)
- `fused_rmsnorm_gated` (`omoe/ops/gdn_decode.py`): GDN gated RMSNorm (18 layers,
  ~8 torch ops each) → one Triton kernel/layer, verified byte-identical (0.0 err).

## 6. Report (write to RESULT.md) — summary
- Baseline: 67.1 / 61.3. Winner: fused gated-norm → 67.7 / 62.4. **@4k EXCEEDS ollama
  (67.7 vs 66.9, 1.01×, 2 runs); @8k 0.95× (open frontier → lever 6).** GATE PASS
  126/128, Paris, control convicts.
- Files: `omoe/ops/gdn_decode.py` (`fused_rmsnorm_gated`), `omoe/model_qwen35.py`
  (`_gdn_static`).
- Roofline note: @8k still trails because full-attn `.float()`s the whole KV buffer
  (scales with max_len) — the next lever's target.

## 7. Finish (completion protocol)
Done: merged to main (`4cf6498`); EXPERIENCE line recorded.

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.

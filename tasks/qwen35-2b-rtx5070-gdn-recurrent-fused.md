# TASK: Qwen3.5-2B / RTX 5070 decode throughput — Triton fused GDN recurrent step

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`e1e4d4e`). Lever 3 of 7 in the qwen3.5-2b/rtx5070
            decode campaign.
- Metric:   gen@4k **61.7 → 62.8** t/s, gen@8k 57.7 → 57.4 t/s (≈flat at depth);
            short-ctx gate decode **67.1** t/s (large win when the graph hasn't
            already collapsed launch overhead). gap vs ollama 0.92 / 0.88 (unchanged).
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts (85.9%).
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Collapse the per-token Gated-DeltaNet recurrence — a chain of ~8 torch
             ops advancing SSM state — into a SINGLE Triton launch that steps the
             recurrent state IN PLACE (== the oracle's `recurrent[layer].copy_(last)`).
- Candidate family (this task): **fused Triton GDN recurrent decode step**
             (`fused_gdn_recurrent_step` in `_gdn_static`).
- Out of scope: oracle `_gdn` / `torch_recurrent_gated_delta_rule` semantics; the
             chunked prefill path; other models.

## 2. Ground rules (non-negotiable)
- Graph path only (`_gdn_static`). Oracle `_gdn` stays the correctness reference;
  its decode branch (`has_prior and T==1`) is the algorithm to fuse faithfully.
- The fused kernel must advance `cache.recurrent[layer]` in place identically to
  the oracle's copy_.
- Teacher-forced top-1 gate (≥98%) + negative control convicts.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke`; `python -m omoe.gate_qwen35 128` (+ `--negative-control`).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`.
- Isolation: micro-test the fused step vs `torch_recurrent_gated_delta_rule` output.
- FIRST record the post-manual-GQA baseline (61.7 / 57.7).

## 4. The loop (repeat per candidate)
1. Wire `fused_gdn_recurrent_step` into `_gdn_static` (projections + conv unchanged).
2. Measure gen@4k/8k (and short-ctx gate decode) vs baseline.
3. Verify GATE PASS + control convicts.
4. Keep or discard — log numbers.
5. Stop when the recurrence is one launch.

## 5. Option space (what shipped)
- `fused_gdn_recurrent_step` (`omoe/ops/gdn_decode.py`): whole per-token GDN
  recurrence → one Triton launch, state stepped in place.
- LESSON captured: marginal AT DEPTH (the CUDA graph already collapses launch
  overhead, so fusion only recovers raw exec time) but large at short context
  (gate decode 67.1 t/s) — the win is real GPU time, not launch count.

## 6. Report (write to RESULT.md) — summary
- Baseline: 61.7 / 57.7. Winner: fused GDN recurrent → 62.8 / 57.4; short-ctx gate
  decode 67.1. gap vs ollama unchanged 0.92 / 0.88. GATE PASS 126/128, control 85.9%.
- Files: `omoe/ops/gdn_decode.py` (`fused_gdn_recurrent_step`), `omoe/model_qwen35.py`
  (`_gdn_static`).
- Roofline note: recurrence exec time recovered; remaining tail = the norms (levers
  4–5) and the fp32-KV attention scaling (lever 6).

## 7. Finish (completion protocol)
Done: merged to main (`e1e4d4e`); EXPERIENCE line recorded.

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.

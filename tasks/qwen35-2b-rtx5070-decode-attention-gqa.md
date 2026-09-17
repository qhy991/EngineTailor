# TASK: Qwen3.5-2B / RTX 5070 decode throughput — manual-GQA decode attention

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`2a9728c`). Lever 2 of 7 in the qwen3.5-2b/rtx5070
            decode campaign (on top of CUDA-graph decode).
- Metric:   gen@4k **56.0 → 61.7** t/s, gen@8k **42.9 → 57.7** t/s (+34% @8k);
            gap vs ollama-F16 → **0.92** @4k, **0.88** @8k. Attn op ~4×@4k / ~9×@8k faster.
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts (85.2%).
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Remove the decode-attention bottleneck. **head_dim=256 blocks ALL
             fused PyTorch SDPA kernels (they require ≤128) → SDPA falls to the
             math backend**, which materializes a full scores tensor and is slow +
             scales badly with depth.
- Candidate family (this task): **replace SDPA in `_full_attn_static` with an
             explicit GQA formulation** (no `repeat_interleave`, fp32 softmax).
- Out of scope: oracle `_full_attn`/`forward` semantics; other models; GDN; prefill.

## 2. Ground rules (non-negotiable)
- Graph path only (`_full_attn_static`). Oracle `_full_attn` untouched.
- Precision boundary: bf16 matmul FAILS the gate (~96.9%); **fp32 accumulate PASSES
  (~98.4%)**. Keep the softmax/accumulate in fp32.
- Every change passes the teacher-forced top-1 gate (≥98%) + negative control convicts.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke` (first + after every edit).
- `python -m omoe.gate_qwen35 128` (+ `--negative-control`, must convict).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`.
- FIRST record the post-CUDA-graph baseline (56.0 / 42.9).

## 4. The loop (repeat per candidate)
1. Wire the explicit-GQA attention into `_full_attn_static`.
2. Measure gen@4k/8k vs baseline; isolate the attn op GPU time under a mini graph.
3. Verify GATE PASS + control convicts.
4. Keep or discard — log numbers.
5. Stop when the attn bottleneck is removed.

## 5. Option space (what shipped)
- Replaced the math-backend SDPA with **2 batched matmuls over `n_kv` heads**
  (Q·Kᵀ then softmax·V), broadcasting the rep=4 group without `repeat_interleave`,
  softmax in fp32, masked by `key_pos <= idx`.
- NOTE (later superseded): this explicit path `.float()`'d the WHOLE bf16 KV buffer
  every step, so full-attn cost scaled with max_len — the residual 8k gap that
  lever 6 (split-K flash-decode) later closed.

## 6. Report (write to RESULT.md) — summary
- Baseline: 56.0 / 42.9. Winner: manual-GQA → 61.7 / 57.7 (+34% @8k), gap vs ollama
  0.92 / 0.88. GATE PASS 126/128, Paris, control 85.2%.
- Files: `omoe/model_qwen35.py` (`_full_attn_static`).
- Roofline note: attention no longer on the math backend; remaining tail is tiny
  norm/gating kernels (levers 3–5) and the fp32-KV depth scaling (lever 6).

## 7. Finish (completion protocol)
Done: merged to main (`2a9728c`); EXPERIENCE line recorded.

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.

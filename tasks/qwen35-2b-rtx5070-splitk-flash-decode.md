# TASK: Qwen3.5-2B / RTX 5070 decode throughput — split-K flash-decode attention

## 0. STATUS — COMPLETED / MERGED (retrospective record)
- Result:   **MERGED to main** (`3519d9d`). Lever 6 of 7 — closes the 8k frontier.
- Metric:   gen@4k **67.7 → 71.5** t/s (vs ollama 69.2 = **1.03×**),
            gen@8k **62.4 → 67.2** t/s (vs ollama 66.3 = **1.01×**, 7-repeat median).
            **omoe now EXCEEDS ollama at BOTH depths.**
- Gate:     GATE PASS 126/128 = 98.4%, Paris, negative control convicts (85.9%).
- Supersedes the single-pass flash-decode LOSER (`6d4d77c` records it) — same
            premise, correct occupancy strategy.
- Built in-session on `main` (ASSISTED, EXPERIMENT.md §5b). Retrospective spec.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3.5-2B (bf16, HF cache)
- Hardware:  1x RTX 5070 Laptop GPU 8GB (WSL2), sm_120, env `ane`
- Workload:  batch=1 chat; **decode gen_tps @ 4096 / 8192** (ollama-std, n_gen=128).
- Success metric:  graph-path `gen_tps` via `bench_ollama_std ... --engine both`.
- Goal:      Kill the depth scaling of full attention. The explicit-scores manual-GQA
             path (lever 2) `.float()`'d the WHOLE bf16 KV buffer every step, so the
             6 attn layers cost 1.445 ms@4k → 2.296 ms@8k (~0.85 of the +1.24 ms/tok
             that omoe grew 4k→8k while ollama stayed flat). Replace with a streaming
             flash-decode that is memory-bound and ~flat in depth.
- Candidate family (this task): **split-K flash-decode Triton kernel** for
             `_full_attn_static` (`omoe/ops/attn_decode.py`).
- Out of scope: oracle `_full_attn`/`forward`; other models.

## 2. Ground rules (non-negotiable)
- Graph path only (`_full_attn_static`). Oracle `_full_attn` untouched.
- fp32 accumulate (the gate's precision line); mask by the passed `key_pos` buffer,
  NOT by `idx` directly — the negative control perturbs `key_pos`, so a kernel that
  ignores it fails to convict (the single-pass loser's first bug).
- head_dim=256 has no fused SDPA kernel; this is a bespoke Triton decode kernel.
- Teacher-forced top-1 gate (≥98%) + negative control convicts.

## 3. Infrastructure you must use (the judges)
- `python -m omoe.smoke`; `python -m omoe.gate_qwen35 128` (+ `--negative-control`).
- `python -m omoe.bench_ollama_std --depths 4096,8192 --n-gen 128 --engine both --omoe-engine graph`.
- **GPU-time measurement**: time the op under a MINI CUDA-graph replay + cuda events
  (`scratch/bench_splitk.py`). Do NOT trust eager per-op wall — it is
  Python/launch-overhead-bound (~0.7 ms fixed) and misleadingly showed 8k FASTER
  than 4k. Isolation check vs the explicit fp32 path (`scratch/check_splitk.py`).
- FIRST record the post-gated-norm baseline (67.7 / 62.4).

## 4. The loop (repeat per candidate)
1. Write the split-K flash-decode kernel + combine; wire into `_full_attn_static`.
2. Isolation err vs explicit fp32 (~1e-8); GPU-time under mini graph vs 1.445/2.296 ms.
3. Measure gen@4k/8k vs baseline.
4. Verify GATE PASS + control convicts.
5. Stop when 8k is flat and both depths exceed ollama.

## 5. Option space (what shipped + rejected)
- SHIPPED: streaming flash-decode split over the KV length — `grid=(H, n_splits)`
  with ~2 tiles/split; each program upcasts bf16 KV tiles to fp32 in registers,
  online-softmaxes its slice, writes partial (m, l, acc); a combine kernel (grid=H)
  merges splits via log-sum-exp. Memory-bound: 6 layers 1.445→0.365 ms@4k,
  2.296→0.607 ms@8k (~4×). Isolation err 1.5e-8@4k / 7.5e-9@8k.
- REJECTED earlier (recorded loser, `6d4d77c`): single-program-per-head version
  (grid=H=8) — occupancy-starved, REGRESSED to 60.2/52.4. LESSONS: batch=1 decode
  attention is MEMORY-bound (tensor-core-shape argument is a red herring); cuBLAS
  bmm only won because the naive kernel was under-occupied; split-K fixes occupancy.
  Also: never trust the short-ctx gate t/s for KV-length-scaling ops (buffer near-empty).

## 6. Report (write to RESULT.md) — summary
- Baseline: 67.7 / 62.4. Winner: split-K flash-decode → 71.5 / 67.2. **Exceeds ollama
  at 4k (1.03×) AND 8k (1.01×) — campaign goal met.** GATE PASS 126/128, control 85.9%.
- Files: `omoe/ops/attn_decode.py` (new: `_flash_decode_splitk_kernel`,
  `_flash_combine_kernel`, `flash_decode`), `omoe/model_qwen35.py` (`_full_attn_static`).
- Roofline note: attention now ~flat like ollama's flash-attn; remaining decode gap
  is the GPU-busy tail + the per-token host sync (lever 7).

## 7. Finish (completion protocol)
Done: merged to main (`3519d9d`); EXPERIENCE line recorded (loser at `6d4d77c`).

## 8. Environment
- RTX 5070 Laptop 8GB, WSL2, CUDA on, sm_120, triton.
- `source ~/miniconda3/etc/profile.d/conda.sh && conda activate ane`
- HF `Qwen/Qwen3.5-2B` (cached); ollama peer `qwen3.5:2b-bf16` @127.0.0.1:11434.
  Package `omoe`; run from repo root.

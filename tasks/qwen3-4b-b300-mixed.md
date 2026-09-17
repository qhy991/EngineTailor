# TASK: Optimize Qwen3-4B on B300 for mixed prefill + decode

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103)
- Workload:  mixed — (a) batch=1 decode latency after short/medium prompts;
             (b) prefill across prompt lengths 64–2k; (c) batched decode B=1..64
             for aggregate tok/s. Prefer decode latency as the primary metric,
             but report prefill + throughput every cycle.
- Success metric:  graph-path decode ms/token (single sequence, gate median of 5)
- Goal:      **Match or beat Mini-SGLang** decode ms/tok on the same shape
             (Qwen3-4B, B=1, input≈64, output=256; see `docs/PROGRESS.md`),
             while GATE PASS; interim milestones may still report ≥1.2× vs the
             current `main` B300 baseline. Also show that prefill and B>1
             throughput did not regress >10%. A win that only beats mini_engine
             but still trails Mini-SGLang is KEPT progress, not campaign-done.
- Out of scope: multi-GPU, serving HTTP, other models, training, NVFP4/FP8
                weight quantization (unless measured headroom demands it).

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py), harness.py, or the bench_*/profile/gate/smoke tools —
  they are the judges.
- REUSE BEFORE YOU BUILD. Prefer wiring community kernels via
  `mini_engine/backends/` and `ANE_ATTN_BACKEND` / `ANE_NORM_BACKEND`:
  FlashInfer decode/prefill/rmsnorm, torch sdpa, torch.compile.
- Every change passes `python -m mini_engine.gate` (GATE PASS, top-1 ≥98%).
- Keep every variant tried (winner or reject) with a VERDICT docstring.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m mini_engine.smoke
- Find the bottleneck:  python -m mini_engine.profile
- ACCEPTANCE GATE:      python -m mini_engine.gate 128
- Negative control:     python -m mini_engine.gate --negative-control
- Prefill matrix:       python -m mini_engine.bench_prefill 64 256 1024 2048
- Throughput:           python -m mini_engine.bench_batch
- Prefix:               python -m mini_engine.bench_prefix
- Progress vs anchors:  scripts/bench_progress.sh --mini-only
                        (full ladder + SGLang/vLLM: scripts/bench_progress.sh;
                         ledger: docs/PROGRESS.md)
- FIRST record the `main` baseline for the metric with the gate, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE candidate (FlashInfer attn / FlashInfer norm / compile / …).
2. Measure: gate + bench_prefill + bench_batch vs baseline.
3. Verify: `python -m mini_engine.gate` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when the metric is hit OR you've shown the path is at the roofline.

## 5. Option space (reuse-first menu)
1. `ANE_NORM_BACKEND=flashinfer` on the graph path (already a verified B200 win).
2. `ANE_ATTN_BACKEND=flashinfer` paged decode (BatchDecodeWithPagedKVCacheWrapper).
3. FlashInfer `single_prefill_with_kv_cache` for the prefill path (ops variant
   `flashinfer_prefill` already exists — wire into eager prefill if measured gap).
4. torch.compile on hot non-attention ops (only if Triton/sm_103 green).
5. Do NOT write a custom CUDA attention kernel until 1–4 are measured.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (paste gate manifest).
- Each candidate: implementation, gate verdict, before→after, prefill/throughput.
- Winner: what shipped, which files, final number + speedup.
- Progress ladder: paste the new `docs/PROGRESS.md` latest-snapshot row (or
  confirm `scripts/bench_progress.sh --note qwen3-4b-b300-mixed` appended).
- Roofline note: near the hardware limit now, or is there more?
- Cost: wall-clock, candidates tried, gate runs.

## 7. Finish
1. Commit on this branch.
2. Write the full report to `RESULT.md`.
3. Print: `TASK-DONE qwen3-4b-b300-mixed`

## 8. Environment
- B300, CUDA on. conda env `ane` (torch 2.13.0+cu130, triton 3.7.1, flashinfer 0.6.14).
- Weights: `hf download Qwen/Qwen3-4B` already cached under `$HF_HOME`.
- Keep TMPDIR/PIP_CACHE_DIR on SFS — local root is near-full.
- Run from repo root; module is `mini_engine`.

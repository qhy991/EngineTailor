# TASK: Optimize Qwen/Qwen3-4B on 1x NVIDIA B300 for decode — RoPE + q/k-norm fusion

Fill the {{placeholders}}, drop this in a task worktree as `TASK.md`, and hand it
to a worker subagent. Keep the method open; pin the target hard.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103), CUDA 13.0, torch 2.13.0+cu130, flashinfer 0.6.14
- Workload:  batch=1 chat, prompt ~64-256 tok, gen ~256 tok; decode latency dominates.
             Graph decode path, default backends (norm=flashinfer, attn=sdpa).
- Success metric:  graph-path decode ms/token (single sequence), median of 5 via the gate.
- Goal:      Cut the attention-block POINTWISE-kernel cost (RoPE + per-head q/k
             RMSNorm), which the op profiler measures at ~26% of decode GPU-busy
             (rope ~22% + qk_norm ~4%) — hundreds of tiny per-head/per-layer
             kernels. Ship >= 1.1x vs the current `main` fi_norm baseline on the
             metric, OR a written roofline argument that the pointwise path is at
             the launch/kernel-count limit. Accept ONLY on GATE PASS (top-1 >=98%).
- Out of scope: the attention CORE kernel (sdpa/flashinfer decode attention — already
             REJECTED, off the critical path at ~2%/96x-phantom roofline); GEMM
             quantization; throughput/batching; other models; training.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py — `forward`), harness.py, or the bench_*/profile tools — they
  are the judges. Optimize the GRAPH path (`forward_static` / a backend adapter).
- REUSE BEFORE YOU BUILD. Prefer wiring in an existing implementation (FlashInfer
  fused rope, rope-in-attention, a batched norm call) over writing a kernel.
  Custom code must be justified by a measured gap.
- Every change passes the **teacher-forced top-1 agreement gate** (>=98%) before you
  claim any win. `python -m mini_engine.gate 128` drives both the reference and
  your change on the SAME trajectory and compares per-step argmax, so a faithful
  fused kernel's rare 1-ULP flip is one isolated step, not a cascade.
  **Use the top-1 gate, NOT `--strict`** — this is a fusion, not an algebraic
  identity. (History: compiled/fused RoPE was REJECTED on 2026-07-11 ONLY under the
  retired bit-exact bar; rmsnorm fusion re-qualified once the gate moved to top-1.
  RoPE fusion is a live candidate here, not a settled loser.)
  Faster-but-wrong = a FAILED task. Keep diffs surgical.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m mini_engine.smoke    (CPU, seconds — run first and after every edit)
- Rank bottleneck ops:  python -m mini_engine.profile_ops --regime decode --tag <candidate>
                        (per-operator GPU-busy + roofline; use it to measure the
                        rope + qk_norm share BEFORE and AFTER each candidate —
                        the win must show as a drop in those two roles' ms/share)
- ACCEPTANCE GATE:      python -m mini_engine.gate 128   (must print GATE PASS —
                        teacher-forced top-1 >=98% + "Paris" probe +
                        batched/prefix regression + the metric as a median of 5)
- FIRST record the `main` baseline for the metric with the gate, before any change,
  AND a baseline `profile_ops --regime decode --tag baseline` so the rope/qk_norm
  share is anchored.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE candidate implementation (behind a backend toggle / on the
   graph path; oracle `forward` untouched).
2. Measure: `profile_ops` (rope+qk_norm share) + the gate metric vs baseline.
3. Verify: `python -m mini_engine.gate 128` -> GATE PASS.
4. Keep or discard — log the number either way (including rejects), and keep the
   candidate as a named variant with a VERDICT docstring (never delete a variant).
5. Stop when the metric is hit OR you've shown the pointwise path is at its limit.

## 5. Option space (reuse-first menu — cheapest -> hardest)
For each: first check the library/kernel is importable here; if not, note it and move on.
1. **FlashInfer fused RoPE** on the graph decode path: replace the per-call
   reference `apply_rope` with a single fused rope over all heads
   (`flashinfer.rope.apply_rope_pos_ids` / `apply_rope_pos_ids_inplace`), cutting
   the 72 tiny rope kernels/token. Cheapest, most direct.
2. **Batch the q/k RMSNorm**: today q_norm and k_norm run as per-head/per-layer
   flashinfer.norm.rmsnorm calls (72/token on (32,128)/(8,128)). Fuse the head
   dimension into one call per norm so it's fewer, larger kernels.
3. **Fold q/k-norm + RoPE into ONE fused kernel** (a single launch applying norm
   then rope over all q,k heads for the step) — reuse a FlashInfer combined path
   if one exists, else a small Triton kernel justified by the measured gap.
4. **RoPE-in-attention**: let the attention backend apply RoPE
   (`pos_encoding_mode="ROPE_LLAMA"`) so no separate rope kernels run. CAUTION:
   the paged flashinfer attention path underperformed norm-only on short decode
   (3.45 vs 3.31 ms/tok) — measure the NET effect (rope saved vs paged overhead),
   don't assume.
5. **torch.compile the qk_norm+rope region** (re-try under the top-1 gate; note the
   fp32-intermediate rounding that failed the old bit-exact bar).

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (gate) AND baseline rope/qk_norm share (profile_ops).
- Each candidate: implementation, gate verdict (top-1 % / PASS-FAIL), before->after
  metric ms/tok AND before->after rope+qk_norm ms/share — INCLUDE the rejects.
- Winner: what shipped, which files, final number + speedup.
- Roofline note: is the pointwise path at the kernel-count/launch limit now, or more?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol — the orchestrator polls for this)
When done (metric hit or limit shown):
1. Commit your changes on this branch.
2. Write the full report from section 6 to `RESULT.md` in this directory.
3. Print, on its own line:  `TASK-DONE qwen3-4b-b300-rope-qknorm`

## 8. Environment
- B300 sm_103, CUDA on. torch/safetensors/tokenizers/flashinfer installed. Weights cached.
- Run in conda env `ane` (`$HOME/miniconda3/envs/ane/bin/python`), or `conda activate ane`.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `mini_engine`.

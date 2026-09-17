# TASK: Qwen3-4B / B200 decode latency — per-token launch-count reduction

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B200
- Workload:  single-stream chat, batch=1, prompt ~64-256 tok, generate ~256 tok;
             prefill:decode ~= 1:8  ->  DECODE LATENCY dominates.
- Success metric:  graph-path decode ms/token (single sequence).
- Goal:      cut per-token decode latency by reducing the KERNEL COUNT inside the
             captured graph (fewer launches = fewer inter-kernel scheduling gaps;
             EXPERIENCE records ~1.3us/gap x thousands of kernels, so count
             reduction wins super-linearly under a graph). Ship any verified win,
             OR a roofline argument that the replay is at the sum-of-kernel-durations floor.
- Candidate family (this task): **fusion that removes launches**, e.g. fused
  add+rmsnorm (fold the residual add into the norm), fused rope, fused
  norm-into-projection-epilogue. NOT the attention kernel (separate task).
- Out of scope: attention kernel swap, throughput, other models.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (eager `forward`
  in model.py), harness.py, or the bench_*/profile/gate tools — they are the
  judges. Wire fusions into `forward_static` / `forward_static_batched` only.
- REUSE BEFORE YOU BUILD (flashinfer fused_add_rmsnorm etc. before custom Triton).
  Custom code must be justified by a measured gap.
- Every change passes the **teacher-forced top-1 agreement gate** (≥98%). An
  in-place residual fusion changes numerics subtly — micro-test bit-exactness of
  the fused form vs the reference on B200/bf16 BEFORE wiring it in. Faster-but-
  wrong = a FAILED task. Keep diffs surgical.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m omoe.smoke    (CPU, seconds — first and after every edit)
- Find the bottleneck:  python -m omoe.profile   (count kernels/token; identify the launch tail)
- ACCEPTANCE GATE:      python -m omoe.gate 128   (must print GATE PASS)
- Op-level filter:      add each fused variant to its Op (ops/rmsnorm.py, ops/rope.py)
  with a VERDICT docstring and check() it before wiring in. Keep every variant
  (winner AND reject); do not delete.
- FIRST record the `main` baseline decode ms/tok AND kernels/token, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE launch-reducing fusion.
2. Measure: bench vs baseline; note the change in kernels/token from profile.
3. Verify: `python -m omoe.gate` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when a verified win ships OR the replay is at the per-kernel-work floor.

## 5. Option space (reuse-first, cheapest -> hardest)
main already fuses QKV + gate/up GEMMs and the graph-path rmsnorm (flashinfer).
Remaining launch-count levers:
- Fused add+RMSNorm (`flashinfer.norm.fused_add_rmsnorm`) — folds the residual add
  into the norm kernel (~72 add launches/token removed). Micro-test the in-place form.
- Fused RoPE kernel (remove the pointwise rope launches) if rope is on the tail.
- Norm-into-projection epilogue (fold the pre-projection norm scale into the GEMM).
- RNG-in-graph sampling only if sampling shows on the measured path.
For each: first check the library imports here; if not, note it and move on.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (gate decode ms/tok + kernels/token).
- Each candidate: implementation, gate verdict (top-1 % / PASS-FAIL),
  before->after ms/tok AND kernels/token — INCLUDE the rejects.
- Winner: what shipped, which files, final number + speedup.
- Roofline note: is the replay now at the sum-of-kernel-durations floor?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol)
When done: (1) commit your changes on this branch; (2) write the section-6 report
to `RESULT.md` in this directory; (3) print on its own line:
`TASK-DONE qwen3-4b-b200-launch-count`

## 8. Environment
- B200, CUDA on. torch/safetensors/tokenizers/flashinfer installed. Qwen3-4B cached.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `omoe`.

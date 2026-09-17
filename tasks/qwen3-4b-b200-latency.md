# TASK: Optimize Qwen3-4B on B200 for single-stream decode latency

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B200
- Workload:  single-stream chat, batch=1, prompt ~64-256 tok, generate ~256 tok;
             prefill:decode ~= 1:8  ->  DECODE LATENCY dominates.
- Success metric:  graph-path decode ms/token (single sequence).
- Goal:      ship >= 1.3x vs current `main` baseline, OR a written roofline
             argument that the path is already at the hardware limit.
- Out of scope: throughput/batching, other models, training.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py), harness.py, or the bench_*/profile tools — they are the judges.
- REUSE BEFORE YOU BUILD. Prefer wiring in an existing implementation over writing
  a kernel. Custom code must be justified by a measured gap.
- Every change passes the **teacher-forced top-1 agreement gate** (≥98%) before you
  claim any win: `python -m omoe.bench_graph` drives both the reference and
  your change on the SAME trajectory and compares per-step argmax, so a faithful
  fused kernel's rare 1-ULP flip is one isolated step, not a cascade. (Free-running
  token-identity is the WRONG bar — it fails even the correct engine over a long
  decode. Use `--strict` only for algebraically-identical changes like weight
  fusion.) Faster-but-wrong = a FAILED task. If verify says FAIL, debug it. Keep
  diffs surgical.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m omoe.smoke    (CPU, seconds — run first and after every edit)
- Find the bottleneck:  python -m omoe.profile
- ACCEPTANCE GATE:      python -m omoe.gate 128   (must print GATE PASS —
  one command, one model load: teacher-forced top-1 ≥98% + "Paris" probe +
  batched/prefix regression + decode ms/tok as a median of 5 timing repeats)
- Debugging a red stage: the standalone judges (bench_graph / run_qwen3 / tour)
  isolate it; they are NOT a substitute for the gate.
- FIRST record the `main` baseline decode ms/tok with the gate, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE candidate implementation.
2. Measure: bench vs baseline.
3. Verify: `python -m omoe.gate` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when the metric is hit OR you've shown the path is at the roofline.

## 5. Option space (reuse-first, cheapest -> hardest)
The decode path is launch/memory-bound. Consider:
- Confirm QKV / gate-up fusion is active (already on main).
- FlashInfer / flash-attn decode kernel for attention (vs current sdpa).
- Triton / sgl-kernel fused rmsnorm+rope or fused add-norm.
- Paged KV so attention stops scanning padding.
- RNG-in-graph sampling if sampling is on the measured path.
- Fewer per-layer launches (fuse norm into a projection epilogue).
For each: first check the library is importable here; if not, note it and move on.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline.
- Each candidate: implementation, gate verdict (top-1 % / PASS-FAIL),
  before->after ms/tok — INCLUDE the rejects.
- Winner: what shipped, which files, final number + speedup.
- Roofline note: near the hardware limit now, or is there more?
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol)
When done: (1) commit your changes on this branch; (2) write the section-6 report
to `RESULT.md` in this directory; (3) print on its own line: `TASK-DONE qwen3-4b-b200-latency`

## 8. Environment
- B200, CUDA on. torch/safetensors/tokenizers installed. Qwen3-4B cached.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `omoe`.

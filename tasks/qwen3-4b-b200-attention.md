# TASK: Qwen3-4B / B200 decode latency — FlashInfer/flash-attn decode attention

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B200
- Workload:  single-stream chat, batch=1, prompt ~64-256 tok, generate ~256 tok;
             prefill:decode ~= 1:8  ->  DECODE LATENCY dominates.
- Success metric:  graph-path decode ms/token (single sequence).
- Goal:      ship a decode-attention kernel that beats the current `sdpa` path on
             the gate's decode ms/tok (any verified win counts; the roofline floor
             is ~1.1-1.6 ms/tok — CALIBRATION §2), OR a written roofline argument
             that attention is not on the critical path.
- Candidate family (this task): **the attention op only.** Replace the static
  decode path's `sdpa` attention with a real decode-attention kernel
  (FlashInfer batch-decode / flash-attn) — everything else stays as on `main`.
- Out of scope: rmsnorm/rope/mlp (already merged or other tasks), throughput,
  other models.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py — the eager `forward`), harness.py, or the bench_*/profile/gate
  tools — they are the judges. Wire your kernel into the graph decode paths
  (`forward_static` / `forward_static_batched`) only.
- REUSE BEFORE YOU BUILD. Prefer wiring in an existing kernel over writing one.
  Custom code must be justified by a measured gap.
- Every change passes the **teacher-forced top-1 agreement gate** (≥98%) before
  you claim any win. A faithful attention kernel's rare 1-ULP argmax flip is one
  isolated step, not a cascade. Faster-but-wrong = a FAILED task. Keep diffs
  surgical. (Note: on this box the bare graph path is currently bit-exact to
  eager — CALIBRATION §1 — so watch for any drop below ~99% as a real signal.)

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m omoe.smoke    (CPU, seconds — first and after every edit)
- Find the bottleneck:  python -m omoe.profile   (confirm attention IS on the decode path first)
- ACCEPTANCE GATE:      python -m omoe.gate 128   (must print GATE PASS)
- Op-level filter:      the attention Op in ops/attention.py — add your kernel as
  a VARIANT there first and check() it before wiring into the model. Keep every
  variant you try (winner AND reject) with a VERDICT docstring; do not delete.
- FIRST record the `main` baseline decode ms/tok with the gate, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE attention kernel (as an ops/attention.py variant, then model).
2. Measure: bench vs baseline.
3. Verify: `python -m omoe.gate` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when a verified win ships OR you've shown attention is not the bottleneck.

## 5. Option space (reuse-first, cheapest -> hardest)
The static decode path currently uses `sdpa` and attends over the full max_len KV
buffer (padding included). Consider:
- FlashInfer batch-decode attention (`flashinfer.decode` / `BatchDecodeWithPagedKVCache`)
  — the natural decode kernel; check it's importable (flashinfer 0.6.14 is here).
- flash-attn decode (`flash_attn_with_kvcache`) — check importability first
  (RESULT history says flash_attn was not importable; re-confirm).
- A masked/length-aware sdpa that stops scanning padding (cheap intermediate win).
- Only if a measured gap remains after reuse: a custom Triton decode-attention.
For each: first check the library imports here; if not, note it and move on.

## 6. Report (write to RESULT.md)
- Target metric + measured `main` baseline (the gate's decode ms/tok).
- Each candidate: implementation, gate verdict (top-1 % / PASS-FAIL),
  before->after ms/tok — INCLUDE the rejects and un-importable libraries.
- Winner: what shipped, which files, final number + speedup.
- Roofline note: is attention still on the critical path, or is the win now
  elsewhere (matmuls)? Cite profile numbers.
- The gate's environment manifest block (python/torch/cuda/GPU), pasted.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Measured numbers only. No estimates.

## 7. Finish (completion protocol)
When done: (1) commit your changes on this branch; (2) write the section-6 report
to `RESULT.md` in this directory; (3) print on its own line:
`TASK-DONE qwen3-4b-b200-attention`

## 8. Environment
- B200, CUDA on. torch/safetensors/tokenizers/flashinfer installed. Qwen3-4B cached.
- Anything loading the model = ~1-3 min/run. Run in FOREGROUND and WAIT.
- Run all commands from this repo root; the module is `omoe`.

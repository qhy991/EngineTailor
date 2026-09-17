# TASK: Close the anchor gap — beat vLLM on the pinned cell (Qwen3-4B / B300 / batch=1 decode)

> **Why this task exists (paper-critical).** The thesis predicts an agent-built
> SPECIALIST for one (model, hardware, workload) cell should beat the human-built
> GENERALISTS on that cell — vLLM/SGLang pay a generality tax; this engine doesn't.
> Current standing: omoe 3.31 ms/tok vs vLLM 2.44 / SGLang 2.55
> (docs/PROGRESS.md). Closing this 0.87 ms gap turns "agents optimized a teaching
> engine" into "agents built the fastest known engine for this cell."
> Dispatch priority: THIS task before tasks/qwen3-4b-b300-mixed.md.

## 1. Target (the task spec — fixed; do not change)
- Model:     Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  1x NVIDIA B300 SXM6 AC (sm_103)
- Workload:  single-stream chat, batch=1, prompt ~64-256 tok, generate ~256 tok.
- Success metric:  graph-path decode ms/token (gate median of 5, n=128 and 256).
- Baseline:  3.31 ms/tok (`ANE_NORM_BACKEND=flashinfer`, PROGRESS.md 2026-07-12).
- Goal:      **≤ 2.44 ms/tok** (match/beat the best production anchor), OR a
             CLOSED time-accounting ledger proving the residual gap is
             irreducible without leaving scope (see §5 step 0 — an unexplained
             wall-vs-busy gap is NOT a roofline argument).
- Out of scope: weight quantization (NVFP4/FP8), multi-GPU, serving HTTP, other
             models, re-measuring or modifying the anchors themselves.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py), harness.py, or the bench_*/profile/gate/smoke tools —
  they are the judges.
- REUSE BEFORE YOU BUILD — wire candidates via `omoe/backends/` and the
  `ANE_ATTN_BACKEND` / `ANE_NORM_BACKEND` toggles where possible.
- Every change passes `python -m omoe.gate` (GATE PASS, top-1 ≥98%).
- **Every latency claim lands a `docs/PROGRESS.md` row**
  (`scripts/bench_progress.sh --omoe-only --note qwen3-4b-b300-anchor-gap`).
- Keep every variant tried (winner or reject) with a VERDICT docstring.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m omoe.smoke
- Find the bottleneck:  python -m omoe.profile
- ACCEPTANCE GATE:      python -m omoe.gate 128   (and 256 before finishing)
- Negative control:     python -m omoe.gate --negative-control
- Progress vs anchors:  scripts/bench_progress.sh --omoe-only
- FIRST record the `main` baseline with the gate + a PROGRESS row, before any change.

## 4. The loop (repeat per candidate)
1. Reuse: wire in ONE candidate.
2. Measure: gate median-of-5 + PROGRESS row vs baseline.
3. Verify: `python -m omoe.gate` → GATE PASS.
4. Keep or discard — log the number either way (including rejects).
5. Stop when ≤2.44 is hit OR the §5-step-0 ledger closes and shows the residual
   is out-of-scope.

## 5. Option space (ordered; step 0 is MANDATORY and FIRST)
0. **Close the per-token time ledger** (the campaign's open question, 2026-07-12):
   time (a) a bare `graph.replay()` loop — no argmax, no host sync — vs (b) the
   full `step()` loop, same n. Decompose wall = replay + argmax/feedback + host
   sync. On B200 ~7–9 ms/tok was unexplained; nobody has measured it on B300.
   Every later decision keys off where the time actually lives. Report the
   ledger as a table even if you change nothing.
   ⚠ `profile_ops` does NOT answer this step: it splits **GPU-busy** time by
   operator; step 0 decomposes **wall** time, whose unexplained part is by
   definition *not* GPU-busy. Run step 0 with plain timers first; use
   `profile_ops` afterwards as the complementary lens on the busy fraction.
1. **On-device token feedback** (if step 0 shows host-sync cost): the
   single-sequence `GraphDecoder.step()` does `int(argmax)` — a host round-trip
   per token. Feed back on-device instead (`input_id.copy_(static_logits.argmax())`,
   idx increment on GPU), check EOS every K tokens (or on a pinned-memory async
   copy). `BatchedGraphDecoder.replay()` already avoids per-step host sync —
   port that pattern.
2. **Argmax + feedback inside the graph**: capture the whole step (forward +
   argmax + input/idx update) so one replay = one full token; then consider
   capturing K tokens per replay to amortize replay-launch overhead.
3. **Explain or fix the fi_both regression**: flashinfer attention+norm (3.45)
   is SLOWER than norm alone (3.31) — profile the adapter, fix it or reject it
   with the measured reason (extend the 2026-07-12 attention-cycle finding).
4. **sdpa backend audit on torch 2.13**: which kernel actually dispatches at the
   decode shape (1,H,1,d)×(1,H,L,d)? Force each backend, measure; the B200→B300
   discrepancy suggests dispatch, not hardware, explains past numbers.
5. Only after 0–4: further op fusion on the graph path (qk-norm+rope epilogue,
   embedding-gather fusion) — justified by the step-0 ledger, not by intuition.

## 6. Report (write to RESULT.md)
- Target metric + measured baseline (paste gate manifest).
- **The step-0 ledger table** — wall = replay + feedback + host, per token.
- Each candidate: implementation, gate verdict, before→after ms/tok — INCLUDE rejects.
- Winner: what shipped, which files, final number + speedup; PROGRESS.md row pasted.
- Anchor verdict: beat / matched / gap remaining (and where the ledger says it lives).
- Cost: wall-clock (`.task-started` → now, UTC), candidates tried, gate runs.

## 7. Finish
1. Commit on this branch.
2. Write the full report to `RESULT.md`.
3. Print: `TASK-DONE qwen3-4b-b300-anchor-gap`

## 8. Environment
- B300, CUDA on. conda env `ane` (torch 2.13.0+cu130, triton 3.7.1, flashinfer 0.6.14).
- Weights cached under `$HF_HOME`. Keep TMPDIR/PIP_CACHE_DIR on SFS.
- Run from repo root; module is `omoe`. Model load ~1–3 min: run in
  FOREGROUND and WAIT.

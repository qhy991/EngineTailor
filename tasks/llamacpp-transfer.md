# TASK: Transfer test — score llama.cpp on the rubric, then run ONE cycle in it

> **Why this task exists (paper-critical, §5b actions b+T5).** The rubric
> (docs/FORMALIZATION.md) currently scores only its own designed extremes
> (omoe 10/10, SGLang-from-README ~2/10) — no demonstrated discriminating
> power. And the toy objection is best answered by an existence proof that the
> method runs OUTSIDE our substrate. Part A scores llama.cpp from its actual
> repo; Part B attempts one comprehend→change→verify→measure cycle inside it.
> **A verified REJECT in Part B is a fully successful outcome** — the claim is
> that the loop *runs* with readable correctness, not that a win exists.

## 1. Target (fixed; do not change)
- Subject:   llama.cpp (github.com/ggml-org/llama.cpp) — clone into the
             scratch dir, **pin and record the commit sha**.
- Pinned task for scoring symmetry: Qwen3-4B GGUF (bf16 or q8_0 — record which),
  batch=1 greedy decode, this box's GPU.
- Deliverable A: the five-axis rubric score, from repo evidence, written to
  `docs/RUBRIC-llamacpp.md` (in THIS worktree).
- Deliverable B: one full optimization cycle on ONE ggml CUDA op inside
  llama.cpp — outcome WIN or REJECT, with numbers either way.
- Out of scope: scoring more substrates, optimizing more than one op, upstreaming
  a PR to llama.cpp (keep the diff as a .patch artifact), quantization work.

## 2. Ground rules (non-negotiable)
- Follow docs/FORMALIZATION.md §4 EXACTLY for Part A: name the unit of
  optimization first; every cell cites evidence (file path, command, or measured
  number). A score without its evidence does not count. Do NOT bend a score to
  make the rubric look good — a high llama.cpp score is a GOOD outcome for the
  paper (independent convergence on the axes); an inflated-foil score is fatal.
- **Never edit the judges — llama.cpp's included.** In Part B, llama.cpp's own
  `test-backend-ops` (per-op CPU-reference checker) and its perplexity/eval
  tools are the judges there; do not modify them, only run them.
- Timebox: if Part B has no verified verdict after ~3 focused candidate
  attempts, STOP and report honestly — an "attempted, blocked by X" record with
  evidence beats a forced claim.
- omoe's own judges/oracle rules apply unchanged in this worktree.

## 3. Part A — rubric scoring (evidence-cited)
1. Build llama.cpp with CUDA; record sha, cmake flags, GPU.
2. Name the unit of optimization (expected: one ggml CUDA op/kernel — state it).
3. Score A1–A5 per FORMALIZATION §4. Specific evidence to check (verify, don't
   assume — these are hypotheses from our side):
   - A2: `test-backend-ops` — per-op backend-vs-CPU-reference check with
     tolerance. Does it cover your unit? One command? Verdict token?
   - A4: `llama-bench` as the in-loop measurement primitive; does anything name
     the bottleneck (launch- vs compute-bound), or only end-to-end tok/s?
   - A3: is there ANY calibrated per-change acceptance gate (threshold +
     known-broken control), or only perplexity tools run ad hoc?
   - A1: how many files does a one-kernel change touch (probe: swap/modify one
     op's CUDA path)? Global-state entanglement (ggml_context, backend dispatch)?
   - A5: wall-clock one full edit→build→check→bench cycle (incremental build).
4. Write `docs/RUBRIC-llamacpp.md`: the five-row table + total, one evidence
   line per cell, plus a 5-line comparison row vs omoe/SGLang columns.

## 4. Part B — one cycle inside llama.cpp
1. Pick ONE small op with `test-backend-ops` coverage (candidates: rms_norm,
   rope, softmax — prefer whatever profiling of batch=1 decode says is hot,
   cheapest first).
2. Baseline: `llama-bench` decode tok/s (median of 5) + greedy tokens on 3 fixed
   prompts + perplexity on a small standard set. Record all three BEFORE.
3. Make ONE candidate change (reuse-first: a better existing kernel/algorithm,
   a fusion, a launch-config fix — not a from-scratch rewrite).
4. Verify: `test-backend-ops` green for the op → greedy tokens unchanged on the
   3 prompts (or a justified top-1-agreement argument if they flip) → perplexity
   delta within noise. THEN measure: llama-bench median-of-5.
5. Verdict: WIN (faster + verified) or REJECT (slower / failed verify / not
   capturable) — either way, keep the diff as `runs`-ready `llamacpp-cycle.patch`
   in the worktree and record the numbers.

## 5. Report (write to RESULT.md)
- Part A: the scored table (paste from RUBRIC-llamacpp.md) + the single most
  surprising cell with its evidence.
- Part B: op chosen and why; the before/after ledger (tok/s, tokens, ppl);
  verdict + the patch file name; what the loop FELT like vs omoe —
  which axis predicted the friction you actually hit (this sentence is paper
  material: does the rubric predict lived experience?).
- llama.cpp sha, build flags, GPU, all environment details.
- Cost: wall-clock (`.task-started` → now, UTC), candidates tried per part.

## 6. Finish
1. Commit on this branch (RUBRIC-llamacpp.md + RESULT.md + the .patch).
2. Print: `TASK-DONE llamacpp-transfer`

## 7. Environment
- Any CUDA box (B300 conda env `ane` fine; Part A's static scoring even works
  CPU-only, but Part B needs the GPU). cmake + CUDA toolkit required.
- Clone llama.cpp into the scratch/SFS area, NOT into this worktree; only the
  artifacts (rubric doc, patch, report) live here.
- Qwen3-4B GGUF: `hf download` a bf16 or q8_0 GGUF build of Qwen3-4B (record
  exactly which file); do not spend >30 min hunting quants — q8_0 is fine.

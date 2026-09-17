# TASK: Ollama Q8_0 deployment-anchor board — Qwen3.5-2B / RTX 5070 — MEASUREMENT class

ASSISTED edge cell (CAMPAIGNS cell 6; EXPERIMENT §5b A3). Measurement task: no
engine edits, no optimization chase — A4 headroom N/A. Rationale: Q8_0 is
ollama's real-world deployment class; the existing F16 board is the
precision-parity comparison, not the deployment one (owner decision
2026-07-18, QUALITY-EVAL §1 two-board rule).

**Depends on:** `tasks/eval-quality-bringup.md` for the vendored WikiText-2
slice and Tier-2 harness. If dispatched before it lands, produce the timing
board + llama-perplexity Δppl (self-contained) and mark Tier-2 columns
PENDING.

## 1. Target (fixed)
- Model: Qwen3.5-2B — ollama tags F16 AND Q8_0 (record exact digests);
  optional third column Q4_K_M (ollama's de-facto default pull).
- Hardware: the RTX 5070 laptop box, same session for all rows.
- Workload: `bench_ollama_std` @ depth 4096 and 8192, n_gen=128, median of
  ≥5 repeats per row.
- Rows: ollama-F16, ollama-Q8_0, (Q4_K_M), omoe-current-main (record env
  flags; include lm_head-fp8 only if BACKLOG B4 has landed by dispatch time).

## 2. Boards to produce (QUALITY-EVAL §1)
1. **Parity board** (unchanged claim class): omoe-bf16 vs ollama-F16.
2. **Deployment board** (NEW): omoe best shipping config vs ollama-Q8_0.
   Every row carries quality columns per QUALITY-EVAL §4:
   - ollama side: `llama-perplexity` on the vendored WikiText-2 slice, F16 vs
     Q8_0, reported as within-engine Δppl;
   - omoe side: Tier-1 Δppl artifact for any semantic-class config in the row;
   - both sides: Tier-2 scores when the harness is available.

## 3. Expectation, recorded up front
Q8_0 halves weight bytes on a memory-bound decode path — **ollama-Q8 beating
omoe-bf16 on t/s is an expected finding, not a failure.** The point of the
deployment board is to define the target that omoe quant coverage must close
*with quality evidence attached*, not to protect the parity result. Report
whatever the numbers are.

## 4. Ground rules + budget
- No engine code changes. ollama server settings pinned and recorded
  (`num_gpu`, context length, flash attention flag if any).
- Same-session, same-box rows only; no cross-day mixing (contention lesson,
  EXPERIENCE 2026-07-12 D2).
- Budget (A4): one session, ≤3h wall.

## 5. Report
Both boards → RESULT.md and `docs/PROGRESS.md` (new deployment section),
digests + manifest included; EXPERIENCE.md line (MEASUREMENT). Print
`TASK-DONE qwen35-2b-rtx5070-ollama-q8-anchor`.

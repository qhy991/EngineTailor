
# TASK native-prefill-sliding-attention-a: Stage 4 — sliding-window prefill attention (exact re-tiling first, then a faithful NAX band)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**Done only when:** a full judge trial of the final HEAD has returned or R0's STOP fired; `RESULT.md` with valid front
matter ending `TASK-DONE native-prefill-sliding-attention-a`; `worker_handoff` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** Stage-4 lane tip **`<BASE>`**. **Reference R:** judge trial **<R_TRIAL>** (tree == base runtime): <R_SUITE> s;
  cells <R_TABLE>.
- **Integration rule (pre-registered; governs `regressions`).** Two cases, decided by the rung that is committed:
  - **Exact rung only** (chunk outputs `array_equal` to the base, so tokens are identical): per prompt length the TTFT sum
    ≤ 1.02 × R's sum **and** the e10k and e100k sums ≤ R's sums; every cell TPOT ≤ R.
  - **Faithful rung** (outputs may change, so MTP acceptance and per-cell decode content may move): per prompt length the
    TTFT sum ≤ 1.02 × R's sum, and the e100k sum ≤ 0.97 × R's; **every cell TPOT ≤ 1.01 × R** (pre-registered content
    allowance: the change is prefill-only, and a 1% TPOT move is within the per-cell content noise of a different greedy
    text); semantic PASS and 0 garbled (judge); the teacher-forced gate score is recorded and reported next to 98.438%.
  - `WIN` = rule + suite ≤ 0.95 × R; `ENABLE` = rule + suite < R.
- **Judge, memory hygiene, lock, engine interpreter:** as `tasks/native-verify-loop-mix-exact-a.md` section 0. Request ids
  `native-prefill-sliding-attention-a-<fast|full>-<n>`.
- **Time (hard).** Wall 240 min. R0 by dispatch + 45 min. Nothing committed by dispatch + 160 min → STOP without a trial.
  Full trial started no later than dispatch + 190 min. Commit nothing after the full trial.

## 1. Hypothesis (manager)

- `kernels.banded_sink_attention` routes sliding-window prefill chunks (40 of 48 visits, window = R = 1024) to the vendored
  oMLX `flash_banded_attention` (`vendor/kernels.py`, SIMD, 128 threads per 32 queries). Stage-3 T1's e100k capture:
  **2.54 s per e100k request** (2126 calls × 1196 µs) ≈ **22 TFLOP/s**, while the full-attention visits run the exact NAX
  kernel `vendor/prefill_attention.py nax_full_attention` at ≈ **125 TFLOP/s** (3.97 s for 8 visits over the whole
  context). `planning-drafts/prefill-price-e100k-from-T1.txt`; T1 (Stage 4) R6f restates it against R.
- **Rung A (exact).** Re-tile `flash_banded` without changing any query row's arithmetic: same per-query key order, same
  online-softmax update sequence, same FP32 expressions; change only the work mapping (queries per threadgroup, K/V tile
  staging in threadgroup memory shared by the queries of a tile, simdgroup layout). Exact by construction; check
  `array_equal` per call on real chunks. Expected 1.5–2.5×, i.e. −0.8..−1.5 s per e100k request.
- **Rung B (faithful).** The NAX full-attention kernel restricted to the KV tiles that intersect each query tile's
  1024-key band (sinks, rel bias band and causality in-kernel as in `nax_full_attention`). Expected ≥ 60 TFLOP/s, i.e.
  −1.6..−2.0 s per e100k request (≈ 1.1–1.3% of the suite incl. e10k).
- Rung B only if rung A misses its bar; never both as defaults without a paired comparison between them.

**Falsifiers (pre-registered).**
- Rung A: standalone at the production shapes (real e100k chunks, 2048 queries, window 1024) < 1.5× `flash_banded`, or
  any `array_equal` failure → not committed.
- Rung B: standalone < 2× `flash_banded`, or max/mean abs error vs an FP32 reference > 1.5× `flash_banded`'s on the same
  real chunks → not committed.
- Task-level STOP: neither rung passes its standalone bar at R0/R1.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 45 min):** extract real Q/K/V/rel/sink for a few e100k and e10k chunks (one instrumented prefill under the
   lock); time `flash_banded` and `nax_full_attention`-style tiles; FP32 reference errors for the stock kernel.
2. **R1 rung A**, then (only if A fails) **R2 rung B**; one kill switch each (`ENGINETAILOR_INKLING2_SLIDING_RETILE`,
   `ENGINETAILOR_INKLING2_SLIDING_NAX`), shape-scoped like `_use_full_nax`; decode/verify byte-for-byte unchanged.
3. **Paired protocol (prefill):** five AB/BA pairs of e100k and e10k TTFT in one process; every pair positive at e100k,
   median > 0; e1k TTFT within 2%.
4. **Identity / fidelity:** rung A — chunk outputs `array_equal`, tokens identical on all six cells; rung B — the error
   table, the six cells' texts compared to the base (report first divergence position per cell), semantic judge.
5. Judge `fast`, then `full`; `gate_native_judge`; RESULT; `worker_handoff`.

## 3. Boundaries

Scope: `vendor/kernels.py`, `vendor/prefill_attention.py`, `vendor/model_impl.py` (routing only). Never edit the
protected files (as the Stage-3 contracts list them). No installs, pushes or sudo.

## 4–6. RESULT / self-check / paired protocol

As `tasks/native-verify-gpu-residual-a.md` sections 4–6 with this slug, direction `native-prefill-sliding-attention-nax`,
the rule above, and the prefill paired protocol of section 2.3.

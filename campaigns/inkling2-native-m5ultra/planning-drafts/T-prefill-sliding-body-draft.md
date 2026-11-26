
# TASK native-prefill-sliding-attention-a: Stage 4 — sliding-window prefill attention (exact re-tile first, faithful NAX band second)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-prefill-sliding-attention-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-prefill-sliding-attention-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`<BASE>`**. MTP on, DSpark depth 2, exact verify. Merge nothing.
- **Reference R:** **judge ledger trial <R_TRIAL>** (tree == base runtime, same host, today): **ADMITTED <R_SUITE> s**.
  `metric_before: <R_SUITE>`. Cells (ledger values; TTFT s / TPOT ms):

<R_TABLE>

- **Integration rule (pre-registered; governs `regressions`).** Decided by the rung that is committed:
  - **Exact rung only** (every chunk's attention output `array_equal` to the base, so tokens are identical): for each
    prompt length the TTFT sum ≤ 1.02 × R's sum (<R_TTFT_SUMS>) **and** the e10k and e100k sums ≤ R's sums; every cell
    TPOT ≤ R.
  - **Faithful rung** (outputs may differ from the base): per prompt length the TTFT sum ≤ 1.02 × R's sum and the e100k
    sum ≤ 0.97 × R's; **every cell TPOT ≤ 1.01 × R** (pre-registered content allowance: the change is prefill-only, and a
    different greedy text moves MTP acceptance and per-cell decode content); semantic PASS and 0 garbled (judge); the
    recorded teacher-forced gate score reported next to 98.438%.
  - `WIN` = rule + suite ≤ <WIN_BAR> s (−5% vs R); `ENABLE` = rule + suite < <R_SUITE> s. Write `regressions: none`
    **only** when the rule holds.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids
  `native-prefill-sliding-attention-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request
  stays queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 240 min. R0 decides by dispatch + 45 min. If nothing is committed by dispatch + 160 min, STOP
  without a trial. **Start the full trial no later than dispatch + 190 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is.** `kernels.banded_sink_attention` sends every BF16 sliding-window prefill chunk (40 of the 48
  visits per chunk; window = R = 1024) to `flash_banded_attention` (`vendor/kernels.py`, `_FLASH_SOURCE`). Stage-3 T1's
  e100k capture (`campaigns/inkling2-native-m5ultra/planning-drafts/prefill-price-e100k-from-T1.txt`, prefill code
  unchanged since): **2.54 s per e100k request** (2126 calls × 1196 µs), ≈ **22 TFLOP/s**, while the exact NAX
  full-attention kernel (`vendor/prefill_attention.py nax_full_attention`) runs ≈ 125 TFLOP/s and the box's BF16 matmul
  anchor is 117.8 TFLOP/s (Stage-4 T1 R3). Restated against R: ≈ 2.45 s per e100k request; ≈ 4.9 s of the suite for the
  two e100k cells, ≈ 0.5 s more at e10k. 1 s of suite ≈ 0.31%.
- **Why it is slow (from the source).** One threadgroup = 32 queries (4 simdgroups × 8 rows) × D = 128. Per 16-key block
  it stages K and V into threadgroup memory (BF16 → half), then does 2 × 16 small `simdgroup_multiply_accumulate`s per
  simdgroup between **two `threadgroup_barrier`s**; ≈ 66 blocks per tile. The work per barrier is tiny and nothing
  overlaps the next block's loads.
- **Rung A (exact; first).** Re-tile without changing any query row's arithmetic. The per-row sequence is: Q fragments
  in half; per absolute 16-aligned key block k0 = 16j, S = Q·Kᵀ by `simdgroup_multiply_accumulate` over D/8 in order;
  scale, mask, rel bias; row max across the 4 lane pairs; `m_new`, `factor = exp2(m − m_new)`, P in half, `rsum`;
  O ← O·factor + P·V over D/8 × BK/8 in order; final `1 / l`. Mappings that keep that sequence for every row:
  - **more queries per threadgroup** (BQ 64 or 128: 8 or 16 simdgroups sharing each staged K/V block). Blocks stay
    16-aligned in absolute key index, so a row's visible blocks are the same; the extra leading/trailing blocks a larger
    tile adds are **fully masked for that row**, and a fully masked block is an exact no-op (rmax = −∞ → m_new = m,
    factor = exp2(0) = 1, p = 0, rsum = 0, O·1 + 0·V = O). Check the −0.0 corner (`array_equal` treats ±0 as equal; say so);
  - **double-buffered staging** (load block j+1 while computing block j; one barrier per block);
  - **larger staging blocks** (BK 32/64) processed as consecutive 16-key sub-steps with the same per-sub-step online
    softmax update.
  Expected 1.5–2.5× on this kernel: −0.8..−1.5 s per e100k request, ≈ −0.5..−1.0% of the suite.
- **Rung B (faithful; only if rung A misses its bar).** The NAX full-attention kernel restricted to the KV tiles that
  intersect each query tile's 1024-key band (sinks, rel band and causality in-kernel as in `nax_full_attention`).
  Expected ≥ 60 TFLOP/s: −1.6..−2.0 s per e100k request (≈ −1.1..−1.3% of the suite incl. e10k).
- Never both as defaults without a paired comparison between them.

**Falsifiers (pre-registered).**
- **Rung A:** standalone at the production shapes (real e100k and e10k chunks: 2048 queries, window 1024, HQ 24, HKV 8,
  D 128) < 1.5× `flash_banded`, or any per-call `array_equal` failure → not committed.
- **Rung B:** standalone < 2× `flash_banded`, or max / mean abs error vs an FP32 reference > 1.5× `flash_banded`'s on the
  same real chunks → not committed.
- **Task-level STOP:** neither rung passes its standalone bar by dispatch + 120 min.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 45 min).** One instrumented e100k and one e10k prefill under the lock: dump real Q/K/V/rel/sink for ≥ 4 chunks
   (first, middle, last of e100k; one of e10k). Time `flash_banded` (best of ≥ 5, one command buffer, dependent chain) and
   compute its FP32-reference error. Write `runs/native-prefill-sliding-attention-a/r0/price.json`.
2. **R1 rung A** (`ENGINETAILOR_INKLING2_SLIDING_RETILE`, default on when committed): sweep BQ ∈ {32, 64, 128} ×
   double-buffer on/off × BK ∈ {16, 32, 64}; `array_equal` per variant on every dumped chunk **before** timing it; pick
   the fastest exact one. Shape-scoped like `_use_full_nax`; decode, verify and full-attention visits byte-for-byte
   unchanged.
3. **R2 rung B** (`ENGINETAILOR_INKLING2_SLIDING_NAX`), only if R1 fails its bar.
4. **Paired protocol (prefill).** One process under the lock, model + draft loaded once, MTP on. Five pairs
   **AB BA AB BA AB** of e100k TTFT and e10k TTFT (one request each per arm, `mx.clear_cache()` between); every e100k
   pair positive, median > 0; e1k TTFT within 2%; e1k TPOT/256 not worse by > 0.5%.
5. **Identity / fidelity.** Rung A: chunk outputs `array_equal` (every sliding visit of the dumped chunks), then tokens
   identical to the base on all six judge cells at full length and the gate prompts × 128, MTP-on == MTP-off. Rung B: the
   error table, the six cells' texts vs the base (first divergence position per cell), and the semantic arm.
6. Judge `fast`, then `full`, on the final HEAD; `gate_native_judge` + negative control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-engine-design/SKILL.md` (prefill specialization), `skills/enginetailor-acceptance/SKILL.md`
(exact vs faithful), `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`),
`skills/metal-profile-report/SKILL.md`. KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'flash attention
metal simdgroup matrix threadgroup tile' --limit 5` and `… 'sliding window attention banded kernel' --limit 5`; cite page ids.

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/prefill_attention.py`, `vendor/model_impl.py` (routing only).
- Decode, verify and the draft are byte-for-byte unchanged. No EOS, position, prompt or cell special-casing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–6. RESULT / self-check / paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-prefill-sliding-attention-nax`, `metric_before: <R_SUITE>`, `direction_evidence:
RESULT.md,runs/native-prefill-sliding-attention-a/r0/price.json`, the rule above vs trial <R_TRIAL>, and the prefill
paired protocol of section 2.4 in place of section 6's decode protocol.

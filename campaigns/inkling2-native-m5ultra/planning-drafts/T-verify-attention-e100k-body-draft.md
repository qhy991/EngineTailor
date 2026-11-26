
# TASK native-verify-attention-e100k-a: Stage 4 — stream the long-context verify attention closer to the roof (exact)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-attention-e100k-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-attention-e100k-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`<BASE>`**. MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial <R_TRIAL>** (<R_TREE_NOTE>): **ADMITTED <R_SUITE> s**. `metric_before: <R_SUITE>`.
  Cells (ledger values; TTFT s / TPOT ms):

<R_TABLE>

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (<R_TTFT_SUMS>), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ <WIN_BAR> s
  (−5% vs R); `ENABLE` needs the rule and suite < <R_SUITE> s. Write `regressions: none` **only** when the rule holds.
  - Host note (evidence, not a rule change): today's four trials of one runtime span 320.42–321.93 s, and the e1k TTFT sum
    moved +1.9% between 01:20Z and 04:00Z on an unchanged tree (`evidence/PREREG-lmhead-screen-reference-20261126T0400Z.md`).
    Your change does not touch prefill; report your own same-session prefill A/B so a TTFT reading can be judged.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-attention-e100k-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays
  queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 270 min. R0 decides by dispatch + 60 min. If nothing is committed by dispatch + 180 min, STOP
  without a trial. **Start the full trial no later than dispatch + 215 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is** (manager attribution of the worker capture `native-s4-floor-reanchor-a-e100k-1` of `3b7c0bc2`,
  decode window only, 61 cycles: `campaigns/inkling2-native-m5ultra/planning-drafts/e100k-decode-attribution-3b7c0bc2.txt`).
  The e100k verify cycle is 21.78 ms untraced; named kernels: attention 5.16, experts 4.53, glue 3.73, dense 2.28,
  lm_head 0.80 ms/cycle. The single largest row is the full-attention pass 1,
  `et_inkling2_xattn_pass1_rows<…, L 3, WINDOW 0, BLOCKS 128>`: **8 calls/cycle × 557 µs = 4.385 ms/cycle**.
  - Each call streams one full layer's K + V at ≈ 102.4k keys: 102,464 × 8 KV heads × 128 × 2 B × 2 = **419.7 MB** →
    **753 GB/s ≈ 69%** of the in-session read anchor (1094 GB/s; dependent BF16 streaming fit 1097–1146 GB/s, Stage-4 T1
    R3). Floor ≈ 384 µs per call = 3.07 ms/cycle; **gap ≈ 1.33 ms per e100k cycle**.
  - Suite weight: ≈ 4,608 e100k verify cycles per suite (512 + 4,096) → 1 ms/cycle at e100k ≈ 4.6 s ≈ 1.4%; e10k adds a
    tenth of the bytes per cycle over ≈ 5,300 cycles.
- **Why it is below the roof (from the source, `vendor/kernels.py _XATTN_PASS1` / `_XATTN_PASS1_ROWS`).** Grid = 8 KV
  heads × 128 blocks = 1024 threadgroups of GQA × L = 9 simdgroups. Every simdgroup loads **the same** K and V rows of its
  KV head itself (8-byte loads per lane, TK = 4 keys in flight), so each key is read 9× from device memory/L1 per
  threadgroup and memory-level parallelism per byte is low.
- **Exact levers (the per-(row, block) arithmetic is untouched):**
  1. **Cooperative staging.** The 288 threads of a threadgroup load each TK-key slab of K and V once (16-byte loads)
     into threadgroup memory; every simdgroup then reads its lanes' elements from there and runs the identical sequence
     (same `qk_per_thread` slice, `simd_sum`, rel-bias add, online max / `fast::exp` / sum, `o = o·factor + exp·v`, in
     the same key order i = block, block + BLOCKS, …, same TK grouping and same tail loop). Loaded values are the same
     BF16 bits, so the output is bit-identical.
  2. **Deeper prefetch / double buffering** of those slabs (loads of slab j+1 overlap compute on slab j).
  3. Pass 2 and `BLOCKS = 128` are **unchanged** (changing the partition changes the arithmetic and breaks MTP-on ==
     MTP-off, because the 1-row decode runs MLX's `sdpa_vector_2pass` with the same partition).
  Sliding-window layers (`WINDOW 1024`, 8.3 µs × 39/cycle) may take the same kernel if it is exact there too; not required.
- **Expected.** 69% → 85–92% of the anchor: **−0.8..−1.1 ms per e100k cycle**, ≈ **−0.1 ms per e10k cycle**:
  suite **−1.2..−1.8%**. e1k unchanged.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** at the production shape (real K/V of an e100k verify, L = 3, full layer), no exact variant is
  ≥ 1.15× faster than the current pass 1 (i.e. < 0.5 ms/cycle at e100k), or none is `array_equal` to it.
- **Per rung:** not `array_equal` per call (every full-attention visit of real e100k and e10k verify cycles, partials +
  sums + maxs and the pass-2 output), or the paired e100k TPOT gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 60 min).** Under the lock, one e100k request with a hook that keeps the inputs of ≥ 3 full-attention verify
   calls (q, K/V views, rel, sink, base) and one e10k request likewise (no behaviour change). Model-free on those inputs
   (dependent chain, best of ≥ 5, one command buffer): the current pass 1; candidate variants (staging slab TK ∈ {4, 8, 16},
   double buffer on/off, threads per load); `array_equal` of partials / sums / maxs **before** timing a variant. Write
   `runs/native-verify-attention-e100k-a/r0/price.json` and apply the task-level STOP.
2. **R1.** The fastest exact variant behind `RUNTIME_V_XATTN_STAGE` (default on when committed; off = the current
   kernel). Full layers only unless the sliding variant is also exact and faster. Prefill, the 1-row decode (MLX SDPA) and
   the draft are byte-for-byte unchanged.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the
   3 gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. **Paired protocol** (section 6), then **judge** `fast`, then `full`, on the final HEAD. Then `gate_native_judge` +
   negative control, RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`. KernelWiki:
`/Users/infini-studio/src/metal-kernelwiki/mwiki query 'decode attention split-k kv streaming bandwidth threadgroup memory' --limit 5`
and `… 'sdpa vector 2pass metal' --limit 5`; cite page ids. Prior art: `runs/native-verify-attention-exact-a/RESULT.md`
(the rows-in-threadgroup proof).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py` (routing / switch only).
- Prefill, 1-row decode and the draft are byte-for-byte unchanged. Outputs token-identical to the base. No EOS, position,
  prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md / 5. Self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-verify-attention-e100k`, `metric_before: <R_SUITE>`, `direction_evidence:
RESULT.md,runs/native-verify-attention-e100k-a/r0/price.json`, and the rule vs trial <R_TRIAL>.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, model and draft loaded once, MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off; B = on.
- **Primary metric.** TPOT over 128 decode tokens at **e100k**.
- **Guards.** e1k TPOT over 256 tokens must not regress by > 0.5%; e10k TPOT over 128 tokens must not regress; e100k
  TTFT within 1% (prefill untouched).
- **Pass rule.** Every e100k pair positive, the median > 0, the guards hold. No dropped pairs, no re-runs, no optional
  stopping.

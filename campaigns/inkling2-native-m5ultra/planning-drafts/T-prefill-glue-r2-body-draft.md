
# TASK native-prefill-glue-r2-a: Stage 4 — exact fusion of the remaining e100k prefill glue

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-prefill-glue-r2-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-prefill-glue-r2-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`<BASE>`**. MTP on, DSpark depth 2, exact verify. Merge nothing.
- **Reference R:** **judge ledger trial <R_TRIAL>** (<R_TREE_NOTE>): **ADMITTED <R_SUITE> s**. `metric_before: <R_SUITE>`.
  Cells (ledger values; TTFT s / TPOT ms):

<R_TABLE>

- **Integration rule (pre-registered; governs `regressions`).** Exact change only (prefill chunk outputs `array_equal` to
  the base, so tokens are identical): for each prompt length the TTFT sum ≤ 1.02 × R's sum (<R_TTFT_SUMS>) **and** the
  e100k sum ≤ R's e100k sum; every cell TPOT ≤ 1.005 × R (decode is untouched; the allowance is the host's same-tree
  TPOT spread today, trials 59/62: +0.40..+0.81%). `WIN` = rule + suite ≤ <WIN_BAR> s (−5% vs R); `ENABLE` = rule + suite
  < <R_SUITE> s. Write `regressions: none` **only** when the rule holds.
  - **Host note (read before the full trial).** On an unchanged tree today the e100k TTFT level moved ≈ +2% within an hour
    (`campaigns/inkling2-native-m5ultra/evidence/PREREG-small-kernel-reference-20261126T0850Z.md`). Your lever *is* TTFT,
    so your own same-session interleaved prefill A/B (base vs HEAD, A B B A A B, one process each) is the evidence the
    manager reads next to the judge; run it before the full trial and record thermal level per process.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids
  `native-prefill-glue-r2-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays queued:
  poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **No-commit outcome.** If you end without a candidate commit, the independent verifier shows RED (the gate binds the
  exact commit); that is expected, report the STOP normally.
- **Time (hard).** Wall 240 min. R0 decides by dispatch + 45 min. If nothing is committed by dispatch + 150 min, STOP
  without a trial. **Start the full trial no later than dispatch + 185 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is** (manager attribution of the prefill window of capture `native-s4-floor-reanchor-a-e100k-1`,
  prefill code unchanged since: `campaigns/inkling2-native-m5ultra/planning-drafts/prefill-glue-e100k-3b7c0bc2.txt`). The
  e100k prefill is 25.7 s: experts 7.01, attention 6.51, dense 4.31, **glue 3.55 s** named. The largest glue rows per
  e100k request:

  | kernel (source) | s | calls | median |
  |---|---:|---:|---:|
  | `et_inkling2_prefill_mix_tail` (`kernels.prefill_mix_tail`) | 0.453 | 2457 | 89.0 µs |
  | `vs_Multiplyfloat32` (bimodal: median 1.2 µs, mean 120 µs — find the large calls) | 0.402 | 3346 | 1.2 µs |
  | compiled softcapped swiglu (`model_impl._softcapped_swiglu`, prefill MoE) | 0.331 | 2446 | 139.5 µs |
  | `et_inkling2_prefill_mix_head` | 0.287 | 2832 | 44.9 µs |
  | `g2_Multiplybfloat16` (prefill `y * s13` post-scale before the swiglu) | 0.189 | 2243 | 86.0 µs |
  | `omlx_inkling2_attn_res_{3_1,1_4,2_1,4_1}` | 0.513 | 6081 | 76–125 µs |
  | `et_inkling2_moe_combine_sorted` | 0.152 | 2246 | 68.3 µs |
  | `gather_front` | 0.134 | 2460 | 55.6 µs |

- Most of it is **bandwidth-bound elementwise traffic on [2048 × …] FP32/BF16 tensors** (e.g. the swiglu reads the
  strided gate/up halves of `y` and writes `act`; `y * s13` is a full read + write of `y` just before it). The exact
  lever is **removing round trips**, not faster arithmetic:
  1. `y * s13` + `_softcapped_swiglu` as one kernel (same per-element expressions: the BF16 multiply rounded to BF16, then
     the FP32 chain of `_softcapped_swiglu`, same `tanh`/`sigmoid` as MLX's compiled kernel — `array_equal` decides);
     ≈ −0.2..−0.3 s;
  2. the large `vs_Multiplyfloat32` calls folded into their producer or consumer;
  3. `attn_res` for prefill rows: one threadgroup per token row is fine at 2048 rows, but check whether its sources are
     re-read across the Q queries; same arithmetic sequence per output.
- **Expected.** −0.5..−1.0 s per e100k request (e10k ≈ a tenth): suite **−0.35..−0.7%**. Decode untouched.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** R0 prices < 0.4 s per e100k request of fusible glue, or no fused variant is `array_equal`.
- **Per rung:** not `array_equal` per call on real prefill chunks (e1k, e10k, e100k first/middle/last), or the paired e100k
  TTFT gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 45 min).** Under the lock, one e100k and one e10k prefill with a hook that keeps the inputs of the candidate
   glue calls for ≥ 3 chunks (first / middle / last; no behaviour change). Identify the large `vs_Multiplyfloat32` calls by
   shape. Model-free per candidate: dependent chain, best of ≥ 5, one command buffer; `array_equal` **before** timing.
   Write `runs/native-prefill-glue-r2-a/r0/price.json`; apply the STOP.
2. **Rungs** by price, one kill switch each (`RUNTIME_P_*`, default on when committed), prefill-only (decode and the exact
   verify byte-for-byte unchanged).
3. **Paired protocol (prefill):** one process under the lock, model + draft loaded once, MTP on; five pairs
   **AB BA AB BA AB** of e100k TTFT and e10k TTFT (one request each per arm, `mx.clear_cache()` between); every e100k pair
   positive and the median > 0; e1k TTFT within 2%; e1k TPOT/256 not worse by > 0.5%.
4. **Identity:** chunk outputs `array_equal`; tokens identical to the base on all six judge cells at full length and the
   gate prompts × 128; MTP-on == MTP-off.
5. **Same-session prefill A/B** (section 0 host note), then judge `fast`, then `full`; `gate_native_judge` + negative
   control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-profiling/SKILL.md`. Prior art: `runs/native-prefill-glue-b/RESULT.md`
(Stage 2, the first prefill glue round and its exactness method).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py`, `vendor/fused_glue.py`.
- Decode, exact verify and the draft byte-for-byte unchanged. No EOS, position, prompt or cell special-casing. No
  arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–5. RESULT / self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-prefill-glue-r2`, `metric_before: <R_SUITE>`, `direction_evidence:
RESULT.md,runs/native-prefill-glue-r2-a/r0/price.json`, the rule above vs trial <R_TRIAL>, and the prefill paired protocol of
section 2.3 in place of the decode protocol.

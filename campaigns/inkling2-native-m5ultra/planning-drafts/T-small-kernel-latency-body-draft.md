
# TASK native-verify-small-kernel-latency-a: Stage 4 — the latency-bound small kernels of the verify cycle (exact)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-small-kernel-latency-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-small-kernel-latency-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`<BASE>`**. MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial <R_TRIAL>** (<R_TREE_NOTE>): **ADMITTED <R_SUITE> s**. `metric_before: <R_SUITE>`.
  Cells (ledger values; TTFT s / TPOT ms):

<R_TABLE>

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (<R_TTFT_SUMS>), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ <WIN_BAR> s
  (−5% vs R); `ENABLE` needs the rule and suite < <R_SUITE> s. Write `regressions: none` **only** when the rule holds.
  - Host note (evidence, not a rule change): on an unchanged tree today the e1k TTFT sum has moved by +1.9% between trials
    a few hours apart. Your change must not touch prefill; report your own same-session prefill A/B.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-small-kernel-latency-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request
  stays queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 270 min. R0 decides by dispatch + 60 min. If nothing is committed by dispatch + 180 min, STOP
  without a trial. **Start the full trial no later than dispatch + 215 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **The lesson of unit 5** (`runs/native-verify-attention-e100k-a/RESULT.md`): an exact decode kernel at 69% of the byte
  roof was bound by its per-key `simd_sum` shuffles, not DRAM; a transpose-reduce on `simd_sum`'s own xor tree plus
  wider register tiles made it 1.185× faster **bit-exactly**. The cooperative staging the manager proposed was slower.
  So: test loads-only and no-reduction copies first, then fix the actual bound.
- **The candidates** (manager attribution of the decode window of capture `native-s4-floor-reanchor-a-e100k-1`, 61 cycles;
  `campaigns/inkling2-native-m5ultra/planning-drafts/decode-small-kernels-3b7c0bc2.txt`; these kernels are
  context-independent and unchanged since, so e1k costs the same):

  | family (source) | calls / cycle | median | ms / cycle | bytes per call | why it looks latency-bound |
  |---|---:|---:|---:|---|---|
  | `et_inkling2_loopmix_down` (`kernels.loopmix_down_pair`, `_loopmix_tail_kernel("down")`) | 47.2 | 12.7 µs | **0.597** | 0.59 MB BF16 | ≈ 46 GB/s; grid `(sgs_total·64, n·rows)` is a handful of threadgroups; each lane's K-chain is long |
  | `omlx_inkling2_attn_res_{1_4,3_1,2_1,4_1,1_1}` (`kernels._attn_res_kernel`) | 119 | 3.8–8.8 µs | **0.695** | ≤ 0.2 MB | **one threadgroup per token row** (3 threadgroups at L = 3): dots over H = 2304, softmax, weighted sum |
  | `et_inkling2_multirow_gemv` float 3×2304×128 (router) | 47.2 | 6.4 µs | **0.300** | 1.18 MB FP32 | ≈ 184 GB/s (T1: dispatch-bound at its t0) |
  | `et_inkling2_loopmix_gates` | 47.2 | 4.2 µs | 0.242 | 0.59 MB | as `loopmix_down` |
  | `omlx_inkling2_route_topk` | 51.1 | 3.8 µs | 0.195 | tiny | 128-way top-8 per row |

  Sum ≈ **2.0 ms per verify cycle**; their byte floor is ≈ 0.1 ms. 1 ms per e1k cycle ≈ 15 suite s ≈ 4.8%.
- **Exact restructurings that keep every output's arithmetic sequence** (each output's partial sums over the same index
  sets, in the same order, reduced by the same tree, with the same final additions):
  - `attn_res`: the per-row partition is fixed by `TG` (thread h-stride), the `simd_sum` per simdgroup and the in-order
    `t += red[i][j]` over simdgroups. Spread one row's simdgroups over **several threadgroups** (each computes exactly one
    original simdgroup's `acc` and `simd_sum`), then a second pass sums `red` in the original j order, does the softmax
    and the weighted sum (itself parallel over h). Or keep one threadgroup and raise ILP. Price both.
  - `loopmix_down` / `loopmix_gates`: each lane's K-chain order is fixed (unit 2/4 of Stage 3 proved it against MLX
    `gemv_t`); more lanes per column would change it, but **more columns per launch, deeper load pipelining, or
    cooperative staging of the weight slab by extra loader threads** keep it.
  - router gemv / `route_topk`: more rows or outputs per launch; amortized reductions on the same tree.
- **Expected.** −0.4..−0.8 ms per verify cycle (all cells), suite **−1.9..−3.8%**.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** model-free at the production shapes with real inputs, the best exact variants of the top three
  families together save < 0.25 ms per verify cycle, or none is `array_equal`.
- **Per rung (one per family):** not `array_equal` per call on real decode + verify inputs, or the paired e1k TPOT gain not
  positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — price (≤ 60 min).** Under the lock, one e1k request with a hook that keeps the real inputs of every call of the
   five families for ≥ 3 verify cycles and ≥ 3 decode steps (no behaviour change). Model-free on those inputs (dependent
   chain, best of ≥ 5, one command buffer, warm compile): the current kernel; a loads-only copy; a no-reduction copy
   (unit 5's diagnosis); then candidate exact variants. `array_equal` **before** timing any variant. Write
   `runs/native-verify-small-kernel-latency-a/r0/price.json` and apply the task-level STOP.
2. **Rungs**, ordered by R0 price per hour of work, one `RUNTIME_*` kill switch each (default on when committed), the
   same change on the 1-row decode and the L-row exact verify, prefill byte-for-byte unchanged. Each: `array_equal` per
   call (decode + verify, every visit type), then logits / taps / KV / conv state bit-equal for full verify cycles and
   decode steps; then the paired protocol (section 6); **commit on pass**.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the
   3 gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. Judge `fast`, then `full`, on the final HEAD. Then `gate_native_judge` + negative control, RESULT.md and
   `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-launch-graph/SKILL.md`.
KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'small kernel latency occupancy few threadgroups apple gpu' --limit 5`
and `… 'simd_sum reduction tree shuffle cost' --limit 5`; cite page ids. Prior art: the unit-5 recipe
`runs/native-verify-attention-e100k-a/evidence/r1/recipes/simd-sum-transpose-reduce-exact.md`; Stage-3 loop-mix proofs
`runs/native-verify-loop-mix-exact-a/RESULT.md`, `runs/native-verify-glue-fusion-exact-b/RESULT.md` (R2).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py`, `vendor/fused_glue.py`, `vendor/mtp_draft.py`, `native.py`.
  - Prefill byte-for-byte unchanged. Outputs token-identical to the base; MTP-on identical to MTP-off.
  - No EOS, position, prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–6. RESULT / self-check / paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-verify-small-kernel-latency`, `metric_before: <R_SUITE>`, `direction_evidence:
RESULT.md,runs/native-verify-small-kernel-latency-a/r0/price.json`, and the rule vs trial <R_TRIAL>.

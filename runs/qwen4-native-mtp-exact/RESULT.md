---
slug: qwen4-native-mtp-exact
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none (opt-in MTP path is 47.7% slower; the default mtp=off path is untouched, re-measured 10.855 ms and GATE PASS 384/384)
metric_name: suite_tpot_ms
metric_before: 11.324
metric_after: 16.778
metric_direction: lower
sla_target: 8.5
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-speculative-verify-per-row-kernel-identity=DID_NOT_HOLD;speculative-acceptance-beats-the-bandwidth-wall=DID_NOT_HOLD;mlx-split-submit-speculative-verify=NOT_APPLICABLE;hybrid-gdn-speculative-rollback-rerun-dominates=NOT_APPLICABLE;length1-decode-optimizations-strand-the-speculative-verify=HELD;exact-gemv-wide-multivector-one-pass=HELD;exact-fusion-copies-the-stock-reduction-order=NOT_APPLICABLE
direction_id: qwen4-native-mtp-exact
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The shipped Lightning MTP verify is token-exact (384/384) but 47.7% slower in suite TPOT at every depth 1/2/3 because a k+1-row exact verify costs 12.2->15.7->16.6->17.5 ms for 1/2/3/4 rows against an 11.2 ms decode step, the speculative transaction adds 2.8-3.5 ms on top, and the head's one-step agreement with the trunk is only 0.41-0.74 (empty head cache) / 0.74-0.50 (history-folded), far below the >=0.85-0.98 one-step acceptance the cycle economics need.
direction_evidence: RESULT.md,runs/qwen4-native-mtp-exact/paired-ab-5blocks.json
direction_reopen_trigger: A k+1-row exact verify whose marginal row costs much less than a decode step (an exact wide-envelope close to the 5.3 ms weight-byte floor), or a prompt-primed head reaching >= 0.9 one-step acceptance at >= 2 tokens/cycle -- both re-priced with the same 5-block paired protocol.
summary: Opt-in bit-exact Lightning MTP verify implemented (default OFF, QWEN4_MTP_DEPTH>=1) - 384/384 identical tokens with zero swap growth, but 5/5 paired blocks lost at -47.7% suite TPOT; mechanism exact, economics falsified.
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Opt-In Bit-Exact Lightning MTP Verify (M5 Ultra)

**Status: STOP** (candidate measured, mechanism exact, acceptance rule not met)
**Hardware:** 1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, `applegpu_g17d`
**Model:** `Qwen/Qwen4-35B-A3B-FP8`, rev `7e689cc8aa1658cac9c3186dacd502852f312385` (33 shards, sha256-verified, 60.17 GB)
**Levers chosen:** (1) reuse the shipped `Qwen4ExpMTPModule` as a speculative drafter, (2) drive oMLX's row-exact multi-row verify + speculative-cache transaction in-process on the faithful `BatchQSAKVCache`. Depth sweep 1/2/3 = the 3 budgeted configurations.
**Commit:** `98177b89` on `task/qwen4-native-mtp-exact` (source only; `RESULT.md` and `runs/**` untracked by design).

## 0. Headline

| | MTP off (default, `QWEN4_MTP_DEPTH=0`) | MTP on (opt-in, depth 2) | Δ |
|---|---:|---:|---:|
| **`suite_tpot_ms` (median, 5 blocks)** | **11.324 ms** | **16.778 ms** | **+5.406 ms (+47.7% slower)** |
| e1k / e4k / e16k median TPOT | 10.851 / 11.438 / 11.665 ms | 16.509 / 15.386 / 18.408 ms | all three regress |
| Paired blocks won | — | **0 / 5** | win bar needs 5/5 |
| Min top-1 vs frozen capture | **100.000% (384/384)** | **100.000% (384/384)** | token-identical, bit-exact |
| Peak memory / swap growth | 65.79 GB | 65.79 GB | **+0.00 GB** |

Evidence: `runs/qwen4-native-mtp-exact/paired-ab-5blocks.json` (contract command
`QWEN4_MTP_DEPTH=2 python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5`).
The **exactness half of the win bar is met** (384/384 identical greedy tokens, zero
swap growth, same-session interleaved AB/BA). The **speed half is not**: every
block lost, at every depth.

Depth sweep (1 block, e1k, `runs/qwen4-native-mtp-exact/probe-stage.json`):

| config | e1k TPOT | e4k TPOT | tokens/cycle (e1k / e4k) | accepted |
|---|---:|---:|---|---:|
| mtp off | 10.816 ms | 11.475 ms | 1.000 | — |
| depth 1 | 16.456 ms | 13.575 ms | 1.416 / 1.636 | 0.42 / 0.64 |
| depth 2 | 16.583 ms | 15.361 ms | 1.448 / 1.658 | 0.45 / 0.66 |
| depth 3 | 18.357 ms | 17.028 ms | 1.465 / 1.658 | 0.47 / 0.66 |

Depth 1 dominates 2 and 3: the chained second proposal buys ~0.02 extra tokens for
~3 ms (head call + verify row). No depth configuration is within an order of
magnitude of the ≤ 8.5 ms WIN target.

## 1. What was built (kept, default OFF)

`enginetailor/models/qwen4/native.py` + `native_bench.py` (both on the contract's
`source_change_paths`):

* `QWEN4_MTP_DEPTH=N` (default `0`) selects the opt-in cycle; `0` leaves the
  default path byte-for-byte unchanged (early return in `generate`, no patch
  applied, head auto-attached only when `mtp_enabled`).
* `_mtp_draft_chain` — the head drafted with **oMLX's own pairing**
  (`batch_generator._chain_next_drafts`): the head sees `(hidden at position i,
  token at i+1)` and proposes a candidate for `i+2`; the first call is the
  per-cycle fold, later calls chain on the head's own hidden through its own cache.
* `_verify_forward` — ONE `k+1`-row target verify with **row-exact verify routing
  armed** (`set_verify_qmm_armed(True, row_exact=True)` + the KV undo stash), on
  the **`BatchQSAKVCache`** the default path decodes on.
* `commit_speculative_round(lm, cache, gdn_states, a, k+1)` commits the accepted
  prefix (the vendor transaction retains per-row GDN state; no kept-row re-run).
* Kill switches: `QWEN4_MTP_DEPTH=0` (off), `QWEN4_MTP_ROW_EXACT=0` (stock
  multi-row projections instead of `row_exact_qmv`), `QWEN4_MTP_TRACE=1` (per-cycle
  `draft/build/wait/host` attribution).
* `native.load()` now retains the outer VLM module on the lane handle: the head
  lives on the outer model and the language model holds only a **weakref** to it
  (`bind_mtp_owner`), so `lm.mtp_forward` raised "called without an attached head"
  until the owner was kept alive.

Every emitted MTP token is the trunk's own greedy argmax (acceptance compares
`draft[j]` against the verify row's argmax), so token identity with the MTP-off
path is structural, not statistical.

## 2. Evidence — why it is exact (mechanism held)

`runs/qwen4-native-mtp-exact/probe-verify-batch.json` (4-row windows, warm cache):

| construction | e1k | e4k | e16k |
|---|---|---|---|
| serial 1-row steps on the batch cache vs frozen capture | 100.0% | 100.0% | 100.0% |
| `k+1`-row verify on the **batch** cache, **row-exact armed** | tokens == serial | tokens == serial | tokens == serial |
| `k+1`-row verify on the batch cache, nothing armed | tokens == serial | tokens == serial | tokens == serial |
| `k+1`-row verify on the singleton `QSAKVCache` | tokens == serial | **50.0% (diverges)** | tokens == serial |

Two findings that shaped the implementation:

1. **The verify must run on the batch cache.** All the vendor's row-exact arms
   (`_row_exact_*_verify_eligible`, `_fused_rows`, `_gathered_text_verify_eligible`)
   require `type(cache) is QSAKVCache`, but the singleton cache is **not
   token-identical at e4k** — the same divergence class as this lane's recorded
   dead end "raw `QSAKVCache` (`QWEN4_BATCH_CACHE=0`) flipped e4k token 6". With the
   batch cache the generic `Qwen3_5BatchInvariantForward` verify reproduces the
   serial step at all three windows, and `QWEN4_MTP_DEPTH=2` passes the same
   `GATE PASS: top1=100.000% over 384 positions` as the default path.
   *(Note: per-row logits are **not** `array_equal` to the serial steps — only the
   argmax is — which is why
   `exact-speculative-verify-per-row-kernel-identity=DID_NOT_HOLD` in its literal
   `array_equal` form. Token identity, the property acceptance actually needs, held.)*
2. **Row-exact arming buys exactness but nothing else here.** With it and without
   it, tokens were identical and cost was the same (`probe-verify-batch.json`
   `batch_plain` vs `batch_row_exact`; `probe-stage-norex.log`), because the
   dominant verify cost is not the projection kernel.

## 3. Evidence — why it is slow (the measured economics)

`runs/qwen4-native-mtp-exact/probe-txn.json` (e1k, warm, median of 5, faithful
batch cache):

| rows | plain `lm(rows)` | with the speculative transaction | `row_exact` armed |
|---:|---:|---:|---:|
| 1 | 12.232 ms | 11.456 ms | 11.629 ms |
| 2 | 15.730 ms | **18.542 ms** | 18.296 ms |
| 3 | 16.581 ms | **20.112 ms** | 20.529 ms |
| 4 | 17.473 ms | 20.050 ms | 20.103 ms |

* A single decode step is **11.2–12.2 ms** at e1k.
* The first extra verify row costs **+3.5 ms**; rows 3–4 cost only **+0.9 ms** each.
  The wide one-pass *does* amortize (`exact-gemv-wide-multivector-one-pass=HELD`;
  the vendor's `row_exact_qmv` group tile reads each weight tile once per
  `rows_per_group`), so this is not a per-row-projection problem.
* The **speculative transaction itself adds +2.8 ms (r2) / +3.5 ms (r3)**, i.e.
  ~15% of the cycle, on top of the plain forward.
* Per-cycle attribution at e1k, depth 2
  (`runs/qwen4-native-mtp-exact/screen-trace-e1k.json`, 87 cycles):
  **draft 1.5 ms, build 19.7 ms, wait 1.6 ms, host 0.3 ms → 23.1 ms/cycle for
  1.45 tokens = 16.0 ms/token** (MTP off: 10.8 ms/token). The verify dominates and
  the residual device wait is tiny, so there is no split-submit headroom left
  (`mlx-split-submit-speculative-verify=NOT_APPLICABLE` — the vendor's
  `_EAGER_DISPATCH` already submits every layer during the build).

**Break-even arithmetic.** With acceptance `a` at depth `k`, parity needs
`verify(k+1) + k·h ≤ (a+1)·step`:
* depth 1 (verify 2 rows + txn ≈ 18.5 ms + 1.5 ms head): needs **a ≥ 0.85**.
* depth 2 (verify 3 rows + txn ≈ 20.1 ms + 2 × 1.5 ms): needs **a ≥ 0.98**.
* depth 3 (verify 4 rows + txn ≈ 20.1 ms + 3 × 1.5 ms): needs **a ≥ 1.06** — unattainable.

**Measured acceptance** — `runs/qwen4-native-mtp-exact/probe-head.json`
(46 real pairs per window on the faithful stream, stream top-1 = 100%):

| window | one-step agreement, empty head cache | after folding every earlier real pair |
|---|---:|---:|
| e1k | 0.522 (24/46) | **0.739 (34/46)** |
| e4k | 0.630 (29/46) | 0.674 (31/46) |
| e16k | 0.413 (19/46) | 0.500 (23/46) |

Head history helps (+0.12–0.22) but even the history-folded number is **below the
0.85–0.98 parity requirement at every window**, and the *chained second* proposal
agrees ~0.0–0.1, so depth > 1 adds cost for ~0 tokens.

## 4. Hypothesis (falsifiable claim, and how it failed)

> Claim: Qwen4-35B-A3B-FP8 already ships a trained `Qwen4ExpMTPModule` and partial
> row-exact verify scaffolding, so a `k+1`-row bit-exact verify should read the
> layer weights once for `k+1` rows (as Inkling-2's `-15.9% exact MTP verify` did
> and MiniCPM5's `-24.4% at width 4` did) and beat the 5.3 ms single-token byte
> floor by ≥10%.

Falsified. The anonymity of that claim is the precondition
`speculative-acceptance-beats-the-bandwidth-wall` states — **"bandwidth-bound dense
decode"**. This decode is not: the default path already runs at 10.8 ms against a
5.75 GB / 1088.7 GB/s ≈ 5.3 ms byte floor (~49% of the wall is the MoE expert
gather, QSA indexer, GDN recurrence, hyper-connection glue and dispatch), so the
extra verify row is not free; and the shipped head's one-step agreement with the
40-layer trunk is 0.41–0.74, not the ≥0.85 the cycle needs. Both terms had to
break together and neither did.

## 5. Acceptance gates (all green — the STOP is economic, not a red gate)

| gate | command | result |
|---|---|---|
| lane smoke | `python -m enginetailor.models.qwen4.native_smoke` | **SMOKE PASS** |
| registered gate (mtp off) | `ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8` | **GATE PASS: top1=100.000% over 384 positions** (`e1k/e4k/e16k` 128/128 each), capture=VERIFIED checkpoint=VERIFIED |
| negative control | `... --negative-control` | **CONTROL PASS: corrupted convicted at 50.000% (ceiling 50.0%), faithful 100.000%** |
| opt-in path gate | same command with `QWEN4_MTP_DEPTH=2` | **GATE PASS: top1=100.000% over 384 positions** |
| default anchor re-measured | `python -m enginetailor.models.qwen4.native_bench --blocks 3` | 10.855 ms suite (dispatch-time anchor 10.871) — unchanged by this diff |

Logs: `runs/qwen4-native-mtp-exact/{gate-mtp-off,gate-control,gate-mtp-on,anchor-mtp-off}.log`.

## 6. Recipe outcomes

| recipe id | outcome | evidence for the classification |
|---|---|---|
| `exact-speculative-verify-per-row-kernel-identity` | **DID_NOT_HOLD** | token identity held at all three windows and 384/384, but the recipe's literal claim (verify logits/KV `array_equal` to L serial steps) did **not**: `rows_logits_array_equal=[false,false,false,false]` on every window at 4 rows. Only per-row **argmax** identity holds on qwen4. |
| `speculative-acceptance-beats-the-bandwidth-wall` | **DID_NOT_HOLD** | its precondition (bandwidth-bound dense decode) does not hold here, and measured acceptance 0.42–0.74 < the 0.85–0.98 parity requirement (probe-head.json, section 3). |
| `mlx-split-submit-speculative-verify` | **NOT_APPLICABLE** | the vendor already split-submits during the verify build (`_EAGER_DISPATCH`, every layer); the residual device wait is 1.6 ms of a 23.1 ms cycle, so there is no recoverable GPU idle to hide. |
| `hybrid-gdn-speculative-rollback-rerun-dominates` | **NOT_APPLICABLE** | the vendor `SpeculativeCacheTransaction` (`ArraysCache.start_speculation`/`commit_speculation`) retains per-row GDN/conv state; the commit cost 0.3 ms/cycle, no kept-row re-run to remove. |
| `length1-decode-optimizations-strand-the-speculative-verify` | **HELD** | reproduced exactly: the L-row verify does not inherit the one-row decode envelope's economics (verify r2 = 1.29×, r3 = 1.36× a step, + transaction), and MTP-on was slower in **every** paired block (0/5, +47.7%). |
| `exact-gemv-wide-multivector-one-pass` | **HELD** | the vendor's `row_exact_qmv` group tile is the wide one-pass (each threadgroup applies `2*rps` output columns to `rows_per_group` rows); measured marginal rows 3–4 cost 0.9 ms each (0.08× a step). |
| `exact-fusion-copies-the-stock-reduction-order` | **NOT_APPLICABLE** | this task added no fusion; the existing R1–R5 fast-decode fusions were reused unchanged in the MTP path and the `QWEN4_MTP_DEPTH=2` gate confirms they stay bit-exact (384/384). |

## 7. Skills, knowledge libraries and sources used

* `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+ its `references/`): stage-level
  attribution before writing a kernel, paired in-process AB/BA over the Metal lock,
  and the section-1 rule that a probe baseline must be the rollback path (the MTP
  arm is compared against the *same process, same load* default arm).
* Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki query
  'speculative verify slower than single token decode MoE'`), pages used:
  **`wiki/gemm-moe.md`** (MoE expert-group candidates and the extra cost to measure:
  "排序、重排、scatter、热门专家与空组"; `gather_qmm` index/scale caveats — the reason
  expert bytes, not projections, set the marginal row price) and
  **`wiki/measurement.md`** (MLX is lazy: building a graph is not executing it, so
  "build" time may already be GPU-throttled — the basis of the section-3
  `build/wait/host` split).
* Recipes read in full before coding: the 5 named in TASK §4 plus
  `recipes/exact-gemv-wide-multivector-one-pass.md` and
  `recipes/exact-fusion-copies-the-stock-reduction-order.md`.
* oMLX 0.8.2 installed sources (read-only, unchanged): `omlx/patches/row_exact_qmv.py`,
  `omlx/patches/qwen35_verify_qmm.py`, `omlx/patches/mlx_lm_mtp/{batch_generator,
  prompt_priming,cache_rollback}.py`, `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/`,
  `mlx_vlm/speculative/cache_state.py`, `mlx_vlm/speculative/mtp.py`. Every
  repo-vendored `qwen4_exp` model file is byte-identical to oMLX's (`diff` = 0 lines;
  only `fast_decode.py` is lane-local).

## 8. Variant VERDICT docstrings

* `native._generate_mtp` — **VERDICT STOP (default OFF)**: exact (384/384) but
  +47.7% slower; economics falsified (see the docstring, which carries the
  11.324 → 16.778 ms pair, the acceptance figures and the >3.5 ms transaction tax).
* `native._verify_forward` — **VERDICT WIN (mechanism, kept default-ON inside the
  opt-in path)**: the batch-cache `k+1`-row window reproduces the serial argmax at
  e1k/e4k/e16k and the 384/384 gate is identical with `QWEN4_MTP_DEPTH=2`.
* `native._mtp_draft_chain` — **VERDICT candidate (kept)**: the oMLX pairing is a
  drop-in, but measured one-step agreement 0.52/0.63/0.41 empty and 0.74/0.67/0.50
  history-folded is the binding constraint.

## 9. Budget, protocol and ambiguities

* Budget honoured: one worker, ≤ 8 h wall (~5 h), **3 depth configs (1, 2, 3)**;
  the bar was missed inside budget → STOP recorded here. No multi-agent loop, no
  concurrent GPU worker, every measurement serialized in-process.
* Physical lease: `.gpu-lease` = `0`; **no CUDA probe run** (the task is Metal-only,
  and the lease is not a GPU allocation on this host).
* **Legacy-contract / environment ambiguities (recorded, not repaired):**
  1. `python -m enginetailor.smoke` (the directive's repo smoke) **fails at step
     [2/3]** with `ModuleNotFoundError: No module named 'torch'` —
     `enginetailor/harness.py` imports torch eagerly and the pinned portable venv
     has no torch. Verified **pre-existing at the dispatch HEAD `7dcbabbc`** (no
     source change upstream of it), i.e. a CUDA-lane dependency absent on this
     Metal box, not a break introduced here. Workers may not mutate the frozen
     venv, so it was not repaired; the lane's structural smoke
     (`enginetailor.models.qwen4.native_smoke`) **PASSES** and is the lane's
     structural authority.
  2. The compiled benchmark declares `QWEN4_MTP_DEPTH=2` but
     `native_bench.run_paired_ab` still paired the legacy `fast_decode.ENABLED`
     arms. Resolved from TASK.md §2 ("`mtp=off` vs `mtp=on`"): the arm mode now
     follows `QWEN4_MTP_DEPTH` (mtp pair when > 0, legacy fast-decode pair
     otherwise), reported in the JSON as `arm_mode`.
  3. The paired-ab baseline (11.324 ms) is measured with the MTP head **attached**
     for both arms (one `native.load`); the detached-head anchor is 10.855 ms
     (`anchor-mtp-off-3blocks.json`). The head is inert on the default path; both
     numbers are reported rather than picking the flattering one.
* Reopen trigger (direction-level): a verify whose marginal row costs much less
  than a decode step (an exact wide envelope near the 5.3 ms byte floor), or a
  prompt-primed head at ≥ 0.9 one-step acceptance; re-price with the same 5-block
  paired protocol. The committed default-OFF scaffold (`QWEN4_MTP_DEPTH`,
  `QWEN4_MTP_ROW_EXACT`, `QWEN4_MTP_TRACE`) is the consumer of that work.

TASK-DONE qwen4-native-mtp-exact

---
slug: native-decode-primitive-cut-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 636.95
metric_after: 601.31
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: parity-seam-table-memoization=HELD;residual-add-norm-fusion=NOT_APPLICABLE;mlx-lazy-node-construction-is-not-submission=HELD
direction_id: native-decode-primitive-cut
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini native decode (M5 Ultra, MLX 0.32.4), four exact value-preserving cut classes removed 25.6% of kernel-launching primitives per decode step (4296 -> 3197) with bit-equal logits, and full judge trial 17 on 3f71add3 was ADMITTED at 601.31 s, 5.60% under trial 15 (636.95 s), every cell TPOT better and every cell TTFT faster
direction_evidence: RESULT.md,runs/native-decode-primitive-cut-a/receipt-full-1.json,runs/native-decode-primitive-cut-a/judge-full-1-vs-trial15.json,runs/native-decode-primitive-cut-a/gate/gate-native-judge.txt,runs/native-decode-primitive-cut-a/census-base.json,runs/native-decode-primitive-cut-a/census-final.json,runs/native-decode-primitive-cut-a/paired-ab.json,runs/native-decode-primitive-cut-a/identity.json,runs/native-decode-primitive-cut-a/bitexact-final.json
direction_reopen_trigger:
summary: Exact decode primitive cuts at 3f71add3 (default on, kill switch RUNTIME_PC_CUTS). Full judge trial 17 ADMITTED at 601.31 s (-5.60% vs trial 15, -14.56% vs oMLX MTP-off). Semantic PASS, 0 garbled, GATE PASS, no regressions vs trial 15.
---

# native-decode-primitive-cut-a — WIN

**Final commit:** `3f71add38986d56cfce2f7e253cf3179f236b309`. It is one commit on base `ba43d049` and
touches only `enginetailor/models/inkling2/vendor/model_impl.py`. Nothing was committed after the full trial.

**Acceptance:** native judge ledger **trial 17** (full tier, id `native-decode-primitive-cut-a-full-1`) is
**ADMITTED**:
- suite 601.31 s, −14.56% vs the oMLX MTP-off baseline (703.78 s);
- semantic PASS (7/7 faithful, 0 no-needle leaks, 0/6 local-only hits on deep probes), 0 garbled;
- max RSS 45.79 GB.

The `gate_native_judge` restatement prints `GATE PASS: native judge trial 17 ADMITTED ... (1 admitted full trial(s), none contrary)`.
Its `--negative-control` prints `CONTROL PASS` (5/5 perturbed copies convicted).

Against the TASK reference (trial 15, 636.95 s, the base tree): **−5.60%**. That clears the WIN bar of ≤ 605.10 s, and
`regressions: none` holds under the section 0 rule.

## Before → after (trial 15 → trial 17, full tier, median of 3 per cell)

| Cell | TTFT s (t15 → t17) | TPOT ms (t15 → t17) | Request s (t15 → t17) |
|---|---|---|---|
| e1k/o1024 | 0.3384 → 0.3284 (−2.95%) | 19.012 → 17.382 (−8.58%) | 19.79 → 18.11 (−8.50%) |
| e10k/o1024 | 2.6880 → 2.6468 (−1.53%) | 19.153 → 17.730 (−7.43%) | 22.28 → 20.78 (−6.72%) |
| e100k/o1024 | 31.3952 → 31.2583 (−0.44%) | 23.026 → 22.008 (−4.42%) | 54.95 → 53.77 (−2.14%) |
| e1k/o8192 | 0.3588 → 0.3473 (−3.22%) | 18.964 → 17.547 (−7.47%) | 155.70 → 144.08 (−7.46%) |
| e10k/o8192 | 2.7070 → 2.6686 (−1.42%) | 19.272 → 18.136 (−5.90%) | 160.57 → 151.22 (−5.82%) |
| e100k/o8192 | 31.8281 → 31.2783 (−1.73%) | 23.411 → 22.228 (−5.06%) | 223.67 → 213.34 (−4.61%) |
| **Suite** | | | **636.95 → 601.31 (−5.60%)** |

**Section 0 rule:**
- every cell TTFT is within +2% of trial 15; all six are faster;
- no cell TPOT is worse; all six improved.

Hence `regressions: none`. Machine copy: `runs/native-decode-primitive-cut-a/judge-full-1-vs-trial15.json`.

### Every judge trial of this task

| Trial | Id | Tier | Commit | Verdict | Suite | Per cell (TTFT s / TPOT ms) |
|---|---|---|---|---|---|---|
| 14 (base reference, earlier task) | native-decode-true-lookahead-a-fast-1 | fast | 1c733d2a | SCREENED | 96.89 s | e1k 0.3319/18.764; e10k 2.6848/19.159; e100k 31.4396/23.106 |
| 16 | native-decode-primitive-cut-a-fast-1 | fast | 3f71add3 | SCREENED | 92.46 s (−4.57% vs t14) | e1k 0.3085/17.301; e10k 2.6378/17.715; e100k 31.2037/21.982 |
| 17 | native-decode-primitive-cut-a-full-1 | full | 3f71add3 | **ADMITTED** | 601.31 s | table above |

Receipts: `runs/native-decode-primitive-cut-a/receipt-fast-1.json` and `receipt-full-1.json`.
Judge evidence: `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-decode-primitive-cut-a-full-1`.
In trial 17 the in-judge teacher-forced gate and the negative control are `ABORTED`, as in trial 15. They are recorded only
and are not admission criteria.

**Host prechecks** (`runs/native-decode-primitive-cut-a/host-precheck.txt`):

| Before | Time | Model processes | free + inactive + speculative | Swap used |
|---|---|---|---|---|
| fast-1 | 2026-11-24T06:19:10Z | 0 | 85.4 GB | 2412.75 MB |
| full-1 | 2026-11-24T06:27:24Z | 0 (by `pgrep -fl`; `ps` is fenced) | 82.5 GB | 2111.94 MB |

The judge's own accelerator lock was not held by me while the trial ran.

## Evidence that chose the lever (top costs / wall share)

The base decode step (e1k, warm mid-decode step 9, census loop n=32) takes **18.78 ms**:
- Python graph build: 2.49 ms (13%);
- `mx.async_eval` encode: **16.25 ms (86.5%)**;
- wait: the remainder.

So the step is **host-encode-bound**. This confirms the `t8-salvage/loop-split.json` headroom citation on this base.

`mx.export_to_dot` census of one step counts 10258 primitive evaluations. Of these, 5962 are views and **4296 launch
kernels**. Only 617 of those are math (Matmul + GatherQMM + SDPA + CustomKernel). The parser is
`runs/native-decode-primitive-cut-a/pc_harness.py:parse_dot`, the sequential equivalent of
`campaigns/inkling2-native-m5ultra/evidence/decode-step-census.py`.

### Census before → after, per class (`census-base.json` → `census-final.json`)

| Group | Base (ba43d049) | Final (3f71add3) | Δ |
|---|---|---|---|
| AsType | 956 | 501 | −455 |
| Compiled* (fused elementwise) | 1204 | 1012 | −192 |
| RMSNorm | 397 | 309 | −88 |
| Concatenate | 292 | 80 | −212 |
| Sum | 240 | 240 | 0 |
| Gather | 177 | 177 | 0 |
| Arange | 104 | 1 | −103 |
| SliceUpdate | 96 | 96 | 0 |
| math (Matmul+GatherQMM+SDPA+CustomKernel) | 617 | 617 | 0 |
| **Kernel-launching total** | **4296** | **3197** | **−1099 (−25.58%)** |

Per-class arm attribution of the −1099:
- conv −560;
- const −159;
- wcast −232 (all-on-but-rms minus conv+const);
- rms −148 (all-on minus all-on-but-rms).

Encode per arm (`async_eval` ms): off 16.25 → conv 15.47 → conv+const 15.42 → all-but-rms 15.21 → on 15.01.

### Per call site, base, ranked (top sites; full list in `census-base.json:sites_ranked`)

| Count | Class | Producer → consumer | Source line (attribution) | Cut |
|---|---|---|---|---|
| 144 | Sum | Multiply → Sum → clip kernel | L2 clip in `project` | kept (math of the clip) |
| 120 | AsType | input → AsType → conv kernel | BF16 conv taps promoted to FP32 in `_static_conv`/`_dynamic_conv` | wcast |
| 112 | AsType | input → AsType → RMSNorm | norm weight casts | kept |
| 96 | Arange | – → Arange → GatherQMM | `ExpertProj.__call__` → `mx.gather_qmm(lhs_indices=None)` builds `arange(prod(batch))` (w13 + w2 × 48 visits) | const |
| 96 | AsType | input → AsType → conv kernel | conv taps (dynamic conv) | wcast |
| 80 | AsType | Matmul → AsType → conv, Concatenate | `xf = x.astype(float32)` feeding the window concat | conv |
| 80 | Concatenate | state, AsType → Concatenate | `xp = mx.concatenate([state, xf])` (4 convs × 48 visits) | conv |
| 72 | RMSNorm | CustomKernel → RMSNorm → Concatenate | `_pre`: `attn_norm(x)` per looped q/k/v, re-concatenated in `project` | rms |
| 60 | AsType | RMSNorm → AsType → Concatenate | same site, per-input cast | rms |
| 96 + 96 | CompiledBroadcastMultiply | state copy | `_step_pre`/`_step_post`: `ks_new[:, -3:] * 1.0` | conv |
| 8 × 9 | log_tau chain | Arange, Add, …, Log, Multiply | `Inkling2Attention.log_tau`, rebuilt by each of the 8 full visits at one offset | const |
| – | RMSNorm, RMSNorm → Concatenate | `_mix_messages`: `stack([_unit_rms(x), _unit_rms(message)])` | rms |

After the cuts, the top remaining sites are:
- the L2-clip Sum (144);
- norm-weight AsType (112);
- clip Multiply (96);
- RMSNorm → AsType → Matmul (64);
- Gather (64).

See `census-final.json:sites_ranked_after`. None of the top five is an exact no-op.

## Hypothesis (falsifiable) and outcome

**Claim:** exact, value-preserving cuts on the single-token decode path remove ≥ 5% of the kernel-launching primitives per
step. With tokens identical, they lower TPOT in every paired sample and give an ADMITTED full trial.

**Falsifiers, none triggered:**

| Falsifier | Required | Measured |
|---|---|---|
| Primitives fall | ≥ 5% | −25.6% |
| Token identity | 5/5 cases | 5/5 identical |
| Paired TPOT gain at e1k and e100k | positive in every pair | 5/5 positive each |
| Full trial | ADMITTED | ADMITTED (trial 17) |

**Expected vs measured:**

| Quantity | Expected | Measured |
|---|---|---|
| Primitives | −10..−25% | −25.6% |
| TPOT | −5..−15% | −4.4..−8.6% in the judge |
| Suite | −4..−11% | −5.60% |

**Calibration note:** the manager's prior priced encode at the step average of 3.8 µs per primitive. The removed primitives
cost only about **1.13 µs each**: −1.24 ms `async_eval` for −1099 primitives. Small concats, copies and casts encode
cheaply. The remaining 3197 primitives are therefore costlier on average, so the next cut will not pay at 3.8 µs per
primitive either. Use the per-arm `async_eval` delta, not the count, when you forecast.

## The rung (one commit, four cut classes, separate switches)

All changes are behind `RUNTIME_PC_CUTS` (default **True**). When it is off, the ba43d049 decode graph is restored
byte-for-byte. Prefill (`length > 1`) never reads the switch, and the NAX prefill kernel is untouched. Each site carries
a VERDICT docstring or comment.

1. **conv** (`RUNTIME_PC_CONV`). `_static_conv_rows` and `_dynamic_conv_rows` keep the K−1 = 3 conv-state rows as a tuple
   of `[B,1,C]` FP32 views. The window `[state, x]` becomes row indexing, with the same products in the same order and
   dtype. The FP32 cast of `x` fuses into the conv kernel. The next state is `(*state[1:], xf)`, so there is no
   Concatenate and no `[:, -3:] * 1.0` copy.
   - The first decode visit after prefill splits the array state into views.
   - A later chunk (verify or rollback) re-concatenates the tuple.
2. **const** (`RUNTIME_PC_CONST`):
   - `gather_qmm` receives the identical `lhs_indices` (uint32 `arange(rows*per_row).reshape`) as a leaf constant built
     from a Python list. This removes 96 Arange per step.
   - `log_tau` is memoized per step by `(offset, floor, alpha)` and cleared at every `Inkling2TextModel.__call__`. It
     never outlives its step or its request.
3. **wcast** (`RUNTIME_PC_WCAST`). Exact FP32 copies of the BF16 conv taps are made eagerly once by
   `Inkling2Layer._pc_prepare` and checked by identity in `_pc_f32`. This removes the implicit per-tap AsType. The
   conv's own `out.astype(w.dtype)` rounding point is unchanged.
4. **rms** (`RUNTIME_PC_RMS`). For looped sliding layers at length 1, `_pre` takes one per-row `attn_norm` over the
   already-stacked `mixed3`, plus one cast. That array is also the `in_proj` input `project` used to concatenate. It
   replaces 3 RMSNorm + 3 AsType + 1 Concatenate. In `_mix_messages`, one per-row `_unit_rms` over the stack replaces two.

`set_primitive_cuts(model, on, conv=, const=, wcast=, rms=)` flips the switches and drops the compiled decode traces. It is
used only by the paired harness; the judge never calls it.

### Correctness of the rung

- **Real-tensor bit-equality** (`bitexact-final.json`): full-vocab logits of 24 greedy decode steps after a real prefill
  are **bit-equal** (`(off == on).all()`) at p1024 and e1k.
  - `max_abs_diff` reads NaN only because masked −inf vocab entries give inf − inf.
  - Any NaN in the logits would have made `==` false.
- **Token identity** (`identity.json`), off vs on: p1024 ×128, p4096 ×128, p16384 ×128, e1k ×256 and e100k ×64 are all
  **identical**, with first_diff = None in all 5 cases.

### Pre-registered paired protocol (section 5)

One process under `/tmp/enginetailor-metal.lock`, model loaded once, one warm-up per arm, `mx.clear_cache()` between
requests. Order is AB BA AB BA AB, with A = off and B = on. Raw samples in order, from `paired-ab.json`:

| Pair | Order | e1k TPOT ms off / on (gain) | e100k TPOT ms off / on (gain) | e1k TTFT s off / on (gain) |
|---|---|---|---|---|
| 1 | AB | 18.878 / 17.536 (+7.11%) | 23.253 / 22.248 (+4.32%) | 0.31907 / 0.31808 (+0.31%) |
| 2 | BA | 19.011 / 17.624 (+7.29%) | 23.354 / 22.296 (+4.53%) | 0.32065 / 0.31847 (+0.68%) |
| 3 | AB | 18.992 / 17.542 (+7.63%) | 23.353 / 22.224 (+4.83%) | 0.31920 / 0.31669 (+0.78%) |
| 4 | BA | 18.948 / 17.552 (+7.37%) | 23.343 / 22.257 (+4.65%) | 0.31858 / 0.31723 (+0.42%) |
| 5 | AB | 18.949 / 17.540 (+7.43%) | 23.362 / 22.227 (+4.86%) | 0.31844 / 0.31890 (−0.14%) |
| **Median** | | **+7.37%** | **+4.65%** | **+0.42%** (no regression) |

Pass rule met: every pair is positive for both TPOT metrics, and e1k TTFT does not regress. No pairs were dropped, nothing
was re-run, and there was no optional stopping. Host: swap 2436.81 → 2412.75 MB, thermal 0.

## Smoke

- `python -m enginetailor.models.inkling2.smoke` prints `SMOKE PASS: inkling2 lane arms=3 prompts=3 ... apps=48`. This is
  the smoke the supervisor's verification runs.
- The generic `python -m enginetailor.smoke` exits 1 **identically on base and candidate**:
  `runs/native-decode-primitive-cut-a/smoke-base.txt` == `smoke-rung1.txt`, and `smoke-turn2.txt` matches.
  - Cause: the shared `.venv` has no `torch` or `tomllib`, so unrelated torch modules fail to import.
  - This is a pre-existing environment capability gap, not a change of this task. TASK §0 notes that the shared venv
    cannot import the lane.
  - Nothing was installed.

## Ambiguities recorded

1. **WIN bar reference.** `.task-contract.json` `win_bar` measures the suite gain against the oMLX MTP-off baseline.
   TASK §4 defines WIN as ≥ 5% under trial 15 (636.95 s). Both hold: −14.56% vs oMLX and −5.60% vs trial 15, so WIN is
   unambiguous.
2. **Gate module location.** The contract argv `python -m enginetailor.models.inkling2.gate_native_judge` does not
   exist in this worktree's tree (base ba43d049). I ran the trusted copy from the internal checkout, as the supervisor's
   receipts do: `PYTHONSAFEPATH=1 .venv/bin/python <internal>/enginetailor/models/inkling2/gate_native_judge.py
   --runtime-worktree <this worktree>` under the Metal lock. Output: `runs/native-decode-primitive-cut-a/gate/`.
3. **Semantic review.** `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0`, so the trusted judge's semantic probe is the semantic
   authority, and it passed.

## Recipes

- `parity-seam-table-memoization` — **HELD**. Two parts carry its "memoize position/shape-only tables once" rule into a
  compiled MLX decode envelope: per-step `log_tau` memoization and the leaf `lhs_indices` constant (class const, −159).
  It changed the recommendation by making me scope the memo to one step and clear it per forward, never per request.
- `residual-add-norm-fusion` — **NOT_APPLICABLE**. No residual-add + norm fusion was built. The rms class merges per-row
  norms over an already-stacked array and does not fuse a residual. Its warning that "an exact launch cut does not
  authorize an e2e WIN" was honored: the WIN rests on paired e2e and the full judge, not on the census.
- `mlx-lazy-node-construction-is-not-submission` — **HELD**. Python build time barely moved (2.49 → 2.42 ms) while encode
  moved 1.24 ms. The cost sits in submission and encode per primitive, not in lazy node construction, so the cut targeted
  primitives that encode.
- New, saved: `runs/native-decode-primitive-cut-a/recipes/mlx-compiled-decode-exact-primitive-cuts.md`. It covers the
  four exact cut classes, the verification protocol and failure modes, and the ~1.1 µs per removed primitive
  calibration. Verdict WIN by independent acceptance (trial 17).

## Skills and knowledge used

- `skills/enginetailor-launch-graph/SKILL.md` §6. There is a kernel-count floor inside the graph: on MLX the
  per-primitive encode is on the critical path. §8: prove reachability first; the census proves each cut site is in the
  executed step.
- `skills/enginetailor-profiling/SKILL.md` §1 (altitude ladder: wall split first) and §4b, plus
  `skills/metal-profile-report/SKILL.md` ("Decompose an overlapped MLX engine in-process"). These gave the in-process
  build / async_eval / wait loop split instead of a timeline trace.
- `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md` ("Timed unit and execution mode"). One
  decode step is the timed unit, inside the production compiled envelopes, with warm compiled signatures and paired AB/BA
  in one process.
- `skills/enginetailor-acceptance/SKILL.md` §2 and §5. The judge is the only authority. Real-tensor bit-equality plus
  token identity was used because a win from an exact cut must be value-identical.
- Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki query`, CPU-only; output in
  `runs/native-decode-primitive-cut-a/wiki/mwiki-queries.txt`):
  - `mlx-async-evaluation`: evaluation boundary and dependency-chain latency; `async_eval` cost is host-side.
  - `mlx-execution`: lazy timing, compile fusion and custom Metal ordering.
  - `fusion`: small-op and command-buffer submission overhead; trace kernels vs submission.
  - `measurement`: fixed workload and timing scope.
  - The wiki had no page with a per-primitive encode price for MLX 0.32. The ~1.13 µs per removed primitive here is new
    local evidence.

## Kill switches on the final commit

`enginetailor/models/inkling2/vendor/model_impl.py`:
- `RUNTIME_PC_CUTS = True` is the master; False restores the ba43d049 decode graph.
- `RUNTIME_PC_CONV`, `RUNTIME_PC_CONST`, `RUNTIME_PC_WCAST` and `RUNTIME_PC_RMS` (all True) are per-class switches for
  attribution.
- `set_primitive_cuts(...)` flips them at run time, used by the A/B harness only.

## Frozen paths

The following were not touched:
- `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle and reference pins;
- the prompt files;
- `e2e.py`, `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`;
- the stored baselines, the judge and `vendor/loader.py`.

`git diff --stat ba43d049 3f71add3` lists only `vendor/model_impl.py`. There were no installs, no pushes and no sudo.

TASK-DONE native-decode-primitive-cut-a

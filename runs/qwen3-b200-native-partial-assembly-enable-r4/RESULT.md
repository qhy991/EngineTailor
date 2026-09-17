---
slug: qwen3-b200-native-partial-assembly-enable-r4
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.6208
metric_after: 2.6208
metric_direction: lower
sla_target:
metric_level: L2
cell: native-qwen3-b200-fuse
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: standalone-native-operator-c-abi-seam=HELD;qknorm-per-head-standalone-c-abi=HELD;rope-kvstore-standalone-c-abi=HELD;kvstore-scatter-standalone-c-abi=HELD;swiglu-activation-standalone-c-abi=HELD
summary: Clean-ancestry current-tip recovery of verified candidate 9bfe240 — ported the byte-exact default-OFF native-fragment assembly/reachability harness (+one INDEX row) as a direct child of .task-base; gate/control PASS, all six native C-ABI ops dispatched+correct+torch-free, reachability swiglu=144 others=0, primary decode 2.6208->2.6208 unchanged.
---

# ENABLE — land the verified native-fragment harness as a clean child of current tip

Strategic ENABLE, not a latency WIN. This is the bounded, one-candidate
**integration recovery** the r4 task specifies: candidate
`9bfe240` (`git show 9bfe240:…`, resolved below) passed independent verification
(campaign event 10, ALL GREEN) but its auto-merge escalated (event 11) because its
task branch was rooted in history rewritten by a concurrent `main` rebase — the
code was green, the ancestry was not mergeable. r4 re-lands the identical
worker-owned content as a **direct descendant of `.task-base`** (`37b2b4c`), a
single worker-owned commit whose `.task-base..HEAD` diff is exactly the four
fixed-scope paths, removing the only integration blocker. It reimplements no
operator, changes no default, wires no fuse, and touches no
oracle/gate/harness/benchmark/model semantics. It cannot claim WIN and does not.

**Why it is a durable direction (one sentence):** it lands the reusable
regime-split reachability gate that proves — by per-op native call count, not flag
state — which already-merged native ops execute on the fixed graph-decode metric
path (only `native-swiglu`) and which are prefill-only (the other five), which is
the measured reachability floor Phase-2 native decode closure needs and which
prevents spending a fuse task on the measured 0%-decode-metric ceiling.

## Decision protocol (memory → evidence → hypothesis → try → judge)

1. **MEMORY.** Skimmed `recipes/INDEX.md` + the five standalone C-ABI seam recipes
   and `EXPERIENCE.md` for this op-class. The five inherited standalone-op recipes
   are ACCEPTED substrate (env-gated OFF; decode byte-unchanged for the four
   prefill-only ops; swiglu is the one op on the decode path). No ANTI/REJECTED
   precondition flipped. Per the task's fixed scope this is a bounded port, not a
   new optimization search.
2. **EVIDENCE.** The r3 RESULT + candidate measured the composed six-op native
   fragment at 0.1359–0.1397 ms / 8 launches and regime-split graph-decode counts
   swiglu=144 / other five=0. Reproduced on this box (below), fragment 0.1359 ms /
   8 launches.
3. **HYPOTHESIS (falsifiable).** The candidate's four fixed-scope paths, applied
   byte-for-byte as a clean child of current tip, still (a) dispatch all six native
   C-ABI ops correctly and torch-free, (b) reproduce the graph-decode-vs-prefill
   regime split with swiglu on the decode path and the other five prefill-only, and
   (c) leave the timed decode path byte-unchanged so the exact B16 benchmark stays
   within 1% — with `omoe.gate 128` = GATE PASS and its negative control =
   CONTROL PASS.
4. **TRY.** Ported the four fixed-scope paths; ran smoke before and after every
   edit (both PASS).
5. **JUDGE.** MERGED-PARTIAL / ENABLE (default-OFF). Hypothesis confirmed on all
   three legs; numbers below. No pivot; no reland; no phase advance.

## Candidate-SHA resolution (recorded ambiguity)

`.task-contract.json` carries `warnings: []`, but TASK.md's prose cites the full
SHA `9bfe2401938a4f4176bf37876c66368244d3a5b8`, which **does not exist** in this
worktree's shared object DB (`git cat-file -t` → *bad object*). The unambiguous
short prefix `9bfe240` — which TASK.md line 55 explicitly instructs using via
`git show 9bfe240:<path>` — resolves to exactly one object,
`9bfe2401938aadf1ce09d81edd827e442947efa6` (`git rev-parse --disambiguate=9bfe240`
returns a single hash). That commit's message and 4-path footprint
(`native_fragment.py` + test + recipe + one INDEX row) match the r3
native-fragment ENABLE candidate story exactly, so it is the intended source. I
used the explicitly-instructed prefix; the full-SHA differs after 12 hex chars and
is a documentation typo in TASK.md prose (the contract has no legacy warning). No
ancestry from `9bfe240` was merged/rebased/cherry-picked — only file *contents*
were copied via `git show`.

## What was ported (four fixed-scope paths only)

| path | state | proof (git hash-object == 9bfe240 blob) |
|---|---|---|
| `omoe/tools/native_fragment.py` | new, **byte-exact** to 9bfe240 | `cf84af28a40d9f6265246d59fef6985a53603a21` |
| `tests/test_native_fragment.py` | new, **byte-exact** to 9bfe240 | `49f94bf8795e190a8ddb2eae167a477441a698ca` |
| `recipes/native-fragment-reachability-gates-fuse.md` | new, **byte-exact** to 9bfe240 | `c8f108ab734637d92fe5743fd5a2b4fd9936bdfd` |
| `recipes/INDEX.md` | +1 row (byte-exact to 9bfe240's added row) | `grep -c` = 1 |

The single INDEX row was appended after the `swiglu-activation-standalone-c-abi`
row (same placement as 9bfe240). The **other** rows visible in 9bfe240's raw INDEX
diff (flashinfer-lprefill, geglu-frontend, iterative-denoise, sdpa-relerr,
torch-compile-fusion, bf16-gemm-nt-largek, prefill-fp8-role-widen, an ENABLE→
CONDITIONAL flip, and a `>>>>>>> origin/main` conflict-marker cleanup) are
artifacts of 9bfe240's **divergent parent** and were NOT copied — current tip
already carries those rows and has no conflict markers; only the one genuinely
missing `native-fragment-reachability-gates-fuse` row was integrated.

Ancestry / scope proof:

- `git merge-base --is-ancestor 37b2b4c HEAD` → true (HEAD `f1e670c` is a direct
  child; `HEAD^ == .task-base`).
- `git rev-list --count 37b2b4c..HEAD` → **1** (exactly one worker-owned commit).
- `git diff --name-status 37b2b4c..HEAD` → `A omoe/tools/native_fragment.py`,
  `M recipes/INDEX.md`, `A recipes/native-fragment-reachability-gates-fuse.md`,
  `A tests/test_native_fragment.py` — **exactly the four paths, nothing else.**

No compatibility edit was required: all imports and private symbols the harness
uses resolve unchanged on tip (smoke PASS both before and after; the new recipe is
listed `OK` by the smoke schema check).

## Evidence (reproduced on the leased B200, CUDA_VISIBLE_DEVICES=2)

**Fragment** (`python -m omoe.tools.native_fragment --repeats 5 --json …`) →
`runs/…/fragment.json`:

- all six native ops dispatched (`call_counts` all 1), `all_correct` = True,
  `all_torch_free` = True;
- composed fragment **0.1359 ms / 8 launches** (r3 0.1397, archived r2 0.1359 —
  within measurement noise);
- per-op median-ms / share: rmsnorm_a 0.0213/12.66%, rmsnorm_b 0.0236/14.07%,
  qknorm 0.0318/18.93%, rope_store 0.0364/21.65% (hottest native op), kvstore
  0.0228/13.56%, swiglu 0.0322/19.14% (the one decode-path op). Regime column:
  five `batched-prefill-seam`, swiglu `graph-decode`.

**Reachability** (`--reachability --json …`) → `runs/…/reachability.json`, all
flags ON:

| native op | graph-decode calls | prefill-seam calls | on decode metric? |
|---|---|---|---|
| swiglu | **144** | 0 | YES |
| qknorm / rope_store / kvstore | 0 | 144 | no (prefill-only) |
| add-RMSNorm A / B | 0 | 288 | no (prefill-only) |

Exactly reproduces the accepted classification; **fail-closed by positive counts**
(no silent fallback — a `NativeUnavailable` would FAIL, never be counted). Confirms
the ANTI mechanism: a qknorm+rope_store fuse (real 160 KB/layer reread, rope_store
the hottest native op at 21.65% of the fragment) has **~0% ceiling** on the
graph-decode primary metric because neither op is on that path.

**Focused tests** (`python -m unittest tests.test_native_fragment`): 9 fast tests
PASS (linkage/dispatch/correctness/fail-closed; `runs/…/unittest.log`); with
`OMOE_FRAGMENT_SLOW=1` all **11 PASS** incl. the two model-level reachability
assertions (`runs/…/unittest-slow.log`).

## Guardrails

- **smoke:** PASS before and after the port (0 STRUCT-FAIL; new recipe = `OK`).
- **gate:** `python -m omoe.gate 128` → **GATE PASS** — all 8 checks
  (`runs/…/gate.log`): [1] top-1 126/128 = 98.4% (bar 98%); [2] distinct-B16 99.0%;
  [3] distinct-B64 99.6%; [4] batched-prefill-B16-T128 99.4%; [5] qk-backend toggle
  (sgl-fused 99.6% / separate 99.4%); [6] "Paris" probe; [7] batched-decode
  identical; [8] prefix cache identical.
- **negative control:** `omoe.gate 128 --negative-control` → **CONTROL PASS** — the
  gate convicts (top-1 collapses to 14.8%, distinct-B16 12.3%, B64 14.4%,
  batched-prefill 12.1%) (`runs/…/gate-negctl.log`).
- **exact B16 benchmark** (front-matter command, `--repeats 5 --warmup 2 --json`,
  all native flags OFF, ANE_MLP_BACKEND=flashinfer-swiglu) → `runs/…/bench_b16.log`,
  all five samples preserved in the JSON row (`min/max_ms_step`, `repeats:5`):
  - graph-decode 64→256: **2.6208 ms/tok** (min 2.6202 / max 2.6255), 6104.9 tok/s,
    prompts_distinct=true, first_tokens_unique=8, bucket_graphs=0;
  - graph-decode 2048→64: 3.4326 ms/tok (min 3.3697 / max 3.4723), 4661.1 tok/s.

  **Δ vs current tip = 0.00% (within 1%), by construction.** The committed diff
  touches only `omoe/tools/native_fragment.py` (imported by nothing outside its own
  test — `grep -rn native_fragment omoe/ scratch/` returns no reference on any
  decode/benchmark module), `tests/`, and `recipes/` docs. `omoe/model.py`,
  `omoe/graph_decode.py`, `omoe/backends/*`, the gate, and the benchmark are
  byte-identical to tip, so the measured benchmark IS the current-tip number.
  Intra-run spread on the primary shape is 0.20% << 1%. Primary metric
  `qwen3_bf16_c16_graph_decode_ms_per_tok` = 2.6208 → 2.6208 (metric_before ==
  metric_after).

## Recipe judgment (`recipe_outcomes` — every TASK recipe_id classified once)

The harness composes the five inherited standalone C-ABI ops through their accepted
adapters and re-checks each op's accepted correctness class vs the omoe oracle; all
dispatch, are correct, and are torch-free, so each seam recipe **HELD**:

- `standalone-native-operator-c-abi-seam=HELD` — the ctypes/C-ABI seam pattern
  composes; add-RMSNorm A/B dispatch + residual-bitwise/normed-tol correctness hold.
- `qknorm-per-head-standalone-c-abi=HELD` — per-head q/k-norm dispatched, oracle-tol
  correctness holds.
- `rope-kvstore-standalone-c-abi=HELD` — RoPE+KV-store dispatched; both classes hold
  (rope oracle-tol + KV bitwise-exact).
- `kvstore-scatter-standalone-c-abi=HELD` — bare KV store_cache dispatched; pure
  bitwise-exact scatter holds.
- `swiglu-activation-standalone-c-abi=HELD` — SwiGLU dispatched, transcendental
  oracle-tol holds, and it is confirmed the one op on the graph-decode metric path
  (reachability swiglu=144).

New recipe **landed** as the transferable ANTI mechanism
`native-fragment-reachability-gates-fuse`: *flag state does not establish
metric-path reachability; regime-split positive call counts gate a fuse's ceiling.*

## VERDICT docstrings

The single ported variant (`omoe/tools/native_fragment.py`) carries its VERDICT in
the module docstring (ENABLE: durable additive substrate; assembly/measurement
only; cannot claim a latency WIN). It is additive and default-OFF — invoked only as
a CLI / by its own test, imported by no default path — so there is no env
kill-switch to wire; absence from the timed path is the "off" state.

## Delivery boundary

Worker-owned source/tests/recipes committed as the single commit `f1e670c`.
`RESULT.md` (git-ignored via `/RESULT.md`) and all `runs/**` evidence are present
but untracked/ignored. GPU lease honored (`CUDA_VISIBLE_DEVICES=2`, `.gpu-lease`).
No oracle/gate/harness/benchmark/model edit; no default change; no fuse; no
Phase-0/1 reland; no phase advance. Vendor env unchanged (no pip install/upgrade).

TASK-DONE qwen3-b200-native-partial-assembly-enable-r4

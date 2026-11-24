---
slug: native-decode-true-lookahead-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none beyond noise (e1k/o1024 TTFT 0.3332 -> 0.3384 s is +1.56% vs base trial 13 yet -10.94% vs oMLX; the local paired e1k TTFT median is -0.18%)
metric_name: suite_request_latency_s
metric_before: 673.93
metric_after: 636.95
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: mlx-lazy-node-construction-is-not-submission=HELD;metal-profiler-enablement-needs-recorded-device-evidence=NOT_APPLICABLE;decode-attention-at-floor-plus-math=NOT_APPLICABLE
direction_id: native-decode-true-lookahead
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Building decode step t+1 from the lazy on-device argmax and submitting it before reading token t keeps tokens identical and cuts TPOT 5.4-7.0% in all six cells. Native judge full trial 15 ADMITTED commit 1c733d2a at 636.95 s, -5.49% vs base trial 13 and -9.50% vs oMLX MTP-off, which clears the 5% WIN bar."
direction_evidence: RESULT.md,runs/native-decode-true-lookahead-a/judge-full-1.json,runs/native-decode-true-lookahead-a/judge-full-1-compare.txt,runs/native-decode-true-lookahead-a/gate-native-judge-selfcheck.txt,runs/native-decode-true-lookahead-a/rung1/paired-ab.json,runs/native-decode-true-lookahead-a/rung1/identity.json,runs/native-decode-true-lookahead-a/loop-split.json,runs/native-decode-true-lookahead-a/host-precheck-full.txt
direction_reopen_trigger:
summary: "True one-token lookahead (mechanism T, commit 1c733d2a, default on with a kill switch) gives identical tokens and judge full trial 15 ADMITTED at 636.95 s (-9.50% vs oMLX MTP-off, -5.49% vs base trial 13); GATE PASS."
---

# native-decode-true-lookahead-a — WIN (judge trial 15 ADMITTED, GATE PASS)

**Final commit:** `1c733d2a3769bdb344a0d1cb5577cbc2d7d77896` (= base `be1dfb80` plus one
commit; it changes only `enginetailor/models/inkling2/native.py`, +50/-1). Nothing was
committed after the full trial.

**Kill switch:** `runtime={"t_true_lookahead": False}` or `RUNTIME_T_TRUE_LOOKAHEAD = False`
restores the `be1dfb80` P loop byte-for-byte. T is on by default, and only when P is on.

**Headline:** judge ledger **trial 15**, full tier, **ADMITTED**.
- Suite: **636.95 s**, vs 673.93 s on the base (trial 13) = **-5.49%**, and vs the oMLX
  MTP-off baseline of 703.78 s = **-9.50%**.
- WIN line: ≤ 668.59 s (≥ 5% vs oMLX). Cleared.
- Semantic: PASS, faithful 7/7. 0 garbled.
- Every cell's TTFT is below oMLX.
- Registered gate: **GATE PASS**.

## 1. Evidence (where the time goes)

Decode is about 87% of the suite on the base: in trial 13, the TTFT sum is 69 s out of
673.9 s.

Loop split, from `runs/native-decode-true-lookahead-a/loop-split.json`: 64 steady sampled
steps per cell, one process, held under `/tmp/enginetailor-metal.lock`. Medians in ms:

| cell / loop | `.item()` wait | model call (build) | `mx.async_eval` | step |
|---|---:|---:|---:|---:|
| e1k / P (base) | 1.723 | 2.122 | 16.175 | 20.063 |
| e1k / T (new) | 0.003 | 2.435 | 16.275 | 18.811 |
| e100k / P (base) | 1.847 | 2.094 | 20.485 | 24.421 |
| e100k / T (new) | 0.003 | 2.518 | 20.658 | 23.157 |

**What dominates the step:** `mx.async_eval`, i.e. host-side Metal encode of about 4k
primitives per step. It is 81-84% of the step wall. That makes the decode
host-encode-bound.

**What the P loop wasted:** the `.item()` wait (the GPU tail of step t, with the host idle)
was on the critical path every step.

**What T does:** it removes that wait. Graph build gets about 0.3-0.4 ms slower when it
overlaps GPU work. The net step saving is 1.25 ms at e1k and 1.26 ms at e100k.

No Metal System Trace was taken. For a host-sync question, the synchronized host-timer split
is the attribution the skills prescribe (`enginetailor-profiling` altitude ladder: wall-vs-GPU
or host-sync gap first; `metal-profile-report`: CPU enqueue duration is not GPU execution
duration). No kernel was changed, so a kernel-level share was not needed.

## 2. Hypothesis (falsifiable, pre-registered in TASK.md section 1)

**Claim.** Building step t+1 from the lazy argmax `y` and calling `mx.async_eval` before
`y.item()` (the mlx-lm `generate_step` order) overlaps Python build and Metal encode of step
t+1 with step t's GPU tail. Tokens stay the same, because greedy argmax is computed on the
device either way.

**Expected.** TPOT -2..-8% in every cell.

**Falsifiers:**
- token identity fails;
- any paired TPOT sample is not positive;
- a once-per-request cost shows up as a TTFT or request-latency regression in the judge.

**Outcome:** none fired.

## 3. Rungs

### Rung 0 — loop split
Done; see section 1.

### Rung 1 — true lookahead (mechanism T), committed as `1c733d2a`

**Change.** Only the decode loop in `native.generate` is new:
- Forced thinking-budget tokens and the first sampled token keep the read-then-build order,
  so `first_at` is unchanged.
- From then on, step i+1 is built from `y.reshape(1, 1)` and submitted with
  `mx.async_eval(nxt)` before `int(y.item())`.
- No step is built past output `max_tokens - 1`.
- `end` is still taken after the last token is a host `int`.

**Token identity** (A = `t_true_lookahead: False`, B = defaults; `rung1/identity.json`):
IDENTICAL on gate p1024, p4096 and p16384 x128, e1k x256 and e100k x64.

**Paired protocol**: AB BA AB BA AB, one process, model loaded once, one untimed warm-up per
arm. `rung1/paired-ab.json` has the raw samples in order. Gain = (A-B)/A.

| metric | pair 0 | pair 1 | pair 2 | pair 3 | pair 4 | median gain |
|---|---|---|---|---|---|---:|
| e1k TPOT/256 (A→B ms) | 20.313→18.994 | 20.266→18.990 | 20.243→18.937 | 20.172→18.925 | 20.265→18.885 | |
| e1k TPOT/256 gain | +6.492% | +6.294% | +6.448% | +6.183% | +6.811% | **+6.448%** |
| e100k TPOT/128 (A→B ms) | 24.796→23.335 | 24.789→23.294 | 24.794→23.362 | 24.714→23.339 | 24.800→23.298 | |
| e100k TPOT/128 gain | +5.889% | +6.031% | +5.777% | +5.566% | +6.055% | **+5.889%** |
| e1k TTFT/64 (A→B s) | 0.33649→0.32138 | 0.32097→0.32269 | 0.32059→0.32115 | 0.32084→0.32233 | 0.32240→0.32101 | |
| e1k TTFT/64 gain | +4.490% | -0.535% | -0.175% | -0.467% | +0.431% | **-0.175%** (bound -2%) |

- e100k first 8 sampled steps, sum in ms: A 198.351, 198.329, 198.394, 196.283, 196.169;
  B 186.943, 186.000, 185.512, 186.821, 185.582.
- Pass rule: every TPOT pair positive, both medians > 0, TTFT median within 2%. **PASS.**
- Swap went from 3146.9 to 3114.9 MB. Thermal was 0 throughout. Peak was 20.9 GB at e1k and
  40.7 GB at e100k.

### Rung 2 (stream and allocator) — skipped

The decode is host-encode-bound: async_eval is 16-20 ms of each step. A dedicated stream or
a cache limit does not shorten the encode, so the expected value was low against the time
needed for another paired run plus a judge cycle.

### Rung 3 (Arange constant hoisting) — skipped

It would change the vendored forward. That needs its own identity check, paired run and judge
trial, and that cycle did not fit before the full-trial deadline. It is the next lever: the
residual step is host build and encode.

## 4. Judge trials (all on commit `1c733d2a`)

### Trial 14 — fast tier, SCREENED (screening only)

Request `native-decode-true-lookahead-a-fast-1`. The host precheck at 04:50:00Z read
87.33 GB free+inactive+speculative (`host-precheck.txt`).
- Fast suite: 96.889 s, vs 101.090 s on the base tree (fast trial 11) = -4.16%.
- TPOT: e1k -6.89%, e10k -6.60%, e100k -6.07% vs base.
- 0 garbled.

### Trial 15 — full tier, ADMITTED (acceptance)

- Request: `native-decode-true-lookahead-a-full-1`.
- Reserved 04:56:20Z, finished 05:33:36Z (wall 2236 s).
- Host precheck at 04:56:12Z (`host-precheck-full.txt`):
  - 87.22 GB free+inactive+speculative, against a ≥ 60 GB threshold;
  - no model process of this worker alive; only the judge service, the campaign loop and
    the supervisor were running;
  - accelerator lock free;
  - swap 3082.9 MB used;
  - thermal nominal.
- The lock was not held while waiting on the judge (TASK.md section 3). The service takes the
  accelerator itself.
- Raw receipt: `judge-full-1.json`. Table: `judge-full-1-compare.txt`.

| cell | TTFT s | vs oMLX | vs base t13 | TPOT ms | vs base t13 | vs oMLX | request s | vs base t13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e1k/o1024 | 0.3384 | -10.94% | +1.56% | 19.012 | -5.64% | -2.80% | 19.792 | -5.34% |
| e1k/o8192 | 0.3588 | -5.57% | +0.12% | 18.964 | -6.72% | -3.69% | 155.695 | -6.72% |
| e10k/o1024 | 2.6880 | -14.12% | +0.21% | 19.153 | -6.99% | -4.52% | 22.281 | -6.17% |
| e10k/o8192 | 2.7070 | -13.79% | +0.25% | 19.272 | -6.37% | -4.18% | 160.566 | -6.27% |
| e100k/o1024 | 31.3952 | -34.31% | -0.40% | 23.026 | -6.23% | -9.23% | 54.951 | -2.98% |
| e100k/o8192 | 31.8281 | -33.37% | +1.04% | 23.411 | -5.37% | -8.12% | 223.667 | -4.59% |

**Suite and correctness:**
- Suite 636.952 s, vs 673.932 s on the base (-5.49%) and vs oMLX 703.78 s (-9.50%).
- Semantic: `SEMANTIC PASS: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6`.
- 0 garbled.

**Memory:** max RSS 45.76 GB (base 45.78), e2e swap growth 0.0 GB, e2e min free 0.14 GB.

**Recorded-only rows:** the judge's teacher-forced `native_gate` and negative `control` are
recorded only, not admission criteria. Both read ABORTED because the judge's machine-memory
guard tripped:
- gate: "machine swap grew 2.27 GB";
- control: "machine free memory 0.1 GB while swapping (+1.65 GB)".

The admitted base trial 13 shows the same ABORTED pair (swap +3.08 GB and +5.31 GB), so this
is the judge's environment and not this change. The evaluator digest
(`3af20d87…`) and baseline sha (`582ee996…`) are identical to trial 13.

**Measured fact vs inference:**
- Measured: the local paired TPOT gain (-6.4/-5.9%) transferred to the judge in all six
  cells, including the 8192-token cells (-6.7/-6.4/-5.4%), which were the open unknown
  after turn 2.
- Inference: the e1k/o1024 TTFT +1.56% vs trial 13 is cross-trial noise, not an extra
  per-request cost. The local paired TTFT median was -0.18%, every other cell is within
  ±1.04%, and the extra lookahead submission happens after `first_at`.

## 5. Acceptance authority

**Self-check** (TASK.md section 0), held under the lock (`gate-native-judge-selfcheck.txt`):
```
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
GATE PASS: native judge trial 15 ADMITTED 1c733d2a3769bdb344a0d1cb5577cbc2d7d77896 at full tier: suite 636.95 s (-9.50% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
```

**Ambiguity, recorded:**
- The contract's literal `acceptance.argv`, `python -m enginetailor.models.inkling2.gate_native_judge`,
  fails inside this worktree with `No module named enginetailor.models.inkling2.gate_native_judge`
  (`gate-native-judge.txt`).
- Cause: the module was added on internal `main` at `174c46e5`, after this branch's base
  `be1dfb80`. It is a protected judge file outside `source_change_paths`, so it was not copied
  in.
- What was run instead: the same trusted module from the internal checkout, pointed at this
  worktree, which is the TASK.md-declared self-check form. It re-derives the verdict from the
  pinned judge config, the ledger row and the per-trial receipt, and recomputes the
  evaluator digest over this worktree.

**Smoke:**
- `python -m enginetailor.smoke` in the shared venv: rc=1 with the identical env-only
  failure set as the untouched base (torch/tomllib missing, mlx absent in the shared venv;
  files `smoke-base.txt`, `smoke.txt`, `smoke-t2.txt`, `smoke-t3.txt`). TASK.md states that
  the shared `.venv` cannot import the lane, and it was not repaired.
- Lane smoke `enginetailor.models.inkling2.smoke` under the bundled oMLX interpreter:
  **SMOKE PASS** (`lane-smoke-t3.txt`: arms=3, prompts p1024/p4096/p16384, oracle pinned).

**Boundaries:**
- Untouched: the oracle, gate, judge, prompt files, `e2e.py`, `native_e2e.py`,
  `native_gate.py`, `semantic.py`, `native_semantic.py`, `vendor/loader.py` and the stored
  baselines.
- Unchanged: the prefill path, the NAX prefill kernel, Rung A/0 and the vendored forward.
- No installs and no pushes.

## 6. Verdict

**WIN.** All four conditions hold:
- an ADMITTED full-tier trial on the exact final commit (trial 15);
- -9.50% vs oMLX, which is ≥ 5% (≤ 668.59 s);
- GATE PASS;
- a pre-registered same-process paired A/B that passed.

Default on, with a kill switch for rollback. `strategic_merge: false`, because this is a
measured win and not a substrate enable.

**This task's own increment over the base:** -36.98 s (-5.49%) between full trials 13 and 15.
That is a cross-trial comparison under the judge. The per-step attribution is the paired
-6.4/-5.9% TPOT.

**Reopen / next (for the manager; not self-dispatched):**
- The residual step is host build plus encode, about 18.8 ms at e1k for roughly 4k
  primitives per step.
- The next lever is fewer primitives per step. Rung 3: hoist the 104 per-step `Arange`
  constants, then fuse.
- More overlap is not the next lever: deeper lookahead cannot help while encode, not the
  GPU, is the critical path.

## 7. Skills, recipes, wiki pages used

**Skills:**
- `skills/enginetailor-launch-graph/SKILL.md`: section 4, the host-serialized gap between
  steps; its precondition is next-token argmax already on device.
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`: time in the
  production execution mode at the same sync granularity (one eval per step); the paired
  order; record swap and thermal.
- `skills/enginetailor-profiling/SKILL.md`: wall/host-sync altitude first.
- `skills/metal-profile-report/SKILL.md`: CPU enqueue is not GPU execution.
- `skills/enginetailor-acceptance/SKILL.md`: the change is algebraically identical
  scheduling, so token identity is the strongest evidence and the judge is the sole
  authority.

**Recipes:**
- `mlx-lazy-node-construction-is-not-submission` = **HELD**. P constructed step t+1 lazily
  but submitted it only after the host read; explicit `mx.async_eval` before `.item()` is the
  submission boundary that moved the wait from 1.72 to 0.003 ms.
- `metal-profiler-enablement-needs-recorded-device-evidence` = **NOT_APPLICABLE**. No Metal
  profiler capture was used; attribution is the synchronized host-timer split.
- `decode-attention-at-floor-plus-math` = **NOT_APPLICABLE**. No attention kernel was
  touched.
- Also read: `mlx-token-lookahead-presized-kv`. Its pipelined variant was once rejected by
  semantic review, which is why token identity plus judge semantic PASS 7/7 were required
  here, and both hold.
- New round recipe:
  `runs/native-decode-true-lookahead-a/r3/recipes/mlx-true-lookahead-hides-gpu-tail.md`.

**KernelWiki:** `mwiki query 'mlx async_eval pipelining' --limit 5`
(`runs/native-decode-true-lookahead-a/wiki-query.txt`). Pages used:
- `mlx-async-evaluation`: an eval boundary on dependent chains is a latency choice, not a
  decode speedup by itself;
- `mlx-execution`: finish lazy evaluation before timing;
- `mlx-regression-probes`: async dependency probes pass.

All three are hypotheses for this target, not acceptance.

## 8. Variants (VERDICT docstrings in `native.py`)

- **P** (`RUNTIME_P_PIPELINED_DECODE`, base): kept as the rollback path. It is selected when
  T is off.
- **T** (`RUNTIME_T_TRUE_LOOKAHEAD`, new, default on): `VERDICT candidate T` docstring in
  `native.generate`, with the loop split, identity and paired numbers. Acceptance is judge
  trial 15 ADMITTED.

TASK-DONE native-decode-true-lookahead-a

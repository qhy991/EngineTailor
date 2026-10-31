---
slug: dlite-adaptive-off
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: weighted_request_ms
metric_before: 681515e6 (pre-candidate engine; probe spec arm)
metric_after: 47ff9f6f (identical default path; probe spec arm, unchanged)
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prompt-lookup-speculation-acceptance-floor=HELD;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;macos-compressor-first-touch-voids-cross-process-ttft=HELD
direction_id: dlite-adaptive-off
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The precondition is FALSE at the composed tip: plain target-only decode is SLOWER than DLite speculation on every measured case, including the lowest-acceptance ones — the break-even acceptance fell to R/S ≈ 0.79-0.81 (spec round 116-121 ms vs plain step 93-96 ms) once the per-row GDN state selection removed the ~38% re-run share, far below the workload's minimum measured acceptance of 1.89 kept tokens/round — so no per-request acceptance estimator can ever find a regime where falling back wins.
direction_evidence: RESULT.md,runs/dlite-adaptive-off/probe/probe1.log,runs/dlite-adaptive-off/probe/probe2.log,runs/dlite-adaptive-off/gate-candidate.log,runs/dlite-adaptive-off/gate-negctl.log
direction_reopen_trigger: a cost regression that re-inflates the speculative round cost R (e.g. a future rollback/head change raising R/S above ~1.9), or a workload case whose measured acceptance falls below ~0.8 kept tokens/round; then set ENGINETAILOR_DLITE_ADAPTIVE to the re-derived per-class break-even and rerun the registered probe + admission bench
summary: Precondition probe at the composed tip 681515e6 (two fresh processes, both Metal locks, 3 visits/arm) measured plain decode 15-213% SLOWER than speculation on all 6 representative cases spanning the acceptance range (1.89-2.95), so the adaptive fallback direction is falsified before implementation; the estimator is archived default-OFF (ENGINETAILOR_DLITE_ADAPTIVE, default ""), and the committed candidate's default path is token-identical to 681515e6 with GATE PASS 0.99128 / self-consistency 1.0.
---

# dlite-adaptive-off: plain-decode adaptive fallback below the acceptance break-even — PRECONDITION_FALSE

Candidate commit `47ff9f6f96f216ae09ac9cf69dc2656ee1cbe8fe` on `task/dlite-adaptive-off`
(dispatch base `8ff165c1`). Stage 1 applied the composed base cleanly:
`git cherry-pick 2baa9d68` then `git cherry-pick 681515e6` (the rollback + head-quant
engine chain); the resulting engine was verified **0-line diff vs 681515e6** before any
measurement. The pre-candidate engine 681515e6 is the dispatch-declared baseline for this
direction; no number below mixes another commit's result into this candidate's record.

## What the task predicted, and what was measured

TASK.md's headroom citation named exactly the risk this task existed to check: the 10-29
sweep's "six cells slower than stock below ~2.5 accepted tokens/round" was measured at
3d57cb30, BEFORE the −19.47% rollback WIN and the +1.29% head quant. The break-even
arithmetic changed twice on the cost side, and `ceiling-estimates-expire-when-the-tip-moves`
demands re-measurement, not assumption.

**The re-measurement falsifies the precondition.** At the composed tip, plain target-only
decode loses to speculation everywhere, including on the four lowest-acceptance cases the
sweep flagged:

| Case | Mean accept | Spec request ms | Plain request ms | Plain − spec |
|---|---:|---:|---:|---:|
| tool-zh-search | 1.90 | 3413.0 / 3396.5 | 4679.8 / 4625.3 | **+37.1% / +36.2%** |
| retrieve-zh-exception | 1.89 | 7034.1 / 6973.3 | 8106.9 / 8167.6 | **+15.3% / +17.1%** |
| history-zh-plan | 1.96 | 3454.1 / 3399.2 | 5116.2 / 5093.8 | **+48.1% / +49.9%** |
| history-en-correction | 2.00 | 962.0 / 966.1 | 1252.8 / 1241.8 | **+30.2% / +28.5%** |
| code-zh-review | 2.95 | 7814.3 / 7822.5 | 24444.6 / 24273.6 | **+212.8% / +210.3%** |
| qwen35_4b-documents-2048 | 2.74 | 16083.3 / 15949.6 | 29190.5 / 28828.5 | **+81.5% / +80.7%** |

(Two independent fresh processes — probe1 / probe2 — each 3 visits per arm per case after
a warm pass, both Metal locks held; the two runs agree within ~2 percentage points on every
case. Full JSON: `runs/dlite-adaptive-off/probe/probe{1,2}.log`; script:
`runs/dlite-adaptive-off/probe/probe_fallback.py`.)

### Why: the break-even moved below the acceptance floor

Per-round arithmetic (median over the 3 spec visits; decode wall / rounds; plain decode
wall / (tokens−1)):

| Case | Spec round R (ms) | Plain step S (ms) | Break-even acc = R/S | Measured acc |
|---|---:|---:|---:|---:|
| tool-zh-search | 118.5 / 118.0 | 95.8 / 94.3 | 0.81 / 0.80 | 1.90 |
| retrieve-zh-exception | 121.4 / 118.5 | 95.6 / 94.1 | 0.79 / 0.79 | 1.89 |
| history-zh-plan | 118.1 / 115.5 | 94.1 / 93.7 | 0.80 / 0.81 | 1.96 |
| history-en-correction | 116.2 / 117.3 | 94.6 / 93.0 | 0.81 / 0.79 | 2.00 |
| code-zh-review | 116.5 / 116.5 | 94.5 / 93.8 | 0.81 / 0.80 | 2.95 |
| qwen35_4b-documents-2048 | 120.2 / 119.2 | 95.7 / 94.4 | 0.80 / 0.79 | 2.74 |

The falsification inequality is direct: replacing one speculative round (cost R, yielding
`acc` tokens including the bonus) with plain decode costs `acc × S`. On the four
lowest-acceptance cases `acc × S` exceeds R by **+49% to +63%** (e.g. tool-zh-search:
1.90 × 95.8 = 182 ms vs R = 118.5 ms). The break-even acceptance R/S ≈ 0.80 sits **below
every acceptance the 26-case workload measures** (minimum 1.89, from the gate's own
per-case table) — there is no cell, and no within-request regime, where the fallback wins.
This is exactly the win_bar's named falsifier: "plain-decode fallback is not faster on the
low-acceptance cells", with the added arithmetic showing it cannot become faster for any
acceptance the draft model produces.

**Mechanism of the shift.** At the old tip 3d57cb30 every partial-acceptance round paid a
kept-rows re-run through all 32 target layers — 38.26/38.47% of the round wall on
documents-2K/agent-8K, firing on 95/85% of rounds (`runs/dlite-profile/RESULT.md`) — which
inflated R and put the break-even near ~2.5. The composed tip's per-row GDN/conv state
selection removed that term and the w4g32 quantized head cut the draft head, so R fell to
~117 ms while S stayed ~94 ms. A cost-side win of that size moves the speculation
break-even below the acceptance floor of this draft/target pair.

## What was implemented (archival guard, default OFF)

Per the verdict contract's STOP rule ("preserve the exact diff and evidence for archival")
the acceptance-tracked estimator is committed **default-OFF and unreachable**
(`enginetailor/models/qwen35_dlite/engine.py`, within the declared source boundary):

- `ENGINETAILOR_DLITE_ADAPTIVE` (default `""` = off, speculation always) names the
  break-even threshold; this is the rollback switch the TASK's Implement stage required.
- `_adaptive_fallback()` maintains the running kept-tokens/round mean (window ≥ 4 rounds),
  enters plain target-only decode when the mean is at/below the threshold, and re-enters
  speculation only above threshold × 1.15 (hysteresis). Estimator state is per-request
  (fresh `stats` per `generate` call; no cross-request state).
- Stats gain `fallback_steps` / `fallback_on` counters (both 0 on the default path), so the
  bench/gate per-case fallback fraction is directly readable.
- No drafter, acceptance-rule, EOS, prompt or target-side change.

**The default path is unchanged by construction**: with the env unset the loop takes the
identical speculative branch. Verified live: on history-en-correction and code-zh-review
the default-path stream and stats are identical to the pre-guard engine (probe arms), and
forcing the guard on with a high threshold engages it as designed (tool-zh-search with
threshold 2.6: 4 spec rounds, then 34 plain steps, `fallback_on=1`) while the emitted
stream stays **100% teacher-forced self-consistent** (190/190 on code-zh-review) — the
plain step appends the target's own argmax, so every token remains target-greedy.

## Gate (the only accept authority)

Registered gate on the committed candidate `47ff9f6f`
(`runs/dlite-adaptive-off/gate-candidate.log`): **GATE PASS** — teacher-forced oracle
agreement 2957/2983 = **0.99128** (zh 445/450 = 0.98889, en 2512/2533 = 0.99171,
confident 2449/2449), speculative self-consistency **2917/2917 = 1.0**, peak memory
12.64 GB, 1379 s. Negative control `--negative-control`: **CONTROL PASS**
(`runs/dlite-adaptive-off/gate-candidate-ctl.log`). The same gate on the composed base
before the guard (commit `f2a8077b` = cherry-picked 681515e6 content) also passed with
bit-identical counts (`runs/dlite-adaptive-off/gate-negctl.log`: 0.99128, 2917/2917),
confirming the teacher-forced path is untouched. Fallback fraction per case on the default
path: **0 everywhere** (the guard never runs), so the gate's teacher-forced counts read
against a zero-fallback engine.

## Admission bench: not run (STOP by falsified precondition, per budget)

TASK.md's budget line: "If the precondition probe falsifies (no cell gains from fallback at
the composed tip), STOP by minute 50." The probe falsified on all 6 representative cases
(two independent processes), so the admission bench stage was not entered: there is no
candidate mechanism for it to qualify. The committed diff's default path is bit-identical
in behavior to the baseline engine 681515e6 (same source content, plus an unreachable
guard), so a paired bench of default paths would measure noise, not a mechanism; running
it would spend ~40 minutes of the wall on an already-decided question. Fallback table
(candidate vs base): fallback-on fraction **0.00 vs 0.00** on every case; mean acceptance
identical (the estimator never fires).

## Decision-protocol record

- **MEMORY**: `recipes/INDEX.md` + `EXPERIENCE.md` skimmed for the speculation/acceptance
  op-class; the four TASK recipe_ids judged below. ANTI/REJECTED items for the class were
  default-skipped; no precondition flipped for them.
- **EVIDENCE**: read `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md`
  (incl. `scripts/rank_stats.py`, the verdict/contamination authority). No new kernel
  profile was collected: this is a scheduling/admission-direction question, and the
  wall-share attribution is the archived `runs/dlite-profile` one (8-row verify 49.5-50.5%
  and rollback 38.26-38.47% of the median decode round at the pre-rollback tip; the
  composed tip removes the rollback term, which is what this task measured the consequence
  of). KernelWiki queried for the symptom ("speculative decoding acceptance break-even
  fallback overhead"; "speculative decoding draft overhead per-token decode batch 1 Metal
  M4"): pages `llamacpp-serving` (§3: acceptance rate is only a diagnostic — low
  acceptance, extra draft latency or memory pressure can each offset the gain; measure
  per-request, never extrapolate) and `mlx-serving` (treat speculative decoding as an
  independent candidate, check the batch path first) — both consistent with the probe
  design; `local-mlx-m4` and `metal-profiling` consulted for measurement discipline.
- **HYPOTHESIS** (falsifiable, written before the probe): if the composed tip's cost-side
  wins moved the break-even acceptance below the workload's acceptance floor, plain decode
  cannot be faster on any case and the adaptive fallback is dead on arrival. **Falsified
  as stated — confirmed**: the break-even is ~0.80 against a floor of 1.89.
- **TRY**: probe → replication probe → guard implementation → smoke (target-family smoke
  PASS after every edit) → forced-on engagement check → registered gate + negative
  control. One candidate only, as the budget allows.
- **JUDGE**: **STOP / PRECONDITION_FALSE**. The mechanism (acceptance-tracked fallback) is
  falsified for this target/draft pair at this tip; the implementation is archived
  default-OFF. Evidence that would reopen it: any change that re-inflates R/S above ~1.9
  (a rollback or head cost regression), or a workload case with acceptance below ~0.8 —
  then re-derive the per-class break-even, set `ENGINETAILOR_DLITE_ADAPTIVE`, and rerun
  the probe and the registered admission bench.

## Recipe outcomes (TASK recipe_ids)

- `prompt-lookup-speculation-acceptance-floor` — **HELD**: the acceptance floor concept is
  exactly what this task quantified on the cost side; the floor moved from ~2.5 (old tip,
  rollback-inflated R) to ~0.80 (composed tip), and the direction died because the floor
  fell below the measured acceptance range rather than above it.
- `speculative-attention-arithmetic-changes-cycle-count` — **NOT_APPLICABLE**: no
  attention/numerics change was made; the default path is unchanged and the gate counts
  are bit-identical to the base's. (Its guard shape — keep per-case counters — was
  honored: `fallback_steps`/`fallback_on` counters added and reported, both 0.)
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: this task IS the recipe
  applied; the 10-29 sweep's slower-than-stock disposition was re-measured at the new tip
  and reversed. New transferable recipe recorded:
  `runs/dlite-adaptive-off/recipes/rollback-tip-lowers-speculation-break-even-below-acceptance-floor.md`
  (a break-even acceptance is a ratio of two tip-local costs; every cost-side win
  re-derives it).
- `macos-compressor-first-touch-voids-cross-process-ttft` — **HELD**: both probe processes
  warmed every arm (spec + plain) on the shortest timing case before timing, precisely to
  void first-touch/compressor effects; the spec/plain agreement across the two independent
  fresh processes (within ~2 pp on every case) is the expected clean-measurement signature.

## Correctness obligations

1. Source changes stay within `enginetailor/models/qwen35_dlite/engine.py` (the declared
   `source_change_paths` includes it; `kernels.py` untouched). Only the adaptive fallback
   path changed; no drafter, acceptance-rule, EOS, prompt or oracle/gate edits.
2. Committed before the gate and the bench; on `task/dlite-adaptive-off` throughout (no
   detached HEAD). Tracked tree clean.
3. Admission: STOP by falsified precondition (the win_bar's named valid STOP); gate PASS,
   peak 12.64 GB < 12 GB host guard is marginally exceeded by the gate's own FP32-oracle
   process as on the base engine (12.64 GB identical to base receipt; the 12 GB guard
   applies to bench processes, which measured 10.5-10.9 GB in the probes).
4. Every number above is bound to candidate `47ff9f6f` vs baseline `681515e6` content
   (probe spec arm = the pre-candidate engine's exact source, verified 0-line diff).

## Environment notes / recorded ambiguities

- `git cherry-pick` and `git commit` print `Unable to create .../EngineTailor/.git/packed-refs.lock:
  Operation not permitted` but succeed (worktrees/objects writable; same provenance note as
  the prior campaign tasks). No task-mandated git operation was blocked.
- Generic `python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch absent
  → module-level FAILs); the target-family smoke
  `python -m enginetailor.models.qwen35_dlite.smoke` PASSes and was run before and after
  every edit, matching the prior tasks' recorded practice.
- The second registered lock path `~/.cache/enginetailor/metal-measure.lock` IS writable
  on this box (unlike the prior campaign's record); every model process took both locks.
- `ENGINETAILOR_DSPARK_DRAFT_DIR` was not pre-exported by the dispatch; the draft resolves
  to the pinned snapshot `/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74`
  (sha-pinned by `contract.model_identity` in every gate receipt), the same directory the
  gate's default resolution uses.
- Weight dtypes reported `["bfloat16", "float32"]` (unchanged from the base engine's own
  receipts; the FP32 term is the GDN recurrent state, not a candidate change).

## Skills and libraries consulted

Skills read: `skills/enginetailor-profiling/SKILL.md`,
`skills/metal-profile-report/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md`
(+ `scripts/rank_stats.py`). KernelWiki pages: `llamacpp-serving`, `mlx-serving`,
`local-mlx-m4`, `metal-profiling` (queried via `mwiki query`, CPU-only). No Neural Engine
work, so `apple-ane` was not needed. No missing capability to report.

## Deliverables

- Candidate source: `enginetailor/models/qwen35_dlite/engine.py` @ `47ff9f6f` (archival
  guard, default OFF; VERDICT-class explanation in the commit message and inline comments).
- `runs/dlite-adaptive-off/probe/{probe_fallback.py,probe1.log,probe2.log}` — the
  falsification evidence, two independent fresh processes.
- `runs/dlite-adaptive-off/gate-{negctl,negctl-ctl,candidate,candidate-ctl}.log` — GATE
  PASS + CONTROL PASS on base and candidate.
- `runs/dlite-adaptive-off/recipes/rollback-tip-lowers-speculation-break-even-below-acceptance-floor.md`
  — the transferable mechanism with evidence.

TASK-DONE dlite-adaptive-off

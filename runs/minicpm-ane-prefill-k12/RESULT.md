---
slug: minicpm-ane-prefill-k12
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none admitted; stage D descriptive per-case B/A latency 0.945-1.014 and decode 0.990-1.015, all four arms swap-clean; D2 failed on retrieve-en-exception
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1516.24
metric_after: 1511.69
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-prefill-bounded-resident
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At COMMITTED_K = 12 (0.91 GB of FP16 ANE programs) the pre-registered ABBA screen was swap-clean (D1 PASS) but D2 failed because retrieve-en-exception TTFT fell only 112.8 and 68.3 ms against the A-arm mean (bar 130.8 ms), while retrieve-zh-exception fell 222.7/228.8 ms; the bounded resident MLP therefore did not clear the registered long-case floor and the registered gain gate was not run.
direction_evidence: RESULT.md,runs/minicpm-ane-prefill-k12/screen/screen.json,runs/minicpm-ane-prefill-k12/numerics/gate_v2.json,runs/minicpm-ane-prefill-k12/semantic/receipt.json
direction_reopen_trigger: A fresh bounded screen in which both B arms clear the full 130.8 ms NG(130.8) long-case floor on retrieve-en-exception as well as retrieve-zh-exception while swap-clean; e.g. a design whose en-case saving per ANE layer exceeds ~11 ms at K=12, or a K with a higher per-layer saving that still fits the 16 GiB host.
summary: K=12 ANE prefill MLP passed gate_v2 numerics (max rms/budget 0.9524) and a swap-clean ABBA screen, but D2 failed on retrieve-en-exception (68-113 ms saved vs the 130.8 ms bar); semantic review was 16/16 identical; stopped before the registered gain gate.
---

# minicpm-ane-prefill-k12 — ANE prefill MLP at K=12 (STOP at stage D2)

Target authority: `.task-contract.json` (openbmb/MiniCPM5-2B BF16, revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 16 GiB, workload
agent-v1-b1-ctx4096-o256, batch 1, ctx<=4096, output<=256, fresh KV per request,
native greedy non-thinking, the 16 frozen original trajectories, DSpark OFF).
Metric: `equal_category_geomean_request_latency_ms`, lower is better, one repeat.
Registered gate: `python -m enginetailor.models.minicpm.gate_v2_final --mode=gain`
plus `--negative-control`. Gate v3 noise rule: 10 valid ABBA/BAAB quartets (cap 15),
one-sided exact Wilcoxon p <= 0.05, HL gain > 0, no case significantly slower by
> 3% (p <= 0.05/16), futility after quartet 8.

Candidate commit: **`58859f6e4a0ee1b96c692d2a2c2a986e4cbf9e6c`** on
`task/minicpm-ane-prefill-k12` (unchanged all task; parent `.task-base` =
`5f38bc4e8ba8a8874a41ec8827ffa0105192a57a`). No source was edited after stage P,
so the branch owns one candidate commit.

## Implementation (stage P, turn 1)

The archived `minicpm-ane-prefill-bounded` diff (controller
`runs/minicpm-ane-prefill-bounded/diff.patch`, source head `5e5e5a67`) applied to
the two allowed paths, with exactly one change: `COMMITTED_K = 12` (from 21).
Layer set `layers_for_k(12)` = [1, 6, 7, 8, 10, 11, 14, 24, 26, 28, 40, 41];
own FP16 bytes 905,969,664 (0.91 GB). Unchanged: lean `CompiledMLModel` load path,
T_MIN = 1024, tile 2048, fixed scales, input/output guard, program cache, load
check and kill switch `ENGINETAILOR_MINICPM_ANE=0`.
`python -m enginetailor.smoke` -> SMOKE PASS; `python -m enginetailor.models.minicpm.smoke`
-> trusted scorer CPU smoke PASS. Record: `runs/minicpm-ane-prefill-k12/port.json`.
Re-verified this turn: the smoke still prints SMOKE PASS; `git diff 5f38bc4e 58859f6e`
touches only `ane_prefill.py` and `candidate.py`.

## Stage C — numerics on the candidate commit (GATE PASS, 77 s; turn 2)

`python -m enginetailor.models.minicpm.gate_v2 run --snapshot <snapshot>
--oracle-tensors ~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors`
under `orchestrate/lock_run.py`. Evidence:
`runs/minicpm-ane-prefill-k12/numerics/gate_v2.json` + `gate_v2.log`.

**GATE PASS** on all 16 cases; rule every case rms <= 0.99 x budget.

| case | rms / budget | worst / budget | confident flips | nonconfident flips |
|---|---|---|---|---|
| tool-en-read, tool-zh-json, code-en-fix, history-zh-plan, code-zh-fix, history-zh-correction, tool-zh-search | 0.9524 | 0.430-0.500 | 0 | 0 |
| retrieve-en-summary | 0.9456 | 0.4727 | 0 | 2 |
| history-en-correction | 0.9284 | 0.4906 | 0 | 0 |
| tool-en-route | 0.9245 | 0.4458 | 0 | 0 |
| retrieve-zh-exception | 0.9047 | 0.4825 | 0 | 2 |
| code-zh-review | 0.9001 | 0.4237 | 0 | 0 |
| history-en-plan | 0.8914 | 0.3665 | 0 | 1 |
| retrieve-en-exception | 0.8900 | 0.3692 | 0 | 0 |
| retrieve-zh-table | 0.8711 | 0.4804 | 0 | 0 |
| code-en-test | 0.8402 | 0.5000 | 0 | 0 |

Max rms/budget **0.9524** (bar 0.99); no confident flip; the five nonconfident
flips are positional scale ties, not answer changes. v1 continuity (reported only,
not gated): en 262/262, zh 168/171. ANE line:
`[ane-prefill] k=12 layers_on_ane=12 loads=12 rerolls=0 fallbacks=0
own_fp16_bytes=905969664 cache_hit=12 cache_miss=0 seconds=4.1`.
Host inside the gate process: swapouts 11,760,026 -> 11,760,026, swap 1089.75 ->
1073.75 MB, thermal 0/0 -> not contaminated by the `paired.contaminated` rule.

## Stage D — pre-registered ABBA arm screen (D1 PASS, D2 FAIL; 4 min 56 s)

Four trusted arm processes on `58859f6e` through the controller's
`paired.py arm --source <worktree> --snapshot <snapshot> --variant candidate`,
each under the common Metal lock, A = `ENGINETAILOR_MINICPM_ANE=0`, B = default.
Evidence: `runs/minicpm-ane-prefill-k12/screen/{0-A,1-B,2-B,3-A}.json`,
`screen.json`, per-arm logs, and `runs/minicpm-ane-prefill-k12/host-states.jsonl`.

Launch deviation (recorded, no timing redrawn): the first attempt at arm 0 (A)
and arm 3 (A) failed to launch (`rc=127`; zsh did not word-split the env prefix,
so `lock_run.py` received `"env ENGINETAILOR_MINICPM_ANE=0"` as one executable;
no arm process started and no JSON was written). The two B arms had already
completed normally. Only the two missing A arms were then executed, once each;
no B timing was re-measured. Effective execution order was B B A A rather than
the pre-registered A B B A. The host was swap-clean and thermal 0 across the
whole window, and the later A placement is the conservative direction for a
B-faster claim (A ran under the same or lower memory pressure than B).

| arm | role | metric (ms) | measured-pass swapouts | swap used MB | thermal | contaminated | free pages at start | peak MLX | wall |
|---|---|---|---|---|---|---|---|---|---|
| 0 | A | 1518.57 | 11,760,026 -> 11,760,026 | 1049.75 -> 1049.75 | 0/0 | no | 613,784 | 5.84 GB | 67 s |
| 1 | B | 1511.83 | 11,760,026 -> 11,760,026 | 1065.75 -> 1057.75 | 0/0 | no | 603,234 | 5.86 GB | 70 s |
| 2 | B | 1511.54 | 11,760,026 -> 11,760,026 | 1057.75 -> 1049.75 | 0/0 | no | 621,596 | 5.86 GB | 71 s |
| 3 | A | 1513.91 | 11,760,026 -> 11,760,026 | 1049.75 -> 1049.75 | 0/0 | no | 538,589 | 5.84 GB | 66 s |

B construction line in both B arms:
`k=12 layers_on_ane=12 loads=12 rerolls=0 fallbacks=0 own_fp16_bytes=905969664
cache_hit=12 cache_miss=0` (4.0-4.1 s of loads). All 36 Core ML windows in
`build-windows.json` are loads, no build or compile window; the inherited
boot-relative timestamp quirk is unchanged (see HANDOFF).

**D1: PASS** — `paired.contaminated(host_measured.before, host_measured.after)`
is false for all four arms; swapouts flat, swap used non-increasing and thermal 0
in every measured pass. K=12 at 0.91 GB eliminated the K=21 contamination.

**D2: FAIL** — bar = A-arm mean TTFT - 130.8 ms.

| long case | A TTFT (ms) | A mean | D2 bar | B arm TTFT (ms) | saving vs A mean | verdict |
|---|---|---|---|---|---|---|
| retrieve-en-exception | 2647.7, 2682.5 | 2665.1 | 2534.3 | 2552.3, 2596.8 | 112.8, 68.3 | **FAIL in both B arms** |
| retrieve-zh-exception | 2661.1, 2734.3 | 2697.7 | 2566.9 | 2475.0, 2468.9 | 222.7, 228.8 | pass in both B arms |

Equal-category metric: A mean **1516.24 ms**, B mean **1511.69 ms**, B/A
**0.9970** (-0.29%). This is descriptive only; D2 is the pre-registered screen
rule and it failed.

Per-case B/A ratios (mean of both arms per role; latency / decode ms per token):

| case | category | prompt tok | B/A latency | B/A decode |
|---|---|---|---|---|
| tool-zh-search | tool_use | 342 | 1.0017 | 1.0012 |
| tool-en-read | tool_use | 331 | 0.9942 | 0.9900 |
| tool-zh-json | tool_use | 154 | 1.0008 | 1.0022 |
| tool-en-route | tool_use | 153 | 1.0094 | 1.0090 |
| code-zh-fix | coding | 127 | 0.9928 | 0.9921 |
| code-en-fix | coding | 213 | 0.9978 | 0.9980 |
| code-zh-review | coding | 101 | 1.0092 | 1.0022 |
| code-en-test | coding | 154 | 1.0008 | 1.0007 |
| retrieve-en-summary | retrieval | 155 | 1.0009 | 1.0019 |
| retrieve-zh-table | retrieval | 96 | 0.9980 | 1.0045 |
| history-zh-plan | conversation | 181 | 1.0135 | 1.0134 |
| history-zh-correction | conversation | 136 | 1.0051 | 1.0116 |
| history-en-plan | conversation | 172 | 1.0115 | 1.0134 |
| history-en-correction | conversation | 143 | 0.9924 | 1.0147 |
| retrieve-en-exception (long) | retrieval | 2029 | 0.9803 | 0.9976 |
| retrieve-zh-exception (long) | retrieval | 2032 | 0.9455 | 0.9911 |

The 14 short cases span latency B/A 0.9924-1.0135 and decode 0.9900-1.0147, so
the ANE residency did not materially move decode or sub-1024-row prompts. Prefill
is 54.7% (en) / 60.5% (zh) of the long A-arm request; the en case needs about
9.4 ms saved per ANE layer to clear the bar, the zh case about 18.6 ms.

## Stage E — semantic retention review (always run; 47 s collection)

`ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`, so the terminal candidate needs an
original-versus-candidate answer review even after a STOP. Command (the tool
acquires the common Metal lock itself, so it is not wrapped in `lock_run.py`):

`python <controller>/orchestrate/semantic_compare.py --runtime minicpm-mlx
--candidate-worktree <worktree>
--suite <controller>/targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json
--baseline 5f38bc4e8ba8a8874a41ec8827ffa0105192a57a --baseline-variant public
--candidate-variant candidate --reference <controller>/campaigns/minicpm5-m4-ane-20261021/original-output
--snapshot <snapshot> --output runs/minicpm-ane-prefill-k12/semantic`
then `--check-review`.

- Collection 05:33:59-05:34:46Z on committed head `58859f6e`; receipt status
  `completed` with all artifact hashes (`semantic/receipt.json`).
- 16/16 cases are `identical` (byte-identical text and token ids including EOS).
  `--check-review` printed **SEMANTIC REVIEW ACCEPTED**.
- Original quirks are preserved unchanged and are not candidate regressions:
  code-zh-review still wrongly calls `not x` equivalent to `x is None`;
  history-zh-correction still returns `docs/cache.md` despite the `guides`
  correction; history-en-correction still returns the relative `guides/cache.md`;
  retrieve-zh-table still omits the owners. All are pre-existing and identical.

## Stage F — registered gain gate and negative control (NOT RUN)

TASK 1d runs F only if C and D passed. D2 failed, so neither
`orchestrate/acceptance_runner.py <worktree>` nor its `--negative-control` variant
was run. No paired quartets were collected and no gate claim is made.

## Elapsed

| stage | window (UTC 2026-10-22) | elapsed |
|---|---|---|
| P (turn 1) | recorded 05:21:44 | within 10 min budget |
| C numerics | 05:24:03-05:25:20 | 77 s |
| D screen (4 arms, incl. 2 failed launches) | 05:28:29-05:33:25 | 4 min 56 s |
| E semantic collection | 05:33:59-05:34:46 | 47 s |
| E review + check | ~05:34:46-05:36 | ~1 min |
| F | not run | 0 |
| report | from ~05:36 | ~10 min |

Task start `.task-started` 05:20:39Z; absolute deadline 07:15:39Z.

## Measured facts, inferences, unknowns

Measured facts:
- gate_v2 numerics GATE PASS on `58859f6e`, max rms/budget 0.9524, no confident flip.
- D1 PASS: all four screen arms swap-clean and thermal 0.
- D2 FAIL: retrieve-en-exception saved 112.8 / 68.3 ms vs the 130.8 ms bar;
  retrieve-zh-exception saved 222.7 / 228.8 ms.
- Descriptive equal-category metric B/A 0.9970; 14 short cases within
  latency 0.9924-1.0135 and decode 0.9900-1.0147.
- Semantic review 16/16 identical, check accepted.

Inferences (not admission):
- At 0.91 GB the resident-payload lifetime bound removed the K=21 swap/paging
  contamination (D1), consistent with the recipe.
- The K=12 en-case saving is ~9.4 ms/layer, below the K=21 clean-arm observation
  of 10.0 ms/layer and well below the ~21.8 ms/layer forecast; the zh case keeps
  ~18.6 ms/layer. The forecast of ~240 ms per long prompt held only for zh.
- The overall metric still improved ~0.3%, matching the inferred net, but the
  pre-registered per-case floor is stricter than the metric.

Unknowns:
- Whether the en/zh asymmetry is case-specific (token distribution / kernel mix)
  or a measurement-order artifact; the screen order deviation (B B A A) cannot
  separate them.
- Whether any K below 12 could clear D2; not screened in this task and not
  authorized as a new direction here.

## Recipe

`resident-dense-layer-gain-needs-model-lifetime-bound` — **HELD** on its
memory/lifetime prescription: bounding the resident ANE payload to 0.91 GB kept
every arm of a fresh four-arm screen swap-clean (D1), unlike K=21. It did not
deliver the forecast per-layer gain on retrieve-en-exception, which is why the
task stops at D2.

## VERDICT docstring (the one candidate variant)

`enginetailor/models/minicpm/ane_prefill.py`:
`VERDICT: BOUNDED-SUBSET-ANE-PREFILL` — the module provides the bounded ANE
prefill design; source admission requires the registered exact-commit gate v2
numerics, the complete-answer review and the paired v3 gain gate. Measured here:
numerics PASS and semantic review PASS, but the pre-registered D2 screen failed
(68-113 ms vs the 130.8 ms en-case bar), so the design is NOT admitted. The
`ENGINETAILOR_MINICPM_ANE=0` kill switch remains the rollback and the branch is
archived, not merged.

## Verdict

**STOP** (direction `minicpm-ane-prefill-bounded-resident`, TESTED_STOP /
MEASURED_STOP). Stage C passed and stage D1 passed, but the registered stage D2
long-case floor failed on retrieve-en-exception in both B arms, and the
pre-registered falsifier "a long-prompt TTFT reduction below 130.8 ms" fired.
Stage F was therefore not run; there is no GATE PASS and no merge claim.
Reopening evidence: a fresh bounded screen in which both B arms clear
A mean - 130.8 ms on retrieve-en-exception as well as retrieve-zh-exception while
swap-clean (e.g. an en-case saving above ~11 ms per ANE layer at K=12, or another
K with a higher per-layer saving that still fits the 16 GiB host).

TASK-DONE minicpm-ane-prefill-k12

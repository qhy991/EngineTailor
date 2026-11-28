---
slug: final-qualification-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 336.41
metric_after: 240.005
metric_direction: lower
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
recipe_outcomes: none
direction_id: final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact tip fa12c6537a0f869d124ac2a5e0709b0722415596 is ADMITTED at full tier (suite 240.01 s vs paired baseline 336.41 s, -28.66%, every run byte-identical, no cell slower), the milestone m4-water-107 measured 538.19 s vs 554.35 s (-2.92%, exact), and against trial 20 (same vendored tree) the suite drifted only -0.89% with per-cell candidate drift within +-1.8% and baseline drift within +-3.4%.
direction_evidence: RESULT.md,runs/final-qualification-a/judge-rows.json,runs/final-qualification-a/gate.txt
summary: Read-only exact-tip qualification PASSED - full trial trial-23 ADMITTED at -28.66% suite with all runs byte-identical, milestone -2.92% exact, GATE PASS and CONTROL PASS; verdict STOP because this measurement task promotes nothing.
---

# final-qualification-a — read-only qualification of the campaign tip `fa12c6537a0f869d124ac2a5e0709b0722415596`

Read-only measurement (`change_class: measurement`, `integration_policy: archive_only`). No source
was written, no commit was made, no model was run outside the trusted judge. The dispatch HEAD was
already the pinned tip and stayed there: `git rev-parse HEAD` = `fa12c6537a0f869d124ac2a5e0709b0722415596`.

Both trials were requested on the exact tip through the trusted judge service:

* `full` — `final-qualification-a-full-1` → ledger **trial 23**, verdict **ADMITTED**.
* `milestone` — `final-qualification-a-milestone-1` → ledger **trial 24**, verdict **MILESTONE**.

No retry was needed or spent (both receipts are `done`/`measured` on the first request). No request
beyond the two in TASK §0 was made.

## Host precheck (`runs/final-qualification-a/host-precheck.txt`)

| probe | value |
|---|---|
| utc | 2026-11-28T00:38:48Z |
| vm_stat | pages free 864635; active 576000; inactive 4444364; wired 229694; compressor 116667 pages |
| sysctl vm.swapusage | total 4096.00M, used 3223.81M, free 872.19M (encrypted) |
| memory_pressure (tail -1) | System-wide memory free percentage: 93% |
| df -h ~ | /dev/disk3s5 926Gi, used 625Gi, avail 272Gi, 70% |
| live model processes | no `h3 --profile`; no `minimax_h3.runner` |
| judge service | pid 49809 `… minimax_h3_judge.py --config …/judge.json serve --until 2026-11-28T12:19:52Z` |

No model process was alive, so no wait was needed. The only judge-related process is the owner's
trusted service, which owns the accelerator lock `/tmp/enginetailor-metal.lock` for each measurement
window; the `request --wait` calls were therefore issued directly rather than wrapped in
`lock_run.py`, which would have deadlocked against the service's own acquisition of the same lock.

## Receipts

* full — `runs/final-qualification-a/receipt-full.json` (request `request-full.json`)
* milestone — `runs/final-qualification-a/receipt-milestone.json` (request `request-milestone.json`)

Full receipt (trial 23): `status measured`, `verdict ADMITTED`,
`reason "suite -28.66%, every run byte-identical"`, `suite_candidate_s 240.005`, `suite_baseline_s
336.41`, `suite_change -0.2865699592758836`, `all_exact true`, `max_footprint_gb 20.26`,
`measure_wall_s 1182.4`, `prepare.status prepared` (bytes 20834058560; the repeat preparation run
reproduced every artifact byte-for-byte, real_s 16.21 → 14.44).

Milestone receipt (trial 24): `status measured`, `verdict MILESTONE`,
`reason "production-shape check, change -2.92%; never admission"`,
`suite_candidate_s 538.19`, `suite_baseline_s 554.35`, `suite_change -0.0291512582303598`,
`all_exact true`, `measure_wall_s 1120.5`.

## Per-cell table (trial 23, full tier)

Medians over 2 paired runs per cell (AB followed by BA); `pair0`/`pair1` are the two candidate
runs. All 24 candidate+baseline runs of the trial are byte-identical to the frozen capture
(`all_exact true`, `exact_runs 2` per cell).

| cell | baseline median s | candidate median s | change | pair-0 s | pair-1 s | exact |
|---|---|---|---|---|---|---|
| s1-establish (896x512x22, t2v) | 41.830 | 27.325 | -34.68% | 25.27 | 29.38 | yes |
| s2-conflict (896x512x22, fl2va) | 50.420 | 34.270 | -32.03% | 33.71 | 34.83 | yes |
| s3-intervene (896x512x22, fl2va) | 50.130 | 33.930 | -32.32% | 33.44 | 34.42 | yes |
| s4-water (1344x768x22, fl2va) | 94.150 | 76.340 | -18.92% | 76.13 | 76.55 | yes |
| s5-realize (896x512x22, fl2va) | 49.940 | 34.235 | -31.45% | 34.11 | 34.36 | yes |
| s6-night (896x512x22, fl2va) | 49.940 | 33.905 | -32.11% | 33.36 | 34.45 | yes |
| **suite (sum of medians)** | **336.410** | **240.005** | **-28.66%** | | | |

No cell is slower than its paired baseline; the tightest cell change is s4-water at -18.92%, well
outside `noise.cell` = 1.5%, and the suite clears `noise.suite` = 3%.

## Milestone (never admission)

`m4-water-107` (s4-water production shape, 1344x768x107, where denoise dominates), 1 pair,
`all_exact true`:

| cell | baseline s | candidate s | change | exact runs |
|---|---|---|---|---|
| m4-water-107 | 554.35 | 538.19 | -2.92% | 1 |

Exactness holds at the long take; the change is small and positive-directional (the milestone does
not enter `suite_generate_s` and is reported only).

## Drift (`runs/final-qualification-a/drift.txt`)

The tip's vendored tree equals trial 20's admitted candidate (`text-encoder-buffers-a-full-1`,
candidate `a5a3bf4ece2a`). Trial 23's candidate/medians vs trial 20's candidate medians, and trial
23's baseline medians vs the A/A trial 1 baseline medians:

| cell | cand23 | cand20 | drift vs t20 | base23 | base01 | drift vs t1 |
|---|---|---|---|---|---|---|
| s1-establish | 27.325 | 27.705 | -1.37% | 41.830 | 43.285 | -3.36% |
| s2-conflict | 34.270 | 34.605 | -0.97% | 50.420 | 51.620 | -2.32% |
| s3-intervene | 33.930 | 34.540 | -1.77% | 50.130 | 51.180 | -2.05% |
| s4-water | 76.340 | 76.530 | -0.25% | 94.150 | 95.665 | -1.58% |
| s5-realize | 34.235 | 34.680 | -1.28% | 49.940 | 51.160 | -2.38% |
| s6-night | 33.905 | 34.090 | -0.54% | 49.940 | 51.115 | -2.30% |
| **suite** | **240.005** | **242.150** | **-0.89%** | **336.410** | **344.025** | **-2.21%** |

Candidate drift stays within `noise.cell` (max 1.77%); the baseline arm is uniformly ~2-3% faster
than the A/A row taken the previous day, which is a same-direction environment shift and does not
change any verdict (the paired comparison is made inside one window).

## Gate and control (`runs/final-qualification-a/gate.txt`)

```
GATE PASS: judge trial 23 ADMITTED fa12c6537a0f869d124ac2a5e0709b0722415596 at full tier: suite
240.01 s vs paired baseline 336.41 s (-28.66%), every run byte-identical (1 admitted, none contrary)
[exit=0]

CONTROL PASS: every perturbed copy of the judge evidence was convicted
[exit=0]
```

## Levers, skills and knowledge sources

This is a read-only qualification: there is no optimization lever, no candidate diff and no
regression risk to weigh, so `recipe_ids` is `none` and `recipe_outcomes: none`. No Metal KernelWiki
page or optimization skill was consulted because no kernel or mechanism was hypothesized or changed;
the acceptance authority is entirely the trusted judge's own receipt plus the controller
`gate_judge`. The dispatch contract's `optimization_intake` candidate (`h3c`) is the already-vendored
lane engine, consumed read-only at the pinned revision; nothing new was added.

## Verdict

**STOP** (read-only, `archive_only`). The full-tier trial is ADMITTED on the exact integration tip,
the controller gate re-derives GATE PASS from the judge-written numbers, and the negative control
CONTROL PASSes. The measurement task promotes nothing (`default_on: false`, `win_bar_met: false`,
`strategic_merge: false`, `regressions: none`); it is the evidence that the integrated campaign tip
is qualified. No evidence would reopen this: the two requested trials both returned measured
verdicts and the retry rule was not triggered.

TASK-DONE final-qualification-a

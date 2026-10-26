---
slug: m1pro-ttft-slowmode
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: ttft_1024_ms
metric_before: 487.65
metric_after: 701.31
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen3-m1pro-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=DID_NOT_HOLD;metal-shader-registration-history=NOT_APPLICABLE
direction_id: m1pro-ttft-slowmode
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The 1K TTFT slow mode is a schedule/host-state artifact of the multi-process bench, not a candidate property - it fired once in 17 scheduled 1K visits on the UNMODIFIED base (701.31 ms, +213.66 ms over the 487.65 ms 1K-only median) and 0/17 under 1K-only; in that event 97.2 % of the excess sat in the FIRST prefill chunk's eval (422.27 vs 214.59 ms median) coincident with the run's only large macOS memory-compressor decompression episode (82,198 pages = 1.29 GiB freed from the compressor store, which stood at 4,293 MB vs a 3,072 MB fast-visit median; 0 major faults, 0 swapins) - but the 6 % event rate is far below the registered 25-50 %, and an identical replication at lower compressor pressure (1.7-2.9 GB) produced 0/7 events, so the diagnostic bar is only partially cleared and the trailer claim (compressor pressure >=50 %) rests on a single instrumented occurrence.
direction_evidence: RESULT.md,runs/m1pro-ttft-slowmode/probe/x_pairs20_d128.json,runs/m1pro-ttft-slowmode/probe/x_repl14.json,runs/m1pro-ttft-slowmode/probe/x_pairs20.json,runs/m1pro-ttft-slowmode/probe/m_pairs20.json,runs/m1pro-ttft-slowmode/probe/smoke2.json
direction_reopen_trigger: Register a diagnostic (not a bench re-run) that (a) lets the host compressor reach the registered regime - >= 4 GB compressor pages and <= 2.5 GB free pages, i.e. the state measured at the reproduced event - and (b) records per-visit vm_stat compressor/decompression counters. ACCEPT only if >= 3 of 20 scheduled 1K visits are >= 600 ms while 0/20 1K-only visits are, each with the excess concentrated in chunk 1 and a >= 10x decompression spike. A single event (as here) is not enough to call the mechanism qualified.
summary: Read-only diagnostic on the unmodified dispatch base a2395d49 - the +210 ms 1K TTFT slow mode is a schedule/host-state artifact, not a candidate property; it reproduced once (701.31 vs 487.65 ms, 0/17 in the 1K-only control) as a first-chunk cost that coincides with a 1.29 GiB macOS compressor decompression episode, but the 6 % rate and the failed replication at lower pressure leave the win bar's rate clause unmet (gate n/a, no source change).
---

# RESULT — m1pro-ttft-slowmode (read-only schedule diagnostic)

## 0. What this is

`change_class: measurement`, `integration_policy: archive_only`. No repository
source, bench, testdata, gate, runner, runtime, variant, contract or rank_stats
file was edited. Dispatch HEAD is `.task-base` `a2395d49` and stays there
(`git status` shows no tracked change). The gate command in the contract was
not run: TASK §3 declares it a harness-integrity no-op for this read-only task
and there is no numeric change to qualify (`gate: n/a`).

`python -m enginetailor.smoke` → **SMOKE PASS** before the experiments.
All device work ran under both Metal locks (`/tmp/enginetailor-metal.lock`,
`~/.cache/enginetailor/metal-measure.lock`); peak per-process MLX active+cache
stayed ≈ 4.1 GB (one 16K prefill), ≤ 12 GiB; swap did not grow; free disk
stayed > 8 GiB.

Probe scripts and JSON receipts (untracked, as required):

| file | what it is |
|---|---|
| `runs/m1pro-ttft-slowmode/probe/schedule_probe.py` | same-process paired probe (TASK §2.1 design) |
| `runs/m1pro-ttft-slowmode/probe/schedule_probe_x.py` | 3 resident arm processes: 16K-in-A → timed 1K-in-B vs 1K-in-A → timed 1K-in-B |
| `runs/m1pro-ttft-slowmode/probe/schedule_probe_m.py` | stock `mlx-lm` predecessor vs engine, matched idle period |
| `runs/m1pro-ttft-slowmode/probe/smoke2.json` | same-process result (2 pairs, pilot) |
| `runs/m1pro-ttft-slowmode/probe/x_pairs20.json` | 3-arm, 10 S / 10 I, 8-token visits |
| `runs/m1pro-ttft-slowmode/probe/x_pairs20_d128.json` | **primary** 3-arm, 10 S / 10 I, full 128-token bench visits — contains the slow-mode event |
| `runs/m1pro-ttft-slowmode/probe/x_repl14.json` | replication, 7 S / 7 I, lower compressor pressure |
| `runs/m1pro-ttft-slowmode/probe/m_pairs20.json` | mlx-lm predecessor, matched 23 s idle, 10 S / 10 I |

## 1. Evidence trail (why this is not a candidate question)

The registered 10-block JSON of the preceding lane
(`/Users/haiyan/Documents/Infinity/Agent4Kernel/et-qwen3-ctx-24h/enginetailor-m1pro-seams-blocksoff/runs/bench-context/bench-context.json`,
80 visits, unmodified harness output) was re-analysed rather than re-run
(re-running the registered 3-tier bench is explicitly out of scope). Two facts
fall out of it:

1. **The slow mode is a per-visit, not a per-arm, event**, and it never occurs
   after the same process's own preceding visit:

   | arm | predecessor process | slow (≥ 580 ms) / n | 1K values (ms) |
   |---|---|---|---|
   | baseline | baseline/twin (same process) | 0/8 | 477–491 |
   | baseline | candidate | 0/4 | 488–503 |
   | baseline | mlx | 6/8 | 585 607 609 627 649 699 (+488 500) |
   | candidate | candidate (same process) | 0/3 | 444–456 |
   | candidate | baseline | 4/4 | 667 671 672 676 |
   | candidate | twin (=baseline process) | 5/9 | 548 588 619 665 666 668 (+458 461 462) |
   | mlx | any | 0/20 | 403–556 |

2. **Inside a slow visit only the 1K is slow.** For the candidate the 4K TTFT is
   2430–2451 ms in slow visits vs 2427–2452 ms in fast ones, and the 16K TTFT is
   20.6–20.8 s in both. So the penalty is a one-shot event paid by the *first
   request after the process gap*, not a sustained host/clock/memory state.

That kills the obvious "the 16K tier is expensive / the host is throttled"
readings and localises the trigger to the process boundary plus whatever state
another process's 16K visit leaves behind.

## 2. Paired probes on the unmodified base

All probes run the exact benchmark shape: fresh `MlxSession`, the protected
`append_logits` chunked path (chunk 512), `top1` (argmax + eval + synchronize +
`.item()`), then the remaining 127 greedy decodes untimed. "Condition S" = a 1K
visit immediately after another process's 16K prefill **plus its 128-token
decode**; "condition I" = the same 1K visit after a 1K request (1K-only
schedule).

| probe | S median | I median | Δ median | slow (≥600 ms) S / I |
|---|---|---|---|---|
| same process, 16K→1K vs 1K→1K (TASK §2.1 design, pilot) | 493.13 | 488.46 | +4.67 | 0/2, 0/2 |
| 3 arm processes, 8-token visits (n=10/10) | 497.52 | 488.77 | +8.75 | 0/10, 0/10 |
| **3 arm processes, full 128-token visits (n=10/10)** | **499.65** | **487.65** | **+11.99** | **1/10, 0/10** |
| replication, 128-token visits (n=7/7) | 495.30 | 488.23 | +7.07 | 0/7, 0/7 |
| mlx-lm predecessor, matched 23 s idle (n=10/10) | 507.23 | 507.71 | −0.47 | 0/10, 0/10 |

**The slow mode reproduced once, on the unmodified base**: visit `pair 8` of the
primary run, 701.31 ms against a 487.65 ms 1K-only median, i.e. **+213.66 ms**,
indistinguishable from the registered +210 ms cluster (664–676 ms above the
candidate's 444–462 ms fast mode). It is 0/17 under the 1K-only schedule across
the primary and replication runs, so the schedule dependence is reproduced
directionally — but at 1/17 ≈ 6 %, far below the 25–50 % the registered run
showed, and the replication did not recur.

## 3. Instrumented trace of the reproduced event

Per-phase timing inside the timed 1K (`x_pairs20_d128.json`, pair 8), with the
system `vm_stat` counters sampled immediately before and after the visit:

| phase | slow visit | fast-visit median (I) | delta |
|---|---|---|---|
| session create | 0.06 ms | 0.06 ms | 0 |
| **chunk 1 (512 tok) eval** | **422.27 ms** | **214.59 ms** | **+207.7** |
| chunk 2 (511 tok) eval | 245.09 ms | 245.17 ms | −0.1 |
| final call build + eval | ~16 ms | ~15 ms | +1 |
| top-1 argmax/eval/sync/item | ~5 ms | ~5 ms | 0 |
| **TTFT** | **701.31 ms** | **487.65 ms** | **+213.7** |

`97.2 %` of the excess is the first prefill chunk; the second chunk, the
decode-shaped final call and the top-1 are untouched — the same 1K-only
signature the registered run shows across its tiers.

Host/driver state across that visit (Δ over the visit, system-wide `vm_stat`):

| counter | slow visit | fast-visit median (S / I) |
|---|---|---|
| `decompressions` | **82,198 pages (1.29 GiB)** | 226 / 504 |
| `pages_stored_in_compressor` | **−76,963 pages** | −450 / −500 |
| compressor occupancy before → after | **4,293.2 → 3,121.8 MB** | 3,071.8 MB before |
| `pages_free` | +70,464 pages | +80,854 / −1,112 |
| `swapins` / `swapouts` | 0 / 0 | 0 / 0 |
| `pageins` | 959 | 311 / 178 |
| measured-process `majflt` | 0 | 0 |
| measured-process `minflt` | 380 | 286 / 118 |

The event fires exactly when the compressor store is at its run maximum
(4.29 GB, vs a 3.07 GB fast-visit median) and drains 1.17 GB of compressed
memory while the first chunk allocates and evaluates.

**Named mechanism (≥ 50 % share in the reproduced event): macOS memory-compressor
decompression.** The measured visit's first chunk carries 97.2 % of the +213.7 ms
and coincides with the run's only decompression episode (82,198 pages vs a
464-page median across all 18 other visits, a 163–177× step). Zero major faults
and zero swapins rule out disk paging; zero compression during the visit rules
out the visit causing it. The decompression is host-level work (kernel
compressor threads on unified memory), not a proven refault of the measured
process's own weights: the measured process reports only +94 minor faults
(380 vs 286), far below the 82,198 pages decompressed. So the honest statement
is: **the idle arm process's resident pages are compressed while another arm's
16K visit drives the system into compressor pressure; when that arm's visit
finally arrives, the first prefill chunk pays the decompression of that memory —
directly or as kernel decompression work competing for the same memory
bandwidth.** The second chunk is unaffected because the episode is over by then.

The replication is a negative control for this reading: it started with the
compressor at 1.74 GB and never exceeded 2.90 GB, produced 0/7 slow visits, and
showed 9–125 decompressions per visit. **The slow mode tracks compressor
pressure, not the 16K tier per se.**

## 4. The other candidate mechanisms, measured and rejected

- **Metal buffer-cache / heap state in the measured process.** Rejected. After a
  16K request the predecessor's MLX cache is empty (`cache_bytes: 0`,
  `active_bytes` back to 1.44 GB) and the measured process's allocator counters
  are identical in S and I. The same-process probe (where allocator state is the
  only difference) gives +4.7 ms, 2 % of the +210 ms.
- **Per-chunk `eval` + `sync` + `mx.clear_cache()` interaction in
  `append_logits`.** Rejected as a trigger: the same-process probe keeps the
  identical chunk pipeline and produces no slow mode; within a slow visit only
  chunk 1 moves, and chunk 1's budget is unchanged in every fast visit.
- **Unified-memory page/malloc behaviour, generic form.** Real but small: the
  steady cross-process penalty is +8.8 to +12.0 ms (≈ 2-5 %) with 120–300 minor
  faults and 0 major faults, and it disappears entirely (+/−0.5 ms) when the
  measured process's idle period is matched across conditions. Only the
  compressor episode turns it into +210 ms.
- **mlx-lm precedence.** The registered run shows the base arm slow after the
  *stock mlx-lm* arm (6/8). Under a matched-idle, same-shape probe this did not
  reproduce (507.23 vs 507.71 ms, n=10/10); the mlx predecessor only lowers free
  memory by ~0.5 GB. So "mlx-lm leaves a special driver state" is not supported
  once the idle time is matched.

## 5. Candidate property or schedule/host-state artifact?

**Schedule/host-state artifact.** It is not carried by any candidate's code:
the registered run fires it on the base (5–6/20) and the A/A twin (3/20) as
well as the candidate (10–11/20); it never fires under a 1K-only schedule;
it never fires after a process's own preceding visit (0/10 same-process pivots
in the registered data, 0/12 in my same-process and cross-process probes); it
only appears when an arm is idle across another process's 16K visit *and* the
system compressor is under pressure. The candidate's higher hit rate in the
registered run is explained by its lower fast-mode baseline (444–462 ms vs
477–503 ms), not by anything it does.

**Minimal change that avoids it** (both are protocol-side; the engine cannot
stop the kernel from compressing an idle process's pages):

1. **Bench protocol, cheapest:** make the measured 1K visit not be the
   first-touch request after the cross-process gap — either order a visit's
   tiers descending (16K → 4K → 1K) so the 1K follows the 4K inside the same
   process, or issue one untimed warm request to the arm immediately before its
   timed 1K. Either costs ~0.5 s per visit and removes the one-shot event
   observed here; it does not change what is measured (the 1K prefill itself).
2. **Bench protocol, defensible:** extend the contamination rule in
   `rank_stats` used by `bench_context` (`contaminated(before, after)`) to void
   a block whose per-visit `vm_stat` shows a compressor occupancy above a
   threshold or a decompression step >= 10× the run median — the same class of
   host-state guard the harness already applies to swap-outs and thermal
   pressure.
3. **Engine-side:** none is recommended. A keep-warm thread or a forced
   `mx.clear_cache()` policy cannot prevent compression of memory the process is
   not touching, and adding one would trade a bench artifact for a real resource
   cost.

## 6. Recipes

- `growing-window-ramp-cost-is-first-touch` — **DID_NOT_HOLD.** The recipe says
  a cold ramp/steady inversion is first-touch per distinct shape and is erased
  by one warm pass. Here every shape is warm (the same 1K prompt ran 20+ times,
  the 4K and 16K in the same visit are untouched), and a warm 1K request
  immediately before the timed one (condition I) does not prevent the event.
  The cost is not per-shape first touch; it is per-*gap* first touch of host
  memory that the kernel compressed.
- `metal-shader-registration-history` — **NOT_APPLICABLE.** It is a profiling
  plumbing recipe (launch-history capture so samples resolve to shader names)
  with no performance claim; a shader-timeline capture was not in this task's
  scope or budget, and nothing in the trace suggests pipeline registration or
  JIT (no per-visit step in the 4K/16K TTFTs of the same process).

## 7. Verdict docstrings

No runtime variant was added, modified or defaulted by this task
(`source_change_paths` is empty); there is no variant docstring to carry a
VERDICT. The probe modules state their own read-only contract in their
docstrings and are untracked scratch under `runs/`.

## 8. Judgement — STOP (diagnostic partially met)

- Clause (1) of the win bar — *reproduce the slow mode on the unmodified base and
  its absence under 1K-only* — is met in the letter (1 × +213.66 ms vs 0/17) and
  not in the rate (6 % vs the registered 25–50 %); the prescribed **same-process**
  probe does not reproduce at all (+4.7 ms), because the effect needs the process
  boundary that the registered bench has and TASK §2.1's design predates.
- Clause (2) — *one mechanism carrying ≥ 50 %* — is met for the reproduced
  event: 97.2 % of the excess is in the first chunk, coincident with a 1.29 GiB
  compressor decompression episode (163–177× the fast-visit rate).
- Clause (3) — *instrumented trace* — met (`vm_stat`, per-phase timing, rusage
  faults, MLX allocator counters, all in the JSON receipts).
- Clause (4) — *artifact vs property, and the minimal change* — met (§5).
- The replication weakens the claim rather than confirming it: with the
  compressor below 2.9 GB the event does not occur. That is consistent with the
  named mechanism but leaves the rate unproven, so `win_bar_met: false` and the
  task stops here. Nothing is merged; the finding is an attribution anchor plus
  a proposed protocol guard.

No restart, no deadline extension, no gate or oracle change.

TASK-DONE m1pro-ttft-slowmode

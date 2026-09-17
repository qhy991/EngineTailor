---
slug: qwen3-06b-m1pro-mlx-exact-v2-quiescent
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: median_post_first_ms_per_token
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: the protected sidecar refused admission for the full 5400 s deadline — 0/30 calibration windows passed, foreign-CPU median/p95 exceeded the safety caps in all 30, the model was never loaded, and no denominator exists
---

# RESULT — exact-v2 quiescent denominator recovery (M2V, cell 11)

**Outcome: `NO_QUIESCENT_WINDOW`. The benchmark child never started. No
`median_post_first_ms_per_token` was produced, so cell 11 still has no
authoritative product denominator.**

This task is measurement-integrity only (`change_class=measurement`,
`source_change_paths=[]`, `integration_policy=archive_only`). It could not have
claimed a speed WIN, and it does not claim one.

---

## 1. Memory — recipes and experience consulted

| consulted | verdict | precondition on this target | used? |
|---|---|---|---|
| `recipes/INDEX.md` (all 18 entries) | — | scanned for a measurement/host-admission or Apple-Metal class | no match |
| `cross-backend-norm-rope-cast-parity` | WIN | only Apple-M1-Pro/Metal recipe; scope is `numerics-acceptance` (RMSNorm/RoPE BF16 cast seams) | **not applicable** — this task changes no numerics and runs no candidate |
| all remaining 17 recipes | WIN/ANTI/CONDITIONAL | every one is CUDA/B200/sm_100- or sm_120-scoped (DeepGEMM, FlashInfer, sgl-kernel, CUDA-graph capture) | **not applicable** — no CUDA on this box |

No recipe covers macOS host admission or measurement quiescence; that lesson is
what this cell is still trying to earn.

`EXPERIENCE.md` / `BACKLOG.md` M2V / `CAMPAIGNS.md` cell 11 carry the two
prior attempts, and both are diagnostics, not seeds:

- **M1P** (CLOSED ENABLE / no qualifying consumer) — exact zero-cost
  generation-stream residual `0.928666 ms/request` = `0.007636%` of run wall.
- **M1R** (CLOSED STOP / `UNRECONCILED reason=host_contention`) — samples
  `10.670465 / 10.485190 / 11.519379 / 10.406355 / 11.487446 ms/token`,
  median `10.670465`, all ten endpoint identities closed at `0.0 ms`, but
  pre-run load `23.82–32.34`; the supervisor then auto-rejected it at the first
  guard for editing protected `mlx_stock.py`.

Per TASK.md these were treated as **diagnostics only** — not baselines, not
headroom, not retry seeds. Nothing from them was reused as a value.

## 2. Evidence — Phase 0 preconditions (all green before the attempt)

| check | observed |
|---|---|
| `python -m omoe.smoke` (pre) | **PASS** |
| task contract | `change_class=measurement`, `source_change_paths=[]`, `integration_policy=archive_only` ✓ |
| model revision local | `…/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca` present (config/tokenizer/`model.safetensors`) |
| MLX / mlx-lm | **0.31.2 / 0.31.3** (required exactly) — Python 3.11.2, SoundMind venv |
| AC power | `AC Power`, battery 100% charged |
| thermal | `pmset -g therm`: no thermal, performance, or CPU-power warning recorded |
| competing omoe/MLX benchmark | none (`ps` empty; sidecar later confirmed `foreign_accelerator_processes: NONE` across all 1742 samples) |
| Metal lock | `/tmp/ane-m1pro-metal.lock` present and free; `lock_available=true` in **1742/1742** samples |
| branch / HEAD | `task/qwen3-06b-m1pro-mlx-exact-v2-quiescent` @ `278fc04` |

The host was *already* visibly loaded at launch (load1 7.31 on 10 logical CPUs
vs. the 0.75/CPU cap; max foreign process CPU ~181%). TASK.md forbids stopping
or pausing owner/system processes, and the sidecar — not the worker — owns
admission, so the single attempt was launched and allowed to judge the host.

## 3. The one attempt

The exact front-matter `benchmark_command` was run **once**, verbatim, with no
outer `flock`, no shortened windows, no threshold edit, no retry, no fallback
direct benchmark, and no output overwrite:

```
python scripts/quiescent_metal_measure.py --measurement-kind exact-baseline \
  --lock /tmp/ane-m1pro-metal.lock --deadline-seconds 5400 \
  --sample-interval-seconds 2 --calibration-windows 3 \
  --calibration-window-seconds 180 --calibration-gap-seconds 60 \
  --precheck-seconds 60 --confirm-seconds 180 --postcheck-seconds 60 \
  --sidecar-output evidence/quiescence-exact-v2.json \
  --benchmark-output evidence/stock-exact-v2-quiescent.json \
  -- python -m omoe.bench_mlx_stock --model Qwen/Qwen3-0.6B \
     --revision c1899de289a04d12100db370d81485cdf75e47ca \
     --prompt-tokens 512 --steps 128 --max-context 2048 \
     --warmup 2 --repeats 5 --output evidence/stock-exact-v2-quiescent.json
```

Terminal line:

```
QUIESCENCE_RESULT status=NO_QUIESCENT_WINDOW child_started=false artifact=evidence/quiescence-exact-v2.json
```

**Procedural note (recorded, not a deviation from the measurement contract):**
the harness caps a single foreground shell call at 600 s, while this sidecar
owns a 5400 s deadline. It was therefore launched as one direct child process
whose complete stdout/stderr was captured, and the session then blocked on it
and issued no other work until it exited. No outer lock, wrapper, or second
process was introduced, and the sidecar remained the sole admission owner.

## 4. What the sidecar measured — full assessment

Run window `2026-07-24T01:45:01Z → 03:14:59Z` (5399 s ≈ the full deadline),
**1742 samples** at 2 s, **30 calibration windows**, **0 passed**. Calibration
never completed, so no calibrated limits were derived, the precheck / locked
confirm / benchmark / postcheck phases were never reached, and `stability` and
`calibrated_limits` are both `null`.

Sidecar reasons: `calibration_insufficient_before_deadline` plus, per window:

| blocker | windows (of 30) |
|---|---|
| `foreign_cpu_median_above_limit` (cap 10%) | **30** |
| `foreign_cpu_p95_above_limit` (cap 25%) | **30** |
| `pageout_activity` | **30** |
| `disk_io_above_limit` (cap 10 MiB/s p95) | 21 |
| `load_above_limit` (cap 0.75/logical CPU) | 16 |
| `cpu_idle_below_limit` (floor 50%) | 3 |
| `swapout_activity` | 2 |
| `swapin_activity` | 1 |

Run-wide sample statistics:

| metric | min | median | p95 | max | limit |
|---|---|---|---|---|---|
| `max_foreign_cpu_percent` | 9.6 | **47.5** | **92.3** | **218.2** | median ≤10, p95 ≤25 |
| `load1_per_logical_cpu` | 0.269 | 0.599 | — | **1.468** | p95 ≤0.75 |
| `cpu_idle_percent` | 20.0 | 75.5 | — | — | p05 ≥50 |
| `memory_free_percent` | 35.0 | 46.0 | — | — | p05 ≥25 (**never breached**) |

Per-window p05/p95 summaries (the values the admission test actually judged):

```
window          cpu_idle_p05  load1/cpu_p95  disk_p95  mem_free_p05  fcpu_p95  fcpu_med
calibration_1          49.85          1.342     53.39          55.0     106.6      56.5
calibration_2          65.70          0.923     13.45          56.0      74.0      46.5
calibration_3          72.70          0.625      4.99          57.0      51.1      46.2
calibration_4          47.00          0.681     46.51          48.0      72.1      47.1
calibration_5          58.70          0.753     26.29          50.0      63.8      51.0
calibration_6          51.85          1.118     44.51          45.0      81.7      47.2
calibration_7          67.00          0.913     31.71          44.0      60.4      45.2
calibration_8          64.00          0.547     38.71          47.1      71.3      44.7
calibration_9          58.80          1.115     39.28          42.0      67.1      46.0
calibration_10         65.00          0.602      8.59          48.0      96.9      53.1
calibration_11         70.85          0.482      5.48          50.0      96.2      43.8
calibration_12         58.85          0.630     19.38          50.0     100.1      98.2
calibration_13         62.00          1.160     22.60          47.4      64.9      48.0
calibration_14         71.00          1.025      4.85          44.0     103.1      52.2
calibration_15         66.00          0.864     12.56          45.0      75.8      49.9
calibration_16         66.85          1.083     13.88          43.0      73.9      50.8
calibration_17         77.00          0.515      4.19          49.0      70.7      25.6
calibration_18         68.85          0.414      5.57          46.0      54.6      37.3
calibration_19         55.70          0.703     18.33          45.0      88.6      46.9
calibration_20         61.70          0.743     22.71          42.0      69.8      49.9
calibration_21         65.00          0.578     13.44          44.0      69.6      65.2
calibration_22         50.55          0.777     19.12          35.0      80.2      57.0
calibration_23         52.85          0.865     26.34          42.0      95.2      47.6
calibration_24         53.55          0.943     17.54          36.0      71.8      46.8
calibration_25         50.70          0.949     18.05          41.0      82.9      58.5
calibration_26         49.55          0.825     19.35          36.0      90.7      50.4
calibration_27         69.85          1.123     16.58          41.0      65.0      44.5
calibration_28         70.70          0.635      5.65          44.0      65.4      44.5
calibration_29         64.00          0.633      9.08          39.0      73.2      45.7
calibration_30         76.70          0.530      3.82          40.0      47.1      44.8
```

Memory/paging: `pageouts_delta > 0` in 585/1742 samples (total 28301, max 398);
`swapouts_delta` total 2388 (2 samples); `swapins_delta` total 8 (2 samples).

Host health held clean throughout — `thermal_warning`, `performance_warning`,
and `power_warning` were **false in every sample**, `ac_power` **true in every
sample**, `lock_available` **true in every sample**, `gpu_busy_count` **0** in
every sample, and both `foreign_accelerator_processes` and
`drawio_export_processes` were **empty for the entire run**. The failure is
purely unrelated host CPU/IO occupancy, not thermal throttling, not power, not
a competing MLX/omoe benchmark, not the known `AgentSignalLight` contaminator
(absent, as BACKLOG M2V expected), and not lock contention.

The contaminators were owner GUI/agent applications and macOS system daemons —
at launch `Cursor Helper (Renderer)` ~181%, `WindowServer` ~84%, `Cursor Helper
(GPU)` ~28%, this worker's own `claude` CLI ~26%, `ChatGPT/Codex (GPU)` ~25%;
at exit `bird`/iCloudDrive ~51%, `WindowServer` ~42%, `mediaanalysisd` ~27%,
`mobileassetd` ~17%, Spotlight `mds` ~17%. TASK.md forbids stopping or pausing
them, and none were stopped, paused, reniced, or otherwise touched.

## 5. Provenance not obtainable

`evidence/stock-exact-v2-quiescent.json` **does not exist**: the child was never
launched (`child_started=false`, `child_pid=null`, `child_exit_code=null`).
Consequently there are **no** five raw repeats, no median/CV/MAD-median/max-min,
no TTFT, no request wall, no output-token counts, no peak MLX memory, no
stream/synchronization identity (`mlx_lm.generate.generation_stream` /
`generate_step`), and no BF16/revision manifest from a run. Reporting any of
these would require inventing them or reusing M1P/M1R values, which TASK.md
forbids.

## 6. Gate and negative control — correctly NOT run

TASK.md §6 authorizes a gate **only if** the sidecar status is
`MEASURED_EXACT_BASELINE`, and states: *"If admission or stability fails, do not
load the model again for a gate."* Status was `NO_QUIESCENT_WINDOW`, so the
positive `omoe.gate_mlx` run and its `--negative-control` were **deliberately
not executed**, and `gate: n/a`. The gate and control remain unchanged and
unrun on this branch; this task therefore also carries no independent
correctness authority, by design.

## 7. Post-run verification

| check | result |
|---|---|
| `python -m omoe.smoke` (post) | **PASS** |
| `git diff --exit-code -- omoe/ tests/ scripts/ orchestrate/ recipes/ targets/` | **exit 0 — clean** |
| working tree | only untracked `evidence/` + dispatch bookkeeping files |
| oracle / gate / harness / workload / packages / site-packages | **untouched** |
| `pip install` / upgrade / downgrade | **none** |

## 8. Budget

~1.6 h wall (≈90 min of it the sidecar's own deadline), **0** source edits,
**0** speed candidates, **0** variants, **exactly 1** sidecar attempt, **0**
child benchmark sets, **0** retries, **0** gates, **0** negative controls — all
within the `<=3h` / one-attempt / no-auto-retry budget.

## 9. Variants

None. This task class authorizes zero candidates, so there is no variant to
carry a `VERDICT` docstring.

## 10. Judgement, and what would reopen it

**STOP.** The measurement-integrity SLA was not met. The correct reading is
narrow: the sidecar worked exactly as designed — it refused to spend the Metal
lock and a model load on a host that could not hold a 180 s window inside the
safety caps, and it produced a complete, auditable refusal instead of a
plausible-looking number. That is the whole point of M2V after M1R's
`host_contention`. A refusal costs one dispatch; a quietly contaminated
denominator would have poisoned every future ≥5% product-role claim on cell 11.

The falsifiable read on this attempt: **the blocker is not the omoe stack, the
model, MLX, thermals, power, the lock, or a competing benchmark — it is
unrelated owner GUI/daemon CPU occupancy, and it was present continuously for
90 minutes.** The evidence for that is `foreign_cpu_*` failing 30/30 windows
with a run-wide median of 47.5% against a 10% cap (a 4.75× miss, not a marginal
one), while every host-health and accelerator-exclusivity field stayed clean.
Notably `memory_free_percent` never breached its floor, so this is CPU/IO
occupancy rather than memory pressure.

Cell 11 stays **OPEN** with **no authoritative product denominator**, and M2V
stays unsatisfied. No speed candidate, recoverable role share, roofline,
hardware saturation, or next candidate is nominated or authorized here.

**What would reopen it:** one re-dispatch of this same unchanged task on a
genuinely idle box — no editor/agent GUI, no Spotlight/iCloud/media-analysis
indexing sweep, and no second CLI agent (including the worker's own) burning
CPU in the sampling window — such that `max_foreign_cpu_percent` holds median
≤10% and p95 ≤25%, load1 ≤0.75/logical CPU, disk p95 ≤10 MiB/s, and pageouts
stay at zero across three consecutive 180 s windows. Nothing about the
sidecar's thresholds, windows, or the benchmark should be changed to achieve
that; loosening them is precisely the failure M2V exists to prevent. If a
future attempt reproduces this refusal on an otherwise-idle host, the next
question is whether macOS background maintenance (`bird`, `mds`,
`mediaanalysisd`, `mobileassetd`) can ever be quiet enough for a 90-minute
admission on this box — an owner-level environment question, not a worker one.

`BASELINE_UNTRUSTED reason=no_quiescent_window_foreign_cpu_contention`

TASK-DONE qwen3-06b-m1pro-mlx-exact-v2-quiescent

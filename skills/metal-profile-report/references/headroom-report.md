# Headroom report from a Metal System Trace (`scripts/mst_report.py`)

Use this to decide where an MLX/Metal engine's remaining time goes, and what each part is worth on the suite,
before choosing a lever. It is structural evidence: acceptance still belongs to the unprofiled end-to-end judge.

## What it measures

| axis | question | source | output |
|---|---|---|---|
| occupancy | How much of the window does this process keep a command buffer executing? | `metal-gpu-intervals` | occupancy, command-buffer spans, gaps between buffers |
| idle causes | Why is the GPU idle? | GPU intervals joined to `metal-application-command-buffer-submissions` by `cmdbuffer-id` | host late / submit→start after a drain / stall with work committed; queue depth; drains |
| in-buffer work | What runs while a buffer is active? | `metal-shader-profiler-intervals` (bound template) | named shader time, classes, in-buffer bubbles |
| floor | How far is busy time from what the work needs? | caller's work model (bytes/FLOPs per cycle, achievable rates) | per-cycle waterfall, busy/floor |
| worth | What is each bucket worth on the suite? | judge `e2e.json` | seconds and suite share per bucket, per cell, measured or assumed |

## Definitions

- **Occupancy** is the union of the process's `metal-gpu-intervals`. These are command-buffer intervals: on MLX
  there is one encoder per command buffer, holding about 20–25 dispatches. A buffer running a chain of
  under-utilized small kernels counts as fully busy. Occupancy is not ALU or bandwidth utilization.
- **Idle classes.** Each gap between busy stretches is classified using the command buffer that ends it. The
  commit time is the end of its CommandBufferSubmission event.
  - **host late**: the buffer was committed after the gap opened. The host had not handed the GPU anything.
  - **submit→start**: the time from that commit to the GPU starting. This is the cold-start cost of a drain.
  - **queued stall**: the buffer was committed before the gap opened, and the GPU is idle anyway. Causes are
    dependencies or scheduling.
  - **unjoined**: the buffer has no submission row.
- **Drain**: a gap after which the next buffer was committed only during the gap.
- **Queue depth**: the number of committed, not-yet-completed buffers over time. A depth of 0 means nothing is
  outstanding.
- **In-buffer bubbles**: time where a command buffer is active but no shader is running. The shader timeline
  *samples* dispatches: on M5 Ultra / Xcode 27.2, 60–63 % of buffers carry rows. Bubbles and class times are
  therefore measured in covered buffers and extrapolated, assuming covered buffers are representative.
- **Exclusive shader time** splits concurrent shaders equally. Summed durations overlap; they are reported
  separately and never as wall time.
- **Waterfall (per cycle)**: floor | GPU busy − floor | host late (trace overhead removed) | submit→start |
  queued stall | unjoined | residual.
  - It is relative to the **untraced** cycle when the driver has one.
  - Trace overhead (traced − untraced cycle) is removed from host-late idle. That is an assumption, and the
    residual shows any mismatch.

## Inputs

```bash
# 1. capture, outside any seatbelt; the target is the in-process driver (it holds its own Metal lock)
python3 scripts/mst_report.py capture --attach PID --time-limit 30 --out /abs/new/capture-dir
#    or launch a fresh process, so pipeline-creation events are recorded from the start. --launch takes the
#    accelerator lock ($ENGINETAILOR_ACCELERATOR_LOCK, default /tmp/enginetailor-metal.lock) and must come last:
python3 scripts/mst_report.py capture --out /abs/new/dir --time-limit 10 --launch -- python3 driver.py ...
# 2. report (exports what it needs from --trace, or reads --xml exports; the schema is read from each file)
python3 scripts/mst_report.py report --trace /abs/capture-dir/capture.trace \
    --driver timeline.json --phase a_e1k_TRACED \
    --work-model work.json --suite-e2e e2e.json --cells e1k/o1024,e1k/o8192 --assume-cells e10k/o1024,e10k/o8192 \
    --out report.html                                  # also writes report.json
# 3. compare N arms; replicates per arm give an A/A range
python3 scripts/mst_report.py compare --spec spec.json --out compare.html
```

- **`capture`** binds a task-local template, with the shader profiler on and the current GPU registry ID.
  - It records with `xctrace`, exports `metal-gpu-intervals`, the submissions table, the shader intervals,
    `time-info` and `gpu-counter-info`, and writes `capture.json`. That file holds argv, return code, xctrace
    version, the template receipt, and the per-table rows and sha256.
  - `--dry-run` prints the plan.
  - Shader names need the pipeline-creation events, so attach **before the first kernel runs** (before model
    load or warm-up) or use `--launch`. A late attach leaves the shader table empty or unnamed
    (`shader-timeline.md`).
- **Driver JSON** (optional, enables per-cycle figures):
  - `{"phases": {NAME: {"cycle_log": [{"build_ms", "encode_ms", "wait_ms", "host_ms", ...}], "starts": [epoch_s, ...], ...}}}`.
  - `starts[i]` is `time.time()` at the start of cycle `i`, and the lists are aligned. The trace's `time-info`
    `trace-start-time` anchors the two clocks.
  - An `NAME_untraced` phase run in the same process gives the overhead. Optional fields: `commit`,
    `env_buffer`, and `roofline` (measured primitives).
  - Without `starts`, per-cycle figures are window totals divided by `cycles`, and are marked approximate.
- **Work model**:
  ```json
  {"unit": "cycle", "label": "e1k MTP verify cycle incl. draft",
   "achievable": {"bandwidth_GBps": 1080.5, "compute_TFLOPs": 110.8},
   "classes": [{"name": "experts", "bytes": 3.852e9, "match": "qmv|gather"},
               {"name": "dense_gemv", "bytes": 2.988e9, "match": "gemv"}]}
  ```
  - Each class floor is `max(bytes / bandwidth, flops / compute)`; a class may override either rate.
  - `match` (a regex on shader names) puts named shader time next to each class floor.
  - `floor_ms` overrides the sum.
- **Compare spec**:
  - `{"reference": "a", "runs": [{"name": "a", "replicates": [{trace, driver, phase}, ...]}, {"name": "b", "trace": ..., "driver": ...}], "projection": {"e2e": path, "cells": {"e1k/o1024": "a", "e10k/o1024": {"arm": "a", "assumed": true}}}}`.
  - The prototype's `traces: [...]` with one shared driver still works.
  - A delta inside the reference arm's A/A range is shown as `≤ A/A`.
  - A difference in tokens per cycle, or in trace overhead, between arms is called out.

## Validation (2026-11-25, M5 Ultra, macOS 27.2.1, xctrace 27.2)

- **Shader timeline:**
  - `shader_timeline_probe.sh` recorded 1,554 named rows (`available: true`).
  - Counter set is `(null)`. Setting `counterprofile` to 1–3 in the template still records only
    `RT Unit Active`: no bandwidth or limiter counters from the CLI.
  - The probe's shader rows cover 1,396 of 2,212 command buffers, and covered buffers are 92.9 % shader-active.
- **Inkling-2 e1k MTP verify, tip `e02a1307`** (observer capture, `mst-cycle-20261125T071707Z`):
  - occupancy 80.9 %; in-cycle 82.4 % over 135 cycles;
  - idle: 71 % host late, 9 % submit→start (293 drains, median 192 µs), 20 % stall with work committed;
  - against a 8.60 ms floor (9.29 GB at 1080.5 GB/s), GPU busy is 2.44×;
  - the waterfall per untraced 23.89 ms cycle:

    | bucket | ms per cycle |
    |---|---|
    | floor | 8.60 |
    | busy above floor | 12.36 |
    | host late | 2.03 |
    | submit→start | 0.45 |
    | queued stall | 0.45 |
    | residual | 0.00 |

- **Prototype defect found:** its parser took the process id from the row's inline text. A row whose process cell
  is a back-reference (`<process ref=…/>`) was silently dropped.
  - On the one-command-buffer capture it dropped 89 rows: occupancy 47.6 % and busy 17.6 ms per cycle, where the
    true values are 56.0 % and 20.7 ms.
  - So "production packing costs 3 ms per cycle of GPU time" was an artifact. Both packings take 20.7 ms of GPU
    per cycle; they differ only in idle.
  - The parser here resolves every id/ref by column position.

## Limits

- No bandwidth or limiter counters on this host from the CLI. Class efficiency comes from named shader time
  against the work model only.
- Host-phase occupancy attributes asynchronous GPU work to the host phase in which it ran.
- One host, one MLX/Xcode version. Re-run the probe after an OS or Xcode update.
- A traced run carries observer overhead (+2–12 % per cycle measured). Keep/reject decisions belong to untraced
  runs.

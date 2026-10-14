# Recovering shader names in Metal System Trace

Verified on Apple M4 and Apple M1 Pro, Xcode 27.0 and MLX 0.32.3. These are
collection lessons, not engine speedups or evidence that another tool version
behaves identically.

An enabled Shader Timeline and nonempty raw PC samples do not establish named
operator attribution. Preserve the pipeline creation events needed to resolve
sampled addresses. Late attachment and a circular recording window can omit
those events. A controlled small MLX probe produced zero mapped intervals with
a three-second rolling window and 1,017 named intervals when launch history was
retained. The subsequent bounded model capture produced 5,523 target shader rows.

Inspect the actual recorded configuration. A saved template can retain another
GPU registry ID: the template in this run named 4294969679 while the current M4
reported 4294968279. This mismatch was corrected, but its independent causal
effect was not isolated. Select the actual device in a task-local template and
confirm recorded metadata. Do not copy these IDs or binary archive indices to
another host or version, or change a global Xcode template.

The installed Metal System Trace template ships with `shaderprofiler=false` and
a fixed `counterdeviceinternal`. Before every capture, write a task-local copy
that sets `shaderprofiler` to true and `counterdeviceinternal` to the registry ID
of the current `AGXAccelerator` service (`ioreg -r -d 1 -c IOAccelerator`); the ID
changes across boots, so never cache it. NSKeyedArchiver plists share scalar
objects between keys: append new value objects and repoint only the edited keys
instead of mutating the shared `False`. Re-read the written plist and confirm only
those keys changed. On M4 (macOS 27.0.1, Xcode 27.0) this produced 8,018 named
target rows in a 10-second fresh-launch capture.

On an Apple M1 Pro with the same macOS and Xcode, a capture bound this way recorded
`Shader Timeline: Enabled` yet exported zero `metal-shader-profiler-intervals`,
`gpu-shader-profiler-sample` and `gpu-counter-info` rows, with the run issue
"Selected counter profile is not supported on target device". Treat named shader
time as unavailable on that host and toolchain. Use command-buffer and GPU-interval
tables for timelines, and a synchronized per-stage breakdown checked bitwise
against the full block for attribution; do not recapture hoping for shader rows.

`xctrace record --launch` may terminate the launched process at its time limit.
Confirm lifecycle with a CPU-only child first. A bounded partial model capture
is diagnostic evidence, not a complete image, correctness result or ordinary
latency. Preserve the original model settings and report partial execution.
Keep resource guards active during capture finalization and export; saving can
increase swap even after recording ends.

Resolve XML `id`/`ref` values and inspect the actual table schema. Filter the
target PID before ranking shaders; unrelated processes can have GPU activity.
Report GPU Sample Duration sums, interval unions and ordinary end-to-end time
separately. Sample-work shares do not establish ALU utilization, bandwidth
limits, critical-path fractions or attainable speedup. Names shared by several
equal-shaped projections do not identify their individual source roles.

Evidence in EngineTailor:

- `campaigns/qwen-image21-m4-12h-20261011-s01/hmz/diagnostic-plumbing-v6/`
- `campaigns/qwen-image21-m4-12h-20261011-s01/hmz/diagnostic-plumbing-v7/`
- `campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/msl-attribution-exp09-launch-v8/REPORT.md`
- The matching `SUMMARY.json`, `TARGET-SHADERS.csv` and raw table export retain
  row counts, timestamps, source binding and hashes. Raw TOCs can include process
  environments; retain a redacted version in shared archives.

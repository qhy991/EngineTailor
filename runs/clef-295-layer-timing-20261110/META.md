# run: clef-295-layer-timing-20261110
- branch:      agent/clef-295-layer-timing
- base:        2d7667fe (origin/main)
- archived-at: 2026-11-10T00:00:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-295
- host:        Apple M4, 16 GiB
- evidence:    devlocal/clef-295-layer-timing/ (results/, logs/, scripts/, reports/)
- transient:   none

Only RESULT.md and this file are committed; the raw records stay on the
archiving host (docs/ARCHIVE.md). This run changed no source.

## External resources, reused in place

- model dir: `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2`
- interpreter: `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`
  (Python 3.12.10, coremltools 9.0, numpy 2.5.4)
- Core ML program cache: `~/.cache/enginetailor/clef-ane`

## Device discipline

Dual Metal locks (`/tmp/enginetailor-metal.lock` then
`~/.cache/enginetailor/metal-measure.lock`, canonical sorted order) through
`orchestrate.lock_run` on every device run. Swapout counters read before and
after each run; free and `stored_compressed` read after each load. Column 3
recorded swapout growth 0 on all four runs. Column 1 recorded 43,348 pages,
all during the model load.

## Compile budget

Three new Core ML packages were built, for one layer, at ANE shares 7392, 8416
and 9440 (106.2, 118.8 and 131.4 MB). The shipped share and every repeat shape
came from cache. The cache already held a stale generation from a
coremltools/FORMAT key change — 6.2 GB over 66 entries — and it was **not**
deleted: it may be another lane's warm cache, and that is a question for the
implementation plan's first gate, not for a probe. Volume free space stayed
above 8 GiB throughout.

## Two defects found and corrected mid-run, recorded rather than quietly fixed

**The marginal probe's first figure of merit was wrong.** It reported
`gpu_reclaimed − ane_marginal`, which treats the two shares as serial. They are
not: `run(h)` queues the GPU share with `mx.async_eval` before blocking on the
Engine, so the layer costs `handoff + max(gpu, ane) + merge`. The wrong figure
would have reported the best share as +5.84 ms instead of −11.53 ms, and would
have reported the losing share as a loss of the wrong size. Corrected to
`delta_max` before any verdict was drawn; the reason is in `analyse.py`'s
docstring so it cannot be re-derived wrongly.

**The census first compared the extended program against the shipped one.**
Those compute different neuron partitions, so their outputs legitimately
differ and the comparison established nothing. The reference is now the
**identical `.mlpackage` reopened with `CPU_ONLY`**, which is the warm_cpu
audit the discipline asks for: `compile_program`'s cache digest excludes
`compute_units`, so the CPU arm is provably the same file rather than a rebuilt
one. The draft also never actually constructed the CPU twin.

## Probe ordering

Column 1 ran first on the shipped frontier and established that the Engine
predict is already fully hidden. Only then was any new program compiled. The
one far-out share (9440) was measured before the two intermediate ones; its
collapse is what made the intermediate points necessary, and the cliff would
have been missed by a single-point probe at either end.

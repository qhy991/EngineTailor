# run: minicpm5-285-sdown-refit

- branch:      agent/minicpm5-285-sdown-refit
- base:        6ab1a27028ab1678818807a5e407f39a4bcc0867 (origin/main, the merged #284)
- head:        6ab1a27028ab1678818807a5e407f39a4bcc0867 — no runtime source was
  modified. `enginetailor/`, `orchestrate/` and `targets/` are untouched; this
  run adds an archive only.
- archived-at: 2026-11-10T17:45:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-285
- issue:       #285 (s_down refit to unlock K=37)
- evidence:    devlocal/minicpm5-285-sdown-refit/ (untracked per AGENTS.md)

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52,
  at /Users/haiyan-mini/Agent4Kernel/models/MiniCPM5-2B/snapshots/
- Device: one Apple M4, 17179869184 B unified memory
- Interpreter (census, on device): /Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
  — Python 3.12.10, coremltools 9.0, numpy 2.5.4. This is the interpreter probe-8
  used, so the census numbers are comparable to its measurements.
- Interpreter (fit and arithmetic, CPU only): the minicpm-244 profile venv,
  Python 3.14.3, numpy 2.4.3. mlx-lm version is irrelevant here; no DSpark path
  is exercised.
- Calibration input: the shipped ANE cache's `calibration-activations.npz` at
  ~/.cache/enginetailor/minicpm5-ane/f97400052a43d642bbc6e9975e2397e3ae6a6b52/,
  2029 tokens, captured by `Wavefront._calibration` from the first corpus case
  at or above FLOOR. Reused in place; not copied.
- Program builder: `runs/minicpm5-wf-probe-8/scripts/ane_program.build_program`,
  reused in place because it already takes `(tile, s_in, s_down, w16)` where the
  shipped `wavefront.build_program` reads module-level `S_DOWN`.
- Lease: both Metal locks taken through `orchestrate.lock_run` in the canonical
  order, as probe-8's `run-attr.sh` does. The census script is not lease-owning,
  so wrapping it is correct; wrapping a lease-owning collector is not, because a
  child that reopens a flocked path gets a new open file description and blocks.

## Caches written

Refitted and control programs were compiled into
`devlocal/minicpm5-285-sdown-refit/ane-cache/` under the names `f16rs-L..` and
`f16at8-L..`. The shipped ANE cache at
`~/.cache/enginetailor/minicpm5-ane/<rev>/` was read and never written.

## Status

Steps 1 and 2 of the ticket pass: `s_down` refits to probe-8's five values with
an independent, device-free derivation that agrees with probe-8's device
measurement to 1.07e-07 across all 42 layers, and every refitted program passes
the production census on device, with the shipped fixed scale failing it for four
of the five as the control.

Step 3 fails: K=37 is bounded by unified-memory residency, which the refit does
not touch. Step 4 was therefore not run, per the ticket's own condition. No gate,
control, semantic or bench measurement was made, and no criterion was altered or
relaxed.

Two findings are recorded that do not depend on K=37: the production census
admits L01 at the shipped scale despite an error 18x the clean band, so
`OVER_BUDGET` is load-bearing; and L09 and L22 cross the fit rule's 2**14 ceiling
but measure identical at s_down 8 and 7.

One discarded artifact is recorded rather than omitted: an offline FP16
simulation of the program failed its validation against probe-8's device numbers
and was not used as evidence.

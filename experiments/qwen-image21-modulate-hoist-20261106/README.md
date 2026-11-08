# Qwen-Image 2.1 M4 — elementwise fusion: shared-modulation hoist (issue #194, round 9)

Apparatus for the round-9 candidate after the step-cache collision with
[#195](https://github.com/qhy991/EngineTailor/issues/195) (see the choice
comment on #194).  The lever is source-level elimination of **redundant
block-shared elementwise work**, not a new Metal kernel:

* Target: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`
* Workload: 512×512 and 1024×576, 40 steps, guidance 1, linear, low-ram, fresh
  process; seed 42 `composition-en` for performance, seed 43 `poster-zh` for quality
* Snapshot: `c78c0880dfa969d42a406e6abfadc2375bfa118d`
* Host: Mac mini M4 16 GB; MLX 0.32.3 / mflux 0.22.0; `PY=/tmp/qwenane313/bin/python`
* Locks: `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`

## Files

| File | Role |
| --- | --- |
| `run_perf.sh` | One trace-OFF perf arm under both locks (contention snapshot + `orchestrate.lock_run` + `measure.py --candidate`) |
| `run_structure.sh` | Same-recorder trace-ON structure arm: round-6 short-capture runner (`lock_measure.py` → `measure.py` → `xctrace --attach` → GPU/signpost exports) |
| `../../experiments/qwen-image21-timeline-m4-20261105/candidate_modulate_hoist.py` | The candidate itself: class-level monkey patch of `Qwen21Transformer._image_forward` + new `Qwen21TransformerBlock.image_forward_hoisted`. Lives beside `candidate_text_cache.py` because `measure.py` imports candidates from its own directory. |

The baseline arm (`none`) is the unmodified upstream rollback path; both arms
run the identical recorder (`install_patches()`), and the recorder additionally
wraps `image_forward_hoisted` with the same per-block `stage("block")` instrument
when the candidate is present.

## Mechanism

`_image_forward` broadcasts one `mod1`/`mod2` pair and passes the same tensors
to all 32 blocks.  Upstream each block recomputes

```text
(1 + scale1), tanh(gate1), (1 + scale2), tanh(gate2)
```

on those shared tensors — 4 × 32 = 128 identical elementwise evaluations per
denoise step, each over a `(1, 4096, 3072)` bf16 tensor (25 MB).  The candidate
computes the four terms **once** in the (already `mx.compile`d) step body and
passes them to each block, leaving 4 instead of 128 term nodes in the traced
graph.

Two outcomes are both informative:

1. MLX's whole-step compiler already CSEs the shared terms → compiled graph is
   unchanged → timing A/A → falsifier F2 fires ("subsumed by `mx.compile`").
2. It does not → 124 redundant kernels/step disappear → a measurable paired
   gain (or, if below the noise band, a priced ceiling).

Numerics are **bit-exact by construction**: same operators, same inputs, same
order; only the count of identical evaluations changes.  RGB must match the
frozen stock reference on every arm.

## Hygiene and falsifiers (pre-registered on #194 before measurement)

* F1 install/exercise: `--candidate modulate-hoist` must report
  `patched_transformers ≥ 1` and, after generate, `trace_calls ≥ 1`; `none`
  arms carry no patch.  A receipt that does not prove its own code ran is
  refused (`measure.py` raises before writing `status=complete`).
* F2 performance: 512×512 trace-OFF fresh-process paired AB/BA, **both pairs
  positive and geomean ≥ +1.0% (≈ 2 s, above the ±1% noise band)**;
  otherwise STOP with the priced mechanism ("A/A → CSE" or "gain < noise").
* F3 quality/resources: RGB bit-exact vs frozen; peak RSS / `mx.get_peak_memory()`
  / swap must not inflate; twin/contention snapshots clean.
* If F2 passes: 1024×576 paired confirmation + all four A007 quality cases
  (reviewed-tolerance-v1, since the candidate is numerically bit-exact the
  bit-exact gate applies and semantic review is a control, not a veto).

Budget: ≤ 4 trace-OFF 40-step arms (512 ABBA) + 1 structure arm at 12 steps;
STOP reserve ≤ 6 arms.  Trace-ON bundles and all raw receipts stay in the local
gitignored `runs/` archive.

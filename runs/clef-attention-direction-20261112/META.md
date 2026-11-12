# run: clef-attention-direction-20261112

- branch:      agent/attention-direction-9b0c427e8fde
- base:        ef4374e9 (origin/main, 2026-11-12 14:23 +0800)
- archived-at: 2026-11-12T08:20:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/attention-direction-9b0c427e8fde
- host:        Apple M4 (10 cores), 16 GiB unified memory, macOS 27.0.1
- issue:       qhy991/EngineTailor#318 (round 46)
- device:      NONE. No model load, no Metal lock, no measurement, no runtime diff.

Only `RESULT.md` and this file are committed from `runs/`; the CPU cost-model
artifacts live in `experiments/clef-attention-direction-20261112/`:
`cost_model.py`, `cost_model.json` (generated), `render_cost_model.py`,
`cost_model.png`.

## Why no device run

The issue's own gate and the host state at 2026-11-12T08:10Z:

```
disk free /Users/haiyan-mini   = 16,319,744 KiB (15.6 GiB)   gate: >= 20 GiB  -> FAIL
vm.swapusage used              = 2,441.81 MB / 3072 MB       gate: <= 3.5 GiB -> PASS
free pages / inactive          = 0.33 GiB / 3.33 GiB         (16 GiB host)
Metal locks                    = both held by a live sibling lane
```

The sibling lane (`clef-w1-extend` worktree, PID 71900/71899) was running
`decompose_child.py` on the 1024-2047 stratum while holding
`/tmp/enginetailor-metal.lock` and `~/.cache/enginetailor/metal-measure.lock`.
The round-46 red line says not to touch another lane's lock or process, so this
run neither queued on the lock nor waited for it. No cache was deleted to make
the 20 GiB gate; that environment change belongs to a measurement round with a
stated need.

The issue's fallback clause covers this: deliver the cost model and probe design,
do not open measurement. No before/after timeline exists because there is no
after arm; inventing one would be a fabricated receipt.

## What was read (read-only, no device)

- Round 45 receipts on branch `agent/shortctx-breakdown-ca7b6497d928`
  (PR #317): `runs/clef-short-context-breakdown-20261112/RESULT.md` and
  the probe sources. These supply the two attention anchors and the natural wall.
- `runs/clef-decompose-20261112/RESULT.md` on branch
  `agent/clef-w1-extend-bf858e3dc6c7` — independent same-hour cross-check; not
  used as evidence in the cost model.
- `runs/clef-length-domain-suite-20261111/RESULT.md` (#309): the registered
  8-case token census and the per-stratum A/A floors.
- `targets/clef-flash9b-4bit-m1pro-text-b1-4k/build_suite.py` and the evaluation
  requests: the registered length strata.
- Model config `/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2/config.json`
  (shape only, no weights loaded).
- MLX 0.32.3 `mx.fast.scaled_dot_product_attention` docstring (GQA contract).
- Runtime source `enginetailor/models/clef_flash/m4a012.py` and
  `.../mlx_vlm/models/qwen3_5/language.py` (projection/SDPA call sites).

## Host process snapshot at 08:10Z (redacted to the relevant lanes)

```
71900  clef-m4-ane-env/bin/python .../decompose_child.py --checkout .../clef-w1-extend-... \
       --only-stratum 1024-2047 --arm shipped
71899  .../python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
       --lock ~/.cache/enginetailor/metal-measure.lock ... decompose_child.py ...
50026  zsh /tmp/clef-316/chain.sh
```

Neither process was signalled, stopped or inspected beyond `ps`/`lsof`.

## Reproduce the CPU model

```bash
python3 experiments/clef-attention-direction-20261112/cost_model.py
python3 experiments/clef-attention-direction-20261112/render_cost_model.py
```

Both are CPU-only, stdlib + matplotlib, and do not import MLX or the model.

## Assumptions to re-check before trusting the receipts

- The attainable 3.609 TFLOP/s peak is a same-box, different-target measurement;
  the probe re-measures it at matched M.
- Constant occupancy (81.7% projection / 65.2% SDPA) is an assumption of the
  two-anchor model; the third T point is the probe's first job.
- The 4.04x attention growth comes from one fenced window sum per anchor, not a
  paired A/A repeat.
- Long cases are n=1 and inventory-only (#309); the model does not claim
  production-long-context representativeness.

# chunk-vs-step attribution probes (round 126, issue #557)

Three bounded probes that answer *which operator* makes a multi-token verification
chunk differ from the same tokens stepped one at a time, and *whether that operator
is exact for identical inputs*. They do not change the engine; they import the
LFM3 lane modules from the branch that carries them.

The LFM3 engine does **not** live on `main`. Check out
`origin/agent/lfm3-prompt-lookup` (tip `b5185ee3`) and point the probes at a
working snapshot, or run them from a checkout of that branch:

```bash
export ENGINETAILOR_LFM3_DIR=$HOME/lfm3-spec/weights-local/LFM3-1.7B
PYTHONPATH=<branch checkout> .venvs/lfm3/bin/python \
  experiments/chunk-step-ulp-20261119/probe_ops.py --device cpu
```

The round-126 receipts (kept in the local run archive, not in Git) were produced
with that branch's `runtime.py`
sha256 `727d06414ae596f6115f7b4f7a50d1ddb9415a7e6ab68c6e53ed0c303a64aaea`
and `lookup.py` sha256 `f8fa4c55beef6a6bdea6564ecd8f80728b1aca63ce9f3150b2e00b8379aa85aa`,
on MLX 0.31.2 (the lane venv).

## What each probe isolates

| probe | question | method |
|---|---|---|
| `probe_ops.py` | does op *X* return different bits for the chunk call and the step call **from identical inputs**? | feeds the same rows through both call shapes: every projection shape, `lm_head`, 2-D RMSNorm, SDPA (T queries + mask vs per-row key slice), `conv1d` vs the 7-tap window, `_conv_shift_add` vs the 7-tap window |
| `probe_layers.py` | *where* in the 24-layer forward does the first bit differ? | records `(x_in, normed input, operator output)` for the chunk forward and the per-token step forward, then compares row by row |
| `probe_accuracy_sdpa.py` | is either arm the correctly-rounded result, and how does SDPA behave as the KV length grows? | compares chunk/step matmul against an fp64 reference rounded to bf16; sweeps SDPA KV length 40→512 for full and sliding masks |

`--device cpu|gpu` selects the MLX device. The GPU runs were made under the two
documented Metal locks:

```bash
orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock \
  --acquire-order argument --acquire-timeout 120 -- <command>
```

`probe_ops.py` uses the first frozen real-question prompt
(`bench_lookup.IDENTITY_PROMPTS[0]`); chunk length is T=8.

Raw receipts are regenerable output, so they are **not** committed (per
`docs/ARCHIVE.md`). The copies behind the round-126 numbers live in the local run
archive at `runs/chunk-step-ulp-20261119/receipts/` and are reproduced by the
three probes above.

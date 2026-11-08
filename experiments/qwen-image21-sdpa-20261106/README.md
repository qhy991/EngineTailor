# qwen-image21-sdpa-20261106 — #192 round 8: attention / SDPA kernel probe

Op-level A/A probe for the #192 round-8 candidate **attention / SDPA kernel**.
It prices every same-math invocation variant of
`mx.fast.scaled_dot_product_attention` on the real Qwen-Image 2.1 M4
attention shapes and places the stock call against the machine's attainable
BF16 GEMM ceiling, so the route to a custom kernel can be priced *before*
writing one.

**This directory is apparatus, not the record.** The tracked conclusion lives
in `runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md`; probe receipts,
contention snapshots and logs stay here (`runs/`, gitignored).

## What is measured

Live call site: mflux `Qwen21Attention.image_attention`, once per block per
denoise step:

```python
mx.fast.scaled_dot_product_attention(
    query, key, value, scale=128**-0.5, mask=None
)
# B=1, H=32, Tq=1024 (512x512) or 2304 (1024x576),
# Tkv = Tq + 55 text tokens, D=128, BF16
```

Baseline / rollback is exact: the `stock` arm is that call verbatim. Every
other arm differs only in the lever under test.

## Variant menu (all same-math)

| arm | lever |
| --- | --- |
| `stock` | the exact mflux call; also the self-bracket control |
| `force-fused` | `force_fused=True` (dispatch safety / selection) |
| `contig-qkv` | `mx.contiguous` on all inputs (control: already contiguous) |
| `tq-half` / `tq-quarter` | split the query rows into 2 / 4 launches over the same K/V |
| `heads-8` | 4 launches of H=8 heads over the same K/V |
| `kpad-1088` | pad K/V to the next multiple of `bk=16`, mask the pad with `-inf`, padding **inside** the timed call (honest integrated price) |
| `kpad-prebuilt` | same, but K/V padded once outside timing (kernel-side upper bound) |

`text-55` also runs the causal text-attention shape (`mask="causal"`,
T=55); it is launch-bound and runs only once per request, so its numbers are
noise-dominated and non-binding.

## Floors

* **BF16 GEMM ceiling** (`gemm_ceiling`): `x @ w.T` at 4096³, 1024×4096² and
  2304×4096² — the F1b denominator (attainable line, not datasheet).
* **Same-layout read floor** (`read_floor`): a `uint4` kernel reading the
  exact Q+K+V+O element counts and writing one float. Diagnostic only; it is
  an optimistic lower bound because the real kernel also writes O.

## Protocol

* fresh process, both Metal locks held by `run_probe.sh` (`orchestrate.lock_run`);
* one deterministic input set per shape, shared by all arms;
* every arm warmed up (JIT) before any timing;
* each variant **bracketed** stock-before / variant / stock-after; ref = mean
  of the two stocks; the bracket drift is the harness noise floor;
* A/A = `mx.array_equal` + max abs diff vs `stock`, from the shared inputs;
* two independent locked runs; contention snapshots between runs.

## Usage

```bash
PY=/tmp/qwenane313/bin/python
bash run_probe.sh $PY probe-final1.json          # run 1
bash run_probe.sh $PY probe-final2.json          # run 2 (independent)
```

Results land in `runs/probe-final{1,2}.json` with a human-readable table in
`runs/probe-final{1,2}.log`.

## Apparatus failures seen

* `--candidate` cells in the tracked `measure.py` (`experiments/qwen-image21-timeline-m4-20261105/`)
  only accept `none` / `compile-whole`; the round-6 harness's `qmm-bm*`
  documentation and its runner disagree with that argparse on `main`. This
  probe is therefore a standalone script instead of a `measure.py` candidate.

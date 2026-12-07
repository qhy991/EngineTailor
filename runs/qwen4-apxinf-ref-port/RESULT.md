---
slug: qwen4-apxinf-ref-port
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: apxinf_ref_port_greedy_parity_tokens
metric_before: 0
metric_after: 1
metric_direction: higher
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_apxinf
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;shape-scoped-fast-path-ships-stock-fallback=NOT_APPLICABLE;resolve-the-call-site-before-the-kernel-whitelist=HELD;mlx-explicit-state-compile-boundaries=HELD;exact-fusion-copies-the-stock-reduction-order=NOT_APPLICABLE;mlx-foreign-provider-ordering-and-array-lifetime=HELD;metal-mpp-cooperative-operand-contract=NOT_APPLICABLE;certified-quantized-screen-for-exact-argmax=NOT_APPLICABLE;exact-row-local-producer-consumer-fusion=NOT_APPLICABLE;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD
direction_id: qwen4-apxinf-migrate
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The reference decode path is structurally complete and loads the full 60 GB checkpoint at 36.20 GiB with bit-exact routed-expert weights, but free-running greedy parity at e1k reaches only 1 of 128, so the port is unfinished; the residual divergence is a rounding seam that layer-by-layer comparison would localize, and the box entered swap before that comparison could be completed.
direction_evidence: RESULT.md,runs/qwen4-apxinf-ref-port/blockers.md,runs/qwen4-apxinf-ref-port/parity_e1k.log,runs/qwen4-apxinf-ref-port/ple_check.log
direction_reopen_trigger: Re-dispatch with (1) the machine free of the co-resident `apxinf serve --model /tmp/apxinf_qwen4_smoke` process, which pushed this box into 36 GB of swap and made the reference load fail with METAL GPU Timeout Error, and (2) a reference dump of per-layer hidden states for an 8-token prompt, which the two fixed defects were found with and which is the only remaining step needed to localize the residual 0.011 divergence in the per-layer embedding block.
summary: Reference decode path complete and loading the real checkpoint at 36.20 GiB with bit-exact expert weights, but parity is 1/128 at e1k, so the port is parked rather than claimed.
---

# Qwen4-35B-A3B-FP8 reference decode path — APXinf Metal port

## Outcome

**PARKED, not stopped.** The port is unfinished: free-running greedy parity at
e1k is **1 of 128** against the frozen capture, first mismatch at position 0.
Per TASK.md §0.3 and the owner directive, an incomplete port must be reported
`PARKED` so the direction stays dispatchable. A `TESTED_STOP` here would
terminally close `qwen4-apxinf-migrate`.

The independent gate passes on everything it can check:

```
GATE PASS: apxinf-qwen4 Stage-8 repo verified (branch=feat/metal-qwen4-native,
  commits_ahead=6, cleanliness=PASS, port_md=PRESENT, cargo_check=PASS)
CONTROL PASS: synthetic leak convicted (2 markers caught), faithful APXinf repo
  check PASS
```

`cargo check -p apxinf-model --features mlx` is green, the model-family
boundary check passes, and the family's eight device-free tests pass. The gate
verifies repository hygiene and compilation; it does **not** verify parity, so
a GATE PASS here is not a claim that the port works.

## What was built

A complete native Rust + Metal reference decode path at
`crates/apxinf-model/src/metal_qwen4/`, wired into `AutoModel` registration
(`metal_qwen4`, `metal_qwen4_exp`). It implements the embedding and 4-stream
hyper-connection residual, 30 gated-delta layers with their FP32 recurrent and
convolution state, 10 sparse full-attention layers, 256-expert top-8 routing
with a gated shared expert, the hashed per-layer embedding, and the untied
248320x2048 head. It is a reference path: correct and ordered, not fused.

Two changes were required in `apxinf-mlx` to make the port expressible at all.

**The pinned MLX SDK did not exist on this box.** `build.rs` asserted 0.32.3;
every SDK here is 0.32.4 or 0.32.5, so the crate could not be built and no
Metal family was reachable. Retargeted to 0.32.4, which is what the reference
path itself runs on.

**The bridge could not express shared-exponent weights.** `MlxDType` had no
byte-wide type, the quantization mode was a hard-coded `affine` literal in three
places, and there was no per-expert gather. Added `uint8`/`int64` to the dtype
ABI, made the layout a parameter, and added `gather_qmm` plus the scan and
elementwise primitives the surrounding code needs.

## The load-side result, which is the substantive finding

The reference does **not** dequantize the block-FP8 experts to BF16. It
requantizes them to **shared-exponent 8-bit with a 32-column group**, and that
is both why it fits in memory and what the frozen capture was generated from.

```
V = decode_e4m3(W) * repeat(repeat(S, 128, 0), 128, 1)[:rows, :cols]   # F32
packed, scales = quantize(V, group_size=32, bits=8, mode="mxfp8")
```

Verified bit-exact against the reference's own runtime arrays:

| projection | packed words | exponent scales |
| --- | --- | --- |
| gate_proj | 262144 / 262144 | 32768 / 32768 |
| up_proj | 262144 / 262144 | 32768 / 32768 |
| down_proj | 262144 / 262144 | 32768 / 32768 |

Rounding is load-bearing: requantizing from the same values first rounded to
BF16 changes 37422 of 1048576 weight bytes and 52 scale groups. And
`dequantize` of the runtime arrays differs from the checkpoint's nominal
`fp8 * scale_inv` by up to 0.02197 — so a port that "faithfully" used the
checkpoint's own block-FP8 values could never reach parity, because the
capture was made from the requantized form.

The bridge's shared-exponent `gather_qmm` is likewise bit-identical to MLX's
own on a 512-output fixture.

Measured residency, against the owner directive's ceilings:

```
weights loaded in 188.5s; mlx active 36.20 GiB peak 36.46 GiB
after a full 1024-token prefill + 128 decode steps: active 36.42 / peak 40.09 GiB
```

36.20 GiB is inside the 68 GB target and the 72 GB hard cap. Rule 1 holds by
construction — there is never a BF16 expert copy — and rule 5 holds because the
20.48 GB per-layer embedding table stays on the host and only the rows a request
addresses are read.

## Two defects found and fixed by comparing intermediates

Comparing against the reference's own intermediates, not just its final token,
found two real bugs that a final-token check alone would have hidden. This is
`cross-backend-norm-rope-cast-parity` doing exactly its job.

1. **Zero-centred norms.** The hyper-connection, attention and per-layer
   embedding norms store `w` centred on zero; the runtime applies `1 + w` in
   FP32 (confirmed directly: `_scale()` mean is 0.9396 against a stored mean of
   -0.0604). Omitting it gave **0/128**; applying it gave **3/128**.
2. **64-bit n-gram hash.** The per-layer embedding multiplies token ids by
   multipliers near 2.4e13, which do not fit in 32 bits. Narrowing truncated
   every hash and addressed the wrong table rows. Widening the hash and head
   tables to int64, and passing the real end-of-sequence id to the shift instead
   of zero, took that block's maximum absolute difference from **0.378 to
   0.011** on the same eight prompt tokens.

A residual 0.011 remains in that block and end-to-end parity is still 1/128, so
at least one further defect is unfound. The remaining candidates are rounding
seams rather than missing structure: the FP32/BF16 boundary in the gated-delta
convolution, the accumulation order inside the recurrence, or the scale multiply
in the per-layer embedding.

## Parity measurement

```
window            : e1k
prompt tokens     : 1024
ttft              : 8.27s
decode            : 12.51s  tpot 98.493 ms
parity            : 1/128
first mismatch    : Some(0)
generated         : [220, 17, 15, 17, 21, 12, 16, 16, 12, 16, 15, 1892, 220, 97852, 97622, 593]
reference         : [14569, 279, 2614, 20438, 13, 3054, 524, 884, 29611, 13, 271, 22791, 279, 2614, 20438, 13]
```

Free-running, not teacher-forced: each generated token is fed back, so a
recurrent-state divergence on the 30 gated-delta layers cannot be masked. No
teacher-forced pass is reported. e4k and e16k were not run — e1k diverges at
position 0, so the longer windows would not add information.

**The frozen baseline ruler was not recorded.** The task requires per-window
medians over at least 5 repeats; the box entered swap before that could be
taken. The single-run numbers above are not a ruler and must not be used as one
for phases 8.2-8.4.

## Resource stop

```
swap used 18203.44M at minute ~118
swap used 36156.69M at minute ~142, Pageouts 471970
```

Rule 4 makes any swap growth a hard STOP on the measurement. The cause is not
this port alone: a separate process, `apxinf serve --model /tmp/apxinf_qwen4_smoke`
(pid 72154, 99.6% CPU, started 12:06:17 — after this task began and outside this
worktree), is co-resident. It was not started here and was not touched. The
reference load also began failing reproducibly with `METAL ... GPU Timeout
Error`, consistent with an overcommitted machine rather than a defect in either
implementation.

Per the directive, the response was to stop pushing the box rather than keep
loading 60 GB checkpoints into a machine that is already paging.

## Recipe outcomes

* **cross-backend-norm-rope-cast-parity — HELD.** Comparing intermediates, not
  just the final token, found both defects above. A final-token check would have
  reported a wrong but plausible model.
* **resolve-the-call-site-before-the-kernel-whitelist — HELD.** The reference's
  experts are not BF16 and not float8 at runtime; the resolved path is a
  shared-exponent 8-bit layout. Reporting the *requested* representation (the
  checkpoint's block-FP8) would have been wrong by 0.02197 absolute.
* **mlx-explicit-state-compile-boundaries — HELD.** The 30 FP32 `[1,32,128,128]`
  recurrent states, 30 `[1,3,8192]` convolution states and the per-layer
  embedding history are owned explicitly per request and released on reset.
* **mlx-foreign-provider-ordering-and-array-lifetime — HELD.** Every array
  crossing the `apxinf-mlx` FFI boundary is an owned `Array`; the per-layer
  embedding table is host-resident bytes precisely so no 20.48 GB array is
  shared across the boundary.
* **teacher-forced-tokens-do-not-freeze-stage-conditioning — HELD.** The
  comparison is free-running.
* **shape-scoped-fast-path-ships-stock-fallback — NOT_APPLICABLE.** No fused
  path was ported, so there is no eligibility test to ship with one.
* **exact-fusion-copies-the-stock-reduction-order — NOT_APPLICABLE.** No fusion.
* **metal-mpp-cooperative-operand-contract — NOT_APPLICABLE.** No Metal 4 / MPP
  tensor path was adopted; this is stated rather than left ambiguous.
* **certified-quantized-screen-for-exact-argmax — NOT_APPLICABLE.** Out of scope
  for this lane, and deliberately not wired in: the reference path computes full
  logits so that sampling, top-k/top-p and logprobs remain available to the later
  audit.
* **exact-row-local-producer-consumer-fusion — NOT_APPLICABLE.** Nothing
  row-local was fused.

## Skills and sources consulted

`enginetailor2apxinf` (and `references/metal.md`), `enginetailor-acceptance`,
`enginetailor-measurement-design`, `enginetailor-profiling`; on the target side
`skills/model-port-workflow/SKILL.md`, `doc/model-layer-architecture.md`,
`doc/adding-a-new-model.md`, `doc/mlx-backend.md`. The Metal KernelWiki was not
queried: this task targets a cross-repo port whose open questions were
numerical, and the two defects were found by direct intermediate comparison
rather than by kernel-level profiling.

Evidence: `runs/qwen4-apxinf-ref-port/blockers.md` (full narrative),
`weight_residency.json`, `expert_spec.json`, `scale_identity3.json`,
`scale_identity4.json`, `norm_probe.json`, `parity_e1k.log`, `ple_check.log`.

TASK-DONE qwen4-apxinf-ref-port

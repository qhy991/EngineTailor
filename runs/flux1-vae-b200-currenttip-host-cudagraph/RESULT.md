---
slug: flux1-vae-b200-currenttip-host-cudagraph
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.24398422241211
metric_after: 18.66316795349121
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: per-call-orchestration-cache-fixed-contract=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: flux-vae-currenttip-host-cudagraph
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A real 221-child-kernel replay reduced launch gaps, but the final safe paired gain was 0.580816 ms / 3.02%, below both registered bars.
direction_evidence: RESULT.md,runs/flux1-vae-b200-currenttip-host-cudagraph/paired-ab.json
direction_reopen_trigger:
summary: Real whole-decode replay was correct and observable, but safe same-process e2e gains missed the fixed acceptance bar, so all rejected runtime source was removed.
---

# Result

The bounded direction is `STOP`. Inductor `mode="reduce-overhead"` did produce
one real whole-decode CUDA graph, but the fully safe implementation did not
clear `>=5%` or `>=1 ms` in the required order-balanced same-process test. The
runtime route and its tests were removed; the final `omoe/` tree equals the
dispatch base. Commit `c25b9bd3` contains only the transferable conditional
recipe and index entry.

## Provenance and bottleneck

The exact task command was
`python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate
--variant compile` in conda `sglang`, with the pinned model and temporary paths
and only `CUDA_VISIBLE_DEVICES=0`. The qualified fresh incumbent literal median
was `19.332640 ms` (span `0.539328 ms`). The archived current-tip trace measured
`19.606045 ms` wall versus `17.226106 ms` active, 221 direct launches, no graph,
and `2.379939 ms` wall-minus-active; its decomposed pre-launch interval was
`1.307--1.577 ms` and internal gaps were `0.612--0.918 ms`.

That evidence correctly named host/launch submission as the only bounded
headroom. It did not, by itself, prove that a safe replay would clear the e2e
bar.

## Configuration A: fixed-contract receipt

The trial cached immutable package/device/topology validation and retained
per-call input, overlay, runtime/source, module order/training, and every
parameter/buffer identity, version, pointer, shape, stride, dtype, device,
layout, and offset check. A generic public-attribute walk cost about
`0.98 ms/call`; flattened fail-closed records reduced the receipt to roughly
`0.32--0.59 ms/call` depending on host state. Configuration A measured
`19.477856 -> 19.423920 ms`, only `0.053936 ms / 0.28%`, so the task legally
proceeded to its single graph configuration.

## Configuration B: actual Inductor replay

Compiler logs showed one 243-node cudagraphable partition and recording of
CUDA graph id 0. The task's sole Nsight Systems capture then proved five real
`cudaGraphLaunch` calls using `graphId=5`, with 221 distinct child kernel nodes
per repeat. The accepted native mid-attention and up3 kernels remained present;
there was no legacy fallback. Each repeat also charged one direct input-copy
kernel, one 6,291,456-byte D2D caller-owned output copy, and one 18,432-byte
memset. There were no allocation/free calls in the captured interval. Graph
children ran on stream 173 and external copies on stream 7.

The last four traced repeats reduced internal gaps to `0.140--0.204 ms`; wall
was `18.317--18.502 ms`, active time `17.037--17.143 ms`, and wall-minus-active
`1.175--1.465 ms`. A clone outside the compiled body preserved ordinary output
lifetime and non-aliasing, and two arbitrary inputs verified that neither input
mutated and the first output survived a second replay. No global synchronize
was hidden in the hot path.

Incremental graph compile/capture setup was `1.133 s`. After cache cleanup the
graph increased reserved CUDA memory by `2,118,123,520 bytes` (about 1.97 GiB);
peak allocated/reserved bytes were `1,527,522,816 / 2,342,518,784`. After
engine deletion, GC, and `empty_cache`, allocated memory fell to 1 KiB while
`2,141,192,192 bytes` remained reserved, so graph-private teardown was
process-lifetime rather than engine-lifetime.

## Acceptance timing

The process-separated literal trial appeared to save `19.332640 -> 18.114368
ms` (`1.218271 ms / 6.30%`), but it is not the acceptance authority. An
independent audit found and corrected a module-order invalidation hole and a
rollback-order mismatch in the pre-audit trial. Three subsequent clean,
noise-qualified six-sample-per-arm AB/BA blocks on safe revisions measured:

| rollback ms | graph ms | saved ms | saved % | verdict |
|---:|---:|---:|---:|---|
| 20.004560 | 19.126896 | 0.877665 | 4.39% | miss |
| 19.703664 | 18.783760 | 0.919904 | 4.67% | miss |
| 19.243984 | 18.663168 | 0.580816 | 3.02% | miss |

All arm spans were below the contract's 1 ms noise ceiling. None cleared
either fixed bar, so the trial is a measured STOP and no runtime portfolio
entry remains.

## Correctness, rollback, and final source

Before removal, faithful candidate, negative control, and explicit
`ANE_FLUX_VAE_CUDAGRAPH=0` rollback gates passed in distinct processes. The
trial candidate agreement was rel-L2 `7.108198e-03`, cosine `0.999974847`, with
input and all 244 state tensors untouched; the control was convicted at rel-L2
`1.458734`, cosine `-0.068047486`.

After removal, smoke and recipe schema passed, the retained mid-attention/up3
focused suite passed `47/47`, the faithful gate passed again, the negative
control passed again, and the protected-source guard passed with warnings as
errors. The final diff contains no `omoe/`, oracle, gate, harness, runtime test,
or run-evidence path.

Live variant verdicts remain the dispatch-base declarations:

- `eager`: `VERDICT: ENABLE`, baseline/candidate seam and rollback.
- `compile`: existing `VERDICT: WIN`, accepted fixed-shape Inductor path with
  up3 and native mid-attention.
- whole-decode graph trial: `VERDICT: STOP`, removed after missing the e2e bar.

## Recipe outcomes

- `per-call-orchestration-cache-fixed-contract=HELD`: invariant validation can
  be cached safely, but the fail-closed state receipt must be profiled; a
  generic model walk was slower than the validator it replaced.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: remeasurement on the
  accepted current tip correctly reopened graph replay, while the final paired
  test—not the stale ceiling or process-separated literal—made the decision.
- `torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE`: the current
  body was already fullgraph-compiled; this task evaluated actual replay, not
  a new fusion that might reopen a previously stopped graph direction.

The transferable mechanism is recorded as the CONDITIONAL recipe
`flux-vae-host-cudagraph-sm100`: require paired recoverable headroom after
charging fail-closed state checks and caller-owned output, and prove graph/node
IDs rather than trusting a compile-mode string.

TASK-DONE flux1-vae-b200-currenttip-host-cudagraph

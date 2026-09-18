---
slug: flux1-vae-b200-web-p1-currenttip-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.27292823791504
metric_after: 19.27292823791504
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;fixed-contract-vla-megagraph-ladder=HELD;attn-backend-gputime-under-graph=HELD;walloss-b200-pointwise-portfolio=HELD
direction_id: flux-vae-web-p1-currenttip-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exactly three nonaccepted source-site closures have conservative perfect-deletion ceilings at the 0.9568256378173828 ms bar, but each lacks a selected distinct implementation and would require 5.723x to 28.432x local speedup; every other residual site is below the bar.
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-p1-currenttip-attribution/evidence/nsys/dependency-groups.json,runs/flux1-vae-b200-web-p1-currenttip-attribution/evidence/nsys/nsys-analysis.json
direction_reopen_trigger:
summary: Current-tip attribution is fully green and names only three residual ceiling-qualified sites; no candidate, source change, or default change was made.
---

# Result: STOP — current-tip attribution completed

This archive-only measurement is `STOP / TESTED_STOP / MEASURED_STOP`. The
faithful gate and sensitivity control passed, the literal five-sample primary
metric was stable, both accepted overlays executed, and the one production
timeline reached 100% source attribution. No candidate was selected or timed,
so the primary median is reported identically as before and after.

The falsifiable source-admission conclusion is the task's second allowed form:
only `up1.upsampler0`, `up2.resnet0.norm1_silu`, and `up2.upsampler0` have
conservative perfect-deletion ceilings at or above `0.9568256378173828 ms` in
the exact disjoint residual partition. A manager must not register any of them
without the missing implementation and paired timing evidence named below.
Every other nonaccepted source-site group is below the bar.

## Immutable closure and environment

- Role and ref: worker on
  `task/flux1-vae-b200-web-p1-currenttip-attribution`; `HEAD` and `.task-base`
  are both `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e`; tree
  `087154d65e2143a870edf86565d9fdc696886483`.
- Dispatch hashes: `TASK.md`
  `f64ed12d68a82f56dcaf9ce973013829157d7cdf8233a1fa3db59d98c9d029fd`;
  `.task-contract.json`
  `796561ab47c22de81431fdcb82a1da867b784edc50b5f04bf7454c207206c8b7`.
- Ecosystem closure: broad
  `c52e2a93b71821bed813fbc09d0efc6e8d17f729388153e77bf864eaef6b314b`,
  review
  `c013467c24be98e83a1287196b90eb1df76968c8f2ae701b37f08510bcb7b302`,
  intake
  `12a0b17453d589ac249dff01d0a2e46650cc94a8559f24e17d80a265e1d62f68`.
  The task selected zero ecosystem candidates. The intake admits CUTLASS or
  Triton only for a later, newly attributed bounded seam; it forbids replaying
  generic convolution or the accepted up3 family.
- `python -m orchestrate.task_contract TASK.md --repo-root .
  --check-compiled .task-contract.json` printed PASS. The protected-source
  guard with warnings as errors also passed before measurement.
- Runtime: conda `sglang`; Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0,
  Diffusers 0.39.0, Triton 3.6.0, flashinfer 0.6.12, DeepGEMM 0.1.4,
  sgl-kernel 0.4.4, SGLang 0.5.15, and FA4 present. The known cuDNN Frontend
  multiple-libcudart warning was left unchanged. The exact probe receipt is
  `runs/flux1-vae-b200-web-p1-currenttip-attribution/vendor-env.md`.
- Lease: only `CUDA_VISIBLE_DEVICES=0`, physical UUID
  `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, NVIDIA B200 `sm_100`; initial
  and periodic process checks found no foreign compute process on that UUID.
- Model: `ANE_MODEL_DIR=$HOME/models/flux1-vae`;
  resolved config size/hash `820` /
  `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5`;
  weights size/hash `167666902` /
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.
- `omoe.__file__` resolved inside this worktree. Raw selector variables were
  unset; effective `ANE_FLUX_VAE_UP3` and `ANE_FLUX_VAE_MID_ATTN` were both
  true. Every compile/profile cache was a fresh task-named root.

## Required authority results

The required commands ran in order with no source change:

| authority | result |
|---|---|
| `python -m omoe.smoke` | PASS |
| focused mid-attention/up3 tests | 47 passed in 8.26 s |
| `python -m omoe.gate_flux_vae` | GATE PASS |
| `python -m omoe.gate_flux_vae --negative-control` | CONTROL PASS |

The faithful candidate produced finite BF16 `(1,3,1024,1024)` output with
rel-L2 `7.108198e-03`, cosine `0.999974847`, independent reference rel-L2 `0`
and cosine `1`, untouched input, and all 244 state tensors untouched. The
negative control was convicted at rel-L2 `1.458739` and cosine `-0.068052769`
while retaining the same structural checks. Command transcripts are under
`evidence/commands/01-smoke.log` through `04-negative-control.log`.

## Primary metric and diagnostic screen

The literal front-matter command ran exactly once in its fresh cache:

```bash
python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile --profile
```

The only primary samples were:

```text
[19.31715202331543, 19.267295837402344, 19.27292823791504,
 19.358112335205078, 19.25814437866211] ms
```

Median was `19.27292823791504 ms`; span was `0.09996795654296875 ms`, below
the `1 ms` noise budget. The complete `RESULT_JSON`, model/output receipts, and
diagnostic kernel profile are preserved in `evidence/commands/05-literal-benchmark.log`.

The diagnostic profile reported `17.285626000000022 ms` GPU busy across 222
activities. Its non-candidate activity buckets were convolution `8.235759 ms`
(48 launches), compiled norm/glue `4.418984 ms` (104), SiLU `2.411441 ms`
(41), other `1.072600 ms` (21), native attention `0.917179 ms` (1), linear
`0.227807 ms` (6), and copy `0.001856 ms` (1). The screen
`19.27292823791504 - 17.285626000000022 = 1.987302237915018 ms` exceeded the
`0.9568256378173828 ms` trigger, so the one allowed nsys capture ran. The
profiler gap itself is not presented as production idle time.

## Fresh wrapper and accepted-path proof

The nsys driver's fresh generated runner is 521751 bytes with SHA-256
`260525ba0c4f7fac3f4d262d40d41d4e7267a2af28a8a697ba6660aa80b84d1b`.
Its executable body contains 5 accepted plain partial-Welford calls, 2 accepted
residual partial-Welford calls, 7 merge calls, 7 affine-SiLU calls, and exactly
one native `torch.ops.cudnn.sdpa.default` assignment. It has zero legacy
efficient/flash attention assignments, zero removed graph-path tokens, and
ends with `Runner(partitions=[])`.

The dynamic trace matches those counts in every repeat and names the native
`cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16...` kernel. This proves
that both accepted overlays executed, the legacy attention route did not, and
the removed whole-decode graph did not silently return. Exact source lines,
symbols, runner receipt, and hashes are in `evidence/nsys/execution-proof.md`.

## One production nsys timeline

The driver completed three warmups outside capture, then profiler start/stop
around exactly five NVTX decode ranges. Every range used CUDA start/end events,
`end.synchronize()`, and preserved output/selectors/model receipts. The only
successful capture produced exactly one report; an earlier launcher failed at
`import omoe` before CUDA initialization and generated no report. There was no
recapture. `evidence/nsys/capture-receipt.md` preserves the exact command,
metadata, zero-capture failure, export, hashes, and report count.

| repeat | CUDA event ms | NVTX wall ms | GPU interval union ms | idle ms | activities | streams | graph API/nodes | memcpy/set bytes |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 21.276768 | 21.513340 | 17.162326 | 4.351014 | 221 kernels + 1 memset | 1 | 0/0 | 0/18432 |
| 1 | 19.593697 | 19.732762 | 17.146582 | 2.586180 | 221 kernels + 1 memset | 1 | 0/0 | 0/18432 |
| 2 | 19.512480 | 19.635264 | 17.162131 | 2.473133 | 221 kernels + 1 memset | 1 | 0/0 | 0/18432 |
| 3 | 19.451263 | 19.536263 | 17.142390 | 2.393873 | 221 kernels + 1 memset | 1 | 0/0 | 0/18432 |
| 4 | 19.658432 | 19.762317 | 17.145047 | 2.617270 | 221 kernels + 1 memset | 1 | 0/0 | 0/18432 |

Repeats 1–4 give host/orchestration exposure mean `2.517614 ms`, median
`2.529656 ms`, and conservative minimum `2.393873 ms`. Repeat 0's larger start
perturbation remains in raw evidence but is excluded from that steady summary.
This is gross exposure, not recoverable headroom: the already archived exact-tip
whole-decode graph trial measured safe paired savings of only `0.580816`,
`0.877665`, and `0.919904 ms`, all below this task's `0.956826 ms` and `1 ms`
bars. No graph source remains live.

## 100% source-role and dependency-group ledger

`evidence/nsys/role-ledger.{md,json}` assigns every activity once across the
required broad roles: entry, remaining convolution, remaining norm/activation/
residual glue, upsample boundary, accepted mid Q/K/V, native SDPA, accepted mid
output, accepted up3 plain/residual/merge/affine, and memset. Broad role totals
such as 79 convolution launches (`8.603141 ms` mean), 104 glue launches
(`4.635907 ms`), or seven accepted affine launches (`1.389086 ms`) span
independent sites and are explicitly not candidate groups.

`evidence/nsys/dependency-groups.{md,json}` then partitions all 222 activities
into 67 exact, non-overlapping source-site edit closures. Every ordinal appears
once, source reachability is 100%, unattributed work is zero, and each repeat's
sum equals its GPU interval union. The JSON records launches, all five samples,
mean/min/share, perfect-deletion ceiling, conservative local speedups, exact
executing symbols, source/edit seam, rollback, gate risk, and intake status for
every group. Sixty-four nonaccepted groups are below the conservative 5% bar;
the native SDPA leaf, for example, has minimum `0.915355 ms`, and every
individual accepted up3 source site is below the bar. Accepted whole-overlay
rollups are incumbent descriptions, not residual candidates.

Only these three nonaccepted groups clear the screen:

| exact group | launches | samples ms | mean/min ms | share | local speedup for 5% / 1 ms | source and missing evidence |
|---|---:|---|---:|---:|---:|---|
| `up1.upsampler0` | 4 | 1.039066, 1.040634, 1.040058, 1.036602, 1.038489 | 1.038970 / 1.036602 | 5.391% | 12.994x / 28.321x | `decoder.up_blocks[1].upsamplers[0]`; requires a distinct semantics-preserving nearest-resize + convolution + layout implementation at no more than `0.079776 ms` for the 5% bar (or `0.036602 ms` for 1 ms), followed by isolated and paired e2e timing under the gate. A generic convolution replay does not cover this closure. |
| `up2.resnet0.norm1_silu` | 5 | 0.994105, 0.993433, 0.991929, 0.991705, 0.995130 | 0.993260 / 0.991705 | 5.154% | 28.432x / impossible | `decoder.up_blocks[2].resnets[0].norm1` + nonlinearity; requires a concrete GN32/SiLU implementation at no more than `0.034879 ms`, exact BF16/FP32-statistics parity, isolated chain timing, then paired e2e/gate evidence. Shared-name aggregation of the three separate norm2 sites is invalid. |
| `up2.upsampler0` | 4 | 1.163161, 1.161177, 1.163609, 1.161241, 1.159417 | 1.161721 / 1.159417 | 6.028% | 5.723x / 7.273x | `decoder.up_blocks[2].upsamplers[0]`; requires a distinct whole nearest-resize + convolution + layout implementation at no more than `0.202591 ms` for the 5% bar (or `0.159417 ms` for 1 ms), plus isolated and paired e2e/gate evidence. CUTLASS is already the convolution incumbent and no whole-closure candidate was selected. |

These are perfect-deletion ceilings only. They do not establish recoverable
headroom, nominate an implementation, or authorize a new task.

## Conditional NCU decision

NCU was not run, so `ncu-report-skill` was not invoked. The first prerequisite
is technically met by the three source-mapped multi-launch closures above, but
the decisive second prerequisite is not: no selected distinct candidate exists,
and no single named incumbent-kernel metric can determine the cross-launch
fusion/deletion needed for eligibility. A load-sector or DRAM-throughput metric
could describe one reduction or convolution, but it cannot prove a 28.432x
five-kernel GN closure or a 5.723x–12.994x resize/layout/convolution closure.
Profiling the accepted up3 aggregate merely to describe it is explicitly
forbidden. The missing evidence is candidate A/B timing, not an incumbent NCU
counter.

## Recipe outcomes

- `residual-add-norm-fusion=HELD`: the fresh runner executes exactly two
  accepted residual partial-Welford seams, preserving BF16-rounded residual
  materialization before FP32 statistics. It also prevented treating unrelated
  residual/norm name aggregates as one candidate.
- `fixed-contract-vla-megagraph-ladder=HELD`: the direct-launch trace exposes a
  large gross host gap, but the prior real 221-node graph's safe paired savings
  stopped at `0.919904 ms`; measured recovery, not the wall ceiling, closes the
  ladder at this bar.
- `attn-backend-gputime-under-graph=HELD`: the actual production backend was
  proved by generated and dynamic symbols, and the native SDPA leaf was judged
  by CUDA/GPU time (`0.915355 ms` conservative), not backend flags or wall time.
- `walloss-b200-pointwise-portfolio=HELD`: disjoint source-site attribution
  separates the one qualifying C512 GN chain from reused-name and seven-site
  pointwise aggregates; only a registered dependency-closed portfolio could
  combine them later.

No new transferable mechanism emerged beyond these existing recipes, so no
recipe draft or index change was made.

## Source and portfolio disposition

This task created no candidate, product source, test, recipe, index, ecosystem,
dependency, default, or shared-ledger change. It added no runtime variant, so no
new `VERDICT` docstring is applicable. There is no worker-owned code to commit;
`HEAD` remains the immutable dispatch base. Only root `RESULT.md` and compact
untracked run evidence are delivered for supervisor archival.

TASK-DONE flux1-vae-b200-web-p1-currenttip-attribution

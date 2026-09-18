---
slug: flux1-vae-b200-conv-geometry-currenttip-bakeoff
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.07868766784668
metric_after: 19.07868766784668
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;flux-vae-mid-attention-sm100=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD;growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: flux-vae-conv-geometry-currenttip-bakeoff
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: best paired-median geometry over-credit plus the full prepack/launch envelope is only 0.355123 ms, below the fresh 0.953934 ms and 1 ms bars
direction_evidence: RESULT.md,runs/flux1-vae-b200-conv-geometry-currenttip-bakeoff/evidence/candidate-projection.json,runs/flux1-vae-b200-conv-geometry-currenttip-bakeoff/evidence/attribution.md,runs/flux1-vae-b200-conv-geometry-currenttip-bakeoff/evidence/cudnn-conv-bakeoff.json,runs/flux1-vae-b200-conv-geometry-currenttip-bakeoff/evidence/nsys/flux-vae-current-tip.sqlite
direction_reopen_trigger: runtime launch metadata and exact-seam timing establish a portfolio at the then-current bar, a distinct source-visible kernel or PTX/SASS route projects that bar, or the recurrent prepack envelope itself grows to the bar
summary: four balanced cuDNN Frontend cells produced at most a 0.355123 ms optimistic combined ceiling, so convolution defaults remained unchanged
---

# Result: STOP — no current-tip convolution portfolio clears the e2e bar

The fresh current-tip convolution exposure is real, but neither the measured
frontend cells nor the legal immutable-weight preparation seam can
conservatively save the required `0.953934383392334 ms` (5%) or `1 ms`.
No convolution runtime source, flag, default, generated cache, installed
package, oracle, judge, or accepted up3/mid-attention overlay was changed.

## Acceptance and metric authority

- Literal benchmark command:
  `python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile`.
- Fresh samples were `[19.090560913085938, 19.046527862548828,
  19.033279418945312, 19.19526481628418, 19.07868766784668] ms`; median
  `19.07868766784668 ms`, span `0.1619853973388672 ms`, within the task noise
  budget.
- Five percent is `0.953934383392334 ms`; the alternate absolute bar is
  `1 ms`.
- Initial and unchanged-tip final `python -m omoe.gate_flux_vae` both printed
  `GATE PASS`: rel-L2 `7.108198e-03`, cosine `0.999974847`, with input and all
  parameter/buffer tensors untouched.
- Initial and final negative controls both printed `CONTROL PASS`: rel-L2
  `1.458734`, cosine `-0.068047486`; the same authority convicted the corrupted
  path.
- `metric_after` equals the measured incumbent because the admitted source
  delta contains no runtime code. There is no candidate e2e latency claim.

The candidate-OFF/ON e2e A/B, rollback gate, and final literal candidate
benchmark were therefore not run: the task requires a qualifying disjoint
projection before integration, and no cell qualified. The accepted up3 and
native mid-attention defaults remain the exact rollback/current path.

## Production evidence and bottleneck

The sole production nsys capture used the exact benchmark shape for five
repeats and a distinct Inductor cache:

| Quantity | Five repeats (ms) | Mean |
|---|---|---:|
| whole-repeat wall | `19.675708, 19.731841, 19.576314, 19.212899, 19.833464` | `19.606045` |
| summed kernel active | `17.196013, 17.208014, 17.204844, 17.204622, 17.317038` | `17.226106` |
| wall minus active | `2.479695, 2.523827, 2.371470, 2.008277, 2.516426` | `2.379939` |
| 35 convolution cores | `7.652033, 7.663391, 7.654718, 7.663424, 7.720194` | `7.670752` |

Each repeat has 221 kernels on stream 7, zero memcpy, one tiny memset, and no
graph-node launch or allocation/free event. Native SM100 mid-attention executes
once per repeat at mean `0.919541 ms` with no legacy FMHA. The accepted up3
path executes seven partial-Welford, seven merge-Welford, and seven
affine-SiLU kernels per repeat with no fallback.

The 35 convolution leaves form 12 disjoint geometry ceiling buckets but 17
exact output-seam classes:

`G0 N1; G1 N5/R5; G2 U1/N3/R3; G3 U1; G4 N1; G5 S1;
G6 N2/R3; G7 U1; G8 N1; G9 S1; G10 N2/R3; G11 O1`.

The full shape/stride/storage-offset/attribute/layout table, kernel resources,
dependency boundaries, and local speedup requirements are in
`evidence/attribution.md`. `evidence/site-timings.tsv` retains every source
module's five CUDA durations, trace ordinal, exact seam class, mean, and kernel
key. The mapping is jointly established by SQLite timing/order, generated
wrapper order, and the harness module inventory; the SQLite file alone does
not contain source paths.

The thirteen task-cited K3 s64 calls total `4.886953 ms`. The two repeated raw
geometry buckets selected for the bounded bakeoff are:

- G6: five `256 -> 256 @ 512x512` calls, `1.478963 ms` total; it would need a
  `64.50%` reduction / `2.817x` speedup for 5% e2e.
- G10: five `128 -> 128 @ 1024x1024` calls, `1.529581 ms` total; it would need
  a `62.37%` reduction / `2.657x` speedup for 5% e2e.

These raw buckets each mix next-normalization and residual seams. They are
valid perfect-deletion ceiling buckets, not exact candidate equivalence
classes.

## Hypothesis and bounded cuDNN Frontend trial

The falsifiable hypothesis was that a public cuDNN Frontend plan with different
engine knobs would produce a measured exact-leaf ratio large enough to cover a
qualifying repeated portfolio, after all preparation and seam costs.

The real-tensor harness loaded the pinned checkpoint, captured all 35 live
Conv2d contracts without replacing modules or parameters, and left all 244
state tensors untouched. It enumerated 44 `A` plus `FALLBACK` plans for each of
two selected geometries. The four-configuration cap was consumed by two plan
cells per geometry. The same four configurations were retimed—not expanded—so
the authority run used three warmups per arm and six CUDA-event samples per arm
in exact `AB, BA, AB, BA, AB, BA` same-process order.

| Geometry / exact tested seam | Plan | Incumbent median | Candidate median | Inc/candidate span | Result |
|---|---:|---:|---:|---:|---|
| G6 / G6-R `resnets.0.conv2` | 0 | `0.3274559975` | `0.3265280128` | `0.015360 / 0.005984` | bit-identical, workspace 0, named K3 entry |
| G6 / G6-R `resnets.0.conv2` | 1 | `0.3240959942` | `0.3237919956` | `0.031680 / 0.013280` | bit-identical, workspace 0, named K3 entry |
| G10 / G10-R `resnets.0.conv2` | 0 | `0.3344960064` | `0.3376640081` | `0.017696 / 0.019168` | bit-identical, workspace 0, named K3 entry |
| G10 / G10-R `resnets.0.conv2` | 1 | `0.3363039941` | `0.3362720013` | `0.015840 / 0.015072` | bit-identical, workspace 0, named K3 entry |

All four outputs satisfy `torch.equal` (`rel_l2=0`, `max_abs=0`), use zero
workspace and zero recurring auxiliary allocation, and report the same named
incumbent K3 dynamic-CGA kernel entry point. Candidate grid/cluster launch
metadata was **not captured**, and graph/fullgraph safety was **not tested**,
because no cell passed projection. Equal schedule is not inferred from a
dynamic-CGA name or frontend knob object.

Correctness was proven only for one residual-seam representative per geometry.
Applying each best paired-median ratio to all five same-geometry sites is thus
an intentionally optimistic geometry-only over-credit, not an admissible
repeated portfolio:

- `3.008544 -> 3.0042072245 ms`, only `0.0043367755 ms` saved.
- Perfect deletion of all recurrent pack GPU time raises that to only
  `0.1185703755 ms`.
- Adding the deliberately broader disjoint pack/adjacent-gap/launch envelope
  gives at most `0.3551225755 ms`, `1.86136%` e2e and `37.227%` of the 5% bar.
- Even selecting the most favorable individual sample extremes and adding the
  same envelope reaches only `0.5481449556 ms`, still below both bars.

This directly falsifies candidate admission without relying on plan-name or
schedule assumptions.

## Preparation, CUTLASS, NCU, and integration disposition

The generated wrapper recurrently packs 33 immutable OIHW 3x3 weights into the
cuDNN filter layout. GPU-active samples are `[0.114624, 0.114080, 0.113216,
0.114048, 0.115200] ms`, mean `0.1142336 ms`, for 92.116 MiB of weights and
193.181 MB of read+write traffic per decode. Overlapping CUDA API intervals
were not added. A legal inference-freezing seam could retain 96,590,592 bytes
of packed weights, but the most optimistic disjoint removal envelope is only
`0.3507858 ms`; the task ceiling rule therefore rejects integration. The two
extracted one-time harness weight copies totaled `0.170688 ms`; full prepack
setup was deliberately not extrapolated or counted as recurring work.

There is no standalone activation-layout copy after the fused entry reorder.
Residual, norm, upsample, attention packing, and conv-out padding helpers are
semantic/fused work and receive zero layout credit.

- cuDNN Frontend: `TESTED_STOP` after four exact representative cells.
- CUTLASS/CuTe-DSL: not timed or integrated. The focused intake and frozen
  KernelWiki exposed no convolution-specific, source-visible SM100 schedule
  with a concrete tile/cluster/tail/PTX/SASS mechanism distinct from the
  incumbent entry. A generic wrapper would violate the task's mechanism and
  configuration-cap requirements.
- NCU: not run. TASK authorizes one representative NCU launch only after a
  qualifying projection; none qualified.
- Runtime portfolio: no convolution variant or `ANE_FLUX_VAE_CONV` flag was
  created. Consequently there is no live `Op.variants` entry or `VERDICT`
  docstring to retain. A speculative framework would conflict with the task's
  explicit STOP-before-integration rule.

## Recipe findings

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: it forced a literal
  `19.078688 ms` baseline and fresh site-resolved trace instead of reusing the
  pre-attention `18.285440 ms` / old-site assumptions; all bar and class
  requirements were recomputed from this tip.
- `flux-vae-mid-attention-sm100=DID_NOT_HOLD`: its reuse-first recommendation
  correctly put public cuDNN Frontend first, but the attention result did not
  transfer to convolution—four cells reported the incumbent named K3 entry and
  no qualifying projection.
- `native-fragment-reachability-gates-fuse=HELD`: plan objects and knobs were
  treated as insufficient; actual kernel identity, real tensors, exact output,
  preparation, and production projection were required before integration.
- `growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE`: this fixed-shape
  decode has no growing-window ramp. The pack kernels recur in all five
  production repeats, so they are not allocator/JIT first-touch.

The generalizable mechanism is recorded in the new tracked ANTI recipe
`flux-vae-convolution-geometry-sm100`: frontend knobs do not by themselves
prove a distinct physical implementation or gain; paired runtime, launch
metadata, exact seam coverage, and a disjoint projection remain authoritative.

## Provenance, validation, and cost

- Dispatch base: `a5c82f1020f5b092e7b872214cbbee0594da9e96`.
- Worker source commit: `3236cd7aa0a2e74ca4a434c3cbb07f287c7ee3f2`, exactly one commit after base,
  changing only `recipes/INDEX.md` and
  `recipes/flux-vae-convolution-geometry-sm100.md`.
- `TASK.md` SHA256:
  `50f8639af6a0edb07042c50f62888a61a90c337af652d5d4817ea49ffeab7809`.
- `.task-contract.json` SHA256:
  `3b312eee333921d3607b4fc578dc81692db84fba00e97d42d411ea68a6ab0882`;
  strict v2 compiled-contract check PASS.
- Focused intake SHA256:
  `717bd191ee7ae1f48bc549c738cfd2f5af9222390de3f372e6939add7f1d785a`.
- Checkpoint config/weights SHA256:
  `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` /
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.
- Device: NVIDIA B200 sm_100, physical UUID
  `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, leased
  `CUDA_VISIBLE_DEVICES=0`; driver 610.43.02.
- Runtime: Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0,
  nvidia-cudnn-frontend 1.26.0 / backend 91900, nvidia-cutlass-dsl 4.5.2.
  `cudnn/__init__.py` SHA256 is
  `ad3a657c4af5e12a66fe713b8dfa7d79431e89bed9a573384d6dfa72858c3fb8`.
  No package or environment mutation occurred.
- Initial and final smoke PASS; final recipe schema PASS.
- Protected-source guard PASS: judges and oracle untouched.
- Focused tests: `47 passed in 7.98s` for
  `tests/test_flux_vae_mid_attn.py` and `tests/test_flux_vae_up3.py`.
- `git diff --check` PASS; tracked and index inputs clean after the source
  commit. `RESULT.md` and `runs/**` remain untracked/ignored.
- Every GPU block was bracketed with an empty physical-device process
  inventory. `evidence/gpu-process-inventory.md` records the command, UUID,
  block/time evidence, and empty pre/post result; no block was contaminated.
- Wall-clock: task start `2026-08-04T16:04:18Z`; final report began before
  `2026-08-04T17:12:06Z` (about 1h08m). Cost was one production nsys capture,
  two geometry keys, four unique frontend configurations, zero integrated
  configurations, and zero NCU launches.

Evidence SHA256:

| Artifact | SHA256 |
|---|---|
| `vendor-env.md` | `66a64845351cd0767fefd2782ec03a80f5522fb08d9e2ff962d49775f68870ee` |
| `evidence/nsys/flux-vae-current-tip.nsys-rep` | `3b4786883e89a035cc553df5b567bc5fc1b96227a3dfada4213f1acd9b74cf12` |
| `evidence/nsys/flux-vae-current-tip.sqlite` | `f60ac00666294f44392a52b8877e2753124084d9e74edb611c0d1104a6ec2cb6` |
| generated wrapper (519,834 bytes) | `8d71d9731206256280873e286224f716d81f23c16b46cc4932fa1dc0a872e1de` |
| `evidence/cudnn_conv_bakeoff.py` | `69432c4a82e66c99fb3672d61b4efc643255c409dc724cbeb3cb3207b8b04bfe` |
| `evidence/cudnn-conv-bakeoff.json` | `30ba13cdd0e26ba077f2285ccede292b9a75b70c682d6617bf67164489fadff5` |
| `evidence/candidate-projection.json` | `9e19ce5f9858beb89b030e890ad5f6247ad28ac9a3556907bfd88a393912b887` |
| `evidence/site-timings.tsv` | `a9b06bbb336940dc8b2f4aa8bafbec49a120783e9e7a5c0c541a7ddf2da80599` |
| `evidence/gpu-process-inventory.md` | `8735c3f32946e80fc8d08b3a9bac611a95fc28e7a1a047b3bf7455d5370dcd5f` |
| `evidence/attribution.md` | `e839546eb9a0e5c859655c8b5c1faf57422d2b20173c7b5e8b603b50a4c8d2ce` |

## Direction conclusion

`flux-vae-conv-geometry-currenttip-bakeoff` is `TESTED_STOP` with reason
`CEILING_BELOW_BAR`. Reopen only when runtime launch metadata and exact-seam
timing establish a portfolio at the then-current bar, a distinct
source-visible kernel/PTX/SASS route projects it, or the recurrent prepack
envelope itself grows to that bar. Workers do not self-dispatch that follow-up.

TASK-DONE flux1-vae-b200-conv-geometry-currenttip-bakeoff

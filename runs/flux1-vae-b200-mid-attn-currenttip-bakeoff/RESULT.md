---
slug: flux1-vae-b200-mid-attn-currenttip-bakeoff
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 20.967487335205078
metric_after: 18.28544044494629
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;attn-backend-gputime-under-graph=HELD;sdpa-layout-dispatch=DID_NOT_HOLD;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;header-jit-source-fusion=NOT_APPLICABLE
direction_id: flux-vae-mid-attn-currenttip-bakeoff
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The installed public cuDNN Frontend reaches a one-kernel native SM100 BF16 SDPA plan for the exact long-sequence head-width-512 contract and saves 2.682047 ms or 12.7915 percent in clean paired decoder timing while all three correctness authorities pass.
direction_evidence: RESULT.md,runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/paired-ab.json,runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/current-tip-attribution.json,runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/candidate-profile.json
direction_reopen_trigger:
summary: Default-on cuDNN Frontend mid-attention replaces the legacy FMHA leaf and reduces paired FLUX VAE decode latency from 20.967487 to 18.285440 ms with faithful, control, and rollback gates passing.
---

# Result — FLUX.1 VAE B200 mid-attention bakeoff

## Decision

**WIN.** The fixed-contract public cuDNN Frontend route is default ON behind
`ANE_FLUX_VAE_MID_ATTN=0`. In a clean same-process order-balanced paired A/B,
with the already accepted up3 overlay ON in both arms, median decode latency
moved from **20.967487 to 18.285440 ms**: **-2.682047 ms, -12.7915%**. This
clears both independent TASK bars (at least 1 ms OR at least 5%). The faithful
default-on gate, negative control, and flag-off rollback gate all passed.

No second custom configuration was needed. The admitted Triton route was not
attempted because the first supported cuDNN Frontend configuration projected
more than 1 ms and then qualified end to end.

## Immutable target and provenance

| Item | Frozen value |
|---|---|
| Role / branch | WORKER / `task/flux1-vae-b200-mid-attn-currenttip-bakeoff` |
| Dispatch base | `8accc4fe7ee00351b96ad4f98bb2886a1b670428` |
| Candidate HEAD | `1c3047b32d1e987ab4a28a309bdde3dce8aec188` |
| Contract SHA-256 | `2aa3e49a476374e8a3e65fe7ddbbeaaa3a1c459e0903a7e26768289b7b749184` |
| TASK SHA-256 | `50eed2af489df9622c2464da4c713ed1981ac68a11bb747c8504b7c3100af475` |
| GPU lease | `CUDA_VISIBLE_DEVICES=0`; NVIDIA B200 physical UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6` |
| Model root | `$HOME/models/flux1-vae` |
| Config | resolved size 820 bytes; SHA-256 `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| Weights | resolved size 167,666,902 bytes; SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Python / torch | Python 3.12.13; torch 2.11.0+cu130; torch CUDA 13.0 |
| Runtime packages | diffusers 0.39.0; Triton 3.6.0; flash-attn-4 4.0.0b15; nvidia-cudnn-frontend 1.26.0; cuDNN backend 91900 |

Installed candidate provenance was inspected without mutation:

- cuDNN Frontend public SDPA source:
  `$HOME/miniconda3/envs/sglang/lib/python3.12/site-packages/cudnn/experimental/ops/sdpa.py`,
  SHA-256 `b99ab18c422dbcfa88b07a94cfb193f177700137d4366f3893736046e129809c`.
- cuDNN Frontend distribution metadata SHA-256:
  `2dd9d7a25de295754ec154b95c2f835f87af18e6675fc36258e861eb877621b4`.
- FlashAttention-4 capability interface:
  `$HOME/miniconda3/envs/sglang/lib/python3.12/site-packages/flash_attn/cute/interface.py`,
  SHA-256 `0026aeed0bf010f5895b43f181b95fde742098279ce6ff7354c1c18344ce244f`;
  distribution metadata SHA-256
  `25cd09a8b758d59279c4e0b651fd932eea6d6e65ff86246e4c4aaca139175621`.
- The required one-time dispatch check
  `_validate_head_dims(512, 512, 10, 8)` raised the installed interface's
  `AssertionError`: the SM100 contract permits the standard 8–128 range and
  named special shapes, not `(512,512)`. FA4 was therefore not called, padded,
  split into semantic heads, patched, or reinstalled.

There was no package installation, environment mutation, generated-cache edit,
site-packages edit, stock framework edit, or source vendoring. A capability
retry selecting the already installed CUDA-13 runtime explicitly measured the
same cuDNN result, but the shipped source deliberately uses the frozen package
default and does not change loader environment. The installed frontend emits a
multiple-libcudart warning on import; it was observed, not hidden or repaired
inside this bounded worker.

### GPU isolation record

Every GPU timing/profile block was bracketed by:

```text
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader
```

The leased UUID's inventory was empty immediately before and after every valid
block. This covers the pre-edit faithful/control/literal benchmark, production
nsys capture, real-tensor PyTorch selector bakeoff, cuDNN Frontend plan bakeoff,
integrated compile/gates, paired A/B, final literal benchmark, and the one NCU
capture. No block was externally overlapped. The first explicit-runtime
capability invocation failed at Python import because its `PYTHONPATH` was
missing, before model load or GPU work; the corrected invocation is the only
measured result from that cell.

## Baseline authority before source edits

The required pre-edit checks were green:

| Check | Result |
|---|---|
| `python -m omoe.smoke` | PASS |
| faithful `python -m omoe.gate_flux_vae` | GATE PASS; rel-L2 `7.092400e-03`, cosine `0.999974966` |
| `--negative-control` | CONTROL PASS; rel-L2 `1.458731`, cosine `-0.0680379` |
| literal incumbent benchmark | samples `[20.861663818359375, 20.727903366088867, 20.757343292236328, 20.769311904907227, 20.785215377807617]`; median `20.769311904907227` ms; span `0.1337604522705078` ms |

The literal baseline is this session's immutable pre-edit comparison. The old
campaign `24.497120 -> 20.663504 ms` up3 result is provenance only and was not
reused as the baseline.

## Refreshed current-tip attribution

The bounded process-lifetime nsys capture is preserved at
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/evidence/nsys/flux-vae-current-tip.nsys-rep`
with its SQLite export beside it. An attempted NVTX-trigger capture produced no
report; the valid retry used the same workload and a process lifetime bound.

| Production quantity | Refreshed result |
|---|---:|
| mean whole-repeat wall | 21.0128074 ms |
| mean GPU active | 19.9349952 ms |
| mean idle envelope | 1.0778122 ms |
| streams | 1 |
| kernels | 1105 total |
| memcpy | 0 |
| dependency-closed mid-attention region | samples `[3.672322, 3.668867, 3.671970, 3.798816, 3.726497]` ms; mean `3.7076944`, median `3.672322` |
| selected FMHA leaf | `fmha_cutlassF_bf16_aligned_32x128_gmem_sm80`; samples `[3.564067, 3.561060, 3.563395, 3.687362, 3.617475]` ms; mean `3.5986718`, median `3.564067` |

The refreshed region is **17.6449%** of repeat wall. Saving 1 ms requires a
26.9709% reduction in the region, or a 1.3693x local speedup. Saving 5% e2e
means 1.050640 ms and requires a 28.3368% region reduction, or 1.3954x. The
direction was therefore live; the old percentage was not reused.

The existing FMHA's representative NCU evidence measured 3.564256 ms, grid
512, block 128, 0.865 waves/SM, 128 registers/thread, 52,224 bytes shared,
18.9% occupancy, 63.21% tensor-pipe activity, 0.227% DRAM activity, 99.56% L2
hit rate, and no spills. It was scheduler/shared/tensor constrained, not HBM
bound.

## Real-tensor capability and backend bakeoff

The micro-harness loads the frozen checkpoint and extracts Q/K/V after mid
resnet0, the exact GroupNorm32, and the three biased 512-wide projections. Its
observable contract is BF16 `Q/K/V/O = (1,1,16384,512)`, production strides
`(8388608,8388608,512,1)`, one semantic head, no mask, no dropout, noncausal,
FP32 softmax/statistics, and scale `1/sqrt(512) =
0.044194173824159216`. The result returns BF16 through the output projection,
dropout, residual/factor-1 seam, and mid resnet1. Model modules and parameters
were never replaced or mutated.

### Framework selector results

| Forced route / layout | Support and actual dispatch | CUDA-event result |
|---|---|---:|
| PyTorch default, production 4D | supported; legacy `fmha_cutlassF...sm80` | mean `3.5870784` ms; median `3.585536` ms |
| PyTorch efficient, production 4D | supported; same legacy FMHA family | mean `3.6050432` ms |
| PyTorch default under fullgraph | supported; same legacy FMHA family | same timing class and output |
| Packed/safe 4D layouts | supported, but same legacy binary | no qualifying improvement |
| PyTorch flash | unsupported; head width exceeds supported 256 | no candidate |
| PyTorch cuDNN selector | unsupported for this head-width contract | no candidate |
| PyTorch math / rank-3 fallback | supported math path | about `11.66` ms; about `2.533` GB non-output peak |

This proves backend execution rather than flag state: all safe framework layout
changes either kept the same legacy binary or silently selected math. No layout
cell qualified.

### Qualifying configuration 1 — public cuDNN Frontend

The already installed public
`cudnn.experimental.ops.sdpa.scaled_dot_product_attention` route accepted the
real tensors and generated exactly one native SM100 kernel:

```text
cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16_knob_7_128x128x512_4x1x1_cga1x1x1_kernel0_0
```

CUDA-event samples were
`[1.043328046798706, 1.022655963897705, 0.97462397813797,
0.9815679788589478, 0.9682559967041016]` ms: mean `0.998086394`, median
`0.981567979`. Versus PyTorch default, the output has max absolute error
`0.015625`, rel-L2 `0.001536733`, and cosine `0.999998808`; fullgraph produces
the same error class and the same generated kernel.

The measured leaf saving is `2.6005854` ms. Substituting it into the complete
region projects the region at `1.1071090` ms, also a `2.6005854` ms saving—well
above the 1 ms admission bar.

Plan and allocation evidence:

- selected plan engine 10, knob 24 = 7, UID order `[1,2,3,100,101]`;
- behavior notes `RUNTIME_COMPILATION` and
  `SUPPORTS_CUDA_GRAPH_NATIVE_API`;
- plan workspace 0 bytes and exactly one kernel;
- output allocation 16,777,216 bytes;
- non-output peak 66,048 bytes, accounted for by the 65,536-byte FP32
  statistics tensor plus allocator rounding;
- a second enumerated plan (engine 8) failed to build and was not a candidate.

The exact scripts are preserved under
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/evidence/`. Triton was not
attempted because this first legal configuration cleared the projection and
eventually both e2e bars; total candidate configuration count is one.

## Candidate implementation

The source change is deliberately narrow:

- `omoe/backends/flux_vae_mid_attn.py` implements the exact two-resnet mid block
  with only the attention leaf replaced by public cuDNN Frontend SDPA. It
  checks frozen torch/CUDA/frontend/backend versions, SM100 B200 identity,
  input shape/dtype/layout/stride/storage offset, every relevant module
  topology field, parameter dtype/device, explicit scale, mask/causal/dropout,
  and FP32-softmax semantics before compilation.
- `omoe/backends/flux_vae_up3.py` composes the mid-attention leaf with the
  accepted up3 path. Its OFF branch retains the literal sacred
  `decoder.mid_block(sample, None)` call.
- `omoe/model_flux_vae.py` reads the default-on switch only in the candidate
  path, requires up3 reachability, validates outside the fullgraph closure, and
  uses distinct `_compiled_decode_up3` and `_compiled_decode_up3_mid_attn`
  caches so same-process A/B cannot replay the wrong graph.
- `tests/test_flux_vae_mid_attn.py` freezes flag parsing, scale, exact topology,
  shape/dtype/stride/device fail-closed behavior, composition, distinct caches,
  and oracle/source boundaries.
- `recipes/flux-vae-mid-attention-sm100.md` records the transferable dispatch
  reachability mechanism and `recipes/INDEX.md` indexes it.

`ANE_FLUX_VAE_MID_ATTN` defaults to ON and accepts only strict boolean spellings.
`ANE_FLUX_VAE_MID_ATTN=0` rolls back only mid-attention; the accepted up3
overlay remains ON. Unsupported hardware, package, shape, stride, dtype,
scale/topology, or model changes fail closed rather than silently falling back.

Two integration faults were caught before acceptance and fixed:

1. The Diffusers module attribute expresses scale as `512**-0.5`, whose Python
   float differs by the last bit from `1/math.sqrt(512)`. Runtime topology now
   validates the exact attribute expression while the functional SDPA call
   preserves the required explicit `1/math.sqrt(512)` contract.
2. Dynamo rejected an internal `storage_offset()` query inside the fullgraph.
   Latent storage offset is now validated outside compilation; compiled
   activation/QKV validation contains only fullgraph-safe metadata checks.

Neither fault produced an accepted timing or changed the oracle.

## Acceptance authority

### Correctness gates

| Arm | Command / selection | Authority result |
|---|---|---|
| default ON | `python -m omoe.gate_flux_vae` | **GATE PASS**; rel-L2 `7.108198e-03 <= 8e-3`; cosine `0.999974847 >= 0.999` |
| negative control | `python -m omoe.gate_flux_vae --negative-control` | **CONTROL PASS**; rel-L2 `1.458734`; cosine `-0.068047486` |
| rollback | `ANE_FLUX_VAE_MID_ATTN=0 python -m omoe.gate_flux_vae` | **GATE PASS**; rel-L2 `7.092400e-03`; cosine `0.999974966` |

All model architecture, output-shape/dtype/finite, independent-reload,
input/state untouched, Paris probe, and batched/prefix regression checks passed.
The rollback gate kept up3 enabled.

### Same-process paired A/B

The paired harness compiled distinct OFF and ON graph objects, prebuilt both
plans, then used warmup order `OFF,ON,ON,OFF,OFF,ON` and measurement order
`OFF,ON,ON,OFF,ON,OFF,OFF,ON,OFF,ON`.

| Arm | Five CUDA-event samples (ms) | Median | Span / budget |
|---|---|---:|---:|
| up3 ON, mid-attn OFF | `[21.057119369506836, 21.225696563720703, 20.967487335205078, 20.896991729736328, 20.63324737548828]` | `20.967487335205078` | `0.592449 / 1.0` PASS |
| up3 ON, mid-attn ON | `[18.324735641479492, 18.28544044494629, 18.49519920349121, 18.108671188354492, 18.069311141967773]` | `18.28544044494629` | `0.425888 / 1.0` PASS |

The exact result is **-2.682046890258789 ms, -12.791455873472959%**. ON versus
OFF output agreement is rel-L2 `0.0037745796`, cosine `0.999992847`, max
absolute error `0.0439453125`; output is finite BF16 `[1,3,1024,1024]`.
Machine-readable evidence is in
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/paired-ab.json`.

### Literal front-matter benchmark

The exact required command

```text
python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

produced samples `[19.112415313720703, 19.307392120361328,
19.042911529541016, 19.049407958984375, 19.14143943786621]` ms, median
`19.112415313720703`, span `0.2644805908203125` ms. Against the immutable
pre-edit literal median `20.769311904907227`, this is **-1.6568965911865234 ms,
-7.977619089032236%**. It independently clears both OR bars and is consistent
with the paired result.

## Representative candidate NCU

Per `ncu-report-skill`, one—and only one—targeted candidate capture was taken
on the real Q/K/V leaf. No full decoder was profiled. The intact run, harness,
full 21.6 MB report, extracted metrics, PM-sampling timeline, and report are
staged under
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/evidence/ncu/flux-vae-mid-attn-cudnn-fe-sm100/`.
After supervisor archival this worker subtree is nested under the canonical
run's `evidence/` directory.

Headline NCU evidence:

- 0.9392 ms under profiling; grid 256, block 512, 1.72973 waves over 148 SMs;
- 128 registers/thread, 233,472 shared bytes/CTA, theoretical occupancy 25%,
  achieved 24.202%; register and shared limits each permit one CTA/SM;
- tensor pipe active 66.016% of elapsed cycles; SASS uses native Blackwell
  `UTCHMMA`/TMEM plus `MUFU.EX2`/`MUFU.RCP` for softmax;
- DRAM read/write only 0.753%/0.048% of peak and L1 hit rate 98.893%, so the
  candidate is not HBM-bandwidth bound;
- 1,023,744 local-load and 14,444 local-store instructions, with NCU attributing
  574,060 local instructions to spills; long-scoreboard accounts for 39,526 of
  53,479 PC samples (73.91%);
- exactly one kernel, zero cuDNN plan workspace, and a partial second wave.

The residual is explained by register spill/shared dependency latency,
synchronization, and tail effects—not moved work or an unexplained workspace.
NCU's improvement rules overlap and were not summed. A second source-correlated
capture was intentionally omitted because the TASK caps this direction at one
candidate NCU launch and the vendor JIT binary carries no CUDA source lineinfo;
SASS was inspected from the same full report.

## Recipe outcomes

| Declared recipe | Outcome | Concrete consequence |
|---|---|---|
| `ceiling-estimates-expire-when-the-tip-moves` | HELD | Refreshed nsys exposure at the accepted up3 tip; the region remained 3.7077 ms and eligible instead of trusting the old percentage. |
| `attn-backend-gputime-under-graph` | HELD | Required CUDA-event timing and fullgraph kernel identity; eager dispatch/plan overhead was excluded and the leaf projection was verified e2e. |
| `sdpa-layout-dispatch` | DID_NOT_HOLD | Every safe forced layout retained the same legacy binary or fell to math; crossing to the public frontend, not reshaping, exposed the native plan. |
| `attention-tile-quantization-not-bandwidth` | NOT_APPLICABLE | Its short-query-underfilled-tile precondition is inverted here (`S=16384`); neither old nor new diagnosis is the recipe's short-sequence tile waste. |
| `native-fragment-reachability-gates-fuse` | HELD | Production nsys mapped and timed the dependency-closed mid-attention region before candidate admission, proving the seam is on the decode metric. |
| `header-jit-source-fusion` | NOT_APPLICABLE | The winning boundary is an opaque installed public cuDNN Frontend custom op and vendor plan, not a repo-owned header-JIT path; no package deepening was needed. |

The run produced one transferable mechanism, drafted as
`flux-vae-mid-attention-sm100`: an installed vendor frontend can reach a native
architecture plan outside a framework selector's capability surface, but only
exact kernel identity plus graph-mode GPU time proves that reachability.

## Final verification and source boundary

- `python -m orchestrate.task_contract ... --check-compiled`: PASS (v2).
- Final `python -m omoe.smoke`: PASS, including the new recipe schema.
- Focused tests:
  `pytest -q tests/test_flux_vae_mid_attn.py tests/test_flux_vae_up3.py` ->
  **47 passed in 7.79 s**.
- `orchestrate/guard.py ... --warnings-as-errors`: **PASS — judges and oracle
  untouched**.
- `git diff --check`: PASS.
- Final committed diff is confined to the six declared worker-owned paths:
  `omoe/backends/flux_vae_mid_attn.py`, `omoe/backends/flux_vae_up3.py`,
  `omoe/model_flux_vae.py`, `tests/test_flux_vae_mid_attn.py`,
  `recipes/flux-vae-mid-attention-sm100.md`, and `recipes/INDEX.md`.
- Worker commits:
  `2124f304`, `100f8de8`, `aaed6e3f`, `1c3047b3`.
- `RESULT.md` and all `runs/**` artifacts remain untracked for supervisor
  archival.

Live variant verdicts remain explicit: `eager` is the ENABLE baseline and full
rollback; `compile` is the WIN candidate. Within `compile`, default-on
mid-attention produced the paired result above, while
`ANE_FLUX_VAE_MID_ATTN=0` is the independently gated mid-attention rollback and
does not disable up3.

Because `scripts/bench_progress.sh` writes orchestrator-owned progress output
outside this TASK's declared source boundary, it was not run from the worker.
After independent verification, the orchestrator/supervisor should run:

```text
scripts/bench_progress.sh --omoe-only --note flux1-vae-b200-mid-attn-currenttip-bakeoff
```

TASK-DONE flux1-vae-b200-mid-attn-currenttip-bakeoff

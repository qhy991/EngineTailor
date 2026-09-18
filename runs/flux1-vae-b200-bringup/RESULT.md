---
slug: flux1-vae-b200-bringup
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 80.8344955444336
metric_after: 24.293184280395508
metric_direction: lower
cell:
metric_level: L2
gate_stage1: continuous rel-L2 and cosine PASS
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;compile-fusion-of-parity-mandated-seams=HELD;sdpa-relerr-acceptance-bar-vla=HELD;graph-replayed-autocast-weight-casts=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
summary: FLUX.1 VAE decoder brought up on B200 with exact independent Diffusers agreement; fixed-shape Inductor lowers clean median-five decode latency from 80.8345 to 24.2932 ms
---

# FLUX.1 VAE decoder bring-up on B200

## Outcome

**WIN, owner-review eligible.** The new continuous-output family is complete,
the exact registered gate passes, its negative control is convicted, and the
retained fixed-shape `torch.compile` candidate reduces the final clean
CUDA-event median of five from **80.834496 ms to 24.293184 ms**: **69.9470%
lower / 3.3275x throughput-equivalent speedup**. This exceeds the stretch bar
of 5%. The untouched eager Diffusers path remains the explicit rollback.

This is a Stage-1 `protected_infrastructure` task with
`integration_policy: owner_review`. The legacy contract intentionally omits
`task_contract_version`: the compiled v0 contract cannot enforce the prose
`change_class` or `source_change_paths`. I treated the six paths in TASK.md as
binding anyway. Commit `83c5b4610d9c26e906b3c48a1d1c412a604b9376` changes
only those six paths; no vendor, checkpoint, judge outside the new family, task
sidecar, report, or run artifact is committed.

## Exact closure and target

- Environment: conda `sglang`, Python 3.12.13, Torch 2.11.0+cu130,
  CUDA runtime 13.0, Diffusers 0.39.0, Triton 3.6.0.
- Device: the dispatch-leased `CUDA_VISIBLE_DEVICES=0` only; NVIDIA B200,
  compute capability `sm_100`.
- Model directory:
  `$HOME/models/flux1-vae/vae`.
- Source: `AI-ModelScope/FLUX.1-dev`, snapshot name `master`. Because the
  mirror does not expose an immutable Hub commit here, the two semantic files
  are content-addressed and the loader rejects alternate weight/index files
  that Diffusers could prefer.
- `config.json`: 820 bytes, SHA256
  `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5`.
- `diffusion_pytorch_model.safetensors`: 167,666,902 bytes, SHA256
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.
- Loaded closure: 244 state tensors, 83,819,683 parameters, all BF16 and CUDA;
  missing, unexpected, mismatched, and loading-error lists are empty.
- Architecture verified at load and gate: latent C=16; scaling 0.3611; shift
  0.1159; decoder channels 128/256/512/512; four up blocks with three resnets
  each; three upsample stages; one mid attention block; GroupNorm(32); SiLU;
  no quant/post-quant conv. Although the config records `force_upcast=true`,
  direct BF16 `AutoencoderKL.decode` keeps the full loaded state and output in
  BF16 on this pinned path.

The fixed workload is seed-0 CPU-generated FP32 noise rounded to BF16, latent
`(1,16,128,128)`, decoded to finite raw RGB NCHW BF16
`(1,3,1024,1024)`. Input creation, loading, compilation, and output checks are
outside the CUDA-event region. The official Flux transform is
`latent / scaling_factor + shift_factor`, followed by the public
`AutoencoderKL.decode(..., return_dict=False)[0]`.

## Oracle and acceptance

The sacred `decode` path and its scaling helper are registered in the guard.
The candidate is separately dispatched; upstream Diffusers source and model
weights are unchanged. For the independent check, the gate loads a second
`AutoencoderKL` with separate parameter storage and duplicates the official
Flux scaling formula rather than calling the OMoE helper.

At committed tip `83c5b461`, the registered acceptance runner invoked the
TASK gate command `python -m omoe.gate_flux_vae` and printed `GATE PASS`:

- independent Diffusers reload vs eager oracle: rel-L2 `0.000000e+00`, cosine
  `1.000000000`, separate storage and identical checkpoint manifest;
- compile candidate vs eager oracle: rel-L2 `7.097091e-03 <= 8e-3`, cosine
  `0.999974847 >= 0.999`;
- shape, BF16 dtype, and finite checks pass for both outputs;
- the input and all 244 parameter/buffer tensors, their storage metadata, and
  their content hashes remain unchanged.

The rel-L2 result consumes 88.71% of the allowed bar, leaving `9.02909e-4`
absolute margin; this is recorded rather than described as bit-exact. The
registered sensitivity run invokes the same candidate with a one-channel
latent rotation. It produces rel-L2 `1.458634` and cosine `-0.068037406`, is
rejected by the faithful criterion, and prints `CONTROL PASS`.

Authoritative artifacts:

- `runs/flux1-vae-b200-bringup/evidence/acceptance-faithful-83c5b461.log`
- `runs/flux1-vae-b200-bringup/evidence/acceptance-control-83c5b461.log`

Earlier `gate-faithful-final.log` exercised the pre-optimization eager seam and
is not evidence for the compile winner.

## Performance authority

The exact canonical baseline command at the committed tip was
`python -m omoe.bench_flux_vae --res 1024 --repeats 5`:

| arm | CUDA-event samples (ms) | median (ms) | span / allowed noise |
|---|---|---:|---:|
| eager oracle A | 80.589951, 80.834496, 81.920479, 81.831581, 80.468445 | 80.834496 | 1.452034 / 1.616690 PASS |
| compile C, repeat 2 | 24.293184, 24.370880, 24.141727, 24.298656, 23.998816 | 24.293184 | 0.372065 / 1.000000 PASS |

The first commit-bound compile process was noisy: median `28.231873 ms`, span
`1.076832 ms > 1 ms`. It is retained as
`bench-compile-83c5b461.log`, rejected under the task noise contract, and was
repeated once. The clean repeat above is in
`bench-compile-83c5b461-r2.log`. Even the rejected noisy run clears the 5% bar.

A same-process alternating A/B schedule independently controls for drift. Its
five medians are **80.707520 ms eager vs 24.247200 ms compile**, a 69.9567%
reduction; the median of per-block compile/eager ratios is `0.300724`.
The current direct Diffusers B rerun is `80.282433 ms`; against its same-epoch
OMoE eager A (`80.522240 ms`) the wrapper overhead/difference is only 0.299%.
The older owner JSON value `78.466 ms` came from a separate preliminary state
and is not used as a denominator.

Compilation is deliberately fixed to CUDA BF16 `(1,16,128,128)` and rejects
other shapes/dtypes/devices rather than silently opening a dynamic portfolio.
The exploratory cold compile plus first measurement took 17.555 s; that
one-time cost is warmup and excluded from `vae_decode_ms`.

## ENABLE profile

The final eager CUDA-activity profile reports **80.837 ms GPU activity and 337
launches**. Buckets are:

| eager bucket | GPU ms | launches |
|---|---:|---:|
| GroupNorm | 53.833 | 90 |
| convolution/layout | 14.179 | 131 |
| residual add | 5.831 | 53 |
| attention | 3.562 | 1 |
| SiLU | 1.593 | 29 |
| upsample | 0.924 | 3 |
| copy | 0.190 | 7 |

Stage events put the largest blocks at `up_block_2=22.288 ms` and
`up_block_3=37.840 ms`; the final norm alone is 4.669 ms. The profiler-bearing
five-sample timing is diagnostic and noisy, so it is not the performance
denominator.

The uninstrumented Nsight Systems NVTX window provides the production host-gap
answer: 406.033062 ms wall across five repeats, exact interval-union GPU active
400.290317 ms, idle 5.742745 ms, and 98.585646% busy. Median per repeat is
80.922607 ms wall, 80.048470 ms active, 0.874137 ms idle, and 98.920% busy.
There is one stream, 336 kernels plus one tiny memset per repeat, and no timed
CUDA memcpy. This is GPU/kernel-bound, not host-launch-bound. The nsys kernel
shares are GroupNorm 67.025%, conv/layout 17.320%, residual add 7.050%,
attention 4.446%, SiLU 1.927%, and upsample 1.110%.

The final compile CUDA-activity ledger reports **23.594 ms GPU activity and
229 launches**: fused norm/glue 11.177 ms/138, convolution 7.420 ms/33,
attention 3.580 ms/4, SiLU-classified generated kernels 1.148 ms/43, and copies
0.002 ms/1. Profiler-derived wall-minus-busy values are not presented as a
production host gap; only the nsys interval above has that authority.

Artifacts are `profile-oracle-83c5b461.log`,
`profile-compile-83c5b461.log`, `nsys/flux-vae-eager-full.nsys-rep`, its SQLite
export, and `evidence/nsys-filtered-stats.csv`.

## Five-step optimization record

### 1. MEMORY

I consulted all five TASK recipes before optimization. They required reuse,
continuous correctness bars, traffic/launch evidence, and explicit rollback.
After the profile named GroupNorm/pointwise launch expansion as the dominant
cost, I also consulted `torch-compile-fusion-reopens-graph-replay-stop` rather
than inventing a custom kernel first.

### 2. EVIDENCE

ENABLE was completed before any optimization candidate: vendor closure,
content-pinned exact load, independent Diffusers equality, eager faithful gate,
negative-control conviction, median-five baseline, stage profile, kernel
buckets, and nsys host-gap evidence were all green. GroupNorm took about 67% of
device time, while the host gap was only about 1.1 ms/decode. This ruled out a
launch-only intervention and identified norm/pointwise traffic as the headroom.

### 3. HYPOTHESIS

Two bounded candidates were pre-stated after ENABLE:

1. blanket `channels_last` could remove the measured NCHW/NHWC conversion
   kernels around convolutions;
2. fullgraph fixed-shape Inductor could preserve upstream conv/attention while
   fusing GroupNorm, SiLU, residual, clone, and division glue.

### 4. TRY

`channels_last` remained correct (rel-L2 `1.2733e-3`, cosine `0.9999991`) and
reduced convolution/layout activity from roughly 12.397 to 7.386 ms, but it
introduced a 35.590 ms copy bucket (60 launches, 59 direct-copy kernels) and
slowed upsample to 2.577 ms. End-to-end latency regressed from 80.351486 to
113.153091 ms, **40.82% slower**.

The reused `torch.compile(fullgraph=True, dynamic=False, mode="default")`
candidate produced 186 generated kernels with zero graph breaks in the
exploratory counter. It reduced exploratory 80.564674 to 24.357569 ms and then
passed the independent gate and commit-bound measurements above.

### 5. JUDGE

- **channels_last: STOP; no source retained.** Reopen only if a candidate can
  prove layout continuity through GroupNorm/reductions and resize, eliminating
  the 59 direct-copy materializations before an end-to-end trial.
- **compile: WIN and default candidate.** It passes the configured continuous
  gate, exceeds the 5% bar by a large margin, and its measured kernel changes
  match the hypothesis. `eager` remains the required rollback.
- No further candidate was justified after a correct 69.95% win; no custom
  CUDA/PTX kernel or ncu deep dive was needed.

## Recipe outcomes

- `residual-add-norm-fusion=HELD`: the exact RMSNorm primitive is not this
  model's op, but its traffic mechanism transferred—generated kernels fuse
  residual/add and GroupNorm/SiLU glue instead of maintaining the eager
  multi-kernel chain.
- `compile-fusion-of-parity-mandated-seams=HELD`: there is no parity seam in
  this decoder, but the order-preserving fullgraph compile mechanism transferred
  and generated the accepted fused path.
- `sdpa-relerr-acceptance-bar-vla=HELD`: the continuous rel-L2/cosine discipline
  admitted bounded fusion drift while the independent negative control proved
  sensitivity. The existing upstream attention backend itself was retained.
- `graph-replayed-autocast-weight-casts=NOT_APPLICABLE`: all checkpoint state is
  already BF16 and the profile found no FP32 autocast weight-cast traffic or
  graph-replay opportunity.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: this is not a
  small-M streaming GEMM and no datasheet-bandwidth roofline claim was used.

The compile result re-verifies the existing
`torch-compile-fusion-reopens-graph-replay-stop` mechanism, so no duplicate
recipe was drafted. The channels-last rejection is a useful ANTI mechanism;
because TASK's owner-review source boundary names only the six deliverables, it
is recorded here for owner harvest rather than expanding the worker commit.

## Deliverables and final checks

- `omoe/loader_flux_vae.py`: lazy, fail-closed exact checkpoint/environment
  loader and deterministic latent generator.
- `omoe/model_flux_vae.py`: frozen eager oracle, explicit eager rollback, and
  fixed-shape compile candidate.
- `omoe/gate_flux_vae.py`: independent continuous gate plus convicted control,
  with exactly one final marker.
- `omoe/bench_flux_vae.py`: canonical median-five CUDA-event benchmark,
  per-repeat samples, noise accounting, stage events, and kernel buckets.
- `orchestrate/gate_registry.py` and `orchestrate/guard.py`: additive entries
  only.

At commit `83c5b461`: `git diff --check` and `py_compile` pass; the recorded
CPU-only `python -m omoe.smoke` ends in `SMOKE PASS`; the canonical clean eager
and compile measurements meet their noise allowance; registered faithful and
control acceptance both pass. Root `RESULT.md` and all `runs/**` evidence are
untracked by design. The final worker-handoff attempt is currently blocked by
a control-plane compatibility bug: this compiler-valid legacy-v0 contract has
`policy.change_class=null`, while `handoff.compiled_change_intent()` requires a
string before it can reach its documented legacy no-scope branch. No contract
file was altered and no validator bypass was used. The minimal owner-side fix
is to normalize null change intent only for contract versions 0/1, then rerun
the trusted validator against this otherwise-ready worktree. A ready-to-apply
patch is preserved at
`runs/flux1-vae-b200-bringup/evidence/legacy-handoff-owner-fix.patch` (SHA256
`30a5e8e6856ebba441250ce7f5034686fa9c03c0d68c3ac160eef15bfb3e86a3`). It
passes `git apply --check`, its v0/v1-accept + v2-reject regression test passes
in a temporary clone, and that patched-clone simulation reports `HANDOFF READY`
against this exact worktree. The repository's unmodified trusted validator
still reports `HANDOFF BLOCKED`, so the simulation is evidence for the owner
fix, not a claimed final handoff.

TASK-DONE flux1-vae-b200-bringup

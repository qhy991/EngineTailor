---
slug: flux1-vae-b200-large-boundary-r1-full-decoder-norm
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.6943674088
metric_after: 15.8687038422
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;compile-fusion-of-parity-mandated-seams=HELD;residual-add-norm-fusion=HELD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-elementwise-256bit-vectorization=NOT_APPLICABLE
direction_id: flux-vae-large-boundary-r1-full-decoder-norm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The faithful 16-site boundary improved paired decode latency by 4.9458 percent and 0.8257 ms but missed both frozen acceptance thresholds; its sole profile-guided geometry iteration regressed to 4.1499 percent.
direction_evidence: RESULT.md,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/baseline-bb-sessions.json,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/paired-ab-initial.json,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/paired-ab.json,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/rejected-candidate.patch,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/nsys/baseline.nsys-rep,runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/nsys/candidate.nsys-rep
direction_reopen_trigger: A genuinely new profiled mechanism must project at least 0.10 ms of additional full-decoder recovery under the same all-sample AB/BA rule; another draw or post-hoc filtering is not reopening evidence.
summary: Strict 16-site full-decoder norm execution was correct and faster but stopped below the 5 percent or 1 ms gate; rejected source is preserved only as an uncommitted run patch.
---

# Outcome

`STOP / MEASURED_STOP`. The minimal reused 8-warp implementation was faithful,
strict, and physically reached all 16 intended sites, but the formal same-process
all-sample comparison was `16.6943674088 -> 15.8687038422 ms`: `0.8256635666 ms`
or `4.945761324%`. It missed both acceptance authorities (`>=5%` or
`>=1.000 ms`). The one permitted profile-guided internal iteration regressed to
`4.149885721%`, so no further source candidate or timing redraw was attempted.

The rejected source and tests are not committed or integrated. Their exact
binary patch is preserved at
`runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/rejected-candidate.patch`.
The worktree source was restored to dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`; source-empty task receipt commit is
`45dad9ca714ce43338e37e6589dcac3e820e332a`.

# Contract and environment

- Target: FLUX.1 AutoencoderKL decoder, BF16, latent `(1,16,128,128)` to RGB
  `(1,3,1024,1024)`, one NVIDIA B200 `sm_100` on the leased physical GPU 2.
- Lease: `CUDA_VISIBLE_DEVICES=2`; no other GPU was inspected or selected.
- Model: `$HOME/models/flux1-dev-r2/vae`, weights SHA256
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`.
- Runtime: immutable `$HOME/.venvs/omoe-flux-r2-runtime`, torch
  `2.11.0+cu130`, CUDA `13.0`, Triton `3.6.0`; no package or site-package change.
- Exact metric: `vae_decode_ms`, lower is better, five-repeat benchmark.
- Fixed paired authority: 12 alternating AB/BA pairs, all samples retained,
  each complete arm span `<= max(1 ms, 2% arm median)`. No filtering is allowed
  in formal B/B or A/B.

# MEMORY — recipe decisions

- `native-fragment-reachability-gates-fuse=HELD`: flag state was not accepted
  as evidence. Runtime counts proved the 16 new sites actually executed.
- `compile-fusion-of-parity-mandated-seams=HELD`: one fixed-shape scheduling
  boundary removed the targeted upstream/Inductor norm expansion while keeping
  the required BF16 operation order.
- `residual-add-norm-fusion=HELD`: six dependency-closed residual seams were
  live and preserved the BF16-rounded shortcut, but their e2e realization was
  sublinear and insufficient for the task bar.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: this task
  made no DRAM-bandwidth or transfer-size roofline claim.
- `native-elementwise-256bit-vectorization=NOT_APPLICABLE`: the frozen command
  disabled the native affine-SiLU path; no native/SASS/NCU vector claim was made.

No new recipe was drafted: the transferable lessons were already owned by the
five consulted recipes, and this run supplies target-specific transfer evidence
rather than a new mechanism.

# EVIDENCE — pre-edit baseline, B/B, and bottleneck

The archived immutable denominator at
`main:runs/flux1-vae-b200-large-boundary-r1-p0-baseline-r3/RESULT.md` had raw
samples `[15.9884796143, 16.4850559235, 16.5183677673, 16.3691520691,
16.3254394531]`, median `16.3691520691 ms`, span `0.5298881531 ms`, and SHA256
`22c87e18c339dfd7298105bbb4b1cda918719157364ea509bf5a01e64a3f23ee`.
The fresh pre-edit exact command produced
`[16.6755847931, 16.6828804016, 16.7662391663, 16.7102718353,
16.7471351624]`, median `16.710272 ms`, span `0.090654 ms`, PASS.

All B/B data are preserved in `baseline-bb-sessions.json`:

1. First formal 12-pair all-sample session — `NOISE FAIL`, so it did not
   authorize source work. A was
   `[16.0152969360,16.4992961884,16.4544315338,16.3198394775,
   16.6606407166,16.3976001740,16.4567356110,16.6975040436,
   16.4161605835,16.4519996643,17.3912315369,16.4449272156]`
   (median `16.4532155991`, span `1.3759346008`); B was
   `[16.0336322784,16.2129287720,16.3837757111,16.5127677917,
   16.6397438049,16.5647678375,16.2888641357,16.9564476013,
   17.7463684082,16.4831352234,17.3478393555,16.7491207123]`
   (median `16.5387678146`, span `1.7127361298`). Paired B-A median was
   `+0.0247354507 ms`.
2. The later 20 raw pairs were
   `[(16.065760,16.124063),(16.010880,16.104864),
   (16.049952,16.067488),(16.278751,16.048576),
   (16.672064,16.641184),(16.728512,17.021503),
   (16.514112,16.264576),(16.207264,16.196096),
   (16.201952,16.194689),(16.120735,16.076063),
   (16.054943,16.024992),(16.044607,16.009279),
   (16.296991,16.385056),(16.552671,16.505695),
   (16.310177,16.168352),(16.793921,16.410463),
   (16.912640,16.955135),(16.548832,16.683041),
   (16.652191,16.450048),(16.466881,16.426975)]`.
   The historical `+/-0.5 ms` removal of pairs 6, 16, and 17 yielded a
   17-pair view (A/B medians `16.278751/16.194689`, spans
   `0.661184/0.673761`, paired median `-0.030880 ms`). This view is explicitly
   **diagnostic-only, post-hoc, and not acceptance authority**; all 20 raw pairs
   remain preserved.
3. The genuinely new formal 12-pair all-sample B/B passed. A was
   `[17.1168956757,16.6405448914,16.5238399506,17.3236484528,
   16.7791366577,17.1721591949,16.5650234222,16.6644153595,
   16.5131835938,16.5944328308,16.3699836731,16.7526397705]`
   (median `16.6524801254`, span `0.9536647797`); B was
   `[17.0970554352,16.5695362091,16.6664638519,16.6631679535,
   16.3051528931,16.6371841431,16.8627529144,16.7291202545,
   16.9761924744,17.1522560120,16.3400630951,16.3230075836]`
   (median `16.6648159027`, span `0.8471031189`). All samples were retained;
   paired B-A median was `-0.0248804092 ms`. This session authorized coding.

The pre-edit torch profile measured `14.688319 ms` GPU busy over 215 launches:

- convolution: `7.416091 ms / 61` launches;
- SiLU: `2.425155 ms / 37`;
- compiled fused norm glue: `1.581222 ms / 74`;
- other: `1.435805 ms / 33`;
- attention: `0.929887 ms / 1`;
- linear: `0.898239 ms / 8`.

The leading reusable custom kernels already present were
`_affine_silu_kernel` (`2.085920 ms / 13` sites),
`_plain_partial_welford_kernel` (`0.778944 ms / 10`), and
`_residual_partial_welford_kernel` (`0.539999 ms / 3`). The recoverable target
was therefore the remaining 16-site norm-glue family, not vendor convolutions.

Runtime census identified exactly:

- H128: 10 C512 sites — mid resnet0/1 norm1+norm2 (4) and up0 resnet0/1/2
  norm1+norm2 (6);
- H256: 6 C512 sites — up1 resnet0/1/2 norm1+norm2;
- operation roles: 10 plain GN+affine+SiLU and 6 dependency-closed
  BF16 residual-add+GN+affine+SiLU seams.

The admitted activations were BF16 channels-last with exact strides
`(8388608,1,65536,512)` at H128 and `(33554432,1,131072,512)` at H256.

# HYPOTHESIS

Falsifiable claim: replacing only the 16 proven mid+up0+up1 norm sites and six
closed residual seams with the accepted three-launch Triton Welford/merge/
affine-SiLU primitives, behind one strict fixed-shape scheduler, would preserve
the eager BF16 order and recover at least `5%` or `1.000 ms` e2e by deleting
the upstream small-op expansion. If the complete faithful paired comparison
missed, one Systems-identified internal geometry/resource loss could be tuned
once; otherwise the direction must STOP.

# TRY — implementation and strict tests

The archived patch contains the minimal implementation:

- strict default-OFF `ANE_FLUX_VAE_FULL_GN` selector using standard boolean
  spellings;
- four exact C512 H128/H256 plain/residual torch-library operations reusing
  `_launch_plain` and `_launch_residual`;
- fail-closed architecture, shape, stride, BF16 dtype, CUDA/B200, storage
  offset, 32-byte alignment, and dependency-selector validation;
- one scheduler for mid+up0+up1, preserving fresh BF16-rounded residual
  ownership and rejoining the accepted up2/up3/attention/ConvTranspose paths;
- no generic fallback and no change to the eager oracle, gate, benchmark,
  precision, weights, or convolution algorithm.

Focused final test result on the archived patch:
`124 passed in 11.75s`. Coverage includes selector spellings/default, meta and
FakeTensor contracts, H128/H256 CUDA correctness, fresh/non-aliasing results,
BF16 residual rounding, exact static 16-site/call census, architecture
rejection, device/dtype/shape/stride/storage/alignment rejection, and rollback.
`python -m omoe.smoke` passed before edits and after every source edit; the last
post-edit smoke printed `SMOKE PASS`.

Correctness authorities on the reused 8-warp candidate:

- faithful FULL_GN gate: `GATE PASS`, rel-L2 `7.127082e-03 <= 8e-3`, cosine
  `0.999974787`, output finite BF16, input and all 244 tensors untouched;
- convicted control: `CONTROL PASS`, rel-L2 `1.458897`, cosine `-0.068032831`;
- literal `ANE_FLUX_VAE_FULL_GN=0` rollback: `GATE PASS`, rel-L2
  `7.106547e-03`, cosine `0.999974847`, all tensors untouched.

## Variant A — reused accepted 8-warp primitives

`VERDICT: STOP (stronger measured candidate, default OFF).`

Formal alternating order was AB for odd pairs and BA for even pairs. All 12
samples per arm were retained:

- baseline:
  `[17.1699848175,16.6882877350,16.3584327698,16.8047046661,
  16.7531204224,16.4120635986,16.5536003113,16.3600311279,
  16.3255367279,16.9241600037,16.7004470825,16.7127037048]`;
- candidate:
  `[16.3220481873,16.0225276947,15.7716484070,15.6771516800,
  16.0617923737,15.8323841095,16.0308151245,15.8514881134,
  15.7149763107,15.8829755783,16.0904312134,15.8544321060]`.

Baseline median/span were `16.6943674088/0.8444480896 ms`; candidate were
`15.8687038422/0.6448965073 ms`. Noise PASS. Improvement was
`0.8256635666 ms / 4.945761324%`; paired candidate-baseline median was
`-0.6381602287 ms`, and all 12 paired deltas were negative. Candidate versus
baseline output was rel-L2 `0.0049327570`, cosine `0.9999878407`. Both formal
bars were false.

# EVIDENCE — complete Systems comparison and reachability

Nsight Systems `2025.6.3` captured five complete steady decodes per arm. Its
driver event spans (`1.9081 ms` baseline and `1.5197 ms` candidate) exceed the
formal timing contract, so its wall medians are diagnostic only; kernel counts
and durations identify mechanism, not acceptance.

Across five decodes, CUDA kernels changed from `1070 / 72.728672 ms` to
`1020 / 69.429060 ms`, or approximately `214 -> 204` kernels and
`14.545734 -> 13.885812 ms` per decode. The enclosing NVTX ranges counted
`215 -> 205` GPU operations per decode. Exact custom counts were:

- `_affine_silu_kernel`: `65 -> 145`, i.e. `13 -> 29` sites/decode (`+16`);
- `_plain_partial_welford_kernel`: `50 -> 100`, i.e. `10 -> 20` (`+10`);
- `_residual_partial_welford_kernel`: `15 -> 45`, i.e. `3 -> 9` (`+6`);
- `_merge_welford_kernel`: `65 -> 145` (`+16`).

Thus all declared 10 plain and 6 residual sites were physically reached. The
targeted compiled native-GN expansion disappeared; the four remaining
native-GN launches/decode belong to non-target decoder sites, so targeted
fallback was zero.

Candidate top kernel families over five decodes were vendor C512 convolution
`20.755679 ms / 60`, `_affine_silu_kernel` `12.227340 ms / 145`, vendor
convolution `6.426226 ms / 35`, `_plain_partial_welford_kernel`
`4.570035 ms / 100`, attention `4.568313 ms / 5`, and
`_residual_partial_welford_kernel` `3.280696 ms / 45`. The new-site custom
work was about `0.717 ms/decode`; affine-SiLU was its largest component.

## Variant B — sole targeted internal iteration

Systems nominated affine/resource geometry. A CUDA-graph affine sweep found no
material win: at H128 incumbent 4096x8 was `14.3467 us` and the best tested
shape was `14.3303 us`; at H256 incumbent was `47.3979 us` and 2048x4 was
`47.1446 us`, only `0.2533 us/site`. All affine outputs were bit-exact.

A full Welford pipeline probe then selected four partial/merge warps versus the
accepted eight: H128 plain `22.5872 -> 21.5301 us`, H128 residual
`24.5916 -> 23.6233 us`, H256 plain `73.7275 -> 68.9888 us`, H256 residual
`87.5988 -> 86.4777 us`, predicting about `31.4 us` per decoder. Rounded
residuals remained exact, while some activated outputs changed bits but stayed
inside the full gate.

`VERDICT: REJECTED.` Final 4-warp gate/control/rollback all passed, but its
formal all-sample A/B regressed:

- baseline:
  `[16.7469120026,16.3201599121,16.2124481201,16.3538246155,
  16.1791687012,16.3461761475,16.2570877075,16.3798713684,
  16.3845767975,16.4191360474,16.2109127045,16.2256317139]`;
- candidate:
  `[15.9596796036,15.7191038132,15.8864316940,15.9357442856,
  15.5893440247,15.7003202438,15.6375360489,15.6731843948,
  15.6347837448,15.5369596481,15.6015996933,15.6298236847]`.

Baseline median/span were `16.3331680298/0.5677433014 ms`; candidate were
`15.6553602219/0.4227199554 ms`. Noise PASS, all 12 paired deltas negative,
paired median `-0.6144323349 ms`, but improvement was only
`0.6778078079 ms / 4.149885721%`. It failed both bars and was removed from the
archived source portfolio before patch capture.

The literal configured five-repeat benchmark on that tuned diagnostic build
was `[15.5357122421,15.4767360687,15.6049280167,16.0290241241,
16.1785926819]`, median `15.6049280167 ms`, span `0.7018566132 ms` PASS. It is
not acceptance authority; the paired A/B above is.

# Commands

Environment prefix for every GPU command:

```bash
unset ANE_MODEL_DIR ANE_MODEL_REPO ANE_CONDA_ENV
export ANE_MODEL_DIR=$HOME/models/flux1-dev-r2/vae
export TMPDIR=/tmp/ane-flux-large-boundary
export CUDA_VISIBLE_DEVICES=2
source $HOME/.venvs/omoe-flux-r2-runtime/bin/activate
```

Representative exact commands:

```bash
python -m omoe.smoke
python -m pytest -q tests/test_flux_vae_full_norm.py tests/test_flux_vae_mid_attn.py tests/test_flux_vae_up3.py tests/test_flux_vae_up2.py tests/test_flux_vae_upsample_convtranspose.py
ANE_FLUX_VAE_FULL_GN=1 ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 python -m omoe.gate_flux_vae
ANE_FLUX_VAE_FULL_GN=1 ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 python -m omoe.gate_flux_vae --negative-control
ANE_FLUX_VAE_FULL_GN=0 ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 python -m omoe.gate_flux_vae
ANE_FLUX_VAE_FULL_GN=1 ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

NSYS used `--trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
--capture-range=cudaProfilerApi --capture-range-end=stop
--cuda-graph-trace=node` for separate baseline and candidate reports. Formal
paired A/B used `runs/flux1-vae-b200-large-boundary-r1-full-decoder-norm/paired_ab.py`.

# Artifact hashes

- `baseline-bb-sessions.json`:
  `2d09089d9d6d69cd613380a5b38f930f6005d92220112092e2a26ebcb2431523`
- `paired-ab-initial.json`:
  `24a6645501562cfa6fd0a1ff2c5059ce92e4c5816ec43cfa78f248d84ef2cf44`
- `paired-ab.json`:
  `666623cc2c1dc5a557419015fccd1adaf6851396cb331b5ebe91cbb9cc4aa50a`
- `rejected-candidate.patch`:
  `18d831c60addd5b3e3f2f1a4d4908e0c23a27cf357bd3d3336b0660773c7fd54`
- NSYS baseline/candidate reports:
  `31804a4f4b7b0c736dfbf3f86a6761992187618e0c5137641ea677f772be6ee4` /
  `08bbdf02b5e6555f1d9de22fb78e1f568685e20f7797598152d2da7247047b94`
- NSYS baseline/candidate SQLite exports:
  `7d08b694236cd2cfed1d8d242ea34516bbbdb0785bd2eb9b8aad673e9b38b635` /
  `e78239c1ea0a205b2570fd38becf41610836a7e3f1c0dcb58a0e2a4efcaad470`
- NSYS baseline/candidate driver receipts:
  `eaefbdbd47fec6f88f92033a337786667e56cbf139a2b9c29ef554b80d366022` /
  `32015d7345eb1b4072de95e72d4e505386eb9f18c7c9fb9bbde687d80e354dec`

# JUDGE

STOP. Correctness, strictness, reachability, and rollback all passed, but the
only acceptance authority did not. The 4-warp iteration was rejected and the
stronger 8-warp implementation also remains below bar. Evidence that would
reopen this direction is a genuinely new profile-backed mechanism worth at
least `0.10 ms` under the same fixed workload and unfiltered AB/BA rule. A new
draw, the post-hoc filtered view, or op-only timing would not reopen it.

TASK-DONE flux1-vae-b200-large-boundary-r1-full-decoder-norm

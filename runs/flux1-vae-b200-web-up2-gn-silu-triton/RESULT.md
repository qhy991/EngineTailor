---
slug: flux1-vae-b200-web-up2-gn-silu-triton
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 18.329392433166504
metric_after: 16.885568618774414
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-b200-pointwise-portfolio=HELD;residual-add-norm-fusion=HELD
direction_id: flux-vae-web-up2-gn-silu-triton
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The exact six-site H512 Triton family measured 1.304400 ms locally and saved 1.443824 ms or 7.8771 percent paired end to end with GATE PASS.
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up2-gn-silu-triton/projection.json,runs/flux1-vae-b200-web-up2-gn-silu-triton/paired-ab.json
direction_reopen_trigger:
summary: The qualified six-site up2 GN32 and SiLU path is default on with a measured 7.8771 percent decode-latency win and explicit rollback.
---

# Result: WIN

The exact six-site FLUX VAE up2 GN32/SiLU portfolio is qualified and default
ON. Same-process paired decode improved from `18.329392433166504 ms` to
`16.885568618774414 ms`: `1.4438238143920898 ms` saved, or
`7.877095870234807%`. This clears both authorized alternatives (`>=5%` and
`>=1 ms`) with the full acceptance gate green. `ANE_FLUX_VAE_UP2_GN=0`
retains the accepted rollback.

## Decision protocol

### 1. Memory

I first consulted `walloss-b200-pointwise-portfolio` and
`residual-add-norm-fusion`. The first required one dependency-closed six-site
portfolio instead of cherry-picking a singleton. The second required exact
BF16 residual rounding at the only legal fusion seam and treated local kernel
timing as a filter rather than acceptance. Both recommendations applied and
are classified `HELD`; no new recipe was drafted because this run transfers
their existing mechanisms rather than establishing a new one.

### 2. Evidence

The immutable Phase-1 ledger assigned at least `2.817902 ms` to these six
disjoint sites at the dispatch tip. The loaded checkpoint then confirmed the
fixed contracts: one BF16 channels-last C512 tensor, five C256 signatures
(four plain and one residual-inclusive), H=W=512, GN32, epsilon `1e-6`, BF16
affines, SiLU, zero dropout, unit output scales, and only resnet0 carrying a
shortcut. The exact receipts are in `real-contract.json` and
`final-validation.md`.

### 3. Hypothesis

Reusing the accepted up3 FP32-Welford/merge/exact-affine Triton kernels with
H512 launch geometry would reduce the complete portfolio below
`1.861076362182617 ms` while preserving the rounded residual dependency at
resnet1 norm1. The falsifier was any contract/correctness/dispatch failure or
a family median above that ceiling.

### 4. Try

One candidate configuration was attempted: 128 pixels per reduction tile,
32 channels per tile, 4096 elements per affine/SiLU program, and eight warps
for all three stages. It adds strict C256/C512 H512 public operators, expands
only `decoder.up_blocks[2]`, and gives candidate and rollback distinct compile
cache entries. Exactly one of the six sites fuses its incoming BF16 residual;
the later two output residuals and unchanged upsampler remain explicit.

No launch refinement was attempted. The first correct projection cleared the
ceiling by `0.556676365186691 ms`; consequently TASK's conditional NCU
permission did not apply. The PTX/SASS/resource audit is recorded in
`static-compiler-audit.md`.

### 5. Judge

The complete local family measured `2.6794079691171646 ->
1.304399996995926 ms`, a `1.3750079721212387 ms` saving and `2.054130615829443x`
speedup. It issued exactly 18 named launches: five plain partial reductions,
one residual partial reduction, six merges, and six affine/SiLU kernels, with
no incumbent GroupNorm fallback.

| site | incumbent median (ms) | candidate median (ms) |
|---|---:|---:|
| resnet0 norm1 | 0.9599039853 | 0.3343520015 |
| resnet0 norm2 | 0.3348159939 | 0.1822079942 |
| resnet1 norm1 + residual | 0.3848479986 | 0.2482720017 |
| resnet1 norm2 | 0.3339519948 | 0.1765439957 |
| resnet2 norm1 | 0.3329440057 | 0.1832320020 |
| resnet2 norm2 | 0.3329439908 | 0.1797920018 |

All signatures passed finite/BF16/exact-stride/fresh-output checks, input and
affine immutability, and candidate/reference comparison. Worst observed
candidate/reference rel-L2 was `5.321222488419153e-05`, worst max-abs was
`0.015625`, and the residual output was exactly equal to the required
BF16-rounded sum.

The paired A/B used six alternating samples per prebuilt arm. Candidate samples
were `16.9316482544, 16.8819522858, 16.8920955658, 16.8891849518,
16.6258888245, 16.8561916351 ms`; rollback samples were `18.5592002869,
18.2248001099, 18.3927040100, 18.3927688599, 18.1230087280,
18.2660808563 ms`. Spans were `0.3057594299` and `0.4361915588 ms`, both
inside the noise contract. The two compiled objects were distinct. Full-path
execution contained the expected 39 accepted overlay launches (18 up2 plus 21
up3) and exactly one native cuDNN SDPA launch.

The literal default benchmark was also consistent: `19.197664260864258 ->
17.806751251220703 ms`, saving `1.3909130096435547 ms` (`7.245219995221112%`),
with its candidate median within `0.9211826324462891 ms` of paired timing.

## Acceptance and shipped surface

- Baseline rollback gate and negative control: PASS / CONTROL PASS.
- Candidate gate and negative control: PASS / CONTROL PASS.
- Final default gate and explicit rollback gate: PASS / PASS.
- Final smoke: PASS; exact structural suite: 72 passed.
- Protected functions and all judges/oracles: unchanged; independent code
  audit found no blocker.
- Regressions: none observed. Up3 defaults/math and native attention remain
  unchanged and executed in the candidate trace.

The shipped files are `omoe/backends/flux_vae_up2.py`, the internal geometry
parameterization in `omoe/backends/flux_vae_up3.py`, the selector/cache seam in
`omoe/model_flux_vae.py`, and the two declared structural test files. The live
variant's VERDICT is WIN/default-ON, documented in the up2 module, with
`ANE_FLUX_VAE_UP2_GN=0` as rollback. This bounded task found no manager-owned
future direction that has enough measured evidence to report.

## Environment and cost

Python `3.12.13`, torch `2.11.0+cu130`, CUDA `13.0`, Triton `3.6.0`, diffusers
`0.39.0`, and NVIDIA B200 UUID
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`; the full package/path manifest is
in `vendor-env.md`. No package, vendor tree, site-package, oracle, judge, or
generated cache was modified.

Cost through report finalization was exactly `2026-08-04T23:16:18Z` to
`2026-08-04T23:53:21Z` (`37m03s`): one implementation configuration, zero
refinements, zero NCU launches, and seven gate/control invocations. Raw evidence
and reproducible drivers remain untracked under
`runs/flux1-vae-b200-web-up2-gn-silu-triton/` for supervisor archival.

TASK-DONE flux1-vae-b200-web-up2-gn-silu-triton

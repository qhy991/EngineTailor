---
slug: walloss05-b200-m32-gemm-epilogue-p4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 52.09540785290301
metric_after: 51.871188916265965
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-ptx-sass-operator-optimization
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD;header-jit-source-fusion=DID_NOT_HOLD;gemm-swiglu-epilogue-fusion=NOT_APPLICABLE;epilogue-transcendental-lowering=NOT_APPLICABLE
direction_id: p4-m32-bf16-gemm-epilogue
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The best correct source-controlled Triton exact-M32 portfolio was only 0.5008x-0.7503x the nvjet incumbent and projected 12.490545 ms exact-role busy versus 7.328009 ms current busy, a 5.162536 ms regression rather than the required 2.604770 ms saving.
direction_evidence: RESULT.md,runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/profile-m32-current-tip.json,runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/bench-triton-portfolio.json,runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/paired-m32-noop-ab.json,runs/walloss05-b200-m32-gemm-epilogue-p4/bench-m32-candidate.json
direction_reopen_trigger: Reopen only when a tracked SM100 BF16 source path emits TCGen and TMA for these exact shapes and its real-weight graph-captured weighted projection saves at least the then-current five-percent e2e bar.
summary: A correct exact-shape Triton portfolio regressed every role and the weighted bucket, so P4 stopped before model integration and retained the measured variant default-OFF.
---

# P4 exact M=32 BF16 GEMM and epilogue portfolio

## Outcome

**STOP before model integration.** The source-controlled Triton portfolio was
correct for its retained configurations and graph-capturable, but every role
lost to the installed nvjet incumbent. Applied to exact current call counts,
the candidate projects a `5.162536 ms` regression, not the required
`2.604770 ms` saving.

`ANE_WALLOSS_M32_GEMM=1` therefore remains deliberately unwired at the model
boundary. It is not a strategic ENABLE. The accepted native-GQA,
layout-glue, pointwise-portfolio graph path and its `=0` rollback are unchanged.

Worker-owned source is commit `378113f6`; `RESULT.md`, `runs/**`, and
`profile/**` remain untracked as required.

## Decision record

### 1. Memory

- `TASK.md` SHA-256:
  `e67e3728a02af805830b243ecc7f5a59761a9f17e362678555b04ff2bc741fdd`.
- `.task-contract.json` SHA-256:
  `4762695c74159951609377ba670515275f92a1a81067f4a5fbbc7ccccb690f9f`.
- Dispatch base: `56c5198401fb9b49ffdcdcbc44ea019a865e63c2`.
- Checkpoint: `x-square-robot/wall-oss-0.5` revision
  `b7dc23a82dbf70a65859c9fdd596703234597028`.
- Wall-X root:
  `$HOME/walloss/wall-x-prepared-padding-r11` at
  `334c872832e3a10332054b6044b8a7127194f68e`.
- Runtime:
  `$HOME/walloss/conda-envs/wallx/bin/python`,
  Python `3.10.20`, Torch `2.10.0+cu128`, CUDA runtime `12.8`,
  Triton `3.6.0`.
- GPU lease: `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200 `sm_100`, `148` SMs,
  `191490555904` bytes.
- TF32 was disabled for matmul and cuDNN in every qualifying model run.
- No package was installed or upgraded. `deep_gemm`, `flashinfer`,
  `sgl_kernel`, `cutlass`, and `tvm_ffi` were not importable.

I read the campaign objective/plan, P1/P3-r2/P4 manager syntheses, D5 archive,
EXPERIENCE, the exact four declared recipes, and the CUDA/NCU/KernelWiki
instructions before selecting the candidate. KernelWiki's epilogue-fusion and
gated-dual-GEMM pages were used only as source-design priors: the former
describes TMEM-to-register epilogues and MMA/epilogue overlap, while the latter
reports an NVFP4 M=1024 result that is not performance evidence for BF16 M=32.

### 2. Evidence

#### Accepted-tip qualification

With `ANE_WALLOSS_M32_GEMM=0`:

- Smoke: PASS.
- Faithful gate: PASS, rel-L2 `2.235043e-03`, cosine `0.999997497`,
  max abs `5.852163e-03`; oracle self-consistency was exact.
- Negative control: PASS; the skipped-update fault was rejected at rel-L2
  `2.172822e-01`, cosine `0.978198886`, max abs `0.376439`.
- Fresh five-sample baseline:
  `[51.241315, 52.095408, 52.148048, 51.660640, 52.289562] ms`;
  median `52.095408 ms`, range `51.241315-52.289562 ms`.
- Authoritative five-percent bar: `2.604770 ms`.

Evidence:

- `runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/gate-baseline-m320.log`
- `runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/control-baseline-m320.log`
- `runs/walloss05-b200-m32-gemm-epilogue-p4/bench-m32-baseline.json`

#### Fresh current-tip action-graph census

The separately refreshed profile measured `52.463017 ms` median wall,
`43.470660 ms` total kernel busy, and `43.338980 ms` across `10,448` action
graph children. Exact identity, graph membership, shapes, strides, and call
counts yielded:

| role | exact shape | calls | incumbent | busy ms |
|---|---|---:|---|---:|
| qkv | `(32x1024)x(1024x2560)` | 360 | `nvjet_tst_64x16_64x16_2x2_2cta_v_bz_bias_TNT` | `1.544311` |
| output/down | `(32x2048)x(2048x1024)` | 720 | `nvjet_tst_8x64_64x16_4x1_v_bz_TNN` | `4.099548` |
| gate-up | `(32x1024)x(1024x4096)` | 360 | `nvjet_tst_64x16_64x16_2x2_2cta_v_bz_bias_TNT` | `1.684150` |
| combined | only the three task roles | 1,440 | — | `7.328009` |

The profile-local five-percent threshold was `2.623151 ms`; the bucket would
need `1.5575x` weighted speedup to clear it. The lower exact-benchmark bar
`2.604770 ms` is used for the terminal decision.

Evidence:
`runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/profile-m32-current-tip.json`.

#### Real tensors, weights, and replay control

The official action trajectory captured all `36` source modules per role:
`36` qkv, `36` output, `36` gate-up, and `36` down sources. Observed repeated
invocations were exactly `360/720/360`. Activations and weights were contiguous
with the declared shapes/strides. Every source's graph output matched eager
exactly (`max_abs=0`, rel-L2 `0`). The empty CUDA-graph replay control median
was `0.011424 ms`; raw per-source event samples were retained and were not used
as the graph-child busy authority.

Evidence:
`runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/microbench-m32-incumbents.json`.

#### Incumbent NCU and SASS diagnosis

One full NCU report was collected per distinct role shape from saved real
tensors. There were no local loads/stores or spills.

| role | grid | waves/SM | regs/thread | shared/CTA | NCU duration | achieved occupancy | tensor active/elapsed | DRAM peak | dominant sampled stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qkv | 80 | `0.5405` | 168 | `165.5 KiB` | `7.584 us` | `9.381%` | `0.955%` | `9.206%` | long scoreboard `77/140` |
| output/down | 128 | `0.8649` | 168 | `157.2 KiB` | `8.832 us` | `10.07%` | `2.488%` | `6.457%` | long scoreboard `162/279` |
| gate-up | 128 | `0.8649` | 168 | `165.4 KiB` | `8.256 us` | `9.662%` | `1.406%` | `13.43%` | long scoreboard `148/228` |

The primary mechanism was tiny-grid/tail underfill plus load latency; high
register/shared-memory use limited the incumbent to one CTA/SM. It was neither
bandwidth-saturated nor compute-saturated. SASS nevertheless showed that nvjet
already used the Blackwell path: qkv and gate-up contained
`UTCHMMA.2CTA`, `UTMALDG`, and `UTMASTG`; output/down contained its UTCHMMA/TMA
counterpart. PTX was unavailable because this nvjet binary is opaque JIT
output, so exact report SASS is the retained instruction authority.

Reports and analysis:

- `profile/walloss-m32-incumbent-tip-p4/reports/full_qkv.ncu-rep`
  (`6906c353...570f4d`)
- `profile/walloss-m32-incumbent-tip-p4/reports/full_o_down.ncu-rep`
  (`5f23bb0c...4b38e`)
- `profile/walloss-m32-incumbent-tip-p4/reports/full_gate_up.ncu-rep`
  (`ace9913a...5b0d`)
- `profile/walloss-m32-incumbent-tip-p4/analysis/compare_qkv_vs_o_down_vs_gate_up.txt`
- `profile/walloss-m32-incumbent-tip-p4/analysis/sass_instruction_summary.json`

### 3. Hypothesis

A bounded, source-controlled Triton exact-shape portfolio could trade the
incumbent's one-CTA/SM resource footprint for smaller N tiles, more CTAs, and a
shallower pipeline. The falsifiable bar was:

1. preserve BF16 output under real-weight CUDA Graph replay;
2. save at least `2.604770 ms` after multiplying per-role savings by exact
   current calls; and
3. only then enter prepared-graph/model integration.

### 4. Try

Candidate `triton_underfill_portfolio` reused the installed Triton runtime and
the repository's existing BF16 NT kernel pattern. It specialized only the
three declared shapes and bounded tuning to N/M/K tile, warps, and two stages:

- `M16xN16xK64`, 4 warps;
- `M16xN32xK64`, 4 warps;
- `M16xN64xK64`, 4 warps;
- `M32xN32xK64`, 4 warps;
- `M32xN64xK128`, 8 warps.

The best correct real-weight, graph-captured result per role was:

| role | best config | incumbent median | candidate median | speedup | max abs |
|---|---|---:|---:|---:|---:|
| qkv | `M32xN64xK128/w8/s2` | `6.158 us` | `8.208 us` | `0.7503x` | `0` |
| output/down | `M16xN32xK64/w4/s2` | `6.166 us` | `12.313 us` | `0.5008x` | `0` |
| gate-up | `M32xN64xK128/w8/s2` | `6.158 us` | `8.213 us` | `0.7498x` | `0` |

`M16xN16xK64` was numerically invalid for every role (rel-L2 `1.0`; max abs
qkv `10.125`, output/down `5.40625`, gate-up `16.25`). Its name and result are
preserved in `REJECTED_CONFIGS`, and dispatch now fails closed before launch.

Applying the best correct speedups to current graph-child busy:

| role | incumbent busy | projected Triton busy |
|---|---:|---:|
| qkv | `1.544311 ms` | `2.058392 ms` |
| output/down | `4.099548 ms` | `8.186065 ms` |
| gate-up | `1.684150 ms` | `2.246088 ms` |
| combined | `7.328009 ms` | `12.490545 ms` |

Projected saving is `-5.162536 ms`: a regression larger than the entire win
bar. Evidence:
`runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/bench-triton-portfolio.json`.

Candidate NCU/SASS explained the loss:

| role | grid | regs/thread | shared/CTA | NCU duration | long-scoreboard samples |
|---|---:|---:|---:|---:|---:|
| qkv | 40 | 48 | `25.0 KiB` | `13.34 us` | `99/163` |
| output/down | 64 | 37 | `7.0 KiB` | `27.33 us` | `491/648` |
| gate-up | 64 | 48 | `25.0 KiB` | `13.15 us` | `134/268` |

Despite lower resources, Triton emitted `HMMA.16816` plus `LDGSTS`
(`16/12` instruction rows for qkv and gate-up, `4/6` for output/down), with no
UTCHMMA or UTMA. The incumbent already exposes the Blackwell TCGen/TMA
mechanism a repository-local CUDA candidate would need to recreate and beat.
The first candidate therefore did not expose a cheaper missing primitive; the
negative weighted projection itself is a registered terminal STOP condition.
No speculative second CUDA implementation was started.

Candidate reports:

- `profile/walloss-m32-incumbent-tip-p4/reports/full_candidate_qkv.ncu-rep`
  (`6af58002...9906`)
- `profile/walloss-m32-incumbent-tip-p4/reports/full_candidate_o_down.ncu-rep`
  (`c0138e18...2ef8`)
- `profile/walloss-m32-incumbent-tip-p4/reports/full_candidate_gate_up.ncu-rep`
  (`57e37060...21b`)
- `profile/walloss-m32-incumbent-tip-p4/analysis/compare_incumbent_qkv_vs_candidate_qkv_vs_incumbent_o_down_vs_candidate_o_down_vs_incumbent_gate_up_vs_candidate_gate_up.txt`
- candidate PTX/SASS exports under
  `profile/walloss-m32-incumbent-tip-p4/analysis/`.

### 5. Judge

Per the task's fail-closed admission rule, the rejected portfolio never touched
the model or prepared graph. Terminal checks on the exact final source state:

- Final smoke after every source/recipe edit: PASS.
- Focused tests: `4 passed`.
- Strict v2 task contract: PASS.
- Literal configured `ANE_WALLOSS_M32_GEMM=1` faithful gate: PASS,
  rel-L2 `2.235043e-03`, cosine `0.999997497`, max abs `5.852163e-03`.
- Mechanically derived negative control: PASS, broken rel-L2
  `2.172822e-01`, cosine `0.978198886`.
- Literal `ANE_WALLOSS_M32_GEMM=0` kill-switch gate: PASS with the same
  faithful metrics.

The exact configured `M32_GEMM=1` benchmark, which remains the accepted no-op
path, was
`[53.384568, 51.821808, 51.674954, 51.919962, 51.871189] ms`;
median `51.871189 ms`, range `51.674954-53.384568 ms`. The apparent
`0.224219 ms` difference from the separate baseline is `0.43%`, below both the
absolute and percentage bars and is not attributed to the rejected kernel.

A same-process, separately captured, order-balanced no-op switch check retained:

- off samples:
  `[54.417872, 54.370583, 54.763485, 54.614809, 54.388109] ms`,
  median `54.417872 ms`;
- on samples:
  `[54.493901, 54.630939, 54.617811, 55.478393, 54.253910] ms`,
  median `54.617811 ms`;
- on minus off: `+0.199939 ms` (`+0.367%` slower);
- build and paired outputs: bitwise equal;
- order: `off,on,on,off,on,off,off,on,off,on`;
- two warmups and five synchronized samples per arm.

Evidence:
`runs/walloss05-b200-m32-gemm-epilogue-p4/evidence/paired-m32-noop-ab.json`.
This receipt validates the literal switch state; it is not timing of the
rejected Triton body.

## Recipe outcomes

- `projection-weight-fusion=DID_NOT_HOLD`: qkv and gate-up weights are already
  packed, so pre-existing packing is not a P4 contribution. Output/down are
  separate consumers and cannot be concatenated without changing semantics.
- `header-jit-source-fusion=DID_NOT_HOLD`: the pinned vendor path is opaque
  nvjet/cublas; no editable dense BF16 header-JIT value-epilogue seam exists.
  Triton was source-controlled, but generated a weaker HMMA/LDGSTS body.
- `gemm-swiglu-epilogue-fusion=NOT_APPLICABLE`: its measured transfer
  preconditions are long-M (`M>=~2048`) and editable DeepGEMM. This target is
  M=32, DeepGEMM is absent, and P4's bounded candidate was plain GEMM.
- `epilogue-transcendental-lowering=NOT_APPLICABLE`: no value epilogue was
  admitted, and the largest exact output has only `131,072` elements, far below
  the recipe's roughly `10M`-element instruction-amplification regime.

The mechanistic reject produced a new draft recipe,
`recipes/walloss-b200-m32-gemm-portfolio.md`: on SM100, check whether a
source candidate actually emits TCGen/TMA before assuming smaller Triton tiles
solve tiny-M underfill.

## Variant disposition

`TritonUnderfillPortfolio` remains a named `VARIANTS` entry with a one-block
`VERDICT: REJECTED` docstring. The final source SHA-256 is
`a243a501189b00000c8a8663e45dbc1b09df57548a99383ae95adea5f66d9832`.
The variant is default-OFF, not wired into the model, and has no silent
fallback. The incorrect `M16xN16xK64` subconfiguration is preserved by name
but fails closed.

No oracle, gate, harness, benchmark, profile semantics, precision, mask, graph
topology, external Wall-X source, or stock package was changed.

TASK-DONE walloss05-b200-m32-gemm-epilogue-p4

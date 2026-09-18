---
slug: flux1-vae-b200-web-p2-post-up2-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 17.960447311401367
metric_after: 17.947839736938477
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: attn-backend-gputime-under-graph=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-web-p2-post-up2-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "On the frozen integrated-UP2 tip, the isolated output-projection leaf is 0.009792 ms and cannot clear B=0.898022 ms, while both stock compiled ConvTranspose portfolios clear their bounded source screens without authorizing a source or default change."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-p2-post-up2-attribution/authority.json,runs/flux1-vae-b200-web-p2-post-up2-attribution/evidence/nsys/dependency-groups.json,runs/flux1-vae-b200-web-p2-post-up2-attribution/evidence/convtranspose/convtranspose-screen.json
direction_reopen_trigger:
summary: "Fresh current-tip attribution screens out output-projection folding and makes both measured ConvTranspose portfolios source-eligible; this archive-only task selects and changes nothing."
---

# Result: fresh post-UP2 attribution and algebraic rewrite screen

## Verdict

**STOP / TESTED_STOP / MEASURED_STOP.** All required authorities are green, but
this is an archive-only measurement task. It changed no product source, tests,
recipes, index, intake, ledger, dependency, variant, selector, or default.
Consequently it is neither a WIN nor an ENABLE, even though one bounded source
hypothesis passed its diagnostic screen.

The two registered hypotheses resolve independently:

1. **`mid.attention0.to_out[0]` folding does not clear its exact screen.** Its
   conservative isolated leaf is `0.009792 ms`, only `1/91.71` of the fixed
   admission bar.
2. **Compiled stock ConvTranspose clears the exact source-eligibility screen**
   for both `{up1,up2}` and `{up0,up1,up2}`. Every block clears the fixed bar,
   the candidate reaches a distinct SM100 strided-dgrad kernel with no resize
   producer, and all outputs are finite. This is source eligibility only: no
   portfolio was chosen or bundled, and no rewrite was wired or model-gated.

## Immutable closure and authority sequence

The machine contract is complete and unambiguous: target, exact benchmark,
`lower` direction, five repeats, 50-minute budget, and the BF16 FLUX VAE gate
are all explicit in `.task-contract.json`; there is no legacy-contract
ambiguity to resolve.

At entry, the seven manager-injected ecosystem closure files were absent from
this isolated worktree. Before any GPU work, I located their canonical copies,
materialized byte-identical untracked copies at the contract paths, verified
all seven task-pinned SHA-256 values, and reran the compiled-contract check to
PASS. This repair did not alter tracked contents. The compact receipt is
`runs/flux1-vae-b200-web-p2-post-up2-attribution/authority.json`.

| Immutable item | Observed value |
|---|---|
| branch | `task/flux1-vae-b200-web-p2-post-up2-attribution` |
| `.task-base` / `HEAD` | `e94efbf9de6a5d13172177f26319f4ee7703eb79` / same |
| HEAD tree | `33c26a3dec1bfa31a0095bb43ddcb541bd93434d` |
| TASK SHA-256 | `083a384da423930ac9a9ab2e681dbca5f53353b61493f5e4620a668eb61dedd6` |
| contract SHA-256 | `177be499bee4c587939e24ad1d169bd9d6a085988f93a2b70e0b0ccb0a527785` |
| frozen direction snapshot SHA-256 | `94ee531dc7a84ef67b1cc1d1ae0f8b601dd7da5bc96ef4e8f2b1a2a279301611` |
| physical lease | GPU 3, UUID `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, NVIDIA B200 |
| import closure | 65 `omoe.*` modules, all under this worktree; zero external modules |

I consulted `docs/library-source-fusion.md` and consumed the pinned shared
environment only. `scripts/probe_vendor_env.py --require` passed; no package,
site-packages, network, or vendor mutation occurred. The environment receipt is
`runs/flux1-vae-b200-web-p2-post-up2-attribution/vendor-env.md`.

The frozen authority sequence was run in order:

| Authority | Exact result | Evidence |
|---|---|---|
| vendor probe | PASS | `vendor-env.md` |
| `python -m omoe.smoke` | SMOKE PASS | `evidence/commands/01-smoke.log` |
| three focused test files | `72 passed in 10.88s` | `evidence/commands/02-focused-tests.log` |
| faithful BF16 gate | **GATE PASS**; rel-L2 `0.007098263`, cosine `0.999974966`, 244 tensors untouched | `evidence/commands/03-faithful-gate.log` |
| sensitivity control | **CONTROL PASS**; rel-L2 `1.458847`, cosine `-0.068040729` | `evidence/commands/04-negative-control.log` |
| literal primary | PASS, five samples, noise span `0.062016 ms` | `literal-benchmark.json`, `evidence/commands/05-literal-benchmark.log` |

All recorded pre/post timed-block process inventories contain zero competing
compute processes. Task-local CUDA, Triton, TorchInductor, and extension caches
are recorded in the literal and diagnostic receipts.

## MEMORY — consulted experience

I skimmed `recipes/INDEX.md` and `EXPERIENCE.md` for attention timing,
current-tip ceilings, and native-fragment reachability. I did not retry an
ANTI/REJECTED candidate or broaden the admitted intake beyond
`pytorch-inductor`.

- `attn-backend-gputime-under-graph=HELD`: whole-attention timing would have
  hidden the source leaf. The direct, non-opaque trace separated the
  `0.009792 ms` output GEMM from the `~0.92 ms` native SDPA and following
  residual/layout work.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the earlier pre-UP2
  attribution was not reused as authority. The integrated-UP2 tip was freshly
  requalified, captured, and partitioned against the fixed archived
  denominator/bar.
- `native-fragment-reachability-gates-fuse=HELD`: the ConvTranspose API-level
  hypothesis counted only after profiling proved a distinct reachable
  `implicit_gemm_strided_dgrad` main kernel and zero candidate resize producer
  at all three sites.

No new recipe was written; this task supplies measurements for manager
curation.

## EVIDENCE — primary and bottleneck

The exact literal command ran once after its excluded compile/warmup lifecycle:

```text
ANE_FLUX_VAE_UP2_GN=1 python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile --profile
samples_ms = [17.993215560913086, 17.947839736938477,
              17.94976043701172, 17.93120002746582,
              17.940959930419922]
median_ms  = 17.947839736938477
span_ms    = 0.062015533447265625 <= 1.0 ms
```

The headline `metric_before` is the independently archived requalification
denominator `D=17.960447311401367 ms`; `metric_after` is this task's fresh
same-tip literal median. Their `-0.012608 ms` (`-0.0702%`) difference is not a
paired optimization delta and is not claimed as a speedup. Admission remains
fixed at
`B=min(0.05*D, 1 ms)=min(0.8980223655700684,1)=0.8980223655700684 ms`.

The literal profiler named convolution as the top wall-share opportunity:

| Bucket | GPU time (ms) | Launches |
|---|---:|---:|
| convolution | 9.281407 | 63 |
| SiLU | 2.506070 | 37 |
| compiled norm/glue | 1.573724 | 74 |
| other | 1.445304 | 33 |
| native attention | 0.921852 | 1 |
| linear | 0.226528 | 6 |

The profiled GPU-busy sum is `15.956741 ms` across 215 launches. The leading
symbols are the 13-launch SM100 CUTLASS conv kernel (`4.938185 ms`),
`_affine_silu_kernel` (`2.077335 ms`), an eight-launch SM100 CUTLASS fprop
kernel (`2.003800 ms`), and native cuDNN SDPA (`0.921852 ms`). This evidence
supports the bounded convolution rewrite screen and rejects aggregation of
unrelated attention work around the tiny output projection.

## One production timeline

Exactly one successful profiler-API-gated Nsight Systems capture was made. It
used three pre-capture warmups and five matched per-decode NVTX ranges, CUDA
start/end events, and end-event synchronizations. It is direct-launch,
single-stream, has zero CUDA graph nodes/launches, zero memcpy, and no graph
opacity. The five GPU interval unions are:

```text
[15.812387, 15.822243, 15.833827, 15.806307, 15.879971] ms
```

All `215/215` activities in every repeat are assigned exactly once to 56
non-overlapping source groups: 100% reachability and zero unattributed
activities. Every repeat executes exactly 18 named accepted UP2 Triton
launches, 21 named accepted UP3 Triton launches, and one native cuDNN SM100
SDPA; all incumbent/non-native fallback counts are zero.

The trace and its command/hash receipt are under
`evidence/nsys/post-up2-steady.nsys-rep` and
`evidence/nsys/capture-receipt.md`. The complete ledger is
`evidence/nsys/dependency-groups.json`.

## HYPOTHESIS 1 — fold the single-head output projection

**Falsifiable claim.** Delete only the `mid.attention0.to_out[0]` GEMM by
folding it into the V projection; qualify only if that exact leaf's
conservative minimum is at least `B`, without counting SDPA or residual/layout
work.

In PyTorch linear-weight convention, with one head,

```text
V  = X Wv^T + bv
Y  = A V Wo^T + bo,       A = softmax(Q K^T / sqrt(d))
Wf = Wo @ Wv
bf = Wo @ bv + bo
```

so in real arithmetic, using `A 1 = 1`, `Y = A (X Wf^T + bf)`. Finite
precision breaks the free equivalence: the fold moves `Wo` before BF16 SDPA,
changes the V basis and rounding presented to SDPA, removes the post-SDPA BF16
projection rounding, depends on finite softmax rows reducing/casting to one,
and reassociates FP32-to-BF16 offline weight/bias products and accumulations.

The exact leaf is ordinal 27 alone, executing
`nvjet_sm100_tst_256x128_64x5_2x2_2cta_h_bz_bias_TNT`:

```text
leaf samples = [0.009792, 0.009920, 0.010112, 0.010176, 0.009984] ms
leaf min     = 0.009792 ms
B - leaf     = 0.8980223655700684 - 0.009792
             = 0.8882303655700681 ms
B / leaf     = 91.7098
```

**Screen result: DOES NOT CLEAR.** Even perfect deletion cannot meet the live
bar. This direction reopens only if a future fixed target/tip makes the same
isolated leaf conservatively at least the then-live bar; unrelated attention
time is not a reopen condition.

## HYPOTHESIS 2 — replace nearest-exact plus Conv2d with ConvTranspose2d

**Falsifiable claim.** On each exact real tensor, the task's FP32 3x3-to-4x4
tap-sum synthesis, BF16 cast, channel-axis transpose, unchanged bias, and stock
compiled `conv_transpose2d(stride=2,padding=1)` will reach a distinct kernel.
Each portfolio qualifies only if every aligned block has `U-T >= B`, outputs
are finite, and the backend is distinct and reachable.

The required algebraic identity first passed in float64 for multi-channel
`1x1`, rectangular, batched, and boundary cases. Maximum absolute error across
cases was `3.552713678800501e-15`; nearest versus nearest-exact differed by
exactly zero.

The first capture launcher stopped before compile or timing because a static
validator rejected a semantically valid B=1 attention-output batch stride.
For the real-tensor capture only, the validator was narrowly relaxed for shape
`[1,512,128,128]` with trailing stride `[1,65536,512]`, then restored. No
tensor values or timed arms changed. At all three sites the compiled incumbent
was bit-identical to the captured accepted output (`rel-L2=0`, `max-abs=0`),
which independently validates the capture boundary.

Each site used 20 warmups per arm and 100 AB/BA order-balanced CUDA-event
samples in one process, split into five contiguous 20-sample blocks. Synthesis,
compile, allocation, checks, and synchronization were excluded from timing.

| Site | Exact input shape / stride | Candidate median (ms) | Candidate block medians (ms) | rel-L2 / max-abs |
|---|---|---:|---|---|
| up0 | `[1,512,128,128]` / `[512,1,65536,512]` | 0.165472 | `[0.168816,0.164464,0.166112,0.165760,0.163456]` | 0.00196852 / 0.25 |
| up1 | `[1,512,256,256]` / `[33554432,65536,256,1]` | 0.544432 | `[0.544432,0.549632,0.545728,0.534656,0.544720]` | 0.00219174 / 0.5 |
| up2 | `[1,256,512,512]` / `[67108864,1,131072,256]` | 0.612240 | `[0.606352,0.609760,0.614272,0.612128,0.615632]` | 0.00151899 / 2.0 |

All candidate/reference outputs are finite. Every input/weight/bias fingerprint
is unchanged before/after. Peak reserved memory was `5292 MiB`, below the
owner-authorized `8192 MiB` ceiling. All sites compile to a distinct SM100
`implicit_gemm_strided_dgrad` main kernel; candidate traces contain no
unsafe-index/upsample/interpolate resize producer, whereas incumbents reach
SM100 CUTLASS fprop plus resize/layout producers.

The production-trace incumbent closures are preserved separately:

| Closure | Five aligned samples (ms) | Conservative minimum (ms) |
|---|---|---:|
| up0 | `[0.245952,0.244320,0.244992,0.245216,0.244448]` | 0.244320 |
| up1 | `[1.057728,1.059232,1.060416,1.056320,1.057664]` | 1.056320 |
| up2 | `[1.313440,1.314592,1.314368,1.309760,1.314688]` | 1.309760 |

### Portfolio `{up1,up2}`

Production aligned samples are
`[2.371168,2.373824,2.374784,2.366080,2.372352] ms`, so the conservative
incumbent boundary is `U=2.366080 ms`.

| Block | U (ms) | Candidate T (ms) | U - T (ms) | Clears B=0.898022? |
|---:|---:|---:|---:|---|
| 1 | 2.366080 | 1.153136 | 1.212944 | yes |
| 2 | 2.366080 | 1.154768 | 1.211312 | yes |
| 3 | 2.366080 | 1.162496 | 1.203584 | yes |
| 4 | 2.366080 | 1.145072 | 1.221008 | yes |
| 5 | 2.366080 | 1.157184 | 1.208896 | yes |

Conservative block saving: `min(U-T)=1.203584 ms >= B`; margin above bar is
`0.305562 ms`.

### Portfolio `{up0,up1,up2}`

Production aligned samples are
`[2.617120,2.618144,2.619776,2.611296,2.616800] ms`, so the conservative
incumbent boundary is `U=2.611296 ms`.

| Block | U (ms) | Candidate T (ms) | U - T (ms) | Clears B=0.898022? |
|---:|---:|---:|---:|---|
| 1 | 2.611296 | 1.332160 | 1.279136 | yes |
| 2 | 2.611296 | 1.328416 | 1.282880 | yes |
| 3 | 2.611296 | 1.332368 | 1.278928 | yes |
| 4 | 2.611296 | 1.315504 | 1.295792 | yes |
| 5 | 2.611296 | 1.324464 | 1.286832 | yes |

Conservative block saving: `min(U-T)=1.278928 ms >= B`; margin above bar is
`0.380906 ms`.

**Screen result: BOTH PORTFOLIOS CLEAR SOURCE ELIGIBILITY.** The full raw 100
samples per arm/site, five block medians, fingerprints, compile artifacts,
symbols, output diagnostics, process checks, and exact arithmetic are in
`evidence/convtranspose/convtranspose-screen.json`. Because this task forbids
wiring, neither portfolio has a candidate-on end-to-end gate result; the green
faithful gate above judges only the unchanged campaign tip. Source eligibility
is therefore not a runtime acceptance claim.

## JUDGE and delivery boundary

The projection hypothesis is measured below bar; the ConvTranspose hypothesis
is measured above its isolated source screen but remains deliberately
unselected. The correct task-level disposition is the mandated archive-only
`STOP / TESTED_STOP / MEASURED_STOP`, default OFF, with no source merge.

No runtime variant was created, so a `VERDICT` docstring is not applicable;
adding an OFF variant would itself violate this task's zero-source-change
contract. There are zero worker-owned changes and therefore no worker commit.
`HEAD` remains exactly at `.task-base`; RESULT.md and all measurements remain
untracked/ignored orchestrator-owned artifacts.

TASK-DONE flux1-vae-b200-web-p2-post-up2-attribution

---
slug: flux1-vae-b200-web-up1-up2-convtranspose-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 17.458240509033203
metric_after: 16.214783668518066
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: flux-vae-web-upsample-convtranspose-tap-fold
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact two-site FP32 tap folding into stock BF16 ConvTranspose saved 1.243457 ms or 7.12 percent on the pinned clean paired decode while all configured authorities passed.
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/paired-ab.json
direction_reopen_trigger:
summary: Default-on up1 and up2 ConvTranspose folding passed the gate and reduced the paired median from 17.4582 ms to 16.2148 ms.
---

# Result

`WIN`: the one admitted stock PyTorch/Inductor implementation clears both
configured alternatives to the win bar. On physical GPU 3, the clean
same-process paired median improved by `1.2434568405151367 ms` (`7.1225%`),
from `17.458240509033203 ms` to `16.214783668518066 ms`. Candidate, negative
control, and explicit rollback authorities all pass. The selector is default
ON and `ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=0` retains the exact accepted
rollback.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `recipes/SCHEMA.md`, and
   `EXPERIENCE.md` before implementation. TASK declares `recipe_ids: none`, the
   recipe index contains no direct FLUX VAE resize-plus-convolution or
   ConvTranspose recipe, and the prior FLUX entries do not invalidate this
   fixed-shape direction. The admitted ecosystem candidate was
   `pytorch-inductor`, so the implementation reuses stock
   `torch.nn.functional.conv_transpose2d`; it adds no custom CUDA, Triton,
   dependency, or site-package change.
2. **Evidence.** The immutable admission screen preserved conservative
   same-boundary savings of `0.9867199957370758 ms` at up1 and
   `0.5342880189418793 ms` at up2, totaling `1.5210080146789551 ms` against the
   independently verified `0.8980223655700684 ms` 5% threshold. The exact
   compiled task contract and all seven pinned ecosystem hashes passed before
   GPU work. The checkpoint receipts remained
   `ad6f0acb...d4e6b5` for config and `f5b59a26...d40a3` for weights.
3. **Hypothesis.** For exactly decoder up1 and up2, folding integer 2x nearest
   resize plus the following 3x3 convolution into one stride-2, padding-1 4x4
   ConvTranspose would remove both resize producers, reach SM100 dgrad
   lowering, preserve the original bias and accepted consumer layout, and save
   at least 5% or 1 ms end to end.
4. **Try.** A single implementation synthesizes each folded weight once using
   FP32 tap sums followed by one BF16 cast, caches the two ordinary tensors on
   the `FluxVAEDecoder` wrapper, fingerprints source and folded tensors, and
   passes a static selection into a separately named compiled graph. Up0 and
   unsupported shapes retain their incumbent paths. All layout/copy work,
   including the fixed up1 NCHW boundary restoration, is inside the measured
   candidate closure.
5. **Judge.** The hypothesis held. The paired authority met both absolute and
   percentage bars with bounded noise, the literal five-repeat benchmark was
   consistent, both selected sites reached distinct SM100 ConvTranspose dgrad
   lowering without resize producers, and every correctness/state authority
   passed. Default ON with explicit OFF rollback is therefore the bounded
   runtime portfolio.

## Paired A/B authority

The driver built and warmed distinct OFF and ON full-decode graphs in one
process, used one identical seed-0 latent, preallocated CUDA events, alternated
AB/BA order for 12 rounds, and kept compile, synthesis, allocation, validation,
synchronization, and output checks outside the timed intervals.

| Arm | All CUDA-event samples (ms) | Median (ms) | Span (ms) | Noise budget |
|---|---|---:|---:|---:|
| OFF | 17.412992, 17.321377, 17.503489, 17.096128, 17.285664, 17.623680, 17.663809, 17.222240, 17.217184, 17.715328, 17.669600, 17.607168 | 17.458241 | 0.619200 | 1.000000 PASS |
| ON | 15.948480, 15.903776, 16.187361, 15.967616, 16.141855, 16.249344, 16.208000, 16.221567, 16.258753, 16.639616, 16.319521, 16.269440 | 16.214784 | 0.735840 | 1.000000 PASS |

- Absolute saving: `1.2434568405151367 ms`.
- Relative saving: `7.1224636862560695%`.
- ON/OFF output agreement: rel-L2 `0.00295700685334656`, cosine
  `0.999995628980639`, max-abs `0.03515625`; both outputs finite.
- Distinct compiled cache names and objects were observed. Cache receipts were
  pointer/version-stable before and after replay with `synthesis_count=2` and
  `prepack_count=0`, proving no recurring synthesis or prepack.
- Peak allocated/reserved memory was `2518.7583 / 3778 MiB`, below the
  scheduler's `8192 MiB` limit.

The first scheduled evidence attempt observed foreign PID `1739877` on the
leased UUID and aborted before model work or timing. The permitted
contamination retry began clean; its before/after receipts contained no foreign
process, and physical GPU 3 was empty after exit. No earlier paired samples
were collected or mixed into the authority.

Full receipt: `runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/paired-ab.json`.

## Literal front-matter benchmark

The required command was run exactly once after the paired WIN:

```text
ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_UP2_GN=1 python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile --profile
```

- Samples: `16.352384567260742`, `16.350624084472656`,
  `16.19945526123047`, `16.586015701293945`, `16.636735916137695` ms.
- Median: `16.352384567260742 ms`; span: `0.43728065490722656 ms` against a
  `1.0 ms` budget, PASS.
- Output: BF16 `(1, 3, 1024, 1024)` from seed 0.
- Profile: `14.650112 ms` GPU busy, `215` launches, two selected SM100
  `implicit_gemm_strided_dgrad` launches totaling `0.655202 ms`, and one native
  SM100 SDPA launch totaling `0.927522 ms`.

Full receipt:
`runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/literal-benchmark.json`.

## Reachability and numerical evidence

- Up1 independently reached SM100
  `implicit_gemm_strided_dgrad`; its resize-producer set was empty. BF16
  candidate/incumbent agreement was rel-L2 `0.002191111404820323`, cosine
  `0.9999976001027883`, max-abs `0.5`.
- Up2 independently reached SM100
  `implicit_gemm_strided_dgrad`; its resize-producer set was empty. BF16
  candidate/incumbent agreement was rel-L2 `0.0015187425072030996`, cosine
  `0.9999988467099593`, max-abs `2.0`.
- Up0 remained the literal incumbent and reached an SM100 fprop convolution,
  not transposed dgrad.
- The selected full decode retained exactly 18 accepted up2 custom launches
  and 21 accepted up3 custom launches: 10 plain partial Welford, 3 residual
  partial Welford, 13 merge Welford, and 13 affine-SiLU launches. It also
  retained one native SDPA launch and added exactly two selected dgrad launches.
- Source weights, bias, topology, tensor shape/stride/device/dtype, source
  versions, folded-weight versions, and folded hashes are validated outside
  replay. The cache lives only on the wrapper; the VAE and decoder state remain
  unchanged.

Only bounded `torch.profiler` and source receipts were used. NCU and nsys were
not run.

## Correctness authorities

| Authority | Result | Key receipt |
|---|---|---|
| Pre-edit selector-OFF baseline | GATE PASS | rel-L2 `0.007095491`, cosine `0.999975026`, all 244 state tensors untouched |
| Pre-edit selector-OFF control | CONTROL PASS | rel-L2 `1.458849`, cosine `-0.068047` convicted |
| Final selector-ON candidate | GATE PASS | rel-L2 `0.007098082`, cosine `0.999974906`, all 244 state tensors untouched |
| Final selector-ON control | CONTROL PASS | rel-L2 `1.458809`, cosine `-0.068039693` convicted |
| Final explicit selector-OFF rollback | GATE PASS | rel-L2 `0.007095491`, cosine `0.999975026`, all 244 state tensors untouched |

The candidate and rollback gates each independently reloaded Diffusers and
reported exact reload agreement, finite BF16 output of shape
`(1, 3, 1024, 1024)`, untouched input, and unchanged parameter/buffer content.
The compact receipt is
`runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/gate-receipts.json`.

## Tests, environment, and hygiene

- `python -m omoe.smoke`: PASS before edits, after every source edit, and on
  final default-on source.
- Final focused suite: `101 passed` across
  `tests/test_flux_vae_mid_attn.py`, `tests/test_flux_vae_up2.py`,
  `tests/test_flux_vae_up3.py`, and
  `tests/test_flux_vae_upsample_convtranspose.py`.
- Tests cover exact FP64 tap algebra/orientation and boundary shapes, the
  production FP32-then-BF16 fold, fake/meta and fullgraph tracing, topology and
  weight drift, unsupported fallback, selector spelling/default, static
  ON/OFF compiled-cache separation, one-time cache preparation, state-dict
  invariance, ordinary cached tensors, both selected seams, and protected
  source hashes.
- Final compiled contract: PASS v2. `git diff --check`: PASS. The environment
  was conda `sglang`, Python `3.12.13`, torch `2.11.0+cu130`, Triton `3.6.0`,
  and NVIDIA B200 `sm_100`; no package was installed or modified. Ruff was not
  present in the pinned environment, so no package mutation was attempted.
- All GPU commands used only `CUDA_VISIBLE_DEVICES=3` and task-local Inductor,
  Triton, CUDA, extension, and TMP caches. No oracle, judge, loader, benchmark,
  smoke, harness, campaign, ecosystem, recipe, dependency, generated kernel,
  site-package, up0, attention-folding, or 2048px source was changed.

## Recipe outcome

`recipe_outcomes: none` exactly matches TASK. The index contained no directly
applicable recipe id, and this bounded task is not authorized to add recipe
files. The exact archived diff and performance receipts are sufficient for the
manager to decide whether this mechanism merits later curation.

## Runtime portfolio VERDICT

The live candidate module carries this measured docstring:

```text
VERDICT: WIN, default ON.  On the pinned B200 1024x1024 BF16 decode workload,
the order-balanced paired median improved from 17.4582 ms to 16.2148 ms
(1.2435 ms / 7.12%) with the configured gate passing.  The candidate folds
integer nearest-neighbor resize into the following 3x3 convolution at exactly
decoder up1 and up2, retains the original bias, and materializes the
consumer-facing channels-last output inside the replacement boundary.
ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=0 is the exact untouched rollback.
```

The existing `eager` oracle variant is unchanged. The existing fixed-shape
`compile` variant remains the selected runtime, now with this independently
switchable qualified overlay; explicit selector OFF is its required rollback.

TASK-DONE flux1-vae-b200-web-up1-up2-convtranspose-r2

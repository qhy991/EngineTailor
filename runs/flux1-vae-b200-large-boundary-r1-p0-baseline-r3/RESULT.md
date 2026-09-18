---
slug: flux1-vae-b200-large-boundary-r1-p0-baseline-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.054880142211914
metric_after: 16.369152069091797
metric_direction: lower
sla_target: 17.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-large-boundary-r1-p0-baseline
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The immutable 1e497ab21 tip passed smoke, faithful/control/UP3-rollback gates, and the one noise-valid five-sample run measured 16.369152 ms, clearing the 17.000 ms measurement anchor without source mutation.
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: Immutable GPU2 tip qualified at 16.369152 ms median with 0.529888 ms span; all required gates passed and no source changed.
---

# Result

## Verdict

**STOP (measurement-only).** The fresh campaign-local denominator is
`vae_decode_ms@1024 = 16.369152069091797 ms`, below the frozen `17.000 ms`
anchor. Smoke, the faithful gate, the negative control, the explicit UP3
rollback, and the noise contract all passed. The task permitted no source
mutation, so HEAD remains the immutable dispatch commit and there is no
worker-owned commit to create.

The front-matter `win_bar_met` remains `false` because this is a pre-registered
STOP measurement task, not a candidate WIN; the absolute measurement anchor
itself was satisfied.

## Five-step decision record

1. **Memory.** Consulted the two task-bound recipes before measurement.
   `ceiling-estimates-expire-when-the-tip-moves` **HELD**: the action it changed
   was to replace the prior 16.054880142211914 ms authority with a fresh
   campaign-local measurement at the exact current tip instead of carrying a
   planning denominator forward. `native-fragment-reachability-gates-fuse`
   **HELD** as a measurement rule: selector state alone was not treated as
   execution; the candidate-path marker, frozen selector tuple, architectural
   reachability record, and explicit UP3 ON/OFF gate outcomes are recorded
   below.
2. **Evidence.** The frozen task explicitly required L2 end-to-end
   qualification and prohibited profile search. Therefore no `profile`, NSYS,
   NCU, kernel ranking, or wall-share claim was made. The evidence boundary is
   the exact smoke/gate/control/rollback/benchmark sequence below, plus the
   contract's cited same-tip prior authority of 16.054880142211914 ms.
3. **Hypothesis.** At immutable commit
   `1e497ab21b1f64cd4f4112d7708c5540aecccade`, the accepted fixed-shape compile
   path would (a) remain faithful under the configured overlay tuple and its
   UP3 rollback, (b) convict the negative control, and (c) measure no slower
   than 17.000 ms with a five-sample span no greater than 1.000 ms.
4. **Try.** Ran the one frozen sequence exactly once: smoke, faithful gate,
   negative control, UP3=0 rollback, then the configured five-repeat benchmark.
   No source or environment package was changed.
5. **Judge.** The hypothesis held: every correctness/control stage passed,
   median was 16.369152069091797 ms, and span was 0.5298881530761719 ms.
   Per the measurement-only contract the direction outcome is `TESTED_STOP`,
   with this result serving as the campaign-local denominator rather than an
   implementation candidate. Reopen only if the immutable tip, target tuple,
   accepted selector tuple, or 17.000 ms anchor changes.

## Exact environment and provenance

- Branch: `task/flux1-vae-b200-large-boundary-r1-p0-baseline-r3`
- Dispatch/base/HEAD commit:
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`
- GPU lease: physical GPU index `2` only
- GPU UUID: `sha256:6069c548e731b045ba01a5dfdc3e2ce94e2093aa679861ff24f9cfe0afd575eb`
- GPU: `NVIDIA B200`, compute capability `sm_100`
- Driver: `610.43.02`
- Python environment: `$HOME/.venvs/omoe-flux-r2-runtime`
- Torch: `2.11.0+cu130`
- Torch CUDA: `13.0`
- Diffusers: `0.39.0`
- Model directory: `$HOME/models/flux1-dev-r2/vae`
- Weights SHA256:
  `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`
- Config SHA256:
  `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5`
- Workload: latent `(1,16,128,128)` to BF16 RGB `(1,3,1024,1024)`, seed 0,
  CUDA-event timing, three warmups, five retained repeats.
- Initial and pre-report tracked dirty state: clean. The only untracked entries
  were dispatch-owned `.gpu-lease`, `.task-base`, `.task-started`,
  `.worker-goal.txt`, `.worker-prompt.txt`, and
  `targets/flux1-vae-b200/`. `RESULT.md` is intentionally left untracked.

Common environment applied to every frozen command:

```bash
unset ANE_MODEL_DIR ANE_MODEL_REPO ANE_CONDA_ENV
export ANE_MODEL_DIR=$HOME/models/flux1-dev-r2/vae
export TMPDIR=/tmp/ane-flux-large-boundary
export CUDA_VISIBLE_DEVICES=2
source $HOME/.venvs/omoe-flux-r2-runtime/bin/activate
```

Configured selector tuple for faithful gate and benchmark:

```bash
ANE_FLUX_VAE_CUDAGRAPH=0
ANE_FLUX_VAE_GN_LAUNCH_TUNE=0
ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0
ANE_FLUX_VAE_UP3=1
ANE_FLUX_VAE_UP2_GN=1
ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1
ANE_FLUX_VAE_MID_ATTN=1
```

## Frozen measurement sequence

### Smoke

```bash
python -m omoe.smoke
```

Outcome: `SMOKE PASS` — every module imported, the CPU op harness ran, and
both selected recipe schemas validated.

### Faithful configured gate

```bash
ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_flux_vae
```

Outcome: `GATE PASS`.

- checkpoint architecture: PASS
- oracle output: `(1,3,1024,1024)`, BF16, finite
- independent Diffusers reload: rel-L2 `0.000000e+00`, cosine `1.000000000`,
  separate storage
- candidate output: `(1,3,1024,1024)`, BF16, finite
- candidate agreement: rel-L2 `7.106547e-03 <= 8.0e-03`; cosine
  `0.999974847 >= 0.999`
- input and all 244 parameter/buffer tensors remained untouched

### Negative control

```bash
ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_flux_vae --negative-control
```

Outcome: `CONTROL PASS`.

- control rel-L2: `1.458806e+00`, decisively above the faithful maximum
- control cosine: `-0.068035148`, decisively below the faithful minimum
- input and all 244 parameter/buffer tensors remained untouched

### Explicit accepted-UP3 rollback

```bash
ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=0 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_flux_vae
```

Outcome: `GATE PASS`.

- rollback agreement: rel-L2 `7.100762e-03 <= 8.0e-03`; cosine
  `0.999974906 >= 0.999`
- input and all 244 parameter/buffer tensors remained untouched

### Exact benchmark

```bash
ANE_FLUX_VAE_CUDAGRAPH=0 ANE_FLUX_VAE_GN_LAUNCH_TUNE=0 ANE_FLUX_VAE_NATIVE_AFFINE_SILU=0 ANE_FLUX_VAE_UP3=1 ANE_FLUX_VAE_UP2_GN=1 ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_MID_ATTN=1 $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

All retained CUDA-event samples, in execution order:

1. `15.988479614257812 ms`
2. `16.485055923461914 ms`
3. `16.518367767333984 ms`
4. `16.369152069091797 ms`
5. `16.325439453125 ms`

- literal median: `16.369152069091797 ms`
- literal span: `0.5298881530761719 ms`
- noise budget: `max(1 ms, 2% median) = 1.000000 ms`
- noise verdict: `PASS`
- absolute 17.000 ms anchor: `PASS` by `0.6308479309082031 ms`
- prior same-tip authority: `16.054880142211914 ms`
- fresh-minus-prior: `+0.3142719268798828 ms` (`+1.957%`), within the
  task's 1.000 ms absolute noise budget and not treated as a regression

## Selector and reachability record

The measured runtime identified itself as
`path=candidate variant=compile latent=(1,16,128,128) -> output=(1,3,1024,1024) bf16`.
Its emitted provenance recorded `up_blocks=4`, `resnets_per_up_block=[3,3,3,3]`,
`upsample_stages=3`, and `mid_attention_blocks=1`, matching the fixed target
architecture. The process-frozen selector tuple selected accepted UP3
(`ANE_FLUX_VAE_UP3=1`), accepted UP2 GN/SiLU
(`ANE_FLUX_VAE_UP2_GN=1`), the two-site ConvTranspose overlay
(`ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1`), and native mid-attention
(`ANE_FLUX_VAE_MID_ATTN=1`), while the legacy GN launch tune, native affine
SiLU, and CUDA-graph alternatives were explicitly disabled.

UP3 reachability has a same-sequence selector control: changing only UP3 from
ON to OFF changed the faithful rel-L2 marker from `7.106547e-03` to
`7.100762e-03` while both arms passed, proving that the UP3 selector affects the
executed candidate rather than merely being present in the environment. The
UP2, ConvTranspose, and mid-attention selectors were frozen before model load
and compile; the successful candidate compile plus matching three-stage /
one-mid-attention provenance is the task-provided no-legacy-fallback marker for
those accepted overlays. No fallback warning or selector failure appeared in
the smoke, gate, control, rollback, or benchmark output.

## Source and delivery boundary

- No model, oracle, gate, benchmark, selector, test, dependency, environment,
  recipe, or runtime source was edited.
- No package was installed, removed, upgraded, or changed in site-packages.
- HEAD remains exactly
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- There is no worker-owned source commit because `change_class=measurement`,
  `source_change_paths=[]`, and the task requires HEAD unchanged.
- `RESULT.md` remains an untracked orchestrator-owned runtime artifact.

TASK-DONE flux1-vae-b200-large-boundary-r1-p0-baseline-r3

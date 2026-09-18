---
slug: mlx-native-w4-mlp-product
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: candidate quality main 127/128->117/128 and B4 64/64->54/64
metric_direction: lower
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Fixed native affine W4 on the two M=1 MLP roles was quality-rejected, so product timing and native graduation were not legal.
---

# RESULT — native affine W4 MLP product discriminator

## Verdict

**STOP / QUALITY_REJECT.** The fixed `w4-mlp` candidate failed the
pre-speed quality gate at main **117/128** and sequential B4 **54/64** against
the required 126/128 and 63/64. Split-prefill remained 2/2 and Paris passed.
The exact negative control convicted 0/128 and 0/64, so the judge was sound.

Per the frozen sequence, the authoritative product A/B was not run and there
is no headline product ratio. The native graduation and its final default-path
gate were also not run. `DEFAULT_MLX_VARIANT` remains
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`; the registered
`w4-mlp` attempt is default-OFF. The conditional Metal MegaKernel is illegal
for this task.

## Target and immutable manifest

- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot:
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
  Manifest `sha256-v1`
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`,
  7 files, 1,519,182,365 bytes; safetensors contain 311 BF16 tensors and
  751,632,384 elements.
- Hardware: Apple M1 Pro, `applegpu_g13s`, 14-core GPU, Metal 4,
  17,179,869,184 bytes unified memory; MLX reported
  `max_recommended_working_set_size=12,713,115,648` and
  `max_buffer_length=9,534,832,640`.
- Runtime: macOS arm64, Python 3.11.2 from immutable venv
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`;
  `mlx=0.31.2`, `mlx-lm=0.31.3`, `torch=2.12.1`,
  `transformers=5.12.1`, `tokenizers=0.22.2`,
  `safetensors=0.8.0`, `huggingface-hub=1.20.1`.
- Workload: B=1 greedy/no-think, prompt 512, output 128, max-context 2048.
  The dispatch lease remained `CUDA_VISIBLE_DEVICES=0` from `.gpu-lease`;
  no CUDA vendor probe was run on this Metal target. Every Metal/model command
  ran under `flock /tmp/ane-m1pro-metal.lock`.

## MEMORY — recipes and prior evidence

`recipes/INDEX.md`, `EXPERIENCE.md`, and both task recipes were consulted
before implementation.

- `weight-only-w8-scoped-by-m-metal=HELD`: reused the accepted native
  `mx.quantize` / `mx.quantized_matmul` machinery, its exact M=1 scoping, and
  the accepted W8 q/k/v/o plus tied-table composition. Its warning that W4
  realizes only 64–73% of its nominal byte cut prevented any byte-only speed
  claim.
- `decode-m1-gemv-vs-e2e-hbm=HELD`: the candidate was not admitted from a
  local GEMV number. Even the candidate gate's unpaired timing movement was
  treated as diagnostic only; the failed gate stopped the experiment before
  the sole product discriminator.

No new recipe was drafted: the target-specific quality rejection is an outcome
already captured by the runnable variant and does not add a transferable
mechanism beyond the existing gate-first quantization guidance.

## EVIDENCE — bottleneck and headroom

The `omoe-profiling` decision tree was applied at the task-authorized altitude.
CUDA `nsys`/`ncu` are not applicable to Apple Metal, and TASK.md explicitly
forbids rerunning the archived role/device-timer instruments.

The pre-registered calibrated evidence is:

- `runs/mlx-decode-roofline-attribution/RESULT.md`: real-weight W8
  transformer-only saving 2.427 ms/token and W4 saving 3.350 ms/token.
- The attacked incremental W8-to-W4 ceiling is therefore **0.923 ms/token**,
  **8.30%** of the locked 11.117 ms/token product anchor.
- The top named roles are the fused M=1 `gate_up` projection and M=1
  `down_proj`. The later role recensus saw 8.069–8.980% apparent combined
  magnitude but failed its sign/CV instrument, so it was motivation only and
  was not reused as a verdict.

## HYPOTHESIS

Replacing only the accepted M=1 MLP packed execution with public native-MLX
affine W4—bits 4, group size 64—for fused `gate_up` and `down_proj` would keep
main at least 126/128, B4 at least 63/64, split-prefill 2/2, and Paris green,
then reduce the complete product ratio to at most 0.950.

Falsifiers were the first missed quality/control bar or, after admission, any
missed product/stability/guardrail bar. The quality falsifier fired.

## TRY — one frozen candidate

Commit `ae4924708375bb6f7e17cdae569dec1ca55ec753` contains only the three
worker-owned paths authorized by the source contract:

- `omoe/mlx_candidate_w4_mlp.py`: registered external candidate `w4-mlp`.
  It installs the accepted `w8-lmhead` composition first, then changes only
  the two MLP packed twins. Bits=4, affine, group=64, roles, and M threshold=1
  are constants with no tuning environment variable.
- q/k/v/o retain their accepted W8 packed objects; the tied
  embedding/lm-head W8 object is identity-checked; every M>1 MLP forward uses
  the accepted BF16 fused gate/up and BF16 down arithmetic.
- `omoe/mlx_runner.py`: one external-registry entry; the native default was
  not changed.
- `tests/test_mlx_candidate_w4_mlp.py`: fixed-contract, real MLX M-dispatch,
  exact-role, tied-table, W8-preservation, provenance, and cleanup checks.

Two pre-gate startup attempts stopped inside an over-strict W8-derived internal
qmm/dequant numerical check (1.02% on down, then 6.49% on fused gate/up).
Neither reached `candidate_ready` or produced a quality/product verdict.
The final validation checks the exact 4-bit packed-word shape, group-64
scale/bias shape, finite public qmm execution, installed M=1 dispatch, and
bit-identical M>1 BF16 branch; fidelity remains the sacred end-to-end gate's
job. Both startup transcripts are retained under `evidence/`.

## Verification

### Smoke and focused tests

- Pre-edit `python -m omoe.smoke`: **SMOKE PASS**.
- Smoke after every edit batch, including the final verdict-only edit:
  **SMOKE PASS**.
- Final focused test:
  `flock /tmp/ane-m1pro-metal.lock python -m pytest -q
  tests/test_mlx_candidate_w4_mlp.py`: **3 passed**.
- `git diff --check`: PASS.

### Fresh accepted-default baseline

Variant `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`:

- main: **127/128** (99.219%), PASS.
- sequential B4: **64/64** (100%), PASS.
- split-prefill: **2/2**, PASS.
- Paris: PASS, text `The capital of France is **Paris**.`
- timing samples, ms/token:
  `[12.524611, 12.531833, 12.605267, 12.574978, 12.542680]`.
- median: **12.542680 ms/token**, 79.728 token/s.
- peak memory: **2,457,325,436 bytes**.

### Candidate positive gate

Variant `w4-mlp`:

- main: **117/128** (91.406%), **FAIL**; movement **-10 tokens**.
- sequential B4: **54/64** (84.375%), **FAIL**; movement **-10 tokens**.
- split-prefill: **2/2**, unchanged PASS.
- Paris: unchanged PASS, text `The capital of France is **Paris**.`
- timing samples, ms/token:
  `[11.966423, 11.857451, 12.040932, 11.994603, 12.060745]`.
- median: **11.994603 ms/token**, 83.371 token/s.

The timing is not the authoritative same-process product A/B and cannot support
a speed claim. Its unpaired ratio versus baseline is about 0.9563, itself above
the 0.950 product bar, but quality already ended the experiment.

### Exact negative control

The contract command on the accepted default produced:

- negative teacher-forced: **0/128**.
- negative batch: **0/64**.
- `CONTROL PASS`: both deliberately rolled paths were convicted.

### Product and graduation

- `omoe.bench_mlx_product_ab`: **NOT RUN — forbidden after quality failure**.
- Headline product B/A, six block effects, CV, and arm medians:
  **not measured**.
- Native W4 variant spec/default flip: **not performed**.
- Final native-default gate: **not applicable**.

## Residency disclosure

The candidate replaced the accepted W8 packed MLP twins with W4 while retaining
the BF16 M>1 weights:

- accepted baseline peak: 2,457,325,436 bytes.
- W4 candidate peak: 2,325,204,860 bytes.
- observed candidate reduction: **132,120,576 bytes** (126.0 MiB).
- accepted active bytes after load: 1,514,705,448.
- candidate active bytes after load: 1,382,584,872.

This is disclosure only. It cannot rescue a failed quality gate.

## JUDGE and reopen condition

Judgment: **STOP / QUALITY_REJECT**, `default_on=false`,
`win_bar_met=false`. The product metric remains unmeasured, and no source
beyond the registered default-OFF attempt is eligible for native graduation.

The direction reopens only on owner-authorized evidence that a different W4
numerical mechanism at the same two roles, group 64, affine mode, and M=1 scope
recovers at least nine main agreements and nine B4 agreements—enough to reach
126/128 and 63/64—before any new product timing is admitted. A local W4 GEMV
speed result alone does not reopen it.

## Cost and artifacts

- Wall time: approximately 17 minutes from dispatch marker to committed STOP.
- Candidate cap: 1/1; product draws: 0/1 because the quality gate blocked it.
- Worker-owned source commit:
  `ae4924708375bb6f7e17cdae569dec1ca55ec753`.
- Runtime artifacts, intentionally untracked/ignored:
  `evidence/baseline-gate.txt`, `evidence/candidate-gate.txt`,
  `evidence/negative-control.txt`,
  `evidence/candidate-gate-install-failure.txt`, and
  `evidence/candidate-gate-install-failure-2.txt`.
- `evidence/w4-mlp-product-ab.json` does not exist because the benchmark was
  correctly not run.

TASK-DONE mlx-native-w4-mlp-product

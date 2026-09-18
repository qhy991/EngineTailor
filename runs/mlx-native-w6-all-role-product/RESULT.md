---
slug: mlx-native-w6-all-role-product
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: candidate quality main 127/128->122/128 and B4 64/64->62/64
metric_direction: lower
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Fixed native affine W6 on all seven M=1 weight roles was quality-rejected, so product timing and native graduation were not legal.
---

# RESULT — native affine W6 all-role product discriminator

## Verdict

**STOP / QUALITY_REJECT.** The sole fixed `w6-product` candidate failed the
pre-speed quality gate at main **122/128** and sequential B4 **62/64**, against
the required 126/128 and 63/64. Split-prefill remained 2/2 and Paris passed.
The exact selected-candidate negative control convicted 0/128 and 0/64, so the
judge was sound.

Per the frozen sequence, the authoritative product A/B was not run and there
is no headline product ratio. Native graduation and its final default-path
gate/control were also not run. `DEFAULT_MLX_VARIANT` remains
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`; the registered
`w6-product` attempt is default-OFF. The conditional Metal-native task remains
illegal.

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

`recipes/INDEX.md`, `EXPERIENCE.md`, and both task recipes were consulted before
implementation.

- `weight-only-w8-scoped-by-m-metal=HELD`: the candidate reused the accepted
  M=1 dispatch, public native-MLX affine pack/QMM machinery, fused gate/up
  orientation, compiled parity seams, and tied-table path. Its instruction to
  price every role with the gate was decisive: nominal byte savings did not
  override the observed quality failure.
- `decode-m1-gemv-vs-e2e-hbm=HELD`: archived isolated-role W6 medians were used
  only as an admission ceiling. The candidate gate's unpaired timing movement
  is likewise diagnostic only; the failed quality gate stopped the experiment
  before its sole complete-product discriminator.

No new recipe is drafted. This target-specific all-role quality rejection is
an outcome already captured by the runnable variant and reinforces the two
consulted recipes without adding a new transferable mechanism.

## EVIDENCE — bottleneck and authorized headroom

The `omoe-profiling` decision tree was applied at the task-authorized op-role
altitude. CUDA `nsys`/`ncu` are not applicable to Apple Metal, and TASK.md
forbids rerunning the archived host/device role timers.

The pre-registered calibrated evidence named the byte-addressable projection
bucket:

- real group-64 W8 projections: **4.086558811 ms/token**;
- nominal all-projection W8-to-W6 dispatch ceiling: **8.65%** against the
  locked 11.117 ms/token anchor;
- largest archived group-64 W8 roles: fused `gate_up`
  **1.635646 ms/token (14.33% of same-session wall)**, tied `lm_head`
  **1.163369 ms/token (10.19%)**, and `down_proj`
  **0.851837 ms/token (7.46%)**.

The archived raw W6 medians favored six of seven roles and summed to about
0.546 ms/token (4.8–4.9%), but every role failed its frozen stability test
(ratio CV 10.23–23.71% for the transformer roles and 17.24% for the table).
Those figures selected the one complete-product hypothesis; they did not
predict or decide its result.

## HYPOTHESIS

Falsifiable claim: replacing every accepted M=1 W8 projection with public
native-MLX affine W6—bits 6, group size 64—for q/k/v/o, fused gate/up,
down_proj, and the tied embedding/lm-head table would preserve main at least
126/128, B4 at least 63/64, split-prefill 2/2, and Paris, then reduce the sole
balanced complete-product ratio to at most 0.950 with every block negative and
population CV at most 3%.

The quality falsifier fired before product timing.

## TRY — one frozen candidate

Commit `30f14d77cf1966038bccc40e922b4c62fc1da1a7` contains only the three
worker-owned paths authorized by the source contract:

- `omoe/mlx_candidate_w6_product.py`: registered external candidate
  `w6-product`. It begins from the accepted `w8-lmhead` composition, then
  replaces all seven accepted M=1 packed roles with bits=6, group=64, affine
  W6. There are no bit/group/role/layer/threshold knobs.
- q/k/v/o, fused gate/up, and down W6 packs are made directly from the accepted
  lane's original BF16 checkpoint arrays. The exact tied BF16 array is retained
  before accepted W8 packaging releases its module attribute, then passed
  directly to `mlx.nn.QuantizedEmbedding.from_embedding`; W8 is never
  dequantized into a W6 source.
- Every transformer M>1 call executes the accepted BF16 projection. A scoped
  tied wrapper sends M>1 gather and `as_linear` to the original public BF16
  `Embedding`, and M=1 to the public W6 `QuantizedEmbedding`.
- All accepted W8 packed attributes are removed from the candidate's M=1
  execution roles. Install-time layout/provenance checks validate uint32
  six-bit packing, affine group-64 scale/bias shapes, finite public QMM,
  selected dispatch, tied-table module/configuration, and M>1 BF16 gather.
- `omoe/mlx_runner.py`: one external-registry entry; the native default is
  unchanged.
- `tests/test_mlx_candidate_w6_product.py`: fixed-contract, real MLX projection
  and fused gate/up M dispatch, tied gather/projection dispatch, all-seven-role
  provenance/W8-removal, registry, cleanup, and default-OFF checks.

The retained module-level `VERDICT` records the quality rejection and exact
reopen evidence.

## Verification

### Smoke and focused tests

- Pre-edit `python -m omoe.smoke`: **SMOKE PASS**.
- Smoke after the implementation edit and after the final VERDICT edit:
  **SMOKE PASS**.
- Final focused test:
  `flock /tmp/ane-m1pro-metal.lock python -m pytest -q
  tests/test_mlx_candidate_w6_product.py`: **5 passed**.
- `python -m orchestrate.task_contract TASK.md --strict`: PASS (v2).
- `git diff --check`: PASS before the worker-owned commit.

### Fresh accepted-default baseline

Exact command: `flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx`.
Variant `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`:

- main: **127/128** (99.219%), PASS;
- sequential B4: **64/64** (100%), PASS;
- split-prefill: **2/2**, PASS;
- Paris: PASS, text `The capital of France is **Paris**.`;
- timing samples, ms/token:
  `[12.722396, 12.512963, 12.481645, 12.746892, 12.854767]`;
- median: **12.722396 ms/token**, 78.602 token/s;
- active after load: **1,514,705,448 bytes**;
- peak memory: **2,457,325,436 bytes**;
- final authority: **GATE PASS**.

### Candidate positive gate

Variant `w6-product`:

- main: **122/128** (95.312%), **FAIL**; movement **−5 tokens**;
- sequential B4: **62/64** (96.875%), **FAIL**; movement **−2 tokens**;
- split-prefill: **2/2**, unchanged PASS;
- Paris: unchanged PASS, text `The capital of France is **Paris**.`;
- timing samples, ms/token:
  `[12.430333, 12.406710, 12.599141, 12.412027, 12.505802]`;
- median: **12.430333 ms/token**, 80.448 token/s;
- active after load: **1,676,874,280 bytes**;
- peak memory: **2,623,688,564 bytes**;
- final authority: **GATE FAIL**.

The unpaired gate-timing movement is about −2.30%. It is not the
same-process balanced product A/B, is below the 5% bar even as a diagnostic,
and cannot support a speed claim.

### Exact selected-candidate negative control

The contract command with `--candidate-variant w6-product --negative-control`
produced:

- negative teacher-forced: **0/128**;
- negative batch: **0/64**;
- `CONTROL PASS`: both deliberately rolled candidate paths were convicted.

### Product and graduation

- `omoe.bench_mlx_product_ab`: **NOT RUN — forbidden after quality failure**.
- Headline product B/A, six block effects, CV, and arm medians:
  **not measured**.
- Native W6 variant spec/default flip: **not performed**.
- Final native-default smoke/gate/control: **not applicable**; the final
  default-OFF source smoke passed.

## Residency disclosure

The candidate retains the BF16 sources required by every M>1 forward while
replacing all executable M=1 W8 packs with W6:

- accepted baseline active after load: 1,514,705,448 bytes;
- W6 candidate active after load: 1,676,874,280 bytes;
- observed active increase: **162,168,832 bytes**;
- accepted baseline peak: 2,457,325,436 bytes;
- W6 candidate peak: 2,623,688,564 bytes;
- observed peak increase: **166,363,128 bytes**.

This is disclosure only. It cannot rescue a failed quality gate.

## JUDGE and reopen condition

Judgment: **STOP / QUALITY_REJECT**, `default_on=false`,
`win_bar_met=false`. Product speed and stability remain unmeasured, and no
source beyond the registered default-OFF attempt is eligible for native
graduation.

The direction reopens only after an owner-authorized MLX/backend or hardware
precondition change that recovers at least four main agreements and one B4
agreement—enough to reach 126/128 and 63/64—at the identical bits=6,
group=64, affine, seven-role, M=1 scope before any new product draw. Nominal
bytes or isolated role timing alone do not reopen it.

## Cost and artifacts

- Wall time: approximately 13 minutes from dispatch marker to worker-owned
  commit.
- Candidate cap: 1/1.
- Product draws: 0/1 because the quality gate blocked the sole draw.
- Worker-owned source commit:
  `30f14d77cf1966038bccc40e922b4c62fc1da1a7`.
- Runtime artifacts, intentionally untracked/ignored:
  `evidence/pre-edit-smoke.txt`, `evidence/baseline-gate.txt`,
  `evidence/post-edit-smoke-1.txt`, `evidence/focused-tests-1.txt`,
  `evidence/candidate-gate.txt`, `evidence/negative-control.txt`,
  `evidence/final-smoke.txt`, and `evidence/focused-tests-final.txt`.
- `evidence/w6-product-ab.json` does not exist because the benchmark was
  correctly not run.

TASK-DONE mlx-native-w6-all-role-product

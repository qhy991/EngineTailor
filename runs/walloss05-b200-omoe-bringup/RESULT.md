---
slug: walloss05-b200-omoe-bringup
verdict: ENABLE
gate: PASS
gate_module: omoe.gate_walloss
precision: bf16
default_on: false
win_bar_met: true
stretch_win_bar_met: false
metric_name: e2e_action_chunk_ms
metric_direction: lower
metric_before: 666.8880789075047
metric_after: N/A
regressions: none
summary: "ENABLE/profile complete: exact Wall-OSS checkpoint and Wall-X source load, faithful continuous-action gate and negative control pass, median-5 B200 baseline recorded, and a 25,886-launch stage/kernel census identifies an 85.6% wall-vs-kernel gap. The one graph candidate is retained default-off as REJECTED after capture failed before numerical comparison."
recipe_outcomes: "iterative-denoise-graph-replay=DID_NOT_HOLD; fused-expert-glue-kernel-count-floor-sm87=HELD; adarms-modulation-table-precompute=NOT_APPLICABLE; per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE; sdpa-relerr-acceptance-bar-vla=HELD"
---

# Wall-OSS-0.5 / B200 OMoE bring-up

## Verdict

**ENABLE — exact model load, family gate, negative control, median-five baseline,
and stage/kernel profile are complete.**

The stretch optimization bar was not met. The one permitted bootstrap
candidate, fixed-shape action CUDA-graph replay, was selected from measured
headroom but rejected before numerical comparison because the official
executor is not stream-capture safe. It remains a named, default-off
`REJECTED` variant; the unsafe implementation body was removed.

This is an owner-review protected-infrastructure branch. It does not claim
automatic integration.

## Contract and legacy ambiguity

- Compiled contract mode/version: `legacy` / `0`.
- Exact target: wall-oss-0.5 revision
  `b7dc23a82dbf70a65859c9fdd596703234597028`, one NVIDIA B200 sm_100,
  B=1, `face_view` plus `right_wrist_view` at 448x448, action H=32/D=26,
  ten flow updates, BF16.
- Exact benchmark: `python -m omoe.bench_walloss`;
  `e2e_action_chunk_ms`, lower is better, five repeats, noise budget 2% or
  2 ms.
- Exact acceptance: `python -m omoe.gate_walloss`.
- Budget: one worker, at most eight hours and three candidates; ENABLE before
  stretch work. One candidate was attempted.
- ENABLE bar: exact load, `GATE PASS`, `CONTROL PASS`, median-five baseline,
  and stage/kernel census. **Met.**
- Stretch WIN bar: correctness-gated improvement of at least 5% over the
  frozen eager anchor. **Not met; no candidate latency is admissible.**

The legacy warning did not leave the target, benchmark, direction, repeats,
budget, or gate unknown. It left `change_class`, `source_change_paths`, and
`integration_policy` null/empty in `.task-contract.json`. Per the task
instruction, these were resolved from `TASK.md` as:

- change class: `protected_infrastructure`;
- source paths: the six `omoe/*walloss*.py` modules plus
  `orchestrate/guard.py` and `orchestrate/gate_registry.py`;
- integration: `owner_review`.

This ambiguity is recorded here as required; it did not change any workload or
acceptance parameter.

## Exact hardware, software, checkpoint, and source manifest

| Item | Observed value |
|---|---|
| GPU lease | `CUDA_VISIBLE_DEVICES=0` |
| GPU | NVIDIA B200, compute capability 10.0 (`sm_100`) |
| GPU memory | 191,490,555,904 bytes |
| Python | 3.10.20 |
| PyTorch | 2.10.0 / build `2.10.0+cu128` |
| CUDA reported by PyTorch | 12.8 |
| Transformers | 5.2.0 |
| FlashAttention | 2.8.3 |
| qwen-vl-utils | 0.0.11 |
| Triton | 3.6.0 |
| safetensors | 0.8.0 |
| torchdiffeq | 0.2.5 |
| Conda environment | `$HOME/walloss/conda-envs/wallx` |
| Checkpoint path | `$HOME/walloss/models/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| `config.json` SHA-256 | `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| `model.safetensors` size | 8,331,486,672 bytes |
| `model.safetensors` SHA-256 | `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| Safetensors census | 1,061 tensors: 687 BF16, 374 FP32 |
| Official Wall-X path | `$HOME/walloss/wall-x` |
| Official Wall-X commit | `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| TF32 | CUDA matmul `False`; cuDNN `False` |
| Attention backend | text/action: PyTorch SDPA; vision: FlashAttention-2 |
| Worker base | `8ddb7b40ef19cd883adff4100dd03fd82398dbe6` |
| Diagnostic commit retained | `4ab8f547133a518753d31a9e5eed54465259bd29` |
| Final worker source commit | `36a1bd1520429f944dedd1613c1d4b3d18ac321b` |

The exact Hugging Face tree contains 13 pinned files. The loader checks their
file sizes and metadata revision, the 1,061-entry safetensors header, the known
tied `lm_head` alias, normalizer replacement keys, and the official 3420→3456
vision-MLP padding exception. It fails closed on unexplained missing,
unexpected, shape, device, or dtype coverage.

The checkpoint/runtime confirms:

- 36 transformer layers, hidden size 2048, action hidden size 1024;
- two deterministic token-type experts rather than learned top-k routing;
- VL expert `2048 → 11008 → 2048`;
- action expert `1024 → 2048 → 1024`;
- per-layer action QKV `(2560,1024)`, O `(1024,2048)`,
  gate-up `(4096,1024)`, and down `(1024,2048)`;
- `mot_opt=true`, H=32, D=26, and an 11-point schedule implementing ten Euler
  updates.

### Environment repair and vendor policy

The environment manager repaired the initial Python-3.10 blocker with:

- facade:
  `$HOME/walloss/conda-envs/wallx/lib/python3.10/site-packages/tomllib.py`;
- backend: already-installed `tomli 2.4.1`;
- facade SHA-256:
  `9415ad9615e80da893e0261ea19feb88ab9f5487c0fc667a7e3eb956e2a7135d`.

The worker did not create or modify this facade. The repaired exact smoke
command passes.

The required `scripts/probe_vendor_env.py --require` manifest is preserved at
`runs/walloss05-b200-omoe-bringup/vendor-env.md`. Its generic tip probe still
reports missing FlashInfer, DeepGEMM, sgl-kernel/SGLang, and FA4 CuTe. No
package was installed or upgraded. Per the manager continuation instruction,
bring-up proceeded on the official Wall-X path, whose actually selected
dependencies are present: PyTorch SDPA for text/action and FlashAttention
2.8.3 for vision. No vendor deepening or stock site-package edit was made.
This handling follows the provenance rules in
`docs/library-source-fusion.md` and records the exact
`scripts/probe_vendor_env.py` output rather than hiding the generic-probe
failure.

## Oracle and candidate execution paths

### Frozen oracle

`WallOSSModel.forward`:

1. resets Python, NumPy, CPU Torch, and leased-device CUDA RNG to seed 0;
2. calls the official public
   `Qwen2_5_VLMoEForAction.generate_flow_action`;
3. uses the official final unnormalizer;
4. recovers normalized actions through the official normalizer for the family
   comparison;
5. enforces finite tensor shape `(1,32,26)`.

The external Wall-X model and checkpoint are the reference; neither was
modified.

### Faithful candidate and negative control

`official_eager` separately dispatches the official private
prepare → execute → finalize stages under the same `torch.no_grad` contract.
It includes the same final unnormalize/re-normalize work as the oracle.

The negative control shallow-copies the prepared context and truncates the
11-point schedule to ten points. This executes nine rather than ten Euler
updates without mutating live weights, model state, oracle inputs, or the
original context.

### Rejected graph variant

`cuda_graph_replay` remains in `CANDIDATE_VARIANTS` with a one-block VERDICT
docstring. It is not the default and now raises a clear rejected-variant error;
no capture monkeypatch remains.

## Final correctness evidence

Final cleaned-source command:

```text
python -m omoe.gate_walloss
```

Result:

| Check | Result |
|---|---:|
| Oracle normalized shape | `(1,32,26)` |
| Oracle action shape | `(1,32,26)` |
| Oracle finite | `True` |
| Oracle replay exact | `True` |
| Oracle normalized max abs delta | `0.000000e+00` |
| Oracle action max abs delta | `0.000000e+00` |
| Candidate normalized rel-L2 | `0.000000e+00` (bar `<=8e-3`) |
| Candidate cosine | `1.000000000` (bar `>=0.999`) |
| Candidate max abs delta | `0.000000e+00` |
| Terminal verdict | `GATE PASS` |

Final cleaned-source command:

```text
python -m omoe.gate_walloss --negative-control
```

Result:

| Negative-control check | Result |
|---|---:|
| Broken normalized rel-L2 | `2.173131e-01` |
| Broken cosine | `0.978192329` |
| Broken max abs delta | `3.762275e-01` |
| Faithful criterion | correctly rejected |
| Terminal verdict | `CONTROL PASS` |

The continuous-action bars were not weakened. The attention backend and TF32
settings are identical between oracle and candidate.

## Frozen eager baseline

Exact command:

```text
python -m omoe.bench_walloss
```

The interval starts with already-constructed model inputs and ends after the
final normalized GPU action output. Checkpoint load, tokenizer/processor input
construction, warmup, and first-use setup are excluded. Every sample is
synchronized.

| Sample | `e2e_action_chunk_ms` |
|---:|---:|
| 1 | 675.508334 |
| 2 | 672.628923 |
| 3 | 666.888079 |
| 4 | 649.730067 |
| 5 | 657.028465 |
| **Median** | **666.888079** |
| Min / max | 649.730067 / 675.508334 |

Output: finite float32 `(1,32,26)`. The five samples and full target manifest
are in `runs/walloss05-b200-omoe-bringup/bench_walloss.json`.

No candidate latency is reported: the graph candidate never reached the
correctness comparison, so timing it would be inadmissible.

## Stage and kernel profile

Exact tool:

```text
python -m omoe.profile_walloss
```

It performs one load, two complete warmups, an uninstrumented synchronized
median-of-three wall measurement, and one labeled CPU+CUDA Kineto pass. Kernel
durations are attributed to the innermost stage and role annotation by CUDA
launch correlation. Correlation coverage was 100%.

### Wall versus GPU busy

| Measurement | Value |
|---|---:|
| Wall samples | 672.124169, 686.482748, 684.920088 ms |
| Wall median | **684.920088 ms** |
| Summed CUDA kernel busy | **98.434181 ms** |
| Wall minus summed kernels | **586.485907 ms** |
| Gap share | **85.6284%** |
| Total CUDA kernel launches | **25,886** |
| Correlated launches | 25,886 / 25,886 |

This path is overwhelmingly **framework/launch-bound**, not compute-bound:
only 14.4% of synchronized wall is actual summed kernel execution. The suffix
repeats roughly 2,349 launches per flow step.

### Per-flow-step census

Step 0 intentionally includes VL prefix processing, KV creation, and the first
action update. Steps 1–9 reuse prefix KV.

| Flow step | Labeled GPU busy (ms) | Launches |
|---:|---:|---:|
| 0 | 16.541910 | 3,296 |
| 1 | 8.051879 | 2,349 |
| 2 | 7.979325 | 2,349 |
| 3 | 8.041171 | 2,349 |
| 4 | 8.002905 | 2,349 |
| 5 | 8.045577 | 2,349 |
| 6 | 8.014013 | 2,349 |
| 7 | 8.045070 | 2,349 |
| 8 | 8.023722 | 2,349 |
| 9 | 8.041959 | 2,349 |

Additional labeled stages:

| Stage | GPU busy (ms) | Launches |
|---|---:|---:|
| Vision / FlashAttention-2 path | 8.481183 | 1,110 |
| Unnested action-execute glue | 0.948443 | 274 |
| Prepare inputs outside nested vision/step labels | 0.156926 | 40 |
| Postfix setup | 0.033889 | 13 |
| Final unnormalization | 0.008736 | 4 |

### Action-role attribution

| Role | GPU busy (ms) | Launches | Busy share |
|---|---:|---:|---:|
| Unattributed transformer/glue | 58.357860 | 16,436 | 59.29% |
| SDPA attention core | 16.011531 | 2,160 | 16.27% |
| Ordinary action RMSNorm | 15.981881 | 5,840 | 16.24% |
| Action MLP down | 2.157075 | 360 | 2.19% |
| Action attention O projection | 2.154403 | 360 | 2.19% |
| Action MLP gate-up | 1.824386 | 360 | 1.85% |
| Action attention QKV | 1.680998 | 360 | 1.71% |
| Action output projection | 0.266047 | 10 | 0.27% |

The profiler discovered exactly 36 action QKV, O, gate-up, and down module
sites plus 73 ordinary action RMSNorm sites.

### Top 20 kernels by summed GPU time

Long templated ATen names are shortened below without changing their
distinguishing operation; full names are in the JSON and 72 MiB trace.

| Rank | Kernel / distinguishing trace name | GPU ms | Count |
|---:|---|---:|---:|
| 1 | ATen BF16 direct-copy elementwise | 16.339110 | 4,798 |
| 2 | `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | 12.185557 | 360 |
| 3 | ATen BF16 fill vector kernel | 6.069833 | 3,611 |
| 4 | ATen FP32 mean reduction | 4.931260 | 868 |
| 5 | ATen FP32 multiply elementwise | 4.827042 | 1,692 |
| 6 | `nvjet_tst_8x64_64x16_4x1_v_bz_TNN` | 4.311478 | 720 |
| 7 | CUB single-tile radix sort | 4.100520 | 370 |
| 8 | ATen FP32 direct-copy elementwise | 3.537221 | 803 |
| 9 | ATen unrolled FP32 copy/cast | 3.254486 | 871 |
| 10 | ATen `CatArrayBatchedCopy` | 2.834710 | 720 |
| 11 | ATen BF16 SiLU elementwise | 2.554111 | 428 |
| 12 | ATen BF16 multiply elementwise | 2.298905 | 428 |
| 13 | `wallx_cuda_permute::moe_recover_topK_kernel` | 2.279332 | 1,090 |
| 14 | ATen BF16 copy vector kernel | 2.065251 | 963 |
| 15 | `nvjet_tst_64x16_64x16_2x2_2cta_v_bz_TNT` | 1.824386 | 360 |
| 16 | ATen FP32 `pow_tensor_scalar` | 1.816337 | 868 |
| 17 | ATen FP32 `rsqrt` | 1.699927 | 868 |
| 18 | `nvjet_tst_64x16_64x16_2x2_2cta_v_bz_bias_TNT` | 1.680998 | 360 |
| 19 | ATen BF16 add vector kernel | 1.649755 | 784 |
| 20 | ATen FP32 in-place add vector kernel | 1.605817 | 871 |

Artifacts:

- `runs/walloss05-b200-omoe-bringup/profile_walloss.json`
- `runs/walloss05-b200-omoe-bringup/profile_walloss_trace.json`
- `runs/walloss05-b200-omoe-bringup/profile-walloss.log`

## MEMORY → EVIDENCE → HYPOTHESIS → TRY → JUDGE

### MEMORY

The five required recipes and `EXPERIENCE.md` were consulted before selecting
a lever. Standard top-k grouped-MoE routing was skipped: Wall uses
deterministic token types and unequal expert dimensions.

### EVIDENCE

The measured facts selecting the candidate were:

- 684.920 ms wall versus 98.434 ms kernel busy;
- 586.486 ms / 85.6% wall gap;
- 25,886 launches total;
- approximately 2,349 launches for every repeated cached-prefix action step.

The top action roles are SDPA and ordinary RMSNorm, each about 16 ms of GPU
busy; the much larger immediate ceiling is launch/framework time.

### HYPOTHESIS

Falsifiable claim:

> Replaying the unchanged fixed H=32/D=26 ten-step action executor as one CUDA
> graph will collapse the measured launch stream and improve
> `e2e_action_chunk_ms` by at least 5%, while preserving exact output.

Acceptance conditions were capture success, family `GATE PASS`, and a
median-five improvement of at least 5% outside noise. Any capture failure,
gate failure, or smaller effect rejected the candidate.

### TRY

The named `cuda_graph_replay` variant reused official eager preparation and
finalization and attempted to capture the action executor.

1. The initial conservative guard incorrectly assumed an all-active DOF mask.
   The checkpoint uses a deterministic virtual-tail mask; the attempt failed
   closed before comparison.
2. After preserving the official masked branch, capture failed with
   `cudaErrorStreamCaptureUnsupported` at the official dynamic boolean gather:
   `hidden_states[ctx["flow_action_mask"]]`.
3. One bounded fixed-index lowering was tried. Capture still invalidated before
   numerical comparison.

Per manager direction, no broader monkeypatching was attempted.

### JUDGE

**REJECTED / default-off.** There is no admissible candidate performance
number, because the family gate never reached numerical comparison.

Review also found a first-call state hazard in the removed implementation:
`model._execute_flow_action(ctx)` rebinds `ctx["noisy_action"]` during capture,
while the saved input buffer refers to the original tensor. An immediate
`replay(ctx)` could therefore copy the captured final noisy action into the
initial buffer. Any reopened graph implementation must preserve every original
entry tensor reference, restore it before first replay, and audit all other
context rebindings. The unsafe implementation was removed rather than left
dormant.

Reopen graph replay only when Wall-X exposes a capture-safe fixed-index action
execution API (or a separately reviewed vendor pin does so), and when the
first-replay state audit proves original input buffers are restored. Then rerun
the family gate and median-five benchmark from scratch.

## Recipe outcomes

- `iterative-denoise-graph-replay`: **CONDITIONAL, rejected on current
  implementation.** Fixed shapes, device tensors, and very large launch
  headroom hold. The capture-safe-body precondition does not: official dynamic
  boolean indexing invalidates capture. This is the graph direction’s reopen
  trigger.
- `fused-expert-glue-kernel-count-floor-sm87`: **transfer headroom confirmed,
  not attempted here.** The sm_87 numeric floor does not transfer directly,
  but B200 profiling finds 5,840 ordinary action-RMSNorm launches and
  15.982 ms busy, plus large copy/fill/multiply launch populations. This
  justifies the separate RMSNorm/glue task.
- `adarms-modulation-table-precompute`: **precondition false.** The actual
  checkpoint has `use_adarms=False`, `adarms_cond_dim=None`, zero `.dense.*`
  tensors, and no `time_mlp_in/out`. Its 73 action norm sites are ordinary
  FP32-weight RMSNorms. `ActionProcessor.step` uses FP32 `w1 [1024,52]`,
  `w2 [1024,2048]`, and `w3 [1024,1024]` and returns `adarms_cond=None`.
  A modulation table would have nothing to replace.
- `per-call-orchestration-cache-fixed-contract`: **conditional, not tried.**
  The target is fixed, but isolated prepare/postfix GPU work is small and the
  one-candidate budget was spent on the much larger graph ceiling.
- `sdpa-relerr-acceptance-bar-vla`: **held.** The official SDPA backend stayed
  fixed; the continuous-action rel-L2/cosine bars caught the skipped-update
  fault and were not weakened.

No new recipe was added: the graph capture-safety condition and conditioned
norm precondition are already represented by the consulted recipes. The
target-specific transfer evidence is preserved in this RESULT and the runnable
variant VERDICT.

## Ranked next candidates

| Rank | Lever | Measured mechanism / expected scope | Correctness risk | Explicit stop condition |
|---:|---|---|---|---|
| 1 | Fuse ordinary action RMSNorm plus adjacent cast/residual/glue | 73 sites × 10 evaluations; 5,840 labeled launches, 15.982 ms busy; copy/mean/mul/pow/rsqrt kernels dominate the top census | Medium: FP32 norm semantics, BF16 casts, gating/residual order | Stop if op-role reachability is not proven, family gate exceeds rel-L2 `8e-3` or cosine `<0.999`, or median-five e2e gain is `<5%` |
| 2 | Capture-safe fixed-index action API, then graph replay | Theoretical wall gap 586.486 ms and 25,886 launches; requires an official/vendor capture-safe body | High integration/state-lifetime risk | Stop if dynamic allocation/indexing or host tensor truth tests remain, original entry buffers cannot be restored, gate fails, or e2e gain `<5%` |
| 3 | Fuse/cache deterministic MoE permute/copy glue | Direct-copy 16.339 ms/4,798 launches, radix sort 4.101 ms/370, recover kernel 2.279 ms/1,090 | Medium: token order, row map, and unequal expert widths | Stop if recovered role share is under 5%, permutation faithfulness is not exact, or family gate fails |
| 4 | Attention-core/backend deepening with the backend held constant in A/B | SDPA role 16.012 ms/2,160 launches; FMHA kernel 12.186 ms/360 | Medium/high continuous-action numeric risk | Stop if comparison changes attention semantics/backend, source-visible API is unavailable, or gate/e2e bar fails |

The first item is intentionally handed to the separately launched
profile-driven RMSNorm/glue task. A whole-36-layer persistent megakernel remains
a default skip because the action weights cannot reside on chip.

## Integrity, validation, and delivery

- Exact official fake inference succeeded before OMoE integration, producing a
  finite `(32,26)` action chunk.
- Final `python -m omoe.smoke`: `SMOKE PASS — everything imports and the op
  harness runs.`
- Final `python -m omoe.gate_walloss`: `GATE PASS`.
- Final `python -m omoe.gate_walloss --negative-control`: `CONTROL PASS`.
- `python orchestrate/verify_config.py .` reports
  `omoe.gate_walloss` / `bf16`.
- `git diff --check` passes.
- Wall-X tracked files were not modified. Its sole untracked compiled
  `_cuda_ext_bin...so` predates and is external to this task.
- Checkpoint files were not modified.
- No existing reference oracle, existing model family, stock site-package, or
  vendor source was edited.
- Worker-owned source is committed at
  `36a1bd1520429f944dedd1613c1d4b3d18ac321b`.
- The earlier empty diagnostic commit is preserved in history.
- `RESULT.md` and every `runs/**` measurement remain untracked/ignored and were
  not committed, moved, forced-added, or deleted.

TASK-DONE walloss05-b200-omoe-bringup

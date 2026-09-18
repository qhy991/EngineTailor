---
task_contract_version: 2
change_class: candidate
source_change_paths: "omoe/walloss_runtime.py,omoe/ops/walloss_rmsnorm.py"
integration_policy: automated
model: "x-square-robot/wall-oss-0.5 revision b7dc23a82dbf70a65859c9fdd596703234597028"
hardware: "1x NVIDIA B200 sm_100"
workload: "B=1, two 448x448 cameras, action horizon H=32, action dim D=26, 10 flow steps, checkpoint-native BF16, TF32 off"
primary_metric: "e2e_action_chunk_ms"
metric_direction: "lower"
benchmark_command: "python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-glue/bench_walloss_fused_rmsnorm.json"
benchmark_repeats: 5
noise_budget: "2% or 2 ms"
metric_level: "L2"
win_bar: ">=5% lower median e2e_action_chunk_ms than the same-run official eager baseline; archived anchor is 666.8880789075047 ms, so the anchor threshold is <=633.5436749621294 ms"
headroom_citation: "runs/walloss05-b200-omoe-bringup/evidence/profile_walloss.json: 25,886 launches/chunk, 684.920 ms wall versus 98.434 ms summed kernel busy (85.6% wall gap); ordinary action RMSNorm accounts for 5,840 launches and 15.982 ms GPU busy across 73 sites x 10 evaluations, while copy/mean/mul/pow/rsqrt kernels dominate the census"
budget_limit: "one worker, <=4h wall, <=2 RMSNorm/glue implementations; if no family-gate PASS candidate clears 5% e2e after two candidates, STOP and do not pivot to graph replay, attention, quantization, or MoE routing"
gate_module: "omoe.gate_walloss"
gate_command: "ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss"
precision: "bf16"
fp8_baseline_attr: ""
recipe_ids: "fused-expert-glue-kernel-count-floor-sm87,sdpa-relerr-acceptance-bar-vla"
---

# TASK: Wall-OSS-0.5 B200 — fuse ordinary action RMSNorm/glue

**Slug:** `walloss05-b200-rmsnorm-glue`  
**Role:** strict profile-driven optimization task consuming the completed
Wall-OSS ENABLE substrate. This is not another bring-up and must not reopen the
rejected whole-action CUDA Graph implementation.

## 1. Frozen target and measured starting point

- Official source:
  `$HOME/walloss/wall-x` at
  `6764e8f12f320819e86d5476b3ed68fb8f45b43c`.
- Checkpoint:
  `$HOME/walloss/models/wall-oss-0.5`,
  revision `b7dc23a82dbf70a65859c9fdd596703234597028`.
- Environment:
  `$HOME/walloss/conda-envs/wallx`.
- Hardware/workload are exactly the front-matter values. Use only the
  dispatch-leased physical GPU0.
- Archived official eager anchor:
  `[675.508334, 672.628923, 666.888079, 649.730067, 657.028465] ms`,
  median `666.888079 ms`.
- Re-run the official eager baseline once in this task before editing, using:

  ```bash
  python -m omoe.bench_walloss \
    --out runs/walloss05-b200-rmsnorm-glue/bench_walloss_baseline.json
  ```

The same-run baseline is the comparison authority. The archived number is a
cross-check, not permission to cherry-pick a favorable candidate run.

## 2. Acceptance authority

The sacred oracle remains `WallOSSModel.forward`, which calls the unmodified
official Wall-X public eager implementation. Do not edit it, the loader, gate,
benchmark, profiler, guard, registry, Wall-X checkout, checkpoint, or the
environment.

The candidate must be named exactly `fused_rmsnorm` and be separately dispatched
from `omoe/walloss_runtime.py`. Acceptance requires all of:

1. `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss`
   prints `GATE PASS` with normalized-action rel-L2 `<=8e-3`, cosine `>=0.999`,
   correct `(1,32,26)` shapes, and finite values.
2. `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control`
   prints `CONTROL PASS`. The candidate-only skipped-update control must remain
   convincingly rejected.
3. The exact front-matter benchmark runs two warmups and five synchronized
   samples, emits the declared JSON, and improves the same-run official eager
   median by at least 5%.
4. A candidate profile or launch census proves the fused implementation is
   actually reached at the intended 73 ordinary action-RMSNorm sites and
   materially reduces their launches. A registered-but-unreached kernel is a
   failure.

## 3. Allowed implementation boundary

Only these source paths may change:

```text
omoe/walloss_runtime.py
omoe/ops/walloss_rmsnorm.py
```

`omoe/ops/walloss_rmsnorm.py` may be added. Keep imports CPU-smoke-safe and lazy;
no CUDA initialization at module import. Candidate activation must be reversible
and isolated: temporarily replace only the unconditioned action-expert
`Qwen2RMSNorm` sites (`input_layernorms.1`,
`post_attention_layernorms.1`, and `model.norms.1`) during candidate execution,
then restore them in `finally`. Never alter weights or leave the official oracle
patched after a candidate call.

Preserve the official semantics:

- input is converted to FP32 before variance calculation;
- variance is `mean(x.pow(2), dim=-1, keepdim=True)`;
- epsilon is the module's exact `variance_epsilon`;
- the ordinary norm uses the module's FP32 weight;
- output returns to the original input dtype;
- no conditional/AdaRMS path is involved (`use_adarms=False` for this
  checkpoint).

## 4. Reuse-first candidate ladder

Try at most two implementations, cheapest first:

1. Reuse PyTorch's fused/native RMSNorm (`torch.nn.functional.rms_norm` or the
   narrowest equivalent public/native op) with explicit FP32 normalization and
   original output dtype. First microbenchmark it on live shapes and confirm
   launch reduction and output error before wiring the model.
2. Only if candidate 1 is not sufficiently fused or misses the e2e bar, add one
   small Triton/CUDA implementation specialized for the observed action widths
   (primarily hidden 1024) and layouts on sm_100. Accumulate in FP32, preserve
   the FP32 weight and BF16 output contract, and cover every live shape used by
   the 73 sites. Fail closed or fall back for anything outside the frozen
   contract.

Adjacent cast/multiply glue may be fused only when it is part of the exact
ordinary RMSNorm expression above. Do not change residual ordering, attention,
MLP, deterministic token routing, precision, or the action solver.

## 5. Required evidence and stop rules

Before implementation, read:

- `runs/walloss05-b200-omoe-bringup/RESULT.md`;
- `runs/walloss05-b200-omoe-bringup/evidence/profile_walloss.json`;
- `recipes/fused-expert-glue-kernel-count-floor-sm87.md`;
- `recipes/sdpa-relerr-acceptance-bar-vla.md`;
- `skills/omoe-profiling/SKILL.md`.

For each attempted implementation record:

- exact operator and module reachability;
- op-level max/relative error and launch count;
- family gate and negative-control verdict;
- all five e2e samples and median;
- before/after launch census for the RMSNorm role;
- a one-block `VERDICT` docstring in the named variant.

Stop immediately on non-finite output, wrong shape, gate failure that cannot be
fixed without changing the declared math, or mutation of the oracle/Wall-X.
Stop the task after two candidate implementations if the best gate-passing
median gain is below 5%. Do not pivot to CUDA Graph replay: that direction is
already retained as `REJECTED/default-off` because the official executor is not
capture-safe.

## 6. Finish

Run smoke after every edit and at the end. Commit only the two declared source
paths. Leave `RESULT.md` and `runs/**` uncommitted. The report must include the
same-run baseline, candidate samples, gate/control numbers, launch-count
evidence, environment/source/checkpoint manifest, recipe outcomes, and exact
commit hash. Finish with:

```text
TASK-DONE walloss05-b200-rmsnorm-glue
```

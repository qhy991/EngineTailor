---
task_contract_version: 2
change_class: candidate
source_change_paths: "omoe/walloss_runtime.py"
integration_policy: automated
model: "x-square-robot/wall-oss-0.5 revision b7dc23a82dbf70a65859c9fdd596703234597028"
hardware: "1x NVIDIA B200 sm_100"
workload: "B=1, two 448x448 cameras, action horizon H=32, action dim D=26, 10 flow steps, checkpoint-native BF16, TF32 off"
primary_metric: "e2e_action_chunk_ms"
metric_direction: "lower"
benchmark_command: "python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-wire-final/bench_walloss_fused_rmsnorm.json"
benchmark_repeats: 5
noise_budget: "2% or 2 ms"
metric_level: "L2"
win_bar: ">=5% lower median e2e_action_chunk_ms than the same-run official eager baseline; archived clean candidate evidence is 646.3455560151488 -> 603.2116119749844 ms (-6.67%)"
headroom_citation: "runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_baseline_clean.json and profile_walloss_fused_rmsnorm_clean.json: total launches 25,886 -> 22,236 and action RMSNorm launches 5,840 -> 2,190 across 73 sites x 10 evaluations"
budget_limit: "one worker, <=1h wall, exactly one runtime-wiring implementation using the reviewed main-branch helper; do not edit or replace the helper and do not pivot to Triton, graph replay, attention, quantization, or MoE routing"
gate_module: "omoe.gate_walloss"
gate_command: "ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss"
precision: "bf16"
fp8_baseline_attr: ""
recipe_ids: "fused-expert-glue-kernel-count-floor-sm87,sdpa-relerr-acceptance-bar-vla"
---

# TASK: Wall-OSS-0.5 B200 — final RMSNorm runtime wiring

**Slug:** `walloss05-b200-rmsnorm-wire-final`  
**Role:** clean post-infrastructure redispatch of the measured Wall-OSS
`fused_rmsnorm` win. The reviewed, default-off helper
`omoe/ops/walloss_rmsnorm.py` is already on main in commit `56679b1`; it is
trusted infrastructure for this task and must not be edited.

## 1. Why this redispatch exists

The preceding OMoE run `walloss05-b200-rmsnorm-glue` measured a valid candidate
win, but owner verification correctly rejected its original worker diff because
the worker also introduced a new `omoe/ops/` infrastructure file after
dispatch. The owner independently reviewed and landed that helper on main,
archived the complete first-run evidence under
`runs/walloss05-b200-rmsnorm-glue/`, and is now redispatching only the runtime
wiring from a base that already contains the helper.

This task must independently pass guard, smoke, family gate, negative control,
and the median-5 benchmark. Previous numbers are a replication target, not
acceptance authority.

## 2. Frozen target and baseline

- Wall-X source:
  `$HOME/walloss/wall-x` at
  `6764e8f12f320819e86d5476b3ed68fb8f45b43c`.
- Checkpoint:
  `$HOME/walloss/models/wall-oss-0.5`,
  revision `b7dc23a82dbf70a65859c9fdd596703234597028`.
- Environment:
  `$HOME/walloss/conda-envs/wallx`.
- Use only dispatch-leased physical GPU0.
- Before editing, run:

  ```bash
  python -m omoe.bench_walloss \
    --out runs/walloss05-b200-rmsnorm-wire-final/bench_walloss_baseline.json
  ```

The same-run baseline is the comparison authority.

## 3. Exact candidate wiring

Only `omoe/walloss_runtime.py` may change. Add the named
`fused_rmsnorm` candidate and register it without changing the default
`official_eager` path.

The candidate must:

1. prepare the official flow-action context exactly as `official_eager` does;
2. enter `omoe.ops.walloss_rmsnorm.fused_action_rmsnorms(model)` only around
   `_execute_flow_action(ctx)`;
3. restore the model before official finalization;
4. preserve the existing skipped-final-update negative-control behavior and
   return a path whose base name is exactly `fused_rmsnorm`;
5. leave the oracle, helper, loader, gate, benchmark, profiler, registry,
   Wall-X checkout, checkpoint, and environment untouched.

The previously reviewed runtime-only patch is visible in commit
`c757b74321fa8b7c2b7f525ea8e333e9c6831544`. Reuse its small
prepare/execute/finalize factoring if it still applies cleanly; do not
cherry-pick any infrastructure file or broaden the diff.

## 4. Acceptance authority

All of the following are mandatory:

1. `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss` prints
   `GATE PASS`, with rel-L2 `<=8e-3`, cosine `>=0.999`, finite values, and
   exact `(1,32,26)` shapes.
2. `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control`
   prints `CONTROL PASS`.
3. The exact front-matter benchmark emits five synchronized samples and
   improves the same-run baseline median by at least 5%.
4. Inspect the archived clean launch census and confirm the helper is reached
   at exactly 73 sites. A small clean reachability/launch check may be rerun,
   but do not edit profiler infrastructure.
5. `python -m omoe.smoke` passes before editing, after editing, and at finish.

## 5. Evidence and stop rules

Read:

- `runs/walloss05-b200-rmsnorm-glue/RESULT.md`;
- `runs/walloss05-b200-rmsnorm-glue/evidence/bench_walloss_baseline.json`;
- `runs/walloss05-b200-rmsnorm-glue/evidence/bench_walloss_fused_rmsnorm.json`;
- the clean baseline/candidate profile JSON files in that evidence directory;
- `recipes/fused-expert-glue-kernel-count-floor-sm87.md`;
- `recipes/sdpa-relerr-acceptance-bar-vla.md`;
- `skills/omoe-profiling/SKILL.md`.

Stop on a guard/oracle violation, non-finite or wrong-shaped output, gate
failure, negative-control failure, or median gain below 5%. Do not spend time
on a second implementation; this task only gives merge authority to the already
measured runtime wiring.

## 6. Finish

Commit only `omoe/walloss_runtime.py`. Leave `RESULT.md` and `runs/**`
uncommitted. Record the same-run samples, gate/control numbers, archived launch
census, environment/source/checkpoint manifest, recipe outcomes, and exact
commit hash. Finish with:

```text
TASK-DONE walloss05-b200-rmsnorm-wire-final
```

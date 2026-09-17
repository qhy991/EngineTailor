---
slug: walloss05-b200-rmsnorm-wire-final
verdict: WIN
gate: PASS
gate_module: omoe.gate_walloss
precision: bf16
default_on: false
win_bar_met: true
metric_name: e2e_action_chunk_ms
metric_direction: lower
metric_before: 595.2502898871899
metric_after: 543.1954599916935
summary: "Runtime-only fused_rmsnorm wiring swaps exactly the 73 ordinary action RMSNorm modules through the reviewed main-branch helper only around _execute_flow_action(ctx); gate/control pass, archived launch census shows RMSNorm launches 5,840->2,190 and total launches 25,886->22,236, and same-run median-5 e2e improves 595.250->543.195 ms (-8.75%)."
recipe_outcomes: "fused-expert-glue-kernel-count-floor-sm87=HELD;sdpa-relerr-acceptance-bar-vla=HELD"
---

# Wall-OSS-0.5 B200 RMSNorm runtime wiring

## Verdict

**WIN.** Candidate `fused_rmsnorm` passed the Wall-OSS continuous-action gate,
the skipped-final-update negative control, guard, smoke, and the exact
median-of-5 benchmark from `.task-contract.json`.

No second implementation was attempted. The contract allowed exactly one
runtime-wiring implementation using the reviewed helper.

## Contract

- `.task-contract.json`: v2, no warnings or legacy ambiguity.
- Target: `x-square-robot/wall-oss-0.5` revision
  `b7dc23a82dbf70a65859c9fdd596703234597028`, one NVIDIA B200 `sm_100`,
  B=1, two 448x448 cameras, H=32/D=26, 10 flow steps, BF16, TF32 off.
- Benchmark: `python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-wire-final/bench_walloss_fused_rmsnorm.json`.
- Acceptance: `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss`.
- Source path changed: `omoe/walloss_runtime.py` only.
- Source commit: `38b49b10759aaa68f3ba72ab9a0fa79f089c00a8`.

## Memory And Evidence

Consulted:

- `recipes/INDEX.md` and `EXPERIENCE.md`
- `runs/walloss05-b200-rmsnorm-glue/RESULT.md`
- `runs/walloss05-b200-rmsnorm-glue/evidence/bench_walloss_baseline.json`
- `runs/walloss05-b200-rmsnorm-glue/evidence/bench_walloss_fused_rmsnorm.json`
- `runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_baseline_clean.json`
- `runs/walloss05-b200-rmsnorm-glue/evidence/profile_walloss_fused_rmsnorm_clean.json`
- `recipes/fused-expert-glue-kernel-count-floor-sm87.md`
- `recipes/sdpa-relerr-acceptance-bar-vla.md`
- `.agents/skills/omoe-profiling/SKILL.md`
- `docs/library-source-fusion.md`
- `scripts/probe_vendor_env.py`

Archived clean pre-code profile named the target:

| Measurement | Value |
|---|---:|
| Wall median | 638.7834718916565 ms |
| Summed kernel busy | 98.56324800000066 ms |
| Wall gap | 540.2202238916559 ms / 84.57016307761985% |
| Total launches | 25,886 |
| `action.rmsnorm` | 16.016531999999934 ms / 5,840 launches |

Archived clean candidate profile:

| Measurement | Value |
|---|---:|
| Summed kernel busy | 88.86547800000044 ms |
| Total launches | 22,236 |
| `action.rmsnorm` | 6.7552679999999565 ms / 2,190 launches |
| Fused RMSNorm calls | 730 |
| Intended RMSNorm sites reached | 73 |

Top pre-code role was `unattributed` at 58.426108 ms / 16,436 launches; the
named actionable role for this task was `action.rmsnorm`, 16.25% of summed GPU
busy and 5,840 launches. Per `omoe-profiling`, this is sufficient op-role
evidence for a launch-count/runtime-wiring lever; nsys/ncu were not needed for
this already-profiled single helper wiring.

## Hypothesis

Temporarily replacing only the ordinary action-expert RMSNorm modules with the
reviewed public `torch.nn.functional.rms_norm` helper during
`_execute_flow_action(ctx)` will preserve the Wall-OSS continuous-output
acceptance bars while reducing enough repeated tiny RMSNorm kernels to clear
the >=5% median e2e bar.

## Implementation

`omoe/walloss_runtime.py` now:

- factors candidate prepare and finalize helpers from `official_eager`;
- adds `fused_rmsnorm`;
- enters `omoe.ops.walloss_rmsnorm.fused_action_rmsnorms(model)` only around
  `model._execute_flow_action(ctx)`;
- preserves the skipped-final-update negative-control path;
- registers the candidate under the exact base path `fused_rmsnorm`.

The reviewed helper `omoe/ops/walloss_rmsnorm.py`, oracle, loader, gate,
benchmark, profiler, registry, Wall-X checkout, checkpoint, and shared conda
environment were not edited.

## Correctness

Command:

```text
ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss
```

Result:

| Check | Value |
|---|---:|
| Candidate shape | `(1,32,26)` |
| Finite | true |
| rel-L2 | `7.173054e-04` |
| Cosine | `0.999999762` |
| Max abs | `1.307845e-03` |
| Verdict | `GATE PASS` |

Command:

```text
ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control
```

Result:

| Check | Value |
|---|---:|
| Broken rel-L2 | `2.172822e-01` |
| Broken cosine | `0.978198886` |
| Broken max abs | `3.764390e-01` |
| Verdict | `CONTROL PASS` |

## E2E Benchmark

Official eager baseline:

```text
python -m omoe.bench_walloss --out runs/walloss05-b200-rmsnorm-wire-final/bench_walloss_baseline.json
```

Samples: `622.0850779209286, 604.7703509684652, 565.1720049791038, 467.20873890444636, 595.2502898871899` ms.

Median: `595.2502898871899` ms.

Candidate:

```text
python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-wire-final/bench_walloss_fused_rmsnorm.json
```

Samples: `559.9676030687988, 512.4900119844824, 553.369949106127, 539.681846043095, 543.1954599916935` ms.

Median: `543.1954599916935` ms.

Improvement: `52.05482989549637` ms lower, `8.745032262875782%` lower.
The same-run 5% threshold was `<=565.4877753928304` ms, so the WIN bar is met.

## Recipe Outcomes

- `fused-expert-glue-kernel-count-floor-sm87`: **HELD.** The exact sm_87 graph
  floor precondition is not identical, but the transferable mechanism held:
  repeated tiny action-expert glue was kernel-count-heavy enough that replacing
  the RMSNorm chain moved e2e latency.
- `sdpa-relerr-acceptance-bar-vla`: **HELD.** This continuous-output task kept
  the rel-L2/cosine bars unchanged; the candidate passed, and the negative
  control still convicted.

No new recipe was added. This redispatch reproduced a known target-specific
wiring with no new general mechanism beyond the existing recipes.

## Environment And Policy

| Item | Value |
|---|---|
| GPU lease | `.gpu-lease` = `0` |
| GPU | NVIDIA B200, `sm_100`, 191490555904 bytes |
| Python | 3.10.20 |
| PyTorch | 2.10.0+cu128 |
| CUDA | 12.8 |
| Wall-X commit | `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Attention backend | text/action=PyTorch SDPA; vision=FlashAttention-2 |
| TF32 | matmul=false, cudnn=false |
| Source commit | `38b49b10759aaa68f3ba72ab9a0fa79f089c00a8` |

No package was installed or upgraded. No stock `site-packages` or `vendor/`
source was edited. The implementation uses reviewed in-repo infrastructure and
public PyTorch API reuse, consistent with `docs/library-source-fusion.md` and
the policy encoded by `scripts/probe_vendor_env.py`.

## Validation

- `python -m omoe.smoke`: PASS before edits.
- `python -m omoe.smoke`: PASS after runtime wiring edit.
- `python -m omoe.smoke`: PASS at finish after VERDICT docstring update.
- `python orchestrate/guard.py task/walloss05-b200-rmsnorm-wire-final --worktree . --warnings-as-errors`: PASS.
- `git diff --check`: PASS.
- `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss`: GATE PASS.
- `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control`: CONTROL PASS.
- Canonical median-5 candidate benchmark: WIN, 543.195 ms.

## Cost

- Wall time: about 12 minutes from `.task-started` `2026-07-27T20:14:43Z` to source commit/report preparation.
- Candidates tried: 1.
- Acceptance gates: 2.

TASK-DONE walloss05-b200-rmsnorm-wire-final

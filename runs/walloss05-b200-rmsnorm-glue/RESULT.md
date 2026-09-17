---
slug: walloss05-b200-rmsnorm-glue
verdict: WIN
gate: PASS
gate_module: omoe.gate_walloss
precision: bf16
default_on: false
win_bar_met: true
metric_name: e2e_action_chunk_ms
metric_direction: lower
metric_before: 646.3455560151488
metric_after: 603.2116119749844
summary: "fused_rmsnorm swaps exactly the 73 ordinary action RMSNorm modules to public torch.nn.functional.rms_norm during candidate execution only; gate/control pass, RMSNorm launches drop 5840->2190, total launches drop 25886->22236, and median-5 e2e improves 646.346->603.212 ms (-6.67%)."
recipe_outcomes: "fused-expert-glue-kernel-count-floor-sm87=HELD;sdpa-relerr-acceptance-bar-vla=HELD"
---

# Wall-OSS-0.5 B200 RMSNorm glue

## Verdict

**WIN.** Candidate `fused_rmsnorm` passed the Wall-OSS continuous-action gate and
cleared the 5% e2e bar against the same-run official eager baseline.

No second Triton/CUDA implementation was attempted. Candidate 1 met the
contract; spending the remaining budget would only add risk.

## Contract

- `.task-contract.json` mode/version: `v2` / `2`; no legacy warnings.
- Target: `x-square-robot/wall-oss-0.5` revision
  `b7dc23a82dbf70a65859c9fdd596703234597028`, one NVIDIA B200 `sm_100`,
  B=1, two 448x448 cameras, H=32/D=26, 10 flow steps, BF16, TF32 off.
- Benchmark: `python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-glue/bench_walloss_fused_rmsnorm.json`.
- Acceptance: `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss`.
- Negative control: `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control`.
- Source paths changed: `omoe/walloss_runtime.py`, `omoe/ops/walloss_rmsnorm.py`.

## Contamination Handling

The first task-local profile and RMSNorm microbench were contaminated by a
foreign `claude-lsh` GPU0 process that started after the same-run baseline.
Those artifacts are not used. A partially started gate was stopped and is not
used.

Final evidence was rerun only after parent PIDs `219710` and `219733` were gone
and GPU0 was compute-process-free on two checks 15 seconds apart. A later
foreign relaunch was also waited out before the candidate launch census.

Clean artifacts used below:

- `runs/walloss05-b200-rmsnorm-glue/rmsnorm_reachability_and_torch_fused_microbench_clean.json`
- `runs/walloss05-b200-rmsnorm-glue/profile_walloss_baseline_clean.json`
- `runs/walloss05-b200-rmsnorm-glue/profile_walloss_fused_rmsnorm_clean.json`
- `runs/walloss05-b200-rmsnorm-glue/bench_walloss_baseline.json`
- `runs/walloss05-b200-rmsnorm-glue/bench_walloss_fused_rmsnorm.json`

## Memory And Evidence

Consulted memory:

- `recipes/INDEX.md`
- `EXPERIENCE.md`
- `runs/walloss05-b200-omoe-bringup/RESULT.md`
- `runs/walloss05-b200-omoe-bringup/evidence/profile_walloss.json`
- `recipes/fused-expert-glue-kernel-count-floor-sm87.md`
- `recipes/sdpa-relerr-acceptance-bar-vla.md`
- `recipes/rmsnorm-fused-kernel-substitution.md`
- `skills/omoe-profiling/SKILL.md`
- `docs/library-source-fusion.md`
- `scripts/probe_vendor_env.py`

Clean pre-code profile:

| Measurement | Value |
|---|---:|
| Wall median | 638.7834718916565 ms |
| Summed kernel busy | 98.56324800000066 ms |
| Wall gap | 540.2202238916558 ms / 84.6% |
| Total launches | 25,886 |
| `action.rmsnorm` | 16.016531999999934 ms / 5,840 launches |

Reachability and op filter:

| Item | Value |
|---|---:|
| Action RMSNorm modules | 73 |
| Calls per action chunk | 730 |
| Live shape | `[32,1024]`, stride `[2048,1]` |
| Input / weight dtype | BF16 / FP32 |
| Epsilon | `1e-6` |
| Cond / dense path | absent / regular RMSNorm only |
| Explicit formula vs public `F.rms_norm` | max abs 0.0, rel-L2 0.0 |
| One-call kernels | 8 -> 3 |
| One-call event median | 0.1096320003 -> 0.0542399995 ms |

Hypothesis:

> Replacing the ordinary action RMSNorm chain with public native RMSNorm will
> keep the continuous-action gate within rel-L2/cosine bars while reducing
> enough of the 5,840 RMSNorm launches to clear a 5% e2e latency win.

## Implementation

Added `omoe/ops/walloss_rmsnorm.py` with a CPU-import-safe
`TorchFusedActionRMSNorm` wrapper around `torch.nn.functional.rms_norm`.

The candidate:

- installs only `input_layernorms.1`, `post_attention_layernorms.1`, and
  `model.norms.1` action expert sites;
- fails closed unless exactly 73 sites are present;
- preserves FP32 activation conversion, FP32 variance, exact epsilon, FP32
  weight, BF16 output dtype, and `(tensor, None)` return API;
- rejects any conditional/AdaRMS call;
- restores the original modules in `finally`;
- leaves `WallOSSModel.forward`, Wall-X, the checkpoint, loaders, gate, and
  benchmark untouched.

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
python -m omoe.bench_walloss --out runs/walloss05-b200-rmsnorm-glue/bench_walloss_baseline.json
```

Samples: `677.105646, 670.396330, 642.376989, 646.345556, 644.641289` ms.

Median: `646.3455560151488` ms.

Candidate:

```text
python -m omoe.bench_walloss --candidate --variant fused_rmsnorm --out runs/walloss05-b200-rmsnorm-glue/bench_walloss_fused_rmsnorm.json
```

Samples: `612.031749, 625.127684, 595.439598, 603.211612, 591.645452` ms.

Median: `603.2116119749844` ms.

Improvement: `43.13394404016435` ms lower, `6.67%` lower. The same-run 5%
threshold was `<=614.0282782143914` ms, so the WIN bar is met.

## Launch Census

Clean baseline profile:

| Role | GPU ms | Launches |
|---|---:|---:|
| Total | 98.563248 | 25,886 |
| `action.rmsnorm` | 16.016532 | 5,840 |

Clean candidate profile:

| Role | GPU ms | Launches |
|---|---:|---:|
| Total | 88.865478 | 22,236 |
| `action.rmsnorm` | 6.755268 | 2,190 |

The candidate reached all 73 intended sites and recorded 730 fused RMSNorm calls
in the profiled action chunk.

## Recipe Outcomes

- `fused-expert-glue-kernel-count-floor-sm87`: **HELD.** The exact sm_87 graph
  floor does not transfer, but the ranked target was correct: tiny repeated
  action-expert glue, especially RMSNorm, was kernel-count-bound enough for a
  fused/native substitution to clear the e2e bar.
- `sdpa-relerr-acceptance-bar-vla`: **HELD.** The continuous-action rel-L2 and
  cosine bars were not weakened; the candidate passed them and the skipped-step
  negative control remained convicted.
- `rmsnorm-fused-kernel-substitution`: **RELATED TRANSFER.** The broad RMSNorm
  fusion lesson held, but its existing preconditions mention FlashInfer and
  graph decode. This task used public PyTorch native RMSNorm on the Wall-OSS
  eager action flow, so no recipe file was edited under the two-file source
  contract.

No new recipe was added. The mechanism is covered by existing RMSNorm/glue
recipes plus this target-specific RESULT.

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
| Source commit | `c757b74321fa8b7c2b7f525ea8e333e9c6831544` |

No package was installed or upgraded. No stock `site-packages`, vendor source,
Wall-X tracked file, checkpoint file, oracle, gate, benchmark, profiler, guard,
or registry was edited. The implementation uses public PyTorch API reuse, in
line with `docs/library-source-fusion.md` and the policy encoded by
`scripts/probe_vendor_env.py`.

## Validation

- `python -m omoe.smoke`: PASS before edits.
- `python -m omoe.smoke`: PASS after implementation.
- CPU-only swap sanity: PASS.
- `git diff --check`: PASS.
- `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss`: GATE PASS.
- `ANE_WALLOSS_VARIANT=fused_rmsnorm python -m omoe.gate_walloss --negative-control`: CONTROL PASS.
- Canonical median-5 candidate benchmark: WIN, 603.212 ms.

## Cost

- Wall time: about 34 minutes from `.task-started` `2026-07-27T19:34:59Z` to source commit/report preparation.
- Candidates tried: 1.
- Acceptance gates: 2 clean final runs (faithful + negative control); one contaminated/aborted gate excluded.

## Owner Verification Note

The owner-side guard correctly rejected the original worker diff because it
introduced a new `omoe/ops/` file after dispatch. The reviewed, default-off
helper was therefore separated and landed on main as infrastructure commit
`56679b1`. The candidate branch was rebased to `c757b74321fa8b7c2b7f525ea8e333e9c6831544`,
leaving only the runtime wiring as its source diff. Since this task's immutable
dispatch base still predates that infrastructure commit, this run is archived
as measurement evidence; final guard/gate merge authority belongs to a clean
post-infrastructure redispatch.

## Delivery

Worker-owned source committed:

```text
c757b74321fa8b7c2b7f525ea8e333e9c6831544 Add Wall-OSS fused RMSNorm candidate
```

`RESULT.md` and every `runs/**` measurement artifact remain untracked and were
not added, moved, forced-added, or deleted.

TASK-DONE walloss05-b200-rmsnorm-glue

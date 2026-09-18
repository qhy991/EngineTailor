---
slug: qwen3-4b-b200-serve-postg1-residual-profile
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: required qwen_g1_prefill=false serve-health attestation is unavailable on current tip
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;decode-retirement-overlap-device-feedback=NOT_APPLICABLE;sse-delivery-async-native-gil-decontention=HELD
summary: "Current tip passes smoke, gate, control, and PP/TG, but cannot emit the task-required qwen_g1_prefill=false health attestation because the archived QS5 STOP source was never merged; the c16 board and residual profile therefore have no valid denominator."
---

# RESULT — post-QS5 current-tip c16 residual profile

## Terminal verdict

**FAIL.** This is a task-contract failure, not a model-correctness or product
regression. The exact current-tip Qwen server reached ready state on the leased
B200 and attested every required live-path field except
`qwen_g1_prefill=false`: that key is absent from the current `/health` schema.
TASK.md explicitly makes a red serve attestation a FAIL condition, so no
benchmark sample was treated as valid and no throughput or residual-ceiling
claim is made.

The missing key is deterministic source state, not run noise:

- task base/current product tip was
  `aafb17721729016ad1dc15f541c32facd634b377`;
- archived QS5 source commit `0cb546d` is not an ancestor of current HEAD
  (`git merge-base --is-ancestor` exited 1);
- current `omoe/` contains no `QWEN_G1`, `qwen_g1_prefill`, or
  `use_qwen_g1` symbol;
- only the archived QS5 diff contains the selector and corresponding health
  field.

Therefore current tip does use the pre-QS5 eager Qwen path, but it cannot
produce the literal attestation required by this task. Treating a missing key
as `false`, runtime-modifying the app, or merging the archived STOP source would
weaken or violate the fixed measurement-only contract. No such workaround was
used.

## Five-step decision protocol

1. **Memory.** Read PHILOSOPHY, the v2 task contract, campaign objective/floor
   and metric contracts, all three required archived Qwen RESULTS, backlog cell
   state, and the three task recipes. The archived QS5 RESULT is faithful
   mechanism evidence but explicitly not a valid performance acceptance result.
2. **Evidence.** Baseline smoke/gate/control/PP-TG were green. A source/ancestry
   audit then proved the archived QS5 wiring is absent on current tip.
3. **Hypothesis.** Starting the exact server with
   `ANE_SERVE_QWEN_G1_PREFILL=0` would otherwise attest the current merged
   defaults, but `/health` would omit the required Qwen selector because no code
   reads or reports it.
4. **Try.** Started the exact task server on physical GPU 1, port 18172,
   capacity 16, max length 2048, BF16, and queried `/health` after graph capture.
5. **Judge.** The hypothesis was confirmed exactly: all other required fields
   matched, while `qwen_g1_prefill` was absent. TASK.md says attestation red
   means FAIL. A second board retry cannot change an immutable source schema, so
   it was not used to manufacture another identical failure.

Zero optimization candidates and zero product/default/vendor/dependency source
edits were made.

## Environment, lease, and baseline authorities

| Authority | Result |
|---|---|
| Dispatch lease | `CUDA_VISIBLE_DEVICES=1` only |
| Physical GPU | NVIDIA B200, UUID `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0` |
| Exclusivity | initial 4 MiB / 0%; arm start 0 MiB / 0%; post-shutdown and final 0 MiB / 0%; no compute-app rows |
| Task start / arm load | task start `2026-07-28T03:48:36Z`; arm `2026-07-28T04:03:31Z`; loadavg `40.79 / 41.43 / 41.65` |
| Environment | conda `sglang`; Python 3.12.13; torch 2.11.0+cu130; CUDA 13.0 |
| Vendor probe | PASS with all tip-critical packages present; FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15 |
| Baseline smoke | **SMOKE PASS** |
| Final smoke | **SMOKE PASS** |
| Baseline positive gate | **GATE PASS**, top-1 126/128 = 98.4%; all 8 stages PASS; graph decode 2.68 ms/token |
| Final positive gate | **GATE PASS**, top-1 126/128 = 98.4%; all 8 stages PASS; graph decode 2.68 ms/token |
| Calibrated negative control | **CONTROL PASS**; broken B=1 19/128, distinct B16 63/512, B64 294/2048, batched prefill 62/512 |
| PP/TG guardrail | green diagnostic values recorded below; source unchanged |

All GPU authorities above acquired
`/tmp/ane-b200-serve-c16-host.lock`. The final gate waited behind another
valid host-lock holder and then ran normally; it did not overlap another
serving authority.

### Required PP/TG command

The exact locked front-matter command completed:

| Row | Median | Five retained samples |
|---|---:|---|
| PP@4096 | 27.683167 ms | 25.304285, 25.693688, 27.683167, 27.770495, 27.923689 |
| PP@8192 | 62.167691 ms | 60.334840, 60.356764, 62.167691, 63.479474, 63.480431 |
| TG@4096 | 2.661001 ms/step | 2.659727, 2.660425, 2.661001, 2.661303, 2.662042 |
| TG@8192 | 2.807102 ms/step | 2.792975, 2.806663, 2.807102, 2.807890, 2.809350 |

This task changed no source, so these are control measurements rather than
before/after attribution.

## Literal serve-arm attempt

Server command:

```text
ANE_SERVE_QWEN_G1_PREFILL=0 python -m omoe.serve_openai \
  --arch qwen3 --host 127.0.0.1 --port 18172 \
  --capacity 16 --max-len 2048
```

Observed `/health`:

```json
{
  "status": "ok",
  "arch": "qwen3",
  "model": "Qwen3-4B",
  "mode": "cbatch",
  "capacity": 16,
  "serve_path": "batched_graph_decode",
  "sse_async_delivery": true,
  "batched_prefill": true,
  "retire_overlap": true,
  "attn_scale": true,
  "attn_scale_buckets": [256, 512, 1024, 2048],
  "pad_bucket": true,
  "pad_max_ratio": 2.0,
  "admit_groups": 0,
  "admit_groups_batched": 0,
  "admit_rows": 0,
  "admit_rows_batched": 0
}
```

The sole mismatch was:

```json
{
  "qwen_g1_prefill": {
    "observed": null,
    "expected": false,
    "present": false
  }
}
```

The server shut down through normal uvicorn shutdown and the leased GPU
returned to 0 MiB / 0%. Accuracy, serve-path probe, warmup, and the five
benchmark repetitions were not started after the mandatory health precondition
failed.

## Board, profile, ledger, and ceiling status

No trustworthy current-tip c16 denominator exists in this run:

- complete current-tip arms: **0 of 2**;
- retained client JSONs: **0 of 10**;
- metric before/after: **not available**;
- arm reproduction: **not available**.

The required altitude sequence (`omoe.profile`, relevant-shape `profile_ops`,
then the task-local served ledger) is defined to sit between the two valid serve
arms. It was not executed after the first arm failed its mandatory attestation.
Those diagnostics cannot repair or substitute for the missing product
denominator. `nsys` and `ncu` were not run.

Consequently none of the five residual classes can be conservatively sized:

| Residual class | Measured non-overlapped share | Realistic removable fraction | Recoverable c16 share |
|---|---:|---:|---:|
| G=1 eager prefill | unavailable | unavailable | unavailable |
| G>=2 uniform/padded prefill | unavailable | unavailable | unavailable |
| decode graph replay | unavailable | unavailable | unavailable |
| explicit synchronization | unavailable | unavailable | unavailable |
| host/GIL/stream idle or process isolation | unavailable | unavailable | unavailable |

No evidence-backed eligible consumer can be named from this failed run. This is
not a claim that the residual ceiling is below 5%; it is a refusal to infer a
ceiling without the task-required board and ledger.

## Recipe outcomes

- `prefill-bucket-graph-capture=NOT_APPLICABLE`: the recipe requires measured
  exposed G=1 eager-prefill wall and a repeatable bucket regime. The invalid arm
  prevented the served-wall measurement, so its QS7 precondition was not tested.
- `decode-retirement-overlap-device-feedback=NOT_APPLICABLE`: live health
  confirms retirement overlap is enabled, but no valid served ledger or
  conditional timeline was available to measure a fresh inter-graph idle gap.
- `sse-delivery-async-native-gil-decontention=HELD`: the required archived
  current-tip result already established this recipe on Qwen, and the live
  failed-arm health still truthfully attested
  `sse_async_delivery=true`. No new performance credit is claimed.

No new transferable lesson was produced: this is a dispatch/source-contract
mismatch, not an optimization mechanism.

## Files, source boundary, and cost

- Raw evidence:
  `runs/qwen3-4b-b200-serve-postg1-residual-profile/evidence/`.
- Key files:
  `source-state.md`, `vendor-env.md`, `arms/arm1/health-initial.json`,
  `arms/arm1/health-attestation.log`, `arms/arm1/server.log`,
  `logs/{smoke-baseline,smoke-final,gate-baseline,gate-final,gate-negative-control,pp-tg-baseline}.txt`.
- Untracked run helper:
  `evidence/attest_arm1.sh`; it only launches the exact server and validates
  health, and does not modify product semantics.
- Worker commit: `567c07c` is intentionally empty for this
  `change_class=measurement`, `integration_policy=archive_only` task.
- `git diff aafb177..567c07c --name-only`: empty.
- Root `RESULT.md` and all `runs/**` evidence remain uncommitted for supervisor
  archival.
- Cost: one worker session, one leased B200, zero candidates, roughly 30 minutes
  wall including host-lock queueing.

TASK-DONE qwen3-4b-b200-serve-postg1-residual-profile

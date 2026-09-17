---
slug: walloss05-thor-phase6-layout-glue-transfer
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 275.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-b200-layout-glue-tiny-grid=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;fixed-contract-vla-megagraph-ladder=NOT_APPLICABLE
direction_id: thor-layout-glue-transfer
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The mandated host venv lacks flash_attn, so both the layout-OFF faithful gate and negative control failed before model construction and the imported candidate could not be requalified on Thor.
direction_evidence: RESULT.md
direction_reopen_trigger: Re-run only after the owner supplies an immutable, qualified SM110 FlashAttention runtime in the mandated venv or explicitly restores the previously qualified container boundary.
summary: Host-venv runtime admission failed before model construction; no Thor layout-glue correctness or latency verdict is claimed.
---

# RESULT — Thor certified identity layout-glue transfer

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The required layout-OFF faithful
gate failed before model construction because the mandated immutable Wall-X
venv has no `flash_attn` module. The immediately following negative control
failed at the same import boundary, before it could exercise or convict the
candidate.

The task forbids package installation, shared-venv mutation, external Wall-X
changes, a replacement layout algorithm, or a runtime substitution. Therefore
the exact imported candidate never reached model execution. No source/child
census, dependency-closed projection, candidate-on gate, benchmark, paired
A/B, or `e2e_action_chunk_ms` value exists, and the `275.0 ms` SLA is
untested. This is a runtime-admission failure, not evidence that the B200
layout mechanism does or does not transfer to Thor.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`,
   `AGENTS.md`, the complete campaign OBJECTIVE and PLAN, the B200-transfer
   reopen plan, accepted Thor SwiGLU result, independently verified pointwise
   STOP, current Thor causal profile, the B200 layout result, all three
   declared recipes, `recipes/INDEX.md`, relevant `EXPERIENCE.md` entries, and
   both required optimization skills plus their metric-to-hypothesis,
   PTX/SASS-audit, and minimal-experiment references.
2. **EVIDENCE** — Pre-edit smoke passed and the focused fixed-index/layout
   suite reported `53 passed`. The leased-device probe identified NVIDIA Thor
   `(11,0)`, Torch `2.12.0+cu130`, CUDA `13.0`, and
   `flash_attn_spec=None`. The exact layout-OFF gate and control then failed
   with `ModuleNotFoundError: No module named 'flash_attn'`.
3. **HYPOTHESIS** — If the mandated venv were dependency-complete, the
   already-merged source-only identity candidate could be admitted only after
   a fresh layout-OFF census proved a conservative fill/gather deletion above
   `max(2%,2 ms)`. The B200 milliseconds and the broad Thor direct-copy family
   were not treated as Thor headroom.
4. **TRY** — Ran only the required pre-edit source identity, smoke, focused
   tests, strict task-contract check, oracle guard, leased-GPU runtime probe,
   layout-OFF faithful gate, and layout-OFF negative control. No package,
   candidate, judge, benchmark, profile, checkpoint, Wall-X, or container
   mutation was attempted.
5. **JUDGE** — A red baseline gate is an explicit TASK `FAIL` condition.
   Because the model never constructed, proceeding to a source/child census,
   candidate-on execution, benchmark, or paired latency would manufacture
   evidence outside the configured runtime and acceptance contract.

## Frozen target and pre-edit identity

| Item | Observed |
|---|---|
| dispatch base | `8135210271045b95f27992ee5a3a39f886cf0bdf` |
| model / checkpoint | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, only `CUDA_VISIBLE_DEVICES=0` |
| Python / Torch / CUDA | Python 3.12.3 / `2.12.0+cu130` / `13.0` |
| candidate arm | `fixed_index_capture_native_gqa_swiglu`, layout ON only |
| fixed controls | pointwise, postfix compile, full-step compile, and vision compile OFF |

Pre-edit hashes:

| Source | SHA-256 |
|---|---|
| `vendor/walloss_fixed_index/__init__.py` | `b9a1b7bf8a720e033c6255c7599c9684b2e3ecb034ed4320d5e2454307a93020` |
| `vendor/walloss_fixed_index/layout_glue.py` | `52719aea0da6ea2e8b6005377303ea2f910d9f739062d2d4fa59600c90622683` |
| `vendor/walloss_prepared_inputs/executor.py` | `71be555ee0377f2aad26c625dc12a2abdee6e329b359930ad9ce50bab79557d2` |

The imported layout module resolved through `SourceFileLoader` to the
worktree `.py` source. Its generated CPython cache was current, and no
`.so`, `.cubin`, `.fatbin`, or `.ptx` exists in the layout candidate's vendor
trees. No architecture-specific binary or stale cache supplied this result.
Full command receipts are in
`evidence/preflight-runtime-failure.md`.

## Correctness authorities

With layout, pointwise, and all compile transfers explicitly OFF, the faithful
gate reported:

```text
GATE FAIL — ModuleNotFoundError: No module named 'flash_attn'
```

The required negative control reported:

```text
CONTROL FAIL — ModuleNotFoundError: No module named 'flash_attn'
```

Both commands held
`/home/wwxq/Projects/users/wangxiaojian/shared/thor-gpu.lock`, used the
mandated venv and host model/Wall-X paths, and exposed only GPU 0. The failure
preceded model construction, so neither output agreement nor control
conviction exists.

## Checks and disposition

| Check | Result |
|---|---|
| initial host-venv smoke | **SMOKE PASS** |
| focused fixed-index/layout/prepared suite | **53 passed** |
| strict compiled task contract | **PASS (v2)** |
| oracle/judge guard | **PASS** |
| layout-OFF faithful gate | **FAIL — missing `flash_attn`** |
| layout-OFF negative control | **FAIL — missing `flash_attn`** |
| current-tip source/child census | **not reached** |
| candidate-on gate/control/rollback | **not reached** |
| exact benchmark and paired A/B | **not reached; no metric claimed** |

The venv lacks `pytest`; the installed system test runner was used with the
venv's site-packages for the CPU-only focused suite. This preserved the
immutable-environment policy and introduced no runtime dependency.

## Recipe outcomes

- `walloss-b200-layout-glue-tiny-grid=NOT_APPLICABLE` — the recipe correctly
  requires live cold metadata, dependency-closed child deletion, and paired
  e2e judgment. Model construction failed before any of those Thor
  preconditions could be evaluated; the B200 result remains mechanism-only.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE` — its execution-not-
  flag-state discriminator could not run because the accepted path never
  loaded. No reachability claim is inferred from environment flags.
- `fixed-contract-vla-megagraph-ladder=NOT_APPLICABLE` — the task could not
  enter the already accepted fixed graph under the mandated runtime, so graph
  topology and replay behavior were not re-observed.

No recipe was updated: a missing runtime dependency is not a new optimization
mechanism or transferable layout precondition.

## Variant and authority

The existing `is_single_expert_identity` variant remains the previously merged
B200 implementation with its existing B200 `VERDICT` docstring. This worker
made no source change and did not create, tune, promote, reject, or delete a
variant. The Thor default remains unqualified by this task.

The prior B200 result is authoritative only for its B200 gate, child deletion,
and paired latency. This worker is authoritative only for the host-venv
runtime-admission failure and pre-edit CPU/source checks. The deterministic
supervisor retains independent guard, verification, archive, and campaign
direction authority.

TASK-DONE walloss05-thor-phase6-layout-glue-transfer

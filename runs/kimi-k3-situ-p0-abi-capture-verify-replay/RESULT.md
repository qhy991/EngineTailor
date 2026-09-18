---
slug: kimi-k3-situ-p0-abi-capture-verify-replay
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: abi_capture_independent_replay_complete
metric_direction: higher
metric_level: L2
cell: 17
gate_module: omoe.gate_kimi_k3_situ
precision: fp8
fp8_baseline_attr: kimi_k3_situ_mxfp4w_g32_mxfp8a_g128
recipe_outcomes: isolated-block-harness-reveals-jit-subprocess-deps=HELD;zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE
direction_id: k3-situ-d1-abi-capture
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At clean pinned SGLang 8d050dd, the exact closure, source/JIT identities, faithful gate, and control replay green, but all four K3 lab experiment ledgers remain zero-byte and freeze.json remains absent, so no real full-target prefill/decode capture or performance result exists."
direction_evidence: RESULT.md,runs/kimi-k3-situ-p0-abi-capture-verify-replay/archive-replay-audit.json,runs/kimi-k3-situ-p0-abi-capture-verify-replay/strict-task-contract.json,runs/kimi-k3-situ-p0-abi-capture-verify-replay/gate-faithful.json,runs/kimi-k3-situ-p0-abi-capture-verify-replay/gate-negative-control.json,runs/kimi-k3-situ-p0-abi-capture-verify-replay/focused-tests.log,runs/kimi-k3-situ-p0-abi-capture-verify-replay/lab-capture-tests.log,runs/kimi-k3-situ-p0-abi-capture-verify-replay/initial-smoke.log,runs/kimi-k3-situ-p0-abi-capture-verify-replay/final-smoke.log,runs/kimi-k3-situ-p0-abi-capture-verify-replay/final-tree-audit.json
direction_reopen_trigger: "Complete and content-bind the lab schema-v2/default-off capture adapter and CLI beyond the current recorder scaffold, then produce real validator-green prefill and decode rows with the exact request, topology, selected lane, expert zeros, and loaded JIT/binary/cubin identities."
summary: "Exact intake and independent SiTU gate replay passed; ABI authority remains sufficient for capture planning, while real full-target prefill/decode rows and any performance result remain absent."
---

# Kimi-K3 D1 ABI/capture verification replay

## Outcome

`STOP / TESTED_STOP / MEASURED_STOP`. The previously missing three-file
ecosystem closure is present and exact, strict contract verification passes,
the configured faithful gate passes, and its configured corruption control is
convicted. The archived source ABI/capture evidence remains applicable to its
claim ceiling. It is complete enough to prescribe the next manager-owned
capture step, but no real full-target prefill/decode rows or performance result
exists. No runtime, source, default, package, environment, recipe, or oracle was
changed.

The primary evidence SLA is therefore not complete:
`abi_capture_independent_replay_complete=false`, `win_bar_met=false`, and no
`WIN` or `ENABLE` is legal.

## Dispatch, closure, and contract evidence

- Branch/HEAD/base:
  `task/kimi-k3-situ-p0-abi-capture-verify-replay` /
  `e3842250e1188e427f7ab5b19a46783c630f42cd` / the same commit. Its direct
  parent is the required `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376`.
- Task SHA-256:
  `d5ed9a25d8222f73cedc1ed821d1c35595c0bf2b744f36d096c80b7f1f24a715`;
  compiled-contract SHA-256:
  `635da33a4da19d3e861cf6a2f7ad433b302507c65df4045c0a63e435940120ec`.
- The intake, broad snapshot, and review exist at dispatch and match both the
  TASK pins and canonical projection commit
  `47bb7a8ea105bb3b0d3fb84a56fe7c1837f3c67a`:
  `0c53793d7796dade5cc41a48116caa540355d18dfe35f3696f645bc7dd5111b2`,
  `4f15147e0f8500d71e45a2a3ce4a6189206cb6e9d73b6a87a1c3c7e5f3d529f9`,
  and `3a8501e7270195be178c536013d9800b7fae8700f71e9dfc1ed8daaec2755a56`.
- Strict verification against `TASK.md` and `.task-contract.json` passed. It
  transitively validated the canonical snapshot, pinned review evidence, every
  candidate disposition, `sglang-k3-pinned=admitted_for_trial`, and that only
  `sglang-k3-pinned` is selected by this task.
- The pinned interpreter is
  `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` (Python 3.12.3,
  PyTorch 2.11.0+cu130 at git `70d99e9`, CUDA 13.0). Exactly one leased device
  was visible: NVIDIA B200, compute capability 10.0,
  `CUDA_VISIBLE_DEVICES=0`, `ANE_CAMPAIGN_GPUS=0`.
  `ANE_MODEL_DIR`, `ANE_MODEL_REPO`, and `ANE_CONDA_ENV` were absent.
- Pinned SGLang is tracked-clean at
  `8d050dd880b8d176d6fa374f8663b6ee4560dc42`. All archived absolute
  source/JIT/binary bindings still exist and match, including the three SiTU
  TVM-FFI objects and DeepGEMM `_C.so`.

Structured checks and all observed hashes are in
`runs/kimi-k3-situ-p0-abi-capture-verify-replay/archive-replay-audit.json`;
runtime and Git preflight records are alongside it.

## Prior archive applicability

The immutable manager archive is
`$HOME/Agents-Native-Engine/runs/kimi-k3-situ-p0-abi-capture/`.
Its RESULT, ABI ledger, capture plan, source audit, gate/control logs, focused
tests, and provenance all matched their archived SHA-256 values. The original
worker gate/control were green, but the supervisor stopped before replay at
contract step 0 because the task worktree lacked the intake closure; that run
is scientific input, not independent verification.

The ABI evidence tiers remain unchanged:

| Lane | Rechecked evidence tier |
|---|---|
| Plain TVM-FFI/header-JIT SiTU | Direct operator ABI executed; dense BF16, row-strided BF16, and FP32-to-BF16 cases pass. |
| Marlin Triton W4A16 | Source-derived only; the historical HTTP smoke is not upgraded to per-call execution. |
| DeepGEMM masked W4A8 | Masked SiTU/MXFP8 postquant subentry executed; grouped GEMMs, packed production UE8M0 carrier, and real routing remain unexecuted. |
| FlashInfer private trtllm-gen | Source-derived/unavailable; no private cubin identity or empty behavior was executed. |

One archived sentence is now historical rather than current: the K3 lab has
advanced cleanly from `1caed13e` to its direct child `b20df001` and now accepts
explicit schema-v2 zero extents plus a tested opt-in/default-off capture
recorder. The replay did not repeat the old claim that every zero dimension is
still rejected. This child is not yet the archived plan's complete
content-bound `capture-situ` orchestration: no full request binding,
selector/state machine, complete expert histogram/topology, selected loaded
artifact/cubin manifest, or final capture manifest was found.

The decisive facts did not change: target SHA-256 remains `c47fd571...`, the
draft experiment remains unchanged, each of `workloads.jsonl`,
`commands.jsonl`, `measurements.jsonl`, and `artifacts.jsonl` is still zero
bytes with SHA-256 `e3b0c442...`, and `freeze.json` is absent. Thus no real
prefill/decode capture or performance evidence exists.

## Faithful gate and control

| Authority | Repeats | Result | Evidence |
|---|---:|---|---|
| Exact configured faithful gate | 1 | `GATE PASS` | Clean SGLang `8d050dd`, B200 cc 10.0; raw and structured logs preserved. |
| Exact configured negative control | 1 | `CONTROL PASS` | The deliberate `+2.0` corruption produced `passed=false`, `convicted=true`, max_abs `2.0`. |

Faithful rows reproduced the archived values:

- decode BF16: row stride 6144, max_abs/max_rel `0/0`;
- row-strided prefill BF16: row stride 6160, max_abs
  `0.0009765625`, max_rel `0.0043290043249726295`;
- FP32-to-BF16 decode: max_abs/max_rel `0/0`;
- masked postquant: activation group 128 remains distinct from MXFP4 weight
  group 32; `masked_m=[3,0,2,1]`, scale/dequant/input/invalid-row checks all
  pass, quant equality fraction `0.9998372395833334`, and the empty expert's
  output/scale sentinels remain untouched.

Initial and final `omoe.smoke` both passed. The focused K3 gate suite passed
5/5, including narrow invocation, CPU control, fail-closed wrong attribute,
target binding, and group-size separation. The current lab schema/capture suite
also passed 6/6. No latency, throughput, paired A/B, headroom, or profile number
is reported because the task explicitly permits none.

## Five-step decision protocol

1. **MEMORY:** Consulted `recipes/INDEX.md`, both declared recipes, repository
   experience, and the prior D1 archive. The archive—not a performance
   candidate—was the only target-specific evidence to replay.
2. **EVIDENCE:** Validated the exact closure, strict contract, runtime/source
   identities, every immutable ABI path/hash, current lab delta, empty real-row
   ledgers, one faithful gate, one external negative control, focused tests,
   and smoke. The profiling decision tree correctly stops before nsys/ncu:
   this is an archive-only authority replay with no performance headroom claim.
3. **HYPOTHESIS:** If the closure is now independently visible and the pinned
   ABI/artifact identities plus gate/control reproduce, the archived ABI/capture
   conclusion remains valid; any identity drift or newly populated real rows
   would falsify it.
4. **TRY:** Replayed the exact configured gate/control once each and ran the
   focused contract tests. No implementation or package trial was legal.
5. **JUDGE:** The hypothesis held. Closure and operator authority are green;
   real content-bound production rows remain absent. The lawful verdict is
   STOP with no default change or strategic merge.

## Recipe outcomes and runtime portfolio

- `isolated-block-harness-reveals-jit-subprocess-deps=HELD`: it raised the
  evidence bar from source presence/containing-path prose to the actual loaded
  JIT and binary hashes. Every cited artifact still matches. It does not imply
  any deploy-footprint removal.
- `zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE`: there is
  no `.contiguous()` deletion, `*_like` persistent allocation candidate, or
  runtime layout change in this read-only task. The independent zero-extent
  schema issue was not conflated with this recipe.

No `Op.variants` entry, implementation, or `VERDICT` docstring applies. No new
recipe was added.

## Delivery boundary and reopen condition

`HEAD` remains exactly `.task-base`. Tracked and index diffs are empty; all
runtime evidence plus this RESULT remain uncommitted for supervisor archival.
There are no worker-owned code changes to commit.

Reopen only after the lab's schema-v2/default-off capture path is completed and
content-bound beyond its current recorder scaffold, and a real full-target
request yields validator-green prefill and decode rows with exact topology,
expert-zero semantics, selected lane, and loaded JIT/binary/cubin identities.

TASK-DONE kimi-k3-situ-p0-abi-capture-verify-replay

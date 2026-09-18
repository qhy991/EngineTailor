---
slug: kimi-k3-situ-p0-intake-projection-r3
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: registered_intake_closure_available_in_campaign_tip
metric_before: 0
metric_after: 1
metric_direction: higher
metric_level: L2
cell: 17
gate_module: omoe.gate_kimi_k3_situ
precision: fp8
fp8_baseline_attr: kimi_k3_situ_mxfp4w_g32_mxfp8a_g128
recipe_outcomes: none
direction_id: k3-situ-d0-intake-projection
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Restoring the three receipt-bound K3 intake blobs changes campaign-tip closure availability from 0 to 1 while the unchanged lease-bound K3 gate and corruption control remain green; this measures no performance.
direction_evidence: runs/kimi-k3-situ-p0-intake-projection-r3/02-contract-intake-closure.log,runs/kimi-k3-situ-p0-intake-projection-r3/04-faithful-gate.log,runs/kimi-k3-situ-p0-intake-projection-r3/05-negative-control.log,runs/kimi-k3-situ-p0-intake-projection-r3/06-focused-k3-situ-tests.log,runs/kimi-k3-situ-p0-intake-projection-r3/09-final-scope-and-hashes.log
summary: Exact registered K3 intake closure projected under the GPU-0 lease; the verifier prerequisite is present with unchanged gate/control behavior and no performance claim.
---

# Result

## Outcome

`ENABLE`. Worker commit `804051e68ad6414079dce12e5feb2d033b47644b`
adds exactly the registered three-file Kimi-K3 ecosystem intake closure. This is
durable control-plane input required for independent campaign-tip replay. It
changes no runtime, selector, default, gate, oracle, harness, dependency, or
performance behavior.

The contract metric moved from `0` (the three paths are absent from dispatch
base `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376`) to `1` (all three exact
receipt-authoritative blobs are present at HEAD). The task's scientific win bar
is intentionally not met because no performance experiment was authorized or
measured.

## Five-step decision protocol

1. **Memory:** `recipes/INDEX.md` and `EXPERIENCE.md` were skimmed for the K3
   SiTU/intake class. The contract assigns no recipes, no K3 runtime recipe
   applies to this metadata projection, and the prior intake-injection record
   reinforces keeping closure changes exact and path-bounded.
2. **Evidence:** supervisor events 89 and 93, the compiled contract, dispatch
   base, source receipt, hashes, and lease identify the missing registered
   intake closure—not a kernel—as the verifier prerequisite. Profiling was
   therefore neither relevant nor permitted.
3. **Hypothesis:** restoring the exact three blobs from receipt source commit
   `47bb7a8ea105bb3b0d3fb84a56fe7c1837f3c67a` would make closure availability
   `0 -> 1` without changing K3 runtime behavior. Any digest, extra-path,
   contract, gate, control, or focused-test failure would falsify it.
4. **Try:** used a path-bounded Git restore from `47bb7a8...` for only the three
   declared paths; no bytes were regenerated, normalized, or edited. Then ran
   strict closure checks, initial smoke, the configured gate/control pair,
   focused tests, and final smoke.
5. **Judge:** exact hashes, complete intake validation, compiled-contract and
   target/candidate/environment equality, smoke, faithful gate, sensitivity
   control, focused tests, and final three-path scope audit all passed. The
   prescribed conclusion is strategic `ENABLE` plus
   `TESTED_STOP / MEASURED_STOP`, not a scientific optimization win.

## Authority and environment

- `TASK.md` SHA-256 is
  `fc6227c8c69ae159812721dc817953545fee8f98a3b96de34b428a24862cb6d8`,
  equal to compiled `source_sha256`.
- `.task-contract.json` SHA-256 is
  `b575ebb4627d244ebad9440b2c929ad37b15ff19806fae780553cd580da3abf1`;
  `.task-base` SHA-256 is
  `e6408ab32419c93a9d3e2aefbb308e68c1967f18fd86e645e220e445ef58bf36`.
- `.base-source.json` SHA-256 is
  `ce5b5a8149e3a43526f1ab0d501af109a6728c6fc5681bf22ddbe6e65114158d`.
  Its source commit/tree and both manifest blobs resolve exactly.
- Initial HEAD equaled `.task-base` at
  `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376`; the tracked worktree and
  index were clean. Dispatch had materialized only the three allowed paths as
  untracked bytes, and the mandated receipt-source restore was still performed.
- The leased provider was physical GPU 0, UUID
  `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, NVIDIA B200 sm_100 with driver
  `610.43.02`; `CUDA_VISIBLE_DEVICES=0` throughout GPU work.
- Runtime was `$HOME/.venvs/omoe-flux-r2-runtime/bin/python`, Python
  3.12.3, PyTorch `2.11.0+cu130` at git revision
  `70d99e998b4955e0049d13a98d77ae1b14db1f45`, CUDA 13.0. Pinned SGLang
  imported from `$HOME/sglang-kimi-k3-pinned/python` and its clean
  repository was exactly
  `8d050dd880b8d176d6fa374f8663b6ee4560dc42`; DeepGEMM `0.1.4.post1` and
  sgl-kernel `0.4.4` imported from the immutable dependency store.
- `ANE_MODEL_DIR`, `ANE_MODEL_REPO`, and `ANE_CONDA_ENV` were absent. The
  compiled faithful, guardrail, and benchmark environments all equal exact
  `ANE_CAMPAIGN_GPUS=0`, `ANE_PREFILL_GEMM=fp8`, and pinned `PYTHONPATH`.
- `00-preflight.log` preserves a non-mutating metadata query that stopped when
  source-pinned SGLang had no installed distribution record. Follow-up identity
  logs handled that expected source-import case and proved all required imports;
  no package or environment was mutated.

## Exact projection

| Path | Final SHA-256 | Receipt blob |
|---|---|---|
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/intake.json` | `0c53793d7796dade5cc41a48116caa540355d18dfe35f3696f645bc7dd5111b2` | `627fd8992077f9fe66cb6d5ab1e47403898f1400` |
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/broad.json` | `4f15147e0f8500d71e45a2a3ce4a6189206cb6e9d73b6a87a1c3c7e5f3d529f9` | `5e627e2fca87bce07571f599c4f291013a5f9666` |
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/review.md` | `3a8501e7270195be178c536013d9800b7fae8700f71e9dfc1ed8daaec2755a56` | `8742b0c5f8591604f94b47d3c629ae9d3192a29a` |

Each final worktree file and blob is identical to the corresponding
receipt-source blob.

## Contract closure

Strict task compilation with `--check-compiled .task-contract.json` passed.
Direct optimization-intake validation passed canonical bytes, registered intake
hash, nested broad snapshot and review evidence, all six candidate decisions,
and artifact completeness.

- Intake target equals compiled-contract target: `moonshotai/Kimi-K3` revision
  `9f62e4e9fffbd0a83ddd60e1c209d828994b3569`, one `nvidia-b200`, pinned
  SGLang revision `8d050dd880b8d176d6fa374f8663b6ee4560dc42`.
- Admitted candidates equal the compiled set:
  `deepgemm-0.1.4-post1`, `pytorch-2.11`, `sglang-k3-pinned`, and
  `triton-3.6`.
- Selected candidate ids remain the contract-required empty set.

## Verification evidence

| Check | Result | Raw output |
|---|---|---|
| Dispatch state, identities, forbidden variables, and receipt hashes | PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/00-preflight.log`, `00b-runtime-identity.log`, `00c-memory-and-native-identity.log` |
| Receipt-bound restore and byte/blob equality | PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/01-restore-and-hashes.log`, `01b-indexed-restore-scope.log` |
| Strict compiled contract + complete intake/tuple/env equality | PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/02-contract-intake-closure.log` |
| Initial post-restore `python -m omoe.smoke` | SMOKE PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/03-initial-smoke.log` |
| Exact configured faithful K3 invocation | GATE PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/04-faithful-gate.log` |
| Exact configured corruption-control invocation | CONTROL PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/05-negative-control.log` |
| Focused `tests.test_gate_kimi_k3_situ` suite | 5/5 PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/06-focused-k3-situ-tests.log` |
| Final `python -m omoe.smoke` | SMOKE PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/07-final-smoke.log` |
| Commit, final hashes, receipt blobs, and scope | PASS | `runs/kimi-k3-situ-p0-intake-projection-r3/08-precommit-and-commit.log`, `09-final-scope-and-hashes.log` |

The configured standalone faithful gate and configured standalone negative
control were each run exactly once. The focused unit suite separately exercised
its CPU-only control and expected fail-closed wrong-attribute path; all five
tests passed.

## Scope and verdict

HEAD is exactly one commit ahead of dispatch base. The base-to-HEAD diff is
exactly the three declared ecosystem metadata paths (479 inserted lines), with
no extra path, staged change, or tracked worktree change. `RESULT.md` and all
`runs/**` evidence remain uncommitted for supervisor archival.

No latency, throughput, profiling, workload-row inference, kernel work,
selector change, vendor mutation, variant, or recipe was attempted. Therefore
the durable verifier prerequisite is `ENABLE` with `strategic_merge: true`,
while direction `k3-situ-d0-intake-projection` ends as
`TESTED_STOP / MEASURED_STOP` and makes no scientific optimization claim.

TASK-DONE kimi-k3-situ-p0-intake-projection-r3

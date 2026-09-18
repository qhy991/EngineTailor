---
slug: kimi-k3-situ-p0-intake-projection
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
direction_reason: Restoring the three receipt-bound K3 intake blobs changes campaign-tip closure availability from 0 to 1 while the unchanged K3 gate and corruption control remain green; this measures no performance.
direction_evidence: runs/kimi-k3-situ-p0-intake-projection/03-contract-closure.log,runs/kimi-k3-situ-p0-intake-projection/05-faithful-gate.log,runs/kimi-k3-situ-p0-intake-projection/06-negative-control.log,runs/kimi-k3-situ-p0-intake-projection/07-focused-k3-tests.log,runs/kimi-k3-situ-p0-intake-projection/11-postcommit-final-audit.log
summary: Exact registered K3 intake closure projected; the verifier prerequisite is present with unchanged gate/control behavior and no performance claim.
---

# Result

## Outcome

`ENABLE`. The exact three-file Kimi-K3 ecosystem intake closure is now present
in worker commit `fb5865603796be65b0e171c601fea1b3a78fb47f`. This is durable
control-plane input required for independent campaign-tip verification. It
changes no runtime, selector, default, gate, oracle, harness, dependency, or
performance behavior.

The contract metric moved from `0` (all three files absent at dispatch base) to
`1` (all three receipt-authoritative files present at HEAD). The task's
scientific win bar is intentionally not met because no performance experiment
was authorized or measured.

## Decision protocol

1. **Memory:** `TASK.md`, `.task-contract.json`, and supervisor event 89 identify
   the missing registered intake closure as the independent-verification
   prerequisite. The task assigns no recipes.
2. **Evidence:** dispatch base `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376`
   lacked all three paths; receipt source commit
   `47bb7a8ea105bb3b0d3fb84a56fe7c1837f3c67a` contained all three with the
   task-pinned hashes.
3. **Hypothesis:** restoring those exact blobs would make closure availability
   `0 -> 1` without changing K3 runtime behavior.
4. **Try:** used one path-bounded `git restore --source=47bb7a8... -- <three
   declared paths>`; no bytes were regenerated, normalized, or edited.
5. **Judge:** exact hashes, complete intake validation, compiled-contract
   equality, target/candidate equality, smoke, faithful gate, sensitivity
   control, focused tests, and final three-path scope audit all passed.

## Authority and preflight

- `TASK.md` SHA-256:
  `fdf3c02140badcbad8a340259cb74206bc6dcd76095344326d5f206bc74cc570`,
  equal to compiled `source_sha256`.
- `.task-contract.json` SHA-256:
  `43c0cdbfcfdc1afe0c95ee7107d2f908d86cab990745ea55b4d87c4b6147739e`.
- `.base-source.json` SHA-256:
  `ce5b5a8149e3a43526f1ab0d501af109a6728c6fc5681bf22ddbe6e65114158d`.
  Its source tree, exclusion-manifest blob, and path-manifest blob all resolve
  exactly as recorded.
- Initial HEAD equaled `.task-base` at `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376`;
  the tracked worktree and index were clean and the three target paths were
  absent.
- Runtime identity: `$HOME/.venvs/omoe-flux-r2-runtime/bin/python`
  (Python 3.12.3), PyTorch `2.11.0+cu130` at git revision
  `70d99e998b4955e0049d13a98d77ae1b14db1f45`, CUDA 13.0, driver
  610.43.02, NVIDIA B200 sm_100, physical GPU 0 only.
- Pinned SGLang was clean at
  `8d050dd880b8d176d6fa374f8663b6ee4560dc42`.
  `CUDA_VISIBLE_DEVICES=0` and `ANE_CAMPAIGN_GPUS=0`; `ANE_MODEL_DIR`,
  `ANE_MODEL_REPO`, and `ANE_CONDA_ENV` were unset.
- `01-preflight.log` preserves a non-mutating package-metadata query that
  stopped when source-pinned SGLang had no installed distribution record;
  `01b-runtime-identity.log` completed the same identity audit with that
  expected missing-metadata case handled explicitly. No environment mutation
  occurred.

## Exact projection

| Path | Final SHA-256 | Receipt blob |
|---|---|---|
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/intake.json` | `0c53793d7796dade5cc41a48116caa540355d18dfe35f3696f645bc7dd5111b2` | `627fd8992077f9fe66cb6d5ab1e47403898f1400` |
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/broad.json` | `4f15147e0f8500d71e45a2a3ce4a6189206cb6e9d73b6a87a1c3c7e5f3d529f9` | `5e627e2fca87bce07571f599c4f291013a5f9666` |
| `targets/kimi-k3-b200-sglang-situ-v2/ecosystem/review.md` | `3a8501e7270195be178c536013d9800b7fae8700f71e9dfc1ed8daaec2755a56` | `8742b0c5f8591604f94b47d3c629ae9d3192a29a` |

Each worktree file, HEAD blob, and receipt-source blob was compared again after
commit and is identical.

## Contract closure

Strict task compilation with `--check-compiled .task-contract.json` passed.
Direct optimization-intake validation passed canonical bytes, the registered
intake hash, the nested broad snapshot and review evidence, all six candidate
decisions, and artifact completeness.

- Intake target equals broad-snapshot target and compiled-contract target.
- Bound target remains `moonshotai/Kimi-K3` revision
  `9f62e4e9fffbd0a83ddd60e1c209d828994b3569` on one `nvidia-b200`, with
  pinned SGLang revision `8d050dd880b8d176d6fa374f8663b6ee4560dc42`.
- Admitted candidates equal the compiled set:
  `deepgemm-0.1.4-post1`, `pytorch-2.11`, `sglang-k3-pinned`, and
  `triton-3.6`.
- Selected candidate ids remain the contract-required empty set.

## Verification evidence

| Check | Result | Raw output |
|---|---|---|
| Pre-restore state, identities, receipt/source hashes | PASS | `runs/kimi-k3-situ-p0-intake-projection/01-preflight.log`, `01b-runtime-identity.log` |
| Restore byte/hash equality | PASS | `runs/kimi-k3-situ-p0-intake-projection/02-restore-and-hashes.log` |
| Strict compiled contract + complete intake/tuple equality | PASS | `runs/kimi-k3-situ-p0-intake-projection/03-contract-closure.log` |
| Initial `python -m omoe.smoke` | SMOKE PASS | `runs/kimi-k3-situ-p0-intake-projection/04-initial-smoke.log` |
| Exact configured faithful K3 invocation | GATE PASS | `runs/kimi-k3-situ-p0-intake-projection/05-faithful-gate.log` |
| Exact configured corruption-control invocation | CONTROL PASS | `runs/kimi-k3-situ-p0-intake-projection/06-negative-control.log` |
| Focused `tests.test_gate_kimi_k3_situ` suite | 5/5 PASS | `runs/kimi-k3-situ-p0-intake-projection/07-focused-k3-tests.log` |
| Final `python -m omoe.smoke` | SMOKE PASS | `runs/kimi-k3-situ-p0-intake-projection/08-final-smoke.log` |
| Stage, commit, final hashes, and scope | PASS | `runs/kimi-k3-situ-p0-intake-projection/09-precommit-scope.log`, `10-commit.log`, `11-postcommit-final-audit.log` |

The configured external faithful gate and configured external negative-control
commands were each run exactly once. The focused unit suite also exercised its
CPU-only control and expected fail-closed wrong-attribute path; all five tests
passed.

## Scope and verdict

HEAD is exactly one commit ahead of dispatch base. The base-to-HEAD diff is
exactly the three declared ecosystem metadata paths (479 inserted lines), with
no rename, extra path, staged change, or tracked worktree change. `RESULT.md`
and all `runs/**` evidence remain uncommitted for supervisor archival.

No latency, throughput, profiling, workload-row inference, kernel work,
selector change, vendor mutation, variant, or recipe was attempted. Therefore
the durable prerequisite is eligible as `ENABLE` with `strategic_merge: true`,
while direction `k3-situ-d0-intake-projection` ends as
`TESTED_STOP / MEASURED_STOP` and makes no scientific optimization claim.

TASK-DONE kimi-k3-situ-p0-intake-projection

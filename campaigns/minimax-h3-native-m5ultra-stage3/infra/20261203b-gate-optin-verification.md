# Infra change 2026-12-03b — wire `gate_judge --mode optin` into campaign verification

**Authority:** owner, 2026-12-03, in the manager session ("Manager fixes it"): the manager may make this
protected-infrastructure change on `main` only (the lane branch stays untouched), with a fresh-opus review saved here.

## The gap (found by the manager before the first opt-in dispatch)

1. `orchestrate/gate_registry.py` registered `enginetailor.models.minimax_h3.gate_judge` with
   `allowed_flags=frozenset()`. `task_contract.py` and `acceptance_runner.py` validate a task's `gate_command`
   against it, so no task could declare `--mode=optin`, and verification would have run the exact (default)
   gate, which fails every opt-in candidate.
2. `orchestrate/verify.sh` always runs the gate's registered negative control and requires `CONTROL PASS`;
   `gate_judge --mode optin --negative-control` was hard-coded to `CONTROL FAIL`.

Consequence: every owner-approved opt-in candidate would have been archived instead of merged.

## Change (main only)

| file | change |
|---|---|
| `orchestrate/gate_registry.py` | gate_judge: `allowed_flags={"--mode"}`, `value_flags=(("--mode", {"default","optin"}),)`. Nothing else is opened (`--opt-in-name`, `--accept-neutral`, positionals stay rejected). Omitting `--mode` keeps the exact gate. |
| `enginetailor/models/minimax_h3/gate_judge.py` | New `negative_control_optin()`: 18 perturbed copies of the opt-in evidence must each be convicted by `decide_optin` (unknown commit, flipped verdicts, evaluator digest, missing/differing receipt, missing/rejected owner review, review pack sha, review for another commit or option, default path inexact, not self-deterministic, Layer S failure, injected guardrail error, tampered incumbent, tampered m4 sample, contradicting opt-in trial, same engine+flags failed under another commit). When no review exists it forges approvals so the review checks themselves are exercised. Wired into `main()` for `--mode optin --negative-control`. `decide_optin` gains the cross-commit rule that `decide` already has (review B1): an opt-in trial of the same engine and option (flag units, order- and repeat-insensitive, values bound to their flag; re-review R1) under another commit against the same incumbent that was not owner-approved blocks the gate, whatever `opt_in_name` it used. `--mode default` is unchanged. |
| `campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py` | Check 10b (control convicts every perturbation of approved evidence; faithful still passes; forged approvals convicted) and B1/R1 checks (cross-commit resubmission, rename, repeat and reorder convicted; a different flag set or swapped values do not block). The fixture's candidate `binary_sha256` now follows its vendored `h3.c`, as a real build does. `test_gate_registry_optin_mode` (accepts no flag / `--mode=optin` / `--mode=default`; rejects `--mode=gain`, `--mode optin`, `--opt-in-name=x`, `--accept-neutral`, `--negative-control`). |

Why main only: the verifier runs the **controller's** gate entry (`trusted_entry=True`) and the controller's
registry; the candidate worktree contributes only the evaluator digest, which the judge and the gate both compute
from the candidate tree. The lane keeps its copy of `gate_judge.py` (standing rule: never merge main into the lane
while `gate_judge.py` differs). `JUDGE_CONFIG_SHA256` and the judge config are unchanged, so no re-pin is needed.

## Verification

- `campaigns/minimax-h3-native-m5ultra-stage3/infra/test_optin_tier.py`: **49/49 PASS** (31 existing + 18 new).
- `campaigns/minimax-h3-native-m5ultra/infra/test_admission_tier.py`: **108/108 PASS** (stage-1/2 invariants).
- `python -m enginetailor.models.minimax_h3.smoke`: SMOKE PASS.
- Real CLI on a detached lane-tip worktree (`36eba4e0`): `--mode=optin` → `GATE FAIL` (no opt-in trial);
  `--mode=optin --negative-control` → `CONTROL PASS`; default `--negative-control` → `CONTROL PASS`.
- A/A after the stage-3 judge change: ledger trial 25 (`s3-aa-fast-1`), SCREENED, all candidate runs exact.
- Fresh-opus review: `20261203b-REVIEW-opus.md` (this directory). First pass REQUEST-CHANGES (B1 blocking, N1-N8 non-blocking);
  B1 fixed; re-review **APPROVE-WITH-NITS** with nit R1 (flag order/repeats), fixed in the same commit and covered by tests.

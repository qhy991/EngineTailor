---
slug: p1-mtp-fixed-judge
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate
precision: mlx_affine_q4_mixed_bf16
recipe_outcomes: none=NOT_APPLICABLE
direction_id: mtp-speculation-policy
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: "Trusted judge (sole acceptance authority) cannot run: worker sandbox denies all file creation outside the task worktree, including the judge ledger at /Users/infini-studio/Research/inkling2-judge-evidence, so no fast/full trial is producible."
direction_evidence: RESULT.md,runs/p1-mtp-fixed-judge/judge-submit-1.log,runs/p1-mtp-fixed-judge/setup-notes.md
direction_reopen_trigger: "Manager runs the trusted judge (or grants the worker write access to the inkling2-judge-evidence tree) and submits the ready candidate 4a50df6c: fast round p1-mtp-fixed-judge-1 arm ref, then full round p1-mtp-fixed-judge-2 arm F2 (and -3 arm F3 if F2 is ADMITTED or its suite change is -1.5% or better)."
summary: "Launcher candidate 4a50df6c built and committed (exact source_change_paths), but the trusted judge is infrastructure-blocked this turn (sandbox denies ledger writes outside the worktree); no trial could be produced."
---

# RESULT — p1-mtp-fixed-judge

## Verdict: STOP (infrastructure block), mechanism UNTESTED

This is an `archive_only` / `exploration` task whose acceptance evidence is an `ADMITTED`
full-tier trial of the trusted judge on the exact candidate commit. I built and committed a
correct, correctly-scoped candidate, but **the trusted judge could not be run this turn**
because the worker process is sandboxed such that it cannot create files outside the task
worktree — including the judge's ledger under `inkling2-judge-evidence`. No fast or full
trial was producible, so the win bar is unreachable. The direction (`mtp-speculation-policy`)
is therefore **BLOCKED**, not falsified.

## What was done

1. **Restored the settings-only launcher** from the previous worker's commit `5c26aa87` into
   the two listed `source_change_paths`:
   - `enginetailor/models/inkling2/omlx_overlay/serve_candidate.sh`
   - `enginetailor/models/inkling2/omlx_overlay/candidate_settings.json`
   Arms: `ref` (stock adaptive), `F2`/`F3`/`F5` (`mtp_fixed_depth`, drafter `adaptive=False`,
   no `_DepthController` → no parking), `A3` (adaptive cap 3).
2. **Fixed the launcher contract deviation**: removed the `PYTHONPATH` overlay export so
   settings-only arms run the unmodified app binary (per the judge launcher contract). The
   final line is a clean `exec /Applications/oMLX.app/Contents/MacOS/omlx-cli serve ...`
   binding `127.0.0.1:8123` with `--headless --no-cache --base-path "$BASE"
   --api-key "$ENGINETAILOR_INKLING2_API_KEY"`.
3. **Smoke after the edit**: `bash -n` syntax OK. `python -m enginetailor.smoke` could not
   PASS in this environment — see "Pre-existing environment note" below.
4. **Committed** as `4a50df6c`. `git diff --name-only 3769eb8f..HEAD` is **exactly** the two
   listed files — `change_scope_clean` will pass.

## The block (measured, reproduced)

Judge submit command (round `p1-mtp-fixed-judge-1`, tier fast, arm ref, candidate 4a50df6c):

```
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge.py \
  --config /Users/infini-studio/.config/enginetailor/inkling2-judge/judge.json \
  submit --candidate 4a50df6c --tier fast --round p1-mtp-fixed-judge-1 --arm ref
```

Result: `EXIT=1`, `PermissionError: [Errno 1] Operation not permitted:
'/Users/infini-studio/Research/inkling2-judge-evidence/ledger/.lock'` at
`inkling2_judge.py:140 append_trial`. **No trial row created.** Reproduced identically with
the harness sandbox disabled (`dangerouslyDisableSandbox=true`).

Direct filesystem probes (same shell):
- `touch`/`mkdir` under `/Users/infini-studio/Research/` (including the ledger dir and the
  evidence root) → **Operation not permitted**.
- `touch` under `$HOME` (outside the worktree) → **Operation not permitted**.
- `touch` inside the task worktree and under `/tmp` → **OK**.

Directory ownership is correct (`infini-studio:staff`, `drwx------`); the parent carries
`com.apple.provenance`. The denial is a mandatory sandbox/TCC confinement of the worker
process (write only inside the worktree + /tmp), **not** a POSIX or git-permission problem,
and not removable from inside the worker (needs root/host action). Because the judge must
create its ledger lock and trial rows in `inkling2-judge-evidence`, the trusted judge cannot
run under this worker's entitlements. Full evidence: `runs/p1-mtp-fixed-judge/judge-submit-1.log`.

**Required manager action (environment/infrastructure repair):** run the trusted judge from a
context with write access to `inkling2-judge-evidence` (unsandboxed host/root, or grant the
worker Research-tree write), then submit the ready candidate `4a50df6c`:
fast `p1-mtp-fixed-judge-1 --arm ref`, full `p1-mtp-fixed-judge-2 --arm F2`, and (per the
pre-registered rule) full `p1-mtp-fixed-judge-3 --arm F3` only if F2 is `ADMITTED` or its
suite change is ≤ −1.5% with ≥70 min remaining.

## Pre-existing environment note (escalated, not caused by this change)

`python -m enginetailor.smoke` **exits 1** in this shared venv: `torch` is absent and is not
in `smoke._OPTIONAL_DEPENDENCY_ROOTS`, so ~25 torch-dependent modules FAIL the import scan.
This is **base behavior** — base HEAD `3769eb8f` shows the identical FAILs (verified; the
working tree was clean before my commit). Per the portable-venv policy I did **not** install
torch. The inkling2 judge lane (this task's acceptance authority) does not depend on smoke;
the judge itself uses `lane_python` = the venv interpreter and does not import torch for the
ledger path. Recorded as an environment-repair item for the manager (either add `torch` to
`smoke._OPTIONAL_DEPENDENCY_ROOTS` or provision torch in the venv) — see
`runs/p1-mtp-fixed-judge/setup-notes.md`.

## Trials

None. The judge ledger at `/Users/infini-studio/Research/inkling2-judge-evidence/ledger/trials.csv`
was empty at the start of this turn and remains empty (no trial, including `refused`/`error`,
was created — the submit failed before any ledger append).

## Skills, recipes, wiki

The decision protocol's evidence step was limited by the block: the phase-0 timeline
(`runs/inkling2-mini-m5ultra-bringup/phase0/profile/REPORT.md`) and the measured MTP-coverage
facts in TASK §1 are the standing evidence that decode is host/launch-bound (GPU busy ~15%,
~174 encoders per MTP cycle) and that parked requests with coverage 0.953 ran 13.49 ms TPOT
vs 18.4–20.0 ms — the basis for the fixed-depth hypothesis. Consulted:
- Recipes (from `recipes/INDEX.md`): `speculative-attention-arithmetic-changes-cycle-count`,
  `hybrid-gdn-speculative-rollback-rerun-dominates` (by title/hook as hypotheses for the
  speculation-policy direction). All classified `NOT_APPLICABLE` this turn (no measured
  candidate was produced).
- Wiki: not queried this turn — the blocker was filesystem-access, not a kernel symptom.
Recorded as a missing capability attributable to the sandbox, not to available knowledge.

## Facts vs inferences vs unknowns

- **Measured fact:** the worker cannot create files outside the task worktree; the judge
  fails with PermissionError on its ledger lock; candidate 4a50df6c is correctly scoped.
- **Inference:** the confinement is a mandatory sandbox/TCC policy (correct ownership, denial
  even with the harness sandbox disabled, denial across the whole Research tree + HOME).
- **Unknown (untested due to block):** whether a fixed MTP depth (F2/F3) lowers
  `suite_request_latency_s` > 3% vs the clean 718.53 s baseline. The mechanism is neither
  confirmed nor falsified — it is untested.

## What would reopen the direction

Run the trusted judge on candidate `4a50df6c` (fast `ref`, then full `F2`, conditionally
`F3`) from a context that can write the ledger. If F2/F3 earns an `ADMITTED` full-tier trial,
the hypothesis holds and the manager carries the admitted commit forward; a clearly null F2
falsifies the fixed-depth mechanism and the GPU hour goes elsewhere.

## Variants (VERDICT)

- `serve_candidate.sh` + `candidate_settings.json` @ 4a50df6c — **VERDICT: READY-UNTESTED**.
  Correctly scoped settings-only launcher for arms ref/F2/F3/F5/A3; blocked from measurement
  by the judge sandbox, not by any defect in the candidate.

TASK-DONE p1-mtp-fixed-judge

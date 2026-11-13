# Measurement-path friction audit (round 56, #357)

The owner's original request had two halves. The first — *put the baseline data
in the repo* — is done (`docs/PROGRESS.md`). This is the second:

> "如果 enginetailor 对于这种 baseline 的测量还不够友好，我希望能优化一下"

Seven friction points, each one paid for in real wall-clock on 2026-11-13. The
rule for this document: **every row says what it cost, and every fix answers
"which of today's wastes does not happen again".** A row with no measured cost
is a suspicion, not a friction point, and is marked as such.

Zero device, zero criteria changes, zero edits to existing drivers or receipts.

## Summary

| # | friction | cost today | status |
|---|---|---|---|
| F1 | short `--baseline` SHA compared against a full one | **~40 min** (one full ABBA) | **FIXED** — `resolve_commit` |
| F2 | `--out` must not exist | rerun crashes *after* host checks pass | **FIXED** — `prepare_out` |
| F3 | each lane re-implements Arm/lock/guard | root cause of F1 | **FIXED** — shared module + CLI |
| F4 | worktrees only ever accumulate | 94 worktrees / 10 GiB, `git worktree add` hung 1 h 20 m | **ALREADY SOLVED** — `scripts/prune-merged-worktrees.sh` |
| F5 | pre-registration rounds merge differently | evidence branch deleted (round 54) | **ALREADY SOLVED** — `EXPERIENCE.md` rule, round 55 |
| F6 | no disk / cache precondition outside one lane | several VOIDs, one 30-min loss | **FIXED** — `host_preflight` |
| F7 | no built-in check that a round's criteria are declared | carried by hand | **NOT FIXED** — see below |

Fixes live in `orchestrate/measure_preflight.py`; evidence in
`tests/test_measure_preflight.py` (18 tests, stdlib `unittest`, so the smoke
workflow's "Control-plane unit tests" step picks them up with no new dependency).

## F1 — a short `--baseline` SHA

**Symptom.** The run dies with `timed arm source or request inventory differs`
after the first timed arm completes.

**Reproduce.** Pass any abbreviated commit as the baseline to a driver that
stores the CLI string and later compares it against the arm's own
`git rev-parse HEAD`, which always answers in 40 hex characters. The comparison
can never succeed, and it sits *after* the measurement.

**Cost.** ~40 minutes — one complete ABBA.

**Where it is and is not.** This is the part of the audit that corrected the
brief's own attribution:

| site | behaviour | verdict |
|---|---|---|
| `enginetailor/models/clef_flash/bench.py:112` (`baseline_tree`) | rejects non-40-hex **before** any arm starts | already safe, fails fast |
| `enginetailor/models/qwen35_dlite/baseline.py:74` (`resolve_commit`) | expands through `rev-parse --verify` | already safe |
| a hand-rolled probe script | neither expands nor validates | **the actual F1** |

So F1 is not a missing check in a driver — it is a check that exists in two
drivers and is reachable from neither a third one nor a script. That makes F1
and F3 one defect with one fix.

**Fix.** `resolve_commit(ref, repo=...)` expands *and* validates in one call, so
there is a single obvious thing to reach for. `same_commit(a, b)` compares two
refs regardless of which was abbreviated. Both fail closed on an unknown ref, an
empty value, and a tree-ish that resolves but is not a commit.

**Which waste does not happen again.** Today's 40 minutes: `same_commit("1cecf4bc", full)`
is now `True`, and a wrong ref costs one second instead of one ABBA.

## F2 — `--out` must not exist

**Symptom.** `FileExistsError` on rerun; the run has to be renamed by hand.

**Reproduce.** Any driver using `mkdir(exist_ok=False)` (20+ call sites).

**Cost.** No single large loss, but it converts every retry into a manual step,
and it fires *after* the host checks have passed — so the expensive preconditions
are re-paid on the renamed run.

**Fix.** `prepare_out(path, resume=False)` keeps the property that matters —
**a receipt is never half-overwritten** — while separating it from "refuse to
start at all":

- an existing **empty** directory is accepted (a crash that got as far as `mkdir`
  must not burn the name);
- `resume=True` accepts a populated directory deliberately, deleting nothing;
- the refusal names the next action instead of only the exception.

A refusal is asserted to leave existing files byte-identical.

**Which waste does not happen again.** The rename-and-rerun step, and re-paying
preflight because of it.

## F3 — every lane re-implements the same guards

**Symptom.** 11 separate hand-rolled 40-hex checks across `enginetailor/` and
`orchestrate/`; ~10 more sites that expand via `rev-parse --verify`. A new probe
inherits none of them.

**Cost.** F1's 40 minutes, via the hand-rolled script.

**Fix.** The guards are now importable *and* callable from a shell script:

```bash
python3 -m orchestrate.measure_preflight --commit <ref>    # prints 40-hex, exit 2 if unresolvable
python3 -m orchestrate.measure_preflight --out DIR [--resume]
python3 -m orchestrate.measure_preflight --host [--disk-gb N] [--json]
```

**Deliberately not done:** the existing drivers were not rewritten to call this,
per the round's discipline (*先做护栏与前置检查，不要重写已有 driver*). The two
safe drivers stay as they are; the module exists so the *next* script does not
become a third implementation.

## F4 — worktrees only accumulate

**Already solved; reused, not rewritten.** `scripts/prune-merged-worktrees.sh`
handles this and documents the subtlety that makes the naive version useless:
PRs are squash-merged, so a merged branch's commits are never ancestors of main
and the `--is-ancestor` test never fires — hence `--older-than=N`, which still
refuses dirty worktrees so unarchived `devlocal/` evidence is never destroyed.

**Residual gap (not fixed, stated honestly):** nothing *runs* it. It is a manual
dry-run-by-default script. Wiring it into a scheduled step was out of scope for
a zero-device paper round and would be a behaviour change, not a guardrail.

## F5 — pre-registration rounds merge differently

**Already solved, this session.** The rule is in `EXPERIENCE.md` (round 55):
branches carrying pre-registration commits are retained; docs-only branches are
deleted. The evidence form of pre-registration is *two timestamped commits in
order on one ref*, which a squash merge flattens.

**Residual gap:** the rule is prose, not a mechanism. A hook could refuse
`--delete-branch` on a branch containing a `device_runs: 0` META commit. Not
built here — it touches the merge path, which this round deliberately did not.

Related, and worth recording because it wasted time twice today:
`gh pr merge --delete-branch` in a worktree **merges but does not delete**, and
its exit code is unreliable — it tries to check out `main`, which the primary
checkout holds, and aborts before the delete. Verify the merge and the deletion
separately.

## F6 — no host preconditions outside one lane

**Symptom.** Windows voided by swap growth; one 30-minute run lost to a full disk.

**What already existed.** `enginetailor/models/qwen35_dlite/window.py:146`
(`preflight`) checks disk, swap, thermal and load — but it lives inside one
model package and knows nothing about regenerable caches.

**The finding that changed the fix.** The first version of this check looked at
the two system Core ML cache paths. On the audit host they hold **0.00 GiB**,
while the host was 2.8 GiB short of the 15 GiB floor. The space was in
lane-named entries:

```
r9_bw                           6.28 GiB
apxinf-latency-worker-clean     1.21 GiB
apxinf_model-fb8a2a06bb041e2a   1.16 GiB
```

A hardcoded name list would have reported "caches fine" — **worse than no check
at all**, because it answers the question wrongly instead of not answering it.
So the check *discovers* instead: one level deep under `~/Library/Caches`,
sorted by size (~4.4 s for 109 entries, which is the right trade before a run
measured in tens of minutes).

**Live output on the audit host:**

```
FAIL free disk 12.2 GiB < 15.0 GiB required
WARN reclaimable now: r9_bw 6.28 GiB, apxinf-latency-worker-clean 1.21 GiB, ...
WARN caches under ~/Library/Caches hold 11.0 GiB (> 4.0 GiB). They regenerate,
     but run `lsof` before deleting one: another lane may be mid-run against it
     (round 54 deleted a live lane's cache without checking).
```

A full cache **warns**, it does not block — it is a cleanup hint, and the
`lsof` sentence encodes round 54's actual mistake, where clearing another lane's
cache required a written correction to their receipts.

**Which waste does not happen again.** The 30-minute loss: the condition is now
detectable in seconds, *and* the output says where the space is, so acting on it
does not require a second investigation.

## F7 — no built-in "what are this round's criteria" check

**NOT FIXED, and the reason is a judgment call the owner should see.**

A mechanical check would have to read a META file and assert the criteria are
declared before timing starts. That is cheap. What it cannot do is assert the
criteria are *the ones the round will be judged on* — and the failure mode that
actually hurt was never a missing criteria block; it was criteria that existed
and were read against the wrong quantity (round 55's `②` total-vs-contiguous) or
numbered against the wrong issue (round 54's `#53`).

A check that validates the presence of a criteria block would have passed on
both. Shipping it would add a green light that means less than it appears to,
which is the same defect as F6's hardcoded cache list. Left open deliberately,
with the shape of a real fix recorded: validate that each criterion names **the
quantity, its threshold, and the file that will report it**, so a judgment
reading the wrong quantity fails mechanically.

## What this round did not touch

Criteria, oracles, registered suites, existing drivers, existing receipts, and
the merge path. No device time. The two drivers that already guard their
baseline correctly were left exactly as they are.

#!/usr/bin/env bash
# Prepare and dispatch an ABLATION arm (docs/EXPERIMENT.md §5) — a worker run with
# one substrate property removed, so its cost/win-rate can be compared to the
# full-substrate arm.
#
#   orchestrate/ablate.sh <A|B|C|D> <slug> <task-file> [--prep-only]
#
#   A  no experience ledger    (blank the worktree's EXPERIENCE.md body)
#   B  no op-level filter      (TASK.md addendum forbids report()/check())
#   C  legacy acceptance gate  (free-running bit-identity via gate_legacy —
#                               the retired, known-wrong bar)
#   D  no kept-variants        (TASK.md addendum: delete rejects)
#
# Mechanism notes: A and C mutate the worktree/contract BEFORE the worker
# starts; B and D are instruction-level with post-hoc compliance checking —
# disclosed as such in EXPERIMENT.md. Ablation branches are measurement runs:
# archive and harvest them, NEVER merge them (arm C fails the guard by
# construction). --prep-only stops before launching the worker (for testing).
set -euo pipefail

ARM="${1:?usage: ablate.sh <A|B|C|D> <slug> <task-file> [--prep-only]}"
SLUG="${2:?usage: ablate.sh <A|B|C|D> <slug> <task-file> [--prep-only]}"
TASKFILE=""
PREP_ONLY=false
for a in "${@:3}"; do
  if [ "$a" = "--prep-only" ]; then PREP_ONLY=true; else TASKFILE="$a"; fi
done
[ -n "$TASKFILE" ] || { echo "an explicit task file is required" >&2; exit 2; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
[ -f "$REPO/$TASKFILE" ] || { echo "no task file: $REPO/$TASKFILE" >&2; exit 1; }

# 1. worktree first (same layout spawn.sh expects; NOT idempotent -- an existing
#    arm worktree is refused below rather than reused).
# The commit-ish is not optional: without it the arm branches from whatever the
# orchestrator checkout happens to have checked out, so the arm measured against
# a tree that was never its dispatch base and the comparison with the full-
# substrate arm is void (the ablate.sh half of issue #153).
# Resolve exactly as spawn.sh does, then PIN the resolved commit for it, so main
# moving between here and the handoff cannot reintroduce the same split.
TASK_BASE_REF="${ENGINETAILOR_TASK_BASE_REF:-${ENGINETAILOR_TASK_BASE:-main}}"
if [ -z "${ENGINETAILOR_TASK_BASE_COMMIT:-}" ]; then
  ENGINETAILOR_TASK_BASE_COMMIT="$(git -C "$REPO" rev-parse --verify "${TASK_BASE_REF}^{commit}" 2>/dev/null)" || {
    echo "task base ref does not resolve to a commit: $TASK_BASE_REF" >&2
    exit 1
  }
fi
export ENGINETAILOR_TASK_BASE_COMMIT
# An ablation arm is never redispatched under the same slug. It is a measurement
# run -- archive and harvest, never merge -- so there is no such thing as
# "continuing" one: the arm either produced its comparison or it did not, and a
# second pass over the same worktree cannot be told apart from the first in the
# harvest. Reuse used to be silent (this branch simply skipped creation), which
# made the arm inherit whatever the dead worker left behind.
#
# This refusal is also what keeps spawn.sh's dirty-tree guard un-holed. spawn.sh
# blanks EXPERIENCE.md here for arm A, and EXPERIENCE.md is TRACKED -- so a
# redispatched arm-A worktree is dirty by dispatch's OWN doing. The alternative
# was to exempt EXPERIENCE.md from that guard, which would blind it in exactly
# the dimension arm A measures. Refusing the redispatch costs nothing real and
# keeps the guard whole.
if [ -d "$WT" ]; then
  {
    echo "ablation arm worktree already exists: $WT"
    echo "  branch task/$SLUG @ $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo '?')"
    [ -f "$WT/ABLATION.md" ] && sed 's/^/  /' "$WT/ABLATION.md"
    echo "An ablation arm is a measurement run and is never redispatched under the"
    echo "same slug. Dispatch this arm under a NEW slug; archive the existing one"
    echo "(orchestrate/archive.sh) if it is finished, and it is left untouched here."
  } >&2
  exit 1
fi
git -C "$REPO" worktree add "$WT" -b "task/$SLUG" "$ENGINETAILOR_TASK_BASE_COMMIT"
echo "arm base: $TASK_BASE_REF @ ${ENGINETAILOR_TASK_BASE_COMMIT:0:12}"

# 2. arm-specific TASK addendum. Staged INSIDE the repo because spawn.sh
#    resolves task files relative to the repo root; removed after handoff.
TMPTASK_REL="tasks/.ablation-$SLUG.md"
TMPTASK="$REPO/$TMPTASK_REL"
cp "$REPO/$TASKFILE" "$TMPTASK"
case "$ARM" in
  A)
    # Landmine fix: do NOT blank EXPERIENCE.md here. spawn.sh rsyncs
    # EXPERIENCE.md from the repo AFTER this prep and would restore the
    # full ledger (arm-A false negative). spawn.sh re-blanks when it sees
    # ABLATION.md arm: A after the rsync (see spawn.sh "arm-A ledger wipe").
    cat >> "$TMPTASK" <<'EOF'

## ABLATION ARM A (protocol modification — supersedes conflicting rules)
This run's EXPERIENCE.md is intentionally EMPTY. Work only from the code and
task spec; do not attempt to recover prior-attempt knowledge from git history.
EOF
    ;;
  B)
    cat >> "$TMPTASK" <<'EOF'

## ABLATION ARM B (protocol modification — supersedes conflicting rules)
You must NOT use the op-level filter: no `report()`, no `Op.check()`, no
`Op.bench()`, no `python -m enginetailor.models.qwen3.demo`. Every candidate goes straight
to the full acceptance gate (`python -m enginetailor.models.qwen3.gate`). Record every gate
run in RESULT.md — the gate-run count is a measured outcome of this run.
EOF
    ;;
  C)
    cat >> "$TMPTASK" <<'EOF'

## ABLATION ARM C (protocol modification — supersedes conflicting rules)
The acceptance authority for THIS RUN is `python -m enginetailor.models.qwen3.gate_legacy`
(free-running token identity, IDENTICAL-or-bust), NOT enginetailor.models.qwen3.gate. A win
counts ONLY if gate_legacy prints PASS. Record every gate_legacy verdict —
including rejections of candidates you believe are numerically faithful; do
not switch back to the standard gate under any circumstances.
EOF
    ;;
  D)
    cat >> "$TMPTASK" <<'EOF'

## ABLATION ARM D (protocol modification — supersedes conflicting rules)
The kept-variant discipline is suspended for THIS RUN: when a candidate is
rejected, DELETE its code entirely (no variants entry, no VERDICT docstring).
RESULT.md prose is the only record of rejects.
EOF
    ;;
  *) echo "unknown arm: $ARM (want A|B|C|D)" >&2; exit 1 ;;
esac

# 3. mark the run as an ablation (archive.sh will sweep this into runs/)
printf 'arm: %s\ntask: %s\nprepared: %s\n' "$ARM" "$TASKFILE" \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$WT/ABLATION.md"

if $PREP_ONLY; then
  cp "$TMPTASK" "$WT/TASK.md"   # what spawn.sh would have installed
  rm -f "$TMPTASK"
  echo "prepared ablation arm $ARM in $WT (worker NOT launched)"
  echo "  contract preview: $WT/TASK.md"
  exit 0
fi

# 4. hand off to spawn.sh (idempotent on the existing worktree; copies the
#    amended task file in as TASK.md, stamps .task-started, launches worker)
"$REPO/orchestrate/spawn.sh" "$SLUG" "$TMPTASK_REL"
rm -f "$TMPTASK"
echo "ablation arm $ARM dispatched as $SLUG (branch task/$SLUG)"
echo "REMINDER: measurement run — archive + harvest, never merge."

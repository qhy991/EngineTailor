#!/bin/bash
# prune-merged-worktrees.sh — remove clean worktrees whose branch's work has
# already landed on the integration branch. Dry-run unless --apply is given.
#
# Why: every experiment creates a task worktree; `gh pr merge --delete-branch`
# removes the remote branch but leaves the local worktree (and its devlocal/
# results) behind. On this host that grew to 94 worktrees and pinned the disk
# at ~12 GiB, which makes `git worktree add` hang and voids measurements.
#
# Safety: a worktree is only removed when all of these hold -- (a) it is neither
# the main checkout nor the worktree this script is running from, (b) it carries
# no uncommitted work, including evidence under ignored paths, (c) it is not
# marked .ACTIVE-DO-NOT-PRUNE, (d) its branch has commits of its own and those
# commits have landed on the integration ref, and (e) --older-than=N, when given,
# also passes. Every one of (b)-(e) is a veto; none of them substitutes for
# another.
#
# Round 58 fixed three defects found by running the dry-run on a 28-worktree
# host (round 57, docs/MEASUREMENT-FRICTION.md F4):
#  - (a) was computed with `git rev-parse --show-toplevel`, which inside a
#    worktree returns *that worktree*, not the main checkout.  Run from a
#    worktree, the guard therefore skipped the wrong directory and the real
#    main checkout entered the loop as an ordinary candidate.  It is normally
#    clean with HEAD = main, which is an ancestor of the integration ref, so it
#    would print `WOULD REMOVE`.  `git worktree remove` refuses a main working
#    tree, so --apply could not actually delete it -- what was broken is the
#    answer, not the deletion, which is the worse of the two (F6).
#  - registrations whose directory no longer exists were `continue`d before
#    either counter, so the totals could not be reconciled with
#    `git worktree list` (28 registrations reported as 0 + 24).  They are what
#    `git worktree prune` is for; this script now names them instead.
#  - the skip reason printed `not older than ?d` when --older-than was absent.
#
# Round 96 (#459) replaced the merge test, after the round-95 audit (#457) found
# it was answering a different question than the one it was asked.  The old test
# was `git merge-base --is-ancestor HEAD BASE`.  Over all 184 local branches on
# that host, that predicate agreed with `rev-list --count BASE..HEAD == 0` on
# every single one -- because it *is* that test.  So it only ever asked "does
# this branch have commits BASE lacks?", which breaks in both directions at once:
#
#  - False negative (worktrees accumulate).  PRs here are squash-merged, so a
#    merged branch's own commits never become ancestors of BASE and the test
#    says "not merged" forever.  13 of the audit's 18 "unmerged" verdicts were
#    merged PRs.  That is why the script ran for weeks and pruned nothing while
#    the host climbed to 30 worktrees.
#  - False positive (live work deleted).  A worktree freshly created at BASE has
#    no commits of its own, so the same test says "merged" and the script
#    reports WOULD REMOVE -- for a directory a worker may be about to use.  It
#    needs no --older-than to fire.  10 of the 13 worktrees live on that host
#    were in this state, saved only by being dirty.
#
# The replacement, merge_state() below, distinguishes "had work, and it landed"
# from "never had work".  An empty branch is no longer evidence of anything.
# --older-than therefore stops being an alternative route to deletion (it was
# introduced as the escape hatch for the squash blind spot, which is now fixed
# at the source) and becomes an additional restriction.
set -u
REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not a git repo"; exit 2; }
BASE=${BASE:-origin/main}
APPLY=0
OLDER_THAN=""
for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    --older-than=*) OLDER_THAN="${arg#--older-than=}" ;;
    --older-than) echo "use --older-than=N (with the =), not a separate argument" >&2; exit 2 ;;
  esac
done

# Ignored paths that still count as uncommitted work.  `git status --porcelain`
# hides them, so the old dirty test could not see them at all: on the audited
# host one worktree's entire 164 KiB of results sat in devlocal/, and another's
# runs/<slug>/ evidence was ignored by .gitignore's `/runs/*/**` (which re-adds
# only RESULT.md and META.md).  Listing the evidence roots explicitly, rather
# than counting every ignored file, is deliberate: a blanket rule would call
# every __pycache__ uncommitted work and nothing would ever be prunable again.
EVIDENCE_PATHS=${EVIDENCE_PATHS:-runs experiments devlocal}

# How a branch's own commits can be shown to have landed on BASE.  Returns the
# kind of evidence found, or "none".  Only commits in BASE..HEAD are considered,
# and only BASE's history since the merge-base is searched -- a squash commit is
# necessarily younger than the divergence, and bounding the scan keeps an
# unrelated ancient commit from matching.
merge_state() {
  local head="$1" ahead base_tip subject found total
  ahead=$(git rev-list --count "$BASE..$head" 2>/dev/null) || return 1
  # No commits of its own: nothing was ever merged *from* here.  This is the
  # fresh-worktree shape, and it is also what a branch looks like before its
  # first commit.  Neither is a finished task.
  [ "$ahead" = 0 ] && { echo none; return 0; }

  # Exact: every own commit's patch-id is already upstream.  Survives a squash
  # only when the squash reproduces the patch byte for byte (in practice,
  # single-commit branches), so it confirms but cannot refute.
  if ! git cherry "$BASE" "$head" 2>/dev/null | grep -q '^+'; then
    echo patch; return 0
  fi

  # Squash: GitHub's squash commit message lists the branch's commit subjects,
  # so each own subject should appear in some commit message on BASE.  Requiring
  # *all* of them, not just the tip's, is what keeps a short or generic subject
  # from matching by coincidence.  This is a heuristic -- an author who rewrites
  # the squash body defeats it -- and it fails toward "not merged", which leaves
  # a worktree in place rather than deleting one.
  base_tip=$(git merge-base "$BASE" "$head" 2>/dev/null) || base_tip=""
  total=0; found=0
  while IFS= read -r subject; do
    [ -z "$subject" ] && continue
    total=$((total+1))
    if git log "$BASE" ${base_tip:+"^$base_tip"} --format=%H --fixed-strings \
         --grep="$subject" --max-count=1 2>/dev/null | grep -q .; then
      found=$((found+1))
    fi
  done < <(git log "$BASE..$head" --format=%s 2>/dev/null)
  [ "$total" -gt 0 ] && [ "$total" = "$found" ] && { echo squash; return 0; }

  echo none
}

cd "$REPO" || exit 2
git fetch -q origin main 2>/dev/null
# The main worktree is the first entry of `git worktree list`; `show-toplevel`
# is the current worktree, which must also never be removed from under us.
PRIMARY=$(git worktree list --porcelain | sed -n 's/^worktree //p' | head -1)
PRIMARY=$(cd "$PRIMARY" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null)
SELF=$(git rev-parse --show-toplevel)
echo "repo=$REPO base=$BASE apply=$APPLY"
echo "primary=$PRIMARY self=$SELF"
removed=0; skipped=0; stale=0; total=0
while IFS= read -r path; do
  total=$((total+1))
  if [ ! -d "$path" ]; then
    echo "STALE $path  (registered but the directory is gone; 'git worktree prune' clears it)"
    stale=$((stale+1)); continue
  fi
  top=$(cd "$path" && git rev-parse --show-toplevel 2>/dev/null)
  if [ "$top" = "$PRIMARY" ]; then
    echo "SKIP $path  (main checkout)"; skipped=$((skipped+1)); continue
  fi
  if [ "$top" = "$SELF" ]; then
    echo "SKIP $path  (this script is running from here)"; skipped=$((skipped+1)); continue
  fi
  head=$(git -C "$path" rev-parse HEAD 2>/dev/null) || { skipped=$((skipped+1)); continue; }

  state=$(merge_state "$head") || state=none

  dirty=$(git -C "$path" status --porcelain 2>/dev/null | head -1)
  if [ -z "$dirty" ]; then
    for evidence in $EVIDENCE_PATHS; do
      dirty=$(git -C "$path" status --porcelain --ignored=matching -- "$evidence" 2>/dev/null | head -1)
      [ -n "$dirty" ] && break
    done
  fi

  active=0
  [ -e "$path/.ACTIVE-DO-NOT-PRUNE" ] && active=1

  old=1
  if [ -n "$OLDER_THAN" ]; then
    mtime=$(stat -f %m "$path" 2>/dev/null || stat -c %Y "$path" 2>/dev/null || echo 0)
    cutoff=$(( $(date +%s) - OLDER_THAN * 86400 ))
    [ "$mtime" -lt "$cutoff" ] || old=0
  fi

  if [ "$state" != none ] && [ -z "$dirty" ] && [ "$active" = 0 ] && [ "$old" = 1 ]; then
    if [ "$APPLY" = 1 ]; then
      git worktree remove --force "$path" 2>/dev/null && { echo "REMOVED $path  ($state)"; removed=$((removed+1)); }
    else
      echo "WOULD REMOVE $path  ($state)"
      removed=$((removed+1))
    fi
  else
    reason=""
    if [ "$state" = none ]; then
      if [ "$(git rev-list --count "$BASE..$head" 2>/dev/null)" = 0 ]; then
        reason="branch has no commits of its own (fresh or never committed), so nothing has merged"
      else
        reason="branch work not found on $BASE"
      fi
    fi
    [ -n "$dirty" ] && reason="${reason:+$reason; }dirty"
    [ "$active" = 1 ] && reason="${reason:+$reason; }marked .ACTIVE-DO-NOT-PRUNE"
    [ "$old" = 0 ] && reason="${reason:+$reason; }touched within ${OLDER_THAN}d"
    echo "SKIP $path  ($reason)"
    skipped=$((skipped+1))
  fi
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
echo "---"
echo "candidates=$removed skipped=$skipped stale=$stale registrations=$total"
[ "$stale" -gt 0 ] && echo "(run 'git worktree prune' to clear the $stale stale registration(s))"
[ "$APPLY" = 1 ] || echo "(dry run; re-run with --apply to remove)"

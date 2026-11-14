#!/bin/bash
# prune-merged-worktrees.sh — remove clean worktrees whose branch is already
# merged into the integration branch. Dry-run unless --apply is given.
#
# Why: every experiment creates a task worktree; `gh pr merge --delete-branch`
# removes the remote branch but leaves the local worktree (and its devlocal/
# results) behind. On this host that grew to 94 worktrees and pinned the disk
# at ~12 GiB, which makes `git worktree add` hang and voids measurements.
#
# Safety: a worktree is only removed when (a) it is neither the main checkout
# nor the worktree this script is running from, (b) `git status --porcelain`
# is empty, and (c) its HEAD is an ancestor of the integration ref -- or, with
# --older-than=N, when it is clean and has not been touched for N days.
#
# Why the second mode exists: PRs are squash-merged, so a merged branch's
# commits are never ancestors of main and (c) never fires for them. Those
# worktrees then accumulate silently -- 61 of them on the host this was written
# for. --older-than is the escape hatch, and it still refuses dirty worktrees
# so unarchived devlocal/ evidence is never destroyed.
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
set -u
REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not a git repo"; exit 2; }
BASE=${BASE:-origin/main}
APPLY=0
OLDER_THAN=""
for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    --older-than=*) OLDER_THAN="${arg#--older-than=}" ;;
  esac
done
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
  if git merge-base --is-ancestor "$head" "$BASE" 2>/dev/null; then merged=1; else merged=0; fi
  dirty=$(git -C "$path" status --porcelain 2>/dev/null | head -1)
  old=0
  if [ -n "$OLDER_THAN" ]; then
    mtime=$(stat -f %m "$path" 2>/dev/null || stat -c %Y "$path" 2>/dev/null || echo 0)
    cutoff=$(( $(date +%s) - OLDER_THAN * 86400 ))
    [ "$mtime" -lt "$cutoff" ] && old=1
  fi
  if { [ "$merged" = 1 ] || [ "$old" = 1 ]; } && [ -z "$dirty" ]; then
    if [ "$APPLY" = 1 ]; then
      git worktree remove --force "$path" 2>/dev/null && { echo "REMOVED $path"; removed=$((removed+1)); }
    else
      echo "WOULD REMOVE $path"
      removed=$((removed+1))
    fi
  else
    reason=""
    if [ "$merged" = 0 ] && [ "$old" = 0 ]; then
      if [ -n "$OLDER_THAN" ]; then
        reason="branch not merged into $BASE and touched within ${OLDER_THAN}d"
      else
        reason="branch not merged into $BASE (pass --older-than=N for squash-merged branches)"
      fi
    fi
    [ -n "$dirty" ] && reason="${reason:+$reason; }dirty"
    echo "SKIP $path  ($reason)"
    skipped=$((skipped+1))
  fi
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
echo "---"
echo "candidates=$removed skipped=$skipped stale=$stale registrations=$total"
[ "$stale" -gt 0 ] && echo "(run 'git worktree prune' to clear the $stale stale registration(s))"
[ "$APPLY" = 1 ] || echo "(dry run; re-run with --apply to remove)"

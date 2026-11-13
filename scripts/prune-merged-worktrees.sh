#!/bin/bash
# prune-merged-worktrees.sh — remove clean worktrees whose branch is already
# merged into the integration branch. Dry-run unless --apply is given.
#
# Why: every experiment creates a task worktree; `gh pr merge --delete-branch`
# removes the remote branch but leaves the local worktree (and its devlocal/
# results) behind. On this host that grew to 94 worktrees and pinned the disk
# at ~12 GiB, which makes `git worktree add` hang and voids measurements.
#
# Safety: a worktree is only removed when (a) it is not the primary checkout,
# (b) `git status --porcelain` is empty, and (c) its HEAD is an ancestor of
# the integration ref -- or, with --older-than=N, when it is clean and has not
# been touched for N days.
#
# Why the second mode exists: PRs are squash-merged, so a merged branch's
# commits are never ancestors of main and (c) never fires for them. Those
# worktrees then accumulate silently -- 61 of them on the host this was written
# for. --older-than is the escape hatch, and it still refuses dirty worktrees
# so unarchived devlocal/ evidence is never destroyed.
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
PRIMARY=$(git rev-parse --show-toplevel)
echo "repo=$REPO base=$BASE apply=$APPLY"
removed=0; skipped=0
while IFS= read -r path; do
  [ -d "$path" ] || continue
  [ "$(cd "$path" && git rev-parse --show-toplevel 2>/dev/null)" = "$PRIMARY" ] && continue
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
    [ "$merged" = 0 ] && [ "$old" = 0 ] && reason="branch not merged and not older than ${OLDER_THAN:-?}d"
    [ -n "$dirty" ] && reason="${reason:+$reason; }dirty"
    echo "SKIP $path  ($reason)"
    skipped=$((skipped+1))
  fi
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
echo "---"
echo "candidates=$removed skipped=$skipped"
[ "$APPLY" = 1 ] || echo "(dry run; re-run with --apply to remove)"

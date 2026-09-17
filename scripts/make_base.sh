#!/usr/bin/env bash
# Project `main` onto the `base` branch: the minimal substrate a brand-new
# target starts from. ``base-manifest.exclude`` classifies what is stripped;
# ``base-manifest.paths`` locks the exact reviewed post-projection inventory.
#
#   bash scripts/make_base.sh            # sync base to current main
#
# The work happens in a throwaway worktree, so your checkout is never touched
# and a dirty tree does not matter — the projection reads the `main` ref, not
# your working files.
#
# `base` moves FORWARD (one "sync to main@sha" commit per run) and is never
# rebuilt from scratch. Each target campaign pins one exact base commit and
# integrates experiments on campaign/<name>. Promotion applies only the
# qualified delta after that pinned commit; it never replays base deletions.
#
# Nobody develops on `base`.  To change its contents, edit the manifest and
# re-run.  `base` is never merged into `main` — it is a projection of it, and
# merging it back would replay its deletions onto main.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
EXCLUDE_MANIFEST=base-manifest.exclude
PATH_MANIFEST=base-manifest.paths
git cat-file -e "main:$EXCLUDE_MANIFEST" 2>/dev/null || {
  echo "make_base: main lacks $EXCLUDE_MANIFEST" >&2
  exit 1
}
git cat-file -e "main:$PATH_MANIFEST" 2>/dev/null || {
  echo "make_base: main lacks $PATH_MANIFEST" >&2
  exit 1
}

MAIN_COMMIT=$(git rev-parse main)
MAIN_SHA=$(git rev-parse --short main)
MAIN_TREE=$(git rev-parse 'main^{tree}')
EXCLUDE_MANIFEST_SHA=$(git rev-parse "main:$EXCLUDE_MANIFEST")
PATH_MANIFEST_SHA=$(git rev-parse "main:$PATH_MANIFEST")
git show-ref -q --verify refs/heads/base || git branch -q base main

WT=$(mktemp -d -t ane-base-XXXXXX)
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true' EXIT
git worktree add -q "$WT" base

(
  cd "$WT"
  # Take main's tree wholesale, then strip. The only base-owned path is the
  # generated source receipt below; it makes freshness machine-checkable even
  # when a main commit changes only excluded campaign/run evidence.
  git rm -rqf --ignore-unmatch -- .
  git checkout -q main -- .
  while read -r pat; do
    [[ -z $pat || $pat == \#* ]] && continue
    # -f because `git checkout main -- .` above stages these paths as additions
    # relative to base's HEAD, and plain `git rm` refuses to touch them.
    # shellcheck disable=SC2086 -- globs and pathspec magic are intentional
    git rm -rqf --ignore-unmatch -- $pat
  done < <(sed 's/[[:space:]]*$//' "$EXCLUDE_MANIFEST")
  printf '%s\n' \
    '{' \
    '  "schema_version": 2,' \
    "  \"source_commit\": \"$MAIN_COMMIT\"," \
    "  \"source_tree\": \"$MAIN_TREE\"," \
    "  \"exclude_manifest_blob\": \"$EXCLUDE_MANIFEST_SHA\"," \
    "  \"path_manifest_blob\": \"$PATH_MANIFEST_SHA\"" \
    '}' > .base-source.json
  git add -A

  # A negative manifest alone can silently admit a new target-specific file
  # when its name misses every exclusion glob. Lock the complete projected
  # inventory so each added/removed base path is an explicit owner decision.
  EXPECTED_PATHS=$(mktemp -t ane-base-expected-XXXXXX)
  ACTUAL_PATHS=$(mktemp -t ane-base-actual-XXXXXX)
  trap 'rm -f -- "$EXPECTED_PATHS" "$ACTUAL_PATHS"' EXIT
  sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' \
    "$PATH_MANIFEST" > "$EXPECTED_PATHS"
  if ! LC_ALL=C sort -c "$EXPECTED_PATHS" 2>/dev/null; then
    echo "make_base: base-manifest.paths must be bytewise sorted" >&2
    exit 1
  fi
  DUPLICATES=$(LC_ALL=C uniq -d "$EXPECTED_PATHS")
  if [ -n "$DUPLICATES" ]; then
    echo "make_base: duplicate path inventory entries:" >&2
    echo "$DUPLICATES" >&2
    exit 1
  fi
  git ls-files | LC_ALL=C sort > "$ACTUAL_PATHS"
  if ! diff -u "$EXPECTED_PATHS" "$ACTUAL_PATHS"; then
    echo "make_base: projection inventory changed" >&2
    echo "classify target files in base-manifest.exclude or review base-manifest.paths" >&2
    exit 1
  fi
  if git diff --cached --quiet HEAD; then
    echo "make_base: base already matches main@${MAIN_SHA}"
    exit 0
  fi
  git commit -qm "base: sync to main@${MAIN_SHA}"
  echo "make_base: base -> $(git rev-parse --short HEAD) (from main@${MAIN_SHA})"
)

cat <<EOF

next:
  git worktree add ../ane-check base && (cd ../ane-check && python -m omoe.smoke)
  python -m orchestrate.campaign.cli init --name <name> --target-id <target-id> \
    --objective <objective.md>
EOF

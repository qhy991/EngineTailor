#!/usr/bin/env bash
# Project `main` onto the `base` branch: the minimal substrate a brand-new
# target starts from. ``base-manifest.exclude`` classifies what is stripped;
# ``base-manifest.paths`` locks the exact reviewed post-projection inventory.
#
#   bash scripts/make_base.sh                         # publish from main
#   bash scripts/make_base.sh --profile metal         # publish base-metal
#   bash scripts/make_base.sh --check --source-ref HEAD # isolated review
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
SOURCE_REF=main
CHECK=0
TESTS=0
PROFILE=generic
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --tests) TESTS=1; shift ;;
    --source-ref) SOURCE_REF="${2:?--source-ref requires a ref}"; shift 2 ;;
    --profile) PROFILE="${2:?--profile requires generic or metal}"; shift 2 ;;
    *) echo "usage: make_base.sh [--profile generic|metal] [--check] [--tests] [--source-ref <ref>]" >&2; exit 2 ;;
  esac
done
case "$PROFILE" in
  generic) BASE_BRANCH=base ;;
  metal) BASE_BRANCH=base-metal ;;
  *) echo "make_base: unknown profile '$PROFILE'; choose generic or metal" >&2; exit 2 ;;
esac
if [ "$CHECK" -eq 0 ] && [ "$SOURCE_REF" != main ]; then
  echo "make_base: publication reads reviewed main only; use --check for another ref" >&2
  exit 2
fi
EXCLUDE_MANIFEST=base-manifest.exclude
PATH_MANIFEST=base-manifest.paths
METAL_MANIFEST=base-manifest.metal
git cat-file -e "$SOURCE_REF:$EXCLUDE_MANIFEST" 2>/dev/null || {
  echo "make_base: source lacks $EXCLUDE_MANIFEST" >&2
  exit 1
}
git cat-file -e "$SOURCE_REF:$PATH_MANIFEST" 2>/dev/null || {
  echo "make_base: source lacks $PATH_MANIFEST" >&2
  exit 1
}

MAIN_COMMIT=$(git rev-parse --verify "$SOURCE_REF^{commit}")
MAIN_SHA=$(git rev-parse --short "$MAIN_COMMIT")
MAIN_TREE=$(git rev-parse "$MAIN_COMMIT^{tree}")
EXCLUDE_MANIFEST_SHA=$(git rev-parse "$MAIN_COMMIT:$EXCLUDE_MANIFEST")
PATH_MANIFEST_SHA=$(git rev-parse "$MAIN_COMMIT:$PATH_MANIFEST")
METAL_FIELDS=
if [ "$PROFILE" = metal ]; then
  METAL_MANIFEST_SHA=$(git rev-parse "$MAIN_COMMIT:$METAL_MANIFEST")
  METAL_CATALOG_SHA=$(git rev-parse "$MAIN_COMMIT:metal-library/catalog.json")
  METAL_FIELDS="  \"metal_manifest_blob\": \"$METAL_MANIFEST_SHA\",
  \"metal_catalog_blob\": \"$METAL_CATALOG_SHA\","
fi

WT=$(mktemp -d -t enginetailor-base-XXXXXX)
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true' EXIT
NEW_BASE=0
if [ "$CHECK" -eq 1 ]; then
  git worktree add -q --detach "$WT" "$MAIN_COMMIT"
elif git show-ref -q --verify "refs/heads/$BASE_BRANCH"; then
  git worktree add -q "$WT" "$BASE_BRANCH"
else
  NEW_BASE=1
  git worktree add -q --detach "$WT" "$MAIN_COMMIT"
fi

(
  cd "$WT"
  # Take main's tree wholesale, then strip. The only base-owned path is the
  # generated source receipt below; it makes freshness machine-checkable even
  # when a main commit changes only excluded campaign/run evidence.
  git rm -rqf --ignore-unmatch -- .
  git checkout -q "$MAIN_COMMIT" -- .
  while read -r pat; do
    [[ -z $pat || $pat == \#* ]] && continue
    # -f because `git checkout main -- .` above stages these paths as additions
    # relative to base's HEAD, and plain `git rm` refuses to touch them.
    # shellcheck disable=SC2086 -- globs and pathspec magic are intentional
    git rm -rqf --ignore-unmatch -- $pat
  done < <(sed 's/[[:space:]]*$//' "$EXCLUDE_MANIFEST")
  if [ "$PROFILE" = metal ]; then
    # Add only reviewed files at their original paths, without rewriting source.
    while IFS= read -r path; do
      [[ -z $path || $path == \#* ]] && continue
      git checkout -q "$MAIN_COMMIT" -- "$path"
    done < <(git show "$MAIN_COMMIT:$METAL_MANIFEST" | sed 's/[[:space:]]*$//')
    "${ENGINETAILOR_PYTHON:-python}" -m orchestrate.metal_library project \
      --source-ref "$MAIN_COMMIT" --output-root "$WT"
  fi
  # Two reviewed presentation overlays. Runtime, oracle and judge bytes are
  # never generated. The receipt binds each source blob and destination path.
  GENERATED='{}'
  if [ -f docs/SUBSTRATE.md ] && [ -f environments/requirements-substrate.txt ]; then
    cp docs/SUBSTRATE.md README.md
    cp environments/requirements-substrate.txt requirements.txt
    GUIDE_BLOB=$(git rev-parse "$MAIN_COMMIT:docs/SUBSTRATE.md")
    REQUIREMENTS_BLOB=$(git rev-parse "$MAIN_COMMIT:environments/requirements-substrate.txt")
    GENERATED="{\"README.md\":{\"source_path\":\"docs/SUBSTRATE.md\",\"blob\":\"$GUIDE_BLOB\"},\"requirements.txt\":{\"source_path\":\"environments/requirements-substrate.txt\",\"blob\":\"$REQUIREMENTS_BLOB\"}}"
  fi
  printf '%s\n' \
    '{' \
    '  "schema_version": 2,' \
    "  \"profile\": \"$PROFILE\"," \
    "  \"source_commit\": \"$MAIN_COMMIT\"," \
    "  \"source_tree\": \"$MAIN_TREE\"," \
    "  \"exclude_manifest_blob\": \"$EXCLUDE_MANIFEST_SHA\"," \
    "  \"path_manifest_blob\": \"$PATH_MANIFEST_SHA\"," \
    "$METAL_FIELDS" \
    "  \"generated_files\": $GENERATED" \
    '}' > .base-source.json
  git add -A

  # A negative manifest alone can silently admit a new target-specific file
  # when its name misses every exclusion glob. Lock the complete projected
  # inventory so each added/removed base path is an explicit owner decision.
  EXPECTED_PATHS=$(mktemp -t enginetailor-base-expected-XXXXXX)
  ACTUAL_PATHS=$(mktemp -t enginetailor-base-actual-XXXXXX)
  trap 'rm -f -- "$EXPECTED_PATHS" "$ACTUAL_PATHS"' EXIT
  sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' \
    "$PATH_MANIFEST" > "$EXPECTED_PATHS"
  if ! LC_ALL=C sort -c "$EXPECTED_PATHS" 2>/dev/null; then
    echo "make_base: base-manifest.paths must be bytewise sorted" >&2
    exit 1
  fi
  if [ "$PROFILE" = metal ]; then
    sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' \
      "$METAL_MANIFEST" > "$ACTUAL_PATHS"
    if ! LC_ALL=C sort -c "$ACTUAL_PATHS" 2>/dev/null; then
      echo "make_base: $METAL_MANIFEST must be bytewise sorted" >&2
      exit 1
    fi
    cat "$ACTUAL_PATHS" >> "$EXPECTED_PATHS"
    "${ENGINETAILOR_PYTHON:-python}" -m orchestrate.metal_library paths \
      --source-ref "$MAIN_COMMIT" >> "$EXPECTED_PATHS"
    LC_ALL=C sort "$EXPECTED_PATHS" -o "$EXPECTED_PATHS"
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
  # Verify the actual projected checkout, not the multi-model source tree.
  # Minimal Git fixtures in lifecycle tests have no enginetailor package.
  if [ -f enginetailor/smoke.py ]; then
    "${ENGINETAILOR_PYTHON:-python}" -m enginetailor.smoke
    "${ENGINETAILOR_PYTHON:-python}" -m enginetailor.substrate
    if [ "$PROFILE" = metal ]; then
      "${ENGINETAILOR_PYTHON:-python}" -c 'from enginetailor.models.d3lite import kernels; [kernels.read_source(name) for name in kernels.KERNELS]; print("METAL LIBRARY CHECK PASS; CPU import and source assets only")'
      "${ENGINETAILOR_PYTHON:-python}" -m orchestrate.metal_library check
      "${ENGINETAILOR_PYTHON:-python}" -m orchestrate.metal_library render --check
      "${ENGINETAILOR_PYTHON:-python}" skills/metal-profile-report/scripts/test_metal_profile.py
    fi
    if [ "$TESTS" -eq 1 ]; then
      "${ENGINETAILOR_PYTHON:-python}" -m pytest -q tests
    fi
  fi
  if [ "$CHECK" -eq 1 ]; then
    echo "make_base: CHECK PASS profile=$PROFILE from $SOURCE_REF@$MAIN_SHA; base refs were not changed"
    exit 0
  fi
  if git diff --cached --quiet HEAD; then
    echo "make_base: $BASE_BRANCH already matches main@${MAIN_SHA}"
    exit 0
  fi
  git commit -qm "$BASE_BRANCH: sync to main@${MAIN_SHA}"
  if [ "$NEW_BASE" -eq 1 ]; then
    git branch -q "$BASE_BRANCH" HEAD
  fi
  echo "make_base: $BASE_BRANCH -> $(git rev-parse --short HEAD) (from main@${MAIN_SHA})"
)

if [ "$CHECK" -eq 1 ]; then
  exit 0
fi

cat <<EOF

next:
  git worktree add ../enginetailor-check $BASE_BRANCH && (cd ../enginetailor-check && python -m enginetailor.smoke)
  python -m orchestrate.campaign.cli init --name <name> --target-id <target-id> \
    --objective <objective.md> --substrate-ref $BASE_BRANCH
EOF

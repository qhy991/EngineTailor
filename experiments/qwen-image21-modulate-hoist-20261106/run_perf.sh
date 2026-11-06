#!/bin/bash
# One trace-OFF performance arm for #194 round 9 (elementwise fusion:
# hoist the block-shared modulation terms).
#
# Usage: run_perf.sh <python> <timeline-experiment-dir> <snapshot> \
#                       <output-dir> [candidate] [steps]
#   candidate: "modulate-hoist" enables the lever; "none" is the rollback arm
#              (unmodified upstream Qwen21Transformer).
#   env: WIDTH HEIGHT PROMPT_ID (default 512 512 composition-en)
# Run arms one at a time in the AB/BA order recorded in RESULT.md; do not
# background. Both Metal locks are held for the whole arm.
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
CAND=${5:-modulate-hoist}
STEPS=${6:-40}
WIDTH=${WIDTH:-512}
HEIGHT=${HEIGHT:-512}
PROMPT_ID=${PROMPT_ID:-composition-en}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"

# Twin/contention gate snapshot *between* runs (not while this arm runs, or
# this arm would be reported as its own twin).
bash "$D/contention_snapshot.sh" "$OUT/contention-before.json" || true

# orchestrate.lock_run is a package in the ticket worktree root.
cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
    --steps "$STEPS" --prompt-id "$PROMPT_ID" \
    --width "$WIDTH" --height "$HEIGHT" \
    --candidate "$CAND"

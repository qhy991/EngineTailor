#!/bin/bash
# One trace-OFF performance arm for #189/#190 (fresh process, both locks).
#
# Usage: run_perf.sh <python> <timeline-experiment-dir> <snapshot> \
#                       <output-dir> <candidate> [steps]
#   candidate: "none" or "compile-whole" (text-cache compile arm).
#   Affine-qmm BM64 is the promoted runtime default; select the rollback with
#   QWENIMG_QMM_BM64=0 in the environment (unset/1 = enabled).
#   env WIDTH/HEIGHT: workload cell (default 512/512; 1024/576 for case 2)
#   env PROMPT_ID: prompt/seed cell (default composition-en; poster-zh = seed 43)
# Run arms one at a time (AB/BA order per RESULT.md); do not background.
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
CANDIDATE=${5:-none}
STEPS=${6:-40}
# Workload cell: override WIDTH/HEIGHT in the environment for the 1024x576 case
# (measure.py's own defaults are 512x512, so the 512 cell is unchanged).
WIDTH=${WIDTH:-512}
HEIGHT=${HEIGHT:-512}
PROMPT_ID=${PROMPT_ID:-composition-en}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"

# Twin/contention gate snapshot *between* runs (not while this arm runs, or
# this arm would be reported as its own twin).
bash "$HERE/contention_snapshot.sh" "$OUT/contention-before.json" || true

# orchestrate.lock_run is a package in the ticket worktree root.
cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
    --steps "$STEPS" --candidate "$CANDIDATE" \
    --width "$WIDTH" --height "$HEIGHT" --prompt-id "$PROMPT_ID"

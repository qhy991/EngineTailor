#!/bin/bash
# One trace-OFF performance arm for #195 round 10 (fresh process, both locks).
#
# Usage: run_perf.sh <python> <timeline-experiment-dir> <snapshot> <output-dir> \
#                       <step-cache-spec> [steps]
#   step-cache-spec: "off" (baseline rollback), "control" (ratio 0.01, empty
#     skip set), or a ratio in (0,1) such as 0.25 / 0.5.
#   env PROMPT_ID (default composition-en), WIDTH/HEIGHT (default 512/512).
# Run arms one at a time (AB/BA order per RESULT.md); do not background.
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
SPEC=${5:-off}
STEPS=${6:-40}
WIDTH=${WIDTH:-512}
HEIGHT=${HEIGHT:-512}
PROMPT_ID=${PROMPT_ID:-composition-en}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"

# Twin/contention gate snapshot *between* runs (not while this arm runs, or
# this arm would be reported as its own twin).
bash "$HERE/contention_snapshot.sh" "$OUT/contention-before.json" || true

# Build the extra-args word without an array: this host's /bin/bash is 3.2,
# where an empty array under `set -u` is an unbound-variable error.
EXTRA_ARGS=""
case "$SPEC" in
  off) ;;
  control) EXTRA_ARGS="--step-cache-control" ;;
  *) EXTRA_ARGS="--step-cache-ratio $SPEC" ;;
esac

# orchestrate.lock_run is a package in the ticket worktree root.
cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
    --prompt-id "$PROMPT_ID" --steps "$STEPS" --candidate none \
    --width "$WIDTH" --height "$HEIGHT" $EXTRA_ARGS

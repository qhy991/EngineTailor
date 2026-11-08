#!/bin/bash
# One locked op-level SDPA probe run for #192 round 8.
#
# Usage: run_probe.sh <python> <output-name> [extra probe args...]
#   output-name: file name under experiments/qwen-image21-sdpa-20261106/runs/
# Run runs one at a time, foreground; do not background.
set -u
PY=$1
OUT=${2:-probe.json}
shift 2 || true
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$HERE/runs"

# Twin/contention gate snapshot *between* runs (not while this run is live,
# or this run would be reported as its own twin).
bash "$HERE/../qwen-image21-qmm-tiles-20261106/contention_snapshot.sh" \
  "$HERE/runs/contention-${OUT%.json}.json" || true

cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  "$PY" "$HERE/probe_sdpa.py" --output "$OUT" "$@"

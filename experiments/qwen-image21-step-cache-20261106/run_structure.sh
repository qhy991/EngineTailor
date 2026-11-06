#!/bin/bash
# One trace-ON structure arm (12 steps) for the #194 round-9 before/after pair.
#
# Usage: run_structure.sh <python> <snapshot> <output-dir> <ratio|off>
#
# Uses the round-6 short-capture runner (it forwards --steps, tees the
# launcher log to <output-dir>.outer.log for crosscheck's exit-code integrity
# gate, and exports gpu/signpost XML).  12 steps >= StepCache.MIN_STEPS and
# 3/12 = 25% matches the 40-step ratio; a 40-step Metal System Trace bundle is
# ~3.2 GB with a >15 min save phase on this host, so the established
# short-capture convention applies.
#
# Both Metal locks are held inside by lock_measure.py — do NOT wrap this in
# orchestrate.lock_run. Trace-ON describes structure only; performance numbers
# come from the trace-OFF 40-step arms. One arm at a time.
set -u
PY=$1
SNAP=$2
OUT=$3
RATIO=$4
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
D=$ROOT/experiments/qwen-image21-timeline-m4-20261105
R=$ROOT/experiments/qwen-image21-qmm-tiles-20261106
export TIME_LIMIT=${TIME_LIMIT:-100s}
export HOLD_SECONDS=${HOLD_SECONDS:-15}
export WIDTH=${WIDTH:-512}
export HEIGHT=${HEIGHT:-512}
if [ "$RATIO" = "off" ] || [ -z "$RATIO" ]; then
  export STEP_CACHE_RATIO=""
else
  export STEP_CACHE_RATIO="$RATIO"
fi
cd "$ROOT" || exit 1
exec bash "$R/run_hardware.sh" "$PY" "$D" "$SNAP" "$OUT" none 12

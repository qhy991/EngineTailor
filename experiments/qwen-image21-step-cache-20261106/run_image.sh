#!/bin/bash
# User-facing image generation with the accepted step-cache lever (#195 round 10).
#
# Usage: run_image.sh <python> <snapshot> <output.png> [generate.py args...]
#   e.g. run_image.sh /tmp/qwenane313/bin/python <SNAP> out.png
#        run_image.sh /tmp/qwenane313/bin/python <SNAP> out.png \
#            --prompt-id poster-zh --width 1024 --height 576
#
# Ratio: --step-cache-ratio wins, else $QWENIMG_STEP_CACHE_RATIO, else 0.25.
#   0 / off / none => stock upstream loop (rollback).
#
# Holds both Metal locks for the whole draw so a user image cannot overlap a
# measurement in flight (docs/DISPATCH-TEMPLATE.md §1).  run_image.sh is the
# integration entry; generate.py owns ratio resolution and the rollback.
set -u
if [ "$#" -lt 3 ]; then
  echo "usage: $0 <python> <snapshot> <output.png> [generate.py args...]" >&2
  exit 2
fi
PY=$1
SNAP=$2
OUT=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$(dirname "$OUT")"
cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  "$PY" "$HERE/generate.py" --snapshot "$SNAP" --output "$OUT" "$@"

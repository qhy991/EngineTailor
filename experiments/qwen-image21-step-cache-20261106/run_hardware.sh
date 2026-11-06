#!/bin/bash
# Same-recorder trace-ON structure capture for #195 round 10.
#
# The target holds both Metal locks via lock_measure.py, which execs measure.py
# in place so xctrace --attach lands on the actual traced pid.  Do NOT wrap
# this script in orchestrate.lock_run: the exec wrapper already holds the locks
# and a supervisor would put the recorder and target in different process
# groups.
#
# Usage: run_hardware.sh <python> <timeline-experiment-dir> <snapshot> \
#                          <output-dir> <step-cache-spec> [steps]
#   step-cache-spec: "off" (baseline), "control", or a ratio like 0.25 / 0.5.
#   steps: denoise steps for the structure capture (default 10).  StepCache's
#     MIN_STEPS is 10, so an 8-step capture would skip nothing and could not
#     show the removed work; the established 8-step round convention does not
#     apply to this direction.  Trace-ON is analysis-only -- performance
#     numbers come from 40-step trace-OFF runs.
#   env PROMPT_ID (default composition-en), WIDTH/HEIGHT (default 512/512),
#       TIME_LIMIT (default 90s), HOLD_SECONDS (default 10).
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
SPEC=${5:-off}
STEPS=${6:-10}
TIME_LIMIT=${TIME_LIMIT:-90s}
HOLD_SECONDS=${HOLD_SECONDS:-10}
WIDTH=${WIDTH:-512}
HEIGHT=${HEIGHT:-512}
PROMPT_ID=${PROMPT_ID:-composition-en}
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
T=$(getconf DARWIN_USER_TEMP_DIR)
HERE=$(cd "$(dirname "$0")" && pwd)
D_SHIM="$D/libqwenimg_signpost.dylib"
if [ ! -f "$D_SHIM" ]; then
  echo "FATAL: signpost shim missing: $D_SHIM" >&2
  echo "build it first (Xcode SDK; the CLT 27.0 tbd is malformed on this host):" >&2
  echo "  cd $D && DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \\" >&2
  echo "    xcrun --sdk macosx clang -dynamiclib -O2 -Wno-unknown-attributes \\" >&2
  echo "      -o libqwenimg_signpost.dylib signpost_shim.c" >&2
  exit 2
fi
mkdir -p "$OUT"
# Keep the launcher log next to the run dir: crosscheck.py reads
# `$O.outer.log` to extract `xctrace exit=N` / `target exit=N` for its
# integrity gate.  Without this the analysis reports two avoidable integrity
# failures even though the exits are zero.
exec > >(tee "$OUT.outer.log") 2>&1
echo "time-limit=$TIME_LIMIT spec=$SPEC steps=$STEPS hold=$HOLD_SECONDS ${WIDTH}x${HEIGHT} prompt=$PROMPT_ID"

k0=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
df0=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')

EXTRA_ARGS=""
case "$SPEC" in
  off) ;;
  control) EXTRA_ARGS="--step-cache-control" ;;
  *) EXTRA_ARGS="--step-cache-ratio $SPEC" ;;
esac

QWENIMG_SIGNPOST=1 QWENIMG_SIGNPOST_DYLIB="$D/libqwenimg_signpost.dylib" \
  "$PY" "$HERE/lock_measure.py" \
    --lock /tmp/enginetailor-metal.lock \
    --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
    "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
      --trace "$OUT/trace.json" --attach-wait 5.0 --hold-seconds "$HOLD_SECONDS" \
      --prompt-id "$PROMPT_ID" --steps "$STEPS" --candidate none \
      --width "$WIDTH" --height "$HEIGHT" $EXTRA_ARGS \
      > "$OUT/run.log" 2>&1 &
PID=$!
echo "target pid=$PID (5 s attach wait before imports)"

sleep 0.5
xctrace record --template "Metal System Trace" --instrument "Points of Interest" \
  --attach "$PID" --time-limit "$TIME_LIMIT" --output "$OUT/hw.trace" --no-prompt \
  > "$OUT/xctrace.log" 2>&1
XC=$?
echo "xctrace exit=$XC"

wait "$PID"; TC=$?
echo "target exit=$TC"

k1=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
df1=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
echo "ktrace KB: $k0 -> $k1 (delta $((k1-k0)))"
echo "free KB:   $df0 -> $df1 (delta $((df1-df0)))"
echo "--- xctrace log ---"
cat "$OUT/xctrace.log"
echo "--- trace ---"
du -sh "$OUT/hw.trace" 2>/dev/null

GE=0
SE=0
if [ "$XC" -eq 0 ]; then
  # Both tables come from the same locked recording, same signer, same
  # snapshot -- the before/after comparison depends on that.
  xctrace export --input "$OUT/hw.trace" \
    --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' \
    --output "$OUT/gpu.xml" > "$OUT/export-gpu.log" 2>&1
  GE=$?
  echo "gpu export exit=$GE ($(wc -c < "$OUT/gpu.xml" 2>/dev/null || echo 0) bytes)"
  xctrace export --input "$OUT/hw.trace" \
    --xpath '/trace-toc/run[@number="1"]/data/table[@schema="os-signpost"]' \
    --output "$OUT/signposts.xml" > "$OUT/export-signposts.log" 2>&1
  SE=$?
  echo "signpost export exit=$SE ($(wc -c < "$OUT/signposts.xml" 2>/dev/null || echo 0) bytes)"
fi

if [ "$XC" -ne 0 ] || [ "$TC" -ne 0 ] || [ "$GE" -ne 0 ] || [ "$SE" -ne 0 ]; then exit 1; fi
exit 0

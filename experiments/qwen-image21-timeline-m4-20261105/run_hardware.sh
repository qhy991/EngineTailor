#!/bin/bash
# Run the instrumented 512x512 request and record the full hardware window.
# Invoked under orchestrate.lock_run (both Metal locks held) by RESULT.md's
# reproduction steps. Exits non-zero if either the target or xctrace failed.
#
# Usage: run_hardware.sh <python> <experiment-dir> <snapshot> <output-dir>
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
T=$(getconf DARWIN_USER_TEMP_DIR)
mkdir -p "$OUT"

k0=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
df0=$(df -k / | tail -1 | awk '{print $4}')

QWENIMG_SIGNPOST=1 QWENIMG_SIGNPOST_DYLIB="$D/libqwenimg_signpost.dylib" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
    --trace "$OUT/trace.json" --attach-wait 5.0 --hold-seconds 80 \
    > "$OUT/run.log" 2>&1 &
PID=$!
echo "target pid=$PID (5 s attach wait before imports)"

sleep 0.5
xctrace record --template "Metal System Trace" --instrument "Points of Interest" \
  --attach "$PID" --time-limit 240s --output "$OUT/hw.trace" --no-prompt \
  > "$OUT/xctrace.log" 2>&1
XC=$?
echo "xctrace exit=$XC"

wait "$PID"; TC=$?
echo "target exit=$TC"

k1=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
df1=$(df -k / | tail -1 | awk '{print $4}')
echo "ktrace KB: $k0 -> $k1 (delta $((k1-k0)))"
echo "free KB:   $df0 -> $df1 (delta $((df1-df0)))"
echo "--- xctrace log ---"
cat "$OUT/xctrace.log"
echo "--- trace ---"
du -sh "$OUT/hw.trace" 2>/dev/null

if [ "$XC" -ne 0 ] || [ "$TC" -ne 0 ]; then exit 1; fi
exit 0

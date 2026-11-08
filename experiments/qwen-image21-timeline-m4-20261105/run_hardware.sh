#!/bin/bash
# Run the instrumented 512x512 request and record the full hardware window.
# Invoked under orchestrate.lock_run (both Metal locks held) by RESULT.md's
# reproduction steps. Exits non-zero if either the target or xctrace failed.
#
# Usage: run_hardware.sh <python> <experiment-dir> <snapshot> <output-dir> [candidate]
#   candidate: "none" (default) or an optimization candidate for #178; the same
#   recorder instruments both arms so before/after timelines are comparable.
#   TIME_LIMIT (env, default 240s): xctrace recording window. The full-request
#   before/after pair uses the default; a shortened capture is only legal when
#   the comparison is scoped to a phase that lies entirely inside the window
#   (e.g. text_cache at ~9-16 s), and the RESULT must say so.
set -u
PY=$1
D=$2
SNAP=$3
OUT=$4
CANDIDATE=${5:-none}
TIME_LIMIT=${TIME_LIMIT:-240s}
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
T=$(getconf DARWIN_USER_TEMP_DIR)
mkdir -p "$OUT"
echo "time-limit=$TIME_LIMIT candidate=$CANDIDATE"

k0=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
df0=$(df -k / | tail -1 | awk '{print $4}')

QWENIMG_SIGNPOST=1 QWENIMG_SIGNPOST_DYLIB="$D/libqwenimg_signpost.dylib" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
    --trace "$OUT/trace.json" --attach-wait 5.0 --hold-seconds 80 \
    --candidate "$CANDIDATE" \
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
df1=$(df -k / | tail -1 | awk '{print $4}')
echo "ktrace KB: $k0 -> $k1 (delta $((k1-k0)))"
echo "free KB:   $df0 -> $df1 (delta $((df1-df0)))"
echo "--- xctrace log ---"
cat "$OUT/xctrace.log"
echo "--- trace ---"
du -sh "$OUT/hw.trace" 2>/dev/null

if [ "$XC" -ne 0 ] || [ "$TC" -ne 0 ]; then exit 1; fi
exit 0

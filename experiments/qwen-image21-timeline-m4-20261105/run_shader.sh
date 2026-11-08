#!/bin/bash
# Run 3: full dual-axis capture with Shader Timeline enabled.
#
# Same target/harness as run_hardware.sh, but records with a task-local
# Metal System Trace template that turns the shader profiler on (the installed
# template ships with shaderprofiler=false).  Points of Interest is still
# attached so the custom os_signpost subsystem is captured; the Core AI
# instrument is never used.
#
# Usage: run_shader.sh <python> <experiment-dir> <snapshot> <output-dir>
set -uo pipefail
PY=$1
D=$2
SNAP=$3
OUT=$4
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
SKILL="$D/../../skills/metal-profile-report/scripts"
mkdir -p "$OUT"

echo "binding shader-enabled Metal System Trace template..."
"$PY" "$SKILL/bind_shader_timeline_template.py" "$OUT/bound.tracetemplate" \
  > "$OUT/template-receipt.json" 2> "$OUT/template.err" || {
  echo "template bind failed"; cat "$OUT/template.err"; exit 3
}

T=$(getconf DARWIN_USER_TEMP_DIR)
rm -f "$T"/instruments*.ktrace
K0=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
F0=$(df -k / | tail -1 | awk '{print $4}')

QWENIMG_SIGNPOST=1 QWENIMG_SIGNPOST_DYLIB="$D/libqwenimg_signpost.dylib" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$OUT" \
  --trace "$OUT/trace.json" --attach-wait 5.0 --hold-seconds 40 \
  > "$OUT/log" 2>&1 &
TARGET=$!
echo "target pid=$TARGET (5 s attach wait before imports)"
sleep 0.5

xctrace record --template "$OUT/bound.tracetemplate" --instrument "Points of Interest" \
  --attach "$TARGET" --time-limit 240s --output "$OUT/hw.trace" --no-prompt \
  > "$OUT/xctrace.log" 2>&1
XRC=$?

wait "$TARGET"; TRC=$?

K1=$(du -sk "$T"/instruments*.ktrace 2>/dev/null | awk '{s+=$1} END{print s+0}')
F1=$(df -k / | tail -1 | awk '{print $4}')
echo "xctrace exit=$XRC"
echo "target exit=$TRC"
echo "ktrace KB: $K0 -> $K1 (delta $((K1 - K0)))"
echo "free KB:   $F0 -> $F1 (delta $((F1 - F0)))"
[ "$XRC" -eq 0 ] && [ "$TRC" -eq 0 ]

#!/bin/bash
# Full analysis pipeline for one instrumented run directory.
#
# Precondition: the run directory already contains
#   receipt.json, trace.json, gpu.xml, signposts.xml, hw.trace
# (hw.trace is the raw xctrace package and is deleted after this script).
#
# Usage: analyze_all.sh <run-dir> [breakdown.json] [shader.xml]
set -euo pipefail
O=$1
BREAKDOWN=${2:-}
SHADER_XML=${3:-}
D=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
# Short structure captures do not reproduce the frozen 40-step image; callers
# set EXPECTED_RGB to the baseline arm's hash so the A/A gate still applies.
# (Ported from the round-5 analysis fix.)
EXPECTED_RGB=${EXPECTED_RGB:-}
RGB_ARGS=()
[ -n "$EXPECTED_RGB" ] && RGB_ARGS=(--expected-rgb "$EXPECTED_RGB")
# The outer launcher log carries `xctrace exit=N` / `target exit=N`; the
# in-run xctrace.log only has the Instruments record log.
RUN_LOG="$O/xctrace.log"
[ -f "$O.outer.log" ] && RUN_LOG="$O.outer.log"

PROCESS_S=$($PY -c "import json;print(json.load(open('$O/receipt.json'))['process_seconds'])")
ANCHOR_BEGIN=$($PY -c "import json;print(json.load(open('$O/receipt.json'))['anchor_perf_begin_ns'])")
ANCHOR_END=$($PY -c "import json;print(json.load(open('$O/receipt.json'))['anchor_perf_end_ns'])")

echo "== 1/7 validate Chrome trace =="
$PY "$D/validate_trace.py" --trace "$O/trace.json" --process-seconds "$PROCESS_S" \
    --out "$O/trace-validation.json"

echo "== 2/7 software axis =="
$PY "$D/analyze_sw.py" --trace "$O/trace.json" --receipt "$O/receipt.json" \
    --out "$O/sw.json"

echo "== 3/7 signpost intervals =="
$PY "$D/parse_signposts.py" --xml "$O/signposts.xml" --out "$O/signposts.json" \
    --anchor-perf-begin-ns "$ANCHOR_BEGIN" --anchor-perf-end-ns "$ANCHOR_END"

echo "== 4/7 GPU rows + depth-0 envelope =="
$PY "$D/export_gpu.py" --xml "$O/gpu.xml" --out "$O/gpu.json" \
    --depth0-out "$O/gpu-depth0.json"

SHADER_ARGS=()
if [ -n "$SHADER_XML" ]; then
  echo "== 5a/7 shader sample window =="
  $PY "$D/analyze_shader.py" --xml "$SHADER_XML" --out "$O/shaders.json"
  SHADER_ARGS=(--shaders "$O/shaders.json")
fi

BREAKDOWN_ARGS=()
if [ -n "$BREAKDOWN" ]; then
  echo "== 5b/7 prior operator breakdown =="
  BREAKDOWN_ARGS=(--breakdown "$BREAKDOWN")
fi

echo "== 6/7 cross-validation =="
$PY "$D/crosscheck.py" --sw "$O/sw.json" --sp "$O/signposts.json" \
    --gpu "$O/gpu.json" --receipt "$O/receipt.json" --trace "$O/trace.json" \
    ${SHADER_ARGS[@]+"${SHADER_ARGS[@]}"} \
    ${BREAKDOWN_ARGS[@]+"${BREAKDOWN_ARGS[@]}"} \
    ${RGB_ARGS[@]+"${RGB_ARGS[@]}"} \
    --run-log "$RUN_LOG" --out "$O/crosscheck.json"

echo "== 7/7 timeline PNG =="
$PY "$D/render_timeline.py" --sp "$O/signposts.json" --gpu "$O/gpu.json" \
    --trace "$O/trace.json" --receipt "$O/receipt.json" \
    --out "$O/timeline.png" --title "Qwen-Image 512x512 dual-axis timeline (instrumented)"

echo "done: $O/crosscheck.json $O/timeline.png"

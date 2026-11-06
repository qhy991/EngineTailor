#!/bin/bash
# Trace-ON before/after structure capture + analysis for #195 round 10 (F5).
#
# Usage: run_structure_analysis.sh <python> <timeline-experiment-dir> <snapshot>
#                                   [steps] [out-svg]
#   default steps=10, out-svg=$A/evidence/round10_structure_pair.svg
#
# Disk: a 10-step Metal System Trace index is ~45 GB and free space is ~70 GB,
# so exactly one .trace bundle exists at a time.  Each capture is exported and
# analyzed (analyze_all.sh) and its bundle deleted before the next starts; the
# XML exports + JSONs remain for debugging.  If analysis fails the bundle is
# still deleted (disk safety) and the script stops -- the XMLs are enough to
# rerun the analysis by hand.
#
# Trace-ON is analysis-only, never a performance number (DISPATCH-TEMPLATE §1).
# Self-locking via run_hardware.sh (do NOT wrap in orchestrate.lock_run).
set -euo pipefail

A=$(cd "$(dirname "$0")" && pwd)
PY=${1:?usage: run_structure_analysis.sh <python> <timeline-dir> <snapshot> [steps] [out-svg]}
D=${2:?missing timeline-experiment dir}
SNAP=${3:?missing weights snapshot}
STEPS=${4:-10}
OUT_SVG=${5:-$A/evidence/round10_structure_pair.svg}
BREAK=${BREAK:-$HOME/Agent4Kernel/qwen-image21-q4-ane-m4-flame-20261017/reference/breakdown.json}

rgb_of() {  # <trace-off arm name>
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["rgb_sha256"])' \
    "$A/runs/$1/receipt.json"
}

run_arm() {  # <arm> <spec>
  local arm=$1 spec=$2
  local out="$A/runs/struct-$arm-${STEPS}-traceon"
  local expect
  expect=$(rgb_of "struct-$arm-${STEPS}-traceoff")
  echo "===== TRACE-ON $arm (spec=$spec, $STEPS steps, EXPECTED_RGB=${expect:0:12}…) ====="
  rm -rf "$out"
  bash "$A/run_hardware.sh" "$PY" "$D" "$SNAP" "$out" "$spec" "$STEPS"
  local analyze_rc=0
  EXPECTED_RGB=$expect PYTHON=$PY bash "$D/scripts/analyze_all.sh" "$out" "$BREAK" \
    || analyze_rc=$?
  # Always free the bundle; keep XMLs/JSONs for debugging.
  rm -rf "$out/hw.trace"
  if [ "$analyze_rc" -ne 0 ]; then
    echo "FATAL: analyze_all.sh failed for $arm (rc=$analyze_rc); trace deleted," >&2
    echo "       XMLs retained under $out for manual recovery." >&2
    exit "$analyze_rc"
  fi
}

run_arm off off
run_arm sc025 0.25

echo "===== before/after SVG ====="
"$PY" "$D/scripts/render_png_pair_svg.py" \
  "$A/runs/struct-off-${STEPS}-traceon" \
  "$A/runs/struct-sc025-${STEPS}-traceon" \
  "$OUT_SVG"
echo "STRUCTURE_DONE $OUT_SVG"

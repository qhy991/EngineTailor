#!/bin/bash
# Resumable sequential measurement campaign for #195 round 10.
#
# One measurement at a time (docs/DISPATCH-TEMPLATE.md).  Each AB/BA pair is
# one atomic run_pair.sh session (both Metal locks held across both fresh
# processes), so no other measurement can be inserted inside a bracket.
# Re-running this script skips every arm whose receipt.json is status=complete,
# so a failure mid-campaign is recovered by invoking it again.
#
# Required env: PY (venv python), D (timeline experiment dir), SNAP (weights).
# Resolution/prompt are set per step via WIDTH/HEIGHT/PROMPT_ID.
#
#   PY=/tmp/qwenane313/bin/python \
#   D=.../experiments/qwen-image21-timeline-m4-20261105 \
#   SNAP=.../snapshots/c78c0880... \
#   bash run_campaign.sh
set -eo pipefail

A=$(cd "$(dirname "$0")" && pwd)
PY=${PY:?set PY to the measurement venv python}
D=${D:?set D to the timeline experiment dir}
SNAP=${SNAP:?set SNAP to the weights snapshot}

step() { printf '\n===== %s =====\n' "$*"; }

complete() {
  local p="$A/runs/$1/receipt.json"
  [ -f "$p" ] || return 1
  "$PY" -c 'import json,sys
try:
    ok = json.load(open(sys.argv[1])).get("status") == "complete"
except Exception:
    ok = False
sys.exit(0 if ok else 1)' "$p"
}

run_pair() {  # <out-A> <spec-A> <out-B> <spec-B> [steps]
  if complete "$1" && complete "$3"; then
    step "SKIP pair $1 / $3 (both receipts complete)"
    return 0
  fi
  step "PAIR $1 ($2) -> $3 ($4), steps=${5:-40}, ${WIDTH}x${HEIGHT}, ${PROMPT_ID}"
  bash "$A/run_pair.sh" "$PY" "$D" "$SNAP" \
    "$A/runs/$1" "$2" "$A/runs/$3" "$4" "${5:-40}"
}

run_arm() {  # <out> <spec> [steps]
  if complete "$1"; then
    step "SKIP arm $1 (receipt complete)"
    return 0
  fi
  step "ARM $1 ($2), steps=${3:-40}, ${WIDTH}x${HEIGHT}, ${PROMPT_ID}"
  bash "$A/run_perf.sh" "$PY" "$D" "$SNAP" "$A/runs/$1" "$2" "${3:-40}"
}

# --------------------------------------------------------------------------
# 1. 512x512 ratio 0.5 AB/BA (composition-en, 40 steps)
# --------------------------------------------------------------------------
WIDTH=512 HEIGHT=512 PROMPT_ID=composition-en \
  run_pair perf-off-40-512-c off perf-sc050-40-512-c 0.5 40
WIDTH=512 HEIGHT=512 PROMPT_ID=composition-en \
  run_pair perf-sc050-40-512-d 0.5 perf-off-40-512-d off 40

# --------------------------------------------------------------------------
# 2. 1024x576 ratio 0.25 AB/BA (composition-en, 40 steps)
# --------------------------------------------------------------------------
WIDTH=1024 HEIGHT=576 PROMPT_ID=composition-en \
  run_pair perf-off-40-1024-e off perf-sc025-40-1024-e 0.25 40
WIDTH=1024 HEIGHT=576 PROMPT_ID=composition-en \
  run_pair perf-sc025-40-1024-f 0.25 perf-off-40-1024-f off 40

# --------------------------------------------------------------------------
# 3. 1024x576 ratio 0.5 AB/BA (composition-en, 40 steps)
# --------------------------------------------------------------------------
WIDTH=1024 HEIGHT=576 PROMPT_ID=composition-en \
  run_pair perf-off-40-1024-g off perf-sc050-40-1024-g 0.5 40
WIDTH=1024 HEIGHT=576 PROMPT_ID=composition-en \
  run_pair perf-sc050-40-1024-h 0.5 perf-off-40-1024-h off 40

# --------------------------------------------------------------------------
# 4. Poster quality arms (A007 poster-zh cells).
#    512 stock arm verifies our harness reproduces PR #170's frozen stock
#    (RGB 53c1e40e...); the 1024 baseline is the frozen stock PNG
#    (stock-poster-zh-1024x576.png, RGB 7e81a6fd...), so no 1024 stock arm.
# --------------------------------------------------------------------------
WIDTH=512 HEIGHT=512 PROMPT_ID=poster-zh run_arm quality-poster-512-off off 40
WIDTH=512 HEIGHT=512 PROMPT_ID=poster-zh run_arm quality-poster-512-sc025 0.25 40
WIDTH=512 HEIGHT=512 PROMPT_ID=poster-zh run_arm quality-poster-512-sc050 0.5 40
WIDTH=1024 HEIGHT=576 PROMPT_ID=poster-zh run_arm quality-poster-1024-sc025 0.25 40
WIDTH=1024 HEIGHT=576 PROMPT_ID=poster-zh run_arm quality-poster-1024-sc050 0.5 40

# --------------------------------------------------------------------------
# 5. Structure (F5) trace-OFF A/A at 10 steps: MIN_STEPS=10 means ratio 0.25
#    selects round(2.5)=2 skipped steps (8 steps would select 0).  The
#    trace-ON counterparts and analyze_all.sh run in a separate supervised
#    step after this, using these arms' own RGB hashes as EXPECTED_RGB.
# --------------------------------------------------------------------------
WIDTH=512 HEIGHT=512 PROMPT_ID=composition-en \
  run_pair struct-off-10-traceoff off struct-sc025-10-traceoff 0.25 10

step "CAMPAIGN_PERF_DONE (trace-OFF arms; trace-ON structure + analysis next)"

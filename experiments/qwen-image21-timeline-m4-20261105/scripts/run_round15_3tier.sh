#!/bin/bash
# Round 15 (#210, Multi-SA leg 2): fresh-process before/after at 512² / 1024² / 1328².
#   before = stock path (QWENIMG_QMM_BM64=0, step-cache off)
#   after  = current tip (BM64 default-on, --step-cache-ratio 0.25)
# Discipline: dual Metal locks per arm, fresh process per arm, trace-OFF,
# swap recorded around every arm, one measurement at a time.
set -u

PY=/tmp/qwenane313/bin/python
ROOT=$(git rev-parse --show-toplevel)  # archived copy: original run executed in the qwen-image-hires-a7e320efc19d worktree @ 0d18928
D=$ROOT/experiments/qwen-image21-timeline-m4-20261105
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d
RUNS=$D/runs/r15-combined-3tier
mkdir -p "$RUNS"
cd "$ROOT"

LOG=$RUNS/runner.log
: > "$LOG"

ACQ_TIMEOUT=${ACQ_TIMEOUT:-21600}   # 6 h: queue behind the dlite line if needed

arm_done () {
  # resume support: skip arms whose receipt already says complete
  local rcpt="$RUNS/$1/receipt.json"
  [ -f "$rcpt" ] && grep -q '"status": "complete"' "$rcpt"
}

run_arm () {
  local name=$1; shift
  if arm_done "$name"; then
    echo "=== $name SKIP (already complete) $(date -u +%FT%TZ)" >> "$LOG"
    return 0
  fi
  {
    echo "=== $name start $(date -u +%FT%TZ)"
    vm_stat | grep -iE "swap|pageouts" | tr '\n' ' '; echo
  } >> "$LOG"
  local t0=$SECONDS
  "$@" >> "$LOG" 2>&1
  local rc=$?
  {
    echo "=== $name end $(date -u +%FT%TZ) wall=$((SECONDS-t0))s rc=$rc"
    vm_stat | grep -iE "swap|pageouts" | tr '\n' ' '; echo
  } >> "$LOG"
  return $rc
}

locks=(-m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock
       --lock "$HOME/.cache/enginetailor/metal-measure.lock"
       --acquire-order argument --acquire-timeout $ACQ_TIMEOUT --)

# ---- 512² pair ----
run_arm before-512x512 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/before-512x512" \
  --width 512 --height 512 --steps 40

run_arm after-512x512 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/after-512x512" \
  --width 512 --height 512 --steps 40 --step-cache-ratio 0.25

# ---- 1024² pair ----
run_arm before-1024x1024 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/before-1024x1024" \
  --width 1024 --height 1024 --steps 40

run_arm after-1024x1024 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/after-1024x1024" \
  --width 1024 --height 1024 --steps 40 --step-cache-ratio 0.25

# ---- 1328² pair ----
run_arm before-1328x1328 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/before-1328x1328" \
  --width 1328 --height 1328 --steps 40

run_arm after-1328x1328 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/after-1328x1328" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

echo "=== ALL DONE $(date -u +%FT%TZ)" >> "$LOG"

#!/bin/bash
# Round 16 (#214) follow-up per Lead comment 6704449095: re-measure with the
# min-tail eligibility build (QWENIMG_QMM_RAGGED_MIN_TAIL default 32;
# dispatch-identical to the no-threshold build at every measured tier).
#   ragged-on  = default env, step-cache 0.25
#   ragged-off = QWENIMG_QMM_RAGGED=0, step-cache 0.25
# Arms reuse the sibling analyzer's names; receipts land in this worktree's
# timeline runs dir.  1328^2 B2/A2 complete the AB/BA second pair.
# Discipline: dual Metal locks per arm, fresh process, trace-OFF, vm_stat
# swap around every arm, resume via receipt status.
set -u

PY=/tmp/qwenane313/bin/python
ROOT=$(git rev-parse --show-toplevel)
D=$ROOT/experiments/qwen-image21-timeline-m4-20261105
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d
RUNS=$D/runs/r16-ragged
mkdir -p "$RUNS"
cd "$ROOT"

LOG=$RUNS/runner-min-tail.log
: > "$LOG"

ACQ_TIMEOUT=${ACQ_TIMEOUT:-21600}

arm_done () {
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

run_arm c-512-ragged-on "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/c-512-ragged-on" \
  --width 512 --height 512 --steps 40 --step-cache-ratio 0.25

run_arm c-512-ragged-off env QWENIMG_QMM_RAGGED=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/c-512-ragged-off" \
  --width 512 --height 512 --steps 40 --step-cache-ratio 0.25

run_arm c-576-ragged-on "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/c-576-ragged-on" \
  --width 1024 --height 576 --steps 40 --step-cache-ratio 0.25

run_arm c-576-ragged-off env QWENIMG_QMM_RAGGED=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/c-576-ragged-off" \
  --width 1024 --height 576 --steps 40 --step-cache-ratio 0.25

run_arm B2-1328-ragged-on "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/B2-1328-ragged-on" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

run_arm A2-1328-ragged-off env QWENIMG_QMM_RAGGED=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/A2-1328-ragged-off" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

echo "=== ALL DONE $(date -u +%FT%TZ)" >> "$LOG"

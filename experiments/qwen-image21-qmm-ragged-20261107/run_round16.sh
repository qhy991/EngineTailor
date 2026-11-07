#!/bin/bash
# Round 16 (#214): BM64 ragged-M — 3-tier A/A (bit-exact, step-cache off) +
# 1328^2 paired AB/BA perf (step-cache 0.25 on both arms).
#   A/A candidate = default env (BM64 default-on + ragged default-on)
#   A/A reference = stock path (QWENIMG_QMM_BM64=0)
#   AB/BA arm A   = default env (ragged on)  + --step-cache-ratio 0.25
#   AB/BA arm B   = QWENIMG_QMM_BM64_RAGGED=0 + --step-cache-ratio 0.25
#       (B reproduces the round-15 after behaviour at 1328^2, where BM64
#        contributed zero: all 461 qmm calls hit M_not_divisible_by_BM)
# Discipline: dual Metal locks per arm, fresh process per arm, trace-OFF,
# swap recorded around every arm, one measurement at a time.
set -u

PY=/tmp/qwenane313/bin/python
ROOT=$(git rev-parse --show-toplevel)
D=$ROOT/experiments/qwen-image21-timeline-m4-20261105
E=$ROOT/experiments/qwen-image21-qmm-ragged-20261107
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d
RUNS=$E/runs/r16-ragged
mkdir -p "$RUNS"
cd "$ROOT"

LOG=$RUNS/runner.log
: > "$LOG"

ACQ_TIMEOUT=${ACQ_TIMEOUT:-21600}   # 6 h: queue behind the dlite line if needed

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

# ---- A/A pairs (step-cache OFF; candidate vs stock reference) ----
run_arm aa-cand-512x512 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-cand-512x512" \
  --width 512 --height 512 --steps 40

run_arm aa-ref-512x512 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-ref-512x512" \
  --width 512 --height 512 --steps 40

run_arm aa-cand-1024x576 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-cand-1024x576" \
  --width 1024 --height 576 --steps 40

run_arm aa-ref-1024x576 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-ref-1024x576" \
  --width 1024 --height 576 --steps 40

run_arm aa-cand-1328x1328 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-cand-1328x1328" \
  --width 1328 --height 1328 --steps 40

run_arm aa-ref-1328x1328 env QWENIMG_QMM_BM64=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/aa-ref-1328x1328" \
  --width 1328 --height 1328 --steps 40

# ---- 1328^2 paired AB/BA (step-cache 0.25 on both arms) ----
run_arm abba-A1-1328x1328 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/abba-A1-1328x1328" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

run_arm abba-B1-1328x1328 env QWENIMG_QMM_BM64_RAGGED=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/abba-B1-1328x1328" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

run_arm abba-B2-1328x1328 env QWENIMG_QMM_BM64_RAGGED=0 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/abba-B2-1328x1328" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

run_arm abba-A2-1328x1328 "$PY" "${locks[@]}" \
  "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$RUNS/abba-A2-1328x1328" \
  --width 1328 --height 1328 --steps 40 --step-cache-ratio 0.25

echo "=== ALL DONE $(date -u +%FT%TZ)" >> "$LOG"

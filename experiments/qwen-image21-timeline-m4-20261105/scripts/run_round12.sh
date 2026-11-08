#!/bin/bash
# #200 round 12 — long-prompt mechanism probe runner.
#
# Runs the trace-OFF, step-cache-off per-step timing arms for the token-axis
# experiment (short / medium / long prompt) and the forced-eval diagnostic
# arms (short / long) that split each denoise step into attention / MLP / other
# GPU time.  One fresh process per arm, sequential, each under both Metal
# locks.  Usage:
#
#   bash experiments/qwen-image21-timeline-m4-20261105/scripts/run_round12.sh \
#       <steps> <arm>[,<arm>...]
#
# arms: mech-short, mech-medium, mech-long, diag-short, diag-long
set -u
STEPS=${1:?steps required}
ARMS=${2:?comma-separated arms required}
PY=/tmp/qwenane313/bin/python
D=experiments/qwen-image21-timeline-m4-20261105
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d
OUTROOT=$D/runs/round12
mkdir -p "$OUTROOT"

run_arm() {
  local arm=$1
  local prompt cand suffix out w h
  w=1024; h=1024
  case "$arm" in
    mech-short)  prompt=composition-en; cand=none;    suffix=mech-short ;;
    mech-medium) prompt=medium-zh;      cand=none;    suffix=mech-medium ;;
    mech-long)   prompt=long-zh;        cand=none;    suffix=mech-long ;;
    diag-short)  prompt=composition-en; cand=longprompt-diag; suffix=diag-short ;;
    diag-long)   prompt=long-zh;        cand=longprompt-diag; suffix=diag-long ;;
    cap512-long) prompt=long-zh;        cand=token-cap; suffix=cap512-long ;;
    cap512-short) prompt=composition-en; cand=token-cap; suffix=cap512-short ;;
    cap512-comp512) prompt=composition-en; cand=token-cap; suffix=cap512-comp512; w=512; h=512 ;;
    cap512-comp1024) prompt=composition-en; cand=token-cap; suffix=cap512-comp1024; w=1024; h=576 ;;
    cap512-poster512) prompt=poster-zh; cand=token-cap; suffix=cap512-poster512; w=512; h=512 ;;
    cap512-poster1024) prompt=poster-zh; cand=token-cap; suffix=cap512-poster1024; w=1024; h=576 ;;
    *) echo "unknown arm: $arm" >&2; return 2 ;;
  esac
  out=$OUTROOT/${suffix}-${STEPS}step
  mkdir -p "$out"
  echo "=== arm=$arm prompt=$prompt candidate=$cand ${w}x${h} steps=$STEPS out=$out ==="
  $PY -m orchestrate.lock_run \
      --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock \
      --acquire-order argument --acquire-timeout 600 \
      -- \
      $PY "$D/measure.py" --snapshot "$SNAP" --output "$out" \
          --prompt-id "$prompt" --width "$w" --height "$h" \
          --steps "$STEPS" --candidate "$cand" \
          --token-cap 512 \
          > "$out/run.log" 2>&1
  local rc=$?
  echo "arm=$arm exit=$rc"
  if [ $rc -ne 0 ]; then
    echo "--- tail of $out/run.log ---"
    tail -40 "$out/run.log"
  fi
  return $rc
}

IFS=',' read -ra LIST <<< "$ARMS"
for arm in "${LIST[@]}"; do
  run_arm "$arm" || exit $?
done
echo "ALL ARMS DONE steps=$STEPS"

#!/bin/zsh
# Shipped-default (5632 int8 + 1248 fp16 = 6880/12288 ANE) forward breakdown at several T.
# Run under orchestrate.lock_run only; one fresh process per T.
set -eu
cd /Users/haiyan-mini/src/EngineTailor/shortctx-breakdown-ca7b6497d928
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
# Re-check the issue's start gate on the lock-held path (the queue may have waited while
# a sibling lane wrote). Bounded so it cannot hold the device indefinitely.
for attempt in {1..40}; do
  FREE_KB=$(df -k /Users/haiyan-mini | awk 'NR==2{print $4}')
  USED_MB=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); unit=substr(v,length(v),1); sub(/[MG]$/,"",v); printf "%d", (unit=="G"? v*1024 : v); exit}}')
  if [ "$FREE_KB" -ge $((20 * 1024 * 1024)) ] && [ "$USED_MB" -le 3584 ]; then
    echo "gate ok free_kb=$FREE_KB swap_used_mb=$USED_MB"
    break
  fi
  echo "gate wait attempt=$attempt free_kb=$FREE_KB swap_used_mb=$USED_MB"
  sleep 15
done
if [ "$FREE_KB" -lt $((20 * 1024 * 1024)) ] || [ "$USED_MB" -gt 3584 ]; then
  echo "ABORT: disk/swap start gate not met after 10 min"
  exit 3
fi
for t in 100 480 850 1024 1850; do
  echo "=== shipped T $t start $(date +%H:%M:%S)"
  "$PY" experiments/clef-short-context-breakdown-20261112/breakdown_probe.py \
    --phase forward --t "$t" \
    --output "runs/clef-short-context-breakdown-20261112/evidence/shipped-T${t}.json"
  echo "=== shipped T $t done $(date +%H:%M:%S)"
done

# Same window, same protocol: the 78.125% opt-in candidate (imports the PR #301 worktree).
zsh experiments/clef-short-context-breakdown-20261112/run_candidate_8352.sh

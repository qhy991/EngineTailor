#!/bin/zsh
# The 78.125% candidate (8352 int8 + 1248 fp16 = 9600/12288 ANE) on the opt-in branch
# (PR #301 worktree), measured with the same probe. READ-ONLY: the candidate worktree is
# imported, not modified; the probe only wraps runtime objects.
set -eu
cd /Users/haiyan-mini/src/EngineTailor/shortctx-breakdown-ca7b6497d928
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
export CLEF_TIMELINE_REPO=/Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
export CLEF_ANE_INT8=8352
# Re-check the issue's start gate before the candidate arm (the shipped arm may have
# changed the swap ledger); bounded, same threshold as the shipped script.
for attempt in {1..20}; do
  FREE_KB=$(df -k /Users/haiyan-mini | awk 'NR==2{print $4}')
  USED_MB=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); unit=substr(v,length(v),1); sub(/[MG]$/,"",v); printf "%d", (unit=="G"? v*1024 : v); exit}}')
  if [ "$FREE_KB" -ge $((20 * 1024 * 1024)) ] && [ "$USED_MB" -le 3584 ]; then
    echo "candidate gate ok free_kb=$FREE_KB swap_used_mb=$USED_MB"
    break
  fi
  echo "candidate gate wait attempt=$attempt free_kb=$FREE_KB swap_used_mb=$USED_MB"
  sleep 15
done
if [ "$FREE_KB" -lt $((20 * 1024 * 1024)) ] || [ "$USED_MB" -gt 3584 ]; then
  echo "ABORT: candidate disk/swap start gate not met after 5 min"
  exit 3
fi
for t in 480 850 1850; do
  echo "=== candidate-8352 T $t start $(date +%H:%M:%S)"
  "$PY" experiments/clef-short-context-breakdown-20261112/breakdown_probe.py \
    --phase forward --t "$t" \
    --output "runs/clef-short-context-breakdown-20261112/evidence/candidate-8352-T${t}.json"
  echo "=== candidate-8352 T $t done $(date +%H:%M:%S)"
done

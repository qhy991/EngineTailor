#!/bin/zsh
# Wait for the issue's >=20 GiB disk gate and a settled swap, then queue on both Metal locks
# with the canonical sorted blocking acquisition and run the shipped-default breakdown.
# The process waits on the first sorted lock without holding the second, which is the same
# order every orchestrate.lock_run lane here uses.
set -u
cd /Users/haiyan-mini/src/EngineTailor/shortctx-breakdown-ca7b6497d928
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
NEED_KB=$((20 * 1024 * 1024))
while true; do
  FREE_KB=$(df -k /Users/haiyan-mini | awk 'NR==2{print $4}')
  HELD=$(lsof /tmp/enginetailor-metal.lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock 2>/dev/null | tail -n +2 | wc -l | tr -d ' ')
  USED_MB=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); unit=substr(v,length(v),1); sub(/[MG]$/,"",v); printf "%d", (unit=="G"? v*1024 : v); exit}}')
  echo "$(date +%H:%M:%S) free_kb=$FREE_KB lock_holders=$HELD swap_used_mb=$USED_MB"
  # The issue's disk gate is >=20 GiB; a settled swap (<3.5 GiB used) is the same settle
  # rule the sibling lane uses, and keeps the first timed pass out of page pressure.
  if [ "$FREE_KB" -ge "$NEED_KB" ] && [ -n "$USED_MB" ] && [ "$USED_MB" -le 3584 ]; then
    break
  fi
  sleep 5
done
# Sorted blocking acquisition. An ordered all-or-release retry loop lost every window to
# the sibling's blocking caller, so this process queues behind it instead.
exec "$PY" -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock \
  -- zsh experiments/clef-short-context-breakdown-20261112/run_shipped.sh

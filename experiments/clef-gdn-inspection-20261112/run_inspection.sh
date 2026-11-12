#!/bin/zsh
# Round-47 GDN inspection (issue #322): the issue's start gate, then both Metal locks in the
# canonical sorted blocking order, then one fresh process per phase.
#
#   zsh experiments/clef-gdn-inspection-20261112/run_inspection.sh
#
# Gate (issue #322 / round 45-46): disk >= 20 GiB free, swap used <= 3.5 GiB, no lock holder.
set -u
cd /Users/haiyan-mini/src/EngineTailor/gdn-breakdown-8a3ee6ee6985
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
NEED_KB=$((20 * 1024 * 1024))
OUT=runs/clef-gdn-inspection-20261112/evidence
mkdir -p "$OUT"

for attempt in {1..40}; do
  FREE_KB=$(df -k /Users/haiyan-mini | awk 'NR==2{print $4}')
  USED_MB=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); unit=substr(v,length(v),1); sub(/[MG]$/,"",v); printf "%d", (unit=="G"? v*1024 : v); exit}}')
  if [ "$FREE_KB" -ge "$NEED_KB" ] && [ "$USED_MB" -le 3584 ]; then
    echo "gate ok free_kb=$FREE_KB swap_used_mb=$USED_MB"
    break
  fi
  echo "gate wait attempt=$attempt free_kb=$FREE_KB swap_used_mb=$USED_MB"
  sleep 15
done
if [ "$FREE_KB" -lt "$NEED_KB" ] || [ "$USED_MB" -gt 3584 ]; then
  echo "ABORT: disk/swap start gate not met after 10 min"
  exit 3
fi

for phase in forward scaling; do
  echo "=== $phase start $(date +%H:%M:%S)"
  "$PY" -m orchestrate.lock_run \
    --lock /tmp/enginetailor-metal.lock \
    --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock \
    -- "$PY" experiments/clef-gdn-inspection-20261112/gdn_probe.py \
       --phase "$phase" --t 480 --output "$OUT/${phase}-T480.json"
  rc=$?
  echo "=== $phase exit $rc $(date +%H:%M:%S)"
  [ $rc -ne 0 ] && exit $rc
done

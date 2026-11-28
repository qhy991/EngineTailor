#!/bin/sh
# oracle-gate-discriminators-a: Part B.2-4, run only after the M2 sweep is done
# (a single GPU client at a time).
cd /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a
. runs/oracle-gate-discriminators-a/env.sh
D=runs/oracle-gate-discriminators-a
while ! grep -q 'CHAIN-01 COMPLETE' $D/logs/chain-01.log 2>/dev/null; do sleep 20; done
python $D/run_harness.py \
    --dumps $D/runs/m4-water-107/stock-dump \
    --out $D/results/m4-harness.json \
    --segments 0,2288,2644,34900,2288,2644 \
    --steps 0,6,19 --blocks 2,25,47 > $D/logs/harness-01.log 2>&1
echo "HARNESS-01 COMPLETE rc=$?" >> $D/logs/harness-01.log

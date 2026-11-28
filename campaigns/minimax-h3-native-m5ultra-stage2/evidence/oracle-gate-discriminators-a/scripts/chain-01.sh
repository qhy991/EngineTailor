#!/bin/sh
# oracle-gate-discriminators-a: the M2 sweep on the final instrument build.
# Serial: one model process at a time (runner.run_cell holds the Metal lock).
cd /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a
. runs/oracle-gate-discriminators-a/env.sh
D=runs/oracle-gate-discriminators-a
# Part B.1 dumps + the zero-floor check of this build.
python $D/run_dump.py --cell m4-water-107 --steps 0,6,13,19 \
    --out $D/runs >> $D/logs/chain-01.log 2>&1
# The rest of the section 2A controls, in an order that puts the rule's inputs first.
python $D/run_controls.py --cell m4-water-107 --steps 0,6,13,19 --out $D/runs \
    --only R_attn,n1,r0,hm,k2f,q1,g0,R_gemm >> $D/logs/chain-01.log 2>&1
echo "CHAIN-01 COMPLETE" >> $D/logs/chain-01.log

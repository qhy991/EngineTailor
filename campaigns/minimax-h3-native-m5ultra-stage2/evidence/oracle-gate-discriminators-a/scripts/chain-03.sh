#!/bin/sh
# oracle-gate-discriminators-a: (1) the op-level BF16-class check of the p6
# implementation using the engine's own compiled shader source (TASK 1.2), then
# (2) Part C, the M1 free-running runs.  Runs only after the Part B harness is
# done: one GPU client at a time.
cd /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a
. runs/oracle-gate-discriminators-a/env.sh
D=runs/oracle-gate-discriminators-a
while ! grep -q 'HARNESS-01 COMPLETE' $D/logs/harness-01.log 2>/dev/null; do sleep 20; done

# (1) K1 exactly as the engine compiled it (build-diag/src/h3_shaders.metal,
#     MTLMathModeSafe + H3_METAL_HAS_TENSOR=1), one op-harness pass.
cd $D/harness
H3_DIAG_STEPS=0,6,19 H3_DIAG_BLOCKS=2,25,47 ./attn_bench \
    --real "$(cd /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a && pwd)/$D/runs/m4-water-107/stock-dump" \
    --engine-head-major --kernels attn_nax_bf16 \
    --metal /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a/$D/build-diag/src/h3_shaders.metal \
    --out /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a/$D/results/m4-engine-k1.json \
    > /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a/$D/logs/harness-engine-k1.log 2>&1
echo "ENGINE-K1 COMPLETE rc=$?" >> /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a/$D/logs/harness-engine-k1.log

# (2) Part C.
cd /Users/infini-studio/Research/enginetailor-oracle-gate-discriminators-a
python $D/run_m1.py --cell m4-water-107 --out $D/runs --only n1,k2f >> $D/logs/m1-01.log 2>&1
echo "M1-01 COMPLETE" >> $D/logs/m1-01.log

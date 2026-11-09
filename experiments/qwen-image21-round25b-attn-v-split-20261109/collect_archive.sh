#!/bin/zsh
# Collect the A/B receipts into the EngineTailor run archive layout (#242).
set -eu
ROOT=/Users/haiyan-mini/Agent4Kernel/apxinf-wt/attn-q-split-open-cake
RUNS=$ROOT/exp/runs
ET=/Users/haiyan-mini/src/EngineTailor/ane-attention-projections-03cec2c5fd2c
DEST=$ET/experiments/qwen-image21-round25b-attn-v-split-20261109
mkdir -p $DEST/arms
cp $ROOT/../base-r25/.git/HEAD /dev/null 2>/dev/null || true
# Implementation diff (source only; exp/ harness stays in the repo worktree)
cd $ROOT && git diff origin/main -- crates/ doc/ > $DEST/attn_v_split.diff
# Per-arm receipts: run.log (full), swap.txt, trace.json
for arm in a1 b1 base1 b2 a2 base2; do
  [ -d $RUNS/$arm ] || continue
  mkdir -p $DEST/arms/$arm
  cp $RUNS/$arm/run.log $DEST/arms/$arm/ 2>/dev/null || true
  cp $RUNS/$arm/swap.txt $DEST/arms/$arm/ 2>/dev/null || true
  cp $RUNS/$arm/trace.json $DEST/arms/$arm/ 2>/dev/null || true
done
# Parity + rollback + timing summary from the driver
cp $RUNS/driver.log $DEST/ 2>/dev/null || true
echo "collected into $DEST"

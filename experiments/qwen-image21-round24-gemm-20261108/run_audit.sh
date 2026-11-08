#!/bin/bash
# Round 24 (#237): qmm roofline audit microbenchmark under both Metal locks.
# One foreground measurement; records swapusage around the whole bench.
set -u
ROOT=$(git rev-parse --show-toplevel)
WORKTREE=$HOME/src/apxinf-metal/qmm-roofline-round24-b97b2b59
TARGET=$HOME/src/apxinf-metal/text-encode-cache-67df2928c357/target
BIN=$TARGET/release/examples/qmm_roofline_audit
OUT=${1:-/tmp/r24/qmm_roofline.json}
mkdir -p /tmp/r24

sysctl vm.swapusage > /tmp/r24/swap_before.txt
python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  env DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib "$BIN" "$OUT" 2>&1 | tee /tmp/r24/bench.log
rc=$?
sysctl vm.swapusage > /tmp/r24/swap_after.txt
echo "bench rc=$rc" | tee -a /tmp/r24/bench.log
exit $rc

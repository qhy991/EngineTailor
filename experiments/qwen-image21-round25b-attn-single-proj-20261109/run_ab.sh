#!/bin/zsh
# to_v contracted-split A/B (#242 owner protocol): same binary, fresh process
# per arm, same window, reversed reruns (ABBA), swap gate per arm, ANE
# programs evicted between share changes.
set -u
ROOT=/Users/haiyan-mini/Agent4Kernel/apxinf-wt/attn-q-split-open-cake
CAND=$ROOT/target/release/apxinf
BASE=${BASE_BIN:-$ROOT/../base-r25/target/release/apxinf}
SNAP=/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d
OUT=${1:-$ROOT/exp/runs}
VCOLS=${VCOLS:-2048}
export DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib
export APXINF_QWEN_IMAGE_TIMING=1
P="still life composition on a wooden table: a ceramic bowl of ripe oranges, a glass pitcher of water catching the afternoon light, a folded linen cloth, and a sprig of rosemary. Soft directional window light, shallow depth of field, warm natural tones. No writing, no text, no letters anywhere in the image."
mkdir -p $OUT

swap_used() { sysctl vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
swapouts() { vm_stat | awk '/Swapouts/{print $NF}'; }

run() {  # name binary vcols
  local n=$1 bin=$2 vc=$3
  local o=$OUT/$n; mkdir -p $o
  local su=$(swap_used); local so=$(swapouts)
  if (( $(echo "$su > 8192" | bc -l) )); then
    echo "REDLINE: swap used ${su} MB > 8192 before $n; skipping" >&2; return 1
  fi
  echo "=== $n vcols=$vc swap=${su}MB swapouts=$so $(date +%H:%M:%S) ==="
  # Note: /usr/bin/env strips DYLD_* on this macOS, so the arm variables go
  # on as shell-inline prefixes, not through env.
  APXINF_QWEN_IMAGE_ANE_V_COLS=$vc APXINF_QWEN_IMAGE_ANE_TRACE=$o/trace.json \
    $bin generate-image --model $SNAP --model-variant auto --step-cache-ratio 0.25 \
      --prompt "$P" --width 512 --height 512 --seed 42 --steps 40 \
      --output $o/image.ppm > $o/run.log 2>&1
  grep -E "ANE.*(disabled|admitted|to_v share)|memory gate|Generated in|ane_block|attn_predict|v_programs|ignored" $o/run.log | tail -6
  echo "swapouts_delta=$(( $(swapouts) - so ))" | tee $o/swap.txt
  if ! grep -q "Generated in" $o/run.log; then echo "ARM FAILED: $n" >&2; return 1; fi
  sleep 45
}

# ABBA with the base binary interleaved for the rollback anchor.
run a1 $CAND 0
run b1 $CAND $VCOLS
run base1 $BASE 0
run b2 $CAND $VCOLS
run a2 $CAND 0
run base2 $BASE 0

echo "=== parity ==="
for b in b1 b2; do
  python3 $ROOT/exp/compare_ppm.py $OUT/a1/image.ppm $OUT/$b/image.ppm || true
done
echo "=== rollback byte-identity (candidate share-off vs base) ==="
cmp -s $OUT/a1/image.ppm $OUT/base1/image.ppm && echo "a1 == base1 byte-identical" || echo "a1 != base1"
cmp -s $OUT/a2/image.ppm $OUT/base2/image.ppm && echo "a2 == base2 byte-identical" || echo "a2 != base2"
cmp -s $OUT/base1/image.ppm $OUT/base2/image.ppm && echo "base1 == base2 (engine deterministic)" || echo "base1 != base2"
echo "=== timing summary ==="
for n in a1 b1 base1 b2 a2 base2; do
  printf "%-6s " $n; grep -E "Generated in" $OUT/$n/run.log | tail -1
  printf "       "; grep -E "ane_block" $OUT/$n/run.log | tail -1
done
echo ALLDONE

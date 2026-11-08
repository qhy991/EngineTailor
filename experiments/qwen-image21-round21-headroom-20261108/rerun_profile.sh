#!/bin/bash
# Round 21: quarantine the first profile runs (their windows overlapped my own
# MLX probe scripts -- GPU contention I introduced; see RESULT process events)
# and rerun them cleanly. Bit-level anchors already matched on the first runs;
# the rerun is for trustworthy per-step/segment timing.
set -euo pipefail
cd /Users/haiyan-mini/src/EngineTailor/remaining-space-profile-82dcefab5066
for a in profile-long-512x512 profile-comp-512x512 profile-comp-1024x576; do
  if [ -d "/tmp/r21/$a" ]; then mv "/tmp/r21/$a" "/tmp/r21/$a-probe-overlap"; fi
done
exec /tmp/qwenane313/bin/python experiments/qwen-image21-round21-headroom-20261108/run_round21.py profile

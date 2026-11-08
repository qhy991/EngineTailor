#!/bin/bash
# Quarantine the environment-contaminated arms and rerun them in the quiet window:
#  - tier-comp-1024x576-B  (window overlapped dlite bench startup: swap +36,940)
#  - tier-comp-1328x1328-A (receipt window included 20.3 min of queue time while
#    the dlite bench was alive: swap +12,260,137 pages attributed to that window)
set -u
cd "$(git rev-parse --show-toplevel)"
R=experiments/qwen-image21-text-prefetch-20261107

mv /tmp/r17/tier-comp-1024x576-B /tmp/r17/tier-comp-1024x576-B-tainted
mv /tmp/r17/tier-comp-1328x1328-A /tmp/r17/tier-comp-1328x1328-A-tainted
python3 $R/run_round17.py tiers

#!/bin/bash
# Inner sequence: executed UNDER both Metal locks by run_all.sh (do not call directly).
# One process per group so the Core ML footprint of a family cannot pollute the next
# family's resident-memory deltas (lessons L38).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python

echo "== atlas groups start: $(date -u +%FT%TZ) =="
echo "-- vm_stat wired / swap at start:"
vm_stat | grep -E "wired|Pages free" || true
sysctl vm.swapusage

"$PY" "$HERE/atlas_probe.py" smoke --outdir "$HERE"
for g in mlp-m5-fp16 mlp-m5-int8pc mlp-q35-fp16 mlp-q35-int8pc qkv normrope sdpa conv1d handoff; do
  echo "== group $g: $(date -u +%FT%TZ) =="
  "$PY" "$HERE/atlas_probe.py" "$g" --outdir "$HERE"
done

echo "-- vm_stat wired / swap at end:"
vm_stat | grep -E "wired|Pages free" || true
sysctl vm.swapusage
echo "== atlas groups done: $(date -u +%FT%TZ) =="

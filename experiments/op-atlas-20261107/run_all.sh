#!/bin/bash
# op-atlas-20261107: measurement-only ANE x GPU vertical slice (issue #211).
# Acquires the host's two shared Metal locks for the whole session (blocks until the
# active round releases them), runs the group sequence, then finalizes outside the locks.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python

mkdir -p "$HOME/.cache/enginetailor"
"$PY" "$HERE/../../orchestrate/lock_run.py" \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  -- bash "$HERE/run_groups.sh"

# finalize = pure file IO (manifest.json + index.md); no Metal work, locks released first.
"$PY" "$HERE/atlas_probe.py" finalize --outdir "$HERE"

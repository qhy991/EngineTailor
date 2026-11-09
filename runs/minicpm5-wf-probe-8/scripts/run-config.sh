#!/bin/bash
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SCR="$ROOT/runs/minicpm5-wf-probe-8/scripts"
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
cd "$ROOT"
export WF_SCRIPTS="$SCR" WF_OUT="$ROOT/runs/minicpm5-wf-probe-8/evidence"
export ENGINETAILOR_MODEL_DIR=/Users/haiyan-mini/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52
exec "$PY" -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  -- "$PY" "$SCR/wf_config_gate.py" "$@"

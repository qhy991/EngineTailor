#!/bin/bash
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT=/Users/haiyan-mini/Agent4Kernel/et-arm-residency
SCR=/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
cd "$ROOT"
export WF_SCRIPTS="$SCR" WF_OUT=/tmp/wf-rot WF_ROUNDS=10
export ENGINETAILOR_MODEL_DIR=/Users/haiyan-mini/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52
"$PY" /tmp/arm-live/wf_int8_compile42.py
exec "$PY" -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  -- "$PY" /tmp/arm-live/wf_rotation_cost.py

#!/bin/bash
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT=/Users/haiyan-mini/Agent4Kernel/et-arm-residency
SCR=/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
cd "$ROOT"
export WF_SCRIPTS="$SCR" WF_OUT=/tmp/wf-ctl1 WF_ROUNDS=6
exec "$PY" -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  -- "$PY" /tmp/arm-live/wf_int8_control1.py

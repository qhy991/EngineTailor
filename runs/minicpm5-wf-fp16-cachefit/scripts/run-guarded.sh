#!/bin/bash
# probe-8 guarded fp16/mixed staged run. Usage:
#   WF_MLX_CACHE_MB=256 WF_MODE=residency bash run-guarded.sh
#   WF_MLX_CACHE_MB=256 WF_OUT=/tmp/wf-p8/full-256 bash run-guarded.sh
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT=/Users/haiyan-mini/src/EngineTailor/wavefront-gate-eea5096af516
SCR=/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
cd "$ROOT"
export TMPDIR=/tmp
export WF_SCRIPTS="$SCR"
export WF_OUT="${WF_OUT:-/tmp/wf-p8/run}"
export WF_MODE="${WF_MODE:-full}"
export WF_MLX_CACHE_MB="${WF_MLX_CACHE_MB:-1024}"
export ENGINETAILOR_MODEL_DIR=/Users/haiyan-mini/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52
exec "$PY" -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" \
  -- "$PY" "$ROOT/runs/minicpm5-wf-fp16-cachefit/scripts/wf_fp16_guarded.py"

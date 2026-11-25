#!/bin/zsh
# TASK native-stage2-timeline-a: one model process under the shared accelerator lock, oMLX-bundled interpreter.
# usage: run.sh prod|gpu1cb OUT_JSON
set -u
W=/Users/infini-studio/Research/enginetailor-native-stage2-timeline-a
cd $W
MODE=$1; OUTJ=$2
export PYTHONHOME=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11
export PYTHONPATH=$W:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
export TMPDIR=/var/folders/vv/mnkw09dj65z52xrfb03b7j0m0000gn/T/
if [[ $MODE == gpu1cb ]]; then export MLX_MAX_OPS_PER_BUFFER=1000000 MLX_MAX_MB_PER_BUFFER=1000000; fi
PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3
exec $PY /Users/infini-studio/Research/EngineTailor-internal/orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  $PY $W/runs/native-stage2-timeline-a/scripts/timeline.py $OUTJ /Users/infini-studio/ApxInf-Model/Inkling-2-Mini /var/folders/vv/mnkw09dj65z52xrfb03b7j0m0000gn/T/native-stage2-timeline-a-traces $MODE

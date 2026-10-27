#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$ROOT/scripts/submit.py" --status
cd /Users/haiyan-mini/Agent4Kernel/EngineTailor
/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/venv/bin/python -m orchestrate.campaign.hmz_executor status --workspace "$ROOT"

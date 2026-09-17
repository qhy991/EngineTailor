#!/usr/bin/env bash
# Sequentially spawn all remaining paper-close experiments (workers then run
# in parallel). Uses official Claude subscription (opus-4-8[1m]).
#
#   orchestrate/dispatch-paper-remaining.sh
#
# GPU map (GPU2 reserved for other jobs; GPU0 left for pp-tg-4k8k optimize):
#   GPU1 — P1 D2 retime + ablation C-r1, D-r1, full-r1 (flock /tmp/ane-b200-gpu-1.lock)
#   GPU3 — P1 calibration + ablation C-r2, D-r2, full-r2 (flock /tmp/ane-b200-gpu-3.lock)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

export ANE_WORKER=claude
export ANE_MODEL="${ANE_MODEL:-claude-opus-4-8[1m]}"
export ANE_EFFORT="${ANE_EFFORT:-xhigh}"
export ANE_PERM_MODE="${ANE_PERM_MODE:-auto}"

ABLATION_TASK=tasks/qwen3-4b-b200-paper-ablation-replay.md

spawn_one() {
  local gpu="$1" slug="$2" task="$3"
  echo "=== SPAWN gpu=$gpu slug=$slug ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$REPO/orchestrate/spawn.sh" "$slug" "$task"
  # brief settle so settings restore completes before next strip
  sleep 2
  # ensure Infini settings not left stripped
  python3 - <<'PY' || true
import json
from pathlib import Path
p = Path.home() / ".claude" / "settings.json"
data = json.loads(p.read_text())
env = data.setdefault("env", {})
if "ANTHROPIC_BASE_URL" not in env:
    backups = sorted(Path("/tmp").glob("claude-settings-ane-*.json.bak"), key=lambda x: x.stat().st_mtime, reverse=True)
    if backups:
        bak = json.loads(backups[0].read_text())
        for k, v in (bak.get("env") or {}).items():
            if k.startswith("ANTHROPIC_"):
                env[k] = v
        data["env"] = env
        p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

ablate_one() {
  local gpu="$1" arm="$2" slug="$3"
  echo "=== ABLATE arm=$arm gpu=$gpu slug=$slug ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$REPO/orchestrate/ablate.sh" "$arm" "$slug" "$ABLATION_TASK"
  sleep 2
  python3 - <<'PY' || true
import json
from pathlib import Path
p = Path.home() / ".claude" / "settings.json"
data = json.loads(p.read_text())
env = data.setdefault("env", {})
if "ANTHROPIC_BASE_URL" not in env:
    backups = sorted(Path("/tmp").glob("claude-settings-ane-*.json.bak"), key=lambda x: x.stat().st_mtime, reverse=True)
    if backups:
        bak = json.loads(backups[0].read_text())
        for k, v in (bak.get("env") or {}).items():
            if k.startswith("ANTHROPIC_"):
                env[k] = v
        data["env"] = env
        p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

# P1 measurement (paper appendix / D2)
spawn_one 1 qwen3-4b-b200-paper-p1-d2-retime tasks/qwen3-4b-b200-paper-p1-d2-retime.md
spawn_one 3 qwen3-4b-b200-paper-p1-calibration tasks/qwen3-4b-b200-paper-p1-calibration.md

# P0 ablation controls + C/D (≥2 each)
spawn_one 1 qwen3-4b-b200-paper-ablation-full-r1 "$ABLATION_TASK"
spawn_one 3 qwen3-4b-b200-paper-ablation-full-r2 "$ABLATION_TASK"
ablate_one 1 C qwen3-4b-b200-paper-ablation-C-r1
ablate_one 3 C qwen3-4b-b200-paper-ablation-C-r2
ablate_one 1 D qwen3-4b-b200-paper-ablation-D-r1
ablate_one 3 D qwen3-4b-b200-paper-ablation-D-r2

# P1 optional A/B preliminary (n=1 each)
ablate_one 1 A qwen3-4b-b200-paper-ablation-A-r1
ablate_one 3 B qwen3-4b-b200-paper-ablation-B-r1

echo
echo "All remaining paper dispatches launched."
echo "Already running optimize: tmux attach -t ane-qwen3-4b-b200-pp-tg-4k8k"
echo "Watch example: orchestrate/watch.sh qwen3-4b-b200-paper-p1-d2-retime"
tmux ls | rg 'ane-qwen3-4b-b200-paper|pp-tg' || true

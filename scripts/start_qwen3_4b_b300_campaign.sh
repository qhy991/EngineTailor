#!/usr/bin/env bash
# Start or resume the reviewed Qwen3-4B BF16 B300-M3 method replay.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
NAME="qwen3-4b-b300m3-paper-replay"
TARGET="qwen3-4b-b300m3-b1-bf16-pp4k8k-tg128"
OBJECTIVE="campaigns/templates/OBJECTIVE.qwen3-4b-b300m3-paper-replay.md"

[[ "$(git branch --show-current)" == main ]] || {
  echo "start requires a reviewed main checkout" >&2; exit 1;
}
[[ "${ANE_GPU_ALLOCATOR:-}" == broker ]] || {
  echo "set ANE_GPU_ALLOCATOR=broker" >&2; exit 1;
}
[[ "${CUDA_VISIBLE_DEVICES:--1}" == -1 ]] || {
  echo "manager must be CPU-shielded with CUDA_VISIBLE_DEVICES=-1" >&2; exit 1;
}
export CUDA_VISIBLE_DEVICES=-1
for key in ANE_VENV ANE_MODEL_DIR ANE_GPU_RUN ANE_BROKER_SOCKET ANE_BROKER_OWNER; do
  [[ -n "${!key:-}" ]] || { echo "set $key" >&2; exit 1; }
done
[[ -x "$ANE_VENV/bin/python" && -f "$ANE_MODEL_DIR/config.json" && -x "$ANE_GPU_RUN" && -S "$ANE_BROKER_SOCKET" ]] || {
  echo "venv, model, gpu-run, or broker socket missing" >&2; exit 1;
}
export ANE_PYTHON="$ANE_VENV/bin/python"
export ANE_MANAGER=codex ANE_CAMPAIGN_WORKER=codex
export ANE_MANAGER_MODEL="${ANE_MANAGER_MODEL:-gpt-5.6-sol}"
export ANE_CAMPAIGN_WORKER_MODEL="${ANE_CAMPAIGN_WORKER_MODEL:-gpt-5.6-sol}"
export ANE_MANAGER_EFFORT="${ANE_MANAGER_EFFORT:-ultra}"
export ANE_CAMPAIGN_WORKER_EFFORT="${ANE_CAMPAIGN_WORKER_EFFORT:-ultra}"

"$ANE_PYTHON" -m omoe.smoke
if [[ ! -f "campaigns/$NAME/campaign_state.json" ]]; then
  SEED="$(git rev-parse --verify main^{commit})"
  "$ANE_PYTHON" -m orchestrate.campaign.cli init \
    --name "$NAME" --target-id "$TARGET" --objective "$OBJECTIVE" \
    --existing-target-ref "$SEED" --max-parallel-workers 1 \
    --max-tasks 12 --max-wall-hours 36 --min-e2e-gain 5
fi
bash orchestrate/campaign/loop_start.sh "$NAME"
"$ANE_PYTHON" -m orchestrate.campaign.cli status --name "$NAME" --manager-json

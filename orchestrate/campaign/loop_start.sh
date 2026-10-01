#!/usr/bin/env bash
# Start the durable campaign reconciliation loop in tmux.
#
#   orchestrate/campaign/loop_start.sh <campaign-name>
set -euo pipefail

export PYTHONNOUSERSITE=1

NAME="${1:?usage: loop_start.sh <campaign-name>}"
[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$NAME" != *..* ]] || {
  echo "invalid campaign name: $NAME" >&2
  exit 1
}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$REPO/campaigns/$NAME/campaign_state.json" ] || {
  echo "no campaign state: $REPO/campaigns/$NAME/campaign_state.json" >&2
  exit 1
}
SESSION="ane-loop-${NAME//./_}"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "campaign loop already exists: $SESSION"
  exit 0
fi

# tmux servers can outlive the shell that starts this script. Forward the
# campaign-specific launch contract explicitly rather than depending on the
# server's stale global environment.
FORWARD=(
  ANE_MANAGER ANE_MANAGER_MODEL ANE_MANAGER_EFFORT ANE_MANAGER_SERVICE_TIER
  ANE_CAMPAIGN_WORKER ANE_CAMPAIGN_WORKER_MODEL ANE_CAMPAIGN_WORKER_EFFORT
  ANE_CODEX_FAST ANE_MODEL_DIR ANE_MODEL_REPO ANE_CONDA_ENV ANE_VENV ANE_SHELL_SETUP
  ANE_TMPDIR ANE_PIP_CACHE_DIR ANE_ACCELERATOR_LOCK
  ANE_CAMPAIGN_SUPERVISOR_PYTHON ANE_CAMPAIGN_LOOP_INTERVAL
  ANE_CAMPAIGN_GPUS ANE_GPU_BUSY_MEM_MIB ANE_GPU_BUSY_UTIL_PCT
  ANE_GPU_ALLOCATOR ANE_GPU_RUN ANE_BROKER_SOCKET ANE_BROKER_OWNER
  ANE_REQUIRE_CODEX_GOAL
  ANE_REQUIRE_TRACKED_GOAL
  PYTHONNOUSERSITE
  HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy NO_PROXY no_proxy
)
CMD="env"
for key in "${FORWARD[@]}"; do
  # macOS still ships Bash 3.2, which has indirect expansion but not ``[[ -v ]]``.
  if [ "${!key+x}" = x ]; then
    value="${!key}"
    CMD+=" $key=$(printf '%q' "$value")"
  fi
done
CMD+=" bash $(printf '%q' "$REPO/orchestrate/campaign/loop.sh") $(printf '%q' "$NAME")"
tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$REPO" "$CMD"
echo "started campaign loop: $SESSION"
echo "  manager    : ane-mgr-${NAME//./_} (tracked /goal required)"
echo "  supervisor : ane-sup-${NAME//./_}"
echo "  attach     : tmux attach -t $SESSION"

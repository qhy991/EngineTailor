#!/usr/bin/env bash
# Launch Claude Code on the official subscription (Max/OAuth) by temporarily
# stripping configured ANTHROPIC_* overrides from ~/.claude/settings.json.
# Restores settings on exit. Do NOT `exec` — the EXIT trap must run.
#
#   ENGINETAILOR_MODEL='claude-opus-4-8[1m]' ENGINETAILOR_EFFORT=xhigh orchestrate/claude-subscription.sh
#   ENGINETAILOR_MODEL='claude-fable-5[1m]' orchestrate/claude-subscription.sh
set -euo pipefail

MODEL="${ENGINETAILOR_MODEL:-claude-opus-4-8[1m]}"
EFFORT="${ENGINETAILOR_EFFORT:-}"          # e.g. xhigh; empty = omit --effort
PERM_MODE="${ENGINETAILOR_PERM_MODE:-auto}"  # auto | default | ...
SETTINGS="${HOME}/.claude/settings.json"
BACKUP="/tmp/claude-settings-enginetailor-$$.json.bak"

restore() {
  if [[ -f "$BACKUP" ]]; then
    cp "$BACKUP" "$SETTINGS"
    rm -f "$BACKUP"
  fi
}

if [[ -f "$SETTINGS" ]]; then
  cp "$SETTINGS" "$BACKUP"
  trap restore EXIT INT TERM
  python3 - <<'PY'
import json
from pathlib import Path
p = Path.home() / ".claude" / "settings.json"
data = json.loads(p.read_text())
env = data.get("env") or {}
for k in list(env):
    if k.startswith("ANTHROPIC_"):
        del env[k]
data["env"] = env
p.write_text(json.dumps(data, indent=2) + "\n")
PY
fi

unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_BASE_URL \
      ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL \
      ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
      ANTHROPIC_SMALL_FAST_MODEL || true

args=(--model "$MODEL" --permission-mode "$PERM_MODE")
if [[ -n "$EFFORT" ]]; then
  args+=(--effort "$EFFORT")
fi
# Unattended workers still need skip-permissions when permission-mode=auto
# is insufficient for tool use; keep both as in prior paper-close spawns.
args+=(--dangerously-skip-permissions)

claude "${args[@]}" "$@"
status=$?
exit "$status"

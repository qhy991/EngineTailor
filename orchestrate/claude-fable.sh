#!/usr/bin/env bash
# Launch Claude Code with configured ANTHROPIC_* overrides stripped from
# ~/.claude/settings.json for this process only (restored on exit).
# Same pattern as interactive Max/OAuth login for fable-5.
#
#   orchestrate/claude-fable.sh [extra claude args...]
#   ENGINETAILOR_MODEL=claude-fable-5[1m] orchestrate/claude-fable.sh
#
# IMPORTANT: do not `exec` claude — the EXIT trap must restore settings.json.
set -euo pipefail

MODEL="${ENGINETAILOR_MODEL:-claude-fable-5[1m]}"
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

claude --model "$MODEL" --dangerously-skip-permissions "$@"
status=$?
exit "$status"

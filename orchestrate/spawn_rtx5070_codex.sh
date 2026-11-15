#!/usr/bin/env bash
# Spawn a Codex /goal worker for an RTX 5070 ASSISTED edge task.
#   orchestrate/spawn_rtx5070_codex.sh <slug> [task-file]
set -euo pipefail

SLUG="${1:?usage: spawn_rtx5070_codex.sh <slug> [task-file]}"
TASKFILE="${2:-tasks/${SLUG}.md}"
MODEL="${ENGINETAILOR_MODEL:-gpt-5.5}"
EFFORT="${ENGINETAILOR_REASONING_EFFORT:-xhigh}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
SESSION="enginetailor-$SLUG"

[ -f "$REPO/$TASKFILE" ] || { echo "no task file: $REPO/$TASKFILE" >&2; exit 1; }

# --- dispatch base (issue #153, third entrance) ------------------------------
# This cell dispatches without spawn.sh, so it reaches none of spawn.sh's
# guards and needs its own. Resolve the base exactly as spawn.sh and ablate.sh
# do, so one slug means one base everywhere.
TASK_BASE_REF="${ENGINETAILOR_TASK_BASE_REF:-${ENGINETAILOR_TASK_BASE:-main}}"
if [ -z "${ENGINETAILOR_TASK_BASE_COMMIT:-}" ]; then
  ENGINETAILOR_TASK_BASE_COMMIT="$(git -C "$REPO" rev-parse --verify "${TASK_BASE_REF}^{commit}" 2>/dev/null)" || {
    echo "task base ref does not resolve to a commit: $TASK_BASE_REF" >&2
    exit 1
  }
fi

# A task worktree is a reproducible snapshot of its committed dispatch base.
# This script used to rsync the orchestrator's live working tree over it --
# the one thing spawn.sh forbids by name. Every path it copied is tracked, so
# `worktree add` already delivers all of them at the base commit; the overlay
# only ever added the orchestrator's UNCOMMITTED state. Refuse rather than
# carry that silently: uncommitted work reaches a run by being committed.
#
# --untracked-files=all, not =no: the old rsync copied untracked files too, so
# dropping them quietly would be the same defect wearing the other hat. Ignored
# files (__pycache__, *.pyc -- the two the rsync itself excluded) never appear
# in --porcelain, so this lists exactly the files that are neither in the base
# nor deliberately ignored.
OVERLAID="enginetailor AGENTS.md README.md EXPERIENCE.md docs scripts environments orchestrate tasks recipes"
# shellcheck disable=SC2086
DIRTY="$(git -C "$REPO" status --porcelain --untracked-files=all -- $OVERLAID)"
if [ -n "$DIRTY" ]; then
  {
    echo "orchestrator has uncommitted changes to paths this run measures:"
    printf '%s\n' "$DIRTY" | sed 's/^/  /'
    echo "Commit them (then they are in the base), or .gitignore what is not"
    echo "input. This dispatch will not copy them into the worker, and an"
    echo "uncopied edit is a run that measured something nobody can name."
  } >&2
  exit 1
fi

if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add "$WT" -b "task/$SLUG" "$ENGINETAILOR_TASK_BASE_COMMIT"
  echo "base: $TASK_BASE_REF @ ${ENGINETAILOR_TASK_BASE_COMMIT:0:12}"
else
  # Same-slug redispatch: the worktree a failed worker left behind may have
  # commits past its base (issue #153). spawn.sh refuses this; so must we.
  REUSED_HEAD="$(git -C "$WT" rev-parse HEAD)"
  if [ "$REUSED_HEAD" != "$ENGINETAILOR_TASK_BASE_COMMIT" ] && [ "${ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD:-0}" != 1 ]; then
    {
      echo "existing worktree $WT is not at its dispatch base"
      echo "  HEAD   $REUSED_HEAD"
      echo "  base   $ENGINETAILOR_TASK_BASE_COMMIT ($TASK_BASE_REF)"
      echo "branch task/$SLUG and its commits are left untouched for forensics."
      echo "Dispatch under a new slug, or reuse this HEAD deliberately with"
      echo "ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD=1 (the run is then NOT on its dispatch base)."
    } >&2
    exit 1
  fi
fi
cp "$REPO/$TASKFILE" "$WT/TASK.md"
printf '%s\n' "$ENGINETAILOR_TASK_BASE_COMMIT" > "$WT/.task-base"
date -u +%Y-%m-%dT%H:%M:%SZ > "$WT/.task-started"

DIRECTIVE="Read TASK.md in this directory and carry it out fully and autonomously. Do not ask questions — decide and act. Package is enginetailor. ASSISTED RTX 5070 edge cell: conda activate enginetailor (NOT sglang/B200). EVERY GPU command must run under flock /tmp/enginetailor-rtx5070-gpu.lock so the three parallel arms do not thrash 8GB VRAM. Acceptance: python -m enginetailor.models.qwen35.gate 128 GATE PASS (+ --negative-control after engine changes; gate 256 if lossy). Unload Ollama before enginetailor GPU work. Keep nvidia-cutlass-dsl==4.5.3. Never edit oracle forward/_full_attn/_gdn. When finished: commit, write RESULT.md, print TASK-DONE ${SLUG}"

GOAL_TEXT="Complete TASK.md for slug ${SLUG} on RTX 5070 Laptop WSL2. conda activate enginetailor. Use flock /tmp/enginetailor-rtx5070-gpu.lock for all GPU work. gate_qwen35 128. RESULT.md + TASK-DONE ${SLUG}."

printf '%s\n' "$DIRECTIVE" > "$WT/.worker-prompt.txt"
printf '%s\n' "$GOAL_TEXT" > "$WT/.worker-goal.txt"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$WT"
tmux send-keys -t "$SESSION" "source \"\$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate enginetailor && export OLLAMA_HOST=127.0.0.1:11434 CUDA_HOME=/usr/local/cuda && echo SHELL_READY" Enter
for _ in $(seq 1 40); do
  sleep 1
  pane="$(tmux capture-pane -t "$SESSION" -p)"
  printf '%s' "$pane" | grep -q SHELL_READY && break
done

tmux send-keys -t "$SESSION" "codex --yolo -m ${MODEL} -c model_reasoning_effort=\"${EFFORT}\"" Enter
ready=false
for _ in $(seq 1 90); do
  sleep 2
  pane="$(tmux capture-pane -t "$SESSION" -p)"
  if printf '%s' "$pane" | grep -qiE 'cannot be used multiple times|error: the argument'; then
    echo "Codex CLI error:" >&2
    printf '%s\n' "$pane" | tail -20 >&2
    exit 1
  fi
  if printf '%s' "$pane" | grep -qiE 'trust this|Do you trust'; then
    tmux send-keys -t "$SESSION" Enter
    continue
  fi
  if printf '%s' "$pane" | grep -qiE 'gpt-5\.5|OpenAI Codex|/goal|ask codex|sandbox:|danger-full-access|ctrl\+c'; then
    if ! printf '%s' "$pane" | grep -qiE 'Usage: codex|zsh:'; then
      ready=true; break
    fi
  fi
done
$ready || { echo "Codex TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }

sleep 1
tmux send-keys -t "$SESSION" -l "/goal ${GOAL_TEXT}"
sleep 0.4
tmux send-keys -t "$SESSION" Enter
sleep 2
tmux send-keys -t "$SESSION" -l "$DIRECTIVE"
sleep 0.4
tmux send-keys -t "$SESSION" Enter

echo "spawned Codex /goal"
echo "  slug    : $SLUG"
echo "  model   : $MODEL (reasoning_effort=$EFFORT)"
echo "  session : $SESSION"
echo "  worktree: $WT"
echo "  attach  : tmux attach -t $SESSION"

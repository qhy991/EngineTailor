#!/bin/sh
# 第128轮：唯一判据 = trigger_thread.max(rowid) 20 分钟不动 + 20 分钟内没有 worker 会话写入。
set -eu
H=$HOME/.dsh/state/multi-sa; S=$H/dispatch-restarter; DB=$H/projects/engine-tailor/orchestrator.sqlite
SESS=$HOME/.dsh/sessions; dry=${DSH_RESTARTER_DRY_RUN:-0}; mkdir -p "$S"
[ "$dry" = 1 ] || [ -f "$S/state" ] || printf '0 0 0 0\n' >"$S/state"
now=${DSH_RESTARTER_NOW:-$(date +%s)}
m=$(sqlite3 "file:$DB?mode=ro" 'select max(rowid) from trigger_thread' 2>/dev/null || true)
if [ -z "$m" ]; then printf '%s rowid=? action=skip\n' "$(date -u +%FT%TZ)" >>"$S/actions.log"; exit 0; fi
read -r rowid changed armed restarted <"$S/state" || true
rowid=${rowid:-0}; changed=${changed:-0}; armed=${armed:-0}; restarted=${restarted:-0}
if [ "$rowid" != "$m" ]; then rowid=$m changed=$now armed=1; fi
act=skip
# 只认 worker 会话：msa-worker-* 与 EngineTailor 工单目录；msa-orchestrator 项目会话语义不同。
if [ -e "$H/STOP-DISPATCH-RESTARTER" ]; then act=disabled
elif [ "$armed" = 1 ] && [ $((now-changed)) -ge 1200 ] && [ $((now-restarted)) -ge 600 ] && [ -z "$(find "$SESS" -type f -name '*.zstd' -mmin -20 \( -path '*/msa-worker-*/*' -o -path '*/--Users-*-EngineTailor-*/*' \) 2>/dev/null | head -1)" ]; then act=restart; fi
if [ "$act" = restart ]; then
  if [ "$dry" = 1 ]; then act=would-restart; else
    pkill -INT -f 'lib/bin.js --profile multi-sa' 2>/dev/null || true
    /opt/homebrew/bin/tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
    /opt/homebrew/bin/tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent 'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1' 2>>"$S/restart.err" || act=restart-failed
  fi
  armed=0 restarted=$now
fi
printf '%s rowid=%s age=%sm armed=%s action=%s\n' "$(date -u +%FT%TZ)" "$m" $(( (now-changed)/60 )) "$armed" "$act" >>"$S/actions.log"
[ "$dry" = 1 ] || printf '%s %s %s %s\n' "$rowid" "$changed" "$armed" "$restarted" >"$S/state"

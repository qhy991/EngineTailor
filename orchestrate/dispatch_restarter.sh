#!/bin/sh
# 第127轮：唯一判据 = trigger_thread.max(rowid) 20 分钟不动 + 20 分钟内没有会话写入。
set -eu
H=$HOME/.dsh/state/multi-sa; S=$H/dispatch-restarter; DB=$H/projects/engine-tailor/orchestrator.sqlite
mkdir -p "$S"; [ -f "$S/state" ] || printf '0 0 0 0\n' >"$S/state"
now=${DSH_RESTARTER_NOW:-$(date +%s)}
m=$(sqlite3 "file:$DB?mode=ro" 'select max(rowid) from trigger_thread' 2>/dev/null || true)
if [ -z "$m" ]; then printf '%s rowid=? action=skip\n' "$(date -u +%FT%TZ)" >>"$S/actions.log"; exit 0; fi
read -r rowid changed armed restarted <"$S/state" || true
rowid=${rowid:-0}; changed=${changed:-0}; armed=${armed:-0}; restarted=${restarted:-0}
if [ "$rowid" != "$m" ]; then rowid=$m changed=$now armed=1; fi
act=skip
if [ -e "$H/STOP-DISPATCH-RESTARTER" ]; then act=disabled
elif [ "$armed" = 1 ] && [ $((now-changed)) -ge 1200 ] && [ $((now-restarted)) -ge 600 ] && [ -z "$(find "$HOME/.dsh/sessions" -name '*.zstd' -mmin -20 2>/dev/null | head -1)" ]; then act=restart; fi
if [ "$act" = restart ]; then
  if [ "${DSH_RESTARTER_DRY_RUN:-0}" = 1 ]; then act=would-restart; else
    pkill -INT -f 'lib/bin.js --profile multi-sa' 2>/dev/null || true
    /opt/homebrew/bin/tmux kill-session -t =dsh-multi-sa 2>/dev/null || true
    /opt/homebrew/bin/tmux new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent 'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1' 2>>"$S/restart.err" || act=restart-failed
  fi
  armed=0 restarted=$now
fi
printf '%s rowid=%s age=%sm armed=%s action=%s\n' "$(date -u +%FT%TZ)" "$m" $(( (now-changed)/60 )) "$armed" "$act" >>"$S/actions.log"
printf '%s %s %s %s\n' "$rowid" "$changed" "$armed" "$restarted" >"$S/state"

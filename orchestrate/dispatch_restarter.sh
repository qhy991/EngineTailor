#!/bin/sh
# 第130轮：重启判据 = poller 游标 (kv github-since) 不前进；重启后 120s 内游标必须前进，
# 否则记 restart-ineffective。游标每次成功轮询都前进，它把「GitHub 没新事件（安静）」和「poller 真停了」分开。
# 第131轮（#568）：tmux 二进制变量改名 TMUX_BIN——脚本自身从带 TMUX 环境变量的 tmux 会话启动时，
# 旧的 TMUX= 赋值会把客户端 socket 覆盖成二进制路径，kill/new-session 报 non-socket 而失败。
# 第134轮（#579）：去掉 armed；防循环只用按时间的 10 分钟退避，不再按 trigger 事件重新武装。
# 第135轮（#582）：恢复 worker 会话门——20 分钟内 worker 写过（mtime）就只记 hold-worker，
# 不杀正在跑的 worker。阈值保持 20m：owner 复核完整 tick 序列后确认 12–15m 是常态，
# 17/18/20/22m 只出现在真停摆或 worker 在写的窗口；22:09:27Z 的 22m 健康样本正是被 worker 门挡住的。
set -eu
H=$HOME/.dsh/state/multi-sa; S=$H/dispatch-restarter; DB=$H/projects/engine-tailor/orchestrator.sqlite
SESS=$HOME/.dsh/sessions; dry=${DSH_RESTARTER_DRY_RUN:-0}; mkdir -p "$S"
stale=${DSH_RESTARTER_STALE:-1200}; wquiet=${DSH_RESTARTER_WORKER_QUIET:-20}; wait=${DSH_RESTARTER_VERIFY_WAIT:-120}
TMUX_BIN=${DSH_RESTARTER_TMUX:-/opt/homebrew/bin/tmux}; q() { sqlite3 "file:$DB?mode=ro" "$1" 2>/dev/null || true; }
[ "$dry" = 1 ] || [ -f "$S/state" ] || printf '0 0 0\n' >"$S/state"
now=${DSH_RESTARTER_NOW:-$(date +%s)}
m=$(q 'select max(rowid) from trigger_thread')
poll=$(q "select cast(strftime('%s', trim(value, '\"')) as integer) from kv where key='github-since'")
if [ -z "$m" ]; then printf '%s rowid=? age=? poll_age=? action=skip\n' "$(date -u +%FT%TZ)" >>"$S/actions.log"; exit 0; fi
# state: rowid changed restarted；兼容第134轮前的 4 字段 rowid changed armed restarted（armed 读出来即丢弃）。
read -r rowid changed first second <"$S/state" || true
if [ -n "${second:-}" ]; then restarted=$second; else restarted=${first:-0}; fi
rowid=${rowid:-0}; changed=${changed:-0}; restarted=${restarted:-0}
if [ "$rowid" != "$m" ]; then rowid=$m changed=$now; fi
act=skip
if [ -e "$H/STOP-DISPATCH-RESTARTER" ]; then act=disabled
elif [ -n "$poll" ] && [ $((now-poll)) -ge "$stale" ] && [ $((now-restarted)) -ge 600 ]; then
  # 只认 worker 会话（msa-worker-* 与 EngineTailor 工单目录）；msa-orchestrator 项目会话语义不同。
  if [ -z "$(find "$SESS" -type f -name '*.zstd' -mmin "-$wquiet" \( -path '*/msa-worker-*/*' -o -path '*/--Users-*-EngineTailor-*/*' \) 2>/dev/null | head -1)" ]; then
    act=restart
  else act=hold-worker; fi
fi
if [ "$act" = restart ]; then
  if [ "$dry" = 1 ]; then act=would-restart; else
    pkill -INT -f 'lib/bin.js --profile multi-sa' 2>/dev/null || true
    $TMUX_BIN kill-session -t =dsh-multi-sa 2>/dev/null || true
    $TMUX_BIN new-session -d -s dsh-multi-sa -c /Users/haiyan-mini/src/multi-superagent 'umask 077; exec /Users/haiyan-mini/.local/bin/dsh --profile multi-sa --no-open >> /Users/haiyan-mini/src/multi-superagent/.artifacts/multi-sa-$(date +%Y%m%d-%H%M%S).log 2>&1' 2>>"$S/restart.err" || act=restart-failed
    if [ "$act" = restart ]; then
      sleep "$wait"; after=$(q "select cast(strftime('%s', trim(value, '\"')) as integer) from kv where key='github-since'")
      if [ -z "$poll" ] || [ -z "$after" ]; then act=restart-unverified
      elif [ "$after" -gt "$poll" ]; then act=restart-ok
      else act=restart-ineffective; fi
    fi
  fi
  restarted=$now
fi
page=?; if [ -n "$poll" ]; then page=$(( (now-poll)/60 )); fi
printf '%s rowid=%s age=%sm poll_age=%sm action=%s\n' "$(date -u +%FT%TZ)" "$m" $(( (now-changed)/60 )) "$page" "$act" >>"$S/actions.log"
[ "$dry" = 1 ] || printf '%s %s %s\n' "$rowid" "$changed" "$restarted" >"$S/state"

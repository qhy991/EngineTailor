#!/usr/bin/env bash
# #513 第 112 轮：安装/卸载派单看门狗的 launchd 轮询。
#
# 形态是 launchd StartInterval=300，而不是 tmux 里的循环：
#   看门狗必须活得比它要重启的 dsh 进程久；住在 dsh/tmux 会话里的循环会跟着
#   被重启一起杀掉。campaign/loop.sh 是 campaign 生命周期，不是 multi-sa 服务守护。
#
# 用法：
#   orchestrate/install_dispatch_watchdog.sh                 # 安装为 --execute
#   orchestrate/install_dispatch_watchdog.sh --dry-run       # 安装为只记录不重启
#   orchestrate/install_dispatch_watchdog.sh --no-load       # 只写文件，不 launchctl
#   orchestrate/install_dispatch_watchdog.sh --uninstall
#
# 默认从 ~/src/EngineTailor 读取 dispatch_health.sh；在 worktree 里执行时用
# --repo 指向包含 orchestrate/dispatch_health.sh 的 checkout。
set -euo pipefail

LABEL="com.haiyan-mini.dispatch-watchdog"
HOME_DIR="${HOME}"
REPO="${HOME_DIR}/src/EngineTailor"
HEALTH=""
MODE="execute"
NOTIFY=1
NO_LOAD=0
PRINT_ONLY=0
UNINSTALL=0
DB=""
STALL_MINUTES=""
IDLE_RESTART_MINUTES="0"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --label) LABEL="${2:?--label needs a value}"; shift ;;
    --home) HOME_DIR="${2:?--home needs a value}"; shift ;;
    --repo) REPO="${2:?--repo needs a value}"; shift ;;
    --health-script) HEALTH="${2:?--health-script needs a value}"; shift ;;
    --db) DB="${2:?--db needs a value}"; shift ;;
    --state-dir) STATE_DIR="${2:?--state-dir needs a value}"; shift ;;
    --dry-run) MODE="dry-run" ;;
    --execute) MODE="execute" ;;
    --notify) NOTIFY=1 ;;
    --no-notify) NOTIFY=0 ;;
    --no-load) NO_LOAD=1 ;;
    --print) PRINT_ONLY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --stall-minutes) STALL_MINUTES="${2:?--stall-minutes needs a value}"; shift ;;
    --idle-restart-minutes) IDLE_RESTART_MINUTES="${2:?--idle-restart-minutes needs a value}"; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

HOME_DIR="${HOME_DIR%/}"
STATE_DIR="${STATE_DIR:-${HOME_DIR}/.dsh/state/multi-sa/dispatch-watchdog}"
KILL_SWITCH="${HOME_DIR}/.dsh/state/multi-sa/STOP-DISPATCH-WATCHDOG"
AGENTS="${HOME_DIR}/Library/LaunchAgents"
PLIST="${AGENTS}/${LABEL}.plist"
BIN="${HOME_DIR}/.local/bin/dispatch-watchdog"
HEALTH_BIN="${HOME_DIR}/.local/bin/dispatch_health.sh"
SOURCE="$(cd "$(dirname "$0")" && pwd)/dispatch_watchdog.py"
HEALTH="${HEALTH:-${REPO}/orchestrate/dispatch_health.sh}"

if [ "$UNINSTALL" -eq 1 ]; then
  if [ "$NO_LOAD" -eq 0 ] && command -v launchctl >/dev/null 2>&1; then
    launchctl bootout "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
    launchctl disable "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
  fi
  rm -f "$PLIST" "$BIN" "$HEALTH_BIN"
  echo "已卸载 ${LABEL}；状态/日志保留在 ${STATE_DIR}"
  echo "kill switch: ${KILL_SWITCH}"
  exit 0
fi

[ -f "$SOURCE" ] || { echo "找不到 ${SOURCE}" >&2; exit 1; }
[ -f "$HEALTH" ] || { echo "找不到健康探针 ${HEALTH}（用 --health-script 指定）" >&2; exit 1; }
mkdir -p "$AGENTS" "$(dirname "$BIN")" "$STATE_DIR"

if [ "$PRINT_ONLY" -eq 0 ]; then
  install -m 755 "$SOURCE" "$BIN"
  # 探针复制到稳定路径：安装不能依赖某个会被清掉的 worktree。字节不变，
  # 判定逻辑仍以仓库里的 dispatch_health.sh 为准（本脚本只复制）。
  install -m 755 "$HEALTH" "$HEALTH_BIN"
fi

xml_escape() {
  printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'
}

# ProgramArguments 里不放 --notify 以外的策略；策略默认值写在 Python 里，
# 避免安装脚本和代码各有一份阈值而漂移。
MODE_FLAG="--${MODE}"
PROGRAM_ARGS=""
add_arg() { PROGRAM_ARGS="${PROGRAM_ARGS}    <string>$(xml_escape "$1")</string>
"; }

add_arg "/usr/bin/python3"
add_arg "$BIN"
add_arg "$MODE_FLAG"
add_arg "--health-script"
add_arg "$HEALTH_BIN"
add_arg "--state-dir"
add_arg "$STATE_DIR"
add_arg "--idle-restart-minutes"
add_arg "$IDLE_RESTART_MINUTES"
if [ -n "$STALL_MINUTES" ]; then
  add_arg "--stall-minutes"
  add_arg "$STALL_MINUTES"
fi
if [ -n "$DB" ]; then
  add_arg "--db"
  add_arg "$DB"
fi
if [ "$NOTIFY" -eq 1 ]; then
  add_arg "--notify"
fi

cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$(xml_escape "$LABEL")</string>
  <key>ProgramArguments</key>
  <array>
${PROGRAM_ARGS}  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin</string>
  </dict>
  <key>StartInterval</key><integer>300</integer>
  <key>RunAtLoad</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$(xml_escape "${STATE_DIR}/launchd.out")</string>
  <key>StandardErrorPath</key><string>$(xml_escape "${STATE_DIR}/launchd.err")</string>
</dict>
</plist>
PLIST

if command -v plutil >/dev/null 2>&1; then
  plutil -lint "$PLIST" >/dev/null
fi

if [ "$PRINT_ONLY" -eq 1 ]; then
  cat "$PLIST"
  exit 0
fi

echo "已安装 ${LABEL}: ${PLIST}"
echo "  模式: ${MODE_FLAG}  (默认只处理 broken/no_decision; stale_success 默认不重启)"
echo "  探针: ${HEALTH_BIN}  (复制自 ${HEALTH})"
echo "  状态/日志: ${STATE_DIR}/watchdog.jsonl"
echo "  kill switch: touch ${KILL_SWITCH}   # 一键停掉自动重启"
echo "  只检查一次: ${BIN} --dry-run --json"
echo "  卸载: $0 --uninstall"

if [ "$NO_LOAD" -eq 0 ]; then
  command -v launchctl >/dev/null 2>&1 || { echo "launchctl 不可用；文件已写入但未加载" >&2; exit 0; }
  launchctl bootout "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  launchctl enable "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
  launchctl kickstart -k "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
  echo "已加载 launchd job（每 300 秒一次）"
fi

#!/usr/bin/env bash
# #425 第 81 轮：派单通道心跳探针 —— 把「没有失败信号」变成有信号。
# #584 第 136 轮：判死信号从「决策年龄」改成「poller 游标年龄」（见下面的「为什么」）。
#
#   orchestrate/dispatch_health.sh [--json] [--cursor-minutes N] [--grace-minutes N]
#                                  [--stale-minutes N] [--db PATH]
#
# 退出码（都按 owner 的要求「超时非零」）
#   0  alive   最近一次派单被接了
#      idle    GitHub poller 游标在前进，只是没有新决策 —— 空闲是正常，不是故障
#   1  broken  游标冻结（poll 停了/卡住了），或最近一次派单有明确失败原因
#   2  unknown 没有锚：从没派过单、派单还在途、或游标读不到 —— 不猜
#   3  usage/环境问题（缺 sqlite3、库不存在）—— 不是通道的结论，别当成通道死
#
# 为什么读本地编排库，而不是 GitHub 评论（#421 的建议是后者，本轮取证改了它）：
#
#   1. **本地信号领先**：accept 决策 → Open-Cake 发评论只差 1–2 秒
#      （#411 14:14:01.900 → 14:14:03；#402 04:02:12.214 → 04:02:13）。
#      评论是决策**的结果**，不是独立证据。
#   2. **本地信号说得出原因**：GitHub 那头只有「没人说话」一种长相，本地分得出
#      timeout / no_mention / not_a_member / routed —— 今晚全部 9 次失败都是
#      `unavailable/timeout`，而「没人说话」这个表象跟「根本没派过单」一模一样。
#   3. **不依赖网络**：通道有问题的时候，最不该再多一个网络依赖。
#
# 为什么第 136 轮把判据换成 poller 游标（#584）：
#
#   `no_decision` 原来按「最近一次派单距今 > 15 分钟」判死。但**没有决策正是没有新事件的
#   正常结果**：15:19:03Z 那一刻 restarter 读到 poll_age=6m（游标 6 分钟前前进过）而本探针
#   报 `broken/no_decision age=64m` —— 同一台机器、同一分钟、两个相反结论，owner 因此
#   做了 11 次不必要重启（每次都会杀掉可能在跑的 worker）。
#
#   正确的活信号是 `kv['github-since']`：poller 每轮成功轮询都会把它推到「本轮开始时间 - 5s」
#   （#565 已在 restarter 上确立）。游标在前进 → poller 活着，不管有没有决策；游标冻结 →
#   才可能是 broken。默认阈值 20 分钟与 restarter 的 `DSH_RESTARTER_STALE=1200` 一致，
#   两个工具对「通道健康」必须给同一个答案；改了一个就改另一个（本脚本会跟随
#   `DSH_RESTARTER_STALE`，可用 `ENGINETAILOR_DISPATCH_CURSOR_MINUTES` 或
#   `--cursor-minutes` 显式覆盖）。
#
#   决策年龄没有删掉，只是降为**次级信息**：它仍然回答「最近一次成功派单多久了」，
#   但不再能单独判死（`idle` 状态、退出码 0）。
#
# 纪律：只读。本脚本以 `mode=ro` 打开**正在被编排进程使用的**库，
# 不写、不建单、不评论 —— 看得见不等于有权处置（同 scripts/dispatch_preflight.py）。
set -euo pipefail

PROFILE="${ENGINETAILOR_DSH_PROFILE:-multi-sa}"
PROJECT="${ENGINETAILOR_DSH_PROJECT:-engine-tailor}"
DB="${ENGINETAILOR_DSH_DB:-$HOME/.dsh/state/$PROFILE/projects/$PROJECT/orchestrator.sqlite}"

# 实测健康期 trigger→decision 延迟 0.76–6.63 分钟（8 次样本，2026-11-14/15）。
# 取 15 分钟 ≈ 上界的两倍余量：一条已经派出的单在此之内算「在途」，不算坏。
GRACE_MINUTES="${ENGINETAILOR_DISPATCH_GRACE:-15}"
# 成功路由超过这个岁数 → 不再把「上一次被接」当成本刻的证明（退回 idle）。
STALE_MINUTES=30
# poller 游标冻结阈值。默认与 restarter 的 1200s 对齐：同一个信号、同一个门槛，
# 两个工具才不会在同一分钟给出相反答案（#584）。
CURSOR_DEFAULT=20
DSH_RESTARTER_STALE_VALUE="${DSH_RESTARTER_STALE:-1200}"
case "$DSH_RESTARTER_STALE_VALUE" in
  ''|*[!0-9]*) : ;;
  *) CURSOR_DEFAULT=$(( DSH_RESTARTER_STALE_VALUE / 60 )) ;;
esac
CURSOR_MINUTES="${ENGINETAILOR_DISPATCH_CURSOR_MINUTES:-$CURSOR_DEFAULT}"
# 回放/测试用：把「此刻」固定到某个 epoch，便于用历史时刻复核判据。
NOW_EPOCH="${ENGINETAILOR_DISPATCH_NOW:-$(date -u +%s)}"
JSON=0

usage () {
  sed -n '2,13p' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --json) JSON=1 ;;
    --stale-minutes) STALE_MINUTES="${2:?--stale-minutes needs a value}"; shift ;;
    --grace-minutes) GRACE_MINUTES="${2:?--grace-minutes needs a value}"; shift ;;
    --cursor-minutes) CURSOR_MINUTES="${2:?--cursor-minutes needs a value}"; shift ;;
    --db) DB="${2:?--db needs a value}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 3 ;;
  esac
  shift
done

case "$NOW_EPOCH" in
  ''|*[!0-9]*) echo "ENGINETAILOR_DISPATCH_NOW must be an epoch in seconds" >&2; exit 3 ;;
esac
case "$CURSOR_MINUTES" in
  ''|*[!0-9]*) echo "--cursor-minutes must be a non-negative integer" >&2; exit 3 ;;
esac

command -v sqlite3 >/dev/null 2>&1 || {
  echo "sqlite3 not found; cannot read the orchestrator state" >&2
  exit 3
}
[ -f "$DB" ] || {
  echo "orchestrator db not found: $DB" >&2
  echo "set ENGINETAILOR_DSH_DB, or --db PATH" >&2
  exit 3
}

# 一次查询取四件事，避免对 live 库反复开合：
#   1  最近一次 accept 决策（= 通道确实接了活）
#   2  最近一次**派单** trigger（addressed=mention 且 human=1）
#   3  该 trigger 的决策 kind / reason（没有就是空）
#   4  poller 游标（kv github-since —— 第 136 轮的活信号）
read -r LAST_ACK LAST_DISPATCH_AT LAST_DISPATCH_THREAD LAST_KIND LAST_REASON GITHUB_SINCE <<EOF
$(sqlite3 -noheader -separator ' ' "file:${DB}?mode=ro" "
  with ack as (
    select max(json_extract(value,'\$.at')) at from decision
     where json_extract(value,'\$.kind')='accept'
  ),
  dispatch as (
    select id, at from trigger
     where json_extract(value,'\$.addressed')='mention'
       and json_extract(value,'\$.human') in (1,'true')
     order by at desc limit 1
  ),
  verdict as (
    select json_extract(d.value,'\$.kind') kind,
           coalesce(json_extract(d.value,'\$.reason[0].code'),'-') reason
      from decision d, dispatch
     where instr(d.value, dispatch.id) > 0
     order by json_extract(d.value,'\$.at') desc limit 1
  )
  select coalesce((select at from ack),'-'),
         coalesce((select at from dispatch),'-'),
         coalesce((select json_extract(value,'\$.channel.thread') from trigger
                    where id=(select id from dispatch)),'-'),
         coalesce((select kind from verdict),'-'),
         coalesce((select reason from verdict),'-'),
         coalesce((select value from kv where key='github-since'),'-');
" 2>/dev/null)
EOF

[ -n "${LAST_ACK:-}" ] || { echo "could not read the orchestrator state (db locked or schema changed): $DB" >&2; exit 3; }

# ISO8601（可带小数秒）→ epoch。macOS 的 BSD date 不吃小数秒，先截掉；
# GNU date 走 -d 分支（CI 在 Ubuntu 上跑测试）。
to_epoch () {
  [ "$1" = "-" ] && { echo ""; return; }
  local clean="${1%%.*}"
  clean="${clean%Z}"
  [ -z "$clean" ] && { echo ""; return; }
  date -u -j -f "%Y-%m-%dT%H:%M:%S" "$clean" +%s 2>/dev/null \
    || date -u -d "${clean}Z" +%s 2>/dev/null \
    || echo ""
}
iso_at () {
  local epoch="$1"
  date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null \
    || date -u -d "@$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null \
    || echo ""
}
minutes_since () {
  local epoch; epoch="$(to_epoch "$1")"
  [ -z "$epoch" ] && { echo ""; return; }
  local minutes=$(( (NOW_EPOCH - epoch) / 60 ))
  [ "$minutes" -lt 0 ] && minutes=0
  echo "$minutes"
}

CHECKED_AT="$(iso_at "$NOW_EPOCH")"
AGE_MIN="$(minutes_since "$LAST_ACK")"
DISPATCH_AGE="$(minutes_since "$LAST_DISPATCH_AT")"
# kv 里存的是 JSON 字符串（"2026-..."），去掉引号再解析；'-' 表示没有这个键。
CURSOR_AT="${GITHUB_SINCE%\"}"
CURSOR_AT="${CURSOR_AT#\"}"
[ "$CURSOR_AT" = "-" ] && CURSOR_AT=""
CURSOR_AGE="$(minutes_since "$CURSOR_AT")"

# ---- 判定 -------------------------------------------------------------------
# 顺序要紧：**先看 poller 游标**（第 136 轮），再看最近一次派单怎么了，最后才退回
# 「有没有派过单」。反过来会把「5 小时没人派单」报成通道死 —— 那是 #421 的病；
# 而只看决策年龄会把「没有新事件」报成死 —— 那是 #584 的病。
if [ -z "$CURSOR_AGE" ]; then
  # 没有游标就没有活信号。旧判据只剩「决策年龄」，而它已被证明会把空闲报成
  # broken；此时最诚实的答案是 unknown，不是猜。
  STATUS=unknown; ALIVE=null; REASON=cursor_unavailable
elif [ "$CURSOR_AGE" -ge "$CURSOR_MINUTES" ]; then
  # poller 这一轮没有前进：轮询进程停了/卡住了（或 GitHub API 连续失败）。
  # 这正是「broken」的原始含义，**不因为有没有决策而放宽**。
  STATUS=broken; ALIVE=false; REASON=cursor_frozen
elif [ "$LAST_DISPATCH_AT" = "-" ]; then
  # 从来没派过单：游标只证明 poller 在跑，没证明派单会被接。
  STATUS=unknown; ALIVE=null; REASON=never_dispatched
elif [ "$LAST_KIND" = "accept" ]; then
  # 一次成功不会无限期保鲜。今晚最后一次 accept 是 #411 14:14:01，承接方
  # 14:18:25 就彻底不说话了 —— 在 15:00 查，「最近一次派单被接了」依然为真，
  # 但通道其实已经死了，#414 在 17:00 证明了这一点。超过 stale 且游标在前进，
  # 就是「空闲」；游标冻结的情况上面已经被 broken 接走。
  if [ -n "$AGE_MIN" ] && [ "$AGE_MIN" -ge "$STALE_MINUTES" ]; then
    STATUS=idle;   ALIVE=true;  REASON=no_recent_decision
  else
    STATUS=alive;  ALIVE=true;  REASON=routed
  fi
elif [ "$LAST_KIND" = "unavailable" ]; then
  STATUS=broken;  ALIVE=false; REASON="$LAST_REASON"
elif [ "$LAST_KIND" = "-" ]; then
  # 派单进来了但还没有决策：宽限内算在途，超了**不再按决策年龄判死** ——
  # 游标在前进就说明 poller 活着，没有决策只是没有新事件（#584）。
  if [ -n "$DISPATCH_AGE" ] && [ "$DISPATCH_AGE" -ge "$GRACE_MINUTES" ]; then
    STATUS=idle;   ALIVE=true;  REASON=no_decision
  else
    # **在途不是「活」。** 第一版把它判成 alive 并打印「派出去会被接」——
    # 而今晚最近 9 次派单全部 timeout，一条尚未裁决的派单恰恰最可能也是 timeout。
    # 「还没结果」就写「还没结果」，不替它预言成功（答错比不答更糟）。
    STATUS=unknown; ALIVE=null; REASON=in_flight
  fi
else
  # ignore/stop 之类：这一条没被当成派单（no_mention / not_a_member / said …）。
  # 它**不证明**通道坏，只证明这一条没被接 —— 游标在前进时这是空闲（idle），
  # 不是未知；用成功路由的岁数决定叫 alive 还是 idle。
  if [ -n "$AGE_MIN" ] && [ "$AGE_MIN" -ge "$STALE_MINUTES" ]; then
    STATUS=idle;   ALIVE=true;  REASON="last_dispatch_${LAST_KIND}_${LAST_REASON}"
  else
    STATUS=alive;  ALIVE=true;  REASON="last_dispatch_${LAST_KIND}_${LAST_REASON}"
  fi
fi

# 从没成功过的话，岁数是「未知」，不编一个数出来。
[ -z "$AGE_MIN" ] && AGE_JSON=null || AGE_JSON="$AGE_MIN"
[ "$LAST_ACK" = "-" ] && ACK_JSON=null || ACK_JSON="\"$LAST_ACK\""
[ -z "$CURSOR_AGE" ] && CURSOR_AGE_JSON=null || CURSOR_AGE_JSON="$CURSOR_AGE"
[ -z "$CURSOR_AT" ] && CURSOR_AT_JSON=null || CURSOR_AT_JSON="\"$CURSOR_AT\""

if [ "$JSON" -eq 1 ]; then
  cat <<JSONOUT
{
  "last_ack_at": $ACK_JSON,
  "age_min": $AGE_JSON,
  "cursor_at": $CURSOR_AT_JSON,
  "cursor_age_min": $CURSOR_AGE_JSON,
  "cursor_minutes": $CURSOR_MINUTES,
  "alive": $ALIVE,
  "status": "$STATUS",
  "reason": "$REASON",
  "last_dispatch": {
    "at": $([ "$LAST_DISPATCH_AT" = "-" ] && echo null || echo "\"$LAST_DISPATCH_AT\""),
    "thread": $([ "$LAST_DISPATCH_THREAD" = "-" ] && echo null || echo "\"$LAST_DISPATCH_THREAD\""),
    "decision": $([ "$LAST_KIND" = "-" ] && echo null || echo "\"$LAST_KIND/$LAST_REASON\""),
    "age_min": $([ -z "$DISPATCH_AGE" ] && echo null || echo "$DISPATCH_AGE")
  },
  "stale_minutes": $STALE_MINUTES,
  "grace_minutes": $GRACE_MINUTES,
  "source": "$DB",
  "checked_at": "$CHECKED_AT"
}
JSONOUT
else
  echo "派单通道   : $STATUS"
  echo "poller 游标: ${CURSOR_AT:-（读不到）}${CURSOR_AGE:+（${CURSOR_AGE} 分钟前，阈值 ${CURSOR_MINUTES}m）}"
  echo "最后接单   : ${LAST_ACK}${AGE_MIN:+（${AGE_MIN} 分钟前）}"
  echo "最后派单   : ${LAST_DISPATCH_AT}  ${LAST_DISPATCH_THREAD}${DISPATCH_AGE:+（${DISPATCH_AGE} 分钟前）}"
  echo "该单的决策 : ${LAST_KIND}/${LAST_REASON}"
  echo "原因       : $REASON"
  echo
  case "$STATUS" in
    alive)
      echo "通道正常 —— 最近一次派单被接了。" ;;
    idle)
      echo "通道空闲 —— poller 在轮询（游标 ${CURSOR_AGE} 分钟前前进过），只是没有新决策。"
      echo "**这是正常的安静，不是 broken；不要因此重启通道。**"
      [ "$REASON" = "no_decision" ] && echo "最近一次派单已经 ${DISPATCH_AGE} 分钟没有决策，但游标在前进，通道没有被证明死。"
      [ "$REASON" = "no_recent_decision" ] && echo "最近一次成功接单已是 ${AGE_MIN} 分钟前（>${STALE_MINUTES}m），但游标在前进。"
      ;;
    broken)
      if [ "$REASON" = "cursor_frozen" ]; then
        echo "**派单不会被接。** poller 游标已经 ${CURSOR_AGE} 分钟没有前进（阈值 ${CURSOR_MINUTES}m）："
        echo "轮询进程停了或卡住了（或 GitHub API 连续失败）。"
        echo "先把执行器修活，再在**已有**那条单上评论重派（不要新开）。"
      else
        echo "**派单不会被接。再开一条 issue 不会改变这件事。**"
        [ "$REASON" = "timeout" ] && echo "评估超时：问题在执行器一侧，不在 issue 上。"
        echo "先把执行器修活，再在**已有**那条单上评论重派（不要新开）。"
      fi ;;
    unknown)
      if [ "$REASON" = "in_flight" ]; then
        echo "最近一次派单**还没有裁决**（${DISPATCH_AGE} 分钟，宽限 ${GRACE_MINUTES}）。"
        echo "在途不等于会被接 —— 过一会儿再跑本探针看裁决结果，先别开新单。"
      elif [ "$REASON" = "cursor_unavailable" ]; then
        echo "读不到 poller 游标（kv['github-since']）—— 没有判断通道死活的锚。"
        echo "既不能说活，也不能说死；先确认这个 profile 的 dsh 是否真在轮询。"
      else
        echo "通道**未被测过** —— 没有任何一次派单被接过，不能拿「没人说话」当结论。"
        echo "要确认，就在已有的单上派一次再跑本探针。"
      fi ;;
  esac
fi

case "$STATUS" in
  alive|idle) exit 0 ;;
  broken) exit 1 ;;
  *) exit 2 ;;
esac

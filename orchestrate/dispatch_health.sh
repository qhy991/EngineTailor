#!/usr/bin/env bash
# #425 第 81 轮：派单通道心跳探针 —— 把「没有失败信号」变成有信号。
#
#   orchestrate/dispatch_health.sh [--json] [--stale-minutes N] [--db PATH]
#
# 退出码（都按 owner 的要求「超时非零」）
#   0  alive    最近一次派单被接了
#   1  broken   最近一次派单没被接，且已有明确失败原因或超过宽限
#   2  unknown  最近一次成功路由已超过 --stale-minutes，但此后**没有派过单**
#              —— 通道没被测过，既不能说活也不能说死（判据：没有锚的量写「未知」）
#   3  usage/环境问题（缺 sqlite3、库不存在）—— 不是通道的结论，别当成通道死
#
# 为什么读本地编排库，而不是 GitHub 评论（#421 的建议是后者，本轮取证改了它）：
#
#   1. **本地信号领先**：accept 决策 → Open-Cake 发评论只差 1–2 秒
#      （#411 14:14:01.900 → 14:14:03；#402 04:02:12.214 → 04:02:13）。
#      评论是决策的**结果**，不是独立证据。
#   2. **本地信号说得出原因**：GitHub 那头只有「没人说话」一种长相，本地分得出
#      timeout / no_mention / not_a_member / routed —— 今晚全部 9 次失败都是
#      `unavailable/timeout`，而「没人说话」这个表象跟「根本没派过单」一模一样。
#   3. **不依赖网络**：通道有问题的时候，最不该再多一个网络依赖。
#
# 纪律：只读。本脚本以 `mode=ro` 打开**正在被编排进程使用的**库，
# 不写、不建单、不评论 —— 看得见不等于有权处置（同 scripts/dispatch_preflight.py）。
set -euo pipefail

PROFILE="${ENGINETAILOR_DSH_PROFILE:-multi-sa}"
PROJECT="${ENGINETAILOR_DSH_PROJECT:-engine-tailor}"
DB="${ENGINETAILOR_DSH_DB:-$HOME/.dsh/state/$PROFILE/projects/$PROJECT/orchestrator.sqlite}"

# 实测健康期 trigger→decision 延迟 0.76–6.63 分钟（8 次样本，2026-11-14/15）。
# 取 15 分钟 ≈ 上界的两倍余量：在此之内还没有决策，算「在途」，不算坏。
GRACE_MINUTES="${ENGINETAILOR_DISPATCH_GRACE:-15}"
# 成功路由超过这个岁数且期间无人派单 → unknown（通道未被测过）。
STALE_MINUTES=30
JSON=0

while [ $# -gt 0 ]; do
  case "$1" in
    --json) JSON=1 ;;
    --stale-minutes) STALE_MINUTES="${2:?--stale-minutes needs a value}"; shift ;;
    --grace-minutes) GRACE_MINUTES="${2:?--grace-minutes needs a value}"; shift ;;
    --db) DB="${2:?--db needs a value}"; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 3 ;;
  esac
  shift
done

command -v sqlite3 >/dev/null 2>&1 || {
  echo "sqlite3 not found; cannot read the orchestrator state" >&2
  exit 3
}
[ -f "$DB" ] || {
  echo "orchestrator db not found: $DB" >&2
  echo "set ENGINETAILOR_DSH_DB, or --db PATH" >&2
  exit 3
}

# 一次查询取三件事，避免对 live 库反复开合：
#   1  最近一次 accept 决策（= 通道确实接了活）
#   2  最近一次**派单** trigger（addressed=mention 且 human=1）
#   3  该 trigger 的决策 kind / reason（没有就是空）
read -r LAST_ACK LAST_DISPATCH_AT LAST_DISPATCH_THREAD LAST_KIND LAST_REASON <<EOF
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
         coalesce((select reason from verdict),'-');
" 2>/dev/null)
EOF

[ -n "${LAST_ACK:-}" ] || { echo "could not read the orchestrator state (db locked or schema changed): $DB" >&2; exit 3; }

NOW_EPOCH="$(date -u +%s)"
CHECKED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ISO8601（可带小数秒）→ epoch。date(1) 在 macOS 上不吃小数秒，先截掉。
to_epoch () {
  [ "$1" = "-" ] && { echo ""; return; }
  local clean="${1%%.*}"
  clean="${clean%Z}"
  date -u -j -f "%Y-%m-%dT%H:%M:%S" "$clean" +%s 2>/dev/null || echo ""
}
minutes_since () {
  local epoch; epoch="$(to_epoch "$1")"
  [ -z "$epoch" ] && { echo ""; return; }
  echo $(( (NOW_EPOCH - epoch) / 60 ))
}

AGE_MIN="$(minutes_since "$LAST_ACK")"
DISPATCH_AGE="$(minutes_since "$LAST_DISPATCH_AT")"

# ---- 判定 -------------------------------------------------------------------
# 顺序要紧：先看「最近一次派单怎么了」，再退回「有没有派过单」。
# 反过来会把「5 小时没人派单」报成通道死 —— 那是 #421 里 GitHub 信号的原病。
if [ "$LAST_DISPATCH_AT" = "-" ]; then
  STATUS=unknown; ALIVE=null; REASON=never_dispatched
elif [ "$LAST_KIND" = "accept" ]; then
  # 一次成功不会无限期保鲜。今晚最后一次 accept 是 #411 14:14:01，承接方
  # 14:18:25 就彻底不说话了 —— 在 15:00 查，「最近一次派单被接了」依然为真，
  # 但通道其实已经死了，#414 在 17:00 证明了这一点。拿 5 小时前的成功说
  # 「派出去会被接」，和把在途判成活是同一个病。超过 stale 就退回 unknown。
  if [ -n "$AGE_MIN" ] && [ "$AGE_MIN" -ge "$STALE_MINUTES" ]; then
    STATUS=unknown; ALIVE=null; REASON=stale_success
  else
    STATUS=alive;   ALIVE=true; REASON=routed
  fi
elif [ "$LAST_KIND" = "unavailable" ]; then
  STATUS=broken;  ALIVE=false; REASON="$LAST_REASON"
elif [ "$LAST_KIND" = "-" ]; then
  # 派单进来了但还没有决策：宽限内算在途，超了算卡住。
  if [ -n "$DISPATCH_AGE" ] && [ "$DISPATCH_AGE" -ge "$GRACE_MINUTES" ]; then
    STATUS=broken; ALIVE=false; REASON=no_decision
  else
    # **在途不是「活」。** 第一版把它判成 alive 并打印「派出去会被接」——
    # 而今晚最近 9 次派单全部 timeout，一条尚未裁决的派单恰恰最可能也是 timeout。
    # 「还没结果」就写「还没结果」，不替它预言成功（答错比不答更糟）。
    STATUS=unknown; ALIVE=null; REASON=in_flight
  fi
else
  # ignore/stop 之类：这一条没被当成派单（no_mention / not_a_member / said …）。
  # 它**不证明**通道坏，只证明这一条没被接 —— 用成功路由的岁数来判。
  if [ -n "$AGE_MIN" ] && [ "$AGE_MIN" -ge "$STALE_MINUTES" ]; then
    STATUS=unknown; ALIVE=null; REASON="last_dispatch_${LAST_KIND}_${LAST_REASON}"
  else
    STATUS=alive;   ALIVE=true; REASON="last_dispatch_${LAST_KIND}_${LAST_REASON}"
  fi
fi

# 从没成功过的话，岁数是「未知」，不编一个数出来。
[ -z "$AGE_MIN" ] && AGE_JSON=null || AGE_JSON="$AGE_MIN"
[ "$LAST_ACK" = "-" ] && ACK_JSON=null || ACK_JSON="\"$LAST_ACK\""

if [ "$JSON" -eq 1 ]; then
  cat <<JSONOUT
{
  "last_ack_at": $ACK_JSON,
  "age_min": $AGE_JSON,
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
  echo "最后接单   : ${LAST_ACK}${AGE_MIN:+（${AGE_MIN} 分钟前）}"
  echo "最后派单   : ${LAST_DISPATCH_AT}  ${LAST_DISPATCH_THREAD}"
  echo "该单的决策 : ${LAST_KIND}/${LAST_REASON}${DISPATCH_AGE:+（${DISPATCH_AGE} 分钟前）}"
  echo "原因       : $REASON"
  echo
  case "$STATUS" in
    alive)
      echo "通道正常 —— 派出去会被接。" ;;
    broken)
      echo "**派单不会被接。再开一条 issue 不会改变这件事。**"
      [ "$REASON" = "timeout" ] && echo "评估超时：问题在执行器一侧，不在 issue 上。"
      [ "$REASON" = "no_decision" ] && echo "派单已进来但超过 ${GRACE_MINUTES} 分钟没有决策：评估卡住了。"
      echo "先把执行器修活，再在**已有**那条单上评论重派（不要新开）。" ;;
    unknown)
      if [ "$REASON" = "in_flight" ]; then
        echo "最近一次派单**还没有裁决**（${DISPATCH_AGE} 分钟，宽限 ${GRACE_MINUTES}）。"
        echo "在途不等于会被接 —— 过一会儿再跑本探针看裁决结果，先别开新单。"
      else
        echo "通道**未被测过** —— 最近一次成功路由已超过 ${STALE_MINUTES} 分钟，"
        echo "但此后没有派过单。既不能说活，也不能说死。"
        echo "要确认，就在已有的单上评论一次再跑本探针。"
      fi ;;
  esac
fi

case "$STATUS" in
  alive) exit 0 ;;
  broken) exit 1 ;;
  *) exit 2 ;;
esac

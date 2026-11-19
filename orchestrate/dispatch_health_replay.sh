#!/usr/bin/env bash
# #584 第 136 轮：用 2026-11-19 的真实时刻回放 dispatch_health.sh 的两个现场。
#
#   回放 A（15:19:03Z，安静）：restarter 的 actions.log 那一刻读到 poll_age=6m；
#     真库里最近一次 accept 是 github:582 的 14:18:22.262Z；最近一次 mention 派单
#     （trigger 581）是 14:23:41Z 且至今没有决策。旧判据按「派单距今 55 分钟 > 15」
#     报 broken/no_decision；正确结论是 idle（游标 6 分钟前前进过）。
#
#   回放 B（12:51:40Z 冻结，反事实延续到 13:13:58Z）：游标停在 12:51:40Z，
#     13:13:58Z 是 restarter 在 20 分钟门槛后的第一个 tick（冻结后 22m18s）；
#     真库里最近一次 accept 是 09:47:28.876Z（trigger 562, 09:32:46Z）。
#     旧判据只给 unknown/stale_success（退出码 2）；游标冻结才是 broken（退出码 1）。
#
# 用法：
#   orchestrate/dispatch_health_replay.sh                     # 只回放新判据
#   DSH_HEALTH_OLD_SCRIPT=/tmp/old_dispatch_health.sh \
#     orchestrate/dispatch_health_replay.sh                   # 同时回放旧判据（对照）
#
# 旧判据用「相对此刻的年龄」重建（它没有固定时刻的入口），所以对照列是可跑的；
# 新判据用真实绝对时刻 + ENGINETAILOR_DISPATCH_NOW。全部 PASS 才退出 0。
set -euo pipefail

DIR=$(cd "$(dirname "$0")" && pwd)
NEW=${DSH_HEALTH_SCRIPT:-$DIR/dispatch_health.sh}
OLD=${DSH_HEALTH_OLD_SCRIPT:-}
[ -f "$NEW" ] || { echo "probe not found: $NEW" >&2; exit 2; }
[ -x /usr/bin/sqlite3 ] || command -v sqlite3 >/dev/null || { echo "sqlite3 not found" >&2; exit 2; }

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

epoch () {
  date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$1" +%s 2>/dev/null \
    || date -u -d "$1" +%s
}

# 与 live 库同构（只建探针用到的三张表）。
schema () {
  sqlite3 "$1" <<'SQL'
create table trigger (id text primary key, value text not null, at text not null);
create table decision (id text primary key, thread text not null, value text not null);
create table kv (key text primary key, value text not null);
SQL
}

# $1 db, $2 mode(abs|rel), $3 case(A|B)
build () {
  local db=$1 mode=$2 case=$3
  schema "$db"
  if [ "$mode" = abs ]; then
    if [ "$case" = A ]; then
      sqlite3 "$db" <<'SQL'
insert into trigger values ('trig-580', '{"id":"trig-580","addressed":"mention","human":1,"channel":{"thread":"github:582"}}', '2026-11-19T14:07:28.000Z');
insert into decision values ('dec-accept', 'github:582', '{"id":"dec-accept","threadKey":"github:582","triggerIds":["trig-580"],"at":"2026-11-19T14:18:22.262Z","kind":"accept","reason":[{"code":"explicitRouted"}]}');
insert into trigger values ('trig-581', '{"id":"trig-581","addressed":"mention","human":1,"channel":{"thread":"github:582"}}', '2026-11-19T14:23:41.000Z');
insert into kv values ('github-since', '"2026-11-19T15:13:03.000Z"');
SQL
    else
      sqlite3 "$db" <<'SQL'
insert into trigger values ('trig-562', '{"id":"trig-562","addressed":"mention","human":1,"channel":{"thread":"github:576"}}', '2026-11-19T09:32:46.000Z');
insert into decision values ('dec-accept', 'github:576', '{"id":"dec-accept","threadKey":"github:576","triggerIds":["trig-562"],"at":"2026-11-19T09:47:28.876Z","kind":"accept","reason":[{"code":"explicitRouted"}]}');
insert into kv values ('github-since', '"2026-11-19T12:51:40.000Z"');
SQL
    fi
  else
    if [ "$case" = A ]; then
      sqlite3 "$db" <<'SQL'
insert into trigger values ('trig-580', '{"id":"trig-580","addressed":"mention","human":1,"channel":{"thread":"github:582"}}', strftime('%Y-%m-%dT%H:%M:%fZ','now','-60 minutes'));
insert into decision values ('dec-accept', 'github:582', '{"id":"dec-accept","threadKey":"github:582","triggerIds":["trig-580"],"at":"' || strftime('%Y-%m-%dT%H:%M:%fZ','now','-60 minutes') || '","kind":"accept","reason":[{"code":"explicitRouted"}]}');
insert into trigger values ('trig-581', '{"id":"trig-581","addressed":"mention","human":1,"channel":{"thread":"github:582"}}', strftime('%Y-%m-%dT%H:%M:%fZ','now','-55 minutes'));
insert into kv values ('github-since', '"' || strftime('%Y-%m-%dT%H:%M:%fZ','now','-6 minutes') || '"');
SQL
    else
      sqlite3 "$db" <<'SQL'
insert into trigger values ('trig-562', '{"id":"trig-562","addressed":"mention","human":1,"channel":{"thread":"github:576"}}', strftime('%Y-%m-%dT%H:%M:%fZ','now','-221 minutes'));
insert into decision values ('dec-accept', 'github:576', '{"id":"dec-accept","threadKey":"github:576","triggerIds":["trig-562"],"at":"' || strftime('%Y-%m-%dT%H:%M:%fZ','now','-206 minutes') || '","kind":"accept","reason":[{"code":"explicitRouted"}]}');
insert into kv values ('github-since', '"' || strftime('%Y-%m-%dT%H:%M:%fZ','now','-22 minutes') || '"');
SQL
    fi
  fi
}

# 跑一个探针，打印 "status/reason exit"
verdict () {
  local script=$1 db=$2 now=$3 out code status
  set +e
  out=$(ENGINETAILOR_DISPATCH_NOW="$now" /bin/bash "$script" --json --db "$db" 2>/dev/null)
  code=$?
  set -e
  status=$(printf '%s' "$out" | python3 -c '
import json, sys
try:
    value = json.load(sys.stdin)
except ValueError:
    print("unreadable")
    raise SystemExit
dispatch = (value.get("last_dispatch") or {}).get("age_min")
def show(item):
    return "-" if item is None else str(item)
print("%s/%s cursor=%sm decision=%sm dispatch=%sm" % (
    value.get("status"), value.get("reason"), show(value.get("cursor_age_min")),
    show(value.get("age_min")), show(dispatch)))
' 2>/dev/null) || status=unreadable
  printf '%s exit=%s' "${status:-unreadable}" "$code"
}

fail=0
echo '| case | check time (UTC) | new criterion | old criterion (contrast) |'
echo '|---|---|---|---|'
for case in A B; do
  now=2026-11-19T15:19:03Z; [ "$case" = B ] && now=2026-11-19T13:13:58Z
  now_epoch=$(epoch "$now")
  build "$tmp/abs_$case.sqlite" abs "$case"
  new=$(verdict "$NEW" "$tmp/abs_$case.sqlite" "$now_epoch")
  old='- (not supplied)'
  if [ -n "$OLD" ]; then
    build "$tmp/rel_$case.sqlite" rel "$case"
    old=$(verdict "$OLD" "$tmp/rel_$case.sqlite" "$(date -u +%s)")
  fi
  case "$case" in
    A) expect_new='idle/no_decision/0'; expect_old='broken/no_decision/1' ;;
    B) expect_new='broken/cursor_frozen/1'; expect_old='unknown/stale_success/2' ;;
  esac
  ok=1
  [ "${new%% *}/${new##*exit=}" = "$expect_new" ] || ok=0
  if [ -n "$OLD" ]; then
    [ "${old%% *}/${old##*exit=}" = "$expect_old" ] || ok=0
  fi
  [ "$ok" -eq 1 ] || fail=1
  printf '| %s | %s | %s | %s |\n' "$case" "$now" "$new" "$old"
done

if [ -n "$OLD" ]; then
  echo
  echo "A: 旧判据按决策年龄把「安静」报成 broken（owner 今晚 11 次重启的原因）；新判据 idle/0。"
  echo "B: 旧判据只给 unknown/2；新判据按游标冻结给 broken/1（不放宽报警）。"
else
  echo
  echo "未提供 DSH_HEALTH_OLD_SCRIPT，只回放了新判据。"
fi
if [ "$fail" -eq 0 ]; then
  echo 'REPLAY PASS'
else
  echo 'REPLAY FAIL' >&2; exit 1
fi

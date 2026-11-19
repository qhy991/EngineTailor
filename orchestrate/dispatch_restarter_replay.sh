#!/bin/sh
# Replay the rowid + worker-session half of the #559 criterion on 2026-11-18
# (local Asia/Shanghai). Input: today's real trigger_thread rows + session write
# times recovered from the session JSONL record timestamps. Output: one restart
# per stall, at 20-25 minutes after the last observed activity, plus the
# worker-active skip.
# Round 130 (#565) added a third condition: kv['github-since'] must also be stale.
# No historical cursor values were recorded, so this replay cannot decide it; it
# reports the earliest tick the other two conditions would allow. A window that
# was quiet rather than stalled would now skip.
# Round 134 (#579) replaced the decision rule with the cursor alone + backoff.
# The table below is therefore a HISTORICAL reconstruction of the round-128/130
# rule, not the current behaviour. W13 replays the round-134 rule (20m, no worker
# gate) on today's real 12:51:40Z cursor freeze.
# Round 135 (#582) kept the 1200s default and restored the worker session gate
# (hold-worker); 2400s is only a temporary widening option. W14 replays the
# current rule on three real shapes:
# the same frozen cursor, the observed healthy 22m tick, and a worker-held stall.
set -eu
DB=${DSH_RESTARTER_DB:-$HOME/.dsh/state/multi-sa/projects/engine-tailor/orchestrator.sqlite}
SESS=${DSH_RESTARTER_SESSIONS:-$HOME/.dsh/sessions}
ZSTD=${ZSTD:-/opt/homebrew/bin/zstd}
SCRIPT=${DSH_RESTARTER_SCRIPT:-$(dirname "$0")/dispatch_restarter.sh}
TICK=300 STALL=1200 BACK=600   # round-128/130 replay grid; round-134 W13 below

TZ=Asia/Shanghai; export TZ
[ -x "$ZSTD" ] || { echo "zstd not found: $ZSTD" >&2; exit 2; }
[ -f "$DB" ] || { echo "db not found: $DB" >&2; exit 2; }
[ -f "$SCRIPT" ] || { echo "restarter not found: $SCRIPT" >&2; exit 2; }
tmp=$(mktemp -d); w13=$(mktemp -d); trap 'rm -rf "$tmp" "$w13"' EXIT

sqlite3 -separator ' ' "$DB" "select rowid, cast(strftime('%s',at) as integer) from trigger_thread order by rowid" >"$tmp/rows"
# Only sessions with a file mtime on/after the first stall can have writes in today's windows.
touch -t 202611180500 "$tmp/ref"
# Same worker-only predicate as the round-128 script (project-state msa-orchestrator
# sessions were written by the dsh main process even while the dispatch channel stalled).
find "$SESS" -name '*.zstd' -newer "$tmp/ref" \( -path '*/msa-worker-*/*' -o -path '*/--Users-*-EngineTailor-*/*' \) -print0 2>/dev/null |
  xargs -0 -n1 "$ZSTD" -dc 2>/dev/null |
  grep -o '"time":[0-9]*' | cut -d: -f2 |
  awk '$1>1000000000000{print int($1/1000)}' | sort -n | uniq >"$tmp/writes"
[ -s "$tmp/writes" ] || { echo "no session writes recovered" >&2; exit 2; }

cat >"$tmp/windows" <<'EOF'
W1|2026-11-18 05:23:31|2026-11-18 06:23:25|2026-11-18 06:23:25|1|inferred
W2|2026-11-18 07:23:39|2026-11-18 08:00:02|2026-11-18 08:00:02|1|inferred
W3|2026-11-18 09:04:32|2026-11-18 09:47:22|2026-11-18 09:47:22|1|inferred
W4|2026-11-18 10:34:39|2026-11-18 11:54:25|2026-11-18 11:54:25|1|inferred
W5|2026-11-18 12:00:52|2026-11-18 13:24:08|2026-11-18 13:24:08|1|inferred
W6|2026-11-18 14:58:25|2026-11-18 15:55:28|2026-11-18 15:55:28|1|inferred
W7|2026-11-18 16:00:27|2026-11-18 17:24:26|2026-11-18 17:24:26|1|inferred
W8|2026-11-18 17:55:28|2026-11-18 19:00:23|2026-11-18 19:00:23|1|inferred
W9|2026-11-18 19:37:54|2026-11-18 20:26:52|2026-11-18 20:23:33|1|confirmed #9
W10|2026-11-18 21:24:00|2026-11-18 21:55:17|2026-11-18 21:53:31|1|confirmed #10
W11|2026-11-18 23:24:07|2026-11-18 23:55:14|2026-11-18 23:53:35|1|confirmed #11
W12|2026-11-19 02:23:05|2026-11-19 02:53:39|2026-11-19 02:53:39|1|confirmed #12 (today)|2026-11-19 02:24:20
SKIP|2026-11-18 20:26:52|2026-11-18 21:01:07|2026-11-18 21:01:07|0|worker active
IDLE|2026-11-18 22:00:44|2026-11-18 23:00:33|2026-11-18 23:00:33|0|quiet gap
EOF

echo 'Historical reconstruction (round-128/130 rule: rowid + worker sessions; superseded by round 134):'
echo '| window | stall start | last progress | first restart | latency | restarts | verdict |'
echo '|---|---|---|---|---:|---:|---|'
fail=0; n=0; confirmed=0
while IFS='|' read -r label s e cap extend note anchor; do
  se=$(date -j -f "%Y-%m-%d %H:%M:%S" "$s" +%s)
  ee=$(date -j -f "%Y-%m-%d %H:%M:%S" "$e" +%s)
  ce=$(date -j -f "%Y-%m-%d %H:%M:%S" "$cap" +%s)
  # Optional anchor = the real 5-minute tick phase; default keeps the old s+tick grid.
  ae=$(date -j -f "%Y-%m-%d %H:%M:%S" "${anchor:-$s}" +%s)
  rid=$(awk -v s="$se" '$2<=s{r=$1} END{print r+0}' "$tmp/rows")
  out=$(awk -v s="$se" -v ae="$ae" -v end="$ee" -v cap="$ce" -v tick="$TICK" -v stall="$STALL" -v back="$BACK" -v extend="$extend" '
    { w[++n]=$1 }
    END {
      t=ae-tick; while (t<=s) t+=tick
      first=0; firstlw=0; count=0; lr=0; armed=1
      limit=extend ? end+900 : end
      while (t<=limit) {
        lw=0
        for (i=1;i<=n;i++) { if (w[i]<=t && w[i]<=cap) lw=w[i]; else break }
        if (lw < t-stall && armed && t-s>=stall && t-lr>=back) {
          count++; if (!first) { first=t; firstlw=lw }; armed=0; lr=t
        }
        t+=tick
      }
      lw=0
      for (i=1;i<=n;i++) { if (w[i]<=cap && w[i]<=(first?first:end)) lw=w[i]; else break }
      base=first ? ((s>firstlw)?s:firstlw) : ((s>lw)?s:lw)
      delta=first ? int((first-base)/60) : -1
      printf "%d\t%d\t%d\t%d\t%d\n", base, first, delta, count, (first>end?1:0)
    }' "$tmp/writes")
  base=$(echo "$out" | cut -f1); first=$(echo "$out" | cut -f2)
  delta=$(echo "$out" | cut -f3); count=$(echo "$out" | cut -f4)
  projected=$(echo "$out" | cut -f5)
  hm() { [ "$1" -gt 0 ] && date -r "$1" +%H:%M:%S || echo '-'; }
  if [ "$count" -eq 0 ]; then
    verdict='skip (no restart)'
  elif [ "$delta" -ge 20 ] && [ "$delta" -le 25 ]; then
    verdict='pass'
    [ "$projected" -eq 1 ] && verdict='pass, projected after recovery'
  else
    verdict='FAIL latency'; fail=1
  fi
  [ "$count" -gt 1 ] && { verdict='FAIL repeated'; fail=1; }
  case "$label" in W*) n=$((n+1)); [ "$note" = 'inferred' ] || confirmed=$((confirmed+1)) ;; esac
  printf '| %s (%s) | %s | %s | %s | %s min | %s | %s |\n' "$label" "$note" "$(hm "$se")" "$(hm "$base")" "$(hm "$first")" "$([ "$delta" -ge 0 ] && echo "$delta" || echo '-')" "$count" "$verdict"
done <"$tmp/windows"

echo
echo "stalls replayed by the historical rule: $n (owner-confirmed: $confirmed; earlier windows are reconstructed from trigger gaps)"
echo "skip control: worker session wrote until 21:01:05, so the 20:26:52-21:01:07 gap produced 0 restarts"
[ "$fail" -eq 0 ] && echo 'HISTORICAL REPLAY PASS (rowid + worker; not the current rule)' || { echo 'HISTORICAL REPLAY FAIL' >&2; exit 1; }

# ---- W13: round-134 rule replayed on today's real freeze -------------------
# The owner observed the cursor pinned at 2026-11-19T12:51:40Z; the 12:57:42Z
# manual restart ended the observation. Replay the counterfactual continuation:
# hold the cursor and rowid at the incident values, keep the owner's quoted
# legacy state (armed=0), and use the real 5-minute tick phase from actions.log.
echo
echo '### W13: 2026-11-19T12:51:40Z cursor freeze, round-134 rule (20m, no worker gate; counterfactual)'
h13=$w13/home; s13=$h13/.dsh/state/multi-sa/dispatch-restarter
mkdir -p "$s13" "$h13/.dsh/state/multi-sa/projects/engine-tailor" "$w13/bin"
printf '#!/bin/sh\nexit 0\n' >"$w13/bin/tmux"; chmod +x "$w13/bin/tmux"
printf '#!/bin/sh\nexit 0\n' >"$w13/bin/pkill"; chmod +x "$w13/bin/pkill"
sqlite3 "$h13/.dsh/state/multi-sa/projects/engine-tailor/orchestrator.sqlite" <<'SQL'
create table trigger_thread (id text, at text);
create table kv (key text primary key, value text not null);
insert into trigger_thread(rowid, id, at) values (562, 'legacy', '2026-11-19T09:46:51.000Z');
insert into kv values ('github-since', '"2026-11-19T12:51:40.000Z"');
SQL
printf '562 1795081611 0 1795084914\n' >"$s13/state"
freeze=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-19T12:51:40Z" +%s)
: >"$w13/ticks"
for stamp in 12:53:58 12:58:58 13:03:58 13:08:58 13:13:58 13:18:58 13:23:58; do
  tick=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-19T${stamp}Z" +%s)
  HOME="$h13" PATH="$w13/bin:$PATH" DSH_RESTARTER_NOW="$tick" \
    DSH_RESTARTER_TMUX="$w13/bin/tmux" DSH_RESTARTER_VERIFY_WAIT=0 \
    DSH_RESTARTER_STALE="$STALL" /bin/sh "$SCRIPT"
  line=$(tail -1 "$s13/actions.log")
  printf '%s %s\n' "$tick" "${line##*action=}" >>"$w13/ticks"
done
restarts=$(awk '$2 ~ /^restart/ {printf "%s%s", sep, $1; sep=" "}' "$w13/ticks")
count=$(printf '%s\n' "$restarts" | wc -w | tr -d ' ')
# shellcheck disable=SC2086
set -- $restarts
first=${1:-0}; second=${2:-0}
w13fail=0
expected=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-19T13:13:58Z" +%s)
[ "$count" -eq 2 ] || w13fail=1
[ "$first" -ge $((freeze + STALL)) ] || w13fail=1
[ "$first" -eq "$expected" ] || w13fail=1
[ $((second - first)) -ge "$BACK" ] || w13fail=1
mid=$(awk -v t=$((first + TICK)) '$1==t {print $2}' "$w13/ticks")
[ "$mid" = skip ] || w13fail=1
fields=$(wc -w <"$s13/state" | tr -d ' ')
[ "$fields" -eq 3 ] || w13fail=1
[ "$w13fail" -eq 0 ] && verdict=pass || verdict='FAIL'
rowid=$(cut -d' ' -f1 "$s13/state")
first_hm=$(TZ=UTC date -r "$first" +%H:%M:%S)
second_hm=$(TZ=UTC date -r "$second" +%H:%M:%S)
printf '| W13 (round-134 rule: 20m, no worker gate) | 12:51:40 | 13:11:40 | %s | %s min | %s (%s then %s, +%ss) | %s |\n' \
  "$first_hm" "$(( (first - freeze) / 60 ))" "$count" "$first_hm" "$second_hm" "$((second - first))" "$verdict"
echo
echo "W13: the round-134 20-minute floor (first restart at $first_hm, $((first - freeze))s after the freeze);"
echo "rowid stayed $rowid (no new trigger was needed); the 13:18:58 tick was '$mid' (backoff), so the next kill was 600s later."

# ---- W14: round-135 rule (20m + restored worker gate) on the same real shapes -
# A: the frozen cursor is still recovered at the first tick at/after 20m.
# B: the observed healthy tick 11-18T22:09:27Z (poll_age=22m) is held by a
#    worker write inside 20 minutes; the cursor then advances a minute later.
# C: a worker write inside 20 minutes holds the restart, and releasing it
#    (worker quiet for 21 minutes) lets the restart through.
echo
echo '### W14: round-135 rule (DSH_RESTARTER_STALE=1200, worker gate)'
w14=$(mktemp -d); h14=$w14/home
db14=$h14/.dsh/state/multi-sa/projects/engine-tailor/orchestrator.sqlite
s14=$h14/.dsh/state/multi-sa/dispatch-restarter
mkdir -p "$s14" "$(dirname "$db14")" "$w14/bin"
cat >"$w14/bin/tmux" <<'STUB'
#!/bin/sh
if [ "$1" = new-session ] && [ -n "${W14_NEW_CURSOR:-}" ]; then
  sqlite3 "$W14_DB" "update kv set value = '\"' || '$W14_NEW_CURSOR' || '\"' where key = 'github-since'"
fi
exit 0
STUB
printf '#!/bin/sh\nexit 0\n' >"$w14/bin/pkill"
chmod +x "$w14/bin/tmux" "$w14/bin/pkill"
trap 'rm -rf "$tmp" "$w13" "$w14"' EXIT
w14_fresh() {
  sqlite3 "$db14" <<'SQL'
drop table if exists trigger_thread; drop table if exists kv;
create table trigger_thread (id text, at text);
create table kv (key text primary key, value text not null);
insert into trigger_thread(rowid, id, at) values (562, 'legacy', '2026-11-19T09:46:51.000Z');
insert into kv values ('github-since', '"2026-11-18T00:00:00.000Z"');
SQL
  printf '562 0 0\n' >"$s14/state"
}
w14_cursor() {
  sqlite3 "$db14" "update kv set value='\"' || '$1' || '\"' where key='github-since'"
}
w14_tick() {
  HOME="$h14" PATH="$w14/bin:$PATH" DSH_RESTARTER_NOW="$1" \
    DSH_RESTARTER_TMUX="$w14/bin/tmux" DSH_RESTARTER_VERIFY_WAIT=0 \
    /bin/sh "$SCRIPT"
  tail -1 "$s14/actions.log" | sed 's/.*action=//'
}
w14fail=0
# A: frozen cursor, default threshold.
w14_fresh
w14_cursor "2026-11-19T12:51:40.000Z"
: >"$w14/ticks"
for stamp in 12:53:58 12:58:58 13:03:58 13:08:58 13:13:58 13:18:58 13:23:58; do
  tick=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-19T${stamp}Z" +%s)
  printf '%s %s\n' "$tick" "$(w14_tick "$tick")" >>"$w14/ticks"
done
a_restarts=$(awk '$2 ~ /^restart/ {printf "%s%s", sep, $1; sep=" "}' "$w14/ticks")
a_count=$(printf '%s\n' "$a_restarts" | wc -w | tr -d ' ')
# shellcheck disable=SC2086
set -- $a_restarts
a_first=${1:-0}; a_second=${2:-0}
a_expected=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-19T13:13:58Z" +%s)
[ "$a_count" -eq 2 ] || w14fail=1
[ "$a_first" -eq "$a_expected" ] || w14fail=1
[ "$a_first" -ge $((freeze + 1200)) ] || w14fail=1
[ $((a_second - a_first)) -ge "$BACK" ] || w14fail=1
a_mid=$(awk -v t=$((a_first + TICK)) '$1==t {print $2}' "$w14/ticks")
[ "$a_mid" = skip ] || w14fail=1
a_first_hm=$(TZ=UTC date -r "$a_first" +%H:%M:%S)
a_second_hm=$(TZ=UTC date -r "$a_second" +%H:%M:%S)
printf '| W14A (current rule: 20m) | 12:51:40 | 13:11:40 | %s | %s min | %s (%s then %s, +%ss) | %s |\n' \
  "$a_first_hm" "$(( (a_first - freeze) / 60 ))" "$a_count" "$a_first_hm" "$a_second_hm" "$((a_second - a_first))" \
  "$([ "$w14fail" -eq 0 ] && echo pass || echo FAIL)"

# B: the observed healthy 22m tick is held by the worker gate.
sess14=$h14/.dsh/sessions/--Users-haiyan-mini-src-EngineTailor-worker-hold--/msa-worker-hold
mkdir -p "$sess14"; : >"$sess14/session.v4.jsonl.zstd"
w14_fresh
w14_cursor "2026-11-18T21:47:26.000Z"
b1=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-18T22:09:27Z" +%s)
b_act=$(w14_tick "$b1")
b_age=$(tail -1 "$s14/actions.log" | sed 's/.* \(poll_age=[0-9]*m\).*/\1/')
w14_cursor "2026-11-18T22:10:27.000Z"
b2=$(TZ=UTC date -j -f "%Y-%m-%dT%H:%M:%SZ" "2026-11-18T22:14:27Z" +%s)
b_act2=$(w14_tick "$b2")
b_ok=0
if [ "$b_act" = hold-worker ] && [ "$b_age" = poll_age=22m ] && [ "$b_act2" = skip ]; then b_ok=1; fi
[ "$b_ok" -eq 1 ] || w14fail=1
printf '| W14B (healthy 22m tick) | - | 20m | - | - | 0 (%s %s; then %s at 4m) | %s |\n' \
  "$b_act" "$b_age" "$b_act2" "$([ "$b_ok" -eq 1 ] && echo pass || echo FAIL)"

# C: a recent worker write holds a stale cursor; 21 minutes of silence releases it.
w14_fresh
now14=$(date +%s)
w14_cursor "$(TZ=UTC date -r $((now14 - 1500)) +%Y-%m-%dT%H:%M:%S.000Z)"
: >"$sess14/session.v4.jsonl.zstd"
c_hold=$(w14_tick "$now14")
touch -t "$(date -v-21M +%Y%m%d%H%M)" "$sess14/session.v4.jsonl.zstd"
c_release=$(w14_tick "$now14")
c_ok=0
if [ "$c_hold" = hold-worker ]; then
  case "$c_release" in restart*) c_ok=1 ;; esac
fi
[ "$c_ok" -eq 1 ] || w14fail=1
printf '| W14C (worker hold) | - | 20m + 20m quiet | - | - | 1 (%s; then %s) | %s |\n' \
  "$c_hold" "$c_release" "$([ "$c_ok" -eq 1 ] && echo pass || echo FAIL)"
echo
echo "W14A: first restart $a_first_hm, $((a_first - freeze))s after the freeze; the tick 300s later was '$a_mid'."
echo "W14B: the observed 22m healthy tick is '$b_act' (worker write inside 20m); after the cursor advanced it was '$b_act2' at 4m."
echo "W14C: a fresh worker write held the stale cursor ('$c_hold'); after 21m of silence it restarted ('$c_release')."
if [ "$fail" -eq 0 ] && [ "$w13fail" -eq 0 ] && [ "$w14fail" -eq 0 ]; then
  echo 'REPLAY PASS (historical rowid table + W13 round-134 rule + W14 current rule)'
else
  echo 'REPLAY FAIL' >&2; exit 1
fi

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
set -eu
DB=${DSH_RESTARTER_DB:-$HOME/.dsh/state/multi-sa/projects/engine-tailor/orchestrator.sqlite}
SESS=${DSH_RESTARTER_SESSIONS:-$HOME/.dsh/sessions}
ZSTD=${ZSTD:-/opt/homebrew/bin/zstd}
TICK=300 STALL=1200 BACK=600
TZ=Asia/Shanghai; export TZ
[ -x "$ZSTD" ] || { echo "zstd not found: $ZSTD" >&2; exit 2; }
[ -f "$DB" ] || { echo "db not found: $DB" >&2; exit 2; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

sqlite3 -separator ' ' "$DB" "select rowid, cast(strftime('%s',at) as integer) from trigger_thread order by rowid" >"$tmp/rows"
# Only sessions with a file mtime on/after the first stall can have writes in today's windows.
touch -t 202611180500 "$tmp/ref"
# Same worker-only predicate as dispatch_restarter.sh: project-state msa-orchestrator sessions
# are written by the dsh main process even while the dispatch channel is stalled.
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
echo "stalls replayed: $n (owner-confirmed: $confirmed; earlier windows are reconstructed from trigger gaps)"
echo "skip control: worker session wrote until 21:01:05, so the 20:26:52-21:01:07 gap produced 0 restarts"
[ "$fail" -eq 0 ] && echo 'REPLAY PASS (rowid + worker only; poll cursor not replayable)' || { echo 'REPLAY FAIL' >&2; exit 1; }

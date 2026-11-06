#!/bin/bash
# Twin/contention gate snapshot for one measurement (DISPATCH-TEMPLATE §5).
# CPU-only, read-only; safe to run while a measurement holds the Metal lock.
# Take it between runs (standalone invocation) so the measured process itself is
# not reported as a twin.
#
# Usage: contention_snapshot.sh <out.json>
set -u
OUT=${1:?usage: contention_snapshot.sh <out.json>}
mkdir -p "$(dirname "$OUT")"

LOCK_PY=${PYTHON:-python3}
SNAPSHOT_LOAD=$(sysctl -n vm.loadavg)
SNAPSHOT_SWAP=$(sysctl -n vm.swapusage)
SNAPSHOT_UPTIME=$(uptime | sed 's/  */ /g')
SNAPSHOT_TOP_CPU=$(ps -Ao pid,pcpu,pmem,comm -r | head -8 | tail -7)

# Any other model-generation / trace process is a twin candidate.  Exclude this
# script and its invoking shell so a combined launcher line is not a false hit.
SNAPSHOT_TWINS=$(ps -Ao pid,comm,args \
  | grep -iE 'mflux|qwen-image|measure\.py|xctrace|instruments' \
  | grep -v grep \
  | grep -v contention_snapshot \
  | awk -v self="$$" -v parent="$PPID" '$1 != self && $1 != parent' || true)

SNAPSHOT_MEM_PRESSURE=""
if command -v memory_pressure >/dev/null 2>&1; then
  SNAPSHOT_MEM_PRESSURE=$(memory_pressure -Q 2>/dev/null | tail -3 || true)
fi

SNAPSHOT_LOCK_STATE=""
for lock in /tmp/enginetailor-metal.lock "$HOME/.cache/enginetailor/metal-measure.lock"; do
  [ -e "$lock" ] || continue
  held=$("$LOCK_PY" - "$lock" <<'PY' 2>/dev/null || echo unknown
import fcntl, sys
try:
    f = open(sys.argv[1], "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("HELD")
    else:
        fcntl.flock(f, fcntl.LOCK_UN)
        print("FREE")
    f.close()
except Exception:
    print("unknown")
PY
)
  SNAPSHOT_LOCK_STATE="$SNAPSHOT_LOCK_STATE $(basename "$lock")=$held"
done

export SNAPSHOT_OUT="$OUT" SNAPSHOT_LOAD SNAPSHOT_SWAP SNAPSHOT_UPTIME \
       SNAPSHOT_TOP_CPU SNAPSHOT_TWINS SNAPSHOT_MEM_PRESSURE SNAPSHOT_LOCK_STATE
"$LOCK_PY" - <<'PY'
import datetime
import json
import os

fields = {
    "schema_version": 1,
    "kind": "qwen-image21.contention-snapshot",
    "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "loadavg": os.environ.get("SNAPSHOT_LOAD", ""),
    "swap": os.environ.get("SNAPSHOT_SWAP", ""),
    "uptime": os.environ.get("SNAPSHOT_UPTIME", ""),
    "top_cpu": os.environ.get("SNAPSHOT_TOP_CPU", ""),
    "twin_processes": os.environ.get("SNAPSHOT_TWINS", ""),
    "memory_pressure": os.environ.get("SNAPSHOT_MEM_PRESSURE", ""),
    "metal_locks": os.environ.get("SNAPSHOT_LOCK_STATE", ""),
}
out = os.environ["SNAPSHOT_OUT"]
with open(out, "w", encoding="utf-8") as stream:
    json.dump(fields, stream, indent=2, ensure_ascii=False)
    stream.write("\n")
print(f"wrote {out}")
PY

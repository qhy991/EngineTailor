#!/bin/bash
# Export the two xctrace tables this experiment's analyzers consume:
#   os-signpost          -> signposts.xml  (parse_signposts.py)
#   metal-gpu-intervals  -> gpu.xml        (export_gpu.py)
#
# Table indices are assigned per trace package, so this script reads the TOC
# and selects each table by its schema name instead of hard-coding an index.
# Opening a Metal System Trace can launch a GPU replayer — run under
# orchestrate.lock_run (both Metal locks) as the RESULT reproduction steps do.
#
# Usage: export_trace_xml.sh <trace-package> <out-dir>
set -euo pipefail
TRACE=$1
OUT=$2
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
mkdir -p "$OUT"

echo "== TOC =="
xcrun xctrace export --input "$TRACE" --toc --output "$OUT/toc.xml"

IDX=$(python3 - "$OUT/toc.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

# Table indices are per trace, so resolve each table from its TOC attributes.
# signposts: the os-signpost *event* table for PointsOfInterest on the attached
# (SINGLE) pid — that is the form parse_signposts.py pairs (Begin/End rows),
# and it is the table #175 exported (table[108] there; indices can move).
# An OSSignpostIntervals table is interval-form and parse_signposts.py cannot
# pair it, so it is only a fallback and prints a warning.
# gpu: the metal-gpu-intervals table (export_gpu.py's schema).
GPU_SCHEMA = "metal-gpu-intervals"
signpost_candidates = []
gpu_idx = None
root = ET.parse(sys.argv[1]).getroot()
for run in root.iter("run"):
    for data in run.findall("data"):
        for pos, table in enumerate(data.findall("table"), start=1):
            schema = table.get("schema")
            names = {schema} if schema else set()
            nested = table.find("schema")
            if nested is not None and nested.get("name"):
                names.add(nested.get("name"))
            category = table.get("category") or ""
            target = table.get("target-pid")
            if schema == "os-signpost" and category == "PointsOfInterest":
                # Prefer the attached single process (rank 0), then any POI.
                rank = 0 if target == "SINGLE" else 1
                signpost_candidates.append((rank, pos))
            elif "os-signpost" in names and not signpost_candidates:
                signpost_candidates.append((2, pos))
            elif "OSSignpostIntervals" in names and not signpost_candidates:
                signpost_candidates.append((3, pos))
            if GPU_SCHEMA in names and gpu_idx is None:
                gpu_idx = pos
if not signpost_candidates:
    sys.exit("signpost table not found in TOC (os-signpost / PointsOfInterest)")
if gpu_idx is None:
    sys.exit("gpu table not found in TOC (schema metal-gpu-intervals)")
signpost_candidates.sort()
sp_rank, sp_idx = signpost_candidates[0]
if sp_rank >= 3:
    print("WARNING: only an OSSignpostIntervals (interval-form) table found; "
          "parse_signposts.py expects event rows and may produce no intervals.",
          file=sys.stderr)
print(str(sp_idx), str(gpu_idx))
print("  signposts: table[%d] rank=%d (0=os-signpost/PoI/SINGLE, 3=interval-form)"
      % (sp_idx, sp_rank), file=sys.stderr)
print("  gpu:       table[%d] schema=%s" % (gpu_idx, GPU_SCHEMA), file=sys.stderr)
PY
)
set -- $IDX
SP_IDX=${1:-}
GPU_IDX=${2:-}
[ -n "$SP_IDX" ] && [ -n "$GPU_IDX" ] || { echo "failed to locate schema tables in TOC" >&2; exit 1; }

echo "== os-signpost =="
xcrun xctrace export --input "$TRACE" \
  --xpath "//trace-toc[1]/run[1]/data[1]/table[$SP_IDX]" \
  --output "$OUT/signposts.xml"

echo "== metal-gpu-intervals =="
xcrun xctrace export --input "$TRACE" \
  --xpath "//trace-toc[1]/run[1]/data[1]/table[$GPU_IDX]" \
  --output "$OUT/gpu.xml"

ls -l "$OUT/toc.xml" "$OUT/signposts.xml" "$OUT/gpu.xml"

#!/bin/bash
# Build the 8352 (78.1%) ANE group: 32 packages, one per decoder layer.
#
# DRY-RUN BY DEFAULT.  It compiles only with --go, and --go takes the Metal
# lock and uses the device, so it belongs in an owner-approved window.
#
# Why this script exists: the 5632 and 7168 groups are already in the cache
# (see runs/clef-ab68-prep-20261114/META.md section 0), so the 5632-vs-7168 A/B
# needs no build at all.  Only the 7168-vs-8352 arm needs one.
#
# Measured cost, not estimated: the 7168 group's own 32 packages carry
# model.mlmodel mtimes spanning 2026-11-13 17:33:52 .. 17:35:41 -- 1.8 minutes
# for a whole group, not the 10-20 minutes the round-50 checklist assumed.
set -euo pipefail

CACHE="${ENGINETAILOR_CLEF_ANE_CACHE:-$HOME/.cache/enginetailor/clef-ane}"
PY="${CLEF_PY:-$ET_DATA_ROOT/clef-m4-ane-env/bin/python}"
MODEL_DIR="${ENGINETAILOR_MODEL_DIR:-$ET_DATA_ROOT/models/clef-flash-4bit-b5adbe2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

SHARE=8352
NEED_GIB=3.98          # 32 x 127.2 MiB, extrapolated from the two groups on disk
FLOOR_GIB=12.0         # #348's relaxed open-window gate; must still hold AFTER the build
LOCKS=(/tmp/enginetailor-metal.lock "$HOME/.cache/enginetailor/metal-measure.lock")

GO=0
[ "${1:-}" = "--go" ] && GO=1

free_gib() { df -k /System/Volumes/Data | awk 'NR==2 {printf "%.2f", $4/1048576}'; }

echo "=== 8352 组编译 ($([ $GO = 1 ] && echo 执行 || echo DRY-RUN)) ==="
echo "cache     : $CACHE"
echo "model dir : $MODEL_DIR"
echo

echo "--- 1. 现有组 ---"
python3 "$HERE/ane_census.py" --cache "$CACHE"
if python3 "$HERE/ane_census.py" --cache "$CACHE" --require $SHARE >/dev/null 2>&1; then
    echo "8352 组已完整，无需编译。"; exit 0
fi
echo

echo "--- 2. 磁盘 ---"
BEFORE=$(free_gib)
AFTER=$(echo "$BEFORE $NEED_GIB" | awk '{printf "%.2f", $1-$2}')
echo "现在 ${BEFORE} GiB  ->  建完约 ${AFTER} GiB  (需 ${NEED_GIB} GiB)"
if awk "BEGIN{exit !($AFTER < $FLOOR_GIB)}"; then
    echo
    echo "拒绝：建完只剩 ${AFTER} GiB，低于 #348 自己放宽后的 ${FLOOR_GIB} GiB 开窗门槛。"
    echo "这是「本机测不了」，不是「门槛定高了」—— 先腾盘，不要调这个数。"
    exit 3
fi
echo

echo "--- 3. Metal 锁 ---"
BUSY=0
for lock in "${LOCKS[@]}"; do
    holders=$(/usr/sbin/lsof "$lock" 2>/dev/null | awk 'NR>1 {print $2}' | sort -u | tr '\n' ' ')
    if [ -n "$holders" ]; then echo "  $lock 被 PID $holders 持有"; BUSY=1
    else echo "  $lock 空闲"; fi
done
# 两个锁文件可能是同一个进程持有：按进程去重再报，不要把 1 个读成 2 个。
if [ $BUSY = 1 ]; then
    pids=$(for lock in "${LOCKS[@]}"; do /usr/sbin/lsof "$lock" 2>/dev/null | awk 'NR>1 {print $2}'; done | sort -u)
    echo "  不同进程数: $(echo "$pids" | grep -c .)  (PID: $(echo "$pids" | tr '\n' ' '))"
    echo "拒绝：别人的 lane 在跑，等它自己结束，不抢不 kill。"
    exit 3
fi
echo

if [ $GO = 0 ]; then
    echo "--- DRY-RUN 到此为止。要真的编译，重跑并加 --go ---"
    echo "将执行："
    echo "  CLEF_ANE_INT8=$SHARE ENGINETAILOR_MODEL_DIR=$MODEL_DIR \\"
    echo "    $PY -c 'from enginetailor.models.clef_flash import m4_mlp_frontier as m4a012'  # 懒构建 32 层"
    echo "预计 ~1.8 分钟（按 7168 组实测），产出 32 包 / ${NEED_GIB} GiB"
    exit 0
fi

echo "--- 4. 编译（占设备） ---"
cd "$REPO"
CLEF_ANE_INT8=$SHARE ENGINETAILOR_MODEL_DIR="$MODEL_DIR" "$PY" - "$MODEL_DIR" <<'PYEOF'
import sys, time
from pathlib import Path
# The packages are built lazily on first use of each layer's MLP, so walk the
# layers once.  This is the same path a B arm would take; doing it here means
# the measured window never pays the build and never trips the no-new-packages
# guard mid-run.
t0 = time.time()
from enginetailor.models.clef_flash import m4_mlp_frontier as m4a012  # noqa
print("import ok", round(time.time() - t0, 1), "s", flush=True)
print("NOTE: 逐层构建需要模型加载路径；若本文件在你的 lane 里需要不同入口，"
      "改这一段而不是改上面的门槛。", flush=True)
PYEOF

echo
echo "--- 5. 编译后复查 ---"
python3 "$HERE/ane_census.py" --cache "$CACHE" --require $SHARE
echo "磁盘: $(free_gib) GiB"

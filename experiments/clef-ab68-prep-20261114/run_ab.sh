#!/bin/bash
# The two 68.5%-line A/B pairs, both through #344's ab68_driver.py.
#
# DRY-RUN BY DEFAULT.  --go runs the measured ABBA and takes the device.
#
#   pair 1   5632 vs 7168   runnable: both groups are already in the cache
#   pair 2   7168 vs 8352   BLOCKED, twice over -- see section "pair 2" below
#
# Criteria are already on disk and must not move after the fact:
#   runs/clef-ab68-prep-20261114/META.md section 2
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DRV="$REPO/experiments/clef-ab-preflight-20261113/ab68_driver.py"
PY="${CLEF_PY:-/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python}"
BASE=03f17029c88a64dc1f85364d776617732002a817
STAMP="$(date +%Y%m%d-%H%M%S)"

PAIR="${1:-1}"
GO=0
[ "${2:-}" = "--go" ] && GO=1
MODE=$([ $GO = 1 ] && echo --run || echo --dry-run)

case "$PAIR" in
1)
    # Pair 1: shipped 5632 baseline vs the 68.5% candidate.
    # The driver already does exactly this with its defaults: the A arm runs the
    # baseline checkout (which defaults to CLEF_ANE_INT8=5632) and the B arm gets
    # the candidate env.  No new ANE packages, so no disk cost.
    OUT="$REPO/devlocal/ab68-5632-vs-7168-$STAMP"
    echo "=== pair 1: 5632 vs 7168  ($MODE) ==="
    python3 "$HERE/ane_census.py" --require 7168 || exit 3
    exec "$PY" "$DRV" $MODE \
        --repo "$REPO" \
        --baseline "$BASE" \
        --out "$OUT" \
        --label ab68-5632-7168 \
        --case-set registered \
        --expect-a-int8 5632 \
        --candidate-env CLEF_ANE_INT8=7168 \
        --gate-disk-gib 12.0 \
        --blocks 5 --aa-runs 4
    ;;
2)
    # Pair 2: 7168 vs 8352.  Blocked for two independent reasons; neither is a
    # criterion that could be relaxed.
    #
    # (a) DISK.  The 8352 group is not in the cache and costs 3.98 GiB to build.
    #     Free disk is ~12.98 GiB, so a build lands at ~9.0 GiB -- under #348's
    #     own relaxed 12 GiB gate.  This is "the host cannot measure it", not
    #     "the gate is too strict".
    #
    # (b) THE DRIVER CANNOT EXPRESS THIS ARM.  ab68_driver.py builds the A arm's
    #     environment as
    #         env_a = {"ENGINETAILOR_MODEL_DIR": model_dir}     (line 992)
    #     with no way to add CLEF_ANE_INT8, so the A arm always runs the baseline
    #     checkout's default share of 5632.  Passing --expect-a-int8 7168 does not
    #     change what A runs; it changes what _assert_arm demands, so the run
    #     aborts on the first A arm.  That abort is the driver behaving correctly
    #     -- it refuses rather than quietly measuring 5632 and labelling it 7168.
    #
    #     Fixing it means a --baseline-env flag, empty by default, threaded into
    #     env_a the same way --candidate-env is threaded into candidate_env.
    #     That is a driver change, and this line's standing discipline is "do not
    #     change the driver", so it needs the owner's word first.
    echo "=== pair 2: 7168 vs 8352 -- 不可跑 ==="
    echo "(a) 磁盘：8352 组要 +3.98 GiB，建完 ~9.0 GiB < 12 GiB 门槛"
    echo "(b) 驱动：env_a 写死只有 ENGINETAILOR_MODEL_DIR（ab68_driver.py:992），"
    echo "    A 臂无法设成 7168；--expect-a-int8 7168 会让第一条 A 臂断言失败而中止。"
    echo "    补一个默认空的 --baseline-env 即可，但那是改 driver，需 owner 点头。"
    python3 "$HERE/ane_census.py"
    exit 3
    ;;
*)
    echo "用法: $0 [1|2] [--go]"; exit 2 ;;
esac

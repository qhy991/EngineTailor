#!/bin/bash
# Regenerate the four A007 quality cases and their stock references on the M4.
#
# The diagnostic harness lives with PR #165.  Point HARNESS_ROOT at that
# checkout (or at the original experiment directory on this host); every model
# command still holds both shared Metal locks through orchestrate.lock_run.
#
# Run from the repository root.  Outputs are fresh paths under this
# experiment's gitignored runs/ directory.
set -u

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/qwen-image21-tolerance-20261105"
HARNESS_ROOT="${HARNESS_ROOT:-/Users/haiyan-mini/Agent4Kernel/EngineTailor/experiments/qwen-image21-ane-gpu-20261105}"
PY="${PY:-/tmp/qwenane313/bin/python}"
SNAPSHOT="${SNAPSHOT:-/tmp/qwenimg-snapshot/c78c0880dfa969d42a406e6abfadc2375bfa118d}"
LOCK1="$HOME/.cache/enginetailor/metal-measure.lock"
LOCK2="/tmp/enginetailor-metal.lock"
MASTER="$EXP/runs/quality-cases-tol2.log"
STATUS=0

cd "$ROOT" || exit 1
mkdir -p "$EXP/runs"

for required in "$PY" "$HARNESS_ROOT/measure.py" "$HARNESS_ROOT/frontier_ane.py" "$SNAPSHOT"; do
  if [ ! -e "$required" ]; then
    echo "missing required path: $required" >&2
    exit 2
  fi
done

note() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$MASTER"; }

run_case() {
  local label="$1" arm="$2" prompt="$3" width="$4" height="$5"
  local out="$EXP/runs/$label"
  local log="$EXP/runs/$label.log"
  if [ -e "$out" ]; then
    note "SKIP $label: output directory already exists"
    STATUS=1
    return
  fi
  note "START $label arm=$arm case=$prompt ${width}x${height}"
  local swap_before; swap_before="$(/usr/sbin/sysctl -n vm.swapusage)"
  local cmd=("$PY" "$HARNESS_ROOT/measure.py" --arm "$arm" --prompt-id "$prompt"
             --width "$width" --height "$height" --snapshot "$SNAPSHOT"
             --output "$out" --trace "")
  if [ "$arm" = ane ]; then
    cmd=(env "ANE_SHARED_CACHE=$HARNESS_ROOT/ane-cache-shared" "${cmd[@]}")
  fi
  "$PY" -m orchestrate.lock_run --lock "$LOCK1" --lock "$LOCK2" -- "${cmd[@]}" \
    >"$log" 2>&1
  local rc=$?
  local swap_after; swap_after="$(/usr/sbin/sysctl -n vm.swapusage)"
  note "DONE  $label rc=$rc swap_before=[$swap_before] swap_after=[$swap_after] log=$log"
  [ "$rc" -eq 0 ] || STATUS=1
}

run_case stock-512-tol2             stock composition-en  512  512
run_case ane-composition-512-tol2   ane   composition-en  512  512
run_case stock-poster-512-tol2      stock poster-zh       512  512
run_case ane-poster-512-tol2        ane   poster-zh       512  512
run_case stock-1024x576-tol2        stock composition-en 1024  576
run_case ane-composition-1024-tol2  ane   composition-en 1024  576
run_case stock-poster-1024x576-tol2 stock poster-zh      1024  576
run_case ane-poster-1024x576-tol2   ane   poster-zh      1024  576

note "FINISH status=$STATUS"
exit "$STATUS"

#!/bin/bash
# Two fresh-process arms under one continuous lock session (#195 round 10).
#
# Usage: run_pair.sh <python> <timeline-experiment-dir> <snapshot> \
#                      <out-A> <spec-A> <out-B> <spec-B> [steps]
#   step-cache-spec: "off", "control", or a ratio in (0,1) such as 0.25 / 0.5.
#   env PROMPT_ID (default composition-en), WIDTH/HEIGHT (default 512/512).
#
# Why a pair, not one arm per invocation: another ticket on this host runs its
# own measurements against the same two Metal locks.  A pair is the atomic unit
# for the AB/BA drift bracket -- the lock is held while *both* fresh processes
# run, so no other measurement can be inserted between the baseline and its
# candidate.  Each arm is still its own process, so "fresh-process" holds.
# Snapshots: before the pair (out-A), between the arms (out-B), after the pair
# (out-B).  The between-arms snapshot proves no other measurement ran inside
# the bracket (the lock probe reads HELD, by this session).
set -u
PY=$1
D=$2
SNAP=$3
OUT_A=$4
SPEC_A=$5
OUT_B=$6
SPEC_B=$7
STEPS=${8:-40}
WIDTH=${WIDTH:-512}
HEIGHT=${HEIGHT:-512}
PROMPT_ID=${PROMPT_ID:-composition-en}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT_A" "$OUT_B"

# Twin/contention snapshot before the pair starts (the measured process itself
# must not be reported as a twin).
bash "$HERE/contention_snapshot.sh" "$OUT_A/contention-before.json" || true

# Build one arm's command as a %q-escaped shell string.  No arrays: this host's
# /bin/bash is 3.2, where an empty array under `set -u` is an unbound-variable
# error.  Specs are validated/owned values (off | control | <ratio>).
build_cmd() {
  local out=$1 spec=$2 extra=""
  case "$spec" in
    off) ;;
    control) extra="--step-cache-control" ;;
    *) extra="--step-cache-ratio $spec" ;;
  esac
  printf '%q ' "$PY" "$D/measure.py" --snapshot "$SNAP" --output "$out" \
    --prompt-id "$PROMPT_ID" --steps "$STEPS" --candidate none \
    --width "$WIDTH" --height "$HEIGHT" $extra
}

CMD_A=$(build_cmd "$OUT_A" "$SPEC_A")
CMD_B=$(build_cmd "$OUT_B" "$SPEC_B")

# orchestrate.lock_run is a package in the ticket worktree root; it keeps both
# lock descriptors for the whole bash -c, i.e. across the pair.
cd "$ROOT" || exit 1
exec python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock "$HOME/.cache/enginetailor/metal-measure.lock" -- \
  bash -c "set -e; $CMD_A; bash '$HERE/contention_snapshot.sh' '$OUT_B/contention-before.json' || true; $CMD_B; bash '$HERE/contention_snapshot.sh' '$OUT_B/contention-after.json' || true"

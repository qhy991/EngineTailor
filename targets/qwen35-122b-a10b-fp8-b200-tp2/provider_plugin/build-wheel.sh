#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
output=${1:?usage: build-wheel.sh OUTPUT_DIRECTORY}

mkdir -p "$output"
SOURCE_DATE_EPOCH=1786233600 python3 -m pip wheel \
  --no-deps \
  --no-build-isolation \
  --wheel-dir "$output" \
  "$root"

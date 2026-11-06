#!/bin/bash
# Build the Apple Vision semantic probe (ObjC + Vision/ImageIO) for the
# reviewed-tolerance-v1 semantic review. CPU/ANE-only image analysis; run it
# BETWEEN measurements, never during one.
#
# Uses the Xcode app SDK: the active developer dir is Command Line Tools and
# its Swift toolchain is version-mismatched with the macOS 27 SDK, but clang
# + Objective-C + Vision links fine (validated 2026-11-06).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xcrun --sdk macosx clang -fobjc-arc -O2 \
    -framework Foundation -framework Vision -framework ImageIO \
    -framework CoreGraphics \
    -o "$HERE/semantic_probe" "$HERE/semantic_probe.m"
echo "built $HERE/semantic_probe"

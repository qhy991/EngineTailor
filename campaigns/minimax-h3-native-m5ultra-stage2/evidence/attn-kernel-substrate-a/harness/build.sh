#!/bin/sh
# Build the op-level M4 harness.  No Metal offline toolchain is needed: the
# kernels are compiled at runtime from attn_nax.metal by newLibraryWithSource:
# (the same path h3_gpu.m uses).
set -e
cd "$(dirname "$0")"
clang -fobjc-arc -O2 -o attn_bench attn_bench.m \
    -framework Foundation -framework Metal \
    -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph
echo "built $(pwd)/attn_bench"

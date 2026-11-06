# Qwen-Image 2.1 M4 — qmm tile micro-tune (issue #188, round 6)

Apparatus for the round-6 candidate: retile MLX's affine int4/bf16 quantized
matmul (`affine_qmm_t`) by changing **only** its compile-time tile
`BM/BK/BN`.  No math change, no group-size change, no pinned
site-packages edit, no MLX wheel rebuild.

* Target: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`
* Workload: 512×512 (M=1024 latent tokens) and 1024×576 (M=2304), 40 steps,
  guidance 1, linear, low-ram, fresh process, seed 42, prompt
  `composition-en`
* Snapshot: `c78c0880dfa969d42a406e6abfadc2375bfa118d`
* Host: Mac mini M4 16 GB; MLX 0.32.3 / mflux 0.22.0;
  `PY=/tmp/qwenane313/bin/python`
* Locks: `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`

## Files

| File | Role |
| --- | --- |
| [`probe_tiles.py`](probe_tiles.py) | Op-level A/A + tile sweep on the six real projection shapes; writes `runs/probe.json` |
| [`run_perf.sh`](run_perf.sh) | One trace-OFF 40-step perf arm under both locks (takes a contention snapshot first) |
| [`run_hardware.sh`](run_hardware.sh) | Same-recorder trace-ON structure arm: `lock_measure.py` → `measure.py` → `xctrace --attach` → table exports |
| [`lock_measure.py`](lock_measure.py) | Sorted `fcntl.flock` + `os.execv` so the traced pid holds the locks |
| [`contention_snapshot.sh`](contention_snapshot.sh) | Twin/lock/loadavg/memory snapshot taken *between* runs (DISPATCH-TEMPLATE §5) |

The candidate itself lives next to the recorder it patches (same pattern as
rounds 1–5):
[`experiments/qwen-image21-timeline-m4-20261105/qmm_tile_kernel.py`](../qwen-image21-timeline-m4-20261105/qmm_tile_kernel.py).
`measure.py` gained a `--candidate` flag; the baseline arm is
`--candidate none`, which is the unpatched rollback path.

## Mechanism

MLX 0.32.3's non-NAX `qmm()` hardcodes `BM=BN=BK=32` and routes
`affine_qmm_t` to the precompiled `mlx.metallib`; the entry template
`qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>` lives in the
installed header `mlx/backend/metal/kernels/quantized.h`, whose loader
static-asserts fix the legal space (`BK ∈ {32,64}` for group 64,
`BN ≤ 32`, `BK ≥ SIMD_SIZE`).  Each threadgroup loads one dequantized weight
tile and reuses it for `BM` rows, so `BM=64` halves the number of
threadgroups that reload the same weight tile while activation traffic and
the per-output FP32 accumulation order stay identical.  The header is
recursively inlined in-process (read-only) and passed as `header=` to
`mx.fast.metal_kernel`, whose `metal::utils()` preamble matches MLX's own
`quantized.metal` include order.  Header inline (~2 ms) and the Metal JIT
compile (~6 ms) are lazy and run on the candidate's first tiled call, so
they are a real, per-process candidate cost in the paired receipts.

## Reproduction

```bash
W=/Users/haiyan-mini/src/EngineTailor/qmm-tile-tuning-35cc5c000dd1
A=$W/experiments/qwen-image21-qmm-tiles-20261106
D=$W/experiments/qwen-image21-timeline-m4-20261105
PY=/tmp/qwenane313/bin/python
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# 0. signpost shim (one-time; gitignored in the timeline dir)
#    Use the Xcode SDK: the CLT 27.0 libSystem.tbd on this host is malformed.
cd $D && DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xcrun --sdk macosx clang -dynamiclib -O2 -Wno-unknown-attributes \
    -o libqwenimg_signpost.dylib signpost_shim.c

# 1. op-level probe (one locked foreground measurement)
cd $W && python3 -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- \
  $PY $A/probe_tiles.py --out $A/runs/probe.json

# 2. trace-OFF perf arm (run the four AB/BA arms one at a time, in RESULT.md order)
bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-baseline-40-a none 40
bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-candidate-40-a qmm-bm64-bk32-bn32 40
bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-candidate-40-b qmm-bm64-bk32-bn32 40
bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-baseline-40-b none 40

# 2b. workload cell 2: 1024x576 (same harness, WIDTH/HEIGHT env; one AB pair)
WIDTH=1024 HEIGHT=576 bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-baseline-1024 none 40
WIDTH=1024 HEIGHT=576 bash $A/run_perf.sh $PY $D $SNAP $A/runs/perf-candidate-1024 qmm-bm64-bk32-bn32 40

# 3. same-recorder trace-ON structure pair (self-locking; do not wrap in lock_run).
#    8 steps: a 40-step Metal System Trace bundle is ~3.2 GB, its xctrace save
#    phase took 15+ min, and its export needed a 36 GB Instruments index on
#    this host; the structure pair is analysis-only (never a performance
#    number), so the established 8-step round convention applies.  The A/A
#    RGB gate is the baseline structure arm's own hash.  run_hardware.sh also
#    tees its launcher log to <run-dir>.outer.log so crosscheck.py can extract
#    the xctrace/target exit codes for its integrity gate.
bash $A/run_hardware.sh $PY $D $SNAP $A/runs/structure-baseline-8 none 8
bash $A/run_hardware.sh $PY $D $SNAP $A/runs/structure-candidate-8 qmm-bm64-bk32-bn32 8

# 4. analysis chain (EXPECTED_RGB = baseline structure arm's rgb_sha256)
BREAK=$HOME/Agent4Kernel/qwen-image21-q4-ane-m4-flame-20261017/reference/breakdown.json
RGB=$($PY -c "import json;print(json.load(open('$A/runs/structure-baseline-8/receipt.json'))['rgb_sha256'])")
EXPECTED_RGB=$RGB PYTHON=$PY bash $D/scripts/analyze_all.sh $A/runs/structure-baseline-8 $BREAK
EXPECTED_RGB=$RGB PYTHON=$PY bash $D/scripts/analyze_all.sh $A/runs/structure-candidate-8 $BREAK
```

Raw `hw.trace` bundles and ktraces are deleted after the analysis chain (the
XML exports are what the analysis reads); receipts, PNGs and `probe.json` stay
local under `runs/`, ignored by this experiment's `.gitignore`.  Only
`RESULT.md`, `META.md` and the run index at the repo root are committed, per
`docs/ARCHIVE.md`.

# Reproduction

The commands below were run on the M4 measurement host, not on the DSH worker host (an M2
laptop). Paths are absolute so they can be replayed; the metal lock is mandatory.

## Host and environment

- Mac mini M4 (`Mac16,10`), 16 GB, macOS 27.0.1, Xcode 27.0
  (`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`).
- mflux 0.22.0 at `f0bf9cf0506a2ae15115af1c72e3dc0093e41597`, MLX 0.32.3, coremltools 9.0.
  The pinned target requirements are in
  `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/requirements.txt`.
  Python 3.13 is required for the coremltools native libraries; a 3.14 install imported but
  lacked `coremltools.libcoremlpython`.
- Weights: the HF cache under
  `/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit`.
  Its `snapshots/<rev>/` symlinks were missing, so the experiment symlinked a separate
  `/tmp/qwenimg-snapshot/<rev>` from `trees/<rev>.json` and `blobs/`; the stock image then
  matched the frozen reference exactly.

```python
# /tmp/make_snapshot.py: reconstruct a read-only snapshot without touching the cache
import json
from pathlib import Path
M = Path.home() / "Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit"
rev = "c78c0880dfa969d42a406e6abfadc2375bfa118d"
out = Path("/tmp/qwenimg-snapshot") / rev
for path, row in json.loads((M / "trees" / f"{rev}.json").read_text())["files"].items():
    blob = row.get("lfs_sha256") or row["blob_id"]
    dst = out / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to((M / "blobs" / blob).resolve())
```

Venv (the exact target requirements plus coremltools):

```bash
uv venv --python 3.13 /tmp/qwenane313
uv pip install --python /tmp/qwenane313/bin/python \
  -r targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/requirements.txt \
  coremltools==9.0
```

## Stock baseline and software timeline

```bash
cd ~/Agent4Kernel/EngineTailor
/tmp/qwenane313/bin/python -m orchestrate.lock_run \
  --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock \
  --lock /tmp/enginetailor-metal.lock -- \
  /tmp/qwenane313/bin/python experiments/qwen-image21-ane-gpu-20261105/measure.py \
  --arm stock \
  --snapshot /tmp/qwenimg-snapshot/c78c0880dfa969d42a406e6abfadc2375bfa118d \
  --output experiments/qwen-image21-ane-gpu-20261105/runs/stock-512-1 --trace ""

# same, with the Chrome trace enabled
... --output .../runs/stock-512-trace --trace .../runs/stock-512-trace/trace.json
```

## ANE arm

```bash
# cold: no shared cache (the first run failed at step 0 before the outer-compile bypass)
... --arm ane \
  --frontier experiments/qwen-image21-ane-gpu-20261105/frontier_ane.py \
  --output .../runs/ane-512-1 --trace .../runs/ane-512-1/trace.json

# warm: reuse the 32 compiled .mlpackage files from the cold install
ANE_SHARED_CACHE=$PWD/experiments/qwen-image21-ane-gpu-20261105/ane-cache-shared \
... --arm ane ... --output .../runs/ane-512-warm --trace .../runs/ane-512-warm/trace.json
```

`measure.py` disables the upstream whole-step `mx.compile` only after `frontier.create()`
(A007's own MLX segments stay compiled). Without that, the first `mx.async_eval` raises
`[async_eval] Not allowed inside a graph transformation`.

## xctrace (hardware axis)

```bash
# 1) attach during a traced stock run (the run's output directory)
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xctrace record --template "Metal System Trace" \
  --output .../runs/stock-512-trace/hw.trace --time-limit 10s \
  --attach <measure-pid> --no-prompt

# 2) per-shader window: task-local template with shaderprofiler=true and the current
#    AGXAccelerator registry id
python3 .agents/skills/metal-profile-report/scripts/bind_shader_timeline_template.py \
  /tmp/bound.tracetemplate
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xctrace record --template /tmp/bound.tracetemplate \
  --output .../runs/stock-512-trace/hw-shader.trace --time-limit 10s \
  --attach <measure-pid> --no-prompt

# 3) export the tables
xctrace export hw.trace --toc --output toc.xml
xctrace export hw.trace --xpath "//table[@schema=\"metal-gpu-intervals\"]" --output gpu.xml
xctrace export hw-shader.trace --xpath "//table[@schema=\"metal-shader-profiler-intervals\"]" \
  --output shader-profiled.xml
```

The XML `id`/`ref` cells must be resolved before ranking; the parse used in this experiment
is summarized in `evidence/SUMMARY.json` and the README. GPU sample duration is not wall
time; shader shares are only an attribution order.

## Compare images

```bash
/tmp/qwenane313/bin/python experiments/qwen-image21-ane-gpu-20261105/compare.py \
  runs/stock-512-1/rgb.npy runs/ane-512-warm/rgb.npy
```

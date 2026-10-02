# OMDepth / BridgeDepth adapter

[gate.py](gate.py) is a correctness and timing adapter for an **external
BridgeDepth stereo engine**. The external `bridgedepth` package owns the network,
checkpoint loader, speedup selection and disparity computation. This package
owns image preparation and comparison against the unoptimized external path.
There is no local model runtime or text-generation interface.

Required runtime inputs:

- `ENGINETAILOR_OMDEPTH_ROOT`: external checkout containing `bridgedepth/`.
- `ENGINETAILOR_OMDEPTH_CKPT`: checkpoint file; defaults to
  `$ENGINETAILOR_OMDEPTH_ROOT/checkpoints/modelv3.pth`.
- `ENGINETAILOR_OMDEPTH_DATA`: dataset directory with matching image names in `left/`
  and `right/`. Set it explicitly for a portable run: the historical fallback
  path in the gate is host-specific. The directory is required even though the
  environment variable has a default.
- CUDA-enabled PyTorch, NumPy, OpenCV, imageio, and the external engine's own
  dependencies. The gate fails when CUDA is unavailable.

Within an already acquired GPU-broker job, run:

```bash
python -m enginetailor.models.omdepth.gate
python -m enginetailor.models.omdepth.gate --negative-control
```

The implementation selects the first sorted matching stereo pair, converts it
to RGB, resizes its width to 1280 and sends `img1`/`img2` tensors to
`BridgeDepth.from_pretrained`. The model returns `disp_pred`; comparisons reshape
it to the resized image dimensions. The gate does **not** iterate a random20
board or consume ground-truth disparity/mask files.

The oracle uses `OMDEPTH_OPT=''`; the candidate uses the external default
speedups. The gate checks oracle repeatability, finite values, matching shape,
EPE ≤ 0.05 and D1 ≤ 1% against the oracle. It prints metrics, a median of three
candidate timings, and GATE PASS/FAIL; timing is not an acceptance threshold.
The negative control zeros the candidate stereo encoder and must be rejected.
The gate mutates external optimization flags and module state, so run it as its
own process rather than inside a persistent inference service.

This adapter does not pin or verify the external checkout commit or checkpoint
hash. Record those identities with run evidence. Its result covers the selected
pair and same-checkpoint agreement, not dataset accuracy or an independently
qualified deployable engine. This organization change does not alter that gate.

"""Step 13 (task jev-int8-ane-probe): is the fixed-overhead finding a zero-shortcut artifact?

Step 12 swept column count by ZERO-PADDING a real feed (truncating row 655 to N
active columns, rest zeros) and found per-column slope ~0 — per-predict cost is
~100% fixed overhead. CONFOUND: the trailing columns were ZEROS. If the ANE
short-circuits zero work (skips zero MACs), then the low-N feeds were cheaper
for a reason unrelated to real column count, and "fixed overhead dominates"
could be an artifact of feeding zeros. This step repeats the sweep with DENSE
feeds: for each N, fill ALL 1408 columns with real data (tile/cycle the N real
columns across the full width), so every column carries nonzero activations at
every N. If the slope is still ~0 with dense feeds, the fixed-overhead finding
is real; if dense feeds cost more at higher apparent width, Step 12 was a
zero-shortcut artifact. Receipt step13_dense_sweep.json. Both Metal locks.
Nothing under enginetailor/ touched.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
PAD = 1408
L = 0
SAMPLES = 9
SWEEP = [64, 256, 512, 1024, 1393]

def main():
    import numpy as np
    import mlx.core as mx
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                             OptimizationConfig,
                                             linear_quantize_weights)

    model = "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"
    z = np.load(str(Path(__file__).resolve().parent / "feeds_all.npz"))
    weights = mx.load(model + "/model.safetensors")
    receipt = Path(__file__).resolve().parent / "step13_dense_sweep.json"

    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            weights["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
            .astype(mx.float32)).astype(np.float16)
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    xspec = mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)

    @mb.program(input_specs=[xspec], opset_version=ct.target.iOS18)
    def prog(x):
        outs = {}
        for name in ("gate", "up"):
            n, k = shapes[name]
            outs[name] = mb.conv(x=x, weight=pack[name].reshape(n, k, 1, 1))
        g = outs["gate"]
        half = mb.cast(x=mb.const(val=0.5), dtype="fp16")
        one = mb.cast(x=mb.const(val=1.0), dtype="fp16")
        silu = mb.mul(x=mb.mul(x=half, y=g), y=mb.add(x=one, y=mb.tanh(x=mb.mul(x=g, y=half))))
        h = mb.mul(x=silu, y=outs["up"])
        n, k = shapes["down"]
        y = mb.conv(x=h, weight=pack["down"].reshape(n, k, 1, 1))
        return mb.identity(x=y, name="y")

    built = ct.convert(prog, convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.iOS18)
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    qmodel = linear_quantize_weights(built, config=cfg, joint_compression=False)
    import shutil
    p8 = Path("/tmp/jev-s13-int8.mlpackage"); p16 = Path("/tmp/jev-s13-fp16.mlpackage")
    for p in (p8, p16):
        if p.exists():
            shutil.rmtree(p)
    qmodel.save(str(p8)); built.save(str(p16))
    m8 = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
    m16 = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)

    full = z["feed_L0_i0"]  # (1,2048,1,1408); 1393 nonzero cols
    real = full[0, :, 0, :]  # (2048, 1408)
    # dense feeds: fill ALL PAD columns by cycling the first N real columns
    dense = {}
    for N in SWEEP:
        src = real[:, :N]  # (2048, N)
        reps = int(np.ceil(PAD / N))
        tiled = np.tile(src, (1, reps))[:, :PAD]  # (2048, PAD), all nonzero
        f = np.zeros_like(full)
        f[0, :, 0, :] = tiled
        dense[N] = f
        assert np.count_nonzero(np.abs(f[0, :, 0, :]).sum(axis=0)) == PAD

    for N in SWEEP:
        m8.predict({"x": dense[N]}); m16.predict({"x": dense[N]})

    samples = {(N, tag): [] for N in SWEEP for tag in ("int8", "fp16")}
    for rnd in range(SAMPLES):
        for N in SWEEP:
            for tag, m in (("int8", m8), ("fp16", m16)):
                t0 = time.perf_counter()
                m.predict({"x": dense[N]})
                samples[(N, tag)].append(1000 * (time.perf_counter() - t0))
        print("round %d done" % rnd, flush=True)

    out = {"layer": L, "samples_per_program": SAMPLES, "sweep": SWEEP,
           "note": "dense feeds: all 1408 cols nonzero at every N",
           "results": {}}
    for tag in ("int8", "fp16"):
        meds = [statistics.median(samples[(N, tag)]) for N in SWEEP]
        out["results"][tag] = {"medians_ms": {str(N): round(m, 3) for N, m in zip(SWEEP, meds)}}
        print(tag, {str(N): round(m, 3) for N, m in zip(SWEEP, meds)}, flush=True)
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

"""Step 12 (task jev-int8-ane-probe): decompose the predict cost (fixed overhead vs per-column).

Step 11 found the int8/fp16 predict time nearly column-INSENSITIVE across
1144->1393 cols (int8 ~12.0, fp16 ~17.3 ms at both) — i.e. dominated by a fixed
per-predict overhead, not the column loop. Two points cannot separate overhead
from slope. This step sweeps the nonzero column count on ONE program (layer 0)
by zero-padding the captured row-655 feed to N active columns for
N in {64, 256, 512, 768, 1024, 1144, 1280, 1393}, times int8+fp16 at each
(interleaved, 9 samples), and fits time = intercept + slope*N. The intercept is
the fixed overhead; the slope is the true per-column marginal cost. This
quantifies the Step-11 finding and reconciles it with the lane-probe's ~13 us/col
(which was measured across a much wider per-request sweep, amortizing overhead).
Receipt step12_column_sweep.json. Both Metal locks. Nothing under enginetailor/.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
PAD = 1408
L = 0
SAMPLES = 9
SWEEP = [64, 256, 512, 768, 1024, 1144, 1280, 1393]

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
    receipt = Path(__file__).resolve().parent / "step12_column_sweep.json"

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
    p8 = Path("/tmp/jev-s12-int8.mlpackage"); p16 = Path("/tmp/jev-s12-fp16.mlpackage")
    for p in (p8, p16):
        if p.exists():
            shutil.rmtree(p)
    qmodel.save(str(p8)); built.save(str(p16))
    m8 = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
    m16 = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)

    full = z["feed_L0_i0"]  # (1,2048,1,1408)
    # build a zero-padded feed for each N active columns
    feeds = {}
    for N in SWEEP:
        f = np.zeros_like(full)
        f[0, :, 0, :N] = full[0, :, 0, :N]
        feeds[N] = f

    # warmup
    for N in SWEEP:
        m8.predict({"x": feeds[N]}); m16.predict({"x": feeds[N]})

    samples = {(N, tag): [] for N in SWEEP for tag in ("int8", "fp16")}
    for rnd in range(SAMPLES):
        for N in SWEEP:
            for tag, m in (("int8", m8), ("fp16", m16)):
                t0 = time.perf_counter()
                m.predict({"x": feeds[N]})
                samples[(N, tag)].append(1000 * (time.perf_counter() - t0))
        print("round %d done" % rnd, flush=True)

    def fit(ns, ys):
        # least squares y = a + b*n
        n = len(ns); sx = sum(ns); sy = sum(ys)
        sxx = sum(x * x for x in ns); sxy = sum(x * y for x, y in zip(ns, ys))
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        a = (sy - b * sx) / n
        return a, b

    out = {"layer": L, "samples_per_program": SAMPLES, "sweep": SWEEP, "results": {}}
    for tag in ("int8", "fp16"):
        meds = [statistics.median(samples[(N, tag)]) for N in SWEEP]
        a, b = fit(SWEEP, meds)
        out["results"][tag] = {
            "medians_ms": {str(N): round(m, 3) for N, m in zip(SWEEP, meds)},
            "fit_intercept_ms": round(a, 3),
            "fit_slope_us_per_col": round(1000 * b, 3),
        }
        print(tag, "intercept_ms %.3f slope_us_per_col %.3f" % (a, 1000 * b), flush=True)
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

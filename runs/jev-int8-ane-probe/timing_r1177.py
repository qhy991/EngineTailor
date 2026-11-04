"""Step 11 (task jev-int8-ane-probe): does the int8 speedup hold at a smaller column count?

Steps 4/7b/9 measured the int8/fp16 timing only at 1393 nonzero columns (row 655,
T=2786). The wavefront band spans T=1600..2816, so the real per-row column count
varies (row 1177 -> 1144 cols). The lane-probe found unit cost is column-linear
(~13 us/col), so the ABSOLUTE times should scale down, but whether the int8/fp16
SPEEDUP RATIO holds at the small end of the band was never measured. This step
re-times int8+fp16 on row-1177 feeds (1144 cols) for layers 0, 12, 23 with
round-robin interleaving (9 samples/program) and compares the speedup to the
1393-col figure (~1.44x). Receipt step11_timing1177.json. Both Metal locks.
Nothing under enginetailor/ touched.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
LAYERS = (0, 12, 23)
SAMPLES = 9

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
    feeds = str(Path(__file__).resolve().parent / "feeds_all_r1177.npz")
    PAD = 1408
    z = np.load(feeds)
    weights = mx.load(model + "/model.safetensors")
    receipt = Path(__file__).resolve().parent / "step11_timing1177.json"

    def build(L):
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
        p8 = Path("/tmp/jev-s11-int8-L%d.mlpackage" % L)
        p16 = Path("/tmp/jev-s11-fp16-L%d.mlpackage" % L)
        for p in (p8, p16):
            if p.exists():
                shutil.rmtree(p)
        qmodel.save(str(p8)); built.save(str(p16))
        m8 = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m16 = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)
        return m8, m16

    models = {}
    feeds_d = {}
    ncols = {}
    for L in LAYERS:
        models[L] = build(L)
        f = z["feed_L%d_i0" % L]
        feeds_d[L] = f
        colmag = np.abs(f[0, :, 0, :]).sum(axis=0)
        ncols[L] = int((colmag > 0).sum())
        print("built L%d ncols=%d" % (L, ncols[L]), flush=True)

    for L in LAYERS:
        m8, m16 = models[L]
        m8.predict({"x": feeds_d[L]}); m16.predict({"x": feeds_d[L]})

    samples = {(L, tag): [] for L in LAYERS for tag in ("int8", "fp16")}
    for rnd in range(SAMPLES):
        for L in LAYERS:
            m8, m16 = models[L]
            for tag, m in (("int8", m8), ("fp16", m16)):
                t0 = time.perf_counter()
                m.predict({"x": feeds_d[L]})
                samples[(L, tag)].append(1000 * (time.perf_counter() - t0))
        print("round %d done" % rnd, flush=True)

    out = {"layers": list(LAYERS), "samples_per_program": SAMPLES,
           "interleaved": True, "row": 1177, "ncols": {str(L): ncols[L] for L in LAYERS},
           "results": {}}
    for L in LAYERS:
        i8 = samples[(L, "int8")]; f16 = samples[(L, "fp16")]
        i8m = statistics.median(i8); f16m = statistics.median(f16)
        out["results"][str(L)] = {
            "int8_median_ms": round(i8m, 2), "int8_all_ms": [round(x, 2) for x in i8],
            "fp16_median_ms": round(f16m, 2), "fp16_all_ms": [round(x, 2) for x in f16],
            "int8_us_per_col": round(1000 * i8m / ncols[L], 2),
            "fp16_us_per_col": round(1000 * f16m / ncols[L], 2),
            "speedup": round(f16m / i8m, 3)}
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

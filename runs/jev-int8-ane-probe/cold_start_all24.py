"""Step 15 (task jev-int8-ane-probe): aggregate cold-start cost across all 24 programs.

Step 14 measured the cold-start transient of ONE program (layer 0): int8 warms
~3x cheaper than fp16 (first-predict penalty +3.6 vs +10.4 ms; load 0.24 vs
0.35 s). But the wavefront touches 24 programs per request, so the operationally
relevant number for cold-start serving is the AGGREGATE: total time to load all
24 programs + run each one's first (cold) predict, int8 set vs fp16 set. This
step builds all 24 int8 and all 24 fp16 programs, then for each precision
measures: sum of model-load times, sum of first-predict (cold) times, and the
steady-state per-predict median after warmup. If int8's per-program cold
advantage compounds over 24 programs, the cold-start win is materially larger
than the steady-state +1.44x compute factor. Receipt step15_cold_all24.json.
Both Metal locks. Nothing under enginetailor/ touched.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
PAD = 1408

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
    receipt = Path(__file__).resolve().parent / "step15_cold_all24.json"

    def build(L, precision):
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
        if precision == "int8":
            cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel"))
            built = linear_quantize_weights(built, config=cfg, joint_compression=False)
        import shutil
        p = Path("/tmp/jev-s15-%s-L%d.mlpackage" % (precision, L))
        if p.exists():
            shutil.rmtree(p)
        built.save(str(p))
        return p

    out = {"layers": 24, "results": {}}
    for precision in ("int8", "fp16"):
        total_load_s = 0.0
        first_predicts = []
        steady = []
        for L in range(24):
            path = build(L, precision)
            feed = z["feed_L%d_i0" % L]
            t0 = time.perf_counter()
            m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            total_load_s += time.perf_counter() - t0
            # cold first predict
            t0 = time.perf_counter(); m.predict({"x": feed}); first = 1000 * (time.perf_counter() - t0)
            first_predicts.append(first)
            # warm up to steady, take median of next 5
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); m.predict({"x": feed}); ts.append(1000 * (time.perf_counter() - t0))
            steady.append(statistics.median(ts))
            del m
            import shutil; shutil.rmtree(path)
        out["results"][precision] = {
            "total_model_load_s": round(total_load_s, 2),
            "sum_first_predict_ms": round(sum(first_predicts), 1),
            "median_first_predict_ms": round(statistics.median(first_predicts), 2),
            "sum_steady_ms": round(sum(steady), 1),
            "median_steady_ms": round(statistics.median(steady), 2),
        }
        print(precision, json.dumps(out["results"][precision]), flush=True)

    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

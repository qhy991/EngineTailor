"""Step 14 (task jev-int8-ane-probe): the cold-start transient of a single predict.

Steps 4/7b/9 timed the predict with 2 warmups then a median of samples — hiding
any cold-start cost in the first predicts. If the first predict(s) after program
load carry a large one-time cost (ANE pipeline warm, weight pinning, first-launch
compilation), then (a) the steady-state per-predict cost is lower than the
reported ~12 ms, and (b) the wavefront's per-request cost depends on how many
distinct programs it touches cold. This step loads the layer-0 int8+fp16 programs
FRESH (no warmup), then times the first 20 consecutive predicts each, reporting
the per-predict curve. If predict #1 is much slower than #5+, there is a cold
transient the median hid; if flat from #1, the ~12 ms is already steady-state.
Receipt step14_cold_start.json. Both Metal locks. Nothing under enginetailor/.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
L = 0
N_PREDICTS = 20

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
    receipt = Path(__file__).resolve().parent / "step14_cold_start.json"

    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            weights["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
            .astype(mx.float32)).astype(np.float16)
    shapes = {n: pack[n].shape for n in ("gate", "up", "down")}
    xspec = mb.TensorSpec(shape=(1, HIDDEN, 1, 1408), dtype=types.fp16)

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
    p8 = Path("/tmp/jev-s14-int8.mlpackage"); p16 = Path("/tmp/jev-s14-fp16.mlpackage")
    for p in (p8, p16):
        if p.exists():
            shutil.rmtree(p)
    qmodel.save(str(p8)); built.save(str(p16))

    feed = z["feed_L0_i0"]
    out = {"layer": L, "n_predicts": N_PREDICTS, "results": {}}
    for tag, path in (("int8", p8), ("fp16", p16)):
        # load model fresh, time the model-load separately, then time predicts cold
        t0 = time.perf_counter()
        m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        load_s = time.perf_counter() - t0
        ts = []
        for _ in range(N_PREDICTS):
            t0 = time.perf_counter()
            m.predict({"x": feed})
            ts.append(1000 * (time.perf_counter() - t0))
        out["results"][tag] = {
            "model_load_s": round(load_s, 2),
            "first_predict_ms": round(ts[0], 2),
            "predict_curve_ms": [round(t, 2) for t in ts],
            "steady_median_ms_last10": round(sorted(ts[10:])[len(ts[10:]) // 2], 2),
        }
        print(tag, "load_s %.2f first %.2f steady(last10) %.2f" % (
            load_s, ts[0], out["results"][tag]["steady_median_ms_last10"]), flush=True)
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

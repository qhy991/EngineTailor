"""Step 16 (task jev-int8-ane-probe): runtime proof the int8 program uses the ANE.

Step 2's "places on the ANE" is an MLComputePlan hint, explicitly recorded as
"not a runtime proof". The timing (Steps 4/7b) is consistent with ANE but does
not prove it — a fast CPU path could produce similar numbers. The decisive test
is a COMPUTE-UNITS CONTROL: run the SAME int8 program under CPU_AND_NE vs
CPU_ONLY. If the ANE is doing the work, CPU_ONLY (which forbids the Neural
Engine) must be much slower; if CPU_ONLY ~= CPU_AND_NE, the program never used
the ANE and the int8 speedup is a CPU effect. Times layer 0 int8 + fp16 under
both compute-units settings, interleaved, 9 samples. Receipt
step16_runtime_placement.json. Both Metal locks. Nothing under enginetailor/.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
PAD = 1408
L = 0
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
    z = np.load(str(Path(__file__).resolve().parent / "feeds_all.npz"))
    weights = mx.load(model + "/model.safetensors")
    receipt = Path(__file__).resolve().parent / "step16_runtime_placement.json"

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
    p8 = Path("/tmp/jev-s16-int8.mlpackage"); p16 = Path("/tmp/jev-s16-fp16.mlpackage")
    for p in (p8, p16):
        if p.exists():
            shutil.rmtree(p)
    qmodel.save(str(p8)); built.save(str(p16))

    feed = z["feed_L0_i0"]
    # load each program under each compute-units setting
    models = {}
    for tag, path in (("int8", p8), ("fp16", p16)):
        for cu_name, cu in (("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
                            ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY)):
            models[(tag, cu_name)] = ct.models.MLModel(str(path), compute_units=cu)

    # warmup
    for k, m in models.items():
        m.predict({"x": feed})

    samples = {k: [] for k in models}
    keys = [("int8", "CPU_AND_NE"), ("int8", "CPU_ONLY"),
            ("fp16", "CPU_AND_NE"), ("fp16", "CPU_ONLY")]
    for rnd in range(SAMPLES):
        for k in keys:
            t0 = time.perf_counter()
            models[k].predict({"x": feed})
            samples[k].append(1000 * (time.perf_counter() - t0))
        print("round %d done" % rnd, flush=True)

    out = {"layer": L, "samples": SAMPLES, "results": {}}
    for k in keys:
        med = statistics.median(samples[k])
        out["results"]["%s@%s" % k] = {"median_ms": round(med, 2),
                                       "all_ms": [round(x, 2) for x in samples[k]]}
        print("%s@%s median %.2f" % (k[0], k[1], med), flush=True)
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

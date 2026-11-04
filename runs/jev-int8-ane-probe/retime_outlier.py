"""Step 8 (task jev-int8-ane-probe): settle the L22 int8 timing outlier.

Step 7b recorded L22 int8 median 16.18 ms (all 5 samples 14.6-17.5 elevated)
vs L21/L23 ~12 ms, with the L22 fp16 pair normal (18.08). Step 7b called it
"likely a transient" WITHOUT evidence. This step measures it: re-time
int8+fp16 for L21/L22/L23 with ROUND-ROBIN interleaving so any slow phase
(thermal / ANE contention / compile) hits all three layers equally. If L22
stays elevated while interleaved, it is a real per-layer property; if it
drops to ~12 ms like its peers, Step 7b's "transient" read is confirmed.

Rebuilds the int8+fp16 programs with the exact Step-2/7 recipe (ane.py fp16
MIL body + per-channel int8 linear_quantize_weights, no prescale), reuses the
captured feeds from feeds_all.npz, 9 samples per program interleaved
L21,L22,L23 per round. Runs under both Metal locks. Appends to
step8_retime.json. Nothing under enginetailor/ touched.
"""
import json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
LAYERS = (21, 22, 23)
SAMPLES = 9
EXPECTED = 37_802_092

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
    feeds = str(Path(__file__).resolve().parent / "feeds_all.npz")
    PAD = 1408
    z = np.load(feeds)
    weights = mx.load(model + "/model.safetensors")
    receipt = Path(__file__).resolve().parent / "step8_retime.json"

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
        p8 = Path("/tmp/jev-retime-int8-L%d.mlpackage" % L)
        p16 = Path("/tmp/jev-retime-fp16-L%d.mlpackage" % L)
        import shutil
        for p in (p8, p16):
            if p.exists():
                shutil.rmtree(p)
        qmodel.save(str(p8))
        built.save(str(p16))
        m8 = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m16 = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)
        return m8, m16

    models = {}
    feeds_d = {}
    for L in LAYERS:
        models[L] = build(L)
        feeds_d[L] = z["feed_L%d_i0" % L]
        print("built L%d" % L, flush=True)

    # warmup each program once
    for L in LAYERS:
        m8, m16 = models[L]
        m8.predict({"x": feeds_d[L]}); m16.predict({"x": feeds_d[L]})

    # round-robin interleaved timing: SAMPLES rounds, each round times all 6 programs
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
           "interleaved": True, "results": {}}
    for L in LAYERS:
        i8 = samples[(L, "int8")]
        f16 = samples[(L, "fp16")]
        out["results"][str(L)] = {
            "int8_median_ms": round(statistics.median(i8), 2),
            "int8_all_ms": [round(x, 2) for x in i8],
            "fp16_median_ms": round(statistics.median(f16), 2),
            "fp16_all_ms": [round(x, 2) for x in f16],
            "speedup": round(statistics.median(f16) / statistics.median(i8), 3),
        }
    receipt.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

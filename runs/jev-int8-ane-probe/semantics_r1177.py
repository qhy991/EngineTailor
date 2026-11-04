"""Step 10 (task jev-int8-ane-probe): cross-row semantics generalization.

Steps 3/7b measured int8-vs-fp16 semantics on ONE row (655): per-layer rel-RMSE
~2e-2 (median 1.95e-2). Each feed is a large sample (1393 cols x 2048 dims), so
the within-row RMSE is well-constrained — but the GENERALIZATION across inputs
(different rows -> different activations) was never measured. This step captures
row 1177 (T=2288, the most distinct long wavefront row) and re-runs the int8-vs-
fp16 semantics across all 24 layers on it. If the rel-RMSE stays ~2e-2 the error
bound generalizes; if it blows up on a different row the single-row claim was
overfit. Compares per-layer int8 output vs the captured fp16 reference output.
Receipt step10_semantics1177.jsonl. Both Metal locks. Nothing under enginetailor/.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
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
    feeds = str(Path(__file__).resolve().parent / "feeds_all_r1177.npz")
    PAD = 1408
    z = np.load(feeds)
    weights = mx.load(model + "/model.safetensors")
    receipt = Path(__file__).resolve().parent / "step10_semantics1177.jsonl"

    def rel_rmse(a, b):
        d = a.astype(np.float64) - b.astype(np.float64)
        return float(np.sqrt((d * d).mean()) / (np.sqrt((b.astype(np.float64) ** 2).mean()) + 1e-30))

    with receipt.open("w") as fh:
        for L in range(24):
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
            p8 = Path("/tmp/jev-s10-int8-L%d.mlpackage" % L)
            p16 = Path("/tmp/jev-s10-fp16-L%d.mlpackage" % L)
            for p in (p8, p16):
                if p.exists():
                    shutil.rmtree(p)
            qmodel.save(str(p8)); built.save(str(p16))
            m8 = ct.models.MLModel(str(p8), compute_units=ct.ComputeUnit.CPU_AND_NE)
            m16 = ct.models.MLModel(str(p16), compute_units=ct.ComputeUnit.CPU_AND_NE)

            feed = z["feed_L%d_i0" % L]
            ref = z["out_L%d_i0" % L]
            y8 = np.asarray(m8.predict({"x": feed})["y"])
            y16 = np.asarray(m16.predict({"x": feed})["y"])
            row = {"layer": L, "row": 1177,
                   "fp16_control_max_abs": float(np.abs(y16 - ref).max()),
                   "fp16_control_rel_rmse": rel_rmse(y16, ref),
                   "int8_max_abs": float(np.abs(y8 - ref).max()),
                   "int8_rel_rmse": rel_rmse(y8, ref),
                   "ref_abs_max": float(np.abs(ref).max())}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(json.dumps(row), flush=True)
            del m8, m16, qmodel, built
            for p in (p8, p16):
                shutil.rmtree(p)

if __name__ == "__main__":
    main()

"""Step 7 (task jev-int8-ane-probe): int8 build + semantics + timing for ALL 24 layers.

For each layer L=0..23, builds the int8 MLP program with the exact Step-2 recipe
(ane.py fp16 MIL body + linear_quantize_weights per-channel int8, no prescale),
also builds the fp16 reference program, then on the captured feed_L{L}_i0:
  semantics: int8 vs captured fp16 out (max-abs, rel-RMSE), fp16-rebuild control
  timing:   median of 5 predicts for int8 and fp16 (2 warmups), disk sizes.
Per-layer receipts stream to step7_layers.jsonl (appended per layer).

Nothing under enginetailor/ is touched; runs under both Metal locks.
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HIDDEN = 2048
EXPECTED = 37_802_092
GUARD = 0.02

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--feeds", required=True)
    ap.add_argument("--pad", type=int, default=1408)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    import numpy as np
    import mlx.core as mx
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                             OptimizationConfig,
                                             linear_quantize_weights)

    PAD = args.pad
    z = np.load(args.feeds)
    weights = mx.load(args.model + "/model.safetensors")
    receipt_path = Path(args.receipt)

    def dir_bytes(p):
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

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

        int8_path = Path("/tmp/jev-int8-all-L%d.mlpackage" % L)
        fp16_path = Path("/tmp/jev-int8-all-fp16-L%d.mlpackage" % L)
        for p in (int8_path, fp16_path):
            if p.exists():
                import shutil
                shutil.rmtree(p)
        qmodel.save(str(int8_path))
        built.save(str(fp16_path))

        int8_bytes = dir_bytes(int8_path)
        fp16_bytes = dir_bytes(fp16_path)
        guard_ok = abs(int8_bytes - EXPECTED) / EXPECTED <= GUARD

        feed = z["feed_L%d_i0" % L]
        ref = z["out_L%d_i0" % L]

        m8 = ct.models.MLModel(str(int8_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m16 = ct.models.MLModel(str(fp16_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

        y8 = np.asarray(m8.predict({"x": feed})["y"])
        y16 = np.asarray(m16.predict({"x": feed})["y"])

        def rel_rmse(a, b):
            d = a.astype(np.float64) - b.astype(np.float64)
            return float(np.sqrt((d * d).mean()) / (np.sqrt((b.astype(np.float64) ** 2).mean()) + 1e-30))

        sem = {
            "fp16_control_max_abs": float(np.abs(y16 - ref).max()),
            "fp16_control_rel_rmse": rel_rmse(y16, ref),
            "int8_max_abs": float(np.abs(y8 - ref).max()),
            "int8_rel_rmse": rel_rmse(y8, ref),
            "ref_abs_max": float(np.abs(ref).max()),
        }

        timing = {}
        for tag, m in (("int8", m8), ("fp16", m16)):
            for _ in range(2):
                m.predict({"x": feed})
            ts = []
            for _ in range(args.samples):
                t0 = time.perf_counter()
                m.predict({"x": feed})
                ts.append(time.perf_counter() - t0)
            timing[tag] = {"median_ms": round(1000 * statistics.median(ts), 2),
                           "all_ms": [round(1000 * t, 2) for t in ts]}

        row = {"layer": L,
               "int8_bytes": int8_bytes, "fp16_bytes": fp16_bytes,
               "guard_ok": guard_ok,
               "semantics": sem, "timing": timing,
               "speedup": round(timing["fp16"]["median_ms"] / timing["int8"]["median_ms"], 3)}
        with receipt_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row))
        del m8, m16, qmodel, built
        for p in (int8_path, fp16_path):
            import shutil
            shutil.rmtree(p)

if __name__ == "__main__":
    main()

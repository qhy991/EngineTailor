"""Step 2 (task jev-int8-ane-probe): build one int8 MLP program for layer 0.

fp16 program body copied from enginetailor/models/jev/ane.py _compile_program,
then quantized with coremltools linear_quantize_weights
(global_config OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
granularity="per_channel")) -- the same pipeline probe-6/7 used on MiniCPM5
(size guard 37,802,092 bytes +-2%).

Input activation scale: coremltools computes quant/dequant scales for weight
ops internally from the weights (per-channel); no fake-quant calibration
override is passed, so no host-side activation prescale (probe-7's x2^8 host
scaling is NOT applied -- raw captured feeds feed the program directly).

Verifies MLComputePlan device placement (ANE vs GPU/CPU fallback) for both the
int8 and (for reference) the fp16 program.

Output: runs/jev-int8-ane-probe/step2.json + the int8 mlpackage.
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--feeds", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--pad", type=int, default=1408)
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    import numpy as np
    import mlx.core as mx
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                             OptimizationConfig,
                                             linear_quantize_weights)

    HIDDEN = 2048
    L = args.layer
    PAD = args.pad

    # ---- fp16 weights (exactly as ane.py) ----
    w = mx.load(args.model + "/model.safetensors")
    pack = {}
    for name in ("gate", "up", "down"):
        pack[name] = np.asarray(
            w["model.language_model.layers.%d.mlp.%s_proj.weight" % (L, name)]
            .astype(mx.float32)).astype(np.float16)
    del w

    # ---- capture-path sanity check: feed magnitudes ----
    z = np.load(args.feeds)
    feed_keys = [k for k in z.files if k.startswith("feed_L")]
    x_absmax = max(float(np.abs(z[k]).max()) for k in feed_keys)

    # ---- build the fp16 program body (verbatim ane.py _compile_program) ----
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

    t0 = time.perf_counter()
    built = ct.convert(prog, convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT16,
                       compute_units=ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.iOS18)
    t_build_fp16_s = time.perf_counter() - t0

    # ---- per-output-channel int8 quantization (probe-6/7 recipe) ----
    cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    t0 = time.perf_counter()
    qmodel = linear_quantize_weights(built, config=cfg, joint_compression=False)
    t_quant_s = time.perf_counter() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        import shutil
        shutil.rmtree(out)
    qmodel.save(str(out))

    fp16_path = Path("/tmp/jev-int8-probe-fp16-L%d.mlpackage" % L)
    built.save(str(fp16_path))

    def dir_bytes(p):
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

    int8_bytes = dir_bytes(out)
    fp16_bytes = dir_bytes(fp16_path)
    expected = 37_802_092
    guard = abs(int8_bytes - expected) / expected
    guard_ok = guard <= 0.02
    print("int8_bytes=%d fp16_bytes=%d expected=%d guard_ok=%s"
          % (int8_bytes, fp16_bytes, expected, guard_ok))
    assert guard_ok, "int8 size guard failed: %d vs %d" % (int8_bytes, expected)

    # ---- MLComputePlan device placement (coremltools 9.0: MLComputePlan.load_from_path;
    #      requires a COMPILED model -- MLModel(...).get_compiled_model_path()) ----
    from coremltools.models.compute_plan import MLComputePlan
    plan_info = {}
    for tag, path in (("int8", out), ("fp16", fp16_path)):
        m = None
        try:
            m = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            compiled = m.get_compiled_model_path()
            plan = MLComputePlan.load_from_path(
                path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
            usages = {}
            prog = plan.model_structure.program
            fns = prog.functions if hasattr(prog, "functions") else None
            if isinstance(fns, dict):
                fn_list = list(fns.values())
            elif fns:
                fn_list = list(fns)
            else:
                fn_list = [prog[fn] for fn in prog] if not isinstance(prog, dict) else list(prog.values())
            for fn in fn_list:
                blocks = getattr(fn, "block_specializations", None) or ([fn.block] if hasattr(fn, "block") else [])
                for blk in blocks:
                    for op in (getattr(blk, "operations", None) or []):
                        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                        if u is None:
                            devs = []
                            pref = "none"
                        else:
                            devs = [type(d).__name__ for d in u.supported_compute_devices]
                            pref = type(u.preferred_compute_device).__name__
                        usages[op.operator_name] = {"preferred": pref, "supported": devs}
            flat = [d for v in usages.values() for d in (v["supported"] + [v["preferred"]])]
            prefs = [v["preferred"] for v in usages.values() if v["preferred"] != "none"]
            plan_info[tag] = {
                "compiled_path": compiled,
                "ops": usages,
                "preferred_all_ane": bool(prefs) and all("Neural" in p for p in prefs),
                "preferred_any_gpu": any("GPU" in p or "Gpu" in p for p in prefs),
                "preferred_any_cpu": any("CPU" in p for p in prefs),
                "supported_any_gpu": any("GPU" in d or "Gpu" in d for d in flat),
            }
        except Exception as e:  # record what happens -- a fallback IS a finding
            plan_info[tag] = {"error": repr(e)[:400]}
        finally:
            if m is not None:
                try:
                    del m
                except Exception:
                    pass

    receipt = {
        "layer": L, "pad": PAD,
        "build_recipe": "ane.py fp16 body + linear_quantize_weights(global per-channel int8, linear_symmetric), no host prescale",
        "feed_absmax_captured": x_absmax,
        "input_activation_scale_documentation": "none needed -- coremltools computes per-channel weight scales from the weights; program consumes raw fp16 feeds (no 2^8 host prescale)",
        "t_build_fp16_s": round(t_build_fp16_s, 1),
        "t_quantize_s": round(t_quant_s, 1),
        "int8_mlpackage": str(out),
        "int8_bytes": int8_bytes,
        "int8_size_guard_expected_bytes": expected,
        "fp16_mlpackage_tmp": str(fp16_path),
        "fp16_bytes": fp16_bytes,
        "compute_plan": plan_info,
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()

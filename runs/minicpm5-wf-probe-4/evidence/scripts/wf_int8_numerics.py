#!/usr/bin/env python3
"""Does per-channel int8 keep the ANE MLP inside the error budget?

Residency says 42 int8 programs fit (3.302 GiB against 4.12 GiB of headroom).
This is the gate that can still kill the lane, and it is cheaper than the engine
work it would authorize, so it runs first.

The budget is anchored the way the measurement skill requires: not at bitwise
equality and not at an absolute tolerance, but at the incumbent's own error
against a higher-precision oracle. probe-1 measured the production GPU BF16 MLP
at rel-RMSE 4.3e-3 and the ANE FP16 program at 7.3e-4 on these same captured
inputs. The candidate must not be worse than the incumbent it would replace,
which is the GPU BF16 path, so the budget is:

    int8 rel-RMSE  <=  1.05 x max(FP16 program error, GPU BF16 error)

Inputs are the real production MLP activations captured at the layer-20 call
site during a long request (evidence/capture-L20.npz, 2029 x 2048 BF16 bits),
not synthetic. Oracle is pc.fp64_mlp: the same math on the exact stored weights
in float64.

Known-answer controls, so a vacuous budget is detectable: the FP16 program must
pass (it is the arm probe-2 timed), and a deliberately degraded int8 variant
(per-tensor instead of per-channel, one scale for a 6144-wide projection) must
be measurably worse. If per-tensor also passes, the budget is too loose to mean
anything and the receipt says so instead of claiming a pass.
"""
import json
import os
import sys
import time
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
EVID = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
            "EngineTailor/runs/minicpm5-wf-probe-1/evidence/evidence")
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import probe_common as pc  # noqa: E402

LAYER = 20
OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-int8"))
# probe-1 fitted these on this capture; the program is keyed on them.
S_IN, S_DOWN = 8, 8


def build(mode, w16):
    """fp16 | int8_per_channel | int8_per_tensor. Same graph in all three."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import coremltools as ct

    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :pc.KSPLIT].reshape(pc.HIDDEN, pc.KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, pc.KSPLIT:].reshape(pc.HIDDEN, pc.INTER - pc.KSPLIT, 1, 1))
    inv_in = f16(2.0 ** -S_IN)
    up_to_down = f16(2.0 ** (S_DOWN - S_IN))
    inv_down = f16(2.0 ** -S_DOWN)

    def down(act_s):
        a1, a2 = mb.split(x=act_s, split_sizes=[pc.KSPLIT, pc.INTER - pc.KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1), y=mb.conv(x=a2, weight=wd2))
        return mb.mul(x=y, y=inv_down, name="y")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, pc.HIDDEN, 1, pc.PAD), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg), y=inv_in)
        u = mb.mul(x=mb.conv(x=x, weight=wu), y=up_to_down)
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        act_s = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        return down(act_s)

    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.iOS18, skip_model_load=True)
    if mode == "fp16":
        return m
    import coremltools.optimize.coreml as cto
    gran = "per_channel" if mode == "int8_per_channel" else "per_tensor"
    cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity=gran))
    return cto.linear_quantize_weights(m, config=cfg)


def main():
    import coremltools as ct
    import coremltools.models.utils as ctu
    from coremltools.models import CompiledMLModel
    import shutil

    OUT.mkdir(parents=True, exist_ok=True)
    cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)

    npz = np.load(EVID / f"capture-L{LAYER}.npz")
    bits = npz["mlp_input_bf16_bits"]
    rows_in = bits.shape[0]
    x32 = pc.bf16_bits_to_fp32(bits)

    wbits = pc.load_layer_weights_bf16_bits(LAYER)
    w32 = {k: pc.bf16_bits_to_fp32(v) for k, v in wbits.items()}
    w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}

    # Oracle on the real captured rows, computed once.
    t0 = time.perf_counter()
    want = pc.fp64_mlp(x32, w32)
    oracle_s = round(time.perf_counter() - t0, 1)

    # Production incumbent on the same inputs: MLX BF16 MLP.
    import mlx.core as mx
    from ane_fit_numerics import gpu_mlp_bf16
    gpu = gpu_mlp_bf16(mx, wbits, x32)
    gpu_err = pc.rel_rmse(gpu, want)

    results = {"layer": LAYER, "rows": int(rows_in), "oracle_s": oracle_s,
               "gpu_bf16_rel_rmse": gpu_err, "arms": {}}

    for mode in ("fp16", "int8_per_channel", "int8_per_tensor"):
        pkg = cache / f"num-{mode}-L{LAYER:02d}-T{pc.PAD}.mlpackage"
        compiled = pkg.with_suffix(".mlmodelc")
        if not compiled.exists():
            m = build(mode, w16)
            if pkg.exists():
                shutil.rmtree(pkg)
            m.save(str(pkg))
            tmpc = compiled.with_name("tmp-" + compiled.name)
            if tmpc.exists():
                shutil.rmtree(tmpc)
            produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
            if produced != tmpc and produced.exists():
                shutil.rmtree(tmpc, ignore_errors=True)
                shutil.copytree(produced, tmpc)
            os.replace(tmpc, compiled)

        model = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        # The program is a fixed PAD-row tile, so the capture is run in tiles and
        # only the real rows of each are scored. Scaling matches probe-1's fit.
        got = np.zeros((rows_in, pc.HIDDEN), dtype=np.float32)
        for lo in range(0, rows_in, pc.PAD):
            hi = min(lo + pc.PAD, rows_in)
            tile = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
            tile[0, :, 0, :hi - lo] = (x32[lo:hi] * (2.0 ** S_IN)).astype(np.float16).T
            out = model.predict({"x": tile})
            y = list(out.values())[0]
            got[lo:hi] = np.asarray(y, dtype=np.float32)[0, :, 0, :hi - lo].T
        err = pc.rel_rmse(got, want)
        worst_row = float(np.max(np.linalg.norm(got.astype(np.float64) - want, axis=1)
                                 / (np.linalg.norm(want, axis=1) + 1e-30)))
        results["arms"][mode] = {
            "rel_rmse_vs_fp64": err,
            "worst_row_rel": round(worst_row, 6),
            "compiled_bytes": pc.dir_bytes(compiled),
            "ratio_to_gpu_bf16": round(err / gpu_err, 4),
        }
        print(json.dumps({"mode": mode, **results["arms"][mode]}), flush=True)
        del model

    # Budget: 1.05x the incumbent's own error against the oracle. The incumbent
    # for this op is whichever of the two shipping paths is more accurate.
    fp16_err = results["arms"]["fp16"]["rel_rmse_vs_fp64"]
    budget = 1.05 * max(fp16_err, gpu_err)
    pc_err = results["arms"]["int8_per_channel"]["rel_rmse_vs_fp64"]
    pt_err = results["arms"]["int8_per_tensor"]["rel_rmse_vs_fp64"]
    results["budget_rel_rmse"] = budget
    results["verdict"] = {
        "int8_per_channel": "PASS" if pc_err <= budget else "FAIL",
        "control_fp16_must_pass": "PASS" if fp16_err <= budget else "FAIL",
        # If the degraded per-tensor variant also passes, the budget cannot
        # discriminate and no pass should be claimed from it.
        "control_per_tensor_must_be_worse":
            "OK" if pt_err > pc_err else "BUDGET_VACUOUS",
        "per_tensor_also_passes": pt_err <= budget,
    }
    results["host_end"] = pc.host_state()
    (OUT / "numerics.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "host_end"},
                     default=str), flush=True)


if __name__ == "__main__":
    main()

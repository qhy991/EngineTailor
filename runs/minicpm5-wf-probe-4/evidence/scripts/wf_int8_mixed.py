#!/usr/bin/env python3
"""Which projection does int8 break, and is a mixed scheme inside the budget?

Uniform per-channel int8 missed the budget by 3.86x (1.73e-2 against 4.49e-3).
Before calling the lever dead, locate the error. The three projections are not
alike: gate and up feed a SiLU gate where an error is multiplied by the other
branch, while down is a plain 6144->2048 contraction. If one projection carries
the error, quantizing only the other two is a real design with a real residency
saving, and the saving is computable from the measured model
(wired ~= 0.994 * weight_MB + 44.7 MB per program).

Four arms, all per-channel symmetric int8, all scored against the same frozen
FP64 oracle on the same real captured layer-20 inputs:

  down_only   quantize down_proj alone      (2/3 of weights stay FP16)
  gateup_only quantize gate and up          (1/3 stays FP16)
  all         uniform, the measured FAIL    (reproduces 1.73e-2 as a control)
  none        FP16, the measured PASS        (control)

op_type_configs keys the quantizer per op, and in this graph every conv is one
of the four weight tensors, so selecting by op name is how a projection is
isolated. Residency for each surviving arm is projected from the measured model,
not measured again -- stated as a projection.
"""
import json
import os
import sys
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
EVID = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
            "EngineTailor/runs/minicpm5-wf-probe-1/evidence/evidence")
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import probe_common as pc  # noqa: E402

LAYER = 20
S_IN = S_DOWN = 8
OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-int8"))
ARMS = ("none", "down_only", "gateup_only", "all")


def build(arm, w16):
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

    # Named convs, so a quantizer config can select one projection at a time.
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, pc.HIDDEN, 1, pc.PAD), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg, name="conv_gate"), y=inv_in)
        u = mb.mul(x=mb.conv(x=x, weight=wu, name="conv_up"), y=up_to_down)
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        act_s = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        a1, a2 = mb.split(x=act_s, split_sizes=[pc.KSPLIT, pc.INTER - pc.KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1, name="conv_down1"),
                   y=mb.conv(x=a2, weight=wd2, name="conv_down2"))
        return mb.mul(x=y, y=inv_down, name="y")

    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.iOS18, skip_model_load=True)
    if arm == "none":
        return m

    import coremltools.optimize.coreml as cto
    q = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8",
                                    granularity="per_channel")
    if arm == "all":
        return cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=q))

    # MIL fuses conv_gate with the inv_in mul that follows it and renames the
    # result, so the name I gave the op does not survive conversion -- the first
    # run of this probe matched only conv_up and quantized 1 projection while
    # reporting 2. Select by weight shape instead, read off the converted
    # program: gate and up are (INTER, HIDDEN, 1, 1), down is (HIDDEN, K, 1, 1).
    want_gateup = arm == "gateup_only"
    names = []
    for op in m._mil_program.functions["main"].operations:
        if op.op_type != "conv":
            continue
        shp = tuple(op.inputs["weight"].shape)
        is_gateup = shp[0] == pc.INTER
        if is_gateup == want_gateup:
            names.append(op.name)
    expect = 2
    if len(names) != expect:
        raise SystemExit(f"{arm}: selected {len(names)} convs {names}, expected {expect}")
    cfg = cto.OptimizationConfig(op_name_configs={n: q for n in names})
    out = cto.linear_quantize_weights(m, config=cfg)
    return out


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
    want = pc.fp64_mlp(x32, w32)

    # Incumbent and budget, identical to the uniform-int8 gate so verdicts compare.
    import mlx.core as mx
    from ane_fit_numerics import gpu_mlp_bf16
    gpu_err = pc.rel_rmse(gpu_mlp_bf16(mx, wbits, x32), want)

    # Weight-size model measured on distinct programs at two precisions.
    A, B = 0.994, 44.7
    HEADROOM_GIB = 4.12
    fp16_mb = 2 * pc.HIDDEN * pc.INTER / 2**20          # per projection, fp16
    sizes = {"none": 3 * fp16_mb,
             "down_only": 2 * fp16_mb + 0.5 * fp16_mb,
             "gateup_only": fp16_mb + 2 * 0.5 * fp16_mb,
             "all": 1.5 * fp16_mb}

    res = {"layer": LAYER, "rows": int(rows_in), "gpu_bf16_rel_rmse": gpu_err, "arms": {}}
    for arm in ARMS:
        pkg = cache / f"mix-{arm}-L{LAYER:02d}-T{pc.PAD}.mlpackage"
        compiled = pkg.with_suffix(".mlmodelc")
        if not compiled.exists():
            m = build(arm, w16)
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
        got = np.zeros((rows_in, pc.HIDDEN), dtype=np.float32)
        for lo in range(0, rows_in, pc.PAD):
            hi = min(lo + pc.PAD, rows_in)
            tile = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
            tile[0, :, 0, :hi - lo] = (x32[lo:hi] * (2.0 ** S_IN)).astype(np.float16).T
            y = list(model.predict({"x": tile}).values())[0]
            got[lo:hi] = np.asarray(y, dtype=np.float32)[0, :, 0, :hi - lo].T
        err = pc.rel_rmse(got, want)
        worst = float(np.max(np.linalg.norm(got.astype(np.float64) - want, axis=1)
                             / (np.linalg.norm(want, axis=1) + 1e-30)))
        w_mb = sizes[arm]
        per = A * w_mb + B
        res["arms"][arm] = {
            "rel_rmse_vs_fp64": err, "worst_row_rel": round(worst, 6),
            "compiled_bytes": pc.dir_bytes(compiled),
            "weight_mb_logical": round(w_mb, 1),
            "projected_wired_mb_per_program": round(per, 1),
            "projected_42_gib": round(42 * per / 1024, 3),
            "projected_fits_headroom": bool(42 * per / 1024 < HEADROOM_GIB),
        }
        print(json.dumps({"arm": arm, **res["arms"][arm]}), flush=True)
        del model

    budget = 1.05 * max(res["arms"]["none"]["rel_rmse_vs_fp64"], gpu_err)
    res["budget_rel_rmse"] = budget
    res["verdict"] = {a: ("PASS" if v["rel_rmse_vs_fp64"] <= budget else "FAIL")
                      for a, v in res["arms"].items()}
    res["admissible"] = [a for a, v in res["arms"].items()
                         if res["verdict"][a] == "PASS" and v["projected_fits_headroom"]
                         and a != "none"]
    res["host_end"] = pc.host_state()
    (OUT / "mixed.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "host_end"}, default=str), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Does the 1.626x wired overhead scale with weight size, or is it fixed?

probe-3 measured 42 distinct FP16 MLP programs at 4916.8 MB wired for 3024.0 MB
of weight bytes. The surviving reopen lever is int8, and it only helps if that
overhead scales. Two readings, opposite consequences for 42 programs:

  scaling -> 58.5 MB/program, 2.40 GiB total, fits the 4.12 GiB headroom
  fixed   -> weight half only, ~3.6 GiB total, fits with no margin

Method, and why it is not the obvious one. An earlier version loaded N copies of
ONE program and took the slope. That measured sharing, not cost: instance 1 of a
FP16 program wires 71.7 MB and instances 2..N wire 8.1 MB each, because the OS
maps one copy of a given .mlmodelc regardless of how many handles exist. The
real engine needs 42 DISTINCT programs, so the number that matters is the FIRST
instance of a program the system has not already mapped.

So: N distinct layers at the measured precision, one instance each, wired read
after each. That is exactly probe-3's shape, run twice at two weight sizes. The
per-program cost is the slope across distinct programs, which excludes whatever
the runtime wires once per process.
"""
import json
import os
import sys
import time
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import probe_common as pc  # noqa: E402

MODE = os.environ["WF_MODE"]
NLAYER = int(os.environ.get("WF_NLAYER", "6"))
OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-int8"))


def wired_mb():
    h = pc.host_state()["vm_stat"]
    ps = h["page_size"]
    return round(h["wired_down"] * ps / 2**20, 1)


def free_mb():
    h = pc.host_state()["vm_stat"]
    return round(h["free"] * h["page_size"] / 2**20, 1)


def build(mode, w16):
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import coremltools as ct

    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :pc.KSPLIT].reshape(pc.HIDDEN, pc.KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, pc.KSPLIT:].reshape(pc.HIDDEN, pc.INTER - pc.KSPLIT, 1, 1))
    inv_in, up_to_down, inv_down = f16(2.0 ** -8), f16(1.0), f16(2.0 ** -8)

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
    cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    return cto.linear_quantize_weights(m, config=cfg)


def path_for(mode, layer):
    pkg = pc.cache_root() / f"q-{mode}-L{layer:02d}-T{pc.PAD}.mlpackage"
    return pkg, pkg.with_suffix(".mlmodelc")


def do_compile():
    import coremltools.models.utils as ctu
    import shutil
    pc.cache_root().mkdir(parents=True, exist_ok=True)
    out = []
    for layer in range(NLAYER):
        pkg, compiled = path_for(MODE, layer)
        if compiled.exists():
            out.append({"layer": layer, "cached": True, "bytes": pc.dir_bytes(compiled)})
            print(json.dumps(out[-1]), flush=True)
            continue
        wbits = pc.load_layer_weights_bf16_bits(layer)
        w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
        m = build(MODE, w16)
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
        out.append({"layer": layer, "cached": False, "bytes": pc.dir_bytes(compiled)})
        print(json.dumps(out[-1]), flush=True)
        if pc.host_state()["free_disk_gb"] < 8:
            raise SystemExit("free_disk_gb stop")
    print(json.dumps({"stage": "compiled", "mode": MODE, "n": len(out),
                      "bytes_each": sorted({o["bytes"] for o in out})}), flush=True)


def do_measure():
    import coremltools as ct
    from coremltools.models import CompiledMLModel

    OUT.mkdir(parents=True, exist_ok=True)
    feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
    w0 = wired_mb()
    rows, held = [], []
    for layer in range(NLAYER):
        _, compiled = path_for(MODE, layer)
        if not compiled.exists():
            raise SystemExit(f"{MODE} L{layer}: not compiled")
        m = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m.predict({"x": feed})
        t = time.perf_counter()
        m.predict({"x": feed})
        held.append(m)
        rows.append({"layer": layer, "wired_mb": wired_mb(), "free_mb": free_mb(),
                     "cum_wired_mb": round(wired_mb() - w0, 1),
                     "predict_ms": round((time.perf_counter() - t) * 1e3, 2),
                     "task_mb": round(pc.phys_footprint()["phys_footprint_bytes"] / 2**20, 1)})
        print(json.dumps(rows[-1]), flush=True)

    n = len(rows)
    # Slope across DISTINCT programs 2..n: excludes the first program's share of
    # one-time per-process runtime wiring, which is what we are not measuring.
    slope = (rows[-1]["cum_wired_mb"] - rows[0]["cum_wired_mb"]) / (n - 1)
    weight_mb = 3 * pc.HIDDEN * pc.INTER * (2 if MODE == "fp16" else 1) / 2**20
    rep = {
        "mode": MODE, "programs": n,
        "compiled_bytes_each": pc.dir_bytes(path_for(MODE, 0)[1]),
        "weight_mb_logical": round(weight_mb, 1),
        "wired_total_mb": rows[-1]["cum_wired_mb"],
        "wired_mb_per_program_slope": round(slope, 1),
        "overhead_vs_weights": round(slope / weight_mb, 3),
        "projected_42_gib": round(42 * slope / 1024, 3),
        "predict_ms": [r["predict_ms"] for r in rows],
        "rows": rows, "host_end": pc.host_state(),
    }
    (OUT / f"pair-{MODE}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("rows", "host_end")},
                     default=str), flush=True)


if __name__ == "__main__":
    (do_measure if os.environ.get("WF_LOAD_ONLY") else do_compile)()

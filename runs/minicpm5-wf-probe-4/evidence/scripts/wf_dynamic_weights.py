#!/usr/bin/env python3
"""Can one ANE program serve all 42 layers with weights supplied at runtime?

Every quantization placement failed the numerics budget (down_only, the lightest,
is 2.03x over and still does not fit). But the residency probe measured something
that sidesteps precision entirely: a second instance of an already-mapped program
wires 8.1 MB against 71.7 MB for the first. If the weights are an INPUT rather
than a compile-time constant, 42 layers cost one program plus a weight stream,
with no quantization and therefore no error at all.

The obstacle is real: ANE convolution weights are normally compile-time
constants, which is why the earlier probes assumed 42 distinct programs. Three
things have to hold, and each can fail independently, so each is a separate arm:

  expressible  does coremltools convert a program whose matmul operand is an
               input rather than a const?
  places on NE does it still run on the Neural Engine, or does it silently fall
               back to CPU/GPU, which would delete the whole point?
  worth it     is predict cost close enough to the const-weight program that the
               34% prefill gain survives?

Arm A is the const-weight baseline (the program probe-2 timed). Arm B feeds the
same three weight tensors as fp16 inputs. Numerics are compared between them on
the real captured activations against the frozen FP64 oracle: a dynamic-weight
program does the same arithmetic, so it should match the const program closely,
and any gap is itself a finding.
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
S_IN = S_DOWN = 8
OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-dyn"))


def build_const(w16):
    """Arm A: probe-1's shape, weights as consts."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import coremltools as ct
    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(pc.INTER, pc.HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :pc.KSPLIT].reshape(pc.HIDDEN, pc.KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, pc.KSPLIT:].reshape(pc.HIDDEN, pc.INTER - pc.KSPLIT, 1, 1))

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, pc.HIDDEN, 1, pc.PAD), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg), y=f16(2.0 ** -S_IN))
        u = mb.mul(x=mb.conv(x=x, weight=wu), y=f16(1.0))
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        a = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        a1, a2 = mb.split(x=a, split_sizes=[pc.KSPLIT, pc.INTER - pc.KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1), y=mb.conv(x=a2, weight=wd2))
        return mb.mul(x=y, y=f16(2.0 ** -S_DOWN), name="y")

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18, skip_model_load=True)


def build_dynamic():
    """Arm B: weights are inputs. conv requires a const weight, so the
    projections are expressed as matmul, which accepts two non-const operands.
    Activations stay (1, PAD, HIDDEN) rank-3 here because matmul contracts the
    last axis, unlike conv's NCHW."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    import coremltools as ct
    f16 = np.float16
    specs = [
        mb.TensorSpec(shape=(1, pc.PAD, pc.HIDDEN), dtype=types.fp16),
        mb.TensorSpec(shape=(pc.HIDDEN, pc.INTER), dtype=types.fp16),   # gate^T
        mb.TensorSpec(shape=(pc.HIDDEN, pc.INTER), dtype=types.fp16),   # up^T
        mb.TensorSpec(shape=(pc.INTER, pc.HIDDEN), dtype=types.fp16),   # down^T
    ]

    @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
    def prog(x, wg, wu, wd):
        g = mb.mul(x=mb.matmul(x=x, y=wg), y=f16(2.0 ** -S_IN))
        u = mb.mul(x=mb.matmul(x=x, y=wu), y=f16(1.0))
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        a = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        y = mb.matmul(x=a, y=wd)
        return mb.mul(x=y, y=f16(2.0 ** -S_DOWN), name="y")

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18, skip_model_load=True)


PLACEMENT_SRC = r"""
import json, sys
import coremltools as ct
path = sys.argv[1]
plan = ct.models.compute_plan.MLComputePlan.load_from_path(
    path=path, compute_units=ct.ComputeUnit.CPU_AND_NE)
acc = {}
for fn in plan.model_structure.program.functions.values():
    for op in fn.block.operations:
        d = plan.get_compute_device_usage_for_mlprogram_operation(op)
        dev = type(getattr(d, "preferred_compute_device", None)).__name__ if d else "none"
        k = op.operator_name + ":" + dev
        acc[k] = acc.get(k, 0) + 1
print(json.dumps(acc))
"""


def placement(compiled_path):
    """Which device each op is assigned to. A dynamic-weight program that
    quietly lands on CPU would pass numerics and destroy the gain, so this is
    checked rather than assumed. Subprocess: the loader aborts in C++ on a bad
    path and that cannot be caught in-process."""
    import subprocess, tempfile
    src = Path(tempfile.gettempdir()) / "_wf_placement.py"
    src.write_text(PLACEMENT_SRC)
    r = subprocess.run([sys.executable, str(src), str(compiled_path)],
                       capture_output=True, text=True)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return {"error": (r.stderr or "no output")[-300:], "rc": r.returncode}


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
    import mlx.core as mx
    from ane_fit_numerics import gpu_mlp_bf16
    gpu_err = pc.rel_rmse(gpu_mlp_bf16(mx, wbits, x32), want)
    budget = 1.05 * gpu_err

    rep = {"layer": LAYER, "rows": int(rows_in), "gpu_bf16_rel_rmse": gpu_err,
           "budget_rel_rmse": budget, "arms": {}}

    for arm in ("const", "dynamic"):
        pkg = cache / f"dyn-{arm}-L{LAYER:02d}-T{pc.PAD}.mlpackage"
        compiled = pkg.with_suffix(".mlmodelc")
        rec = {}
        if not compiled.exists():
            t0 = time.perf_counter()
            try:
                m = build_const(w16) if arm == "const" else build_dynamic()
            except Exception as e:
                rec["convert_error"] = repr(e)[:400]
                rep["arms"][arm] = rec
                print(json.dumps({"arm": arm, **rec}), flush=True)
                continue
            rec["convert_s"] = round(time.perf_counter() - t0, 1)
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
        rec["compiled_bytes"] = pc.dir_bytes(compiled)
        rec["placement"] = placement(compiled)

        w0 = pc.host_state()["vm_stat"]["wired_down"] * 16384 / 2**20
        model = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)

        # Feed, and score only the real rows of each tile.
        got = np.zeros((rows_in, pc.HIDDEN), dtype=np.float32)
        tms = []
        if arm == "dynamic":
            fwg = np.ascontiguousarray(w16["gate_proj"].T)
            fwu = np.ascontiguousarray(w16["up_proj"].T)
            fwd = np.ascontiguousarray(w16["down_proj"].T)
        for lo in range(0, rows_in, pc.PAD):
            hi = min(lo + pc.PAD, rows_in)
            if arm == "const":
                tile = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
                tile[0, :, 0, :hi - lo] = (x32[lo:hi] * (2.0 ** S_IN)).astype(np.float16).T
                feed = {"x": tile}
            else:
                tile = np.zeros((1, pc.PAD, pc.HIDDEN), dtype=np.float16)
                tile[0, :hi - lo] = (x32[lo:hi] * (2.0 ** S_IN)).astype(np.float16)
                feed = {"x": tile, "wg": fwg, "wu": fwu, "wd": fwd}
            model.predict(feed)                      # warm
            t = time.perf_counter()
            out = model.predict(feed)
            tms.append(round((time.perf_counter() - t) * 1e3, 2))
            y = np.asarray(list(out.values())[0], dtype=np.float32)
            got[lo:hi] = (y[0, :, 0, :hi - lo].T if arm == "const" else y[0, :hi - lo])
        w1 = pc.host_state()["vm_stat"]["wired_down"] * 16384 / 2**20
        rec["wired_delta_mb"] = round(w1 - w0, 1)
        rec["predict_ms"] = tms
        rec["rel_rmse_vs_fp64"] = pc.rel_rmse(got, want)
        rec["verdict_numerics"] = "PASS" if rec["rel_rmse_vs_fp64"] <= budget else "FAIL"
        rep["arms"][arm] = rec
        print(json.dumps({"arm": arm, **rec}), flush=True)
        del model

    rep["host_end"] = pc.host_state()
    (OUT / "dynamic.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "host_end"}, default=str), flush=True)


if __name__ == "__main__":
    main()

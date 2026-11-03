#!/usr/bin/env python3
"""Measure what 42 resident ANE MLP programs actually cost.

probe-2 closed the M4 wavefront on a residency clause it computed rather than
measured: one program is 75,517,159 bytes compiled, so 42 were taken to be
2.95 GiB on top of a 10.13 GiB MLX peak against a 12 GiB process cap. Compiled
size is an upper bound on resident cost, not a measurement of it -- programs may
share pages, map lazily, or hold weights outside the task's footprint. If the
real number is far below the bound, the STOP lifts with no int8 work at all.

Method. Compile each layer's own FP16 weights into its own program, load them
one at a time, and read mach phys_footprint after each load. The incremental
cost of program N is the footprint delta it causes. Also predict once per
program, since a program that is mapped but never run may not be resident yet,
and record per-layer predict cost -- probe-2 listed "whether real per-layer
weights change the predict cost" as a second unmeasured item and the same loop
answers it.

Deliberately not claimed here: this measures resident cost of the programs
alone, in a process that does NOT also hold the 10.13 GiB MLX engine. Adding
them is arithmetic on two separately measured numbers, which is what probe-2 did
wrong. A real engine measurement is a later step; this one bounds the program
side with data instead of a proxy.
"""
import json
import os
import sys
import time
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
sys.path.insert(0, str(SCRIPTS))

import probe_common as pc  # noqa: E402
from ane_fit_numerics import build_program  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-residency"))
LAYERS = int(os.environ.get("WF_LAYERS", str(pc.NLAYERS)))
# Scales are a property of the activations, not the weights. probe-1 fitted
# s_in=8 s_down=8 on the captured layer-20 input and the cache is keyed on them;
# reuse those so every program is the shape and precision probe-2 timed.
S_IN = int(os.environ.get("WF_S_IN", "8"))
S_DOWN = int(os.environ.get("WF_S_DOWN", "8"))


def main():
    import numpy as np
    import coremltools as ct
    import coremltools.models.utils as ctu
    from coremltools.models import CompiledMLModel

    OUT.mkdir(parents=True, exist_ok=True)
    cache = pc.cache_root()
    cache.mkdir(parents=True, exist_ok=True)

    # phys_footprint() returns a dict; phys_footprint_bytes is the task's charged
    # footprint (what the 12 GiB cap is against) and resident_peak_bytes catches
    # transient load-time cost that the steady-state number misses.
    def fp():
        return pc.phys_footprint()["phys_footprint_bytes"]

    host0 = pc.host_state()
    base_footprint = fp()
    print(json.dumps({"stage": "start", "phys_footprint_mb": round(base_footprint / 2**20, 1),
                      "swap_used_mb": host0.get("swap_used_mb"), "layers": LAYERS}), flush=True)

    # The program's input spec is (1, HIDDEN, 1, tile) fp16 -- NCHW for the 1x1
    # convs, not (1, tile, HIDDEN). One fixed input reused for every program, so
    # predict cost varies only with the weights, which is the second question.
    feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)

    held = []          # keep every model alive: residency is the sum, not the last one
    rows = []
    for layer in range(LAYERS):
        rec = {"layer": layer}
        before = fp()

        package = cache / f"fused-fp16-L{layer:02d}-T{pc.PAD}-sin{S_IN}-sd{S_DOWN}-v1.mlpackage"
        compiled = package.with_suffix(".mlmodelc")
        if not compiled.exists():
            if os.environ.get("WF_LOAD_ONLY"):
                # Compiling in-process allocates hundreds of MB for the MIL
                # pipeline and would be charged to the footprint as if it were
                # program residency. Compile in a separate pass first.
                raise SystemExit(f"layer {layer}: no compiled program and WF_LOAD_ONLY is set")
            t0 = time.perf_counter()
            wbits = pc.load_layer_weights_bf16_bits(layer)
            w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
            built = build_program(pc.PAD, S_IN, S_DOWN, w16)
            rec["build_s"] = round(time.perf_counter() - t0, 2)
            if not package.exists():
                tmp = package.with_suffix(".tmp.mlpackage")
                built.save(str(tmp))
                os.replace(tmp, package)
            del built, w16, wbits
            t1 = time.perf_counter()
            tmpc = compiled.with_name("tmp-" + compiled.name)
            if tmpc.exists():
                import shutil
                shutil.rmtree(tmpc)
            produced = Path(ctu.compile_model(str(package), str(tmpc)))
            if produced != tmpc and produced.exists():
                import shutil
                shutil.rmtree(tmpc, ignore_errors=True)
                shutil.copytree(produced, tmpc)
            os.replace(tmpc, compiled)
            rec["compile_s"] = round(time.perf_counter() - t1, 2)
        rec["compiled_bytes"] = pc.dir_bytes(compiled)

        t2 = time.perf_counter()
        model = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        rec["load_s"] = round(time.perf_counter() - t2, 3)
        held.append(model)
        after_load = fp()

        # A mapped-but-never-run program may not be resident yet, so charge it a
        # predict. Two calls: the first may include lazy setup, the second is the
        # steady-state cost that answers the per-layer-weights question.
        t3 = time.perf_counter()
        model.predict({"x": feed})
        rec["predict1_ms"] = round((time.perf_counter() - t3) * 1e3, 2)
        t4 = time.perf_counter()
        model.predict({"x": feed})
        rec["predict2_ms"] = round((time.perf_counter() - t4) * 1e3, 2)
        proc = pc.phys_footprint()
        after_predict = proc["phys_footprint_bytes"]
        rec["resident_peak_mb"] = round(proc["resident_peak_bytes"] / 2**20, 1)
        rec["compressed_mb"] = round(proc["compressed_bytes"] / 2**20, 1)

        rec["delta_load_mb"] = round((after_load - before) / 2**20, 2)
        rec["delta_predict_mb"] = round((after_predict - after_load) / 2**20, 2)
        rec["cumulative_mb"] = round((after_predict - base_footprint) / 2**20, 2)
        rec["phys_footprint_mb"] = round(after_predict / 2**20, 1)
        host = pc.host_state()
        rec["swap_used_mb"] = host.get("swap_used_mb")
        rows.append(rec)
        print(json.dumps(rec), flush=True)

        stop = pc.device_stop_reason(host0, host)
        if stop:
            print(json.dumps({"stage": "device_stop", "after_layer": layer, "reason": stop}),
                  flush=True)
            break

    host1 = pc.host_state()
    resident = rows[-1]["cumulative_mb"] if rows else 0.0
    bound_mb = sum(r["compiled_bytes"] for r in rows) / 2**20
    report = {
        "layers_loaded": len(rows),
        "resident_mb_measured": resident,
        "compiled_bound_mb": round(bound_mb, 1),
        # The ratio is the whole point: probe-2 used the bound as the number.
        "measured_over_bound": round(resident / bound_mb, 3) if bound_mb else None,
        "per_program_mb_mean": round(resident / len(rows), 2) if rows else None,
        "predict2_ms": [r["predict2_ms"] for r in rows],
        "host_start": host0, "host_end": host1,
        "device_stop": pc.device_stop_reason(host0, host1),
        "pad": pc.PAD, "hidden": pc.HIDDEN, "inter": pc.INTER,
        "s_in": S_IN, "s_down": S_DOWN,
        "rows": rows,
    }
    (OUT / "residency.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, default=str), flush=True)


if __name__ == "__main__":
    main()

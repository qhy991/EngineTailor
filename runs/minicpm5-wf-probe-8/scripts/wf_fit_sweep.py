#!/usr/bin/env python3
"""Residency sweep: with the MLX engine resident, load ANE programs one at a
time and find where the machine starts swapping.

probe-5 held the engine + 42 int8 programs with zero swapouts (2.130 GiB
compressed). The all-fp16 configuration aborts its guard at ~23 programs.
The hybrid and mixed-precision designs both need the actual onset: the
largest set of fp16 programs that coexists with the engine without swapouts.

One predict per program, so a mapped-but-never-run program is really loaded
(probe-5's rule). The program order is the one a hybrid design would use:
worst-ANE layers first is *not* the criterion here — residency is
precision-priced, so the sweep loads fp16 programs in layer order and logs
the machine ledger after each; the onset is the first load after which
swapouts have moved.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402
from ane_program import PROGRAM_NAME  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-attr8"))
PS = 16384


def pages():
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"wired_gib": round(g("wired_down"), 3),
            "free_gib": round(g("free"), 3),
            "inactive_gib": round(g("inactive"), 3),
            "active_gib": round(g("active"), 3),
            "stored_compressed_gib": round(g("stored_in_compressor"), 3),
            "swapouts": v.get("swapouts", 0),
            "swap_used_mb": pc.swap_used_mb()}


def main():
    precision = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from enginetailor.models.minicpm.engine import Engine

    rep = {"utc": pc.utc(), "stage": "fit-sweep", "precision": precision}
    pc.apply_resource_caps(mx)
    rep["pages_boot"] = pages()

    engine = Engine(pc.snapshot_path(), variant="candidate")
    mx.clear_cache()
    rep["pages_engine"] = pages()
    print("ENGINE " + json.dumps(rep["pages_engine"]), flush=True)

    progs = []
    onset = None
    for li in range(pc.NLAYERS):
        compiled = pc.cache_root() / (PROGRAM_NAME[precision].format(li=li, pad=pc.PAD)
                                      + ".mlmodelc")
        m = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m.predict({"x": np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)})
        progs.append(m)
        p = pages()
        moved = p["swapouts"] - rep["pages_boot"]["swapouts"]
        rec = {"layer": li, **p, "swapouts_moved": moved}
        rep.setdefault("loads", []).append(rec)
        print("LOAD " + json.dumps(rec), flush=True)
        if moved and onset is None:
            onset = {"layer": li, "programs_resident": li + 1, **p}
            print("SWAP_ONSET " + json.dumps(onset), flush=True)
            break
        time.sleep(0.2)   # let the kernel settle the compressor between loads
    rep["swap_onset"] = onset
    rep["programs_loaded"] = len(progs)
    rep["pages_end"] = pages()
    del progs
    gc.collect()
    engine.close()
    rep["pages_released"] = pages()
    (OUT / f"fit-sweep-{precision}.json").write_text(
        json.dumps(rep, indent=1, default=str) + "\n")
    print("FIT_SWEEP_JSON " + json.dumps({
        "precision": precision, "programs_loaded": rep["programs_loaded"],
        "swap_onset": onset is not None,
        "onset_layer": onset and onset["layer"],
        "pages_end": rep["pages_end"]}, default=str), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compile all 42 per-layer ANE MLP programs, one subprocess per layer.

Kept separate from the residency measurement on purpose: compiling in-process
allocates hundreds of MB for the MIL pipeline, and the smoke run charged 329 MB
to a layer that compiled versus 2.55 MB to a layer that loaded from cache. That
allocation is compiler working set, not program residency, so mixing the two
would inflate the number this measurement exists to establish.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
sys.path.insert(0, str(SCRIPTS))
import probe_common as pc  # noqa: E402

S_IN, S_DOWN = 8, 8
ONE = r'''
import os, sys, time, json
from pathlib import Path
sys.path.insert(0, "%s")
import numpy as np, probe_common as pc
from ane_fit_numerics import build_program
import coremltools as ct, coremltools.models.utils as ctu
layer = int(sys.argv[1])
cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)
pkg = cache / f"fused-fp16-L{layer:02d}-T{pc.PAD}-sin%d-sd%d-v1.mlpackage"
compiled = pkg.with_suffix(".mlmodelc")
if compiled.exists():
    print(json.dumps({"layer": layer, "cached": True, "bytes": pc.dir_bytes(compiled)})); raise SystemExit
t0 = time.perf_counter()
wbits = pc.load_layer_weights_bf16_bits(layer)
w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
built = build_program(pc.PAD, %d, %d, w16)
if not pkg.exists():
    tmp = pkg.with_suffix(".tmp.mlpackage"); built.save(str(tmp)); os.replace(tmp, pkg)
import shutil
tmpc = compiled.with_name("tmp-" + compiled.name)
if tmpc.exists(): shutil.rmtree(tmpc)
produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
if produced != tmpc and produced.exists():
    shutil.rmtree(tmpc, ignore_errors=True); shutil.copytree(produced, tmpc)
os.replace(tmpc, compiled)
print(json.dumps({"layer": layer, "cached": False, "bytes": pc.dir_bytes(compiled),
                  "s": round(time.perf_counter() - t0, 2)}))
''' % (SCRIPTS, S_IN, S_DOWN, S_IN, S_DOWN)


def main():
    script = Path("/tmp/_wf_compile_one.py")
    script.write_text(ONE)
    done = []
    for layer in range(pc.NLAYERS):
        r = subprocess.run([sys.executable, str(script), str(layer)],
                           capture_output=True, text=True, env=dict(os.environ))
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print(json.dumps({"layer": layer, "failed": r.returncode,
                              "stderr": r.stderr[-400:]}), flush=True)
            raise SystemExit(1)
        rec = json.loads(line[-1])
        done.append(rec)
        print(json.dumps(rec), flush=True)
        host = pc.host_state()
        if host["free_disk_gb"] < 8:
            print(json.dumps({"stop": "free_disk_gb", "value": host["free_disk_gb"]}), flush=True)
            raise SystemExit(1)
    total = sum(d["bytes"] for d in done)
    print(json.dumps({"compiled": len(done), "total_bytes": total,
                      "total_gib": round(total / 2**30, 3),
                      "all_same_size": len({d["bytes"] for d in done}) == 1}), flush=True)


if __name__ == "__main__":
    main()

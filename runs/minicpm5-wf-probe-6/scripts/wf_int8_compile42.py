#!/usr/bin/env python3
"""Compile 42 per-layer int8 ANE MLP programs, one subprocess per layer.

Subprocess per layer because compiling in-process charges the MIL compiler's
working set to residency: probe-3 measured 329.2 MB against a compiling layer
versus 2.55 MB against a cached one.

Quantization is global rather than per-op. The program contains nothing but
the three MLP projections, so a global config reaches all of them without
naming any -- which matters, because MIL fuses `conv_gate` with the following
`inv_in` multiply and renames the result `mul_0`, so a name-based selector
silently skips the gate projection and produces a two-thirds-quantized program
that still runs and still passes numerics loosely.

The per-layer size assertion is the guard that such a program never reaches a
result. A fully int8 program is 37,802,092 bytes; anything outside 2% aborts.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(os.environ["WF_SCRIPTS"])
sys.path.insert(0, str(SCRIPTS))
import probe_common as pc  # noqa: E402

EXPECT_BYTES = 37802092
TOL = 0.02
S_IN, S_DOWN = 8, 8

ONE = r'''
import os, sys, time, json, shutil
from pathlib import Path
sys.path.insert(0, "%s")
import numpy as np, probe_common as pc
from ane_fit_numerics import build_program
import coremltools as ct, coremltools.models.utils as ctu
from coremltools.optimize.coreml import (OpLinearQuantizerConfig,
                                         OptimizationConfig,
                                         linear_quantize_weights)
layer = int(sys.argv[1])
cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)
compiled = cache / f"i8-L{layer:02d}-T{pc.PAD}.mlmodelc"
if compiled.exists():
    print(json.dumps({"layer": layer, "cached": True, "bytes": pc.dir_bytes(compiled)})); raise SystemExit
t0 = time.perf_counter()
wbits = pc.load_layer_weights_bf16_bits(layer)
w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
built = build_program(pc.PAD, %d, %d, w16)

# global_config quantizes every weight in the program, which for this program
# is exactly the three MLP projections -- there is nothing else in it. That
# sidesteps per-op selection entirely, and the size assertion in the parent
# confirms all three landed: a program where the fused gate was skipped comes
# out measurably larger than 37,802,092 bytes.
cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(
    mode="linear_symmetric", dtype="int8", granularity="per_channel"))
q = linear_quantize_weights(built, config=cfg, joint_compression=False)

pkg = cache / f"i8-L{layer:02d}-T{pc.PAD}.mlpackage"
tmp = pkg.with_suffix(".tmp.mlpackage")
if tmp.exists(): shutil.rmtree(tmp)
q.save(str(tmp)); os.replace(tmp, pkg)
tmpc = compiled.with_name("tmp-" + compiled.name)
if tmpc.exists(): shutil.rmtree(tmpc)
produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
if produced != tmpc and produced.exists():
    shutil.rmtree(tmpc, ignore_errors=True); shutil.copytree(produced, tmpc)
os.replace(tmpc, compiled)
# The .mlpackage is a duplicate of bytes we now hold compiled; 42 of them is
# 1.5 GiB of nothing.
shutil.rmtree(pkg, ignore_errors=True)
print(json.dumps({"layer": layer, "cached": False, "bytes": pc.dir_bytes(compiled),
                  "s": round(time.perf_counter() - t0, 2)}))
''' % (SCRIPTS, S_IN, S_DOWN)


def main():
    script = Path("/tmp/_wf_int8_one.py")
    script.write_text(ONE)
    done = []
    for layer in range(pc.NLAYERS):
        r = subprocess.run([sys.executable, str(script), str(layer)],
                           capture_output=True, text=True, env=dict(os.environ))
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print(json.dumps({"layer": layer, "failed": r.returncode,
                              "stderr": r.stderr[-600:]}), flush=True)
            raise SystemExit(1)
        rec = json.loads(line[-1])
        if abs(rec["bytes"] - EXPECT_BYTES) > TOL * EXPECT_BYTES:
            raise SystemExit(f"layer {layer}: {rec['bytes']} bytes, expected "
                             f"~{EXPECT_BYTES} -- quantization may not have applied")
        done.append(rec)
        if layer % 10 == 0 or layer == pc.NLAYERS - 1:
            print(json.dumps(rec), flush=True)
        host = pc.host_state()
        if host["free_disk_gb"] < 8:
            print(json.dumps({"stop": "free_disk_gb", "value": host["free_disk_gb"]}), flush=True)
            raise SystemExit(1)
    total = sum(d["bytes"] for d in done)
    print("COMPILE42_JSON " + json.dumps({
        "compiled": len(done), "total_bytes": total, "total_gib": round(total / 2**30, 3),
        "all_same_size": len({d["bytes"] for d in done}) == 1,
        "free_disk_gb": pc.host_state()["free_disk_gb"]}), flush=True)


if __name__ == "__main__":
    main()

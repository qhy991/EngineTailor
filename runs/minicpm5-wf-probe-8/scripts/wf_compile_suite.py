#!/usr/bin/env python3
"""Compile 42 fp16 + 42 int8 per-layer ANE MLP programs, one subprocess each.

Subprocess per compile because compiling in-process charges the MIL compiler's
working set to residency: probe-3 measured 329.2 MB against a compiling layer
versus 2.55 MB against a cached one. Resume-safe: an existing compiled program
whose size passes the guard is reused.

Guards (probe-5/7): every fp16 program is 75,517,159 bytes and every int8
program 37,802,092, +/-2%; anything else aborts, because a silently
un-quantized "int8" program is the one failure mode that looks like a pass.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(os.environ["WF_SCRIPTS"])
sys.path.insert(0, str(SCRIPTS))
import probe_common as pc  # noqa: E402
from ane_program import EXPECT_BYTES, PROGRAM_NAME, TOL  # noqa: E402

S_IN, S_DOWN = 8, 8   # the shipped fixed scales (probe-5/7's programs)

ONE = r'''
import os, sys, time, json, shutil
from pathlib import Path
sys.path.insert(0, "%s")
import probe_common as pc
from ane_program import build_program, quantize_int8
import coremltools.models.utils as ctu

layer = int(sys.argv[1]); precision = sys.argv[2]
cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)
name = {"fp16": "f16-L%%02d-T%%d" %% (layer, pc.PAD),
        "int8": "i8-L%%02d-T%%d" %% (layer, pc.PAD)}[precision]
compiled = cache / (name + ".mlmodelc")
if compiled.exists():
    print(json.dumps({"layer": layer, "precision": precision, "cached": True,
                      "bytes": pc.dir_bytes(compiled)})); raise SystemExit
t0 = time.perf_counter()
wbits = pc.load_layer_weights_bf16_bits(layer)
w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
built = build_program(pc.PAD, %d, %d, w16)
if precision == "int8":
    built = quantize_int8(built)
pkg = cache / (name + ".mlpackage")
tmp = pkg.with_suffix(".tmp.mlpackage")
if tmp.exists(): shutil.rmtree(tmp)
built.save(str(tmp)); os.replace(tmp, pkg)
tmpc = compiled.with_name("tmp-" + compiled.name)
if tmpc.exists(): shutil.rmtree(tmpc)
produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
if produced != tmpc and produced.exists():
    shutil.rmtree(tmpc, ignore_errors=True); shutil.copytree(produced, tmpc)
os.replace(tmpc, compiled)
# The .mlpackage duplicates bytes now held compiled; 84 of them is GiB of nothing.
shutil.rmtree(pkg, ignore_errors=True)
print(json.dumps({"layer": layer, "precision": precision, "cached": False,
                  "bytes": pc.dir_bytes(compiled),
                  "s": round(time.perf_counter() - t0, 2)}))
''' % (SCRIPTS, S_IN, S_DOWN)


def main():
    script = Path("/tmp/_wf8_compile_one.py")
    script.write_text(ONE)
    done = []
    precisions = sys.argv[1:] or ["fp16", "int8"]
    for precision in precisions:
        for layer in range(pc.NLAYERS):
            r = subprocess.run([sys.executable, str(script), str(layer), precision],
                               capture_output=True, text=True, env=dict(os.environ))
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if not line:
                print(json.dumps({"layer": layer, "precision": precision,
                                  "failed": r.returncode,
                                  "stderr": r.stderr[-600:]}), flush=True)
                raise SystemExit(1)
            rec = json.loads(line[-1])
            expect = EXPECT_BYTES[precision]
            if abs(rec["bytes"] - expect) > TOL * expect:
                raise SystemExit(f"{precision} layer {layer}: {rec['bytes']} bytes, "
                                 f"expected ~{expect} -- build did not land as expected")
            done.append(rec)
            if layer % 10 == 0 or layer == pc.NLAYERS - 1:
                print(json.dumps(rec), flush=True)
            host = pc.host_state()
            if host["free_disk_gb"] < 8:
                print(json.dumps({"stop": "free_disk_gb",
                                  "value": host["free_disk_gb"]}), flush=True)
                raise SystemExit(1)
    sizes = {(d["precision"], d["bytes"]) for d in done}
    print("COMPILE_SUITE_JSON " + json.dumps({
        "compiled": len(done), "total_gib": round(sum(d["bytes"] for d in done) / 2**30, 3),
        "distinct_sizes_per_precision": len(sizes) == len(precisions),
        "free_disk_gb": pc.host_state()["free_disk_gb"]}), flush=True)


if __name__ == "__main__":
    main()

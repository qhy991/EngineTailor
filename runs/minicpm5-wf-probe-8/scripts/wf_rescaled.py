#!/usr/bin/env python3
"""Re-scaled fp16 programs for the five saturation layers, then their numerics.

Stage A showed the fp16 ANE program corrupts exactly layers {1,7,8,40,41}, on
outlier rows, with no NaN/Inf — the shape of an internal saturation in the
SiLU(g)*u intermediate, which the program carries at the fixed 2**8 down-side
scale. The offline FP32 maxima put the breaking threshold between 16,945
(L09, fine) and 34,431 (L08, broken), i.e. around 2**15.

The fix direction this tests: keep the program and the I/O contract (input at
2**8, output true-scale) but carry the intermediate at a per-layer 2**s_down
fitted so the worst captured row stays under 2**14. build_program already
takes the scales; only the constants change. Subcommand `compile` builds the
five programs (names f16rs-L..-T1024), subcommand `attr` re-scores them
against the saved per-layer oracles exactly like the main attribution pass.
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(os.environ["WF_SCRIPTS"])
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import probe_common as pc  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-attr8"))
CELL = "retrieve-en-exception"

# act256_absmax from evidence/attr-oracle.json; s_down = pc.power_of_two_scale
# on the true-scale maximum (act256 / 256), matching probe-1's fit rule.
LAYERS = (1, 7, 8, 40, 41)

ONE = r'''
import os, sys, time, json, shutil
from pathlib import Path
sys.path.insert(0, "%s")
import probe_common as pc
from ane_program import build_program
import coremltools.models.utils as ctu
layer = int(sys.argv[1]); s_down = int(sys.argv[2])
cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)
name = f"f16rs-L{layer:02d}-T{pc.PAD}"
compiled = cache / (name + ".mlmodelc")
if compiled.exists():
    print(json.dumps({"layer": layer, "s_down": s_down, "cached": True,
                      "bytes": pc.dir_bytes(compiled)})); raise SystemExit
t0 = time.perf_counter()
wbits = pc.load_layer_weights_bf16_bits(layer)
w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
built = build_program(pc.PAD, 8, s_down, w16)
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
shutil.rmtree(pkg, ignore_errors=True)
print(json.dumps({"layer": layer, "s_down": s_down, "cached": False,
                  "bytes": pc.dir_bytes(compiled),
                  "s": round(time.perf_counter() - t0, 2)}))
''' % (SCRIPTS,)


def fitted_scales():
    oracle = json.loads((OUT / "attr-oracle.json").read_text())["layers"]
    scales = {}
    for li in LAYERS:
        act_true = oracle[f"L{li:02d}"]["act256_absmax"] / 256.0
        s, _ = pc.power_of_two_scale(act_true)
        scales[li] = s
    return scales


def cmd_compile():
    scales = fitted_scales()
    script = Path("/tmp/_wf8_rescaled_one.py")
    script.write_text(ONE)
    for li, s in scales.items():
        r = subprocess.run([sys.executable, str(script), str(li), str(s)],
                           capture_output=True, text=True, env=dict(os.environ))
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print(json.dumps({"layer": li, "failed": r.returncode,
                              "stderr": r.stderr[-600:]}), flush=True)
            raise SystemExit(1)
        print(json.dumps(json.loads(line[-1])), flush=True)
    print("RESCALED_COMPILE_JSON " + json.dumps({"scales": scales}), flush=True)


def cmd_attr():
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    scales = fitted_scales()
    npz = np.load(OUT / f"capture-all-{CELL}.npz")
    rows = {}
    for li in LAYERS:
        compiled = pc.cache_root() / f"f16rs-L{li:02d}-T{pc.PAD}.mlmodelc"
        if not compiled.exists():
            raise SystemExit(f"{compiled} missing; run compile first")
        model = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        x32 = pc.bf16_bits_to_fp32(npz[f"L{li:02d}"])
        want = np.load(OUT / "oracle" / f"L{li:02d}.npy")
        got = np.zeros((x32.shape[0], pc.HIDDEN), dtype=np.float32)
        for lo in range(0, x32.shape[0], pc.PAD):
            hi = min(lo + pc.PAD, x32.shape[0])
            buf = np.zeros((pc.PAD, pc.HIDDEN), dtype=np.float32)
            buf[:hi - lo] = x32[lo:hi] * (2.0 ** 8)
            feed = np.ascontiguousarray(buf.T.astype(np.float16)).reshape(
                1, pc.HIDDEN, 1, pc.PAD)
            out = model.predict({"x": feed})
            got[lo:hi] = np.asarray(out["y"], dtype=np.float32)[0, :, 0, :hi - lo].T
        d = got.astype(np.float64) - want
        row_sq = (d ** 2).sum(axis=1)
        rows[f"L{li:02d}"] = {
            "s_down": scales[li],
            "rel_rmse": pc.rel_rmse(got, want),
            "worst_row_rel": float(np.max(np.sqrt(row_sq)
                                          / (np.linalg.norm(want, axis=1) + 1e-30))),
            "out_absmax": float(np.abs(got).max()),
            "nan_count": int(np.isnan(got).sum()),
            "inf_count": int(np.isinf(got).sum()),
            "compiled_bytes": pc.dir_bytes(compiled),
            "baseline_fp16_rel_rmse": json.loads(
                (OUT / "attr-fp16.json").read_text())["layers"][f"L{li:02d}"]["rel_rmse"],
        }
        print("RS_ATTR " + json.dumps({"layer": li,
                                       **{k: (round(v, 8) if isinstance(v, float) else v)
                                          for k, v in rows[f"L{li:02d}"].items()}}),
              flush=True)
        del model
        gc.collect()
    (OUT / "attr-f16rs.json").write_text(json.dumps(
        {"cell": CELL, "layers": rows}, indent=1, default=str) + "\n")
    print("RS_ATTR_JSON " + json.dumps({k: round(v["rel_rmse"], 8)
                                        for k, v in rows.items()}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("compile", "attr"):
        raise SystemExit("usage: wf_rescaled.py compile | attr")
    {"compile": cmd_compile, "attr": cmd_attr}[sys.argv[1]]()

#!/usr/bin/env python3
"""Rotation-fit sweep: how many fp16 ANE programs can ROTATE at zero swapouts?

The load-based fit question is settled twice over (probe-5 int8: loads; the
sibling's fit-sweep and both cachefit ladder points: fp16 loads too). The
question that decides hybrid placement is different: a program only counts if
its pages can be TOUCHED every wavefront pass without the machine swapping.
Both ladder runs measured a full 42-program rotation swapping ~0.5 GiB per
pass at any MLX cache limit.

Design: one process, engine resident, all 42 fp16 programs loaded (loading is
not the constraint). Then, for ascending k, rotate two passes over programs
0..k-1 and read swapouts. Ascending cumulative rotation reproduces the true
steady state of a k-program configuration: programs 0..k-1 have all been
touched and remain mapped, so the machine state when rotating k is the state
a k-config would live in. The first k whose second pass moves swapouts past
the guard is the ceiling; the largest clean k is the hybrid budget.

The guard floor (1024 pages = 16 MB, system-wide counter) follows the owner's
step-2 void rule; the background quiet level observed tonight is far below it.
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

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-rotfit"))
K_SCHEDULE = [int(x) for x in os.environ.get(
    "WF_K_SCHEDULE", "10,20,25,30,33,36,39,42").split(",")]
PASSES = int(os.environ.get("WF_ROT_PASSES", "2"))
VOID_PAGES = int(os.environ.get("WF_VOID_SWAPOUT_PAGES", "1024"))
MLX_CACHE_MB = int(os.environ.get("WF_MLX_CACHE_MB", "1024"))
PS = 16384
EXPECT_F16 = 75517159


def pages():
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"wired_gib": round(g("wired_down"), 3),
            "free_gib": round(g("free"), 3),
            "inactive_gib": round(g("inactive"), 3),
            "active_gib": round(g("active"), 3),
            "stored_compressed_gib": round(g("stored_in_compressor"), 3),
            "reclaimable_gib": round(g("free") + g("speculative"), 3),
            "swapouts": v.get("swapouts", 0)}


def main():
    import mlx.core as mx
    import coremltools as ct
    from coremltools.models import CompiledMLModel
    from enginetailor.models.minicpm.contract import validate_corpus, REFERENCE_PATH, SUITE_PATH
    from enginetailor.models.minicpm.engine import Engine
    from mlx_lm.models.cache import make_prompt_cache

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"utc": pc.utc(), "k_schedule": K_SCHEDULE, "passes": PASSES,
           "void_pages": VOID_PAGES, "mlx_cache_mb": MLX_CACHE_MB,
           "ane_program": "f16-L{00..41}-T1024"}
    mx.set_cache_limit(MLX_CACHE_MB * 1024 ** 2)
    host0 = pc.host_state()
    rep["host_before"] = host0
    rep["pages_boot"] = pages()
    print("BOOT " + json.dumps(rep["pages_boot"]), flush=True)

    snap = pc.snapshot_path()
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snap)
    engine = Engine(snap, variant="candidate")
    model = engine.model
    ids_warm = next(c for c in corpus["cases"] if c["id"] == pc.LONG_CELLS[0])["prompt_token_ids"]
    cw = make_prompt_cache(model)
    mx.eval(model.model(mx.array([ids_warm], dtype=mx.int32), cw))
    del cw
    mx.clear_cache()
    rep["pages_engine"] = pages()
    print("ENGINE " + json.dumps(rep["pages_engine"]), flush=True)

    progs = []
    for li in range(pc.NLAYERS):
        path = pc.cache_root() / f"f16-L{li:02d}-T{pc.PAD}.mlmodelc"
        b = pc.dir_bytes(path)
        if b < 1.8 * 37802092:
            raise SystemExit(f"layer {li}: {b} bytes, fails the fp16 size guard")
        m = CompiledMLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        progs.append(m)
    rep["pages_mapped"] = pages()
    print("MAPPED " + json.dumps(rep["pages_mapped"]), flush=True)

    feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)
    results = []
    ceiling = None
    kmax_clean = 0
    base = rep["pages_mapped"]["swapouts"]
    for k in K_SCHEDULE:
        # One pass to reach the k-state, then the measured passes.
        for m in progs[:k]:
            m.predict({"x": feed})
        pre = pages()
        t0 = time.perf_counter()
        for _ in range(PASSES):
            for m in progs[:k]:
                m.predict({"x": feed})
        post = pages()
        rec = {"k": k, "swapout_delta": post["swapouts"] - base,
               "pass_delta": post["swapouts"] - pre["swapouts"],
               "s": round(time.perf_counter() - t0, 2),
               "pages": post}
        results.append(rec)
        print("ROT " + json.dumps(rec), flush=True)
        if rec["pass_delta"] > VOID_PAGES:
            ceiling = {"first_dirty_k": k, "pass_delta": rec["pass_delta"]}
            print("CEILING " + json.dumps(ceiling), flush=True)
            break
        kmax_clean = k
    rep["rotations"] = results
    rep["kmax_clean"] = kmax_clean
    rep["ceiling"] = ceiling
    del progs
    gc.collect()
    engine.close()
    rep["pages_released"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    (OUT / "rotation-fit.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print("ROTFIT_JSON " + json.dumps({"kmax_clean": kmax_clean, "ceiling": ceiling,
                                      "device_stop_reason": rep["device_stop_reason"]},
                                     default=str), flush=True)


if __name__ == "__main__":
    main()

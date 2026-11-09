#!/usr/bin/env python3
"""Stage A capture: every layer's production MLP input on both long cells.

probe-1 captured layer 20 only; round 29 needs the per-layer distribution, so
this captures all 42. The capture is the production prefill's own activations
(BF16 bits, exact), so stage A measures the ANE program's error against the
trajectory the engine actually produces, with no wavefront drift in the input.

One fresh session per cell through the qualified engine's production
`prefill_top1`; each layer's MLP is instance-wrapped to stash its input, then
restored. Sanity: the prefill top-1 and each captured layer's first/last row
stats are recorded, and the capture is checked to reproduce the frozen
trajectory's first token (the apparatus check probe-1 used).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, os.environ["WF_SCRIPTS"])
import probe_common as pc  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-attr8"))
PS = 16384


def pages():
    v = pc.host_state()["vm_stat"]
    g = lambda k: v.get(k, 0) * PS / 2**30
    return {"wired_gib": round(g("wired_down"), 3),
            "stored_compressed_gib": round(g("stored_in_compressor"), 3),
            "swapouts": v.get("swapouts", 0)}


def main():
    import mlx.core as mx
    from enginetailor.models.minicpm.contract import (REFERENCE_PATH, SUITE_PATH,
                                                      validate_corpus)
    from enginetailor.models.minicpm.engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"utc": pc.utc(), "stage": "capture-all-layers"}
    pc.apply_resource_caps(mx)
    host0 = pc.host_state()
    rep["host_before"] = host0
    rep["pages_boot"] = pages()

    snap = pc.snapshot_path()
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snap)
    long_cases = [c for c in corpus["cases"]
                  if len(c["prompt_token_ids"]) >= pc.PAD]
    rep["long_cells"] = [c["id"] for c in long_cases]
    assert rep["long_cells"] == list(pc.LONG_CELLS), rep["long_cells"]

    engine = Engine(snap, variant="candidate")
    model = engine.model
    layers = model.model.layers
    assert len(layers) == pc.NLAYERS
    assert not any(getattr(l, "use_sliding", False) for l in layers)

    for case in long_cases:
        cid = case["id"]
        ids = case["prompt_token_ids"]
        rows = len(ids)
        stash = {}
        originals = []
        for li, layer in enumerate(layers):
            mlp = layer.mlp
            originals.append((mlp, mlp.__class__))

            def make_call(cls, li):
                def call(self, x, _cls=cls, _li=li):
                    bits = np.asarray(mx.contiguous(x).view(mx.uint16))
                    stash[_li] = bits.reshape(rows, pc.HIDDEN).copy()
                    return _cls.__call__(self, x)
                return call

            sub = type(f"Cap{mlp.__class__.__name__}{li}", (mlp.__class__,),
                       {"__call__": make_call(mlp.__class__, li)})
            mlp.__class__ = sub

        session = engine.new_session()
        t0 = time.perf_counter()
        top = session.prefill_top1(ids)
        prefill_ms = round((time.perf_counter() - t0) * 1000, 1)
        engine.synchronize()
        frozen_first = case["token_ids"][0]
        del session
        for mlp, cls in originals:
            mlp.__class__ = cls

        assert len(stash) == pc.NLAYERS, f"{cid}: captured {len(stash)} layers"
        stats = {}
        arrays = {}
        for li in range(pc.NLAYERS):
            bits = stash[li]
            arrays[f"L{li:02d}"] = bits
            x32 = pc.bf16_bits_to_fp32(bits)
            stats[f"L{li:02d}"] = {"rms": round(float(np.sqrt((x32 ** 2).mean())), 6),
                                   "absmax": round(float(np.abs(x32).max()), 6)}
        npz_path = OUT / f"capture-all-{cid}.npz"
        np.savez(npz_path, **arrays)
        rep[cid] = {"prompt_tokens": rows, "prefill_ms": prefill_ms,
                    "top1": top, "frozen_first": frozen_first,
                    "top1_matches_frozen": top == frozen_first,
                    "input_stats": stats,
                    "npz": npz_path.name,
                    "npz_bytes": npz_path.stat().st_size}
        print("CAPTURE " + json.dumps({k: v for k, v in rep[cid].items()
                                       if k != "input_stats"}), flush=True)
        print("CAPTURE_STATS " + json.dumps({"id": cid, "absmax_max": max(
            s["absmax"] for s in stats.values()),
            "absmax_layer": max(stats, key=lambda k: stats[k]["absmax"])}),
            flush=True)

    rep["pages_after"] = pages()
    rep["host_after"] = pc.host_state()
    rep["device_stop_reason"] = pc.device_stop_reason(host0, rep["host_after"])
    rep["swapouts_flat"] = (rep["pages_after"]["swapouts"]
                            == rep["pages_boot"]["swapouts"])
    engine.close()
    (OUT / "capture.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n")
    print("CAPTURE_JSON " + json.dumps({
        "cells": rep["long_cells"],
        "top1_matches_frozen": {c: rep[c]["top1_matches_frozen"]
                                for c in rep["long_cells"]},
        "swapouts_flat": rep["swapouts_flat"],
        "device_stop_reason": rep["device_stop_reason"]}, default=str), flush=True)


if __name__ == "__main__":
    main()

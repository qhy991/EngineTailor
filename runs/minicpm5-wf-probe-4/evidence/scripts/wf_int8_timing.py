#!/usr/bin/env python3
"""Does an int8 MLP program still predict as fast as the fp16 one?

This is the number the whole int8 plan rests on and it has not been measured.
probe-2's 34.25%/31.72% prefill gain was priced with an **fp16** program at
12.45 ms per predict. The residency probes recorded a predict time too, but
only the first one per program -- 56-63 ms, cold -- which is not the steady
state the schedule runs at. Nobody has timed a warm int8 program.

It matters because the dynamic-weight lever died exactly here: expressible,
places on the Neural Engine, more accurate than the const program, and 2.08x
slower per predict, which turned a 34% gain into a 7.6% regression. If int8
costs more per predict than fp16, the memory it saves buys nothing, and that
is knowable now without touching the gate.

Design. Both precisions on the SAME layer's weights, so the only difference is
the quantization; one program each, interleaved A/B/A/B across rounds so drift
and thermal state hit both arms alike; the first predict of each program
discarded as cold. Reports the median and the full sample, not a mean, because
the residency probes already showed one outlier moves a mean a long way.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import probe_common as pc  # noqa: E402

LAYER = int(os.environ.get("WF_LAYER", "20"))
ROUNDS = int(os.environ.get("WF_ROUNDS", "12"))
PER_ROUND = int(os.environ.get("WF_PER_ROUND", "5"))
OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-timing"))


def build(arm, w16):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from ane_fit_numerics import build_program
    m = build_program(pc.PAD, 8, 8, w16)
    if arm == "fp16":
        return m
    # Same config the residency and numerics arms used.
    cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    return cto.linear_quantize_weights(m, config=cfg)


def main():
    import coremltools as ct
    import coremltools.models.utils as ctu
    from coremltools.models import CompiledMLModel
    import shutil

    OUT.mkdir(parents=True, exist_ok=True)
    cache = pc.cache_root(); cache.mkdir(parents=True, exist_ok=True)
    wbits = pc.load_layer_weights_bf16_bits(LAYER)
    w16 = {k: pc.bf16_bits_to_fp16(v) for k, v in wbits.items()}
    feed = {"x": np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)}

    host0 = pc.host_state()
    models, meta = {}, {}
    for arm in ("fp16", "int8"):
        pkg = cache / f"tim-{arm}-L{LAYER:02d}-T{pc.PAD}.mlpackage"
        compiled = pkg.with_suffix(".mlmodelc")
        if not compiled.exists():
            m = build(arm, w16)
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
            del m
        meta[arm] = {"compiled_bytes": pc.dir_bytes(compiled)}
        models[arm] = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        models[arm].predict(feed)          # discard the cold predict
        print(json.dumps({"arm": arm, **meta[arm]}), flush=True)

    # A quantizer that silently no-ops would make the arms identical and the
    # timing comparison vacuous; compiled size is the cheap check.
    if meta["int8"]["compiled_bytes"] >= meta["fp16"]["compiled_bytes"]:
        raise SystemExit(f"int8 program is not smaller: {meta}")

    samples = {"fp16": [], "int8": []}
    for rnd in range(ROUNDS):
        # Rotate which arm goes first so an ordering effect cannot favour one.
        order = ("fp16", "int8") if rnd % 2 == 0 else ("int8", "fp16")
        for arm in order:
            for _ in range(PER_ROUND):
                t = time.perf_counter()
                models[arm].predict(feed)
                samples[arm].append((time.perf_counter() - t) * 1e3)
        print(json.dumps({"round": rnd,
                          "fp16_med": round(statistics.median(samples["fp16"]), 2),
                          "int8_med": round(statistics.median(samples["int8"]), 2)}), flush=True)

    rep = {"layer": LAYER, "rounds": ROUNDS, "per_round": PER_ROUND,
           "host_start": host0, "host_end": pc.host_state()}
    for arm in ("fp16", "int8"):
        s = sorted(samples[arm])
        rep[arm] = {**meta[arm], "n": len(s),
                    "median_ms": round(statistics.median(s), 3),
                    "p10_ms": round(s[len(s) // 10], 3),
                    "p90_ms": round(s[9 * len(s) // 10], 3),
                    "min_ms": round(s[0], 3), "max_ms": round(s[-1], 3),
                    "samples_ms": [round(v, 2) for v in samples[arm]]}
    rep["int8_over_fp16"] = round(rep["int8"]["median_ms"] / rep["fp16"]["median_ms"], 4)
    # Carry into probe-2's measured schedule, both long cells.
    rep["schedule"] = {}
    for cell, ane, wf, full in (("retrieve-en-exception", 1033.3, 1749.7, 2661.2),
                                ("retrieve-zh-exception", 1058.3, 1811.0, 2652.5)):
        new_ane = ane * rep["int8_over_fp16"]
        new_wf = wf + (new_ane - ane)
        rep["schedule"][cell] = {
            "ane_ms_fp16": ane, "ane_ms_int8": round(new_ane, 1),
            "prefill_ms_fp16": wf, "prefill_ms_int8": round(new_wf, 1),
            "production_ms": full,
            "gain_pct_fp16": round(100 * (wf - full) / full, 2),
            "gain_pct_int8": round(100 * (new_wf - full) / full, 2)}
    rep["device_stop"] = pc.device_stop_reason(host0, rep["host_end"])
    (OUT / "timing.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print("TIMING_JSON " + json.dumps(
        {k: v for k, v in rep.items() if k not in ("host_start", "host_end")},
        default=str), flush=True)


if __name__ == "__main__":
    main()

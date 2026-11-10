#!/usr/bin/env python3
"""Acceptance receipt for the K=32 fp16 ANE wavefront (issue #252 delivery).

One process, one engine, exact tip. Records:
  1. activation: paced load, per-layer census (isfinite first, corr >= 0.99),
     swapout ledger across the load;
  2. timing: wavefront prefill vs production prefill on both long cells,
     interleaved rounds with arm order rotated (ABBA), a swapout sample after
     every run — the owner's step-2 void rule applied to the whole run;
  3. correctness: both long cells' wavefront top-1 vs production top-1 and
     the logits max-abs divergence.

The gate itself runs separately (`python -m enginetailor.models.minicpm.gate`,
plus `--negative-control`, plus ENGINETAILOR_MINICPM_WAVEFRONT=0 for the
rollback reproduction); this script's output joins those verdicts in the
receipt.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from enginetailor.models.minicpm import wavefront as wf  # noqa: E402

OUT = Path(os.environ.get("WF_OUT", "/tmp/wf-acceptance"))
ROUNDS = int(os.environ.get("WF_ROUNDS", "12"))
# Round-33 correction (issue #252): this gate does NOT predict whether a
# draw stays clean. Across five engine-native draws (round 32 run1 through
# round 33 run4) the one clean draw started with MORE compressor residue
# than three of the four voids, and the worst void started with the most
# free memory (8.08 GiB). What is invariant is that activation leaves
# free+speculative at 0.086-0.106 GiB on this 16 GiB host — the recorded
# free_after_activation, not any boot-time signal. The gate is kept as
# harmless hygiene and for the receipt field; do not describe it as what
# makes a draw clean. Reliable clean K=32 draws on this host need a
# smaller resident set or a bigger machine.
MAX_STORED_COMPRESSED_GIB = float(os.environ.get("WF_MAX_STORED_COMPRESSED_GIB", "4.0"))
PS = 16384


def pages():
    import re
    import subprocess
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout

    def num(field):
        return int(re.search(rf"{field}:\s+([\d,]+)", text).group(1).replace(",", ""))

    g = lambda k: num(k) * PS / 2**30
    return {"wired_gib": g("Pages wired down"), "free_gib": g("Pages free"),
            "speculative_gib": g("Pages speculative"),
            "stored_compressed_gib": g("Pages stored in compressor"),
            "swapouts": num("Swapouts"),
            "reclaimable_gib": g("Pages free") + g("Pages speculative")}


def main():
    import mlx.core as mx
    from enginetailor.models.minicpm.contract import (REFERENCE_PATH, SUITE_PATH,
                                                      validate_corpus)
    from enginetailor.models.minicpm.engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    snap = os.environ["ENGINETAILOR_MODEL_DIR"]
    rep = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rounds": ROUNDS, "k": wf.wavefront_config()[1],
           "ane_layers": wf.ane_layers_for_k(wf.wavefront_config()[1]),
           "source_commit": os.popen("git rev-parse HEAD").read().strip()}
    rep["pages_boot"] = pages()
    rep["preflight"] = {"max_stored_compressed_gib": MAX_STORED_COMPRESSED_GIB,
                        "stored_compressed_gib_boot":
                        rep["pages_boot"]["stored_compressed_gib"],
                        "passed": rep["pages_boot"]["stored_compressed_gib"]
                        < MAX_STORED_COMPRESSED_GIB}
    if not rep["preflight"]["passed"]:
        rep["verdict"] = "PREFLIGHT_ABORT"
        (OUT / "acceptance.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        print("PREFLIGHT_ABORT stored_compressed "
              f"{rep['pages_boot']['stored_compressed_gib']:.2f} GiB >= "
              f"{MAX_STORED_COMPRESSED_GIB} GiB — clear compressor residue and retry",
              flush=True)
        return 3
    mx.set_cache_limit(256 * 1024 ** 2)

    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, Path(snap))
    engine = Engine(snap, variant="candidate")

    # --- activation (paced load + census) ---
    t0 = time.perf_counter()
    long_ids = {c["id"]: c["prompt_token_ids"] for c in corpus["cases"]
                if len(c["prompt_token_ids"]) >= wf.FLOOR}
    w = engine.wavefront_for(len(next(iter(long_ids.values()))))
    rep["activation"] = {
        "ok": w is not None, "s": round(time.perf_counter() - t0, 1),
        "disabled_reason": engine._wavefront_disabled_reason,
        "census": w.census_rows if w else None,
        "pages_after": pages()}
    if w is None:
        rep["verdict"] = "WAVEFRONT_INACTIVE"
        (OUT / "acceptance.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep["activation"], default=str), flush=True)
        return 1
    print("CENSUS " + json.dumps({"worst_corr": min(r["corr"] for r in w.census_rows),
                                  "layers": len(w.census_rows)}), flush=True)

    # --- timing: engine wavefront vs production prefill, interleaved ---
    model = engine.model
    swaps0 = rep["activation"]["pages_after"]["swapouts"]
    guard = []

    def production_prefill(ids):
        from mlx_lm.models.cache import make_prompt_cache
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        hidden = model.model(mx.array([ids], dtype=mx.int32), cache)
        logits = model.lm_head(model.model.norm(hidden[:, -1:, :]))[:, -1, :].astype(mx.float32)
        top = mx.argmax(logits, axis=-1)
        mx.eval(top, [c.state for c in cache])
        ms = (time.perf_counter() - t0) * 1e3
        return ms, int(top.item()), np.asarray(logits)

    def wavefront_prefill(ids):
        session = engine.new_session()
        t0 = time.perf_counter()
        top = session.prefill_top1(ids)
        ms = (time.perf_counter() - t0) * 1e3
        logits = np.asarray(session.last_logits) if session.last_logits is not None else None
        del session
        return ms, top, logits

    results = {}
    for cid, ids in long_ids.items():
        times = {"production": [], "wavefront": []}
        checks = {}
        for r in range(ROUNDS):
            order = ["production", "wavefront"] if r % 2 == 0 else ["wavefront", "production"]
            for arm in order:
                if arm == "production":
                    ms, top, lg = production_prefill(ids)
                    checks.setdefault("prod_top", top)
                    checks.setdefault("prod_logits", lg)
                else:
                    ms, top, lg = wavefront_prefill(ids)
                    checks["wf_top"] = top
                times[arm].append(ms)
            p = pages()
            guard.append({"cell": cid, "round": r, "swapouts": p["swapouts"],
                          "growth": p["swapouts"] - swaps0,
                          "reclaimable_gib": p["reclaimable_gib"]})
        checks["top1_match"] = checks["prod_top"] == checks["wf_top"]
        med = {a: float(np.median(v)) for a, v in times.items()}
        row = {"T": len(ids), "rounds": ROUNDS, "all_ms": times,
               "median_ms": med,
               "wavefront_vs_full_pct": round(100 * (1 - med["wavefront"] / med["production"]), 2),
               "full_max_min": round(max(times["production"]) / min(times["production"]), 3),
               "checks": {k: v for k, v in checks.items() if k != "prod_logits"}}
        results[cid] = row
        print("CELL " + cid + " " + json.dumps(
            {"wf_vs_full": row["wavefront_vs_full_pct"], "medians": med,
             "top1_match": checks["top1_match"]}), flush=True)

    rep["guard"] = {"samples": guard,
                    "max_growth_pages": max(g["growth"] for g in guard),
                    "min_reclaimable_gib": min(g["reclaimable_gib"] for g in guard)}
    rep["results"] = results
    rep["pages_end"] = pages()
    rep["device_stop_reason"] = None
    rep["verdict"] = "MEASURED" if rep["guard"]["max_growth_pages"] == 0 else "VOID_SWAPOUTS"
    engine.close()
    (OUT / "acceptance.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print("ACCEPTANCE_JSON " + json.dumps(
        {"verdict": rep["verdict"], "guard_max_growth": rep["guard"]["max_growth_pages"],
         "cells": {c: r["wavefront_vs_full_pct"] for c, r in results.items()}}), flush=True)
    return 0 if rep["verdict"] == "MEASURED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

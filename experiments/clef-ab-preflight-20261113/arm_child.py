"""One A/B arm of the Clef 68.5% ANE-share A/B, engine-native.

A fresh direct-file child is started for every arm so no other arm's model or
Python state is resident.  The child:

  * materialises only the cases named in ``--inputs`` (the driver's selected
    set, so the 5-short subset is a real subset rather than a filter after the
    fact);
  * times every share build by phase (load vs first request) so a missing ANE
    cache package is visible as a build bill, not as a silent load-time change;
  * runs one pre-pass over every case, then two warmups and one timed request
    per case; the timing guard counts only swapouts inside the measured
    request windows;
  * validates probabilities on every request and records the (int8, fp16)
    share and the real prefill token count per sample;
  * prints phase lines and a heartbeat so the parent can distinguish a slow
    load from a stalled child.

The frozen-input binding and frozen-stock probability comparison of
``bench.paired`` are not run: the m4 campaign data root is absent on this host.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import pages, write_json   # noqa: E402


def _start_heartbeat(interval_s):
    """Print a heartbeat line every ``interval_s``; return a stop function."""
    if interval_s <= 0:
        return lambda: None
    stop = threading.Event()
    started = time.monotonic()

    def loop():
        while not stop.wait(interval_s):
            print(f"HEARTBEAT {time.monotonic() - started:.0f}s", flush=True)

    thread = threading.Thread(target=loop, name="arm-heartbeat", daemon=True)
    thread.start()

    def finish():
        stop.set()
        thread.join(timeout=1.0)

    return finish


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heartbeat-s", type=float, default=0.0,
                        help="heartbeat cadence in seconds; 0 disables it")
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    finish_heartbeat = _start_heartbeat(args.heartbeat_s / 2.0)

    try:
        sys.path.insert(0, str(checkout))
        from enginetailor.models.clef_flash import engine, m4_mlp_frontier as m4a012
        from enginetailor.models.clef_flash.contract import validate_probabilities
        from enginetailor.models.clef_flash.run import predict
        import mlx.core as mx

        if Path(engine.__file__).resolve().parent != checkout / "enginetailor/models/clef_flash":
            raise ValueError("benchmark imported another checkout's engine")
        if Path(m4a012.__file__).resolve().parent != checkout / "enginetailor/models/clef_flash":
            raise ValueError("benchmark imported another checkout's frontier")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout,
                                         text=True).strip()
        print(f"ARM START checkout={checkout} commit={commit}", flush=True)

        # Attribute every share build (load phase and lazy phase alike).  The
        # pristine baseline has no _mlp_runner/share helpers, so both are optional.
        builds = []
        original_runner = getattr(m4a012, "_mlp_runner", None)
        process_started = time.perf_counter()
        state = {"request_started": False}

        if original_runner is not None:
            def timed_runner(mlp, int8_count, fp16_count):
                started = time.perf_counter()
                runner = original_runner(mlp, int8_count, fp16_count)
                builds.append({"share": [int8_count, fp16_count],
                               "seconds": time.perf_counter() - started,
                               "phase": "request" if state["request_started"] else "load",
                               "at_s": time.perf_counter() - process_started})
                return runner

            m4a012._mlp_runner = timed_runner

        def share_used(tokens):
            chooser = getattr(m4a012, "_share_for_tokens", None)
            return list(chooser(tokens)) if chooser else [m4a012._ANE_INT8, m4a012._ANE_FP16]

        inputs = json.loads(args.inputs.read_text())
        if not inputs:
            raise ValueError("--inputs selected no cases")
        boot = pages()
        t0 = time.perf_counter()
        print(f"LOAD START cases={len(inputs)}", flush=True)
        model, identity = engine.load(os.environ["ENGINETAILOR_MODEL_DIR"])
        load_s = time.perf_counter() - t0
        after_load = pages()
        load_builds = list(builds)
        print(f"LOAD DONE {load_s:.1f}s load_build_s="
              f"{sum(b['seconds'] for b in load_builds):.2f}", flush=True)

        # First touch of the working set, once per case, before anything is timed.
        # For a lazy share this is also where a long-share program is built; its
        # bill is recorded as a `request` build.
        prepass = []
        state["request_started"] = True
        for case in inputs:
            started = time.perf_counter()
            result = predict(model, case["record"])
            mx.synchronize()
            ms = (time.perf_counter() - started) * 1e3
            validate_probabilities(case["record"], result["probabilities"])
            tokens = len(result["encoded"]["input_ids"])
            prepass.append({"id": case["id"], "stratum": case["stratum"], "tokens": tokens,
                            "share_used": share_used(tokens), "milliseconds": ms})
        after_prepass = pages()
        print(f"PREPASS DONE swapout_growth="
              f"{after_prepass['swapouts'] - after_load['swapouts']}", flush=True)

        results = []
        for case in inputs:
            record = case["record"]
            for _ in range(2):
                probabilities = predict(model, record)["probabilities"]
                mx.synchronize()
                validate_probabilities(record, probabilities)
            mx.reset_peak_memory()
            mx.synchronize()
            before = pages()
            started = time.perf_counter_ns()
            result = predict(model, record)
            mx.synchronize()
            milliseconds = (time.perf_counter_ns() - started) / 1e6
            after = pages()
            validate_probabilities(record, result["probabilities"])
            tokens = len(result["encoded"]["input_ids"])
            results.append({"id": case["id"], "stratum": case["stratum"], "tokens": tokens,
                            "share_used": share_used(tokens),
                            "milliseconds": milliseconds,
                            "timed_swapout_delta": after["swapouts"] - before["swapouts"],
                            "probabilities": result["probabilities"],
                            "peak": mx.get_peak_memory(),
                            "active": mx.get_active_memory(),
                            "cache": mx.get_cache_memory()})
            print("MEASURED", case["id"], tokens, results[-1]["share_used"],
                  round(milliseconds, 1), "+%d" % results[-1]["timed_swapout_delta"],
                  flush=True)
        end = pages()
        geomean = math.exp(statistics.mean(math.log(r["milliseconds"]) for r in results))
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = usage if sys.platform == "darwin" else usage * 1024
        write_json(args.output.resolve(),
                   {"source_commit": commit, "load_s": round(load_s, 1),
                    "dispatch_active": bool(getattr(m4a012, "dispatch_active", lambda: False)()),
                    "dispatch_prebuild": bool(getattr(m4a012, "_DISPATCH_PREBUILD", False)),
                    "fixed_share": {"int8": m4a012._ANE_INT8, "fp16": m4a012._ANE_FP16},
                    "shares_built": sorted({tuple(b["share"]) for b in builds}),
                    "builds": builds,
                    "load_build_seconds": round(sum(b["seconds"] for b in load_builds), 2),
                    "lazy_build_seconds": round(sum(b["seconds"] for b in builds
                                                    if b["phase"] == "request"), 2),
                    "lazy_build_count": sum(1 for b in builds if b["phase"] == "request"),
                    "prepass": prepass,
                    "samples": results, "geomean_ms": geomean,
                    "pages": {"boot": boot, "after_load": after_load,
                              "after_prepass": after_prepass, "end": end},
                    "timing_guard_window": "sum of per-timed-request host swapout deltas",
                    "timing_guard_swapout_growth": sum(r["timed_swapout_delta"] for r in results),
                    "prepass_swapout_growth": after_prepass["swapouts"] - after_load["swapouts"],
                    "whole_run_swapout_growth": end["swapouts"] - after_load["swapouts"],
                    "process_max_rss_bytes": rss_bytes,
                    "process_max_rss_gib": round(rss_bytes / 2 ** 30, 3),
                    "frozen_input_binding": "not_run: m4 campaign data root absent on this host",
                    "runtime_identity": identity,
                    "selected_case_ids": [c["id"] for c in inputs]})
    finally:
        finish_heartbeat()


if __name__ == "__main__":
    main()

"""One real request with explicit stage observations and a CPU operator trace.

The trace is host-side dispatch evidence. It is not an MPS kernel timeline;
Metal Instruments is needed to explain individual device kernels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .collect import write_case
from .contract import SCHEMA, add_runtime_args, read_suite, write_json
from .loader import load
from .reference import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--case", default="zh_short")
    parser.add_argument("--path", choices=["reference", "candidate"], default="reference")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    suite = read_suite(args.suite)
    case = next((case for case in suite["cases"] if case["id"] == args.case), None)
    if case is None:
        parser.error("unknown case")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tts, provenance = load(args)
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True, profile_memory=True) as trace:
        wavs, rate, captured = infer(tts, case, suite["generation"], path=args.path)
    record = write_case(out / case["id"], case, wavs, rate, captured)
    trace.export_chrome_trace(str(out / "host-dispatch.json"))
    (out / "host-operators.txt").write_text(trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=50))
    total = record["end_to_end_seconds"]
    write_json(out / "profile.json", {"schema": SCHEMA, "provenance": provenance,
        "case": record, "stage_wall_share": {key: value / total for key, value in record["phase_seconds"].items()},
        "limitations": ["CPU operator trace is not a Metal kernel timeline",
            "Talker phase includes code-predictor scheduling; no separate code-predictor GPU-time claim",
            "Profiler instrumentation adds overhead; use bench for acceptance timing",
            "MPS peak memory counter unavailable; current and driver allocations recorded"]})
    print(f"PROFILE {out}; unqualified diagnostic")


if __name__ == "__main__":
    main()

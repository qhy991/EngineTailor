#!/usr/bin/env python3
"""Trivial signpost emitter used to validate the shim + xctrace capture path.

Runs for ``--seconds`` wall time, emitting one nested span set per simulated
step. It performs no GPU work; its only job is to prove that (a) the dylib
loads, (b) begin/end stay balanced, and (c) xctrace Metal System Trace records
the custom subsystem/category table with parseable intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import timeline_signpost as sp  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None,
                        help="write a small JSON receipt of what was emitted")
    args = parser.parse_args()

    started = time.perf_counter()
    emitted: dict[str, int] = {}
    req = sp.begin("request")
    emitted["request"] = emitted.get("request", 0) + 1
    step = 0
    try:
        while time.perf_counter() - started < args.seconds:
            sid = sp.begin("step", step)
            emitted["step"] = emitted.get("step", 0) + 1
            try:
                for block in range(args.blocks):
                    bids = []
                    for kind in ("block", "attention", "mlp"):
                        bids.append((kind, sp.begin(kind, block)))
                        emitted[kind] = emitted.get(kind, 0) + 1
                    time.sleep(0.0005)
                    for kind, bid in reversed(bids):
                        sp.end(kind, bid)
                eid = sp.begin("eval")
                emitted["eval"] = emitted.get("eval", 0) + 1
                time.sleep(0.001)
                sp.end("eval", eid)
            finally:
                sp.end("step", sid)
            step += 1
            time.sleep(0.01)
    finally:
        sp.end("request", req)

    receipt = {
        "enabled": sp.ENABLED,
        "missing": sp.MISSING,
        "ctypes_calls": sp.CALLS,
        "emitted": emitted,
        "steps": step,
        "seconds": round(time.perf_counter() - started, 4),
        "pid": os.getpid(),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

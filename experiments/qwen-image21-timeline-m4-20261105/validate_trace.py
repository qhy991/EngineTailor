#!/usr/bin/env python3
"""Validate a software-axis Chrome Trace Event file (timeline-method §5).

Checks, in order: UTF-8, JSON shape, event-field schema, lane coverage, exactly
one request anchor, and a duration window consistent with the receipt's process
time. Prints PASS/FAIL and writes a JSON report. Exit code 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REQUIRED_LANES = ("timeline", "host", "gpu")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--process-seconds", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    failures: list[str] = []
    info: dict = {"trace": str(args.trace)}

    try:
        text = args.trace.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        failures.append(f"not valid UTF-8: {exc}")
        text = ""
    except OSError as exc:
        failures.append(f"cannot read: {exc}")
        text = ""

    document = None
    if text:
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            failures.append(f"not parseable JSON: {exc}")

    events = []
    if document is not None:
        if not isinstance(document, dict):
            failures.append("top-level value is not an object")
        else:
            events = document.get("traceEvents")
            if not isinstance(events, list):
                failures.append("traceEvents is missing or not a list")
                events = []

    required_x = ("name", "cat", "pid", "ts", "dur")
    invalid = []
    lanes: dict[str, int] = {}
    anchors = []
    starts = []
    ends = []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            invalid.append((index, "not an object"))
            continue
        cat = event.get("cat")
        if isinstance(cat, str) and cat:
            lanes[cat] = lanes.get(cat, 0) + 1
        phase = event.get("ph")
        if phase == "X":
            missing = [key for key in required_x if key not in event]
            if missing:
                invalid.append((index, f"X missing {missing}"))
                continue
            if not isinstance(event["name"], str) or not event["name"]:
                invalid.append((index, "X name empty/not str"))
            if not isinstance(event["cat"], str) or not event["cat"]:
                invalid.append((index, "X cat empty/not str"))
            if not isinstance(event["pid"], int):
                invalid.append((index, "X pid not int"))
            if not isinstance(event["ts"], (int, float)) or not math.isfinite(event["ts"]):
                invalid.append((index, "X ts not finite number"))
                continue
            if not isinstance(event["dur"], (int, float)) or not math.isfinite(event["dur"]):
                invalid.append((index, "X dur not finite number"))
                continue
            if event["dur"] <= 0:
                invalid.append((index, "X dur <= 0"))
            if not isinstance(event.get("args", {}), dict):
                invalid.append((index, "X args not object"))
            starts.append(event["ts"])
            ends.append(event["ts"] + event["dur"])
            if event["cat"] == "timeline":
                anchors.append(event)
        elif phase == "i":
            for key in ("name", "cat", "pid", "ts"):
                if key not in event:
                    invalid.append((index, f"i missing {key}"))

    if invalid:
        failures.append(f"{len(invalid)} events violate the schema; first: {invalid[:5]}")

    for lane in REQUIRED_LANES:
        if lanes.get(lane, 0) == 0:
            failures.append(f"required lane '{lane}' is empty")
    if not (lanes.get("step", 0) or lanes.get("layer", 0)):
        failures.append("no per-step/per-layer lane ('step' or 'layer')")

    if len(anchors) != 1:
        failures.append(f"expected exactly one timeline request anchor, found {len(anchors)}")
    request = anchors[0] if len(anchors) == 1 else None

    window_us = max(ends) - min(starts) if starts else 0.0
    info.update({
        "events": len(events),
        "lanes": lanes,
        "invalid_count": len(invalid),
        "invalid_first": invalid[:10],
        "anchors": len(anchors),
        "request": ({k: request[k] for k in ("name", "cat", "ts", "dur", "args")}
                     if request else None),
        "window_us": round(window_us, 1),
        "window_ms": round(window_us / 1000.0, 3),
    })

    if args.process_seconds is not None and window_us > 0:
        limit_us = args.process_seconds * 1e6 * 1.05
        info["process_seconds"] = args.process_seconds
        info["process_limit_ms"] = round(limit_us / 1000.0, 3)
        if window_us > limit_us:
            failures.append(
                f"trace window {window_us/1000:.1f} ms exceeds process time "
                f"{args.process_seconds*1000:.1f} ms (with 5% tolerance)")
        if window_us < args.process_seconds * 1e6 * 0.5:
            failures.append(
                f"trace window {window_us/1000:.1f} ms is less than half the process time; "
                "the trace likely starts late")

    info["failures"] = failures
    info["verdict"] = "PASS" if not failures else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

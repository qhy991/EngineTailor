#!/usr/bin/env python3
"""Export and validate ``metal-gpu-intervals`` rows from an xctrace table.

Resolves xctrace's interned ``id``/``ref`` cells in document order, keeps every
row's depth/state/channel/command-buffer fields, and computes the canonical
GPU envelope: depth-0 rows only, union-merged (timeline-method §2.2: never add
depth-1 children to a depth-0 union). Emits:

* ``--out``           : raw rows + integrity statistics;
* ``--depth0-out``    : compact depth-0 rows for metal-profile-report mapping.

The process column is interned across tables; if it does not resolve, the
export was table-scoped and ``process_unresolved`` is reported rather than
silently treated as the target pid.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

N_COLUMNS = 18
# Positional columns of metal-gpu-intervals (schema order).
I_START, I_DUR, I_CH, I_FRAME, I_START_LAT, I_DEPTH, I_LABEL, I_STATE = range(8)
I_CONN, I_COLOR, I_PROC, I_GPU, I_SUBTITLE, I_SURF, I_BYTES = range(8, 15)
I_CMDB, I_ENCODER, I_SUBMISSION = range(15, 18)


def parse_interval(text: str) -> float:
    """Parse an Instruments duration fmt such as '42.09 ms' or '303.04 µs'."""
    text = text.strip().replace(" ", " ")
    match = re.match(r"([0-9.]+)\s*([a-zA-Zµμ]*)", text)
    if not match:
        return 0.0
    value = float(match.group(1))
    unit = match.group(2).lower()
    return value * {"s": 1e9, "ms": 1e6, "us": 1e3, "µs": 1e3,
                    "μs": 1e3, "ns": 1.0}.get(unit, 1.0)


def merge(intervals: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth0-out", type=Path, default=None)
    parser.add_argument("--window-start-ns", type=int, default=None,
                        help="restrict the gap report to this window")
    parser.add_argument("--window-end-ns", type=int, default=None)
    parser.add_argument("--gap-threshold-ms", type=float, default=1.0)
    args = parser.parse_args()

    idmap: dict[str, str] = {}
    rows: list[dict] = []
    row_count = 0
    malformed = 0
    nonnumeric = 0
    process_unresolved = 0
    unresolved_refs = 0
    value_unknown = 0
    start_latency_parsed = 0

    def element_value(elem: ET.Element) -> str:
        """Value of one interned cell: a process cell's pid, else its text."""
        if elem.tag == "process":
            pid_elem = elem.find("pid")
            if pid_elem is not None:
                return element_value(pid_elem)
        if elem.tag == "pid":
            ref = elem.get("ref")
            if ref is not None:
                return idmap.get(ref, "")
        text = (elem.text or "").strip()
        return text if text else (elem.get("fmt") or "").strip()

    def register_tree(elem: ET.Element) -> str:
        """Register every interned id under ``elem`` (post-order) and return its value.

        xctrace nests definitions such as ``<process id="81">`` inside rich
        ``<formatted-label>`` cells, while the process *column* later references
        them. Only a recursive walk sees those definitions.
        """
        for child in list(elem):
            register_tree(child)
        ref = elem.get("ref")
        if ref is not None:
            return idmap.get(ref, "")
        value = element_value(elem)
        cell_id = elem.get("id")
        if cell_id is not None:
            idmap[cell_id] = value
        return value

    def cell_value(elem: ET.Element) -> str:
        nonlocal unresolved_refs
        ref = elem.get("ref")
        if ref is not None:
            if ref not in idmap:
                unresolved_refs += 1
                return ""
            return idmap[ref]
        register_tree(elem)
        return element_value(elem)

    for _, elem in ET.iterparse(args.xml, events=("end",)):
        if elem.tag != "row":
            continue
        row_count += 1
        children = list(elem)
        if len(children) != N_COLUMNS:
            malformed += 1
            elem.clear()
            continue
        values = [cell_value(child) for child in children]
        try:
            start = int(values[I_START])
            duration = int(values[I_DUR])
        except ValueError:
            nonnumeric += 1
            elem.clear()
            continue
        if duration <= 0:
            nonnumeric += 1
            elem.clear()
            continue
        pid = values[I_PROC]
        if not pid:
            process_unresolved += 1
        start_latency = 0
        if values[I_START_LAT]:
            try:
                start_latency = int(values[I_START_LAT])
            except ValueError:
                start_latency = int(round(parse_interval(children[I_START_LAT].get("fmt", ""))))
                start_latency_parsed += 1
        rows.append({
            "start": start,
            "duration": duration,
            "end": start + duration,
            "channel": values[I_CH],
            "frame": values[I_FRAME],
            "start_latency": start_latency,
            "depth": values[I_DEPTH],
            "label": values[I_LABEL],
            "state": values[I_STATE],
            "pid": pid,
            "gpu": values[I_GPU],
            "subtitle": values[I_SUBTITLE],
            "cmdbuffer": values[I_CMDB],
            "encoder": values[I_ENCODER],
            "submission": values[I_SUBMISSION],
        })
        elem.clear()

    if not rows:
        raise SystemExit("no numeric GPU rows parsed")

    depths = Counter(row["depth"] for row in rows)
    states = Counter(row["state"] for row in rows)
    channels = Counter(row["channel"] for row in rows)
    pids = Counter(row["pid"] for row in rows)
    trace_start = min(row["start"] for row in rows)
    trace_end = max(row["end"] for row in rows)

    depth0 = [row for row in rows if row["depth"] == "0"]
    if not depth0:
        raise SystemExit(f"no depth-0 rows; depth distribution: {dict(depths)}")
    envelope = merge([(row["start"], row["end"]) for row in depth0])
    busy_ns = sum(end - start for start, end in envelope)

    window_start = args.window_start_ns if args.window_start_ns is not None else trace_start
    window_end = args.window_end_ns if args.window_end_ns is not None else trace_end
    clipped = [(max(start, window_start), min(end, window_end))
               for start, end in envelope
               if min(end, window_end) > max(start, window_start)]
    clipped = [(start, end) for start, end in clipped if end > start]
    window_ns = max(0, window_end - window_start)
    window_busy_ns = sum(end - start for start, end in clipped)

    gaps = []
    cursor = window_start
    for start, end in clipped:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < window_end:
        gaps.append((cursor, window_end))
    threshold_ns = int(args.gap_threshold_ms * 1e6)
    large_gaps = [{"start": start, "end": end,
                   "ms": round((end - start) / 1e6, 4)}
                  for start, end in gaps if end - start >= threshold_ns]

    cmdbuffers = Counter(row["cmdbuffer"] for row in depth0 if row["cmdbuffer"])

    # Per-process depth-0 envelopes: the device has one union (system GPU busy),
    # but a per-pid split shows whether other processes contended for the GPU.
    per_pid = {}
    for pid in sorted({row["pid"] for row in depth0}):
        pid_rows = [row for row in depth0 if row["pid"] == pid]
        pid_envelope = merge([(row["start"], row["end"]) for row in pid_rows])
        pid_busy = sum(end - start for start, end in pid_envelope)
        per_pid[pid or "(unresolved)"] = {
            "rows": len(pid_rows),
            "envelope_intervals": len(pid_envelope),
            "busy_ns": pid_busy,
            "busy_fraction_of_trace": round(pid_busy / (trace_end - trace_start), 6),
        }

    statistics = {
        "source": str(args.xml),
        "rows_total": row_count,
        "rows_parsed": len(rows),
        "rows_malformed_width": malformed,
        "rows_nonnumeric": nonnumeric,
        "unresolved_refs": unresolved_refs,
        "process_unresolved_rows": process_unresolved,
        "start_latency_from_fmt": start_latency_parsed,
        "value_unknown_columns": value_unknown,
        "depth_distribution": dict(depths),
        "state_distribution": dict(states),
        "channel_distribution": dict(channels),
        "pid_distribution": dict(pids),
        "per_pid_depth0": per_pid,
        "label_nonempty": sum(1 for row in rows if row["label"]),
        "trace_start_ns": trace_start,
        "trace_end_ns": trace_end,
        "trace_span_ms": round((trace_end - trace_start) / 1e6, 3),
        "depth0_rows": len(depth0),
        "depth0_envelope_intervals": len(envelope),
        "depth0_busy_ns": busy_ns,
        "depth0_busy_fraction": round(busy_ns / (trace_end - trace_start), 6),
        "depth1_rows": depths.get("1", 0),
        "all_rows_envelope_intervals": len(merge([(r["start"], r["end"]) for r in rows])),
        "all_rows_busy_ns": sum(e - s for s, e in
                                 merge([(r["start"], r["end"]) for r in rows])),
        "cmdbuffer_count": len(cmdbuffers),
        "window": {"start_ns": window_start, "end_ns": window_end,
                   "ms": round(window_ns / 1e6, 3),
                   "busy_ms": round(window_busy_ns / 1e6, 3),
                   "busy_fraction": round(window_busy_ns / window_ns, 6) if window_ns else None},
        "gaps_over_threshold": len(large_gaps),
        "gap_threshold_ms": args.gap_threshold_ms,
        "gap_sum_ms": round(sum(g["ms"] for g in large_gaps), 4),
        "max_gap_ms": max((g["ms"] for g in large_gaps), default=0.0),
        "gaps": large_gaps,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"statistics": statistics, "rows": rows}, indent=1) + "\n")

    if args.depth0_out:
        args.depth0_out.parent.mkdir(parents=True, exist_ok=True)
        args.depth0_out.write_text(json.dumps({
            "dispatches": [{"name": row["label"] or row["channel"] or "gpu",
                            "start": row["start"], "duration": row["duration"],
                            "channel": row["channel"], "cmdbuffer": row["cmdbuffer"],
                            "encoder": row["encoder"], "submission": row["submission"]}
                           for row in depth0]
        }, indent=1) + "\n")

    print(json.dumps(statistics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

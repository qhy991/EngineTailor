#!/usr/bin/env python3
"""Parse an exported ``os-signpost`` XML table into signpost intervals.

Handles xctrace's interned ``ref`` cells, pairs Begin/End rows by (pid,
identifier), drops attach-mid-interval orphans, validates the subsystem, and
computes the perf_counter <-> trace-clock offset from the emitted ``anchor``
interval so the software and hardware axes can be joined exactly.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

SUBSYSTEM = "com.enginetailor.qwen-image21.timeline"
SUBSYSTEM_ATTR = "com.enginetailor.qwen-image21.timeline"


def raw_text(elem: ET.Element) -> str:
    if elem.text and elem.text.strip():
        return elem.text.strip()
    return (elem.get("fmt") or "").strip()


def _register_tree(elem: ET.Element, idmap: dict[str, str]) -> None:
    """Register every interned id under ``elem`` (post-order).

    xctrace nests ``<process id=...>`` definitions inside the ``<thread>``
    cell, while the process column references them; a flat walk misses those
    definitions and every later ``<process ref=...>`` resolves to nothing.
    """
    for child in list(elem):
        _register_tree(child, idmap)
    if elem.get("ref") is not None:
        return
    pid_elem = elem.find("pid")
    value = raw_text(pid_elem) if pid_elem is not None else raw_text(elem)
    cell_id = elem.get("id")
    if cell_id is not None:
        idmap[cell_id] = value


def parse_args(fmt: str) -> dict:
    """Turn a signpost's formatted metadata (e.g. ``t=11, b=3``) into values."""
    args: dict = {}
    for part in re.split(r"[, ]+", fmt.strip()):
        if not part or "=" not in part:
            continue
        key, _, value = part.partition("=")
        if re.fullmatch(r"-?\d+", value):
            args[key] = int(value)
        else:
            args[key] = value
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchor-perf-begin-ns", type=int, required=True)
    parser.add_argument("--anchor-perf-end-ns", type=int, required=True)
    args = parser.parse_args()

    tree = ET.parse(args.xml)
    root = tree.getroot()
    idmap: dict[str, str] = {}
    rows = 0
    cells: Counter[str] = Counter()
    subsystem_bad = 0
    pid_seen: set[int] = set()
    events: list[dict] = []

    for row in root.iter("row"):
        rows += 1
        record: dict = {}
        for elem in list(row):
            tag = elem.tag
            ref = elem.get("ref")
            if ref is not None:
                value = idmap.get(ref)
                if value is None:
                    value = f"<unresolved:{ref}>"
            else:
                _register_tree(elem, idmap)
                # Process cells carry a nested <pid>; keep the pid as the value.
                pid_elem = elem.find("pid")
                if pid_elem is not None:
                    value = raw_text(pid_elem)
                else:
                    value = raw_text(elem)
                cell_id = elem.get("id")
                if cell_id is not None:
                    idmap[cell_id] = value
            cells[tag] += 1
            record[tag] = value

        time_text = record.get("event-time", "")
        if not re.fullmatch(r"\d+", time_text or ""):
            continue
        try:
            when = int(time_text)
            identifier = int(record.get("os-signpost-identifier", "-1"))
        except ValueError:
            continue
        name = record.get("signpost-name", "")
        kind = record.get("event-type", "")
        pid_text = record.get("process", "")
        try:
            pid = int(pid_text)
        except ValueError:
            pid = -1
        subsystem = record.get("subsystem", "")
        # The Points of Interest export is system-wide: WindowServer and other
        # daemons emit their own os_signposts.  Keep only this experiment's
        # subsystem so `by_name`, pid sets and the integrity gate describe the
        # target, while retaining the skipped-row count as audit evidence.
        # (Ported from the round-5 analysis fix; the count alone is preserved
        # as `subsystem_rows_skipped` for the audit trail.)
        if subsystem and subsystem != SUBSYSTEM_ATTR:
            subsystem_bad += 1
            continue
        pid_seen.add(pid)
        events.append({
            "time_ns": when,
            "kind": kind,
            "identifier": identifier,
            "name": name,
            "pid": pid,
            "args": parse_args(record.get("os-log-metadata", "")),
        })

    # Pair Begin -> End per (pid, identifier); names must agree.
    open_begins: dict[tuple[int, int], dict] = {}
    intervals: list[dict] = []
    unmatched_ends = 0
    repeated_begins = 0
    name_mismatch = 0
    for event in sorted(events, key=lambda e: (e["time_ns"], e["kind"] != "Begin")):
        key = (event["pid"], event["identifier"])
        if event["kind"] == "Begin":
            if key in open_begins:
                repeated_begins += 1
            open_begins[key] = event
        elif event["kind"] == "End":
            begin = open_begins.pop(key, None)
            if begin is None:
                unmatched_ends += 1
                continue
            if begin["name"] != event["name"]:
                name_mismatch += 1
            if event["time_ns"] <= begin["time_ns"]:
                continue
            intervals.append({
                "name": begin["name"],
                "identifier": begin["identifier"],
                "pid": begin["pid"],
                "start_ns": begin["time_ns"],
                "end_ns": event["time_ns"],
                "dur_ms": round((event["time_ns"] - begin["time_ns"]) / 1e6, 4),
                "args": begin["args"],
            })

    intervals.sort(key=lambda row: row["start_ns"])

    # Clock offset from the anchor interval emitted on the perf_counter clock.
    anchors = [row for row in intervals if row["name"] == "anchor"]
    offset_ns = None
    anchor_info = None
    if anchors:
        anchor = anchors[0]
        sp_begin, sp_end = anchor["start_ns"], anchor["end_ns"]
        perf_begin, perf_end = args.anchor_perf_begin_ns, args.anchor_perf_end_ns
        offset_ns = int(round(((sp_begin - perf_begin) + (sp_end - perf_end)) / 2))
        anchor_info = {
            "trace_begin_ns": sp_begin, "trace_end_ns": sp_end,
            "perf_begin_ns": perf_begin, "perf_end_ns": perf_end,
            "offset_perf_to_trace_ns": offset_ns,
            "drift_check_us": round(((sp_end - sp_begin) - (perf_end - perf_begin)) / 1e3, 3),
        }
        for row in intervals:
            row["start_perf_ns"] = row["start_ns"] - offset_ns
            row["end_perf_ns"] = row["end_ns"] - offset_ns

    by_name: Counter[str] = Counter(row["name"] for row in intervals)
    result = {
        "source": str(args.xml),
        "rows": rows,
        "pids": sorted(pid_seen),
        "subsystem": SUBSYSTEM,
        "subsystem_mismatches": subsystem_bad,
        "subsystem_rows_skipped": subsystem_bad,
        "events": len(events),
        "intervals": len(intervals),
        "unmatched_ends": unmatched_ends,
        "unmatched_begins": len(open_begins),
        "repeated_begins": repeated_begins,
        "name_mismatches": name_mismatch,
        "anchor": anchor_info,
        "by_name": dict(by_name),
        "intervals": intervals,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "intervals"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

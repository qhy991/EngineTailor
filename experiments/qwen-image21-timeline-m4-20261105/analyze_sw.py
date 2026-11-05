#!/usr/bin/env python3
"""Summarize the software axis (Chrome trace + receipt) into one JSON.

Reports lane totals, named phase sums, the 40-step series (host enqueue, eval
drain, MLX peak, RSS) with dispersion statistics, and the memory/pager series.
All host spans are wall-clock observation, not GPU execution; the receipt's
signpost/hardware data is the execution-side companion.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

PHASE_NAMES = [
    "imports", "model_load", "projection_pack_enter", "projection_pack_exit",
    "text_cache", "generate_image", "latent_create", "prompt_encode",
    "eval", "vae_decode", "to_image", "save",
]


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    result = {
        "count": len(values),
        "sum": round(sum(values), 4),
        "min": round(ordered[0], 4),
        "median": round(statistics.median(values), 4),
        "mean": round(statistics.mean(values), 4),
        "max": round(ordered[-1], 4),
    }
    if len(values) > 1:
        stdev = statistics.pstdev(values)
        result["pstdev"] = round(stdev, 4)
        mean = statistics.mean(values)
        result["cv"] = round(stdev / mean, 5) if mean else None
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    document = json.loads(args.trace.read_text())
    events = document.get("traceEvents", [])
    receipt = json.loads(args.receipt.read_text())

    lanes: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    step_events = []
    for event in events:
        if event.get("ph") != "X":
            continue
        dur_ms = event["dur"] / 1000.0
        cat = event.get("cat", "")
        lane = lanes.setdefault(cat, {"count": 0, "sum_ms": 0.0, "durations_ms": []})
        lane["count"] += 1
        lane["sum_ms"] += dur_ms
        lane["durations_ms"].append(dur_ms)
        name = event.get("name", "")
        entry = by_name.setdefault(name, {"cat": cat, "count": 0, "sum_ms": 0.0,
                                           "durations_ms": []})
        entry["count"] += 1
        entry["sum_ms"] += dur_ms
        entry["durations_ms"].append(dur_ms)
        if cat == "step":
            step_events.append({"t": int(event.get("args", {}).get("t", -1)),
                                "host_ms": dur_ms})

    for lane in lanes.values():
        lane["stats_ms"] = stats(lane.pop("durations_ms"))
        lane["sum_ms"] = round(lane["sum_ms"], 4)
    for entry in by_name.values():
        entry["stats_ms"] = stats(entry.pop("durations_ms"))
        entry["sum_ms"] = round(entry["sum_ms"], 4)

    step_events.sort(key=lambda row: row["t"])
    per_step = {int(row["t"]): dict(row) for row in receipt.get("per_step", [])}
    merged_steps = []
    for t in range(int(receipt.get("settings", {}).get("steps", 40))):
        row = per_step.get(t, {})
        host = next((s["host_ms"] for s in step_events if s["t"] == t), None)
        merged_steps.append({
            "t": t,
            "host_ms": row.get("host_ms", host),
            "eval_ms": row.get("eval_ms"),
            "peak_bytes": row.get("peak_bytes"),
            "rss_bytes": row.get("rss_bytes"),
        })

    step_host = [s["host_ms"] for s in merged_steps if s["host_ms"] is not None]
    step_eval = [s["eval_ms"] for s in merged_steps if s["eval_ms"] is not None]
    step_total = [h + (e or 0.0) for h, e in
                  ((s["host_ms"] or 0.0, s["eval_ms"]) for s in merged_steps)]
    peaks = [s["peak_bytes"] for s in merged_steps if s["peak_bytes"]]
    rsses = [s["rss_bytes"] for s in merged_steps if s["rss_bytes"]]

    rss_series = receipt.get("rss_series", [])
    rss_values = [row["rss"] for row in rss_series if row.get("rss")]
    vm_before = receipt.get("vm_stat_before", {})
    vm_after = receipt.get("vm_stat_after", {})
    pager_delta = {}
    for key in sorted(set(vm_before) | set(vm_after)):
        delta = vm_after.get(key, 0) - vm_before.get(key, 0)
        if delta:
            pager_delta[key] = delta

    summary = {
        "case": receipt.get("case"),
        "trace_events": len(events),
        "lanes_ms": lanes,
        "phases_ms": {name: by_name[name] for name in PHASE_NAMES if name in by_name},
        "eval": by_name.get("eval"),
        "step": {
            "host_ms": stats(step_host),
            "eval_ms": stats(step_eval),
            "total_ms": stats(step_total),
            "steps": merged_steps,
        },
        "memory": {
            "mlx_peak_bytes": receipt.get("mlx_peak_bytes"),
            "max_rss_bytes": receipt.get("max_rss_bytes"),
            "final_rss_bytes": receipt.get("final_rss_bytes"),
            "per_step_peak_bytes": stats([float(v) for v in peaks]),
            "per_step_rss_bytes": stats([float(v) for v in rsses]),
            "rss_series_count": len(rss_series),
            "rss_series_bytes": stats([float(v) for v in rss_values]),
            "rss_first_bytes": rss_values[0] if rss_values else None,
            "rss_last_bytes": rss_values[-1] if rss_values else None,
        },
        "coupling": {
            "swap_mb_delta": round(receipt.get("swap_mb_after", 0.0)
                                    - receipt.get("swap_mb_before", 0.0), 2),
            "pager_delta": pager_delta,
        },
        "headline_seconds": {
            key: receipt.get(key) for key in (
                "import_seconds", "load_seconds", "projection_pack_seconds",
                "text_cache_seconds", "generate_seconds", "step_host_seconds",
                "eval_seconds", "prompt_encode_seconds", "vae_seconds",
                "to_image_seconds", "save_seconds", "process_seconds",
            )
        },
        "signposts": {
            "enabled": receipt.get("signposts", {}).get("enabled"),
            "ctypes_calls": receipt.get("signpost_ctypes_calls"),
        },
    }

    # Annotate totals that exceed the request window: host spans nest, so lane
    # sums are not additive across lanes. Keep them separate on purpose.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("case", "headline_seconds",
                                               "signposts", "coupling")}, indent=2))
    print("step host:", summary["step"]["host_ms"])
    print("step eval:", summary["step"]["eval_ms"])
    print("step total:", summary["step"]["total_ms"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

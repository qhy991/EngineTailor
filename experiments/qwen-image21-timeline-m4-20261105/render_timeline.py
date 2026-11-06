#!/usr/bin/env python3
"""Render the mandated before/after timeline PNG (delivery rule, issue #172).

Three lane families on one clock (the trace clock):

* **host operator bars** — Chrome software-axis spans converted to the trace
  clock through the request anchor;
* **ANE intervals** — signpost intervals whose name contains ``ane`` (this
  workload is GPU-only, so the lane carries an explicit "not selected" note;
  absence is never rendered as "ANE idle");
* **GPU command-buffer bars** — depth-0 ``metal-gpu-intervals`` rows grouped by
  command buffer.

The same recorder produces the before and after PNGs; by default the script
refuses to draw when the request window or anchor is missing so a mismatched
pair cannot look comparable. ``--capture-secs`` is the single documented
exception: for a recording whose window ends before the request End signpost
it draws a fixed process-relative slice from the anchor and labels the PNG
"[PARTIAL CAPTURE]", so a partial after can be compared against the same
slice of the before without pretending the request completed inside the
recording.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HOST_COLORS = {
    "imports": "#8c8c8c",
    "model_load": "#6b7280",
    "prompt_encode": "#7c3aed",
    "text_cache": "#a855f7",
    "generate_image": "#d1d5db",
    "latent_create": "#0ea5e9",
    "projection_pack": "#14b8a6",
    "denoise_step": "#22c55e",
    "eval": "#f59e0b",
    "block": "#3b82f6",
    "attention": "#ec4899",
    "mlp": "#f97316",
    "final_norm": "#eab308",
    "proj_head": "#ef4444",
    "vae_decode": "#06b6d4",
    "to_image": "#10b981",
    "save": "#64748b",
}
DEFAULT_COLOR = "#94a3b8"


def font(size: int) -> ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def color_for(name: str) -> str:
    prefix = name.split("_")[0]
    if name.startswith("denoise_step"):
        return HOST_COLORS["denoise_step"]
    return HOST_COLORS.get(prefix, DEFAULT_COLOR)


def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sp", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True,
                        help="Chrome trace JSON (software axis)")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Qwen-Image 512x512 dual-axis timeline")
    parser.add_argument("--width", type=int, default=1800)
    parser.add_argument("--capture-secs", type=float, default=None,
                        help="draw only this many seconds from the anchor signpost "
                             "instead of the full request. For partial captures "
                             "whose request End signpost lies outside the "
                             "recording window (e.g. a TIME_LIMIT-truncated "
                             "xctrace run): the request signpost is then "
                             "optional and the origin falls back to "
                             "receipt.trace_origin_perf_ns. Default: full request.")
    args = parser.parse_args()

    sp = json.loads(args.sp.read_text())
    gpu_doc = json.loads(args.gpu.read_text())
    gpu_rows = gpu_doc["rows"]
    trace = json.loads(args.trace.read_text()).get("traceEvents", [])
    receipt = json.loads(args.receipt.read_text())

    request = next((row for row in sp.get("intervals", []) if row["name"] == "request"), None)
    anchor = sp.get("anchor")
    if not anchor or anchor.get("offset_perf_to_trace_ns") is None:
        raise SystemExit("anchor signpost missing; refusing to draw a "
                         "timeline without a shared clock")
    offset = anchor["offset_perf_to_trace_ns"]
    request_chrome = next((ev for ev in trace
                            if ev.get("ph") == "X"
                            and str(ev.get("name", "")).startswith("request_")), None)
    if request is not None and request_chrome is not None:
        origin = int(request["start_ns"] - offset - request_chrome["ts"] * 1000)
        origin_source = "request signpost <-> chrome request event"
    elif receipt.get("trace_origin_perf_ns"):
        origin = int(receipt["trace_origin_perf_ns"])
        origin_source = "receipt.trace_origin_perf_ns"
    else:
        raise SystemExit("cannot derive Chrome -> trace origin")

    def chrome_to_trace(ts_us: float) -> int:
        return int(origin + ts_us * 1000 + offset)

    if args.capture_secs is not None:
        if args.capture_secs <= 0:
            raise SystemExit("--capture-secs must be positive")
        win_start = anchor["trace_begin_ns"]
        win_end = win_start + int(args.capture_secs * 1e9)
        partial_capture = True
    else:
        if request is None:
            raise SystemExit("request signpost missing; pass --capture-secs "
                             "for a partial-capture render")
        win_start, win_end = request["start_ns"], request["end_ns"]
        partial_capture = False
    win_ms = (win_end - win_start) / 1e6

    host_events = []
    for ev in trace:
        if ev.get("ph") != "X":
            continue
        start = chrome_to_trace(ev["ts"])
        end = chrome_to_trace(ev["ts"] + ev["dur"])
        if end <= win_start or start >= win_end:
            continue
        host_events.append({"name": ev.get("name", "?"), "cat": ev.get("cat", ""),
                            "start": max(start, win_start), "end": min(end, win_end)})

    ane_intervals = [row for row in sp.get("intervals", [])
                     if "ane" in row["name"].lower()]
    depth0 = [row for row in gpu_rows if row["depth"] == "0"
              and row["end"] > win_start and row["start"] < win_end]
    by_cmdbuffer = defaultdict(list)
    for row in depth0:
        key = row["cmdbuffer"] or f'enc:{row["encoder"] or row["submission"]}'
        by_cmdbuffer[key].append((max(row["start"], win_start),
                                   min(row["end"], win_end)))

    # ---- geometry ------------------------------------------------------------
    width = args.width
    label_w = 230
    plot_x0, plot_x1 = label_w, width - 40
    top = 96
    host_lane_h = 250
    gap = 34
    ane_lane_h = 96
    gpu_lane_h = 250
    bottom_axis = 74
    height = top + host_lane_h + gap + ane_lane_h + gap + gpu_lane_h + bottom_axis

    def x_of(ns: int) -> float:
        return plot_x0 + (ns - win_start) / (win_end - win_start) * (plot_x1 - plot_x0)

    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    title_font = font(24)
    label_font = font(15)
    small_font = font(12)
    tiny_font = font(11)

    draw.text((24, 22), args.title, fill="#0f172a", font=title_font)
    subtitle = (f"case={receipt.get('case')}  window={win_ms:.1f} ms  "
                f"request pid={request.get('pid') if request else 'n/a'}  "
                f"clock={origin_source}"
                + ("  [PARTIAL CAPTURE: axis = anchor + %.0fs]"
                   % args.capture_secs if partial_capture else ""))
    draw.text((24, 56), subtitle, fill="#475569", font=label_font)

    # ---- vertical grid -------------------------------------------------------
    for step in range(11):
        ns = win_start + (win_end - win_start) * step / 10
        x = x_of(ns)
        draw.line([(x, top - 6), (x, height - bottom_axis + 6)], fill="#e2e8f0", width=1)

    # ---- lane 1: host operators ---------------------------------------------
    host_y0 = top
    sub_lanes = [("host / phases", lambda e: e["cat"] in ("host", "timeline")),
                 ("denoise steps", lambda e: e["cat"] == "step"),
                 ("layers (graph trace)", lambda e: e["cat"] == "layer"),
                 ("eval drains (gpu)", lambda e: e["cat"] == "gpu")]
    sub_h = host_lane_h / len(sub_lanes)
    for index, (name, predicate) in enumerate(sub_lanes):
        y0 = host_y0 + index * sub_h
        draw.rectangle([plot_x0, y0, plot_x1, y0 + sub_h - 2], outline="#cbd5e1")
        draw.text((18, y0 + sub_h / 2 - 8), name, fill="#334155", font=label_font)
        for event in host_events:
            if not predicate(event):
                continue
            x0, x1 = x_of(event["start"]), x_of(event["end"])
            if x1 - x0 < 1:
                x1 = x0 + 1
            bar_h = max(3.0, sub_h - 14)
            y = y0 + (sub_h - bar_h) / 2 - 1
            draw.rectangle([x0, y, x1, y + bar_h], fill=color_for(event["name"]))

    # host legend
    legend_x = plot_x0 + 8
    legend_y = host_y0 + 6
    shown = 0
    for name, color in HOST_COLORS.items():
        if shown >= 10:
            break
        if not any(e["name"].startswith(name) for e in host_events):
            continue
        draw.rectangle([legend_x, legend_y, legend_x + 10, legend_y + 10], fill=color)
        draw.text((legend_x + 14, legend_y - 2), name, fill="#334155", font=tiny_font)
        legend_x += 20 + len(name) * 7
        if legend_x > plot_x1 - 120:
            legend_x = plot_x0 + 8
            legend_y += 15
        shown += 1

    # ---- lane 2: ANE ---------------------------------------------------------
    ane_y0 = host_y0 + host_lane_h + gap
    draw.rectangle([plot_x0, ane_y0, plot_x1, ane_y0 + ane_lane_h], outline="#cbd5e1")
    draw.text((18, ane_y0 + ane_lane_h / 2 - 8), "ANE (signposts)", fill="#334155",
              font=label_font)
    if ane_intervals:
        for index, row in enumerate(ane_intervals):
            x0, x1 = x_of(row["start_ns"]), x_of(row["end_ns"])
            y = ane_y0 + 14 + (index % 4) * (ane_lane_h - 24) / 4
            draw.rectangle([x0, y, max(x0 + 1, x1), y + 12], fill="#8b5cf6")
    else:
        draw.text((plot_x0 + 14, ane_y0 + ane_lane_h / 2 - 9),
                  "no ANE spans — GPU-only mflux path (not 'ANE idle'; "
                  "Core AI instrument forbidden)",
                  fill="#7c3aed", font=label_font)
        draw.line([(plot_x0 + 6, ane_y0 + ane_lane_h / 2 + 12),
                   (plot_x1 - 6, ane_y0 + ane_lane_h / 2 + 12)],
                  fill="#c4b5fd", width=2)

    # ---- lane 3: GPU command buffers + occupancy ----------------------------
    gpu_y0 = ane_y0 + ane_lane_h + gap
    draw.rectangle([plot_x0, gpu_y0, plot_x1, gpu_y0 + gpu_lane_h], outline="#cbd5e1")
    draw.text((18, gpu_y0 + 2), "GPU command\nbuffers +\noccupancy",
              fill="#334155", font=label_font)
    buffers = sorted(by_cmdbuffer.items(),
                     key=lambda kv: min(s for s, _ in kv[1]))

    # Row 1: command-buffer starts per 10 ms.  One row per CB is illegible at
    # request scale (28,980 buffers across ~1,530 px), so the bars are bucketed.
    hist_h = 118
    hist_y0 = gpu_y0 + 10
    bucket_ns = 10_000_000
    bucket_count = max(1, int((win_end - win_start) / bucket_ns))
    sorted_rows = sorted(depth0, key=lambda row: row["start"])
    counts = []
    row_index = 0
    for bucket in range(bucket_count):
        bucket_start = win_start + bucket * bucket_ns
        bucket_end = min(bucket_start + bucket_ns, win_end)
        while (row_index < len(sorted_rows)
               and sorted_rows[row_index]["start"] < bucket_start):
            row_index += 1
        probe = row_index
        count = 0
        while probe < len(sorted_rows) and sorted_rows[probe]["start"] < bucket_end:
            count += 1
            probe += 1
        counts.append(count)
    max_count = max(counts) if counts else 1
    plot_w = plot_x1 - plot_x0
    for bucket, count in enumerate(counts):
        x0 = plot_x0 + bucket / bucket_count * plot_w
        x1 = plot_x0 + (bucket + 1) / bucket_count * plot_w
        bar_h = count / max_count * (hist_h - 18)
        draw.rectangle([x0, hist_y0 + hist_h - bar_h, max(x0 + 1, x1),
                        hist_y0 + hist_h], fill="#60a5fa")
    draw.rectangle([plot_x0, hist_y0, plot_x1, hist_y0 + hist_h], outline="#cbd5e1")
    draw.text((plot_x0 + 8, hist_y0 + 4),
              f"command-buffer starts / 10 ms  (max {max_count} in a bucket, "
              f"{len(buffers)} buffers in window)",
              fill="#1e3a8a", font=small_font)

    # Row 2: depth-0 occupancy strips (system union, target process, others).
    strip_h = 26
    strip_gap = 6
    occ_y0 = hist_y0 + hist_h + 8
    if request is not None:
        target_pid_text = str(request.get("pid"))
    else:
        pids = [row.get("pid") for row in depth0 if row.get("pid")]
        target_pid_text = str(max(set(pids), key=pids.count)) if pids else "n/a"
    system_rows = merge([(row["start"], row["end"]) for row in depth0])
    target_rows = merge([(row["start"], row["end"]) for row in depth0
                         if row.get("pid") == target_pid_text])
    other_rows = merge([(row["start"], row["end"]) for row in depth0
                        if row.get("pid") != target_pid_text])
    strips = [("system (depth-0 union)", system_rows, "#2563eb"),
              (f"target pid {target_pid_text}", target_rows, "#16a34a"),
              ("other processes", other_rows, "#f59e0b")]
    for index, (name, rows, color) in enumerate(strips):
        y = occ_y0 + index * (strip_h + strip_gap)
        draw.rectangle([plot_x0, y, plot_x1, y + strip_h],
                       outline="#e2e8f0", fill="#f8fafc")
        for start, end in rows:
            if end <= win_start or start >= win_end:
                continue
            xs = x_of(max(start, win_start))
            xe = x_of(min(end, win_end))
            draw.rectangle([xs, y + 2, max(xs + 1, xe), y + strip_h - 2], fill=color)
        draw.text((18, y + 6), name, fill="#334155", font=tiny_font)

    # ---- bottom axis ---------------------------------------------------------
    axis_y = height - bottom_axis + 18
    draw.line([(plot_x0, axis_y), (plot_x1, axis_y)], fill="#334155", width=1)
    for step in range(11):
        ns = win_start + (win_end - win_start) * step / 10
        x = x_of(ns)
        draw.line([(x, axis_y), (x, axis_y + 6)], fill="#334155", width=1)
        label = f"{(ns - win_start) / 1e6:.0f} ms"
        draw.text((x - 22, axis_y + 9), label, fill="#334155", font=small_font)
    draw.text((plot_x0, axis_y + 32),
              "shared clock: os_signpost anchor (perf_counter ↔ xctrace trace); "
              "host spans are wall-clock observation, GPU bars are execution",
              fill="#64748b", font=tiny_font)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(json.dumps({"out": str(args.out), "size": list(image.size),
                      "window_ms": round(win_ms, 3),
                      "host_events": len(host_events),
                      "ane_intervals": len(ane_intervals),
                      "gpu_depth0_rows": len(depth0),
                      "command_buffers": len(buffers),
                      "cb_starts_max_per_10ms": max_count,
                      "clock": origin_source}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

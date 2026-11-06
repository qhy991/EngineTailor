#!/usr/bin/env python3
"""Cross-validate the software axis against the hardware axis and per-step series.

Joins three clocks into one report:

* Chrome Trace Event spans (perf_counter, software observation);
* ``os_signpost`` intervals (xctrace/trace clock, emitted by the same shim);
* ``metal-gpu-intervals`` depth-0 rows (trace clock, GPU execution).

The ``anchor`` signpost supplies the perf<->trace offset; the request signpost
plus the Chrome request event supply the Chrome<->perf origin. Everything is
then reported in the trace clock so GPU busy can be intersected with software
windows without assuming the two axes are interchangeable.

Outputs one JSON with: integrity gate, request cross-validation, phase GPU
occupancy, the merged depth-0 envelope and gaps, per-step uniformity, shader /
operator attribution, command-buffer tail and submission latency, memory vs
step, and the measurement-coupling counters.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# Frozen 40-step composition-en 512x512 stock reference: the default expected
# RGB, i.e. the strict instrument A/A for a full-length stock capture.
FROZEN_RGB = "dc5154007255f58eb7670fb7ec42068c5c2dcfbe10f61e3d3cdccd23c3d28487"

PHASE_ORDER = ["prompt_encode", "projection_pack", "text_cache", "eval",
               "step", "block", "attention", "mlp", "vae", "to_image",
               "final_norm", "proj_head"]


def phase_name(name: str) -> str:
    """Group a signpost name into the phase key used for occupancy sums."""
    if name.startswith("denoise_step"):
        return "step"
    if name.startswith("mx_eval"):
        return "eval"
    if name.startswith("text_block"):
        return "block"
    if name.startswith("text_attn"):
        return "attention"
    if name.startswith("projection_pack"):
        return "projection_pack"
    for key in ("prompt_encode", "text_cache", "block", "attention", "mlp",
                "vae", "to_image", "final_norm", "proj_head", "request",
                "anchor"):
        if name == key or name.startswith(key + "_"):
            return key
    return name


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(values: list[float], scale: float = 1.0) -> dict:
    if not values:
        return {"count": 0}
    scaled = [v / scale for v in values]
    result = {
        "count": len(scaled),
        "min": round(min(scaled), 4),
        "median": round(statistics.median(scaled), 4),
        "mean": round(statistics.mean(scaled), 4),
        "max": round(max(scaled), 4),
    }
    if len(scaled) > 1:
        stdev = statistics.pstdev(scaled)
        result["pstdev"] = round(stdev, 4)
        result["cv"] = round(stdev / statistics.mean(scaled), 5)
        result["p95"] = round(pct(scaled, 0.95) or 0.0, 4)
    return result


def merge(intervals: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def clipped_busy(envelope: list[list[int]], start: int, end: int) -> int:
    return sum(min(e, end) - max(s, start)
               for s, e in envelope if min(e, end) > max(s, start))


def envelope_intersection(left: list[list[int]], right: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            out.append([start, end])
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return out


def intersect_length(intervals: list[tuple[int, int]], start: int, end: int) -> int:
    return sum(min(e, end) - max(s, start)
               for s, e in intervals if min(e, end) > max(s, start))


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return round(num / den, 5) if den else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sw", type=Path, required=True,
                        help="analyze_sw.py output")
    parser.add_argument("--sp", type=Path, required=True,
                        help="parse_signposts.py output")
    parser.add_argument("--gpu", type=Path, required=True,
                        help="export_gpu.py output (statistics + rows)")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--trace", type=Path, default=None,
                        help="Chrome trace JSON, for clock origin derivation")
    parser.add_argument("--shaders", type=Path, default=None)
    parser.add_argument("--breakdown", type=Path, default=None,
                        help="prior isolated operator breakdown (diagnostic)")
    parser.add_argument("--run-log", type=Path, default=None,
                        help="outer run log containing xctrace/target exit codes")
    parser.add_argument("--expected-rgb", default=FROZEN_RGB,
                        help="RGB hash the instrument must reproduce (A/A gate). "
                             "Defaults to the frozen 40-step stock reference; a "
                             "short structure capture or a numerically-changing "
                             "candidate passes its own expected hash here so the "
                             "integrity gate still tests instrument transparency.")
    parser.add_argument("--window-trace-ns", nargs=2, type=int,
                        metavar=("START", "END"), default=None,
                        help="override the request window with explicit "
                             "trace-clock bounds (ns). For partial captures "
                             "whose request End signpost lies outside the "
                             "recording window: the request signpost is then "
                             "optional and the Chrome generate window is "
                             "clipped to these bounds; the output records "
                             "window_source=override and partial_window=true. "
                             "Default: derive the window from the request signpost.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sw = json.loads(args.sw.read_text())
    sp = json.loads(args.sp.read_text())
    gpu_doc = json.loads(args.gpu.read_text())
    gpu_stats = gpu_doc["statistics"]
    gpu_rows = gpu_doc["rows"]
    receipt = json.loads(args.receipt.read_text())

    intervals = sp.get("intervals", [])
    if not intervals:
        raise SystemExit("no signpost intervals")
    offset = (sp.get("anchor") or {}).get("offset_perf_to_trace_ns")
    if offset is None:
        raise SystemExit("anchor signpost missing; cannot join clocks")

    # ---- Chrome <-> trace clock origin --------------------------------------
    chrome_events = []
    if args.trace and args.trace.exists():
        chrome_events = json.loads(args.trace.read_text()).get("traceEvents", [])
    origin_perf_ns = receipt.get("trace_origin_perf_ns")
    request_sp = next((row for row in intervals if row["name"] == "request"), None)
    request_chrome = next((ev for ev in chrome_events
                            if ev.get("ph") == "X"
                            and str(ev.get("name", "")).startswith("request_")), None)
    if request_chrome is not None and request_sp is not None:
        derived_origin = int(request_sp["start_ns"] - offset
                             - request_chrome["ts"] * 1000)
        origin_source = "request signpost <-> chrome request event"
    elif origin_perf_ns:
        derived_origin = int(origin_perf_ns)
        origin_source = "receipt.trace_origin_perf_ns"
    else:
        derived_origin = None
        origin_source = "unavailable"

    def chrome_us_to_trace(ts_us: float) -> int | None:
        if derived_origin is None:
            return None
        return int(derived_origin + ts_us * 1000 + offset)

    # ---- GPU envelope and request window ------------------------------------
    depth0_rows = [row for row in gpu_rows if row["depth"] == "0"]
    envelope = merge([(row["start"], row["end"]) for row in depth0_rows])
    if args.window_trace_ns is not None:
        req_start, req_end = args.window_trace_ns
        if req_end <= req_start:
            raise SystemExit("--window-trace-ns END must exceed START")
        window_source = "override (--window-trace-ns)"
        partial_window = True
    else:
        if request_sp is None:
            raise SystemExit("request signpost missing")
        req_start, req_end = request_sp["start_ns"], request_sp["end_ns"]
        window_source = "request signpost"
        partial_window = False
    req_window_ms = (req_end - req_start) / 1e6
    req_busy_ns = clipped_busy(envelope, req_start, req_end)
    req_idle_ns = (req_end - req_start) - req_busy_ns

    # Device union includes every process on the GPU; split it so contention from
    # WindowServer/WebKit is visible instead of being credited to the workload.
    pid_counts = Counter(row["pid"] for row in intervals if row.get("pid", -1) > 0)
    target_pid = pid_counts.most_common(1)[0][0] if pid_counts else None
    target_envelope = (merge([(row["start"], row["end"]) for row in depth0_rows
                              if row["pid"] == str(target_pid)])
                       if target_pid is not None else [])
    other_envelope = (merge([(row["start"], row["end"]) for row in depth0_rows
                             if row["pid"] != str(target_pid)])
                      if target_pid is not None else envelope)
    target_busy_ns = clipped_busy(target_envelope, req_start, req_end)
    other_busy_ns = clipped_busy(other_envelope, req_start, req_end)
    both_ns = clipped_busy(envelope_intersection(target_envelope, other_envelope),
                           req_start, req_end)
    gpu_composition = {
        "target_pid": target_pid,
        "system_busy_ms": round(req_busy_ns / 1e6, 3),
        "target_busy_ms": round(target_busy_ns / 1e6, 3),
        "other_process_busy_ms": round(other_busy_ns / 1e6, 3),
        "both_busy_ms": round(both_ns / 1e6, 3),
        "target_only_ms": round((target_busy_ns - both_ns) / 1e6, 3),
        "other_only_ms": round((other_busy_ns - both_ns) / 1e6, 3),
        "idle_ms": round(req_idle_ns / 1e6, 3),
        "target_busy_pct_of_window": round(target_busy_ns / (req_end - req_start) * 100, 3),
        "other_only_pct_of_window": round((other_busy_ns - both_ns)
                                           / (req_end - req_start) * 100, 3),
    }

    clipped = [(max(s, req_start), min(e, req_end)) for s, e in envelope
               if min(e, req_end) > max(s, req_start)]
    gaps = []
    cursor = req_start
    for start, end in clipped:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < req_end:
        gaps.append((cursor, req_end))
    threshold_ns = int(gpu_stats.get("gap_threshold_ms", 1.0) * 1e6)
    gap_rows = [{"start": start, "end": end, "ms": round((end - start) / 1e6, 4)}
                for start, end in gaps if end - start >= threshold_ns]

    # ---- request cross-validation -------------------------------------------
    generate_chrome = next((ev for ev in chrome_events
                             if ev.get("ph") == "X" and ev.get("name") == "generate_image"),
                            None)
    generate_chrome_ms = (generate_chrome["dur"] / 1000.0) if generate_chrome else None
    cross_validation = {
        "window_source": window_source,
        "partial_window": partial_window,
        "request_window_trace_ms": round(req_window_ms, 3),
        "request_window_chrome_ms": (round(generate_chrome_ms, 3)
                                      if generate_chrome_ms else None),
        "delta_ms": (round(req_window_ms - generate_chrome_ms, 3)
                     if generate_chrome_ms else None),
        "delta_fraction": (round((req_window_ms - generate_chrome_ms)
                                  / generate_chrome_ms, 6)
                           if generate_chrome_ms else None),
        "software_generate_seconds": receipt.get("generate_seconds"),
        "software_process_seconds": receipt.get("process_seconds"),
        "software_eval_sum_seconds": sw.get("eval", {}).get("sum_ms", 0) / 1000.0
        if sw.get("eval") else None,
        "hardware_busy_seconds": round(req_busy_ns / 1e9, 6),
        "hardware_idle_seconds": round(req_idle_ns / 1e9, 6),
        "hardware_busy_fraction": round(req_busy_ns / (req_end - req_start), 6),
        "gpu_composition": gpu_composition,
        "chrome_origin": {"perf_ns": derived_origin, "source": origin_source,
                          "trace_offset_ns": offset},
    }

    # ---- generate window (inference only) -----------------------------------
    # The signpost `request` envelope starts before imports and model load
    # (~2.4 s of CPU-only time), so GPU occupancy is also reported over the
    # `generate_image` stage, which is the optimized workload.
    generate_window = None
    if generate_chrome is not None:
        gen_start = chrome_us_to_trace(generate_chrome["ts"])
        gen_end = chrome_us_to_trace(generate_chrome["ts"] + generate_chrome["dur"])
        if gen_start is not None and gen_end is not None:
            # A partial-capture window can end before the full generate stage;
            # clip so the GPU occupancy is measured only where the recording
            # actually has data (the override window is the authority).
            gen_start = max(gen_start, req_start)
            gen_end = min(gen_end, req_end)
        if gen_start is not None and gen_end is not None and gen_end > gen_start:
            gen_busy = clipped_busy(envelope, gen_start, gen_end)
            gen_clipped = [(max(s, gen_start), min(e, gen_end)) for s, e in envelope
                           if min(e, gen_end) > max(s, gen_start)]
            gen_gaps = []
            gen_cursor = gen_start
            for gap_start, gap_end in gen_clipped:
                if gap_start > gen_cursor:
                    gen_gaps.append((gen_cursor, gap_start))
                gen_cursor = max(gen_cursor, gap_end)
            if gen_cursor < gen_end:
                gen_gaps.append((gen_cursor, gen_end))
            gen_gap_rows = [{"start": s, "end": e, "ms": round((e - s) / 1e6, 4)}
                            for s, e in gen_gaps if e - s >= threshold_ns]

            # 10 ms bucket census: dominant engine per bucket plus exact time
            # shares.  Two-pointer scan keeps this O(buckets + intervals).
            bucket_ns = 10_000_000
            dominant: Counter = Counter()
            bucket_cursor = gen_start
            interval_index = 0
            n_buckets = 0
            while bucket_cursor < gen_end:
                bucket_end = min(bucket_cursor + bucket_ns, gen_end)
                while (interval_index < len(gen_clipped)
                       and gen_clipped[interval_index][1] <= bucket_cursor):
                    interval_index += 1
                bucket_busy = 0
                probe = interval_index
                while probe < len(gen_clipped) and gen_clipped[probe][0] < bucket_end:
                    seg_start, seg_end = gen_clipped[probe]
                    bucket_busy += max(0, min(seg_end, bucket_end)
                                       - max(seg_start, bucket_cursor))
                    probe += 1
                fraction = bucket_busy / (bucket_end - bucket_cursor)
                if fraction >= 0.5:
                    dominant["gpu_only"] += 1
                elif fraction > 0.0:
                    dominant["gpu_only_partial"] += 1
                else:
                    dominant["none"] += 1
                n_buckets += 1
                bucket_cursor = bucket_end

            gen_target = clipped_busy(target_envelope, gen_start, gen_end)
            gen_other = clipped_busy(other_envelope, gen_start, gen_end)
            gen_both = clipped_busy(envelope_intersection(target_envelope, other_envelope),
                                    gen_start, gen_end)
            gen_window_ns = gen_end - gen_start
            generate_window = {
                "start_trace_ns": gen_start, "end_trace_ns": gen_end,
                "window_ms": round(gen_window_ns / 1e6, 3),
                "gpu_busy_ms": round(gen_busy / 1e6, 3),
                "gpu_busy_pct": round(gen_busy / gen_window_ns * 100.0, 3),
                "gpu_idle_ms": round((gen_window_ns - gen_busy) / 1e6, 3),
                "gaps_over_1ms": len(gen_gap_rows),
                "gap_sum_ms": round(sum(g["ms"] for g in gen_gap_rows), 3),
                "max_gap_ms": round(max((g["ms"] for g in gen_gap_rows), default=0.0), 4),
                "gaps": gen_gap_rows[:200],
                "composition": {
                    "target_busy_ms": round(gen_target / 1e6, 3),
                    "other_process_busy_ms": round(gen_other / 1e6, 3),
                    "both_busy_ms": round(gen_both / 1e6, 3),
                    "target_only_ms": round((gen_target - gen_both) / 1e6, 3),
                    "other_only_ms": round((gen_other - gen_both) / 1e6, 3),
                    "target_busy_pct": round(gen_target / gen_window_ns * 100.0, 3),
                    "other_only_pct": round((gen_other - gen_both)
                                            / gen_window_ns * 100.0, 3),
                },
                "buckets_10ms": {
                    "bucket_ms": 10,
                    "count": n_buckets,
                    "dominant_counts": dict(dominant),
                    "exact_time_ms": {
                        "gpu_only": round(gen_busy / 1e6, 3),
                        "engine_only": 0.0,
                        "both": 0.0,
                        "none": round((gen_window_ns - gen_busy) / 1e6, 3),
                    },
                    "true_bubble_pct": round((gen_window_ns - gen_busy)
                                             / gen_window_ns * 100.0, 3),
                },
                "two_engine_overlap": {
                    "ane_spans": 0,
                    "overlap_pct": None,
                    "gpu_only_pct": round(gen_busy / gen_window_ns * 100.0, 3),
                    "note": "GPU-only mflux path: no ANE spans were emitted, so "
                            "two-engine overlap is not applicable (not 'ANE idle'). "
                            "A candidate that selects ANE must report overlap here.",
                },
            }
    cross_validation["generate_window_gpu"] = generate_window

    # ---- phase GPU occupancy -------------------------------------------------
    windows: dict[str, list[dict]] = defaultdict(list)
    for row in intervals:
        name = row["name"]
        key = phase_name(name)
        if key in ("request", "anchor"):
            continue
        windows[key].append(row)

    phase_busy: dict[str, dict] = {}
    for name in PHASE_ORDER:
        rows = windows.get(name, [])
        if not rows:
            phase_busy[name] = {"intervals": 0}
            continue
        total_window = sum(r["end_ns"] - r["start_ns"] for r in rows)
        total_busy = sum(clipped_busy(envelope, r["start_ns"], r["end_ns"]) for r in rows)
        durations = [r["end_ns"] - r["start_ns"] for r in rows]
        phase_busy[name] = {
            "intervals": len(rows),
            "window_ms_total": round(total_window / 1e6, 3),
            "window_ms": describe(durations),
            "gpu_busy_ms_total": round(total_busy / 1e6, 3),
            "gpu_busy_pct": round(total_busy / total_window * 100.0, 3)
            if total_window else None,
        }

    # ---- per-step series -----------------------------------------------------
    step_intervals = sorted((row for row in intervals if row["name"] == "denoise_step"),
                             key=lambda r: r.get("args", {}).get("t", -1))
    eval_intervals = sorted(windows.get("eval", []), key=lambda r: r["start_ns"])
    sw_steps = {row["t"]: row for row in sw.get("step", {}).get("steps", [])}

    per_step = []
    for index, row in enumerate(step_intervals):
        t = int(row.get("args", {}).get("t", -1))
        enqueue_start, enqueue_end = row["start_ns"], row["end_ns"]
        # Wall window = this step's enqueue through its device drain, ending at
        # the next step's enqueue.  The enqueue span alone is submission time
        # (steps 1-39 are replay), so it must not be used as the step duration.
        if index + 1 < len(step_intervals):
            wall_end = step_intervals[index + 1]["start_ns"]
            drains = [e for e in eval_intervals
                      if enqueue_end <= e["start_ns"] < wall_end]
        else:
            drains = [e for e in eval_intervals if e["start_ns"] >= enqueue_end]
            # The post-loop VAE/to-image belongs to the tail phase, not step 39.
            wall_end = max((e["end_ns"] for e in drains), default=enqueue_end)
        wall_start = enqueue_start
        window_ms = (wall_end - wall_start) / 1e6
        busy_ms = clipped_busy(envelope, wall_start, wall_end) / 1e6
        inside_eval = [e for e in eval_intervals
                       if e["start_ns"] >= enqueue_start and e["end_ns"] <= enqueue_end]
        sw_row = sw_steps.get(t, {})
        per_step.append({
            "t": t,
            "window_ms": round(window_ms, 4),
            "enqueue_ms": round((enqueue_end - enqueue_start) / 1e6, 4),
            "gpu_busy_ms": round(busy_ms, 4),
            "gpu_busy_pct": round(busy_ms / window_ms * 100.0, 3) if window_ms else None,
            "host_ms": sw_row.get("host_ms"),
            "eval_ms": sw_row.get("eval_ms"),
            "inside_eval_ms": round(sum(e["dur_ms"] for e in inside_eval), 4),
            "drain_eval_ms": round(sum(e["dur_ms"] for e in drains), 4) if drains else None,
            "peak_bytes": sw_row.get("peak_bytes"),
            "rss_bytes": sw_row.get("rss_bytes"),
        })

    windows_ms = [row["window_ms"] for row in per_step]
    busy_ms_list = [row["gpu_busy_ms"] for row in per_step]
    busy_pct_list = [row["gpu_busy_pct"] for row in per_step if row["gpu_busy_pct"] is not None]
    drains = [row["drain_eval_ms"] for row in per_step if row["drain_eval_ms"] is not None]
    hosts = [row["host_ms"] for row in per_step if row["host_ms"] is not None]
    step_numbers = [row["t"] for row in per_step]

    first5 = busy_pct_list[:5]
    last5 = busy_pct_list[-5:] if len(busy_pct_list) >= 10 else []
    uniformity = {
        "window_ms": describe(windows_ms),
        "gpu_busy_ms": describe(busy_ms_list),
        "gpu_busy_pct": describe(busy_pct_list),
        "drain_eval_ms": describe(drains),
        "host_enqueue_ms": describe(hosts),
        "gpu_busy_pct_first5_mean": round(statistics.mean(first5), 3) if first5 else None,
        "gpu_busy_pct_last5_mean": round(statistics.mean(last5), 3) if last5 else None,
        "gpu_busy_pct_vs_t_pearson": pearson([float(t) for t in step_numbers], busy_pct_list),
        "window_ms_vs_t_pearson": pearson([float(t) for t in step_numbers], windows_ms),
        "sum_window_ms": round(sum(windows_ms), 3) if windows_ms else None,
        "sum_window_vs_generate_fraction": round(
            sum(windows_ms) / (generate_chrome["dur"] / 1000.0), 6)
        if generate_chrome and windows_ms else None,
        "definition": "window_ms = wall time from this step's enqueue start to "
                       "the next step's enqueue start (enqueue + device drain); "
                       "the last step ends at its drain, excluding the "
                       "post-loop VAE/to-image tail.",
    }

    # Transformer-only device time: the eval sum includes the one-time text
    # cache eval (inside step 0's enqueue), which is not transformer work.
    text_cache_eval_ms = sum(row["inside_eval_ms"] or 0.0 for row in per_step)
    transformer_drain_ms = sum(row["drain_eval_ms"] or 0.0 for row in per_step)
    cross_validation["text_cache_eval_sum_seconds"] = round(text_cache_eval_ms / 1000.0, 6)
    cross_validation["transformer_drain_sum_seconds"] = round(transformer_drain_ms / 1000.0, 6)

    # ---- shader / operator attribution --------------------------------------
    attribution: dict = {}
    if args.shaders and args.shaders.exists():
        shaders = json.loads(args.shaders.read_text())
        mean_busy = statistics.mean(busy_ms_list) if busy_ms_list else 0.0
        families = {row["family"]: row for row in shaders.get("families", [])}
        attribution["shader_sample_window"] = {
            "sample_window_seconds": shaders.get("sample_window_seconds"),
            "families": shaders.get("families"),
            "mean_step_gpu_busy_ms": round(mean_busy, 3),
            "extrapolated_ms_per_step": {
                family: round(row["share"] * mean_busy, 3)
                for family, row in families.items()
            },
            "caveat": "Share measured in the Shader Timeline sample window, "
                      "multiplied by this run's mean per-step GPU busy; not a "
                      "directly measured whole-image split.",
        }
    if args.breakdown and args.breakdown.exists():
        breakdown = json.loads(args.breakdown.read_text())
        cell = breakdown.get("cells", {}).get("t1024", {})
        stages = cell.get("stages", [])
        per_block = cell.get("eager_ms")
        blocks = 32
        steps = int(receipt.get("settings", {}).get("steps", 40))
        projected = per_block * blocks * steps / 1000.0 if per_block else None
        stage_ms = {s["stage"]: s["ms"] for s in stages}
        sum_stages = cell.get("sum_of_stages_ms") or sum(stage_ms.values())
        attention_ms = sum(v for k, v in stage_ms.items() if k.startswith("attn."))
        mlp_ms = sum(v for k, v in stage_ms.items() if k.startswith("mlp."))
        other_ms = max(0.0, sum_stages - attention_ms - mlp_ms)
        mean_drain_ms = (transformer_drain_ms / len(per_step)) if per_step else None
        split = {}
        for family, family_ms in (("attention", attention_ms), ("mlp", mlp_ms),
                                  ("other", other_ms)):
            share = family_ms / sum_stages if sum_stages else None
            split[family] = {
                "ms_per_block": round(family_ms, 4),
                "share_of_stages": round(share, 6) if share is not None else None,
                "ms_per_step_32blocks": round(share * mean_drain_ms, 3)
                if share is not None and mean_drain_ms is not None else None,
                "seconds_whole_image": round(share * transformer_drain_ms / 1000.0, 3)
                if share is not None else None,
            }
        measured_drain = cross_validation.get("transformer_drain_sum_seconds")
        attribution["isolated_operator_breakdown"] = {
            "scope": breakdown.get("scope"),
            "case": cell.get("case"),
            "eager_ms_per_block": per_block,
            "compiled_ms_per_block": cell.get("compiled_ms"),
            "sum_of_stages_ms_per_block": cell.get("sum_of_stages_ms"),
            "qmm_ms_per_block": cell.get("qmm_ms"),
            "qmm_share_of_stages": round(cell.get("qmm_ms", 0) / sum_stages, 6)
            if sum_stages else None,
            "qmm_gflops": cell.get("qmm_gflops"),
            "device_ceiling": breakdown.get("device_ceiling"),
            "qmm_tflops_vs_device_ceiling_fraction": round(
                (cell.get("qmm_gflops", 0) / (cell.get("qmm_ms", 1) / 1000.0) / 1e3)
                / breakdown.get("device_ceiling", {}).get("tflops", 1.0), 4)
            if cell.get("qmm_ms") and breakdown.get("device_ceiling") else None,
            "attention_mlp_other_split": split,
            "stages": stages,
            "projected_seconds_for_request": round(projected, 3) if projected else None,
            "measured_eval_sum_seconds": cross_validation["software_eval_sum_seconds"],
            "measured_transformer_drain_seconds": measured_drain,
            "projected_vs_transformer_drain_fraction": round(projected / measured_drain, 4)
            if projected and measured_drain else None,
            "projected_vs_full_eval_sum_fraction": round(projected / cross_validation[
                "software_eval_sum_seconds"], 4)
            if projected and cross_validation["software_eval_sum_seconds"] else None,
            "caveat": "Isolated synchronized eager per-block diagnostic; projected "
                      "by x32 blocks x40 steps and compared with the measured "
                      "transformer drain sum (eval sum minus the one-time text "
                      "cache eval). Diagnostic, not an e2e measurement.",
        }

    # ---- VAE / tail phase ----------------------------------------------------
    to_image_rows = windows.get("to_image", [])
    vae_window = None
    if to_image_rows:
        vstart = min(r["start_ns"] for r in to_image_rows)
        vend = max(r["end_ns"] for r in to_image_rows)
        vae_window = {
            "start_ns": vstart, "end_ns": vend,
            "window_ms": round((vend - vstart) / 1e6, 3),
            "gpu_busy_ms": round(clipped_busy(envelope, vstart, vend) / 1e6, 3),
            "gpu_busy_pct": round(clipped_busy(envelope, vstart, vend)
                                   / (vend - vstart) * 100.0, 3) if vend > vstart else None,
        }
    else:
        # Hardware-side fallback: everything after the last denoise step.
        if step_intervals:
            tail_start = max(r["end_ns"] for r in step_intervals)
            vae_window = {
                "start_ns": tail_start, "end_ns": req_end,
                "window_ms": round((req_end - tail_start) / 1e6, 3),
                "gpu_busy_ms": round(clipped_busy(envelope, tail_start, req_end) / 1e6, 3),
                "gpu_busy_pct": round(clipped_busy(envelope, tail_start, req_end)
                                       / (req_end - tail_start) * 100.0, 3)
                if req_end > tail_start else None,
            }

    # ---- command buffers: tail and submission latency ------------------------
    by_cmdbuffer: dict[str, list[dict]] = defaultdict(list)
    for row in depth0_rows:
        if row["cmdbuffer"] and req_start <= row["start"] < req_end:
            by_cmdbuffer[row["cmdbuffer"]].append(row)
    depth1_by_cmdbuffer: dict[str, list[dict]] = defaultdict(list)
    for row in gpu_rows:
        if row["depth"] == "1" and row["cmdbuffer"] and req_start <= row["start"] < req_end:
            depth1_by_cmdbuffer[row["cmdbuffer"]].append(row)
    tails = []
    for cmdbuffer, rows in by_cmdbuffer.items():
        cb_end = max(r["end"] for r in rows)
        children = depth1_by_cmdbuffer.get(cmdbuffer, [])
        if children:
            child_end = max(r["end"] for r in children)
            if cb_end > child_end:
                tails.append((cb_end - child_end) / 1e6)
    submission_latencies = [r["start_latency"] / 1e6 for r in depth0_rows
                             if r["start_latency"] and req_start <= r["start"] < req_end]
    cb_starts = sorted(min(r["start"] for r in rows) for rows in by_cmdbuffer.values())
    cb_gaps = [(b - a) / 1e6 for a, b in zip(cb_starts, cb_starts[1:]) if b > a]
    command_buffers = {
        "count_in_request": len(by_cmdbuffer),
        "tail_ms_depth0_minus_children": describe(tails),
        "submission_latency_ms_cpu_to_gpu": describe(submission_latencies),
        "inter_cb_start_gap_ms": describe(cb_gaps),
        "process_attribution": {
            "rows_with_resolved_pid": gpu_stats.get("pid_distribution", {}).get("", None)
            is not None and (len(depth0_rows) - gpu_stats.get("process_unresolved_rows", 0)),
            "note": "xctrace interns the process cell across tables; a table-scoped "
                    "export may not resolve it. Target presence is otherwise proven "
                    "by the signpost table's pid and the receipt.",
        },
    }

    # ---- memory vs step ------------------------------------------------------
    peaks = [(row["t"], row["peak_bytes"]) for row in per_step if row.get("peak_bytes")]
    rsses = [(row["t"], row["rss_bytes"]) for row in per_step if row.get("rss_bytes")]
    memory = {
        "mlx_peak_bytes": receipt.get("mlx_peak_bytes"),
        "mlx_peak_gb": round(receipt.get("mlx_peak_bytes", 0) / 1e9, 4),
        "max_rss_bytes": receipt.get("max_rss_bytes"),
        "max_rss_gb": round(receipt.get("max_rss_bytes", 0) / 1e9, 4),
        "rss_series": describe([r["rss"] for r in receipt.get("rss_series", [])
                                 if r.get("rss")]),
        "rss_first_bytes": next((r["rss"] for r in receipt.get("rss_series", [])
                                  if r.get("rss")), None),
        "rss_last_bytes": next((r["rss"] for r in reversed(receipt.get("rss_series", []))
                                 if r.get("rss")), None),
        "per_step_peak_bytes": describe([float(v) for _, v in peaks]),
        "per_step_rss_bytes": describe([float(v) for _, v in rsses]),
        "peak_vs_t_pearson": pearson([float(t) for t, _ in peaks],
                                      [float(v) for _, v in peaks]),
        "rss_vs_t_pearson": pearson([float(t) for t, _ in rsses],
                                     [float(v) for _, v in rsses]),
        "swap_mb_delta": round(receipt.get("swap_mb_after", 0)
                               - receipt.get("swap_mb_before", 0), 2),
        "rusage_self": receipt.get("rusage_self"),
        "rusage_self_delta": receipt.get("rusage_self_delta"),
        "rusage_note": "ru_minflt/ru_majflt are per-process; vm_stat deltas are "
                       "system-wide and are reported separately as coupling.",
        "pager_delta": {key: receipt["vm_stat_after"].get(key, 0)
                         - receipt["vm_stat_before"].get(key, 0)
                        for key in sorted(set(receipt.get("vm_stat_before", {}))
                                          | set(receipt.get("vm_stat_after", {})))
                        if receipt["vm_stat_after"].get(key, 0)
                        - receipt["vm_stat_before"].get(key, 0)},
    }

    # ---- measurement coupling -----------------------------------------------
    sw_headline = sw.get("headline_seconds", {})
    coupling = {
        "import_seconds": sw_headline.get("import_seconds"),
        "load_seconds": sw_headline.get("load_seconds"),
        "subprocess_instances": 1 if args.run_log and "target pid=" in (
            args.run_log.read_text() if args.run_log.exists() else "") else None,
        "signpost_ctypes_calls": receipt.get("signpost_ctypes_calls"),
        "signpost_counts": sp.get("by_name", {}),
        "signpost_unmatched": {"ends": sp.get("unmatched_ends"),
                                "begins": sp.get("unmatched_begins"),
                                "repeated": sp.get("repeated_begins"),
                                "name_mismatch": sp.get("name_mismatches")},
        "trace_events": receipt.get("trace_events"),
        "trace_dropped": receipt.get("trace_dropped"),
        "pager_delta": memory["pager_delta"],
        "swap_mb_delta": memory["swap_mb_delta"],
    }

    # ---- integrity gate ------------------------------------------------------
    failures = []
    xctrace_exit = target_exit = None
    if args.run_log and args.run_log.exists():
        log_text = args.run_log.read_text()
        match = re.search(r"xctrace exit=(\d+)", log_text)
        xctrace_exit = int(match.group(1)) if match else None
        match = re.search(r"target exit=(\d+)", log_text)
        target_exit = int(match.group(1)) if match else None
        if xctrace_exit is None:
            failures.append("xctrace exit missing from run log")
        if target_exit is None:
            failures.append("target exit missing from run log")
    else:
        failures.append("run log (outer launcher log with exit codes) missing")
    if xctrace_exit not in (None, 0):
        failures.append(f"xctrace exit={xctrace_exit}")
    if target_exit not in (None, 0):
        failures.append(f"target exit={target_exit}")
    if receipt.get("status") != "complete":
        failures.append(f"receipt status={receipt.get('status')}")
    generate_s = receipt.get("generate_seconds") or 0.0
    if req_window_ms < generate_s * 1000.0 * 0.95:
        failures.append(f"signpost request window {req_window_ms:.1f} ms < 95% of "
                         f"generate {generate_s*1000:.1f} ms")
    if receipt.get("rgb_sha256") != args.expected_rgb:
        failures.append(f"rgb does not match expected reference {args.expected_rgb} "
                        "(instrumentation A/A)")
    if sp.get("subsystem_mismatches", 0):
        failures.append(f"{sp['subsystem_mismatches']} signpost rows from another subsystem")
    if gpu_stats.get("rows_parsed", 0) == 0:
        failures.append("no GPU rows")
    if not any(row["depth"] == "0" for row in gpu_rows):
        failures.append("no depth-0 GPU rows")
    if sp.get("by_name", {}).get("request", 0) < 1:
        failures.append("request signpost absent")

    integrity = {
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "xctrace_exit": xctrace_exit,
        "target_exit": target_exit,
        "receipt_status": receipt.get("status"),
        "rgb_matches_expected": receipt.get("rgb_sha256") == args.expected_rgb,
        "expected_rgb": args.expected_rgb,
        "rgb_matches_frozen": receipt.get("rgb_sha256") == FROZEN_RGB,
        "window_vs_generate_pct": round(req_window_ms / (generate_s * 1000.0) * 100.0, 3)
        if generate_s else None,
        "signpost_rows": sp.get("rows"),
        "gpu_rows": gpu_stats.get("rows_parsed"),
        "target_pid_in_signposts": sorted({row["pid"] for row in intervals}),
        "gpu_process_resolution": gpu_stats.get("process_unresolved_rows"),
    }
    if partial_window:
        # --window-trace-ns deliberately cuts the request short, so the two
        # coverage checks above fire by construction. Name them explicitly so a
        # reader can tell "this is not a complete-request trace" from an
        # apparatus defect: every recorder check (exits, receipt, RGB,
        # subsystem, GPU rows) still runs and is listed in failures if it
        # fails.
        integrity["partial_window"] = True
        integrity["coverage_note"] = (
            "Window was overridden with --window-trace-ns, so this is a partial "
            "capture. The failures 'signpost request window < 95% of generate' "
            "and (when the request End signpost lies past the recording window) "
            "'request signpost absent' are expected coverage limitations, not "
            "apparatus defects. All apparatus checks still ran.")

    result = {
        "case": receipt.get("case"),
        "integrity": integrity,
        "clocks": {
            "anchor_offset_perf_to_trace_ns": offset,
            "chrome_origin_perf_ns": derived_origin,
            "chrome_origin_source": origin_source,
            "unit": "ns since xctrace recording start",
        },
        "request": cross_validation,
        "gpu_envelope": {
            "depth0_rows": len(depth0_rows),
            "merged_intervals_in_trace": len(envelope),
            "trace_span_ms": gpu_stats.get("trace_span_ms"),
            "trace_busy_fraction_depth0": gpu_stats.get("depth0_busy_fraction"),
            "request_window_ms": round(req_window_ms, 3),
            "request_busy_ms": round(req_busy_ns / 1e6, 3),
            "request_idle_ms": round(req_idle_ns / 1e6, 3),
            "request_busy_pct": round(req_busy_ns / (req_end - req_start) * 100.0, 3),
            "gaps_over_1ms": len(gap_rows),
            "gap_sum_ms": round(sum(g["ms"] for g in gap_rows), 3),
            "max_gap_ms": max((g["ms"] for g in gap_rows), default=0.0),
            "gaps": gap_rows,
            "all_rows_convention_busy_ms": round(gpu_stats.get("all_rows_busy_ns", 0) / 1e6, 3),
            "convention_note": "Primary = depth-0 union (timeline-method §2.2). "
                                "all_rows_convention repeats the Lead's export for "
                                "comparison and is not used for claims.",
        },
        "phase_gpu": phase_busy,
        "per_step": {
            "count": len(per_step),
            "uniformity": uniformity,
            "rows": per_step,
        },
        "vae_tail": vae_window,
        "command_buffers": command_buffers,
        "attribution": attribution,
        "memory": memory,
        "coupling": coupling,
        "ane": {
            "ane_signpost_intervals": sum(count for name, count in sp.get("by_name", {}).items()
                                           if "ane" in name.lower()),
            "note": "The workload is the GPU-only mflux path; zero ANE spans means "
                    "ANE was not selected, not that ANE was idle. Core AI instrument "
                    "was not used (forbidden); ANE granularity comes from software "
                    "signposts only.",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")

    print(json.dumps({"integrity": integrity, "request": cross_validation,
                      "gpu_envelope": {k: result["gpu_envelope"][k] for k in
                                       ("request_window_ms", "request_busy_ms",
                                        "request_busy_pct", "gaps_over_1ms",
                                        "gap_sum_ms", "max_gap_ms")}}, indent=2))
    print("\nphase GPU occupancy:")
    for name, row in phase_busy.items():
        print(f'  {name:16s} intervals={row.get("intervals"):5d} '
              f'window={row.get("window_ms_total", 0):10.1f} ms '
              f'gpu_busy={row.get("gpu_busy_ms_total", 0):10.1f} ms '
              f'busy%={row.get("gpu_busy_pct")}')
    print("\nper-step uniformity:", json.dumps(uniformity, indent=1))
    if vae_window:
        print("\nVAE/to-image tail:", json.dumps(vae_window, indent=1))
    print("\nattribution keys:", list(attribution))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

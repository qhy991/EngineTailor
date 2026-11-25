#!/usr/bin/env python3
"""Headroom report from a Metal System Trace — single run or N-arm comparison. Stdlib only, Python 3.9+.

    python3 mst_report.py report  --trace run.trace --driver timeline.json --out report.html
    python3 mst_report.py compare --spec spec.json --out compare.html
    python3 mst_report.py capture --attach PID --time-limit 30 --out /abs/new/dir      # or --launch -- CMD ...
    python3 mst_report.py export  --trace run.trace --out /abs/new/dir

It answers four questions:
  1. How much of the window does this process keep the GPU occupied? (command-buffer occupancy)
  2. Why is it idle? Each gap is classified by joining the GPU intervals with the CPU command-buffer
     submissions: host late, submit->start latency after a drain, a stall with work already committed.
  3. What runs while it is busy? Named shader time from a shader-timeline capture, and in-buffer bubbles
     (command buffer active, no shader executing).
  4. How far is it from a floor, and what is that worth on the suite? A caller-supplied work model
     (bytes/FLOPs per cycle and achievable rates) gives the floor. The per-cycle waterfall is projected
     onto a judge e2e.json cell by cell, with each cell marked measured or assumed.

Every report writes an HTML file and a JSON twin. The JSON carries the provenance: input sha256, tool,
xctrace and Python versions, the driver's commit and environment. A missing input yields a section
marked "not available", never a zero.

Derived from the observer's 2026-11-25 prototype (~/Research/mst-report/mst_report.py). What changed and
why is in references/headroom-report.md.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as _dt
import fcntl
import hashlib
import html
import importlib.util
import json
import os
import platform
import re
import statistics as st
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

VERSION = "2.0.0"
JSON_SCHEMA = "enginetailor.mst_report.v2"
DEVELOPER_DIR = "/Applications/Xcode.app/Contents/Developer"
INSTALLED_TEMPLATE = Path("/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/"
                          "GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
T_GPU = "metal-gpu-intervals"
T_SUB = "metal-application-command-buffer-submissions"
T_SHADER = "metal-shader-profiler-intervals"
T_TIME = "time-info"
T_CINFO = "gpu-counter-info"
TABLES = (T_GPU, T_SUB, T_SHADER, T_TIME, T_CINFO)
APPLE_PROCS = {"WindowServer", "kernel_task", "loginwindow", "Dock", "SkyLight", "backboardd", "ControlCenter",
               "NotificationCenter", "com.apple.WebKit.GPU", "WindowServerHelper", "stable"}
SHADER_SUFFIX = re.compile(r"\s+\(\d+\)$")
GAP_BUCKETS = [(0, 2_000, "<2 µs"), (2_000, 10_000, "2–10 µs"), (10_000, 100_000, "10–100 µs"),
               (100_000, 1_000_000, "0.1–1 ms"), (1_000_000, 10_000_000, "1–10 ms"), (10_000_000, 10 ** 15, ">10 ms")]
DEPTH_BUCKETS = [(0, 0, "0 (nothing committed)"), (1, 1, "1"), (2, 3, "2–3"), (4, 7, "4–7"), (8, 10 ** 9, "≥8")]
IDLE_CLASSES = ("host_late", "submit_latency", "queued_stall", "unjoined")
IDLE_LABEL = {
    "host_late": "next command buffer not committed yet (host late)",
    "submit_latency": "committed after the GPU drained, not started yet (submit→start)",
    "queued_stall": "work already committed, GPU idle (dependency/scheduling stall)",
    "unjoined": "no submission record for the next command buffer",
}
PHASE_KEYS = ("build_ms", "encode_ms", "wait_ms", "host_ms")
MATERIAL_PHASE = 0.05  # a host phase under 5 % of the cycle is not named as a target


class InputError(Exception):
    """Bad or missing input: exit code 2."""


class ToolError(Exception):
    """xctrace failed: exit code 3."""


# ============================================================ xctrace XML (streaming, interned id/ref cells)
class Cell:
    __slots__ = ("text", "fmt", "pid")

    def __init__(self, text="", fmt=None, pid=None):
        self.text, self.fmt, self.pid = text, fmt, pid

    def __repr__(self):
        return "Cell(%r, %r, %r)" % (self.text, self.fmt, self.pid)


def _deep_text(el, ids, depth=0):
    t = (el.text or "").strip()
    if t or depth > 8:
        return t
    for ch in el:
        r = ch.get("ref")
        if r is not None:
            c = ids.get(r)
            if c is not None and c.text:
                return c.text
            continue
        t = _deep_text(ch, ids, depth + 1)
        if t:
            return t
    return ""


def _make_cell(el, ids):
    if el.tag == "process":
        pid = None
        for ch in el:
            if ch.tag == "pid":
                c = _resolve(ch, ids)
                pid = c.text if c is not None else None
                break
        return Cell((el.text or "").strip(), el.get("fmt"), pid)
    return Cell(_deep_text(el, ids), el.get("fmt"), None)


def _resolve(el, ids):
    r = el.get("ref")
    if r is not None:
        c = ids.get(r)
        if c is None:
            raise InputError("unresolved xctrace ref %r" % r)
        return c
    i = el.get("id")
    if i is not None and i in ids:
        return ids[i]
    if el.tag == "sentinel":
        return None
    return _make_cell(el, ids)


def _guard_xml(path):
    with open(path, "rb") as f:
        head = f.read(8192)
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise InputError("%s: XML with a DTD or entities is refused" % path)


def table_schema(path):
    """Schema name of a one-table xctrace export, read from its <schema name=...> element."""
    _guard_xml(path)
    with open(path, "rb") as f:
        m = re.search(rb'<schema name="([^"]+)"', f.read(65536))
    if m:
        return m.group(1).decode()
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "schema":
            return el.get("name")
    return None


def iter_table(path, schema):
    """Stream the rows of one xctrace table as {mnemonic: Cell | None}.

    Cells are mapped to columns by position: <sentinel/> holds an empty slot, and two columns can share an
    engineering type (cmdbuffer-id and encoder-id). Interned cells are resolved through id/ref. Each row is
    released after use, so a large table streams in near-constant memory, apart from the id map.
    """
    _guard_xml(path)
    ids, cols, node, wanted = {}, None, None, False
    for ev, el in ET.iterparse(str(path), events=("start", "end")):
        if ev == "start":
            if el.tag == "node":
                node = el
            continue
        tag = el.tag
        if tag == "schema":
            wanted = el.get("name") == schema
            if wanted:
                cols = [c.findtext("mnemonic") for c in el.findall("col")]
            continue
        if tag == "row":
            if wanted and cols:
                yield dict(zip(cols, [_resolve(ch, ids) for ch in el]))
            if node is not None:
                node.clear()
            continue
        i = el.get("id")
        if i is not None and i not in ids:
            ids[i] = _make_cell(el, ids)


def _int(c):
    if c is None or not c.text:
        return None
    try:
        return int(c.text)
    except ValueError:
        try:
            return int(float(c.text))
        except ValueError:
            return None


def _txt(c):
    return c.text if c is not None else ""


def _proc(c):
    if c is None:
        return None, ""
    name = c.fmt.rsplit(" (", 1)[0] if c.fmt and " (" in c.fmt else (c.fmt or "")
    return c.pid, name


def load_gpu(path):
    out = []
    for r in iter_table(path, T_GPU):
        s, d = _int(r.get("start")), _int(r.get("duration"))
        if s is None or d is None or d <= 0:
            continue
        pid, pname = _proc(r.get("process"))
        out.append({"s": s, "e": s + d, "pid": pid, "pname": pname, "cb": _txt(r.get("cmdbuffer-id")),
                    "lat": _int(r.get("start-latency")), "depth": _int(r.get("event-depth")) or 0,
                    "ch": _txt(r.get("channel-name"))})
    return out


def load_submissions(path, pid):
    out = {}
    for r in iter_table(path, T_SUB):
        p, _ = _proc(r.get("process"))
        if pid is not None and p != pid:
            continue
        s, d, cb = _int(r.get("start")), _int(r.get("duration")), _txt(r.get("cmdbuffer-id"))
        if s is None or d is None or not cb:
            continue
        out[cb] = (s, s + d, _int(r.get("num-encoders")), _int(r.get("encoder-time")))
    return out


def load_shaders(path, pid):
    out = []
    for r in iter_table(path, T_SHADER):
        p, _ = _proc(r.get("process"))
        if pid is not None and p != pid:
            continue
        s, d = _int(r.get("start")), _int(r.get("duration"))
        if s is None or d is None or d <= 0:
            continue
        name = _txt(r.get("name")) or _txt(r.get("pso-label")) or _txt(r.get("label"))
        out.append((s, s + d, SHADER_SUFFIX.sub("", name).strip() or "<unnamed>"))
    return out


def load_timeinfo(path):
    for r in iter_table(path, T_TIME):
        c = r.get("trace-start-time")
        try:
            return float(c.text)
        except (AttributeError, TypeError, ValueError):
            return None
    return None


def load_counter_names(path):
    return sorted({_txt(r.get("name")) for r in iter_table(path, T_CINFO) if _txt(r.get("name"))})


# ============================================================ interval arithmetic (ns)
def merge(pairs):
    m = []
    for s, e in sorted(pairs):
        if m and s <= m[-1][1]:
            if e > m[-1][1]:
                m[-1][1] = e
        else:
            m.append([s, e])
    return m


class Merged:
    """A merged, sorted interval list with clipped queries."""

    def __init__(self, pairs):
        self.m = merge(pairs)
        self.starts = [s for s, _ in self.m]
        self.total = sum(e - s for s, e in self.m)

    def segments(self, a, b):
        if b <= a or not self.m:
            return []
        i = max(0, bisect.bisect_right(self.starts, a) - 1)
        out = []
        for s, e in self.m[i:]:
            if s >= b:
                break
            if e <= a:
                continue
            out.append((max(s, a), min(e, b)))
        return out

    def within(self, a, b):
        return sum(e - s for s, e in self.segments(a, b))


def intersect_total(A, B, a, b):
    """Length of (A ∩ B) inside [a, b] for two Merged lists."""
    x, y, i, j, tot = A.segments(a, b), B.segments(a, b), 0, 0, 0
    while i < len(x) and j < len(y):
        lo, hi = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if hi > lo:
            tot += hi - lo
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def gaps_of(merged_list):
    return [(merged_list[k][1], merged_list[k + 1][0]) for k in range(len(merged_list) - 1)]


def gap_buckets(gaps):
    tot = sum(gaps)
    out = []
    for lo, hi, name in GAP_BUCKETS:
        b = [g for g in gaps if lo <= g < hi]
        out.append({"bucket": name, "n": len(b), "sum_ns": sum(b), "share_of_idle": (sum(b) / tot) if tot else 0.0})
    return out, tot


def clip_sum(segs, windows):
    """Sum labelled segments [(a, b, label)] clipped to sorted, disjoint windows [(a, b)]."""
    out = Counter()
    if windows is None:
        for a, b, lab in segs:
            out[lab] += b - a
        return out
    starts = [w[0] for w in windows]
    for a, b, lab in segs:
        i = max(0, bisect.bisect_right(starts, a) - 1)
        for wa, wb in windows[i:]:
            if wa >= b:
                break
            lo, hi = max(a, wa), min(b, wb)
            if hi > lo:
                out[lab] += hi - lo
    return out


def pctl(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


# ============================================================ analysis
def pick_pid(gpu):
    count, names = Counter(), {}
    for r in gpu:
        if r["pid"]:
            count[r["pid"]] += 1
            names.setdefault(r["pid"], r["pname"])
    for p, _ in count.most_common():
        if names.get(p, "") not in APPLE_PROCS:
            return p
    return count.most_common(1)[0][0] if count else None


def classify_idle(iv, sub):
    """Label every gap between consecutive GPU-busy stretches of one process.

    For the command buffer that ends the gap: committed after the gap opened -> host late up to the
    commit, then submit->start latency; committed before the gap opened -> queued stall; no submission
    row -> unjoined. Commit = end of the CommandBufferSubmission event.
    """
    segs, drains, end, violations = [], [], None, 0
    for r in iv:
        c = sub.get(r["cb"])
        if c is not None and r["s"] < c[1] - 10_000:
            violations += 1
        if end is None:
            end = r["e"]
            continue
        if r["s"] > end:
            g0, g1 = end, r["s"]
            if c is None:
                segs.append((g0, g1, "unjoined"))
            elif c[1] <= g0:
                segs.append((g0, g1, "queued_stall"))
            else:
                mid = min(c[1], g1)
                segs.append((g0, mid, "host_late"))
                if g1 > mid:
                    segs.append((mid, g1, "submit_latency"))
                drains.append({"g0": g0, "g1": g1, "cold_ns": max(0, g1 - c[1])})
        if r["e"] > end:
            end = r["e"]
    return segs, drains, violations


def queue_depth(iv, sub, w0, w1):
    """Time in [w0, w1] spent at each count of committed-but-not-completed command buffers."""
    end_by_cb = {}
    for r in iv:
        if r["cb"]:
            end_by_cb[r["cb"]] = max(end_by_cb.get(r["cb"], 0), r["e"])
    ev = []
    for cb, e in end_by_cb.items():
        c = sub.get(cb)
        if c is not None:
            ev.append((c[1], 1))
            ev.append((e, -1))
    ev.sort()
    depth, t, acc = 0, None, Counter()
    for when, d in ev:
        if t is not None:
            a, b = max(t, w0), min(when, w1)
            if b > a:
                acc[depth] += b - a
        depth += d
        t = when
    if t is not None and t < w1:
        acc[depth] += w1 - max(t, w0)
    return acc


def clip_to_windows(sh, windows):
    starts, out = [w[0] for w in windows], []
    for s, e, n in sh:
        i = max(0, bisect.bisect_right(starts, s) - 1)
        for wa, wb in windows[i:]:
            if wa >= e:
                break
            lo, hi = max(s, wa), min(e, wb)
            if hi > lo:
                out.append((lo, hi, n))
    return out


def analyze_shaders(sh, iv, busy, windows, classes):
    """Shader timeline inside `windows` (sorted, disjoint).

    The shader timeline samples dispatches: on M5 Ultra / Xcode 27.2 about 63 % of command buffers carry shader
    rows. So everything is computed over *covered* command buffers (those overlapping at least one shader
    row) and extrapolated to all busy time under a stated assumption: covered buffers are representative.
    """
    sh = clip_to_windows(sh, windows)
    if not sh:
        return None
    shm = Merged([(s, e) for s, e, _ in sh])
    active = shm.total
    busy_w = sum(busy.within(a, b) for a, b in windows)
    inside = sum(intersect_total(shm, busy, a, b) for a, b in windows)
    cov_t = cov_sh = n_iv = n_cov = 0
    for s0, e0, _ in clip_to_windows([(r["s"], r["e"], None) for r in iv], windows):
        n_iv += 1
        x = shm.within(s0, e0)
        if x > 0:
            n_cov += 1
            cov_t += e0 - s0
            cov_sh += x
    bubble_frac = (1 - cov_sh / cov_t) if cov_t else None
    ev = []
    for i, (s, e, _) in enumerate(sh):
        ev.append((s, 1, i))
        ev.append((e, -1, i))
    ev.sort(key=lambda x: (x[0], x[1]))
    act, last, excl = {}, None, defaultdict(float)
    for t, k, i in ev:
        if last is not None and act and t > last:
            share = (t - last) / len(act)
            for n in act.values():
                excl[n] += share
        if k == 1:
            act[i] = sh[i][2]
        else:
            act.pop(i, None)
        last = t
    per = defaultdict(lambda: {"n": 0, "sum_ns": 0, "durs": []})
    for s, e, n in sh:
        p = per[n]
        p["n"] += 1
        p["sum_ns"] += e - s
        p["durs"].append(e - s)
    names = []
    for n, p in per.items():
        names.append({"name": n, "n": p["n"], "sum_ns": p["sum_ns"], "exclusive_ns": excl.get(n, 0.0),
                      "median_ns": st.median(p["durs"]), "class": classify_name(n, classes)})
    names.sort(key=lambda x: -x["exclusive_ns"])
    by_class = defaultdict(lambda: {"n": 0, "exclusive_ns": 0.0, "sum_ns": 0, "names": 0})
    for x in names:
        c = by_class[x["class"]]
        c["n"] += x["n"]
        c["exclusive_ns"] += x["exclusive_ns"]
        c["sum_ns"] += x["sum_ns"]
        c["names"] += 1
    # gaps between shader activity while a command buffer is active = in-buffer bubbles, bucketed
    in_gaps = []
    for g0, g1 in gaps_of(shm.m):
        b = sum(busy.within(max(g0, a), min(g1, bb)) for a, bb in windows if a < g1 and bb > g0)
        if b > 0:
            in_gaps.append(b)
    tot_ex = sum(c["exclusive_ns"] for c in by_class.values()) or 1.0
    shader_busy_est = busy_w * (1 - bubble_frac) if bubble_frac is not None else None
    for c in by_class.values():
        c["share"] = c["exclusive_ns"] / tot_ex
        c["est_ns"] = c["share"] * shader_busy_est if shader_busy_est is not None else None
    return {"rows": len(sh), "names": names, "classes": dict(by_class), "active_ns": active,
            "inside_busy_ns": inside, "outside_busy_ns": active - inside, "busy_ns": busy_w,
            "covered_cbs": n_cov, "cbs": n_iv, "covered_ns": cov_t, "coverage": (cov_t / busy_w) if busy_w else 0.0,
            "covered_shader_frac": (cov_sh / cov_t) if cov_t else None,
            "bubbles_covered_ns": cov_t - cov_sh,
            "bubbles_ns": bubble_frac * busy_w if bubble_frac is not None else None,
            "unnamed_rows": sum(p["n"] for p in names if p["name"] == "<unnamed>"),
            "in_buffer_gap_buckets": gap_buckets(in_gaps)[0]}


def classify_name(name, classes):
    for c in classes or []:
        if c.get("match") and re.search(c["match"], name):
            return c["name"]
    return "unclassified"


def correlate_cycles(phase, trace_start, skip, extent):
    starts, cl = phase.get("starts"), phase.get("cycle_log")
    if not starts or not cl or len(starts) != len(cl) or trace_start is None:
        return None
    out = []
    for i in range(skip, len(cl)):
        a = int(round((float(starts[i]) - trace_start) * 1e9))
        t, parts = a, []
        for k in PHASE_KEYS:
            d = int(round(float(cl[i].get(k, 0.0) or 0.0) * 1e6))
            parts.append((k[:-3], t, t + d))
            t += d
        if a < extent[0] or t > extent[1]:
            continue
        out.append({"i": i, "a": a, "b": t, "parts": parts, "k": cl[i].get("k"), "accepted": cl[i].get("a")})
    return out


def phase_cycle_mean_ms(phase, skip):
    cl = phase.get("cycle_log")
    if cl and len(cl) > skip:
        tots = [sum(float(c.get(k, 0.0) or 0.0) for k in PHASE_KEYS) for c in cl[skip:]]
        return st.mean(tots)
    return phase.get("cycle_ms_mean") or phase.get("cycle_ms_median")


def find_untraced(phases, traced):
    base = re.sub(r"(?i)_?(un)?traced", "", traced)
    for k in phases:
        if k != traced and re.search(r"(?i)untraced", k) and re.sub(r"(?i)_?(un)?traced", "", k) == base:
            return k
    return None


def load_work_model(path):
    wm = json.loads(Path(path).read_text())
    ach = wm.get("achievable") or {}
    rows = []
    for c in wm.get("classes", []):
        bw = c.get("bandwidth_GBps", ach.get("bandwidth_GBps"))
        tf = c.get("compute_TFLOPs", ach.get("compute_TFLOPs"))
        tb = (c["bytes"] / (bw * 1e9) * 1e3) if c.get("bytes") and bw else 0.0
        tfl = (c["flops"] / (tf * 1e12) * 1e3) if c.get("flops") and tf else 0.0
        rows.append({"name": c["name"], "bytes": c.get("bytes"), "flops": c.get("flops"), "floor_ms": max(tb, tfl),
                     "bound": "bytes" if tb >= tfl else "flops", "match": c.get("match")})
    floor = wm.get("floor_ms")
    if floor is None:
        if not rows:
            raise InputError("work model %s has neither floor_ms nor classes" % path)
        floor = sum(r["floor_ms"] for r in rows)
    return {"unit": wm.get("unit", "cycle"), "label": wm.get("label", ""), "achievable": ach, "classes": rows,
            "floor_ms": floor, "source": wm.get("source", ""), "file": file_record(path)}


def analyze_run(src, tmpdir, quiet=False):
    """Load and analyse one replicate. `src` keys: name, trace | xml | xml_dir | gpu_xml/submissions_xml/
    shader_xml/timeinfo_xml, driver, phase, untraced_phase, pid, work_model, kernel_classes, skip_cycles."""
    name = src.get("name", "run")
    files, export = resolve_tables(src, tmpdir, name)
    if T_GPU not in files:
        raise InputError("%s: no %s table (pass a trace or its export)" % (name, T_GPU))
    gpu_all = load_gpu(files[T_GPU])
    if not gpu_all:
        raise InputError("%s: %s has no rows" % (name, T_GPU))
    pid = str(src["pid"]) if src.get("pid") else pick_pid(gpu_all)
    rows = [r for r in gpu_all if r["pid"] == pid]
    if not rows:
        raise InputError("%s: no GPU intervals for pid %s" % (name, pid))
    min_depth = min(r["depth"] for r in rows)
    iv = sorted((r for r in rows if r["depth"] == min_depth), key=lambda r: r["s"])
    pname = iv[0]["pname"]
    busy = Merged([(r["s"], r["e"]) for r in iv])
    t0, t1 = iv[0]["s"], max(r["e"] for r in iv)
    span = t1 - t0
    allm = Merged([(r["s"], r["e"]) for r in gpu_all])
    extent = (0, max(r["e"] for r in gpu_all))
    cb_span = {}
    for r in iv:
        if r["cb"]:
            s, e = cb_span.get(r["cb"], (r["s"], r["e"]))
            cb_span[r["cb"]] = (min(s, r["s"]), max(e, r["e"]))
    spans = sorted(e - s for s, e in cb_span.values()) if cb_span else sorted(r["e"] - r["s"] for r in iv)
    window = {
        "t0_ns": t0, "t1_ns": t1, "span_ns": span, "busy_ns": busy.total, "idle_ns": span - busy.total,
        "util": busy.total / span if span else 0.0, "intervals": len(iv), "command_buffers": len(cb_span),
        "depths": dict(Counter(r["depth"] for r in rows)),
        "all_process_util": allm.within(t0, t1) / span if span else None,
    }
    gb, _ = gap_buckets([b - a for a, b in gaps_of(busy.m)])
    window["gap_buckets"] = gb
    window["cb_span"] = {"median_ns": st.median(spans), "p10_ns": pctl(spans, .1), "p90_ns": pctl(spans, .9),
                         "max_ns": spans[-1], "top1_share": sum(spans[-max(1, len(spans) // 100):]) / sum(spans)}
    lats = [r["lat"] for r in iv if r["lat"] is not None]
    window["start_latency"] = {"median_ns": st.median(lats), "p90_ns": pctl(lats, .9)} if lats else None

    R = {"name": name, "pid": pid, "pname": pname, "files": {k: file_record(v) for k, v in files.items()},
         "export": export, "window": window, "spans": spans, "busy": busy, "idle": None, "queue": None,
         "shaders": None, "counters": None, "cycles": None, "overhead": None, "work": None, "waterfall": None,
         "driver": None, "warnings": []}

    # ---- idle causes (needs submissions)
    sub = load_submissions(files[T_SUB], pid) if T_SUB in files else {}
    segs, drains = None, None
    if sub:
        segs, drains, viol = classify_idle(iv, sub)
        joined = sum(1 for r in iv if r["cb"] in sub)
        cls = clip_sum(segs, [(t0, t1)])
        colds = [d["cold_ns"] for d in drains]
        enc = [v[2] for v in sub.values() if v[2] is not None]
        R["idle"] = {"window": {c: cls.get(c, 0) for c in IDLE_CLASSES}, "drains": len(drains),
                     "cold_start": {"median_ns": st.median(colds), "p10_ns": pctl(colds, .1),
                                    "p90_ns": pctl(colds, .9)} if colds else None,
                     "joined": joined / len(iv), "precedes_commit": viol,
                     "encoders_per_cb": {"median": st.median(enc), "max": max(enc)} if enc else None}
        qd = queue_depth(iv, sub, t0, t1)
        R["queue"] = [{"bucket": lab, "ns": sum(v for d, v in qd.items() if lo <= d <= hi),
                       "share": sum(v for d, v in qd.items() if lo <= d <= hi) / span if span else 0.0}
                      for lo, hi, lab in DEPTH_BUCKETS]
        if joined / len(iv) < 0.95:
            R["warnings"].append("only %.0f %% of GPU intervals have a submission row; idle causes are partial"
                                 % (100 * joined / len(iv)))
        if viol > 0.01 * len(iv):
            R["warnings"].append("%d GPU intervals start >10 µs before their recorded commit: the CPU/GPU clock "
                                 "join is suspect" % viol)
    else:
        R["warnings"].append("no %s table: idle causes and queue depth are not available" % T_SUB)

    # ---- work model / kernel classes
    classes = []
    if src.get("work_model"):
        R["work"] = load_work_model(src["work_model"])
        classes = [c for c in R["work"]["classes"] if c.get("match")]
    if src.get("kernel_classes"):
        kc = json.loads(Path(src["kernel_classes"]).read_text())
        classes = (kc.get("classes") if isinstance(kc, dict) else kc) or classes

    # ---- driver correlation
    phases, drv = {}, None
    if src.get("driver"):
        drv = json.loads(Path(src["driver"]).read_text())
        phases = drv.get("phases", {}) if isinstance(drv, dict) else {}
        R["driver"] = {"file": file_record(src["driver"]), "commit": drv.get("commit"), "mode": drv.get("mode"),
                       "env": drv.get("env_buffer") or drv.get("env"), "primitives": driver_primitives(drv)}
    skip = int(src.get("skip_cycles", 1))
    windows = None
    if phases:
        ph = src.get("phase") or next((k for k, v in phases.items() if isinstance(v, dict) and v.get("trace")
                                       and v.get("starts")), None) \
            or next((k for k, v in phases.items() if isinstance(v, dict) and v.get("trace")), None)
        if ph not in phases:
            raise InputError("%s: driver phase %r not found (have %s)" % (name, ph, sorted(phases)))
        P = phases[ph]
        R["driver"]["phase"] = ph
        R["driver"]["tokens_per_cycle"] = P.get("tokens_per_cycle")
        trace_start = load_timeinfo(files[T_TIME]) if T_TIME in files else None
        cyc = correlate_cycles(P, trace_start, skip, extent)
        if cyc:
            windows = [(c["a"], c["b"]) for c in cyc]
            R["cycles"] = cycle_metrics(cyc, busy, segs, drains)
            cu, wu = R["cycles"]["cross_util"], window["util"]
            if abs(cu - wu) > 0.05:
                R["warnings"].append("in-cycle occupancy %.1f %% differs from window occupancy %.1f %% by more "
                                     "than 5 pp: check the clock anchor and cycle stamps" % (100 * cu, 100 * wu))
        else:
            n = P.get("cycles")
            if n:
                R["cycles"] = {"n": int(n), "approximate": True, "wall_ns": span, "busy_ns": busy.total,
                               "idle": dict(R["idle"]["window"]) if R["idle"] else None,
                               "idle_unclassified_ns": 0 if R["idle"] else None,
                               "drains": R["idle"]["drains"] if R["idle"] else None,
                               "cold_start_median_ns": (R["idle"]["cold_start"] or {}).get("median_ns")
                               if R["idle"] else None}
                R["warnings"].append("driver phase %r has no per-cycle stamps (starts + cycle_log) or no time-info: "
                                     "per-cycle figures are window totals / %d cycles" % (ph, n))
        up = src.get("untraced_phase") or find_untraced(phases, ph)
        traced_mean = (R["cycles"]["wall_ns"] / R["cycles"]["n"] / 1e6) if R["cycles"] and \
            not R["cycles"].get("approximate") else phase_cycle_mean_ms(P, skip)
        if up and up in phases:
            um = phase_cycle_mean_ms(phases[up], skip)
            R["overhead"] = {"untraced_phase": up, "traced_cycle_ms": traced_mean, "untraced_cycle_ms": um,
                             "overhead_ms": traced_mean - um if (traced_mean and um) else None,
                             "overhead_frac": (traced_mean / um - 1) if (traced_mean and um) else None}
        else:
            R["warnings"].append("no untraced phase for %r: trace overhead is not removed" % ph)
    R["windows"] = windows

    # ---- shaders
    R["shaders_cycles"] = None
    if T_SHADER in files:
        sh = load_shaders(files[T_SHADER], pid)
        R["shaders"] = (analyze_shaders(sh, iv, busy, [(t0, t1)], classes) if sh else None) or {"rows": 0}
        if sh and windows:
            R["shaders_cycles"] = analyze_shaders(sh, iv, busy, windows, classes)
        if sh and R["shaders"].get("rows") and R["shaders"]["coverage"] < 0.9:
            R["warnings"].append("the shader timeline covers %.0f %% of command-buffer time (%d of %d buffers): "
                                 "class times and bubbles are extrapolated from covered buffers"
                                 % (100 * R["shaders"]["coverage"], R["shaders"]["covered_cbs"], R["shaders"]["cbs"]))
    if T_CINFO in files:
        names = load_counter_names(files[T_CINFO])
        R["counters"] = {"names": names, "useful": [n for n in names if n != "RT Unit Active"]}
    R["waterfall"] = waterfall(R)
    if not quiet:
        print("  %-14s pid=%-7s occupancy=%5.1f%%  intervals=%-7d cbs=%-7d%s%s"
              % (name, pid, 100 * window["util"], window["intervals"], window["command_buffers"],
                 "  cycles=%d" % R["cycles"]["n"] if R["cycles"] else "",
                 "  shader-rows=%d" % R["shaders"]["rows"] if R["shaders"] else ""))
    return R


def cycle_metrics(cyc, busy, segs, drains):
    wall = busy_t = 0
    idle = Counter()
    per = {k[:-3]: [0, 0] for k in PHASE_KEYS}
    lead, trail, clusters, walls, busys = [], [], [], [], []
    for c in cyc:
        a, b = c["a"], c["b"]
        w, bz = b - a, busy.within(a, b)
        wall += w
        busy_t += bz
        walls.append(w)
        busys.append(bz)
        seg = busy.segments(a, b)
        if seg:
            lead.append(seg[0][0] - a)
            trail.append(b - seg[-1][1])
            clusters.append(1 + sum(1 for j in range(1, len(seg)) if seg[j][0] - seg[j - 1][1] > 100_000))
        for k, pa, pb in c["parts"]:
            per[k][0] += pb - pa
            per[k][1] += busy.within(pa, pb)
    wins = [(c["a"], c["b"]) for c in cyc]
    starts = [w[0] for w in wins]
    in_cyc = []
    if segs is not None:
        idle = clip_sum(segs, wins)
        for d in drains or []:
            i = bisect.bisect_right(starts, d["g0"]) - 1
            if i >= 0 and d["g0"] < wins[i][1]:
                in_cyc.append(d["cold_ns"])
    n = len(cyc)
    classified = sum(idle.get(k, 0) for k in IDLE_CLASSES)
    return {"n": n, "first_index": cyc[0]["i"], "wall_ns": wall, "busy_ns": busy_t,
            "idle": {k: idle.get(k, 0) for k in IDLE_CLASSES} if segs is not None else None,
            "idle_unclassified_ns": (wall - busy_t - classified) if segs is not None else None,
            "drains": len(in_cyc) if segs is not None else None,
            "cold_start_median_ns": st.median(in_cyc) if in_cyc else None,
            "cross_util": busy_t / wall if wall else 0.0,
            "cycle_median_ns": st.median(walls), "busy_median_ns": st.median(busys),
            "phases": [{"key": k, "wall_ns": v[0], "busy_ns": v[1], "util": v[1] / v[0] if v[0] else 0.0}
                       for k, v in per.items()],
            "lead_median_ns": st.median(lead) if lead else None, "trail_median_ns": st.median(trail) if trail else None,
            "clusters": {"median": st.median(clusters), "mean": st.mean(clusters), "max": max(clusters)}
            if clusters else None}


def waterfall(R):
    """Per-cycle decomposition (ms): floor | GPU above floor | idle causes | residual vs the untraced cycle."""
    C = R["cycles"]
    if not C or not C.get("n"):
        return None
    n = C["n"]
    busy = C["busy_ns"] / n / 1e6
    traced = C["wall_ns"] / n / 1e6
    idle = {k: (v / n / 1e6) for k, v in (C.get("idle") or {}).items()}
    oh = R["overhead"] or {}
    untraced = oh.get("untraced_cycle_ms")
    overhead = max(0.0, traced - untraced) if untraced else 0.0
    rows, notes = [], []
    work = R["work"]
    if work and work["unit"] == "cycle":
        floor = work["floor_ms"]
        rows.append(("floor", floor, "measured floor model"))
        rows.append(("gpu_above_floor", busy - floor, "GPU busy − floor"))
        if busy < floor:
            notes.append("measured GPU busy (%.2f ms) is below the floor (%.2f ms): the work model or the "
                         "achievable rates are inconsistent with this run" % (busy, floor))
    else:
        rows.append(("gpu_busy", busy, "command-buffer occupancy per cycle"))
        if work:
            notes.append("work model unit %r is not 'cycle'; no floor in the waterfall" % work["unit"])
    if idle:
        hl = idle.get("host_late", 0.0)
        adj = max(0.0, hl - overhead)
        if overhead > hl:
            notes.append("trace overhead (%.2f ms) exceeds host-late idle (%.2f ms); the excess stays in the "
                         "residual" % (overhead, hl))
        rows.append(("host_late", adj, "host late, trace overhead removed" if overhead else "host late"))
        for k in ("submit_latency", "queued_stall", "unjoined"):
            rows.append((k, idle.get(k, 0.0), IDLE_LABEL[k]))
        un = (C.get("idle_unclassified_ns") or 0) / n / 1e6
        if un > 0:
            rows.append(("idle_unclassified", un, "idle before the first GPU interval of a cycle (no gap to classify)"))
    else:
        rows.append(("idle_unclassified", traced - busy - overhead, "idle (no submissions table)"))
    reference = untraced if untraced else traced
    if not untraced:
        notes.append("no untraced cycle: the waterfall is relative to the traced cycle (includes observer overhead)")
    model = sum(v for _, v, _ in rows)
    rows.append(("residual", reference - model, "reference cycle − sum of the buckets above"))
    return {"reference_cycle_ms": reference, "reference": "untraced" if untraced else "traced",
            "traced_cycle_ms": traced, "overhead_ms": overhead, "approximate": bool(C.get("approximate")),
            "rows": [{"bucket": k, "ms": v, "meaning": m} for k, v, m in rows], "notes": notes}


def driver_primitives(drv):
    out = []
    ro = drv.get("roofline") if isinstance(drv, dict) else None
    if isinstance(ro, dict):
        for name, v in ro.items():
            if isinstance(v, dict) and v.get("best_s"):
                out.append({"name": name, "best_ms": 1000 * v["best_s"],
                            "median_ms": 1000 * v["median_s"] if v.get("median_s") else None,
                            "GBps": v.get("GBps_best"), "TFLOPs": v.get("TFLOPs_best")})
    return out


# ============================================================ suite projection
def project_suite(e2e_path, mapping):
    """mapping: {cell: (run_result, assumed: bool)}. Decode seconds × waterfall fractions, per cell."""
    summ = json.loads(Path(e2e_path).read_text()).get("summary") or {}
    if not summ:
        raise InputError("%s has no 'summary' cells" % e2e_path)
    suite = sum(float(v["request_latency_s"]) for v in summ.values())
    buckets, cells = defaultdict(float), []
    for cell, v in sorted(summ.items()):
        dec = float(v["request_latency_s"]) - float(v["ttft_s"])
        m = mapping.get(cell)
        row = {"cell": cell, "decode_s": dec, "ttft_s": float(v["ttft_s"]), "run": None, "assumed": None}
        if m and m[0].get("waterfall"):
            R, assumed = m
            wf = R["waterfall"]
            row.update(run=R["name"], assumed=assumed)
            for b in wf["rows"]:
                buckets[b["bucket"]] += dec * b["ms"] / wf["reference_cycle_ms"]
        cells.append(row)
    projected = sum(c["decode_s"] for c in cells if c["run"])
    return {"e2e": file_record(e2e_path), "suite_s": suite, "projected_decode_s": projected,
            "buckets": [{"bucket": k, "s": v, "suite_share": v / suite if suite else 0.0} for k, v in buckets.items()],
            "cells": cells,
            "ttft_s": sum(c["ttft_s"] for c in cells),
            "note": "decode only (request latency − TTFT); prefill is not projected. Assumed cells reuse another "
                    "cell's per-cycle fractions."}


# ============================================================ inputs, export, provenance
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path):
    p = Path(path)
    if p.is_dir():
        return {"path": str(p), "bytes": sum(q.stat().st_size for q in p.rglob("*") if q.is_file()), "sha256": None}
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def developer_env():
    env = dict(os.environ)
    env.setdefault("DEVELOPER_DIR", DEVELOPER_DIR)
    return env


_XCTRACE_VERSION = None


def xctrace_version():
    global _XCTRACE_VERSION
    if _XCTRACE_VERSION is None:
        try:
            _XCTRACE_VERSION = subprocess.run(["xcrun", "xctrace", "version"], capture_output=True, text=True,
                                              env=developer_env(), timeout=60).stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            _XCTRACE_VERSION = "unavailable"
    return _XCTRACE_VERSION


def export_table(trace, schema, out):
    cmd = ["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", "//table[@schema='%s']" % schema,
           "--output", str(out)]
    p = subprocess.run(cmd, env=developer_env(), capture_output=True, text=True)
    if p.returncode != 0:
        raise ToolError("xctrace export failed for %s: %s" % (schema, (p.stderr or p.stdout)[:400]))
    return out


def resolve_tables(src, tmpdir, name):
    files = {}
    paths = list(src.get("xml") or [])
    if src.get("xml_dir"):
        paths += sorted(str(p) for p in Path(src["xml_dir"]).glob("*.xml"))
    for key in ("gpu_xml", "submissions_xml", "shader_xml", "timeinfo_xml", "counter_info_xml"):
        if src.get(key):
            paths.append(src[key])
    for p in paths:
        sch = table_schema(p)
        if sch in TABLES and sch not in files:
            files[sch] = str(p)
    export = None
    if src.get("trace"):
        d = Path(src.get("export_dir") or (Path(tmpdir) / ("%s-export" % re.sub(r"[^\w.-]", "_", name))))
        d.mkdir(parents=True, exist_ok=True)
        export = {"dir": str(d), "trace": file_record(src["trace"]), "xctrace": xctrace_version(), "exported": []}
        for sch in TABLES:
            if sch in files:
                continue
            out = d / ("%s.xml" % sch)
            if not out.exists():
                try:
                    export_table(src["trace"], sch, out)
                except ToolError:
                    if sch in (T_GPU,):
                        raise
                    continue
                export["exported"].append(sch)
            if out.exists() and out.stat().st_size and table_has_rows(out):
                files[sch] = str(out)
    return files, export


def count_rows(path):
    n, tail = 0, b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                return n
            buf = tail + chunk
            n += buf.count(b"<row>") - tail.count(b"<row>")
            tail = buf[-5:]


def table_has_rows(path):
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return False
            if b"<row" in chunk:
                return True


# ============================================================ findings (scoped statements, no verdicts)
def ms(ns):
    return ns / 1e6


def fmt_ms(v):
    if v is None:
        return "—"
    a = abs(v)
    if a >= 1000:
        return "%.2f s" % (v / 1000.0)
    if a >= 1:
        return "%.2f ms" % v
    if a >= 0.001:
        return "%.1f µs" % (v * 1000.0)
    return "%.0f ns" % (v * 1e6)


def pct(x):
    return "—" if x is None else "%.1f %%" % (100 * x)


def findings(R):
    W, o = R["window"], []
    o.append("This process keeps the GPU occupied <b>%s</b> of the window (%s of %s). Occupancy means a command "
             "buffer of this process is executing. It is not ALU or bandwidth utilization."
             % (pct(W["util"]), fmt_ms(ms(W["busy_ns"])), fmt_ms(ms(W["span_ns"]))))
    if W.get("all_process_util") is not None:
        d = W["all_process_util"] - W["util"]
        o.append("Other processes add %+.1f pp of GPU activity inside this window%s."
                 % (100 * d, " — read the idle with care" if d > 0.10 else ""))
    small = sum(b["sum_ns"] for b in W["gap_buckets"] if b["bucket"] in ("<2 µs", "2–10 µs"))
    tot = W["idle_ns"]
    o.append("Gaps <b>between command buffers</b> under 10 µs total %s (%s of idle). Gaps between dispatches "
             "<i>inside</i> a command buffer are not visible in %s%s."
             % (fmt_ms(ms(small)), pct(small / tot if tot else 0), T_GPU,
                ": see the shader-timeline section" if (R["shaders"] or {}).get("rows") else
                "; a shader-timeline capture measures them"))
    enc = (R["idle"] or {}).get("encoders_per_cb")
    o.append("%d command buffers%s; median GPU span %s. Span length reflects how work is packed into buffers "
             "(MLX ops/MB per buffer), not the cost of any one kernel."
             % (W["command_buffers"], (" with %s encoder(s) each (median)" % enc["median"]) if enc else "",
                fmt_ms(ms(W["cb_span"]["median_ns"]))))
    I = R["idle"]
    if I:
        iw = I["window"]
        t = sum(iw.values()) or 1
        cs = I["cold_start"]
        o.append("Idle causes (window): host late <b>%s</b>, submit→start after a drain <b>%s</b>, stall with work "
                 "committed <b>%s</b>, unjoined %s. %d drains; after a drain the GPU starts a median %s after the "
                 "commit (p90 %s)."
                 % (pct(iw["host_late"] / t), pct(iw["submit_latency"] / t), pct(iw["queued_stall"] / t),
                    pct(iw["unjoined"] / t), I["drains"], fmt_ms(ms(cs["median_ns"])) if cs else "—",
                    fmt_ms(ms(cs["p90_ns"])) if cs else "—"))
    if R["queue"]:
        z = R["queue"][0]
        o.append("Nothing was committed and outstanding for <b>%s</b> of the window (queue depth 0)." % pct(z["share"]))
    S = R["shaders"]
    if S and S.get("rows"):
        top = sorted(S["classes"].items(), key=lambda kv: -kv[1]["exclusive_ns"])[:3]
        o.append("Shader timeline: %d rows. Shader rows cover %d of %d command buffers (%s of command-buffer time); "
                 "in covered buffers a shader is running %s of the time, so in-buffer bubbles (buffer active, no "
                 "shader) are about %s of busy time. Largest classes by share of shader time: %s."
                 % (S["rows"], S["covered_cbs"], S["cbs"], pct(S["coverage"]), pct(S["covered_shader_frac"]),
                    pct(1 - S["covered_shader_frac"]) if S["covered_shader_frac"] is not None else "—",
                    ", ".join("<code>%s</code> %s" % (html.escape(k), pct(v["share"])) for k, v in top)))
    elif S is not None:
        o.append("The shader table is present but has no rows for this process: the capture had no shader timeline "
                 "(use a bound template and attach before the first kernel runs).")
    C = R["cycles"]
    if C and not C.get("approximate"):
        n = C["n"]
        mat = [p for p in C["phases"] if p["wall_ns"] >= MATERIAL_PHASE * C["wall_ns"]]
        if mat:
            low = min(mat, key=lambda p: p["util"])
            o.append("Over %d correlated cycles: occupancy %s. The material host phase with the lowest GPU "
                     "occupancy is <code>%s</code> (%s, %s per cycle). The GPU runs asynchronously, so this phase "
                     "is where the GPU runs dry, not necessarily what it is executing."
                     % (n, pct(C["cross_util"]), low["key"], pct(low["util"]),
                        fmt_ms(ms(low["wall_ns"] - low["busy_ns"]) / n)))
    oh = R["overhead"]
    if oh and oh.get("overhead_ms") is not None:
        o.append("Trace overhead: traced cycle %s vs untraced %s (%+.1f %%). Keep/reject decisions belong to "
                 "untraced runs." % (fmt_ms(oh["traced_cycle_ms"]), fmt_ms(oh["untraced_cycle_ms"]),
                                     100 * oh["overhead_frac"]))
    wf = R["waterfall"]
    if wf and R["work"]:
        g = next((r["ms"] for r in wf["rows"] if r["bucket"] == "gpu_above_floor"), None)
        if g is not None:
            o.append("Against the work model floor of %s per cycle, GPU busy is %.2f× the floor."
                     % (fmt_ms(R["work"]["floor_ms"]), (R["work"]["floor_ms"] + g) / R["work"]["floor_ms"]))
    if R["counters"] is not None and not R["counters"]["useful"]:
        o.append("GPU counters recorded: %s only, so there is no counter evidence on bandwidth or limiters."
                 % ", ".join(R["counters"]["names"]) if R["counters"]["names"] else "No GPU counters recorded.")
    return o


LIMITS = [
    "Occupancy is the union of this process's <code>metal-gpu-intervals</code>, which are command-buffer intervals. "
    "A buffer running a chain of small dependent kernels counts as fully busy even at low bandwidth.",
    "Idle causes join GPU intervals to CPU submissions by command-buffer id, with commit taken as the end of the "
    "CommandBufferSubmission event. If GPU work appears to start before its commit, the warning above says so.",
    "Host-phase occupancy attributes asynchronous GPU work to the host phase in which it ran.",
    "A traced run carries observer overhead; the waterfall removes it from host-late idle, which is an assumption. "
    "Keep/reject decisions belong to untraced runs and the end-to-end judge.",
    "Shader exclusive time splits concurrent shaders equally. Summed shader durations overlap and are not wall time. "
    "The shader timeline samples dispatches; class estimates and bubbles assume covered command buffers are "
    "representative, and that every dispatch in a covered buffer has a row.",
    "The floor and suite projection are only as good as the supplied work model and the cell mapping; assumed "
    "cells are marked.",
    "A missing section means its input was absent, never a zero measurement.",
]


# ============================================================ svg / html
CSS = """
:root{--fg:#1d262c;--mut:#66727a;--line:#dfe6e9;--bg:#fff;--acc:#2f6f8f;--warn:#c46a3a;--good:#2f7f5f}
*{box-sizing:border-box}
body{margin:0;background:#f5f7f8;color:var(--fg);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,
 Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:34px 26px 90px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:17px;margin:40px 0 12px;padding-bottom:7px;border-bottom:1px solid var(--line)}
h3{font-size:13px;margin:24px 0 8px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
.sub{color:var(--mut);margin:0 0 18px}
.card{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:14px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:23px;font-weight:600;letter-spacing:-.02em}
.kpi .l{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em;margin-top:3px}
.kpi .d{font-size:12px;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.pos{color:var(--good);font-weight:600}.neg{color:var(--warn);font-weight:600}.noise{color:var(--mut)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;background:#eef2f4;padding:1.5px 5px;
 border-radius:4px}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin:2px 0 6px}
.chip{font-size:12px;color:var(--mut);background:#eef2f4;border-radius:20px;padding:3px 11px}
ul.obs{margin:8px 0 0;padding-left:20px}ul.obs li{margin:7px 0}
.lim{background:#fdf6f1;border:1px solid #f0d9c8;border-radius:10px;padding:14px 18px;margin:14px 0}
.lim h3{margin-top:0;color:var(--warn)}
footer{margin-top:44px;color:var(--mut);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px}
"""
PALETTE = {"floor": "#2f7f5f", "gpu_above_floor": "#2f6f8f", "gpu_busy": "#2f6f8f", "host_late": "#c46a3a",
           "submit_latency": "#d9a441", "queued_stall": "#8e6bb0", "unjoined": "#9aa5ab",
           "idle_unclassified": "#c46a3a", "residual": "#d5dcdf"}


def esc(x):
    return html.escape(str(x))


def table(headers, rows, num=()):
    h = "".join("<th%s>%s</th>" % (" class='n'" if i in num else "", esc(c)) for i, c in enumerate(headers))
    b = "".join("<tr>%s</tr>" % "".join("<td%s>%s</td>" % (" class='n'" if i in num else "", c)
                                       for i, c in enumerate(r)) for r in rows)
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (h, b)


def card(title, body):
    return "<h2>%s</h2><div class='card'>%s</div>" % (esc(title), body)


def unavailable(title, why):
    return "<h2>%s</h2><div class='lim'><h3>Not available</h3>%s</div>" % (esc(title), why)


def svg_strip(bins, span_ms, w=1120, h=54):
    n = max(1, len(bins))
    bw = w / n
    rects = "".join('<rect x="%.2f" y="0" width="%.2f" height="%d" fill="rgb(%d,%d,%d)"/>'
                    % (i * bw, bw + 0.6, h, int(230 - 150 * v), int(236 - 90 * v), int(238 - 40 * v))
                    for i, v in enumerate(max(0.0, min(1.0, x)) for x in bins))
    ticks = "".join('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#c9d2d6"/><text x="%.1f" y="%d" font-size="10" '
                    'fill="#66727a" text-anchor="middle">%s</text>' % (w * k / 6, h, w * k / 6, h + 4, w * k / 6, h + 16,
                                                                       fmt_ms(span_ms * k / 6)) for k in range(7))
    return '<svg viewBox="0 0 %d %d" width="100%%" role="img" aria-label="GPU occupancy">%s%s</svg>' % (w, h + 20, rects,
                                                                                                         ticks)


def occupancy_bins(merged, t0, t1, n=1400):
    span = max(1, t1 - t0)
    width = span / n
    busy = [0.0] * n
    for s, e in merged:
        i0 = int((s - t0) / width)
        i1 = int((e - t0) / width)
        for k in range(max(0, i0), min(n - 1, i1) + 1):
            lo, hi = max(s, t0 + k * width), min(e, t0 + (k + 1) * width)
            if hi > lo:
                busy[k] += (hi - lo) / width
    return busy


def svg_stack(rows, w=1120, h=46, total=None):
    """One horizontal stacked bar of (bucket, ms) — negative buckets are drawn hatched at the end."""
    pos = [(k, v) for k, v in rows if v > 0]
    tot = total or sum(v for _, v in pos) or 1.0
    x, out = 0.0, []
    for k, v in pos:
        bw = (w - 2) * v / tot
        out.append('<rect x="%.2f" y="4" width="%.2f" height="%d" fill="%s" stroke="#fff"><title>%s %s</title></rect>'
                   % (x, bw, h - 8, PALETTE.get(k, "#9aa5ab"), esc(k), fmt_ms(v)))
        if bw > 60:
            out.append('<text x="%.2f" y="%d" font-size="11" fill="#fff" text-anchor="middle">%s</text>'
                       % (x + bw / 2, h / 2 + 4, esc(fmt_ms(v))))
        x += bw
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, h, "".join(out))


def svg_legend(keys):
    return "<div class='chips'>%s</div>" % "".join(
        "<span class='chip'><span style='display:inline-block;width:10px;height:10px;background:%s;margin-right:6px'>"
        "</span>%s</span>" % (PALETTE.get(k, "#9aa5ab"), esc(k)) for k in keys)


def svg_hist(values_ns, lo=None, hi=None, w=1120, h=160, bins=44, color="#2f6f8f", label=""):
    if not values_ns:
        return ""
    lo = min(values_ns) if lo is None else lo
    hi = max(values_ns) if hi is None else hi
    hi = hi if hi > lo else lo + 1
    counts = [0] * bins
    for v in values_ns:
        counts[min(bins - 1, max(0, int((v - lo) / (hi - lo) * bins)))] += 1
    mx, bw = max(counts) or 1, (w - 60) / bins
    out = ['<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>'
           % (40 + i * bw, h - 20 - (h - 30) * c / mx, max(0.6, bw - 1), (h - 30) * c / mx, color)
           for i, c in enumerate(counts)]
    out += ['<text x="%.1f" y="%d" font-size="10" fill="#66727a" text-anchor="middle">%s</text>'
            % (40 + (w - 60) * k / 4, h - 6, fmt_ms(ms(lo + (hi - lo) * k / 4))) for k in range(5)]
    out.append('<text x="40" y="12" font-size="11" fill="#66727a">%s</text>' % esc(label))
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, h, "".join(out))


def head(meta):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>%s</title><style>%s</style></head><body>'
            '<div class="wrap"><h1>%s</h1><p class="sub">%s</p><div class="chips">%s</div>'
            % (esc(meta["title"]), CSS, esc(meta["title"]), esc(meta.get("subtitle", "")),
               "".join("<span class='chip'>%s</span>" % esc(c) for c in meta.get("chips", []))))


def foot(prov, limits):
    rows = [(esc(k), "<code>%s</code>" % esc(v)) for k, v in prov]
    return ("<h2>Method, provenance and limits</h2><div class='card'>%s</div><div class='lim'><h3>Limits — read "
            "before quoting any number</h3><ul class='obs'>%s</ul></div><footer>Generated by <code>mst_report.py "
            "%s</code>. Self-contained: no network, no scripts. The JSON twin carries every number shown here."
            "</footer></div></body></html>"
            % (table(["item", "value"], rows), "".join("<li>%s</li>" % l for l in limits), VERSION))


def section_waterfall(R):
    wf = R["waterfall"]
    if not wf:
        return unavailable("Per-cycle waterfall", "Needs a driver JSON with per-cycle stamps (<code>starts</code> + "
                                                  "<code>cycle_log</code>) and the trace's <code>time-info</code>.")
    rows = [(r["bucket"], r["ms"]) for r in wf["rows"]]
    body = svg_stack(rows, total=max(wf["reference_cycle_ms"], sum(v for _, v in rows if v > 0)))
    body += svg_legend([k for k, v in rows if v > 0])
    body += table(["bucket", "ms / cycle", "share of %s cycle" % wf["reference"], "meaning"],
                  [("<code>%s</code>" % esc(r["bucket"]), fmt_ms(r["ms"]), pct(r["ms"] / wf["reference_cycle_ms"]),
                    esc(r["meaning"])) for r in wf["rows"]], num=(1, 2))
    body += "<p class='sub' style='margin-top:10px'>Reference: %s cycle %s (traced %s, overhead %s)%s.</p>" % (
        wf["reference"], fmt_ms(wf["reference_cycle_ms"]), fmt_ms(wf["traced_cycle_ms"]), fmt_ms(wf["overhead_ms"]),
        "; <b>approximate</b>: window totals divided by the driver's cycle count" if wf["approximate"] else "")
    if wf["notes"]:
        body += "<ul class='obs'>%s</ul>" % "".join("<li>%s</li>" % esc(n) for n in wf["notes"])
    return card("Per-cycle waterfall — where each cycle goes", body)


def section_idle(R):
    I = R["idle"]
    if not I:
        return unavailable("Why the GPU is idle", "Needs the <code>%s</code> table (exported automatically from a "
                                                  "<code>--trace</code>)." % T_SUB)
    C = R["cycles"]
    inc = C.get("idle") if C and not C.get("approximate") else None
    rows = []
    for k in IDLE_CLASSES:
        rows.append(("<code>%s</code>" % k, esc(IDLE_LABEL[k]), fmt_ms(ms(I["window"][k])),
                     fmt_ms(ms(inc[k]) / C["n"]) if inc else "—"))
    body = table(["class", "meaning", "window total", "per correlated cycle"], rows, num=(2, 3))
    cs = I["cold_start"]
    body += table(["measure", "value"], [
        ("drains (GPU ran dry, next buffer committed during the gap)", str(I["drains"])),
        ("submit→start after a drain, median / p10 / p90", "%s / %s / %s" % (
            fmt_ms(ms(cs["median_ns"])), fmt_ms(ms(cs["p10_ns"])), fmt_ms(ms(cs["p90_ns"]))) if cs else "—"),
        ("GPU intervals joined to a submission", pct(I["joined"])),
        ("intervals starting >10 µs before their commit (clock-join check)", str(I["precedes_commit"])),
        ("encoders per command buffer, median / max", "%s / %s" % (I["encoders_per_cb"]["median"],
                                                                   I["encoders_per_cb"]["max"])
         if I["encoders_per_cb"] else "—")], num=(1,))
    if R["queue"]:
        body += "<h3>Committed, not yet completed command buffers</h3>" + table(
            ["queue depth", "time", "share of window"],
            [(esc(q["bucket"]), fmt_ms(ms(q["ns"])), pct(q["share"])) for q in R["queue"]], num=(1, 2))
    return card("Why the GPU is idle", body)


def section_shaders(R):
    S = R["shaders"]
    if S is None:
        return unavailable("Named shader time", "No <code>%s</code> table. Capture with a bound shader-timeline "
                                                "template: <code>mst_report.py capture</code>, or "
                                                "<code>bind_shader_timeline_template.py</code>." % T_SHADER)
    if not S.get("rows"):
        return unavailable("Named shader time", "The shader table has no rows for this process. Attach before the "
                                                "first kernel runs, so that pipeline-creation events are retained "
                                                "(references/shader-timeline.md).")
    body = table(["measure", "value"], [
        ("shader rows", f"{S['rows']:,}"),
        ("command buffers with shader rows (covered)", "%s of %s (%s of busy time)" % (
            f"{S['covered_cbs']:,}", f"{S['cbs']:,}", pct(S["coverage"]))),
        ("shader running inside covered buffers", pct(S["covered_shader_frac"])),
        ("in-buffer bubbles, measured in covered buffers", fmt_ms(ms(S["bubbles_covered_ns"]))),
        ("in-buffer bubbles, extrapolated to all busy time", fmt_ms(ms(S["bubbles_ns"])) if S["bubbles_ns"] is not None
         else "—"),
        ("shader time outside this process's command buffers", fmt_ms(ms(S["outside_busy_ns"]))),
        ("unnamed rows", str(S["unnamed_rows"]))], num=(1,))
    body += "<h3>Classes (exclusive = concurrent time split equally; estimate = share × shader-busy time)</h3>" + table(
        ["class", "names", "dispatches", "exclusive (sampled)", "share", "estimate (all busy)"],
        [(esc(k), str(v["names"]), f"{v['n']:,}", fmt_ms(ms(v["exclusive_ns"])), pct(v["share"]),
          fmt_ms(ms(v["est_ns"])) if v.get("est_ns") is not None else "—")
         for k, v in sorted(S["classes"].items(), key=lambda kv: -kv[1]["exclusive_ns"])], num=(1, 2, 3, 4, 5))
    body += "<h3>Top shaders</h3>" + table(
        ["shader", "class", "dispatches", "exclusive", "median"],
        [("<code>%s</code>" % esc(x["name"][:90]), esc(x["class"]), f"{x['n']:,}", fmt_ms(ms(x["exclusive_ns"])),
          fmt_ms(ms(x["median_ns"]))) for x in S["names"][:25]], num=(2, 3, 4))
    body += "<h3>Gaps between shaders inside command buffers</h3>" + table(
        ["bucket", "count", "total"], [(esc(b["bucket"]), f"{b['n']:,}", fmt_ms(ms(b["sum_ns"])))
                                       for b in S["in_buffer_gap_buckets"]], num=(1, 2))
    W, SC = R["work"], R.get("shaders_cycles")
    if W and any(c.get("match") for c in W["classes"]) and SC and R["cycles"] and R["cycles"].get("n"):
        n = R["cycles"]["n"]
        rows = []
        for c in W["classes"]:
            got = SC["classes"].get(c["name"])
            if not got or got.get("est_ns") is None:
                continue
            per = ms(got["est_ns"]) / n
            rows.append((esc(c["name"]), fmt_ms(per), fmt_ms(c["floor_ms"]),
                         "%.2f×" % (per / c["floor_ms"]) if c["floor_ms"] else "—"))
        if rows:
            body += "<h3>Per class against the work model (estimated class time inside correlated cycles / cycles)</h3>" + table(
                ["class", "GPU / cycle", "floor / cycle", "ratio"], rows, num=(1, 2, 3))
    return card("Named shader time", body)


def section_cycles(R):
    C = R["cycles"]
    if not C or C.get("approximate"):
        return unavailable("Where in the cycle", "Needs per-cycle stamps (<code>starts</code>, epoch seconds, one per "
                                                 "<code>cycle_log</code> row) in the driver JSON and the trace's "
                                                 "<code>time-info</code>.")
    n = C["n"]
    body = table(["host phase", "wall / cycle", "GPU busy / cycle", "occupancy", "idle / cycle"],
                 [("<code>%s</code>" % esc(p["key"]), fmt_ms(ms(p["wall_ns"]) / n), fmt_ms(ms(p["busy_ns"]) / n),
                   pct(p["util"]), fmt_ms(ms(p["wall_ns"] - p["busy_ns"]) / n)) for p in C["phases"]],
                 num=(1, 2, 3, 4))
    cl = C["clusters"] or {}
    body += table(["measure", "value"], [
        ("cycles correlated (from index)", "%d (from %d)" % (n, C["first_index"])),
        ("median cycle / median GPU busy", "%s / %s" % (fmt_ms(ms(C["cycle_median_ns"])), fmt_ms(ms(C["busy_median_ns"])))),
        ("in-cycle occupancy (window occupancy)", "%s (%s)" % (pct(C["cross_util"]), pct(R["window"]["util"]))),
        ("leading / trailing idle, median", "%s / %s" % (fmt_ms(ms(C["lead_median_ns"] or 0)),
                                                         fmt_ms(ms(C["trail_median_ns"] or 0)))),
        ("idle clusters (>0.1 ms) per cycle, median / mean / max",
         "%s / %.2f / %s" % (cl.get("median"), cl.get("mean", 0), cl.get("max")) if cl else "—")], num=(1,))
    return card("Where in the cycle — correlated with the driver", body)


def section_projection(P):
    if not P:
        return unavailable("Suite projection", "Pass <code>--suite-e2e</code> (a judge <code>e2e.json</code>) and "
                                               "<code>--cells</code> to map this run onto suite cells.")
    rows = [("<code>%s</code>" % esc(b["bucket"]), "%.1f s" % b["s"], pct(b["suite_share"]))
            for b in sorted(P["buckets"], key=lambda b: -b["s"])]
    body = table(["bucket", "seconds", "share of suite"], rows, num=(1, 2))
    body += "<h3>Cells</h3>" + table(
        ["cell", "decode s", "TTFT s", "source"],
        [(esc(c["cell"]), "%.1f" % c["decode_s"], "%.2f" % c["ttft_s"],
          ("measured: %s" % esc(c["run"]) if not c["assumed"] else "<b>assumed</b> from %s" % esc(c["run"]))
          if c["run"] else "not projected") for c in P["cells"]], num=(1, 2))
    body += "<p class='sub' style='margin-top:10px'>Suite %.1f s; projected decode %.1f s; TTFT %.1f s. %s</p>" % (
        P["suite_s"], P["projected_decode_s"], P["ttft_s"], esc(P["note"]))
    return card("Suite projection — what each bucket is worth", body)


def section_primitives(R):
    D = R["driver"] or {}
    prims = D.get("primitives") or []
    if not prims:
        return ""
    return card("Measured primitives (driver)", table(
        ["primitive", "best", "median", "throughput"],
        [("<code>%s</code>" % esc(p["name"]), fmt_ms(p["best_ms"]), fmt_ms(p["median_ms"]),
          ("%.1f GB/s" % p["GBps"]) if p.get("GBps") else (("%.1f TFLOP/s" % p["TFLOPs"]) if p.get("TFLOPs") else ""))
         for p in prims], num=(1, 2, 3)))


def provenance_rows(R):
    rows = [("pid / process", "%s / %s" % (R["pid"], R["pname"]))]
    for k, f in R["files"].items():
        rows.append(("table %s" % k, "%s  sha256:%s" % (f["path"], (f["sha256"] or "")[:16])))
    if R["export"]:
        rows.append(("trace", "%s (%s bytes)" % (R["export"]["trace"]["path"], f"{R['export']['trace']['bytes']:,}")))
        rows.append(("xctrace", R["export"]["xctrace"]))
    D = R["driver"]
    if D:
        rows.append(("driver", "%s  sha256:%s" % (D["file"]["path"], D["file"]["sha256"][:16])))
        rows.append(("driver commit / mode", "%s / %s" % (D.get("commit"), D.get("mode"))))
        rows.append(("driver env", json.dumps(D.get("env"))))
        rows.append(("phase", D.get("phase")))
    if R["work"]:
        rows.append(("work model", "%s  sha256:%s" % (R["work"]["file"]["path"], R["work"]["file"]["sha256"][:16])))
    return rows


def render_single(R, P, meta):
    W = R["window"]
    out = [head(meta), '<div class="cards">']
    C, I, wf = R["cycles"], R["idle"], R["waterfall"]
    per_cycle = C and C.get("n")
    kp = [(pct(W["util"]), "GPU occupancy (window)")]
    if per_cycle:
        kp.append((fmt_ms(ms(C["wall_ns"] - C["busy_ns"]) / C["n"]), "idle / cycle (traced)"))
    if I and per_cycle and C.get("idle"):
        kp.append((fmt_ms(ms(C["idle"]["host_late"]) / C["n"]), "host late / cycle"))
        if C.get("drains") is not None:
            kp.append(("%.2f" % (C["drains"] / C["n"]), "drains / cycle"))
    if I and I["cold_start"]:
        kp.append((fmt_ms(ms(I["cold_start"]["median_ns"])), "submit→start after drain"))
    SC = R.get("shaders_cycles")
    if SC and SC.get("rows") and per_cycle and SC.get("bubbles_ns") is not None:
        kp.append((fmt_ms(ms(SC["bubbles_ns"]) / C["n"]), "in-buffer bubbles / cycle (est.)"))
    elif R["shaders"] and R["shaders"].get("rows") and R["shaders"].get("covered_shader_frac") is not None:
        kp.append((pct(1 - R["shaders"]["covered_shader_frac"]), "in-buffer bubbles (share)"))
    if R["work"] and wf:
        g = next((r["ms"] for r in wf["rows"] if r["bucket"] == "gpu_above_floor"), None)
        if g is not None:
            kp.append(("%.2f×" % ((R["work"]["floor_ms"] + g) / R["work"]["floor_ms"]), "GPU busy / floor"))
    if R["overhead"] and R["overhead"].get("overhead_frac") is not None:
        kp.append(("%+.1f %%" % (100 * R["overhead"]["overhead_frac"]), "trace overhead"))
    out += ['<div class="kpi"><div class="v">%s</div><div class="l">%s</div></div>' % (esc(v), esc(l)) for v, l in kp]
    out.append("</div>")
    if R["warnings"]:
        out.append("<div class='lim'><h3>Warnings</h3><ul class='obs'>%s</ul></div>"
                   % "".join("<li>%s</li>" % esc(w) for w in R["warnings"]))
    out.append(card("What the trace shows (scoped)", "<ul class='obs'>%s</ul>" % "".join(
        "<li>%s</li>" % f for f in findings(R))))
    out.append(section_waterfall(R))
    out.append(section_projection(P))
    out.append(section_idle(R))
    out.append(card("GPU occupancy over the window", svg_strip(occupancy_bins(R["busy"].m, W["t0_ns"], W["t1_ns"]),
                                                               ms(W["span_ns"]))
                    + "<p class='sub' style='margin:10px 0 0'>Each column is %s; pale = nothing of this process on "
                      "the GPU, dark = a command buffer executing.</p>" % fmt_ms(ms(W["span_ns"]) / 1400)))
    out.append(card("Gaps between command buffers", table(
        ["gap", "count", "total", "share of idle"],
        [(esc(b["bucket"]), f"{b['n']:,}", fmt_ms(ms(b["sum_ns"])), pct(b["share_of_idle"])) for b in W["gap_buckets"]],
        num=(1, 2, 3)) + "<p class='sub' style='margin-top:10px'>These are gaps between <b>command buffers</b>; "
                         "gaps between dispatches inside a buffer need the shader timeline.</p>"))
    cs = W["cb_span"]
    out.append(card("Command-buffer GPU spans", svg_hist(R["spans"], label="command-buffer GPU span")
                    + "<p class='sub' style='margin:10px 0 0'>n=%s · median %s · p10 %s · p90 %s · max %s · top 1 %% "
                      "hold %s. A span holds every dispatch MLX packed into that buffer; it is not one kernel.</p>"
                    % (f"{W['command_buffers']:,}", fmt_ms(ms(cs["median_ns"])), fmt_ms(ms(cs["p10_ns"])),
                       fmt_ms(ms(cs["p90_ns"])), fmt_ms(ms(cs["max_ns"])), pct(cs["top1_share"]))))
    out.append(section_shaders(R))
    out.append(section_cycles(R))
    out.append(section_primitives(R))
    out.append(foot(provenance_rows(R) + [("tool", "mst_report.py %s, Python %s" % (VERSION, platform.python_version()))],
                    LIMITS))
    return "".join(out)


# ============================================================ compare (N arms, replicates, A/A spread)
METRICS = [  # key, label, unit, better (+1 higher is better, -1 lower is better)
    ("util", "GPU occupancy (window)", "%", +1),
    ("cycle_traced_ms", "cycle, traced (correlated)", "ms", -1),
    ("cycle_untraced_ms", "cycle, untraced (driver)", "ms", -1),
    ("overhead_pct", "trace overhead", "%", -1),
    ("busy_pc_ms", "GPU busy / cycle", "ms", -1),
    ("idle_pc_ms", "idle / cycle", "ms", -1),
    ("host_late_pc_ms", "host late / cycle", "ms", -1),
    ("submit_latency_pc_ms", "submit→start / cycle", "ms", -1),
    ("queued_stall_pc_ms", "queued stall / cycle", "ms", -1),
    ("drains_pc", "drains / cycle", "", -1),
    ("cold_start_us", "submit→start after drain, median", "µs", -1),
    ("cbs_pc", "command buffers / cycle", "", 0),
    ("cb_span_median_us", "command-buffer span, median", "µs", 0),
    ("bubbles_pc_ms", "in-buffer bubbles / cycle", "ms", -1),
    ("busy_over_floor", "GPU busy / floor", "×", -1),
    ("tokens_per_cycle", "tokens / cycle (driver)", "", 0),
]


def flat_metrics(R):
    W, C, I = R["window"], R["cycles"], R["idle"]
    m = {"util": 100 * W["util"]}
    n = C["n"] if C and C.get("n") else None
    if n:
        m["cycle_traced_ms"] = ms(C["wall_ns"]) / n
        m["busy_pc_ms"] = ms(C["busy_ns"]) / n
        m["idle_pc_ms"] = ms(C["wall_ns"] - C["busy_ns"]) / n
        if C.get("idle"):
            for k in ("host_late", "submit_latency", "queued_stall"):
                m["%s_pc_ms" % k] = ms(C["idle"][k]) / n
        if C.get("drains") is not None:
            m["drains_pc"] = C["drains"] / n
        if C.get("cold_start_median_ns") is not None:
            m["cold_start_us"] = C["cold_start_median_ns"] / 1e3
        m["cbs_pc"] = W["command_buffers"] / n
        SC = R.get("shaders_cycles") or (R["shaders"] if C.get("approximate") else None)
        if SC and SC.get("rows") and SC.get("bubbles_ns") is not None:
            m["bubbles_pc_ms"] = ms(SC["bubbles_ns"]) / n
    if R["overhead"] and R["overhead"].get("untraced_cycle_ms"):
        m["cycle_untraced_ms"] = R["overhead"]["untraced_cycle_ms"]
        if R["overhead"].get("overhead_frac") is not None:
            m["overhead_pct"] = 100 * R["overhead"]["overhead_frac"]
    if I and I["cold_start"] and "cold_start_us" not in m:
        m["cold_start_us"] = I["cold_start"]["median_ns"] / 1e3
    m["cb_span_median_us"] = W["cb_span"]["median_ns"] / 1e3
    if R["work"] and n:
        m["busy_over_floor"] = (ms(C["busy_ns"]) / n) / R["work"]["floor_ms"]
    if R["driver"] and R["driver"].get("tokens_per_cycle") is not None:
        m["tokens_per_cycle"] = R["driver"]["tokens_per_cycle"]
    return m


def aggregate_arm(name, reps):
    flats = [flat_metrics(r) for r in reps]
    keys = set().union(*flats)
    agg, spread = {}, {}
    for k in keys:
        vals = [f[k] for f in flats if f.get(k) is not None]
        if vals:
            agg[k] = st.median(vals)
            spread[k] = (min(vals), max(vals))
    return {"name": name, "reps": reps, "n": len(reps), "metrics": agg, "spread": spread}


def compare_findings(arms, ref):
    base = arms[ref]
    o = []
    for name, A in arms.items():
        if name == ref:
            continue
        parts = []
        for key, label, unit, better in METRICS:
            b, c = base["metrics"].get(key), A["metrics"].get(key)
            if b is None or c is None or key in ("tokens_per_cycle",):
                continue
            if key in ("util", "cycle_untraced_ms", "idle_pc_ms", "host_late_pc_ms", "busy_pc_ms"):
                parts.append("%s %s → <b>%s</b>" % (label, _fmt_metric(b, unit), _fmt_metric(c, unit)))
        o.append("<b>%s</b> vs %s: %s." % (esc(name), esc(ref), "; ".join(parts) if parts else "no common metrics"))
        tb, tc = base["metrics"].get("tokens_per_cycle"), A["metrics"].get("tokens_per_cycle")
        if tb is not None and tc is not None and abs(tb - tc) > 1e-6:
            o.append("<b>%s</b> emits %.4f tokens/cycle vs %.4f: the arms did different work per cycle; compare "
                     "per-token time, not per-cycle." % (esc(name), tc, tb))
    if base["n"] < 2:
        o.append("<b>Comparability:</b> the reference arm has %d trace. Run-to-run spread is unmeasured, so a delta of a "
                 "few percent cannot be told from noise. Add a second reference trace (A/A)." % base["n"])
    ohs = {n: A["metrics"].get("overhead_pct") for n, A in arms.items() if A["metrics"].get("overhead_pct") is not None}
    if ohs and max(ohs.values()) - min(ohs.values()) > 2:
        o.append("Trace overhead differs across arms (%s): traced per-cycle deltas are biased; read the untraced "
                 "cycle row." % ", ".join("%s %+.1f %%" % (esc(k), v) for k, v in ohs.items()))
    return o


def _fmt_metric(v, unit):
    if v is None:
        return "—"
    if unit == "ms":
        return fmt_ms(v)
    if unit == "µs":
        return "%.0f µs" % v
    if unit == "%":
        return "%.1f %%" % v
    if unit == "×":
        return "%.2f×" % v
    return "%.2f" % v


def render_compare(arms, ref, P, meta):
    names = list(arms)
    base = arms[ref]
    out = [head(meta)]
    warns = ["%s: %s" % (r["name"], w) for n in names for r in arms[n]["reps"] for w in r["warnings"]]
    if warns:
        out.append("<div class='lim'><h3>Warnings</h3><ul class='obs'>%s</ul></div>"
                   % "".join("<li>%s</li>" % esc(w) for w in warns))
    out.append(card("What changed (scoped)", "<ul class='obs'>%s</ul>" % "".join(
        "<li>%s</li>" % f for f in compare_findings(arms, ref))))
    hdr = ["metric"] + ["%s%s (n=%d)" % (n, " · ref" if n == ref else "", arms[n]["n"]) for n in names]
    rows = []
    for key, label, unit, better in METRICS:
        if all(arms[n]["metrics"].get(key) is None for n in names):
            continue
        b = base["metrics"].get(key)
        noise = None
        if base["n"] >= 2 and key in base["spread"]:
            lo, hi = base["spread"][key]
            noise = hi - lo
        cells = [esc(label)]
        for n in names:
            v = arms[n]["metrics"].get(key)
            if v is None:
                cells.append("—")
                continue
            txt = _fmt_metric(v, unit)
            if n != ref and b is not None:
                d = v - b
                cls = ""
                if noise is not None and abs(d) <= noise:
                    cls, tag = "noise", "≤ A/A"
                else:
                    cls = ("pos" if d * better > 0 else "neg" if d * better < 0 else "")
                    tag = ("%+.1f %%" % (100 * d / b)) if b else "%+.2f" % d
                txt += " <span class='%s'>(%s)</span>" % (cls, tag)
            if arms[n]["n"] > 1 and key in arms[n]["spread"]:
                lo, hi = arms[n]["spread"][key]
                txt += "<br><span class='noise'>%s–%s</span>" % (_fmt_metric(lo, unit), _fmt_metric(hi, unit))
            cells.append(txt)
        rows.append(cells)
    out.append(card("Arm by arm (median over replicates; range below)", table(hdr, rows, num=tuple(range(1, len(hdr))))))
    # waterfall per arm (first replicate's structure, median values)
    wrows = []
    for n in names:
        wf = arms[n]["reps"][0]["waterfall"]
        if not wf:
            continue
        med = defaultdict(list)
        for r in arms[n]["reps"]:
            for b in (r["waterfall"] or {}).get("rows", []):
                med[b["bucket"]].append(b["ms"])
        items = [(k, st.median(v)) for k, v in med.items()]
        wrows.append("<h3>%s</h3>%s" % (esc(n), svg_stack(items)))
    if wrows:
        keys = sorted({b["bucket"] for n in names for r in arms[n]["reps"] for b in (r["waterfall"] or {}).get("rows", [])})
        out.append(card("Per-cycle waterfall by arm", "".join(wrows) + svg_legend(keys)))
    all_spans = [s for n in names for r in arms[n]["reps"] for s in r["spans"]]
    lo, hi = (min(all_spans), max(all_spans)) if all_spans else (0, 1)
    out.append(card("Command-buffer GPU spans (shared axis)", "".join(
        svg_hist([s for r in arms[n]["reps"] for s in r["spans"]], lo=lo, hi=hi, label=n,
                 color=["#2f6f8f", "#c46a3a", "#2f7f5f", "#8e6bb0", "#d9a441"][i % 5]) for i, n in enumerate(names))))
    out.append(section_projection(P))
    prov = []
    for n in names:
        for i, r in enumerate(arms[n]["reps"]):
            for k, v in provenance_rows(r):
                prov.append(("%s#%d %s" % (n, i + 1, k), v))
    out.append(foot(prov + [("tool", "mst_report.py %s, Python %s" % (VERSION, platform.python_version()))],
                    LIMITS + ["An A/B across separate traces also differs by capture overhead and machine state; "
                              "deltas inside the reference arm's A/A range are marked ≤ A/A."]))
    return "".join(out)


# ============================================================ JSON
def run_json(R):
    keep = {k: v for k, v in R.items() if k not in ("busy", "spans", "windows")}
    for k in ("shaders", "shaders_cycles"):
        if keep.get(k) and keep[k].get("names"):
            keep[k] = dict(keep[k], names=keep[k]["names"][:200])
    keep["metrics"] = flat_metrics(R)
    keep["findings"] = [re.sub(r"<[^>]+>", "", f) for f in findings(R)]
    return keep


def envelope(kind, payload, argv):
    return {"schema": JSON_SCHEMA, "kind": kind, "tool": {"name": "mst_report.py", "version": VERSION,
                                                          "python": platform.python_version(),
                                                          "platform": platform.platform()},
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "argv": argv,
            "limits": [re.sub(r"<[^>]+>", "", l) for l in LIMITS], **payload}


def write_outputs(html_text, js, out, json_out):
    Path(out).write_text(html_text)
    jp = Path(json_out) if json_out else Path(out).with_suffix(".json")
    jp.write_text(json.dumps(js, indent=1, default=_json_default) + "\n")
    print("wrote %s (%d bytes) and %s" % (out, len(html_text), jp))


def _json_default(o):
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Merged):
        return None
    raise TypeError(type(o).__name__)


# ============================================================ capture / export
def acquire_lock(path, wait_s):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    start = time.time()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.time() - start > wait_s:
                os.close(fd)
                raise ToolError("lock %s busy for %.0f s" % (path, wait_s))
            time.sleep(1)


def load_binder():
    p = Path(__file__).resolve().with_name("bind_shader_timeline_template.py")
    spec = importlib.util.spec_from_file_location("bind_shader_timeline_template", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def capture_plan(a, out):
    tpl = out / "bound.tracetemplate" if a.shader_timeline else INSTALLED_TEMPLATE
    cmd = ["xcrun", "xctrace", "record", "--template", str(tpl), "--time-limit", "%gs" % a.time_limit,
           "--output", str(out / "capture.trace")]
    if a.attach:
        cmd += ["--attach", str(a.attach)]
    else:
        cmd += ["--launch", "--"] + list(a.command)
    return tpl, cmd


def cmd_capture(a):
    if a.command and a.command[0] == "--":
        a.command = a.command[1:]
    if bool(a.attach) == bool(a.command):
        raise InputError("capture needs exactly one of --attach PID or --launch -- CMD ...")
    out = Path(a.out).resolve()
    tpl, cmd = capture_plan(a, out)
    if a.dry_run:
        print(json.dumps({"argv": cmd, "template": str(tpl), "out": str(out), "lock": a.lock if a.command else
                          "held by the attached target (caller asserts)"}, indent=1))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"argv": cmd, "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "xctrace": xctrace_version(),
               "developer_dir": developer_env()["DEVELOPER_DIR"], "macos": platform.mac_ver()[0]}
    if a.shader_timeline:
        receipt["template"] = load_binder().write_template(tpl)
    fd = acquire_lock(a.lock, a.lock_wait) if (a.command and a.lock) else None
    receipt["lock"] = a.lock if fd is not None else "held by the attached target (caller asserts)" if a.attach else None
    try:
        with open(out / "record.stdout", "w") as so, open(out / "record.stderr", "w") as se:
            try:
                p = subprocess.run(cmd, stdout=so, stderr=se, env=developer_env(), timeout=a.time_limit + a.finalize_s)
                receipt["returncode"] = p.returncode
            except subprocess.TimeoutExpired:
                receipt["returncode"] = None
                receipt["status"] = "timed_out"
    finally:
        if fd is not None:
            os.close(fd)
    receipt["ended_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    trace = out / "capture.trace"
    if trace.exists():
        receipt["tables"] = export_all(trace, out / "export")
    receipt["status"] = receipt.get("status") or ("ok" if receipt.get("returncode") == 0 and trace.exists() else "failed")
    (out / "capture.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "returncode", "tables") if k in receipt}, indent=1))
    return 0 if receipt["status"] == "ok" else 3


def export_all(trace, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tables = {}
    for sch in TABLES:
        p = d / ("%s.xml" % sch)
        try:
            export_table(trace, sch, p)
            rows = count_rows(p)
            tables[sch] = {"path": str(p), "bytes": p.stat().st_size, "rows": rows, "sha256": sha256_file(p)}
        except ToolError as e:
            tables[sch] = {"error": str(e)[:300]}
    return tables


def cmd_export(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    tables = export_all(a.trace, out)
    (out / "export.json").write_text(json.dumps({"trace": file_record(a.trace), "xctrace": xctrace_version(),
                                                 "tables": tables}, indent=1) + "\n")
    print(json.dumps(tables, indent=1))
    return 0


# ============================================================ report / compare commands
def run_src_from_args(a):
    return {"name": a.name or "run", "trace": a.trace, "xml": a.xml or [], "gpu_xml": a.gpu_xml,
            "submissions_xml": a.submissions_xml, "shader_xml": a.shader_xml, "timeinfo_xml": a.timeinfo_xml,
            "driver": a.driver, "phase": a.phase, "untraced_phase": a.untraced_phase, "pid": a.pid,
            "work_model": a.work_model, "kernel_classes": a.kernel_classes, "skip_cycles": a.skip_cycles,
            "export_dir": a.export_dir}


def cmd_report(a, argv):
    tmp = a.tmp or str(Path(a.out).resolve().parent)
    R = analyze_run(run_src_from_args(a), tmp)
    P = None
    if a.suite_e2e:
        mapping = {c: (R, False) for c in _cells(a.cells)}
        mapping.update({c: (R, True) for c in _cells(a.assume_cells)})
        if not mapping:
            raise InputError("--suite-e2e needs --cells and/or --assume-cells")
        P = project_suite(a.suite_e2e, mapping)
    meta = {"title": a.title or "Metal System Trace — headroom report", "subtitle": a.subtitle or "",
            "chips": [c for c in ["pid %s (%s)" % (R["pid"], R["pname"]), "window %s" % fmt_ms(ms(R["window"]["span_ns"])),
                                  R["cycles"] and "%d cycles" % R["cycles"]["n"],
                                  R["driver"] and R["driver"].get("commit") and "commit %s" % R["driver"]["commit"][:12]]
                      if c]}
    write_outputs(render_single(R, P, meta), envelope("report", {"run": run_json(R), "projection": P}, argv),
                  a.out, a.json)
    return 0


def _cells(s):
    return [c.strip() for c in (s or "").split(",") if c.strip()]


def arm_sources(spec_arm):
    """An arm's replicates: 'replicates' (each its own trace/driver), or legacy 'traces' sharing one driver."""
    common = {k: v for k, v in spec_arm.items() if k not in ("replicates", "traces", "trace", "name")}
    reps = []
    for i, r in enumerate(spec_arm.get("replicates") or []):
        reps.append(dict(common, **r))
    for t in spec_arm.get("traces") or ([spec_arm["trace"]] if spec_arm.get("trace") else []):
        reps.append(dict(common, trace=t))
    if not reps and any(spec_arm.get(k) for k in ("xml", "xml_dir", "gpu_xml")):
        reps.append(common)
    if not reps:
        raise InputError("arm %r has no trace, replicates or exported XML" % spec_arm.get("name"))
    n = spec_arm["name"]
    for i, r in enumerate(reps):
        r["name"] = n if len(reps) == 1 else "%s#%d" % (n, i + 1)
    return reps


def cmd_compare(a, argv):
    spec = json.loads(Path(a.spec).read_text())
    tmp = a.tmp or str(Path(a.out).resolve().parent)
    arms = {}
    for s in spec["runs"]:
        arms[s["name"]] = aggregate_arm(s["name"], [analyze_run(r, tmp) for r in arm_sources(s)])
    if len(arms) < 2:
        raise InputError("compare needs at least two arms")
    ref = spec.get("reference") or next(iter(arms))
    if ref not in arms:
        raise InputError("reference %r not among arms %s" % (ref, list(arms)))
    P = None
    pj = spec.get("projection")
    if pj:
        mapping = {}
        for cell, v in (pj.get("cells") or {}).items():
            arm = v if isinstance(v, str) else v["arm"]
            mapping[cell] = (arms[arm]["reps"][0], bool(isinstance(v, dict) and v.get("assumed")))
        P = project_suite(pj["e2e"], mapping)
    meta = {"title": a.title or spec.get("title") or "Metal System Trace — comparison",
            "subtitle": a.subtitle or spec.get("subtitle", ""),
            "chips": ["%s: %d trace(s)%s" % (n, A["n"], " · reference" if n == ref else "") for n, A in arms.items()]}
    js = envelope("compare", {"reference": ref, "spec": file_record(a.spec), "projection": P,
                              "arms": {n: {"n": A["n"], "metrics": A["metrics"], "spread": A["spread"],
                                           "replicates": [run_json(r) for r in A["reps"]]} for n, A in arms.items()}},
                  argv)
    write_outputs(render_compare(arms, ref, P, meta), js, a.out, a.json)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description="Metal System Trace -> headroom report (HTML + JSON).")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("report", help="one run")
    r.add_argument("--trace")
    r.add_argument("--xml", nargs="*", help="pre-exported table XMLs (schema read from each file)")
    r.add_argument("--gpu-xml")
    r.add_argument("--submissions-xml")
    r.add_argument("--shader-xml")
    r.add_argument("--timeinfo-xml")
    r.add_argument("--export-dir")
    r.add_argument("--driver", help="in-process driver JSON: {phases: {name: {cycle_log, starts, ...}}, roofline}")
    r.add_argument("--phase")
    r.add_argument("--untraced-phase")
    r.add_argument("--skip-cycles", type=int, default=1)
    r.add_argument("--pid")
    r.add_argument("--name")
    r.add_argument("--work-model", help="floor model JSON (see references/headroom-report.md)")
    r.add_argument("--kernel-classes", help="JSON [{name, match}] mapping shader names to classes")
    r.add_argument("--suite-e2e", help="judge e2e.json for the suite projection")
    r.add_argument("--cells", help="cells this run measures, e.g. e1k/o1024,e1k/o8192")
    r.add_argument("--assume-cells", help="cells projected with this run's fractions (marked assumed)")
    for p in (r,):
        p.add_argument("--out", default="report.html")
        p.add_argument("--json")
        p.add_argument("--title")
        p.add_argument("--subtitle")
        p.add_argument("--tmp")
    c = sub.add_parser("compare", help="N arms from a spec")
    c.add_argument("--spec", required=True)
    c.add_argument("--out", default="compare.html")
    c.add_argument("--json")
    c.add_argument("--title")
    c.add_argument("--subtitle")
    c.add_argument("--tmp")
    k = sub.add_parser("capture", help="record a Metal System Trace (shader timeline on) and export its tables; "
                                       "put --launch -- CMD ... last to launch instead of --attach")
    k.add_argument("--attach", type=int)
    k.add_argument("--out", required=True, help="new directory")
    k.add_argument("--time-limit", type=float, required=True, help="seconds")
    k.add_argument("--no-shader-timeline", dest="shader_timeline", action="store_false")
    k.add_argument("--lock", default=os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock"),
                   help="flock taken for --launch (default $ENGINETAILOR_ACCELERATOR_LOCK or /tmp/enginetailor-metal.lock); "
                        "an attached target must already hold it")
    k.add_argument("--no-lock", dest="lock", action="store_const", const=None,
                   help="launch without taking the accelerator lock (non-model targets only)")
    k.add_argument("--lock-wait", type=float, default=900)
    k.add_argument("--finalize-s", type=float, default=600, help="extra time allowed for xctrace to save")
    k.add_argument("--dry-run", action="store_true")
    k.set_defaults(command=[])
    e = sub.add_parser("export", help="export the report's tables from an existing trace")
    e.add_argument("--trace", required=True)
    e.add_argument("--out", required=True, help="new directory")
    return ap


def legacy_argv(argv):
    """Accept the prototype's flag-only form: --trace/--gpu-xml ... or --compare spec.json."""
    if argv and argv[0] in ("report", "compare", "capture", "export", "-h", "--help"):
        return argv
    if "--compare" in argv:
        i = argv.index("--compare")
        rest = argv[:i] + argv[i + 2:]
        return ["compare", "--spec", argv[i + 1]] + [x for x in rest if x != "--roofline"]
    out, skip = ["report"], False
    for i, x in enumerate(argv):
        if skip:
            skip = False
            continue
        if x == "--roofline":   # prototype floors file: superseded by --work-model
            skip = True
            continue
        out.append(x)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    launch = []
    if argv[:1] == ["capture"] and "--launch" in argv:   # everything after --launch is the target command
        i = argv.index("--launch")
        launch = argv[i + 1:]
        argv_p = argv[:i]
    else:
        argv_p = argv
    a = build_parser().parse_args(legacy_argv(argv_p))
    if a.cmd == "capture":
        a.command = launch
    try:
        if a.cmd == "report":
            if not (a.trace or a.xml or a.gpu_xml):
                raise InputError("report needs --trace, --xml or --gpu-xml")
            return cmd_report(a, argv)
        if a.cmd == "compare":
            return cmd_compare(a, argv)
        if a.cmd == "capture":
            return cmd_capture(a)
        if a.cmd == "export":
            return cmd_export(a)
        build_parser().print_help()
        return 2
    except InputError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    except ToolError as e:
        print("xctrace: %s" % e, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())

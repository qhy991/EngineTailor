#!/usr/bin/env python3
"""Round 104 / #488 — MLX common-operator utilization census on Apple M4.

Measures, for each operator class and each shape rung, how close MLX gets to
**this machine's own measured attainable peak**.  No datasheet number is used
anywhere; every denominator in the report is produced by this script.

Design is pre-registered in PLAN.md next to this file and MUST NOT be changed
after the first measurement.  The three rules that matter:

  1. Denominators are measured here (BF16 matmul peak; 1-read-1-write stream
     peak), never quoted from a spec sheet.
  2. The metric for a cell is chosen by roofline, mechanically: a cell whose
     arithmetic intensity is at or above ``AI* = C_compute / C_bw_rw`` reports
     TFLOP/s against the compute ceiling, otherwise GB/s against the
     read+write bandwidth ceiling.  Both numbers are written to the JSON for
     every cell regardless, so nobody has to trust the selection.
  3. Every operator gets >= 4 shape rungs, so a plateau can be told apart from
     a small-shape point, and a per-call submission floor is measured so that
     "small shapes are launch-dominated" is demonstrated rather than asserted.

Run it under both Metal locks, from the repo root:

    python -m orchestrate.lock_run \
        --lock /tmp/enginetailor-metal.lock \
        --lock ~/.cache/enginetailor/metal-measure.lock -- \
        <venv>/bin/python experiments/mlx-op-utilization-20261117/probe_ops.py \
            --out /tmp/r104/census.json --budget-s 2400

Zero model loading, zero tensors written to disk: the only artifact is the
JSON receipt.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

import mlx.core as mx

# --------------------------------------------------------------- machine ----

def _sh(argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True).stdout
    except Exception:
        return ""


def swapouts():
    m = re.search(r"Swapouts:\s+([\d,]+)", _sh(["/usr/bin/vm_stat"]))
    return int(m.group(1).replace(",", "")) if m else -1


def thermal():
    m = re.search(r"(\d+)\s*$", _sh(["/usr/bin/notifyutil", "-g",
                                     "com.apple.system.thermalpressurelevel"]))
    return int(m.group(1)) if m else -1


def host_snapshot():
    sw = re.search(r"used = ([\d.]+)([MG])", _sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"]))
    return {
        "epoch": time.time(),
        "swapouts": swapouts(),
        "swap_used_mb": (float(sw.group(1)) * (1024 if sw.group(2) == "G" else 1)) if sw else -1.0,
        "thermal": thermal(),
        "load": list(os.getloadavg()),
        "mlx_active_mb": round(mx.get_active_memory() / 1e6, 1),
        "mlx_peak_mb": round(mx.get_peak_memory() / 1e6, 1),
    }


# ---------------------------------------------------------------- timing ----

def time_fn(fn, reps):
    """Repo-standard op timing: one call plus one eval per sample.

    Same shape as experiments/qwen-image21-sdpa-20261106/probe_sdpa.py:172 so
    numbers here are comparable with the already-merged receipts.  Each sample
    therefore contains one submission and one completion sync, which is what
    production pays per call.
    """
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        samples.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(samples)
    return {
        "reps": reps,
        "median_ms": med,
        "min_ms": min(samples),
        "max_ms": max(samples),
        "spread_rel": (max(samples) - min(samples)) / med if med > 0 else -1.0,
        "samples_ms": [round(s, 6) for s in samples],
    }


def warm(fn):
    mx.eval(fn())


ESIZE = {mx.bfloat16: 2, mx.float16: 2, mx.float32: 4, mx.uint32: 4, mx.int32: 4}


# ------------------------------------------------------------- the census ---

class Census:
    """Collects cells, enforces the wall-clock budget, owns the JSON."""

    def __init__(self, budget_s, reps):
        self.t_start = time.time()
        self.budget_s = budget_s
        self.reps = reps
        self.cells = []
        self.ceilings = {}
        self.floor = {}
        self.sections = []
        self.stopped_early = None

    # -- budget ---------------------------------------------------------
    def left(self):
        return self.budget_s - (time.time() - self.t_start)

    def check(self, label):
        if self.left() <= 0:
            self.stopped_early = label
            return False
        return True

    # -- sections (swapout / thermal guarded) ----------------------------
    def section(self, name, body):
        """Run one op section bracketed by host snapshots.

        PLAN section 7: a section whose swapouts move by more than 2000 pages
        is marked VOID rather than quietly kept.
        """
        if not self.check(name):
            print(f"[budget] skipping section {name}", flush=True)
            return
        before = host_snapshot()
        t0 = time.time()
        n0 = len(self.cells)
        try:
            body()
            err = None
        except Exception as exc:          # a broken section must not lose the rest
            err = f"{type(exc).__name__}: {exc}"
            print(f"[error] section {name}: {err}", flush=True)
        after = host_snapshot()
        moved = after["swapouts"] - before["swapouts"]
        void = moved > 2000
        for c in self.cells[n0:]:
            c["section"] = name
            c["void"] = void
        rec = {"name": name, "before": before, "after": after,
               "swapouts_delta": moved, "void": void,
               "wall_s": round(time.time() - t0, 2), "error": err,
               "cells": len(self.cells) - n0}
        self.sections.append(rec)
        flag = "  VOID(swapouts)" if void else ""
        print(f"[section] {name}: {rec['cells']} cells, {rec['wall_s']}s, "
              f"swapouts {moved:+d}{flag}", flush=True)
        mx.clear_cache()

    # -- one measured cell ----------------------------------------------
    def cell(self, op, shape_label, source, phase, call, flops, rbytes,
             reps=None, note=""):
        """Time one (op, shape) and record BOTH metrics for it.

        `flops`  : useful FLOP for this call (0 if the op does no arithmetic
                   worth counting, e.g. a copy).
        `rbytes` : ideal traffic in bytes (each input read once, each output
                   written once).  PLAN section 4 -- a kernel that re-reads
                   moves more bytes than this, so the GB/s figure computed from
                   it is a LOWER bound on real bandwidth utilization.
        """
        reps = reps or self.reps
        fn = call
        warm(fn)
        st = time_fn(fn, reps)
        ms = st["median_ms"]
        sec = ms / 1000.0
        row = {
            "op": op, "shape": shape_label, "source": source, "phase": phase,
            "median_ms": round(ms, 6), "min_ms": round(st["min_ms"], 6),
            "max_ms": round(st["max_ms"], 6),
            "spread_rel": round(st["spread_rel"], 4), "reps": reps,
            "flops": flops, "bytes": rbytes,
            "tflops": (flops / sec / 1e12) if flops else None,
            "gbs": (rbytes / sec / 1e9) if rbytes else None,
            "ai": (flops / rbytes) if (flops and rbytes) else None,
            "note": note,
        }
        self.cells.append(row)
        disp = []
        if row["tflops"] is not None:
            disp.append(f"{row['tflops']:.3f} TF/s")
        if row["gbs"] is not None:
            disp.append(f"{row['gbs']:.1f} GB/s")
        print(f"    {op:22s} {shape_label:26s} {ms:9.4f} ms  " + "  ".join(disp),
              flush=True)
        return row

    def score(self):
        """Attach the roofline verdict to every cell.  PLAN section 2.

        Mechanical: compute AI, compare it with AI* = C_compute / C_bw_rw, and
        let that -- not how the number looks -- pick which utilization the
        report is allowed to quote.  Both utilizations stay on the row either
        way, so the selection is auditable from the JSON alone.
        """
        c_comp = self.ceilings.get("C_compute_tflops")
        c_bw = self.ceilings.get("C_bw_rw_gbs")
        if not c_comp or not c_bw:
            return
        ai_star = c_comp * 1e12 / (c_bw * 1e9)
        t_floor = self.floor.get("t_floor_ms")
        # The bandwidth ceiling is itself a function of transfer size, so a
        # 32 MB op judged against the 1 GiB plateau is being charged for a size
        # effect the stream kernel pays too.  Keep the plateau as the headline
        # denominator (PLAN section 1.2) and carry the size-matched rung beside
        # it as the diagnostic that separates "small transfer" from "bad kernel".
        sweep = sorted(((r["mb"] * 1024 * 1024 * 2, r["gbs"])
                        for r in self.ceilings.get("stream_rw", [])),
                       key=lambda x: x[0])
        for c in self.cells:
            c["util_compute"] = (c["tflops"] / c_comp) if c["tflops"] else None
            c["util_bw"] = (c["gbs"] / c_bw) if c["gbs"] else None
            if c["ai"] is None:
                c["metric"] = "tflops" if c["tflops"] else "gbs"
            else:
                c["metric"] = "tflops" if c["ai"] >= ai_star else "gbs"
            c["utilization"] = c["util_compute"] if c["metric"] == "tflops" else c["util_bw"]
            # Floor-subtracted utilization: an UPPER bound on kernel-only
            # efficiency, used only to tell a launch-dominated small shape
            # apart from a genuinely poor kernel.
            if t_floor and c["median_ms"] > t_floor:
                sec = (c["median_ms"] - t_floor) / 1000.0
                tf = (c["flops"] / sec / 1e12) if c["flops"] else None
                gb = (c["bytes"] / sec / 1e9) if c["bytes"] else None
                c["util_floor_sub"] = ((tf / c_comp) if c["metric"] == "tflops" and tf
                                       else ((gb / c_bw) if gb else None))
            else:
                c["util_floor_sub"] = None
            # Nearest stream rung at or below this cell's traffic; the smallest
            # rung when the cell is smaller than all of them.
            if c["gbs"] and sweep:
                below = [g for b, g in sweep if b <= c["bytes"]]
                ref = below[-1] if below else sweep[0][1]
                c["bw_ceiling_size_matched_gbs"] = ref
                c["util_bw_size_matched"] = c["gbs"] / ref
            else:
                c["bw_ceiling_size_matched_gbs"] = None
                c["util_bw_size_matched"] = None

    def dump(self, path):
        self.score()
        out = {
            "schema": "enginetailor.mlx-op-utilization.v1",
            "issue": 488,
            "plan": "experiments/mlx-op-utilization-20261117/PLAN.md",
            "machine": {
                "cpu": _sh(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
                "memsize": _sh(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip(),
                "os": platform.mac_ver()[0],
                "build": _sh(["/usr/bin/sw_vers", "-buildVersion"]).strip(),
                "python": sys.version.split()[0],
                "mlx": mx.__version__,
                "device": str(mx.default_device()),
            },
            "protocol": {
                "timing": "per sample: one call + mx.eval (submission + completion sync)",
                "warmup": "one mx.eval per (op, shape) before sampling, excluded",
                "stat": "median over reps; min/max and (max-min)/median reported",
                "bytes": "ideal traffic: each input read once, each output written once "
                         "-> reported GB/s is a LOWER bound on real bandwidth use",
                "denominators": "measured on this machine by this script; no datasheet value used",
            },
            "reps_default": self.reps,
            "budget_s": self.budget_s,
            "stopped_early_at": self.stopped_early,
            "wall_s": round(time.time() - self.t_start, 2),
            "ceilings": self.ceilings,
            "submission_floor": self.floor,
            "sections": self.sections,
            "cells": self.cells,
        }
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"\n[done] {len(self.cells)} cells -> {path}", flush=True)
        return out


# =============================================================== Part 1 =====
# Ceilings.  PLAN section 1.  These run FIRST and everything else divides by
# them, so a bad machine state shows up here rather than silently inflating
# every utilization downstream.

def part1_ceilings(C):
    def body():
        # ---- compute ceiling: BF16 matmul -----------------------------
        # Shape set matches runs/qwen-image21-round8-sdpa-m4-20261106 section
        # 6.1, which took the best of {4096, 1024, 2304} x 4096 x 4096 as its
        # denominator and recorded 3.6099 TFLOP/s at 2304x4096x4096 on this
        # same machine.  Measuring only cubic shapes would set the denominator
        # ~4% low and inflate every utilization below it, and would also make
        # these numbers incomparable with that already-merged 87.1%/90.0%.
        comp = []
        for (m, k, n), reps in [((4096, 4096, 4096), 9), ((2304, 4096, 4096), 9),
                                ((1024, 4096, 4096), 9), ((8192, 8192, 8192), 5)]:
            mx.random.seed(1234)
            a = mx.random.normal((m, k)).astype(mx.bfloat16)
            b = mx.random.normal((n, k)).astype(mx.bfloat16)
            mx.eval(a, b)
            fn = lambda a=a, b=b: a @ b.T
            warm(fn)
            st = time_fn(fn, reps)
            tf = 2.0 * m * k * n / (st["median_ms"] / 1000.0) / 1e12
            comp.append({"shape": [m, k, n], "dtype": "bfloat16",
                         "median_ms": round(st["median_ms"], 6),
                         "min_ms": round(st["min_ms"], 6),
                         "max_ms": round(st["max_ms"], 6),
                         "spread_rel": round(st["spread_rel"], 4),
                         "reps": reps, "tflops": tf})
            print(f"    ceiling matmul bf16 {m}^3: {st['median_ms']:.4f} ms "
                  f"= {tf:.4f} TFLOP/s  (spread {st['spread_rel']*100:.1f}%)", flush=True)
            del a, b
            mx.clear_cache()
        # fp16 cross-check only, never a denominator
        mx.random.seed(1234)
        a = mx.random.normal((4096, 4096)).astype(mx.float16)
        b = mx.random.normal((4096, 4096)).astype(mx.float16)
        mx.eval(a, b)
        fn = lambda: a @ b.T
        warm(fn)
        st = time_fn(fn, 9)
        tf16 = 2.0 * 4096 ** 3 / (st["median_ms"] / 1000.0) / 1e12
        print(f"    cross-check matmul fp16 4096^3: {tf16:.4f} TFLOP/s", flush=True)
        del a, b
        mx.clear_cache()

        # ---- bandwidth ceilings: size sweep to find the plateau --------
        # PLAN section 0: 1 GB buffers are not safe on this 16 GiB host with
        # 4.66 GiB of swap already in use, so the plateau is located by
        # measurement instead of assumed.
        # Rungs run to 1 GiB because the first pass stopped at 256 MB and the
        # curve was still climbing (24 -> 65 -> 76 -> 94 GB/s); cross_entropy
        # then measured 101 GB/s, i.e. above that ceiling, which proves 256 MB
        # is not the plateau.  A denominator a real op can exceed is not a
        # denominator.  1 GiB is the size the repo's own 96.67 GB/s copy
        # reference used (runs/minicpm-prefill-gemm-efficiency/RESULT.md:58),
        # so it is known to fit on this host.
        rw, rd = [], []
        for mb in (4, 16, 64, 256, 512, 1024):
            nelem = mb * 1024 * 1024 // 2          # bfloat16
            x = mx.random.normal((nelem,)).astype(mx.bfloat16)
            mx.eval(x)
            f_rw = lambda x=x: mx.negative(x)      # 1 read + 1 write
            warm(f_rw)
            s = time_fn(f_rw, 9)
            g = 2 * x.nbytes / (s["median_ms"] / 1000.0) / 1e9
            rw.append({"mb": mb, "median_ms": round(s["median_ms"], 6),
                       "spread_rel": round(s["spread_rel"], 4), "gbs": g,
                       "traffic": "2*nbytes (1R+1W)"})
            f_rd = lambda x=x: mx.sum(x)           # 1 read, scalar write
            warm(f_rd)
            s2 = time_fn(f_rd, 9)
            g2 = x.nbytes / (s2["median_ms"] / 1000.0) / 1e9
            rd.append({"mb": mb, "median_ms": round(s2["median_ms"], 6),
                       "spread_rel": round(s2["spread_rel"], 4), "gbs": g2,
                       "traffic": "1*nbytes (pure read)"})
            print(f"    ceiling stream {mb:4d} MB: R+W {g:7.1f} GB/s   "
                  f"read {g2:7.1f} GB/s", flush=True)
            del x
            mx.clear_cache()

        c_comp = max(r["tflops"] for r in comp)
        c_rw = max(r["gbs"] for r in rw)
        c_rd = max(r["gbs"] for r in rd)
        # Did the stream sweep actually flatten?  If the top two rungs differ by
        # more than 3% the curve is still climbing and C_bw_rw is a lower bound,
        # which makes every bandwidth utilization below it an upper bound.
        top2 = sorted(rw, key=lambda r: r["mb"])[-2:]
        gap = abs(top2[-1]["gbs"] - top2[0]["gbs"]) / max(top2[-1]["gbs"], 1e-9)
        plateaued = gap <= 0.03
        C.ceilings = {
            "compute_matmul_bf16": comp,
            "compute_matmul_fp16_4096_crosscheck_tflops": tf16,
            "stream_rw": rw,
            "stream_read": rd,
            "C_compute_tflops": c_comp,
            "C_bw_rw_gbs": c_rw,
            "C_bw_read_gbs": c_rd,
            "stream_rw_plateaued": plateaued,
            "stream_rw_top_two_gap": gap,
            "stream_rw_plateau_note": (
                "top two rungs agree within 3%: C_bw_rw is the plateau"
                if plateaued else
                "top two rungs still differ by >3%: the sweep has NOT "
                "plateaued, C_bw_rw is a LOWER bound, and every bandwidth "
                "utilization computed against it is an UPPER bound"),
            "AI_star_flop_per_byte": c_comp * 1e12 / (c_rw * 1e9),
            "note": "C_compute is the best of the four matmul shapes, the same "
                    "best-of rule round 8 used. C_bw_rw is the best read+write "
                    "stream rung and is the denominator for every bandwidth op "
                    "(matching traffic class). C_bw_read is diagnostic only.",
            "prior_band_this_machine_tflops": {
                "range": [3.295, 3.610],
                "cites": [
                    "runs/qwen-image21-timeline-m4-512-20261105/RESULT.md:181 (3.2949664, 4096^3)",
                    "runs/qwen-image21-round24-gemm-20261108/RESULT.md:24 (3.335-3.389, 4096^3)",
                    "runs/minicpm-prefill-gemm-efficiency/RESULT.md:58 (3.4089-3.4937, 4096^3)",
                    "runs/minicpm-prefill-small-m-gemm/RESULT.md:148 (3.4970, 4096^3)",
                    "runs/clef-gdn-inspection-20261112/RESULT.md:113 (3.573, M=512)",
                    "runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md:224 (3.6099, 2304x4096x4096)",
                ],
                "note": "Spread across rounds is ~9.5% at the same 4096^3 shape "
                        "(3.295 vs 3.607), so a single historical value is not a "
                        "usable guard. A measurement outside this whole band "
                        "means the machine state must be explained in RESULT.",
            },
            "external_reference_not_remeasured": {
                "MPP_8192_cubed_tflops": 3.468,
                "cite": "runs/qwen-image21-round24-gemm-20261108/RESULT.md:25",
                "status": "quoted, NOT re-measured this round",
            },
        }
        print(f"\n    => C_compute = {c_comp:.4f} TFLOP/s   "
              f"C_bw_rw = {c_rw:.1f} GB/s   "
              f"AI* = {C.ceilings['AI_star_flop_per_byte']:.2f} FLOP/byte\n", flush=True)

    C.section("ceilings", body)


# =============================================================== Part 1b ====
# Submission floor.  PLAN section 3.1 -- measured at several trivial shapes so
# that "it is shape-independent" is shown, not assumed, before it is ever
# subtracted from anything.

def part1b_floor(C):
    def body():
        rows = []
        for n in (1, 16, 256, 4096):
            x = mx.random.normal((n,)).astype(mx.bfloat16)
            mx.eval(x)
            fn = lambda x=x: mx.negative(x)
            warm(fn)
            st = time_fn(fn, 99)
            rows.append({"n": n, "median_ms": round(st["median_ms"], 6),
                         "min_ms": round(st["min_ms"], 6),
                         "spread_rel": round(st["spread_rel"], 4)})
            print(f"    floor n={n:5d}: {st['median_ms']:.4f} ms "
                  f"(min {st['min_ms']:.4f})", flush=True)
        med = statistics.median([r["median_ms"] for r in rows])
        span = max(r["median_ms"] for r in rows) - min(r["median_ms"] for r in rows)
        C.floor = {
            "rows": rows,
            "t_floor_ms": med,
            "shape_span_ms": span,
            "shape_independent": span < 0.25 * med,
            "meaning": "host submit + enqueue + completion sync + a minimal kernel",
            "caveat": "subtracting it yields an UPPER bound on kernel-only "
                      "utilization, because the floor also contains a little "
                      "real kernel time",
        }
        print(f"    => t_floor = {med:.4f} ms, shape span {span:.4f} ms, "
              f"shape-independent={C.floor['shape_independent']}\n", flush=True)

    C.section("submission_floor", body)


# =============================================================== Part 2 =====
# Operator census.  Ordered by importance so that a budget stop loses the
# least valuable rows.

QI = "qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1"
MC = "minicpm5-2b-m4-bf16-agent-v1"
JEV = "minicpm-ocr-jev-m1pro-bf16-v1 (shape only; measured on M4, not its host)"
CLEF = "clef-flash9b-4bit-m4-text-b1-4k-v1"
SYN = "synthetic-small (curve only, not a production shape)"

BF = mx.bfloat16


def _mk(shape, dtype=BF, seed=1234):
    """Random operand, generated directly in the target dtype.

    Going through float32 would double-allocate the largest tensors here (the
    130k x 2048 embedding table is 535 MB in bf16, 1.07 GB in f32), which this
    16 GiB host with 4.66 GiB of swap already in use cannot afford.
    """
    mx.random.seed(seed)
    try:
        a = mx.random.normal(shape, dtype=dtype)
    except (TypeError, ValueError):
        a = mx.random.normal(shape).astype(dtype)
    mx.eval(a)
    return a


def sec_gemm(C):
    """Dense BF16 projection GEMM: the compute reference op.

    M starts at 64 because that is where this machine's roofline crossover
    puts the operation into the compute regime (AI ~60 against AI* ~38).  The
    M=1 decode case is a genuinely different regime -- the weight matrix is
    streamed once and almost no arithmetic is reused -- so it is its own
    operator class in sec_gemv rather than a low rung of this curve.  Mixing
    them would put compute-% and bandwidth-% in one plateau.
    """
    def body():
        for (k, n), src in [((4096, 4096), QI), ((12288, 4096), QI),
                            ((2048, 2048), MC)]:
            w = _mk((n, k))
            for m, phase in [(64, SYN), (448, "prefill"), (1024, "prefill"),
                             (2304, "prefill"), (4096, "prefill")]:
                x = _mk((m, k), seed=7)
                C.cell("gemm.bf16", f"M{m}xK{k}xN{n}",
                       src if phase != SYN else SYN, phase,
                       lambda x=x, w=w: x @ w.T,
                       flops=2.0 * m * k * n,
                       rbytes=(m * k + k * n + m * n) * 2)
                del x
            del w
            mx.clear_cache()
    C.section("gemm.bf16", body)


def sec_gemv(C):
    """M=1 decode projections: the weight stream, not the arithmetic.

    Swept over K so the bandwidth regime gets four rungs of its own (16 / 33 /
    67 / 100 MB of weight traffic) instead of appearing as a single point
    hanging off the bottom of a GEMM curve.
    """
    def body():
        n = 4096
        for k, src in [(2048, MC), (4096, QI), (8192, SYN), (12288, QI)]:
            w = _mk((n, k))
            x = _mk((1, k), seed=7)
            C.cell("gemv.bf16", f"M1xK{k}xN{n}", src, "decode",
                   lambda x=x, w=w: x @ w.T,
                   flops=2.0 * 1 * k * n,
                   rbytes=(1 * k + k * n + 1 * n) * 2)
            wq, s, b = mx.quantize(w, group_size=64, bits=4)
            mx.eval(wq, s, b)
            C.cell("gemv.q4_g64", f"M1xK{k}xN{n}", src, "decode",
                   lambda x=x, wq=wq, s=s, b=b: mx.quantized_matmul(
                       x, wq, s, b, transpose=True, group_size=64, bits=4),
                   flops=2.0 * 1 * k * n,
                   rbytes=int(1 * k * 2 + k * n * 4 / 8 + 2 * (k * n / 64) * 2
                              + 1 * n * 2))
            del w, x, wq, s, b
            mx.clear_cache()
    C.section("gemv.decode", body)


def sec_qgemm(C):
    """Quantized GEMM, the format each target actually ships."""
    def body():
        for (k, n), bits, src in [((4096, 4096), 4, QI), ((12288, 4096), 4, QI),
                                  ((4096, 4096), 4, CLEF), ((2048, 2048), 8, MC)]:
            w = _mk((n, k))
            wq, scales, biases = mx.quantize(w, group_size=64, bits=bits)
            mx.eval(wq, scales, biases)
            del w
            wbytes = k * n * bits / 8 + 2 * (k * n / 64) * 2
            # M=1 lives in sec_gemv for the same regime reason as sec_gemm.
            for m, phase in [(64, SYN), (448, "prefill"), (1024, "prefill"),
                             (2304, "prefill"), (4096, "prefill")]:
                x = _mk((m, k), seed=7)
                C.cell(f"gemm.q{bits}_g64", f"M{m}xK{k}xN{n}",
                       src if phase != SYN else SYN, phase,
                       lambda x=x, wq=wq, s=scales, b=biases, bits=bits:
                           mx.quantized_matmul(x, wq, s, b, transpose=True,
                                               group_size=64, bits=bits),
                       flops=2.0 * m * k * n,
                       rbytes=int(m * k * 2 + wbytes + m * n * 2))
                del x
            del wq, scales, biases
            mx.clear_cache()
    C.section("gemm.quantized", body)


def sec_dequant_split(C):
    """PLAN section 4: split out what the fused dequant costs.

    Not a utilization number -- a decomposition.  Fused quantized_matmul vs
    an explicit dequantize-then-matmul over identical weights.
    """
    def body():
        k, n, bits = 4096, 4096, 4
        w = _mk((n, k))
        wq, s, b = mx.quantize(w, group_size=64, bits=bits)
        mx.eval(wq, s, b)
        del w
        for m in (1, 448, 2304):
            x = _mk((m, k), seed=7)
            C.cell("qmm.fused", f"M{m}xK{k}xN{n}", QI, "both",
                   lambda x=x: mx.quantized_matmul(x, wq, s, b, transpose=True,
                                                   group_size=64, bits=bits),
                   flops=2.0 * m * k * n, rbytes=0, note="fused dequant+GEMM")
            C.cell("qmm.dequant_then_matmul", f"M{m}xK{k}xN{n}", QI, "both",
                   lambda x=x: x @ mx.dequantize(wq, s, b, group_size=64,
                                                 bits=bits).T,
                   flops=2.0 * m * k * n, rbytes=0,
                   note="explicit dequantize then dense matmul (same math)")
            C.cell("dequant.only", f"K{k}xN{n}", QI, "both",
                   lambda: mx.dequantize(wq, s, b, group_size=64, bits=bits),
                   flops=0, rbytes=int(k * n * bits / 8 + 2 * (k * n / 64) * 2
                                       + k * n * 2),
                   note="dequantize alone")
            del x
        del wq, s, b
        mx.clear_cache()
    C.section("quantized.decomposition", body)


def sec_sdpa_prefill(C):
    def body():
        # qwen-image21: 32 heads, D=128, no mask
        # Tq=55 (the frozen text prefix) sits below this machine's roofline
        # crossover and is reported as a bandwidth cell; 1536 and 3072 are
        # curve-only rungs added so the compute regime has four of its own.
        for tq, tkv, lab in [(55, 55, "text-55"), (448, 448, "T448"),
                             (1024, 1079, "image-512"),
                             (1536, 1591, "curve-only"),
                             (2304, 2359, "image-1024x576"),
                             (3072, 3127, "curve-only")]:
            B, H, D = 1, 32, 128
            q = _mk((B, H, tq, D)); k = _mk((B, H, tkv, D), seed=5)
            v = _mk((B, H, tkv, D), seed=9)
            C.cell("sdpa.prefill.d128", f"H32 Tq{tq} Tkv{tkv} D128",
                   SYN if lab == "curve-only" else QI, "prefill",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=D ** -0.5),
                   flops=4.0 * B * H * tq * tkv * D,
                   rbytes=(2 * B * H * tq * D + 2 * B * H * tkv * D) * 2,
                   note=lab)
            del q, k, v
            mx.clear_cache()
        # clef-flash9b: 16 q / 4 kv, D=256, causal
        for t in (367, 853, 1873, 3514):
            B, H, HK, D = 1, 16, 4, 256
            q = _mk((B, H, t, D)); k = _mk((B, HK, t, D), seed=5)
            v = _mk((B, HK, t, D), seed=9)
            C.cell("sdpa.prefill.d256", f"H16/kv4 T{t} D256 causal", CLEF, "prefill",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=D ** -0.5, mask="causal"),
                   flops=4.0 * B * H * t * t * D * 0.5,
                   rbytes=(2 * B * H * t * D + 2 * B * HK * t * D) * 2,
                   note="causal: FLOP counted over the lower triangle only")
            del q, k, v
            mx.clear_cache()
    C.section("sdpa.prefill", body)


def sec_sdpa_decode(C):
    """q_len=1: KV reads dominate, so this is a bandwidth op (PLAN section 2)."""
    def body():
        for tkv in (512, 1079, 2359, 4096):
            B, H, HK, D = 1, 32, 32, 128
            q = _mk((B, H, 1, D)); k = _mk((B, HK, tkv, D), seed=5)
            v = _mk((B, HK, tkv, D), seed=9)
            C.cell("sdpa.decode.d128", f"H32/kv32 Tkv{tkv} D128", QI, "decode",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=D ** -0.5),
                   flops=4.0 * B * H * 1 * tkv * D,
                   rbytes=(2 * B * HK * tkv * D + 2 * B * H * D) * 2)
            del q, k, v
            mx.clear_cache()
        for tkv in (367, 853, 1873, 3514):
            B, H, HK, D = 1, 16, 4, 256
            q = _mk((B, H, 1, D)); k = _mk((B, HK, tkv, D), seed=5)
            v = _mk((B, HK, tkv, D), seed=9)
            C.cell("sdpa.decode.d256", f"H16/kv4 Tkv{tkv} D256", CLEF, "decode",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=D ** -0.5),
                   flops=4.0 * B * H * 1 * tkv * D,
                   rbytes=(2 * B * HK * tkv * D + 2 * B * H * D) * 2)
            del q, k, v
            mx.clear_cache()
    C.section("sdpa.decode", body)


def sec_norm(C):
    def body():
        for d, src in [(2048, MC), (4096, QI)]:
            w = _mk((d,))
            for t in (1, 64, 448, 1024, 2304, 4096):
                x = _mk((t, d), seed=3)
                phase = "decode" if t == 1 else ("prefill" if t >= 448 else SYN)
                C.cell("rms_norm", f"T{t}xD{d}", src if phase != SYN else SYN, phase,
                       lambda x=x, w=w: mx.fast.rms_norm(x, w, 1e-6),
                       flops=0, rbytes=(2 * t * d + d) * 2)
                if d == 4096:
                    C.cell("layer_norm", f"T{t}xD{d}", QI, phase,
                           lambda x=x, w=w: mx.fast.layer_norm(x, w, None, 1e-6),
                           flops=0, rbytes=(2 * t * d + d) * 2)
                del x
            del w
            mx.clear_cache()
    C.section("norm", body)


def sec_elementwise(C):
    def body():
        for d, src in [(4096, QI), (12288, QI)]:
            for t in (1, 64, 448, 1024, 2304, 4096):
                phase = "decode" if t == 1 else ("prefill" if t >= 448 else SYN)
                s = src if phase != SYN else SYN
                x = _mk((t, d), seed=3)
                y = _mk((t, d), seed=4)
                C.cell("elem.add", f"T{t}xD{d}", s, phase,
                       lambda x=x, y=y: x + y, flops=0, rbytes=3 * t * d * 2)
                C.cell("elem.silu", f"T{t}xD{d}", s, phase,
                       lambda x=x: x * mx.sigmoid(x), flops=0,
                       rbytes=2 * t * d * 2,
                       note="x*sigmoid(x): 1R+1W ideal; MLX may not fuse it")
                C.cell("elem.gelu", f"T{t}xD{d}", s, phase,
                       lambda x=x: mx.erf(x), flops=0, rbytes=2 * t * d * 2,
                       note="erf as the transcendental 1R+1W probe")
                del x, y
            mx.clear_cache()
    C.section("elementwise", body)


def sec_elem_decompose(C):
    """Why the composite `x * sigmoid(x)` sits far below the unary ops.

    Pass 1 put elem.silu at a 38.5 GB/s plateau while mx.erf, a single
    transcendental kernel over the same bytes, reached 87.5.  The hypothesis is
    that MLX does not fuse the composite, so it runs sigmoid and multiply as
    separate kernels and moves roughly twice the ideal traffic.  That is
    testable: time each half alone at the same shape and see whether their
    times add up to the composite's.
    """
    def body():
        t, d = 4096, 12288
        x = _mk((t, d), seed=3)
        y = _mk((t, d), seed=4)
        n = t * d
        C.cell("elemdec.sigmoid_only", f"T{t}xD{d}", QI, "both",
               lambda: mx.sigmoid(x), flops=0, rbytes=2 * n * 2,
               note="one unary kernel, 1R+1W")
        C.cell("elemdec.mul_only", f"T{t}xD{d}", QI, "both",
               lambda: x * y, flops=0, rbytes=3 * n * 2,
               note="one binary kernel, 2R+1W")
        C.cell("elemdec.silu_composite", f"T{t}xD{d}", QI, "both",
               lambda: x * mx.sigmoid(x), flops=0, rbytes=2 * n * 2,
               note="bytes counted as the IDEAL 1R+1W a fused silu would move")
        C.cell("elemdec.silu_actual_traffic", f"T{t}xD{d}", QI, "both",
               lambda: x * mx.sigmoid(x), flops=0, rbytes=5 * n * 2,
               note="same call, bytes counted as two unfused kernels really "
                    "move them: sigmoid 1R+1W then multiply 2R+1W")
        del x, y
        mx.clear_cache()
    C.section("elementwise.decomposition", body)


def sec_softmax(C):
    def body():
        B, H = 1, 32
        for tq, tkv in [(55, 55), (448, 448), (1024, 1079), (2304, 2359)]:
            x = _mk((B, H, tq, tkv), dtype=mx.float32, seed=3)
            C.cell("softmax.f32", f"B1 H32 {tq}x{tkv}", QI, "prefill",
                   lambda x=x: mx.softmax(x, axis=-1),
                   flops=0, rbytes=2 * x.size * 4)
            del x
            mx.clear_cache()
    C.section("softmax", body)


def sec_rope(C):
    def body():
        for d, h, src in [(128, 32, QI), (256, 16, CLEF)]:
            for t in (1, 64, 448, 1024, 2304):
                phase = "decode" if t == 1 else ("prefill" if t >= 448 else SYN)
                x = _mk((1, h, t, d), seed=3)
                C.cell(f"rope.d{d}", f"H{h} T{t} D{d}",
                       src if phase != SYN else SYN, phase,
                       lambda x=x, d=d: mx.fast.rope(
                           x, d, traditional=False, base=10000.0, scale=1.0, offset=0),
                       flops=0, rbytes=2 * x.size * 2)
                del x
            mx.clear_cache()
    C.section("rope", body)


def sec_gather_ce(C):
    def body():
        # minicpm5-2b embedding table: 130560 x 2048 bf16 = 535 MB.
        # clef's 248320 x 4096 would be 2.0 GB and is skipped on a 16 GiB host
        # whose swap is already 4.66/6.0 GiB used (PLAN section 7 discipline).
        V, D = 130560, 2048
        w = _mk((V, D))
        for L in (1, 64, 448, 1024, 2304):
            phase = "decode" if L == 1 else ("prefill" if L >= 448 else SYN)
            idx = mx.random.randint(0, V, (L,)).astype(mx.int32)
            mx.eval(idx)
            C.cell("embed.gather", f"L{L} V{V} D{D}",
                   MC if phase != SYN else SYN, phase,
                   lambda w=w, idx=idx: w[idx],
                   flops=0, rbytes=2 * L * D * 2,
                   note="ideal traffic = selected rows read + written; the table "
                        "itself is not streamed")
            del idx
        del w
        mx.clear_cache()
        # cross-entropy over the logits of the same vocabulary
        import mlx.nn as nn
        for L in (1, 64, 448, 1024):
            phase = "decode" if L == 1 else ("prefill" if L >= 448 else SYN)
            lg = _mk((L, V), dtype=mx.float32, seed=3)
            tg = mx.random.randint(0, V, (L,)).astype(mx.int32)
            mx.eval(tg)
            C.cell("cross_entropy", f"L{L} V{V}",
                   MC if phase != SYN else SYN, phase,
                   lambda lg=lg, tg=tg: nn.losses.cross_entropy(lg, tg),
                   flops=0, rbytes=(L * V + L) * 4)
            del lg, tg
            mx.clear_cache()
    C.section("gather_and_ce", body)


def sec_conv1d(C):
    """GDN causal depthwise conv, k=4.  PLAN section 4 says the metric is
    chosen by arithmetic intensity, like every other cell."""
    def body():
        # clef: 32 value heads x 128 + 2 x 16 key heads x 128 = 8192 channels
        for C_ch, src in [(8192, CLEF), (4096, JEV)]:
            w = _mk((C_ch, 4, 1))
            for t in (1, 64, 448, 1873, 3514):
                phase = "decode" if t == 1 else ("prefill" if t >= 448 else SYN)
                x = _mk((1, t + 3, C_ch), seed=3)
                C.cell("conv1d.depthwise.k4", f"T{t} C{C_ch}",
                       src if phase != SYN else SYN, phase,
                       lambda x=x, w=w, C_ch=C_ch: mx.conv1d(x, w, groups=C_ch),
                       flops=2.0 * t * C_ch * 4,
                       rbytes=(t * C_ch + C_ch * 4 + t * C_ch) * 2)
                del x
            del w
            mx.clear_cache()
    C.section("conv1d", body)


def sec_layout(C):
    def body():
        for t, d in [(448, 4096), (1024, 4096), (2304, 4096), (4096, 4096)]:
            x = _mk((t, d), seed=3)
            C.cell("copy.contiguous", f"T{t}xD{d}", QI, "both",
                   lambda x=x: mx.negative(x), flops=0, rbytes=2 * x.nbytes,
                   note="negate = the 1R+1W stream class, same as the ceiling")
            C.cell("cast.bf16_to_f32", f"T{t}xD{d}", QI, "both",
                   lambda x=x: x.astype(mx.float32), flops=0,
                   rbytes=x.nbytes + x.size * 4)
            xt = _mk((1, 32, t, 128), seed=3)
            C.cell("transpose.bhtd", f"B1 H32 T{t} D128", QI, "both",
                   lambda xt=xt: mx.contiguous(mx.transpose(xt, (0, 2, 1, 3))),
                   flops=0, rbytes=2 * xt.nbytes)
            del x, xt
            mx.clear_cache()
    C.section("layout", body)


SECTIONS = [
    ("ceilings", part1_ceilings),
    ("submission_floor", part1b_floor),
    ("gemm.bf16", sec_gemm),
    ("gemv.decode", sec_gemv),
    ("gemm.quantized", sec_qgemm),
    ("sdpa.prefill", sec_sdpa_prefill),
    ("sdpa.decode", sec_sdpa_decode),
    ("norm", sec_norm),
    ("elementwise", sec_elementwise),
    ("elementwise.decomposition", sec_elem_decompose),
    ("softmax", sec_softmax),
    ("rope", sec_rope),
    ("conv1d", sec_conv1d),
    ("quantized.decomposition", sec_dequant_split),
    ("gather_and_ce", sec_gather_ce),
    ("layout", sec_layout),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=2400.0,
                    help="hard wall-clock guard; sections after it are skipped")
    ap.add_argument("--reps", type=int, default=31)
    ap.add_argument("--only", default="", help="comma-separated section names")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"],
                    help="cpu is for validating the harness off-GPU; CPU numbers "
                         "are not utilization results (the ceilings are GPU ones)")
    args = ap.parse_args()

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
        print("WARNING: CPU device -- harness validation only, not a result",
              flush=True)
    only = {s for s in args.only.split(",") if s}
    C = Census(args.budget_s, args.reps)
    print(f"mlx {mx.__version__}  device {mx.default_device()}  "
          f"budget {args.budget_s:.0f}s  reps {args.reps}", flush=True)
    print(f"host at start: {host_snapshot()}\n", flush=True)
    for name, fn in SECTIONS:
        if only and name not in only:
            continue
        fn(C)
    C.dump(args.out)
    if C.stopped_early:
        print(f"[budget] STOPPED EARLY at section {C.stopped_early}", flush=True)


if __name__ == "__main__":
    main()

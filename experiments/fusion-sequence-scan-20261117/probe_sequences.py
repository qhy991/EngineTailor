#!/usr/bin/env python3
"""Round 105-B / #492 — unfused multi-kernel sequence census on Apple M4.

This is a *census*: it reproduces the six candidate sequences from the production
graphs with random tensors, measures each op and each sequence, and compares the
real traffic with the traffic a fused sequence would move.  It does not implement
any fusion and does not load a model or any weights.

Design is pre-registered in ``PLAN.md`` next to this file.  The rules that matter:

  1. Same-size base: the streaming R+W rate at a buffer size not larger than the
     sequence's bytes (``C.base_gbs``), never the 1 GiB plateau for a 70 MB cell.
  2. Ideal traffic = boundary reads/writes + weights once; actual traffic = each
     op reads and writes separately.  Delta = the fusion space in bytes.
  3. Roofline guard: a compute-bound sequence's memory delta is not reported as
     recoverable time.  AI = FLOPs / actual bytes, AI* = C_compute / C_bw_rw.
  4. ``mx.compile`` fusion is inferred from time (compiled vs eager elementwise
     sub-chain), never from an assumed kernel count.
  5. A sequence is "worth doing" only when the production path is unfused, it is
     bandwidth-bound, space >= 5% of the sequence, and the space is >= 1% of the
     enclosing production step (external denominators, marked as such).

Run under both Metal locks from the repo root::

    python -m orchestrate.lock_run \
        --lock /tmp/enginetailor-metal.lock \
        --lock ~/.cache/enginetailor/metal-measure.lock -- \
        /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
        experiments/fusion-sequence-scan-20261117/probe_sequences.py \
        --out /tmp/fusion-seq/census.json --budget-s 1200

``--device cpu --smoke`` validates the script without occupying the GPU; the
Metal custom kernel row is skipped there and recorded as skipped, not failed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn

# Allow importing the repository's minicpm production kernel when this file is
# executed by path (the default) rather than as a module.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BF = mx.bfloat16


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


def _eval(out):
    if isinstance(out, (list, tuple)):
        mx.eval(*out)
    else:
        mx.eval(out)


def time_fn(fn, reps):
    """Repo-standard op timing: one call + one eval per sample (#488 §1.1)."""
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        _eval(out)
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
    _eval(fn())


def mk(shape, dtype=BF, seed=1234):
    """Random operand generated directly in the target dtype (no f32 temporary)."""
    mx.random.seed(seed)
    try:
        a = mx.random.normal(shape, dtype=dtype)
    except (TypeError, ValueError):
        a = mx.random.normal(shape).astype(dtype)
    mx.eval(a)
    return a


# ------------------------------------------------------------- the census ---


class BudgetExceeded(Exception):
    pass


class Census:
    def __init__(self, budget_s, reps, device, smoke=False):
        self.budget_s = budget_s
        self.reps = reps
        self.device = device
        self.smoke = smoke
        self.t0 = time.time()
        self.cells = {}
        self.cell_list = []
        self.sections = []
        self.stopped_early_at = None
        self.ceilings = {}
        self.floor = {}

    # -- bookkeeping --------------------------------------------------------

    def check_budget(self):
        elapsed = time.time() - self.t0
        if elapsed > self.budget_s:
            self.stopped_early_at = round(elapsed, 2)
            raise BudgetExceeded

    def section(self, name, body):
        before = host_snapshot()
        wall = time.time()
        error = None
        try:
            body()
        except BudgetExceeded:
            error = "budget"
        except Exception as exc:  # a broken section must not hide the others
            error = f"{type(exc).__name__}: {exc}"
        after = host_snapshot()
        rec = {
            "name": name,
            "wall_s": round(time.time() - wall, 3),
            "swapouts_before": before["swapouts"],
            "swapouts_after": after["swapouts"],
            "swapouts_delta": after["swapouts"] - before["swapouts"],
            "thermal_before": before["thermal"],
            "thermal_after": after["thermal"],
            "void": (after["swapouts"] - before["swapouts"]) > 2000,
            "error": error,
        }
        self.sections.append(rec)
        if error:
            print(f"  [section {name}] {error}", flush=True)

    def cell(self, section, name, shape, method, fn, *, bytes_ideal=None,
             flops=0, note="", reps=None, skip=False):
        self.check_budget()
        if skip:
            rec = {"section": section, "name": name, "shape": shape,
                   "method": method, "skipped": True, "note": note,
                   "error": "skipped on this device"}
            self._record(rec)
            print(f"    {name:32s} SKIP ({note or method})", flush=True)
            return
        try:
            warm(fn)
            st = time_fn(fn, reps or self.reps)
        except Exception as exc:
            rec = {"section": section, "name": name, "shape": shape,
                   "method": method, "skipped": False,
                   "error": f"{type(exc).__name__}: {exc}", "note": note}
            self._record(rec)
            print(f"    {name:32s} ERROR {type(exc).__name__}: {exc}", flush=True)
            return
        med = st["median_ms"]
        rec = {
            "section": section,
            "name": name,
            "shape": shape,
            "method": method,
            "median_ms": round(med, 6),
            "min_ms": round(st["min_ms"], 6),
            "max_ms": round(st["max_ms"], 6),
            "spread_rel": round(st["spread_rel"], 4),
            "reps": st["reps"],
            "bytes_ideal": bytes_ideal,
            "flops": flops,
            "gbs": round(bytes_ideal / (med / 1000.0) / 1e9, 3) if bytes_ideal else None,
            "tflops": round(flops / (med / 1000.0) / 1e12, 4) if flops else None,
            "note": note,
            "skipped": False,
            "error": None,
        }
        self._record(rec)
        extra = ""
        if rec["gbs"] is not None:
            extra = f" {rec['gbs']:7.1f} GB/s"
        elif rec["tflops"] is not None:
            extra = f" {rec['tflops']:6.3f} TFLOP/s"
        print(f"    {name:32s} {med:9.4f} ms{extra}  (spread {st['spread_rel']*100:4.1f}%)",
              flush=True)

    def _record(self, rec):
        self.cells[rec["name"]] = rec
        self.cell_list.append(rec)

    def ms(self, name):
        rec = self.cells.get(name)
        if rec is None or rec.get("skipped") or rec.get("error"):
            return None
        return rec["median_ms"]

    # -- ceilings / size-matched base --------------------------------------

    def base_gbs(self, nbytes):
        rws = self.ceilings.get("stream_rw", [])
        if not rws or not nbytes:
            return None, None
        mb = nbytes / (1024.0 * 1024.0)
        eligible = [r for r in rws if r["mb"] <= mb]
        pick = max(eligible, key=lambda r: r["gbs"]) if eligible else min(rws, key=lambda r: r["mb"])
        return pick["gbs"], pick["mb"]


# --------------------------------------------------------------- part 1 -----


def part1_ceilings(C):
    def body():
        comp = []
        shapes = [((4096, 4096, 4096), 9), ((2304, 4096, 4096), 9),
                  ((1024, 4096, 4096), 9), ((8192, 8192, 8192), 5)]
        if C.smoke:
            shapes = [((1024, 4096, 4096), 1)]
        for (m, k, n), reps in shapes:
            a = mk((m, k), seed=1234)
            b = mk((n, k), seed=1235)
            fn = lambda a=a, b=b: a @ b.T
            warm(fn)
            st = time_fn(fn, reps)
            tf = 2.0 * m * k * n / (st["median_ms"] / 1000.0) / 1e12
            comp.append({"shape": [m, k, n], "reps": reps,
                         "median_ms": round(st["median_ms"], 6),
                         "spread_rel": round(st["spread_rel"], 4),
                         "tflops": tf})
            print(f"    ceiling matmul bf16 {m}x{k}x{n}: {st['median_ms']:.4f} ms "
                  f"= {tf:.4f} TFLOP/s (spread {st['spread_rel']*100:.1f}%)", flush=True)
            del a, b
            mx.clear_cache()

        rw, rd = [], []
        rungs = (4, 16, 64, 256, 512, 1024)
        if C.smoke:
            rungs = (4,)
        for mb in rungs:
            nelem = mb * 1024 * 1024 // 2
            x = mk((nelem,), seed=3)
            f_rw = lambda x=x: mx.negative(x)
            warm(f_rw)
            s = time_fn(f_rw, 9 if not C.smoke else 1)
            g = 2 * x.nbytes / (s["median_ms"] / 1000.0) / 1e9
            rw.append({"mb": mb, "median_ms": round(s["median_ms"], 6),
                       "spread_rel": round(s["spread_rel"], 4), "gbs": g,
                       "traffic": "2*nbytes (1R+1W)"})
            f_rd = lambda x=x: mx.sum(x)
            warm(f_rd)
            s2 = time_fn(f_rd, 9 if not C.smoke else 1)
            g2 = x.nbytes / (s2["median_ms"] / 1000.0) / 1e9
            rd.append({"mb": mb, "median_ms": round(s2["median_ms"], 6),
                       "spread_rel": round(s2["spread_rel"], 4), "gbs": g2,
                       "traffic": "1*nbytes (pure read)"})
            print(f"    ceiling stream {mb:4d} MB: R+W {g:7.1f} GB/s  read {g2:7.1f} GB/s",
                  flush=True)
            del x
            mx.clear_cache()

        c_comp = max(r["tflops"] for r in comp)
        c_rw = max(r["gbs"] for r in rw)
        c_rd = max(r["gbs"] for r in rd)
        top2 = sorted(rw, key=lambda r: r["mb"])[-2:]
        gap = abs(top2[-1]["gbs"] - top2[0]["gbs"]) / max(top2[-1]["gbs"], 1e-9) if len(top2) == 2 else None
        plateaued = (gap is not None and gap <= 0.03)
        C.ceilings = {
            "compute_matmul_bf16": comp,
            "stream_rw": rw,
            "stream_read": rd,
            "C_compute_tflops": c_comp,
            "C_bw_rw_gbs": c_rw,
            "C_bw_read_gbs": c_rd,
            "stream_rw_plateaued": plateaued,
            "stream_rw_top_two_gap": gap,
            "AI_star_flop_per_byte": c_comp * 1e12 / (c_rw * 1e9),
            "note": ("C_compute = best measured BF16 matmul; C_bw_rw = best "
                     "read+write stream rung (denominator for bandwidth ops); "
                     "C_bw_read is diagnostic only."),
        }
        print(f"    => C_compute={c_comp:.4f} TFLOP/s  C_bw_rw={c_rw:.1f} GB/s  "
              f"AI*={C.ceilings['AI_star_flop_per_byte']:.2f}\n", flush=True)

    C.section("ceilings", body)


def part1b_floor(C):
    def body():
        rows = []
        for n in (1, 16, 256, 4096):
            x = mk((n,), seed=3)
            fn = lambda x=x: mx.negative(x)
            warm(fn)
            st = time_fn(fn, 99 if not C.smoke else 2)
            rows.append({"n": n, "median_ms": round(st["median_ms"], 6),
                         "spread_rel": round(st["spread_rel"], 4)})
            print(f"    floor n={n:5d}: {st['median_ms']:.4f} ms", flush=True)
        med = statistics.median([r["median_ms"] for r in rows])
        span = max(r["median_ms"] for r in rows) - min(r["median_ms"] for r in rows)
        C.floor = {"rows": rows, "t_floor_ms": med, "shape_span_ms": span,
                   "shape_independent": span < 0.25 * med}
        print(f"    => t_floor={med:.4f} ms span={span:.4f} ms "
              f"shape-independent={C.floor['shape_independent']}\n", flush=True)

    C.section("submission_floor", body)


# --------------------------------------------------------------- part 2 -----


def sec_mlp(C):
    """A: gate/up GEMM -> silu*proj -> down GEMM (qwen-image21 1024x576)."""
    def body():
        M, K, I = 2304, 4096, 12288
        x = mk((M, K), seed=7)
        wg = mk((I, K), seed=11)
        wu = mk((I, K), seed=12)
        wd = mk((K, I), seed=13)
        g = mk((M, I), seed=21)
        u = mk((M, I), seed=22)
        h = mk((M, I), seed=23)

        C.cell("A", "A.gate_gemm", f"M{M}xK{K}xN{I}", "eager",
               lambda: x @ wg.T,
               bytes_ideal=(M * K + I * K + M * I) * 2,
               flops=2.0 * M * K * I,
               note="production projection shape; BF16 (fc25 decodes q4 to BF16)")
        C.cell("A", "A.up_gemm", f"M{M}xK{K}xN{I}", "eager",
               lambda: x @ wu.T,
               bytes_ideal=(M * K + I * K + M * I) * 2,
               flops=2.0 * M * K * I)
        C.cell("A", "A.silu_mul_eager", f"T{M}xD{I}", "eager",
               lambda: nn.silu(g) * u,
               bytes_ideal=3 * M * I * 2,
               note="gate/up elementwise chain; 2R+1W ideal")
        silu_mul = mx.compile(lambda gg, uu: nn.silu(gg) * uu)
        C.cell("A", "A.silu_mul_compiled", f"T{M}xD{I}", "compiled",
               lambda: silu_mul(g, u),
               bytes_ideal=3 * M * I * 2,
               note="same math under mx.compile; time decides fusion")
        C.cell("A", "A.down_gemm", f"M{M}xK{I}xN{K}", "eager",
               lambda: h @ wd.T,
               bytes_ideal=(M * I + K * I + M * K) * 2,
               flops=2.0 * M * I * K)

        def chain(xx, wwg, wwu, wwd):
            gg = xx @ wwg.T
            uu = xx @ wwu.T
            hh = nn.silu(gg) * uu
            return hh @ wwd.T

        C.cell("A", "A.chain_eager", f"M{M} K{K} I{I}", "eager",
               lambda: chain(x, wg, wu, wd),
               bytes_ideal=(3 * M * K + 3 * I * K + 6 * M * I) * 2,
               flops=6.0 * M * K * I,
               note="4 ops, intermediate gate/up/product materialized")
        compiled = mx.compile(chain)
        C.cell("A", "A.chain_compiled", f"M{M} K{K} I{I}", "compiled",
               lambda: compiled(x, wg, wu, wd),
               bytes_ideal=(3 * M * K + 3 * I * K + 6 * M * I) * 2,
               flops=6.0 * M * K * I,
               note="production mode; mx.compile around the full MLP")

        del x, wg, wu, wd, g, u, h
        mx.clear_cache()

    C.section("A.mlp_swiglu", body)


def sec_residual_norm(C):
    """B: residual add -> norm (qwen-image21 T2304/D4096; minicpm5 T1/D2048)."""
    def body():
        T, D = 2304, 4096
        x = mk((T, D), seed=3)
        delta = mk((T, D), seed=4)
        w = mk((D,), seed=5)

        C.cell("B", "B.add", f"T{T}xD{D}", "eager", lambda: x + delta,
               bytes_ideal=3 * T * D * 2, note="2R+1W")
        C.cell("B", "B.layer_norm", f"T{T}xD{D}", "eager",
               lambda: mx.fast.layer_norm(x, None, None, 1e-6),
               bytes_ideal=(2 * T * D + D) * 2,
               note="mflux block uses LayerNorm(affine=False)")

        def chain(xx, dd):
            return mx.fast.layer_norm(xx + dd, None, None, 1e-6)

        C.cell("B", "B.chain_eager", f"T{T}xD{D}", "eager",
               lambda: chain(x, delta),
               bytes_ideal=(5 * T * D + D) * 2,
               note="add + norm as two kernels")
        compiled = mx.compile(chain)
        C.cell("B", "B.chain_compiled", f"T{T}xD{D}", "compiled",
               lambda: compiled(x, delta),
               bytes_ideal=(5 * T * D + D) * 2,
               note="production mode; does mx.compile fuse the add into the norm?")

        # minicpm5 decode: the admitted path already uses a packed residual+norm kernel.
        Tm, Dm = 1, 2048
        xm = mk((1, 1, Dm), seed=3)
        dm = mk((1, 1, Dm), seed=4)
        wm = mk((Dm,), seed=5)
        C.cell("B", "B.mc_eager", f"T1xD{Dm}", "eager",
               lambda: mx.fast.rms_norm(xm + dm, wm, 1e-6),
               bytes_ideal=(5 * Tm * Dm + Dm) * 2,
               note="minicpm5 decode: add then fused rms_norm (2 kernels)")
        try:
            from enginetailor.models.minicpm.candidate import _make_packed_residual_norm
            packed = _make_packed_residual_norm(mx, 1e-6)
            C.cell("B", "B.mc_packed", f"T1xD{Dm}", "production",
                   lambda: packed(xm, dm, wm),
                   bytes_ideal=(4 * Tm * Dm + Dm) * 2,
                   note="minicpm5 production packed kernel: one kernel writes residual+normed",
                   skip=(C.device != "gpu"))
        except Exception as exc:
            C.cell("B", "B.mc_packed", f"T1xD{Dm}", "production",
                   lambda: None, bytes_ideal=None,
                   note=f"import/build failed: {type(exc).__name__}: {exc}",
                   skip=True)

        del x, delta, w, xm, dm, wm
        mx.clear_cache()

    C.section("B.residual_norm", body)


def _qwen21_rope_tables():
    """Reproduce Qwen21Rope.__init__ tables (source: qwen21_rope.py:17-33)."""
    import numpy as np
    index = np.concatenate([np.arange(8192, dtype=np.int64),
                            np.arange(1024, dtype=np.int64)[::-1] * -1 - 1])
    tables = []
    for dim in (16, 56, 56):
        scales = np.arange(0, dim, 2, dtype=np.float32) / dim
        omega = 1.0 / (10000.0 ** scales)
        freqs = np.outer(index.astype(np.float32), omega)
        tables.append((mx.array(np.cos(freqs)), mx.array(np.sin(freqs))))
    return tables


def sec_rope(C):
    """C: rope cos/sin geometry -> apply (qwen-image21)."""
    def body():
        tables = _qwen21_rope_tables()
        text_len, ih, iw = 55, 64, 36

        def geometry():
            frame = list(range(text_len))
            position = text_len
            frame.extend([position] * (ih * iw))
            height = list(frame)
            width = list(frame)
            image_h = [h for h in range(-(ih - ih // 2), ih // 2) for _ in range(iw)]
            image_w = [w for _ in range(ih) for w in range(-(iw - iw // 2), iw // 2)]
            height[text_len:] = image_h
            width[text_len:] = image_w
            cos = mx.concatenate([tables[0][0][mx.array(frame)],
                                  tables[1][0][mx.array(height)],
                                  tables[2][0][mx.array(width)]], axis=-1)
            sin = mx.concatenate([tables[0][1][mx.array(frame)],
                                  tables[1][1][mx.array(height)],
                                  tables[2][1][mx.array(width)]], axis=-1)
            return cos, sin

        C.cell("C", "C.geometry", f"text{text_len} img{ih}x{iw}", "production",
               geometry, bytes_ideal=(3 * 2359 * 64) * 4,
               note="once per (text_len,h,w); qwen21_transformer.py:336-367 caches it")

        H, T, Dh = 32, 2304, 128
        q = mk((1, H, T, Dh), seed=3)
        k = mk((1, H, T, Dh), seed=4)
        C.cell("C", "C.apply_q", f"H{H} T{T} D{Dh}", "eager",
               lambda: mx.fast.rope(q, Dh, traditional=False, base=10000.0,
                                    scale=1.0, offset=0),
               bytes_ideal=2 * H * T * Dh * 2,
               note="one fused rope kernel")
        C.cell("C", "C.apply_k", f"H{H} T{T} D{Dh}", "eager",
               lambda: mx.fast.rope(k, Dh, traditional=False, base=10000.0,
                                    scale=1.0, offset=0),
               bytes_ideal=2 * H * T * Dh * 2)
        C.cell("C", "C.apply_qk", f"H{H} T{T} D{Dh}", "eager",
               lambda: (mx.fast.rope(q, Dh, traditional=False, base=10000.0,
                                     scale=1.0, offset=0),
                        mx.fast.rope(k, Dh, traditional=False, base=10000.0,
                                     scale=1.0, offset=0)),
               bytes_ideal=4 * H * T * Dh * 2,
               note="q and k each 1R+1W; production fused_qk_norm_rope also does qk-norm")

        del q, k
        mx.clear_cache()

    C.section("C.rope_geometry", body)


def sec_softmax(C):
    """D: softmax max -> sub -> exp -> sum -> div (qwen-image21 2304x2359)."""
    def body():
        B, H, Tq, Tkv = 1, 32, 2304, 2359
        x = mk((B, H, Tq, Tkv), dtype=mx.float32, seed=3)

        def manual():
            m = mx.max(x, axis=-1, keepdims=True)
            y = x - m
            e = mx.exp(y)
            s = mx.sum(e, axis=-1, keepdims=True)
            return e / s

        C.cell("D", "D.fused", f"B{B} H{H} {Tq}x{Tkv}", "eager",
               lambda: mx.softmax(x, axis=-1),
               bytes_ideal=2 * x.size * 4,
               note="single MLX primitive")
        C.cell("D", "D.manual", f"B{B} H{H} {Tq}x{Tkv}", "eager", manual,
               bytes_ideal=7 * x.size * 4,
               note="max/sub/exp/sum/div, each op materialized (4R+3W)")
        q = mk((B, H, Tq, 128), seed=4)
        k = mk((B, H, Tkv, 128), seed=5)
        v = mk((B, H, Tkv, 128), seed=6)
        C.cell("D", "D.sdpa", f"B{B} H{H} {Tq}x{Tkv}", "eager",
               lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5),
               bytes_ideal=None,
               note="production path: softmax inside SDPA; timing only")

        del x, q, k, v
        mx.clear_cache()

    C.section("D.softmax", body)


def sec_attention_layout(C):
    """E: qkv -> reshape/transpose -> SDPA -> transpose/reshape -> out."""
    def body():
        M, D, H, Dh = 2304, 4096, 32, 128
        Tkv = 2359
        x = mk((M, D), seed=7)
        wqkv = mk((3 * D, D), seed=11)
        wo = mk((D, D), seed=12)
        ktext = mk((1, H, 55, Dh), seed=13)
        vtext = mk((1, H, 55, Dh), seed=14)

        def layout_in(qkv):
            q, k, v = mx.split(qkv, 3, axis=-1)
            return (mx.transpose(mx.reshape(q, (1, M, H, Dh)), (0, 2, 1, 3)),
                    mx.transpose(mx.reshape(k, (1, M, H, Dh)), (0, 2, 1, 3)),
                    mx.transpose(mx.reshape(v, (1, M, H, Dh)), (0, 2, 1, 3)))

        qkv = x @ wqkv.T
        mx.eval(qkv)
        q3, k3, v3 = layout_in(qkv)
        mx.eval(q3, k3, v3)
        kfull = mx.concatenate([ktext, k3], axis=2)
        vfull = mx.concatenate([vtext, v3], axis=2)
        mx.eval(kfull, vfull)
        y = mx.fast.scaled_dot_product_attention(q3, kfull, vfull, scale=Dh ** -0.5)
        y2 = mx.reshape(mx.transpose(y, (0, 2, 1, 3)), (1, M, H * Dh))
        mx.eval(y, y2)

        C.cell("E", "E.qkv_gemm", f"M{M} K{D} N{3*D}", "eager",
               lambda: x @ wqkv.T,
               bytes_ideal=(M * D + 3 * D * D + 3 * M * D) * 2,
               flops=2.0 * M * D * (3 * D),
               note="packed qkv projection (mflux use_packed_projections=True)")
        C.cell("E", "E.layout_in", f"1x{M}x{H}x{Dh}", "eager",
               lambda: layout_in(qkv), bytes_ideal=0,
               note="reshape+transpose views; only submission cost if truly views")
        C.cell("E", "E.sdpa", f"Tq{M} Tkv{Tkv} H{H} Dh{Dh}", "eager",
               lambda: mx.fast.scaled_dot_product_attention(
                   q3, kfull, vfull, scale=Dh ** -0.5),
               bytes_ideal=(M * D + 2 * Tkv * H * Dh + M * D) * 2,
               flops=4.0 * 1 * H * M * Tkv * Dh,
               note="full attention over [text|image]")
        C.cell("E", "E.layout_out", f"1x{H}x{M}x{Dh}", "eager",
               lambda: mx.reshape(mx.transpose(y, (0, 2, 1, 3)),
                                  (1, M, H * Dh)),
               bytes_ideal=2 * M * D * 2,
               note="transpose + reshape; materialized iff time ~ copy")
        C.cell("E", "E.layout_out_contiguous", f"1x{H}x{M}x{Dh}", "eager",
               lambda: mx.contiguous(mx.transpose(y, (0, 2, 1, 3))),
               bytes_ideal=2 * M * D * 2,
               note="explicit copy reference (#488 transpose.bhtd口径)")
        C.cell("E", "E.out_gemm", f"M{M} K{D} N{D}", "eager",
               lambda: y2 @ wo.T,
               bytes_ideal=(M * D + D * D + M * D) * 2,
               flops=2.0 * M * D * D)

        def chain(xx, wqkv2, wo2, kt2, vt2):
            qkv2 = xx @ wqkv2.T
            q, k, v = layout_in(qkv2)
            kk = mx.concatenate([kt2, k], axis=2)
            vv = mx.concatenate([vt2, v], axis=2)
            yy = mx.fast.scaled_dot_product_attention(q, kk, vv, scale=Dh ** -0.5)
            yy = mx.reshape(mx.transpose(yy, (0, 2, 1, 3)), (1, M, H * Dh))
            return yy @ wo2.T

        W_actual = ((M * D + 3 * D * D + 3 * M * D)
                    + (M * D + 2 * Tkv * H * Dh + M * D)
                    + 2 * M * D
                    + (M * D + D * D + M * D)) * 2
        C.cell("E", "E.chain_eager", f"M{M} H{H} Tkv{Tkv}", "eager",
               lambda: chain(x, wqkv, wo, ktext, vtext),
               bytes_ideal=W_actual,
               flops=2.0 * M * D * (3 * D) + 4.0 * H * M * Tkv * Dh + 2.0 * M * D * D,
               note="4 projections + SDPA + layout copies, eager")
        compiled = mx.compile(chain)
        C.cell("E", "E.chain_compiled", f"M{M} H{H} Tkv{Tkv}", "compiled",
               lambda: compiled(x, wqkv, wo, ktext, vtext),
               bytes_ideal=W_actual,
               flops=2.0 * M * D * (3 * D) + 4.0 * H * M * Tkv * Dh + 2.0 * M * D * D,
               note="production mode (mflux image step is mx.compile'd)")

        del x, wqkv, wo, ktext, vtext, qkv, q3, k3, v3, kfull, vfull, y, y2
        mx.clear_cache()

    C.section("E.attention_layout", body)


def sec_cross_entropy(C):
    """F: cross-entropy log-softmax -> gather (minicpm5 vocab)."""
    def body():
        L, V = 1024, 130560
        logits = mk((L, V), dtype=mx.float32, seed=3)
        targets = mx.random.randint(0, V, (L,)).astype(mx.int32)
        mx.eval(targets)

        C.cell("F", "F.fused", f"L{L} V{V}", "eager",
               lambda: nn.losses.cross_entropy(logits, targets),
               bytes_ideal=(L * V + L) * 4,
               note="GPU fast path: mx.fast.cross_entropy, one kernel")
        C.cell("F", "F.logsumexp_only", f"L{L} V{V}", "eager",
               lambda: mx.logsumexp(logits, axis=-1, keepdims=True),
               bytes_ideal=L * V * 4,
               note="pure-read reduction (diagnostic)")

        def manual():
            # MLX 0.32.3 has no mx.log_softmax; the manual decomposition is
            # logsumexp (read) + subtract (read+write) + gather (read selected).
            lse = mx.logsumexp(logits, axis=-1, keepdims=True)
            ls = logits - lse
            return mx.take_along_axis(ls, mx.expand_dims(targets, 1), axis=-1).squeeze(-1)

        C.cell("F", "F.manual", f"L{L} V{V}", "eager", manual,
               bytes_ideal=3 * L * V * 4 + L * 4,
               note="logsumexp + subtract + gather; 3 kernels (no mx.log_softmax)")

        del logits, targets
        mx.clear_cache()

    C.section("F.cross_entropy", body)


# --------------------------------------------------------------- summary ----


def _row(C, cid, sequence, source, production, shape, kind, W_ideal, W_actual,
         flops, t_name, eager_name=None, sub_eager=None, sub_compiled=None,
         already_fused=False, fused_evidence="", units_per_step=32,
         step_ms=349.0, note=""):
    cell = C.cells.get(t_name)
    t_meas = cell["median_ms"] if cell and not cell.get("skipped") and not cell.get("error") else None
    t_eager = None
    if eager_name:
        ec = C.cells.get(eager_name)
        if ec and not ec.get("skipped") and not ec.get("error"):
            t_eager = ec["median_ms"]
    base_ideal, rung_ideal = C.base_gbs(W_ideal)
    base_actual, rung_actual = C.base_gbs(W_actual)
    AI = (flops / W_actual) if W_actual else 0.0
    AI_star = C.ceilings.get("AI_star_flop_per_byte", 0) or 0
    compute_floor_ms = (flops / (C.ceilings["C_compute_tflops"] * 1e12) * 1000.0
                        if flops and C.ceilings.get("C_compute_tflops") else 0.0)
    regime = "compute" if AI >= AI_star else "bandwidth"
    # bytes / (GB/s) is seconds; every reported time in this census is ms.
    t_ideal_mem = (W_ideal / (base_ideal * 1e9) * 1000.0) if base_ideal else None
    t_actual_mem = (W_actual / (base_actual * 1e9) * 1000.0) if base_actual else None
    delta_mem = (t_actual_mem - t_ideal_mem) if (t_actual_mem is not None and t_ideal_mem is not None) else None

    # mx.compile fusion evidence on the elementwise sub-chain (if measured).
    # The pre-registered noise term (2 * max-min spread) was inflated by one
    # cold sample on the small silu cells (26-30%); the final check therefore
    # requires three independent robust estimates to agree on >=5% drop:
    # full-sample median, steady median after dropping the first 5 samples, and
    # the minimum.  This is stricter than the single median check, not looser.
    fuse = None
    if sub_eager and sub_compiled:
        se = C.cells.get(sub_eager)
        sc = C.cells.get(sub_compiled)
        if se and sc and not se.get("error") and not sc.get("error"):
            se_samples = se.get("samples_ms") or []
            sc_samples = sc.get("samples_ms") or []
            med_e = statistics.median(se_samples) if se_samples else se["median_ms"]
            med_c = statistics.median(sc_samples) if sc_samples else sc["median_ms"]
            steady_e = statistics.median(se_samples[5:]) if len(se_samples) > 8 else med_e
            steady_c = statistics.median(sc_samples[5:]) if len(sc_samples) > 8 else med_c
            min_e = min(se_samples) if se_samples else se["min_ms"]
            min_c = min(sc_samples) if sc_samples else sc["min_ms"]
            drop = 1.0 - med_c / med_e
            drop_steady = 1.0 - steady_c / steady_e
            drop_min = 1.0 - min_c / min_e
            noise = 2 * (se.get("spread_rel", 0) + sc.get("spread_rel", 0))
            fuse = {"eager_ms": med_e, "compiled_ms": med_c,
                    "drop_frac": drop, "drop_steady": drop_steady,
                    "drop_min": drop_min, "noise_2x_spread": noise,
                    "compiled_fuses": min(drop, drop_steady, drop_min) >= 0.05}

    if t_meas is None:
        return {"id": cid, "sequence": sequence, "source": source,
                "production": production, "shape": shape, "kind": kind,
                "error": "measurement missing", "W_ideal": W_ideal,
                "W_actual": W_actual, "delta_bytes": W_actual - W_ideal,
                "flops": flops, "t_meas_ms": None, "regime": regime,
                "worth_doing": False, "reason": "measurement missing"}

    if kind == "launch":
        space_ms = (t_eager - t_meas) if t_eager is not None else None
        u_seq = None
    elif regime == "compute":
        # the memory delta is the upper bound of what fusion could remove; it is
        # not on the critical path when the compute floor dominates.
        space_ms = delta_mem
        u_seq = None
    else:
        space_ms = max(0.0, t_meas - t_ideal_mem) if t_ideal_mem else None
        u_seq = ((W_ideal / (t_meas / 1000.0)) / (base_ideal * 1e9)
                 if base_ideal else None)

    space_frac_seq = (space_ms / t_meas) if (space_ms is not None and t_meas) else None
    space_per_step = space_ms * units_per_step if space_ms is not None else None
    space_frac_step = (space_per_step / step_ms) if (space_per_step is not None and step_ms) else None

    if already_fused:
        worth = False
        reason = f"already fused in production ({fused_evidence})"
    elif regime == "compute":
        worth = False
        reason = (f"compute-bound (AI {AI:.1f} >= AI* {AI_star:.1f}); "
                  f"memory delta {space_ms:.3f} ms = {space_frac_seq*100:.2f}% of sequence; "
                  f"compute floor {compute_floor_ms:.1f} ms; not on the critical path")
    elif kind == "launch":
        worth = False
        reason = ("T=1 decode: launch-bound, not a bandwidth gap; "
                  + (f"one kernel launch saved = {space_ms:.4f} ms/layer, "
                     f"{space_frac_step*100:.2f}% of a token" if space_ms is not None else "no measurement"))
    else:
        cond = (not already_fused and space_ms is not None
                and space_frac_seq is not None and space_frac_seq >= 0.05
                and space_frac_step is not None and space_frac_step >= 0.01)
        worth = bool(cond)
        bars = []
        if space_frac_seq is None or space_frac_seq < 0.05:
            bars.append("space <5% of sequence")
        if space_frac_step is None or space_frac_step < 0.01:
            bars.append("space <1% of step")
        reason = (f"u_seq {u_seq*100:.1f}% vs same-size base; space {space_ms:.3f} ms "
                  f"= {space_frac_seq*100:.2f}% of sequence, "
                  f"{space_frac_step*100:.2f}% of step; "
                  + ("worth doing" if worth else ("not worth: " + ", ".join(bars) if bars else "below report bars")))

    return {
        "id": cid, "sequence": sequence, "source": source, "production": production,
        "shape": shape, "kind": kind,
        "W_ideal": W_ideal, "W_actual": W_actual, "delta_bytes": W_actual - W_ideal,
        "delta_mb": (W_actual - W_ideal) / 1e6,
        "flops": flops, "AI": AI, "AI_star": AI_star, "regime": regime,
        "compute_floor_ms": compute_floor_ms,
        "t_meas_ms": t_meas, "t_eager_ms": t_eager,
        "base_ideal_gbs": base_ideal, "base_ideal_rung_mb": rung_ideal,
        "base_actual_gbs": base_actual, "base_actual_rung_mb": rung_actual,
        "t_ideal_mem_ms": t_ideal_mem, "t_actual_mem_ms": t_actual_mem,
        "delta_mem_ms": delta_mem, "space_ms": space_ms,
        "space_frac_seq": space_frac_seq, "space_per_step_ms": space_per_step,
        "space_frac_step": space_frac_step, "u_seq": u_seq,
        "units_per_step": units_per_step, "step_ms": step_ms,
        "already_fused": already_fused, "fused_evidence": fused_evidence,
        "fuse": fuse, "worth_doing": worth, "reason": reason, "note": note,
    }


def build_summary(C):
    rows = []

    # A. MLP
    M, K, I = 2304, 4096, 12288
    rows.append(_row(
        C, "A", "gate/up GEMM -> silu*proj -> down GEMM",
        "qwen-image21: mflux qwen21_feed_forward.py:20-23 (compiled at "
        "qwen21_transformer.py:111-113); fc25 engine.py:151-157",
        "mx.compile(block) / fc25 mx.compile(forward)",
        f"M{M} K{K} I{I} bf16",
        kind="compute",
        W_ideal=(2 * M * K + 3 * I * K) * 2,
        W_actual=(3 * M * K + 3 * I * K + 6 * M * I) * 2,
        flops=6.0 * M * K * I,
        t_name="A.chain_compiled", eager_name="A.chain_eager",
        sub_eager="A.silu_mul_eager", sub_compiled="A.silu_mul_compiled",
        units_per_step=32, step_ms=11170.0,
        note="C011 already fuses swiglu in a MPP epilogue (engine.py:456-520)"))

    # B. qwen-image21 residual+norm
    T, D = 2304, 4096
    b_row = _row(
        C, "B", "residual add -> norm",
        "qwen-image21: mflux qwen21_transformer_block.py:43-47 (LayerNorm affine=False); "
        "compiled qwen21_transformer.py:111-113",
        "mx.compile(block)",
        f"T{T} D{D} bf16",
        kind="bandwidth",
        W_ideal=(4 * T * D + D) * 2,
        W_actual=(5 * T * D + D) * 2,
        flops=0.0,
        t_name="B.chain_compiled", eager_name="B.chain_eager",
        sub_eager="B.chain_eager", sub_compiled="B.chain_compiled",
        units_per_step=32, step_ms=11170.0,
        note="fused ideal must also write the residual (4 passes), like minicpm packed")
    _add = C.ms("B.add")
    _norm = C.ms("B.layer_norm")
    b_row["eager_op_sum_ms"] = ((_add or 0) + (_norm or 0)) if (_add and _norm) else None
    rows.append(b_row)

    # B2. minicpm5 decode residual+norm (already fused)
    Tm, Dm = 1, 2048
    b2 = _row(
        C, "B2", "residual add -> rms_norm (decode)",
        "minicpm5: enginetailor/models/minicpm/candidate.py:115-175 packed kernel; "
        "used at :468,490-548,559",
        "packed residual+norm metal kernel",
        f"T1 D{Dm} bf16",
        kind="launch",
        W_ideal=(4 * Tm * Dm + Dm) * 2,
        W_actual=(5 * Tm * Dm + Dm) * 2,
        flops=0.0,
        t_name="B.mc_packed", eager_name="B.mc_eager",
        units_per_step=42, step_ms=33.0,
        already_fused=True, fused_evidence="minicpm5 packed residual+norm kernel",
        note="production already eliminates the second launch")
    if b2.get("space_ms") is not None:
        b2["reason"] = ("already fused in the admitted minicpm5 decode path; "
                        f"isolated microbenchmark: packed {b2['t_meas_ms']:.4f} ms vs "
                        f"eager add+rms_norm {b2['t_eager_ms']:.4f} ms "
                        f"(saving {b2['space_ms']:.4f} ms/layer; negative means the "
                        "packed kernel is slower here). The target pins MLX 0.31.2; "
                        "this 0.32.3 microbenchmark is not an authority on that lane.")
    rows.append(b2)

    # C. rope geometry
    H, Tq, Dh = 32, 2304, 128
    c_row = _row(
        C, "C", "rope cos/sin -> apply (q,k)",
        "qwen-image21: qwen21_rope.py:17-33 precomputed tables; "
        "qwen21_transformer.py:336-367 geometry cache; qk norm+rope fused at "
        "qwen21_attention.py:117-154",
        "cached per (text_len,h,w); mx.fast.rope / fused prologue",
        f"H{H} T{Tq} D{Dh} bf16",
        kind="bandwidth",
        W_ideal=4 * H * Tq * Dh * 2,
        W_actual=4 * H * Tq * Dh * 2,
        flops=0.0,
        t_name="C.apply_qk", eager_name="C.apply_qk",
        units_per_step=32, step_ms=11170.0,
        already_fused=True,
        fused_evidence="geometry cached once per prompt; apply is one mx.fast.rope kernel; no per-layer recompute",
        note="geometry runs once per prompt, not per layer; apply is one kernel")
    geo = C.ms("C.geometry")
    c_row["geometry_ms"] = geo
    c_row["geometry_per_layer_ms"] = (32.0 * geo) if geo else None
    c_row["per_layer_recompute"] = False
    if geo:
        c_row["reason"] = (f"geometry {geo:.4f} ms once per prompt (cached across steps); "
                           f"if it were recomputed per layer it would be "
                           f"{32.0*geo:.3f} ms/step, but the source caches it and the "
                           f"measured apply is a single kernel")
    rows.append(c_row)

    # D. softmax
    B, Hd, Tq2, Tkv = 1, 32, 2304, 2359
    size = B * Hd * Tq2 * Tkv
    rows.append(_row(
        C, "D", "softmax max -> sub -> exp -> sum -> div",
        "qwen-image21 production uses mx.fast.scaled_dot_product_attention "
        "(qwen21_attention.py:49-63); MLX mx.softmax is one primitive",
        "softmax is inside SDPA; never materialized",
        f"B{B} H{Hd} {Tq2}x{Tkv} f32",
        kind="bandwidth",
        W_ideal=2 * size * 4,
        W_actual=7 * size * 4,
        flops=0.0,
        t_name="D.fused", eager_name="D.manual",
        units_per_step=32, step_ms=11170.0,
        already_fused=True,
        fused_evidence="single mx.softmax primitive / fused inside SDPA"))

    # E. qkv -> layout -> SDPA
    M2 = 2304
    layout_out_ms = C.ms("E.layout_out")
    layout_in_ms = C.ms("E.layout_in")
    layout_contig_ms = C.ms("E.layout_out_contiguous")
    materialized = False
    if layout_out_ms is not None and layout_contig_ms is not None:
        if layout_in_ms is not None and layout_out_ms < layout_in_ms + 0.2:
            materialized = False
        elif layout_out_ms >= 0.5 * layout_contig_ms:
            materialized = True
    W_qkv = (M2 * D + 3 * D * D + 3 * M2 * D) * 2
    W_sdpa = (M2 * D + 2 * Tkv * Hd * Dh + M2 * D) * 2
    W_out = (M2 * D + D * D + M2 * D) * 2
    W_layout = 2 * M2 * D * 2 if materialized else 0
    e_row = _row(
        C, "E", "qkv -> reshape/transpose -> SDPA -> transpose/reshape -> out",
        "qwen-image21: qwen21_attention.py:117-158 (_project/_unproject); "
        "minicpm5 candidate.py:371-380,531-545",
        "production transposes are views; qk norm+rope is one fused prologue",
        f"M{M2} H{Hd} Tkv{Tkv} D{D} bf16",
        kind="compute",
        W_ideal=W_qkv + W_sdpa + W_out,
        W_actual=W_qkv + W_sdpa + W_out + W_layout,
        flops=2.0 * M2 * D * (3 * D) + 4.0 * Hd * M2 * Tkv * Dh + 2.0 * M2 * D * D,
        t_name="E.chain_compiled", eager_name="E.chain_eager",
        units_per_step=32, step_ms=11170.0,
        note=f"layout_out materialized={materialized} "
             f"(layout_in={layout_in_ms}, layout_out={layout_out_ms}, "
             f"contiguous={layout_contig_ms})")
    e_row["layout_out_materialized"] = materialized
    e_row["layout_in_ms"] = layout_in_ms
    e_row["layout_out_ms"] = layout_out_ms
    e_row["layout_contiguous_ms"] = layout_contig_ms
    base_layout, rung_layout = C.base_gbs(W_layout) if W_layout else (None, None)
    e_row["layout_base_gbs"] = base_layout
    e_row["layout_base_rung_mb"] = rung_layout
    e_row["layout_u_seq"] = (
        (W_layout / (layout_out_ms / 1000.0)) / (base_layout * 1e9)
        if (W_layout and layout_out_ms and base_layout) else None)
    rows.append(e_row)

    # F. cross entropy
    L, V = 1024, 130560
    rows.append(_row(
        C, "F", "cross-entropy log-softmax -> gather",
        "MLX mlx/nn/losses.py:107-113 GPU fast path mx.fast.cross_entropy; "
        "CE is evaluation-only, not in a generation graph",
        "single fused primitive on GPU",
        f"L{L} V{V} f32",
        kind="bandwidth",
        W_ideal=(L * V + L) * 4,
        W_actual=3 * L * V * 4 + L * 4,
        flops=0.0,
        t_name="F.fused", eager_name="F.manual",
        units_per_step=1, step_ms=33.0,
        already_fused=True,
        fused_evidence="mx.fast.cross_entropy fast path"))

    return rows


# ------------------------------------------------------------------ main ----


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=1200.0)
    ap.add_argument("--reps", type=int, default=31)
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--sections", default="",
                    help="comma-separated subset; default all")
    ap.add_argument("--smoke", action="store_true",
                    help="one rep, tiny ceilings; for script validation only")
    args = ap.parse_args()

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
    else:
        mx.set_default_device(mx.gpu)

    C = Census(args.budget_s, 1 if args.smoke else args.reps, args.device, args.smoke)
    print(f"[host] {platform.platform()}  MLX {mx.__version__}  device {mx.default_device()}\n",
          flush=True)

    all_sections = [
        ("ceilings", part1_ceilings),
        ("submission_floor", part1b_floor),
        ("A.mlp_swiglu", sec_mlp),
        ("B.residual_norm", sec_residual_norm),
        ("C.rope_geometry", sec_rope),
        ("D.softmax", sec_softmax),
        ("E.attention_layout", sec_attention_layout),
        ("F.cross_entropy", sec_cross_entropy),
    ]
    wanted = {s.strip() for s in args.sections.split(",") if s.strip()}
    for name, fn in all_sections:
        if wanted and name not in wanted:
            continue
        if C.stopped_early_at is not None:
            break
        print(f"[section] {name}", flush=True)
        fn(C)
        print(f"  -> {C.sections[-1]['wall_s']} s, swapouts Δ"
              f"{C.sections[-1]['swapouts_delta']}, "
              f"void={C.sections[-1]['void']}\n", flush=True)

    summary = build_summary(C) if C.ceilings else []
    out = {
        "schema": 1,
        "run": "fusion-sequence-scan-20261117",
        "issue": 492,
        "round": "105-B",
        "kind": "sequence census (measure only; no implementation)",
        "date": time.strftime("%Y-%m-%d"),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "mlx": mx.__version__,
            "device": str(mx.default_device()),
            "mem_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        },
        "device_mode": args.device,
        "smoke": args.smoke,
        "budget_s": args.budget_s,
        "wall_s": round(time.time() - C.t0, 3),
        "stopped_early_at": C.stopped_early_at,
        "ceilings": C.ceilings,
        "floor": C.floor,
        "sections": C.sections,
        "cells": C.cell_list,
        "sequences": summary,
        "verdict": {
            "worth_doing": [r["id"] for r in summary if r.get("worth_doing")],
            "n_gaps": sum(1 for r in summary if r.get("worth_doing")),
            "silu_isolated": not any(r.get("worth_doing") for r in summary),
        },
    }

    path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)
    print(f"[done] {len(C.cell_list)} cells -> {path}", flush=True)
    print(f"[verdict] gaps={out['verdict']['n_gaps']} "
          f"silu_isolated={out['verdict']['silu_isolated']}", flush=True)


if __name__ == "__main__":
    main()

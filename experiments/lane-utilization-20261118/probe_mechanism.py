#!/usr/bin/env python3
"""Supplemental mechanism check for #521: the target's compiled `swiglu`.

The main census measured the stock ``x * sigmoid(x)`` at 40.6% platform.  The
target's MLP uses ``mlx_lm.models.activations.swiglu``, which is decorated with
``@mx.compile(shapeless=True)``.  This check asks whether that compiled path
still pays the two-kernel cost the stock op pays.  It is a mechanism
observation, not a new denominator or a new op curve.

Run under both locks, after the main census.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "census488", ROOT / "experiments/mlx-op-utilization-20261117/probe_ops.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from mlx_lm.models.activations import swiglu  # noqa: E402
from mlx import nn  # noqa: E402


def _channel_norm(x, gamma):
    c = x.shape[1]
    value = x.astype(mx.float32)
    norm = mx.maximum(mx.sqrt(mx.sum(value * value, axis=1, keepdims=True)),
                      1e-12)
    value = value / norm
    return (value * (float(c) ** 0.5) * gamma[None, :, None, None]).astype(x.dtype)


def precheck():
    load = os.getloadavg()[0]
    proc = subprocess.run(
        ["pgrep", "-fl",
         "metal_text_probe|apxinf_model|metal_lfm3|cargo test|l*fm3-bucket-window"],
        capture_output=True, text=True)
    lines = [line for line in proc.stdout.splitlines()
             if not any(token in line for token in (
                 "probe_mechanism.py", "pgrep", "bash -c", "orchestrate.lock_run"))]
    info = {"load": list(os.getloadavg()), "competing": lines}
    print("precheck:", json.dumps(info), flush=True)
    if load >= 4.0 or lines:
        print("PRECHECK FAIL", flush=True)
        raise SystemExit(3)
    return info


def main(out):
    precheck()
    mx.random.seed(3)
    rows = []
    for t in (1, 64, 512, 2048, 16384):
        gate = mx.random.normal((t, 3072)).astype(mx.bfloat16)
        up = mx.random.normal((t, 3072)).astype(mx.bfloat16)
        mx.eval(gate, up)
        stock = lambda gate=gate: gate * mx.sigmoid(gate)
        fused = lambda gate=gate, up=up: swiglu(gate, up)
        for name, fn, rbytes in [
            ("stock.silu", stock, 2 * t * 3072 * 2),
            ("compiled.swiglu", fused, 3 * t * 3072 * 2),
        ]:
            mx.eval(fn())  # compile + warm, excluded
            st = base.time_fn(fn, 31)
            gbs = rbytes / (st["median_ms"] / 1000.0) / 1e9
            rows.append({"t": t, "op": name,
                         "median_ms": round(st["median_ms"], 6),
                         "gbs_ideal": round(gbs, 3),
                         "util_bw": round(gbs / 96.7, 4),
                         "spread_rel": round(st["spread_rel"], 4)})
            print(f"{name:16s} T{t:5d}: {st['median_ms']:.4f} ms "
                  f"{gbs:7.1f} GB/s ({gbs/96.7*100:.1f}% of C_bw_rw)",
                  flush=True)
        del gate, up
        mx.clear_cache()

    # Decompose the VAE ChannelNorm+SiLU composite at the two ends of the
    # decoder (mid-block C1152@32x32 and final norm C144@512x512).  The ideal
    # 4 bytes/element denominator is what the main census used; the pieces show
    # whether the composite is one fused kernel or several materialized passes.
    for c, h, w in ((1152, 32, 32), (144, 512, 512)):
        x = mx.random.normal((1, c, h, w)).astype(mx.bfloat16)
        gamma = mx.ones((c,))
        mx.eval(x, gamma)
        value = x.astype(mx.float32)
        pieces = [
            ("vae.norm.cast_f32", lambda x=x: x.astype(mx.float32), 6 * x.size),
            ("vae.norm.sq_sum",
             lambda value=value: mx.sum(value * value, axis=1, keepdims=True),
             8 * x.size),
            ("vae.norm.sqrt_div",
             lambda value=value: value / mx.maximum(
                 mx.sqrt(mx.sum(value * value, axis=1, keepdims=True)), 1e-12),
             12 * x.size),
            ("vae.norm.scale_cast",
             lambda value=value, gamma=gamma, c=c: (
                 value * (float(c) ** 0.5) * gamma[None, :, None, None]
             ).astype(mx.bfloat16), 6 * x.size),
            ("vae.silu.only", lambda x=x: x * mx.sigmoid(x), 4 * x.size),
            ("vae.norm_silu.composite",
             lambda x=x, gamma=gamma: nn.silu(_channel_norm(x, gamma)),
             4 * x.size),
        ]
        for name, fn, actual_bytes in pieces:
            mx.eval(fn())
            st = base.time_fn(fn, 15)
            actual_gbs = actual_bytes / (st["median_ms"] / 1000.0) / 1e9
            rows.append({"c": c, "h": h, "w": w, "op": name,
                         "median_ms": round(st["median_ms"], 6),
                         "bytes_model": actual_bytes,
                         "gbs_model": round(actual_gbs, 3),
                         "util_bw_model": round(actual_gbs / 96.7, 4),
                         "spread_rel": round(st["spread_rel"], 4)})
            print(f"{name:24s} C{c:4d} {h}x{w}: {st['median_ms']:8.4f} ms "
                  f"{actual_gbs:7.1f} GB/s ({actual_gbs/96.7*100:.1f}%)",
                  flush=True)
        del x, gamma, value
        mx.clear_cache()
    Path(out).write_text(json.dumps({
        "schema": "enginetailor.lane-utilization-mechanism.v1",
        "issue": 521,
        "note": "mechanism only; denominators are the #488 ceilings",
        "rows": rows,
    }, indent=1))
    print(f"[done] {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/lane117/mechanism.json")

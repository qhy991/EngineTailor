#!/usr/bin/env python3
"""Round 105-A mechanism probe: is the production SiLU path one kernel or two?

Measures the eager expression the #488 census benchmarked against the
production APIs (``nn.silu``, ``mlx_lm`` ``swiglu``, flat ``mx.compile``) on
BF16 production shapes, plus bit-exactness and the real intermediate bytes.

Writes only JSON to ``--out``; no tensors are persisted. Device budget is
seconds. Run under both Metal locks through ``python -m orchestrate.lock_run``.

This probe is pre-registered by ``experiments/silu-fusion-20261117/PLAN.md``.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.activations import swiglu as lib_swiglu


def _sync_median(fn, reps=31, warmup=5):
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        out = fn()
        mx.eval(out)
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples), min(samples), max(samples)


def _gbs(byte_count, milliseconds):
    return byte_count / (milliseconds * 1e6)


def _equal(a, b):
    mx.eval(a, b)
    return bool(mx.array_equal(a, b).item())


def _max_abs_diff(a, b):
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def measure_shape(rows, columns, reps):
    shape = (rows, columns)
    numel = rows * columns
    itemsize = 2  # BF16 mandated for the production paths

    x = mx.random.normal((rows, columns)).astype(mx.bfloat16)
    g = mx.random.normal((rows, columns)).astype(mx.bfloat16)
    u = mx.random.normal((rows, columns)).astype(mx.bfloat16)
    s = mx.sigmoid(x)
    mx.eval(x, g, u, s)
    one = numel * itemsize

    flat_swiglu = mx.compile(
        lambda a, b: a * mx.sigmoid(a) * b, shapeless=True
    )
    # Model-level shape: an outer compile (candidate.py step_call/block_call) that
    # calls the already-compiled helper. compile.cpp returns the inner raw graph
    # when its inputs are tracers, so this should inline rather than nest.
    outer_lib_swiglu = mx.compile(lambda a, b: lib_swiglu(a, b), shapeless=True)
    outer_nn_silu_mul = mx.compile(lambda a, b: nn.silu(a) * b, shapeless=True)

    # (label, callable, bytes actually moved by the HBM traffic of that path,
    #  kernel count implied by that traffic, note)
    cells = [
        ("sigmoid_only", lambda: mx.sigmoid(x), 2 * one, 1,
         "single unary kernel, 1R+1W"),
        ("mul_only", lambda: x * s, 3 * one, 1,
         "single binary kernel with precomputed sigmoid, 2R+1W"),
        ("raw_silu_expression", lambda: x * mx.sigmoid(x), 5 * one, 2,
         "census baseline: sigmoid then mul, two kernels"),
        ("nn_silu_compiled", lambda: nn.silu(x), 2 * one, 1,
         "production API: nn.silu is @mx.compile(shapeless=True)"),
        ("raw_swiglu_expression", lambda: g * mx.sigmoid(g) * u, 8 * one, 3,
         "sigmoid + mul + mul, three kernels"),
        ("nn_silu_then_mul", lambda: nn.silu(g) * u, 5 * one, 2,
         "dspark-style site: compiled silu output written, then an eager mul"),
        ("lib_swiglu_compiled", lambda: lib_swiglu(g, u), 3 * one, 1,
         "installed mlx_lm swiglu, already @mx.compile"),
        ("flat_swiglu_compiled", lambda: flat_swiglu(g, u), 3 * one, 1,
         "g*sigmoid(g)*u inside one mx.compile: fusion-eligible chain"),
        ("outer_compiled_lib_swiglu", lambda: outer_lib_swiglu(g, u), 3 * one, 1,
         "outer mx.compile over the compiled mlx_lm helper: tracer inline"),
        ("outer_compiled_nn_silu_mul", lambda: outer_nn_silu_mul(g, u), 3 * one, 1,
         "outer mx.compile over nn.silu then mul: tracer inline"),
    ]

    result = {"shape": shape, "dtype": "bfloat16", "numel": numel,
              "intermediate": {
                  "sigmoid_of_x_nbytes": int(s.nbytes),
                  "x_nbytes": int(x.nbytes),
                  "one_trip_nbytes": int(2 * one),
              },
              "cells": {}}
    for label, fn, moved_bytes, kernels, note in cells:
        median, low, high = _sync_median(fn, reps=reps)
        result["cells"][label] = {
            "median_ms": median, "min_ms": low, "max_ms": high,
            "hbm_bytes": int(moved_bytes),
            "gbs": _gbs(moved_bytes, median),
            "kernels_implied": kernels, "note": note,
        }

    # Bit-exactness of the candidate fused paths against the incumbent sequence.
    checks = {
        "nn_silu_vs_raw_silu": (nn.silu(x), x * mx.sigmoid(x)),
        "lib_swiglu_vs_raw_swiglu": (lib_swiglu(g, u), g * mx.sigmoid(g) * u),
        "nn_silu_then_mul_vs_lib_swiglu": (nn.silu(g) * u, lib_swiglu(g, u)),
        "flat_swiglu_vs_lib_swiglu": (flat_swiglu(g, u), lib_swiglu(g, u)),
        "outer_lib_swiglu_vs_lib_swiglu": (outer_lib_swiglu(g, u), lib_swiglu(g, u)),
        "outer_nn_silu_mul_vs_lib_swiglu": (outer_nn_silu_mul(g, u), lib_swiglu(g, u)),
    }
    result["bit_exact"] = {}
    for label, (a, b) in checks.items():
        result["bit_exact"][label] = {
            "array_equal": _equal(a, b),
            "max_abs_diff": _max_abs_diff(a, b),
        }
    del x, g, u, s
    mx.clear_cache()
    rows_out = result
    return rows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--reps", type=int, default=31)
    parser.add_argument("--shapes", default="4096x4096,4096x12288")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)

    shapes = []
    for chunk in args.shapes.split(","):
        rows, columns = chunk.strip().lower().split("x")
        shapes.append((int(rows), int(columns)))

    report = {
        "schema_version": 1,
        "probe": "silu_fusion_105a",
        "device": args.device,
        "mlx": mx.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "reps": args.reps,
        "shapes": [],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for rows, columns in shapes:
        report["shapes"].append(measure_shape(rows, columns, args.reps))
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with open(args.out, "w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

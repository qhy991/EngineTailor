#!/usr/bin/env python3
"""Round-47 GDN microbenchmarks (issue #322), corrected fence semantics.

The forward probe (`gdn_probe.py --phase forward`) produced the coarse and fine slot
decomposition. Its microbenchmark section was invalid: it timed `mx.synchronize()` without
evaluating the lazy value, so every number there was graph-construction time. This probe
re-measures the same quantities with three honest clocks:

  isolated : build + evaluate one call, fence, per repetition (what one call costs alone)
  gpu      : build `reps` graphs, submit them all, one synchronize (GPU-only marginal cost,
             i.e. what the chain pays per operator when the queue is full)
  build    : graph construction time per repetition (host cost of an unfused implementation)

It also measures the null-kernel launch, the same-box BF16 GEMM ceiling at the projection
shapes, the recurrence at T in {137, 480, 1024}, and the upstream chunked scan on the same
real layer-0 activations (numerics + three clocks).

READ-ONLY: no runtime source is modified.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SNAPSHOT = Path(os.environ.get("ENGINETAILOR_MODEL_DIR",
                               "/Users/haiyan-mini/Agent4Kernel/models/clef-flash-4bit-b5adbe2"))
LOCK_NOTE = ("orchestrate.lock_run on /tmp/enginetailor-metal.lock + "
             "~/.cache/enginetailor/metal-measure.lock")
RED_LINE_SWAP_GB = 8.0
PROBE = Path(__file__).resolve().parent / "gdn_probe.py"


def swapouts():
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+([\d,]+)", text).group(1).replace(",", ""))


def swap_used_gb():
    text = subprocess.run(["/usr/sbin/sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text).group(1)) / 1024.0


def disk_free_gib():
    out = subprocess.run(["df", "-k", str(Path.home())], capture_output=True, text=True, check=True).stdout
    return round(int(out.splitlines()[1].split()[3]) / 1048576.0, 2)


def main():
    import argparse

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_chunked
    from mlx_vlm.models.qwen3_5.language import _precise_swiglu

    from enginetailor.models.clef_flash import ane as ane_mod
    from enginetailor.models.clef_flash import engine, m4a012 as m4
    from enginetailor.models.clef_flash.contract import MAX_INPUT

    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(PROBE.parent))
    from gdn_probe import build_record  # noqa: E402  (same request builder as the forward probe)

    pc = time.perf_counter
    out = {"phase": "micro", "chip": mx.device_info()["device_name"], "locks": LOCK_NOTE,
           "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                                    text=True).strip(),
           "snapshot": str(SNAPSHOT), "guards": [], "reps": {}, "disk_start": disk_free_gib()}
    swaps0 = swapouts()
    out["guards"].append({"tag": "start", "swap_used_gb": round(swap_used_gb(), 3),
                          "swapout_pages_delta": 0})
    if swap_used_gb() > RED_LINE_SWAP_GB:
        out["void"] = True
        Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True))
        return

    started = pc()
    model, _ = engine.load(str(SNAPSHOT))
    mx.synchronize()
    out["load"] = {"seconds": round(pc() - started, 1), "ane_counts": dict(ane_mod.COUNTS),
                   "swapout_pages_growth": swapouts() - swaps0}
    out["guards"].append({"tag": "after_load", "swap_used_gb": round(swap_used_gb(), 3),
                          "swapout_pages_delta": swapouts() - swaps0})
    if swap_used_gb() > RED_LINE_SWAP_GB:
        out["void"] = True
        Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True))
        return
    mx.clear_cache()

    layers = model._text_model.layers
    gdn_idx = [i for i, l in enumerate(layers) if getattr(l, "is_linear", False)]
    li = gdn_idx[0]
    mixer = layers[li].linear_attn
    base, fast = mixer.stock, mixer.fast
    T = 480

    def _ev(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                mx.eval(x)
        else:
            mx.eval(v)

    async_ok = {"value": True}

    def _submit(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                mx.async_eval(x)
        else:
            mx.async_eval(v)

    def isolated(fn, reps=8):
        _ev(fn())
        mx.synchronize()
        ts = []
        for _ in range(reps):
            t0 = pc()
            _ev(fn())
            mx.synchronize()
            ts.append(1000 * (pc() - t0))
        return round(statistics.median(ts), 5)

    def build(fn, reps=8):
        _ev(fn())
        mx.synchronize()
        t0 = pc()
        outs = [fn() for _ in range(reps)]
        dt = 1000 * (pc() - t0) / reps
        _ev(outs[-1])
        mx.synchronize()
        del outs
        return round(dt, 5)

    # ---- capture the real layer-0 operands (one warmup forward + one captured forward) ----
    class Cap(type(mixer)):
        cap = None

        def __call__(self, inputs, mask=None, cache=None):
            Cap.cap = mx.array(inputs)
            return super(Cap, self).__call__(inputs, mask=mask, cache=cache)

    Cap.__name__ = type(mixer).__name__ + "Cap"
    mixer.__class__ = Cap

    record, t_actual = build_record(model, T)
    t0 = pc()
    model.logits(record, max_length=MAX_INPUT, truncate=False)
    mx.synchronize()
    out["warmup"] = {"seconds": round(pc() - t0, 2), "t_actual": t_actual,
                     "swapout_pages_growth": swapouts() - swaps0}
    if Cap.cap is None:
        raise RuntimeError("layer-0 capture missed")
    x = Cap.cap
    mx.clear_cache()

    twin_conv = mx.fast.metal_kernel(
        name="s31_causal_depthwise_conv", input_names=["x", "weight", "length", "kernel_size"],
        output_names=["out"], source=m4._CAUSAL_CONV_SOURCE)
    twin_rec = m4.eight_lane_recurrence()

    def prepare(x_in):
        tt = x_in.shape[1]
        qkv = fast.in_proj_qkv(x_in)
        z = fast.in_proj_z(x_in)
        b = fast.in_proj_b(x_in)
        a = fast.in_proj_a(x_in)
        z4 = z.reshape(1, tt, -1, base.head_v_dim)
        kt = min(32, 1 << (tt.bit_length() - 1))
        conv = nn.silu(twin_conv(
            inputs=[qkv, base.conv1d.weight, tt, base.conv_kernel_size],
            template=[("InT", qkv.dtype)], grid=(base.conv_dim, tt, 1),
            threadgroup=(1024 // kt, kt, 1),
            output_shapes=[qkv.shape], output_dtypes=[qkv.dtype])[0])
        q, k, v = [tl.reshape(1, tt, h, d) for tl, h, d in zip(
            mx.split(conv, [base.key_dim, 2 * base.key_dim], -1),
            [base.num_k_heads, base.num_k_heads, base.num_v_heads],
            [base.head_k_dim, base.head_k_dim, base.head_v_dim])]
        q, k = base._normalize_qk(q, k)
        g, beta = _compute_g_beta(base.A_log, a, b, base.dt_bias)
        state = mx.zeros((1, base.num_v_heads, base.head_v_dim, base.head_k_dim), dtype=mx.float32)
        y = twin_rec(q, k, v, g, beta, state)[0]
        normed = mx.fast.rms_norm(y, base.norm.weight, base.norm.eps)
        y2 = _precise_swiglu(y, z4, normed).reshape(1, tt, -1)
        _ev([qkv, z, b, a, conv, q, k, v, g, beta, y, normed, y2])
        return {"x": x_in, "qkv": qkv, "z": z, "b": b, "a": a, "z4": z4, "conv": conv,
                "q": q, "k": k, "v": v, "g": g, "beta": beta, "state": state, "y": y,
                "normed": normed, "y_out": y2, "T": tt}

    ops = prepare(x)
    shutdown = fast._core(ops["qkv"], ops["z"], ops["b"], ops["a"])
    twin = _precise_swiglu(ops["y"], ops["z4"], ops["normed"]).reshape(1, T, -1)
    shipped_chain = fast.out_proj(twin)
    mx.eval(shutdown, shipped_chain)
    out["twin_validation"] = {
        "bitwise_equal": bool(mx.array_equal(shutdown, shipped_chain)),
        "max_abs_diff": float(mx.max(mx.abs(shutdown.astype(mx.float32)
                                          - shipped_chain.astype(mx.float32)))),
    }
    inv = base.head_k_dim ** -0.5

    try:
        _submit(mx.array([1.0]))
        mx.synchronize()
    except Exception:
        async_ok["value"] = False

    def gpu(fn, reps=16):
        if not async_ok["value"]:
            return isolated(fn, reps)
        _ev(fn())
        mx.synchronize()
        outs = [fn() for _ in range(reps)]
        t0 = pc()
        for o in outs:
            _submit(o)
        mx.synchronize()
        dt = 1000 * (pc() - t0) / reps
        del outs
        return round(dt, 5)

    # ---- null-kernel launch and fence cost --------------------------------------
    null_k = mx.fast.metal_kernel(name="r47_null", input_names=["d"], output_names=["out"],
                                  source="uint i = thread_position_in_grid.x; out[i] = d[i];")
    dummy = mx.array([1.0], dtype=mx.float32)

    def null_call():
        return null_k(inputs=[dummy], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                      output_shapes=[(1,)], output_dtypes=[mx.float32])[0]

    out["null_kernel"] = {"isolated_fenced_ms": isolated(null_call, 32),
                          "gpu_ms_per_launch": gpu(null_call, 64),
                          "build_ms_per_call": build(null_call, 32)}

    # ---- per-operator clocks on the real operands --------------------------------
    per_op = {}
    cases = {
        "in_proj_qkv": (lambda: fast.in_proj_qkv(x), 6),
        "in_proj_z": (lambda: fast.in_proj_z(x), 6),
        "in_proj_b": (lambda: fast.in_proj_b(x), 10),
        "in_proj_a": (lambda: fast.in_proj_a(x), 10),
        "out_proj": (lambda: fast.out_proj(ops["y_out"]), 6),
        "conv": (lambda: twin_conv(inputs=[ops["qkv"], base.conv1d.weight, T, base.conv_kernel_size],
                                   template=[("InT", ops["qkv"].dtype)], grid=(base.conv_dim, T, 1),
                                   threadgroup=(1024 // min(32, 1 << (T.bit_length() - 1)),
                                                min(32, 1 << (T.bit_length() - 1)), 1),
                                   output_shapes=[ops["qkv"].shape],
                                   output_dtypes=[ops["qkv"].dtype])[0], 10),
        "silu": (lambda: nn.silu(ops["conv_base"]), 10),
        "rms_pair": (lambda: (mx.fast.rms_norm(ops["q"], None, 1e-6),
                              mx.fast.rms_norm(ops["k"], None, 1e-6)), 10),
        "scale_pair": (lambda: ((inv ** 2) * ops["q"], inv * ops["k"]), 10),
        "g_beta": (lambda: _compute_g_beta(base.A_log, ops["a"], ops["b"], base.dt_bias), 10),
        "state_zeros": (lambda: mx.zeros((1, base.num_v_heads, base.head_v_dim, base.head_k_dim),
                                         dtype=mx.float32), 10),
        "recurrence": (lambda: twin_rec(ops["q"], ops["k"], ops["v"], ops["g"], ops["beta"],
                                        ops["state"])[0], 10),
        "norm_pair": (lambda: (mx.fast.rms_norm(ops["y"], base.norm.weight, base.norm.eps),
                               _precise_swiglu(ops["y"], ops["z4"], ops["normed"])), 10),
    }
    ops["conv_base"] = twin_conv(inputs=[ops["qkv"], base.conv1d.weight, T, base.conv_kernel_size],
                                 template=[("InT", ops["qkv"].dtype)], grid=(base.conv_dim, T, 1),
                                 threadgroup=(1024 // min(32, 1 << (T.bit_length() - 1)),
                                              min(32, 1 << (T.bit_length() - 1)), 1),
                                 output_shapes=[ops["qkv"].shape],
                                 output_dtypes=[ops["qkv"].dtype])[0]
    mx.eval(ops["conv_base"])
    for name, (fn, reps) in cases.items():
        per_op[name] = {"isolated_fenced_ms": isolated(fn, reps),
                        "gpu_ms": gpu(fn, max(3, reps)),
                        "build_ms": build(fn, reps)}
        print(f"[op] {name}: gpu {per_op[name]['gpu_ms']} ms, isolated {per_op[name]['isolated_fenced_ms']} ms",
              flush=True)

    # composite calls
    composites = {
        "shipped_core": (lambda: fast._core(ops["qkv"], ops["z"], ops["b"], ops["a"]), 6),
        "gdn_slot": (lambda: fast(x), 6),
    }
    for name, (fn, reps) in composites.items():
        per_op[name] = {"isolated_fenced_ms": isolated(fn, reps), "gpu_ms": gpu(fn, reps),
                        "build_ms": build(fn, reps)}
        print(f"[composite] {name}: gpu {per_op[name]['gpu_ms']} ms, "
              f"isolated {per_op[name]['isolated_fenced_ms']} ms", flush=True)
    out["per_op"] = per_op

    # ---- same-box BF16 GEMM ceiling at the projection shapes --------------------
    gemm = {}
    M = (t_actual + 63) // 64 * 64
    for name, rows in (("qkv", 8192), ("z_out", 4096)):
        a = mx.random.normal((M, 4096)).astype(mx.bfloat16)
        b = mx.random.normal((rows, 4096)).astype(mx.bfloat16)
        mx.eval(a, b)
        ms = gpu(lambda: mx.matmul(a, b.T), 3)
        flops = 2 * M * rows * 4096
        gemm[name] = {"M": M, "N": rows, "K": 4096, "gpu_ms": ms,
                      "tflops": round(flops / (ms * 1e9), 3)}
        # the same product with the frontier's own pad+decode+GEMM structure, for reference
        del a, b
        mx.clear_cache()
    out["bf16_gemm_ceiling"] = gemm

    # ---- chunked parallel scan on the same real activations --------------------
    chunked = []
    for C in (32, 64, 128):
        def call(c=C):
            return gated_delta_chunked(ops["q"], ops["k"], ops["v"], ops["g"], ops["beta"],
                                       ops["state"], C=c)[0]
        try:
            yc = call()
            mx.eval(yc)
            d = yc.astype(mx.float32) - ops["y"].astype(mx.float32)
            denom = mx.sqrt(mx.mean(ops["y"].astype(mx.float32) ** 2))
            chunked.append({
                "C": C,
                "isolated_fenced_ms": isolated(call, 4),
                "gpu_ms": gpu(call, 3),
                "build_ms": build(call, 3),
                "rel_rmse_vs_shipped": round(float(mx.sqrt(mx.mean(d ** 2)) / denom), 7),
                "max_abs": round(float(mx.max(mx.abs(d))), 7),
            })
            print(f"[chunked] C={C}: gpu {chunked[-1]['gpu_ms']} ms, build {chunked[-1]['build_ms']} ms",
                  flush=True)
        except Exception as exc:
            chunked.append({"C": C, "error": f"{type(exc).__name__}: {exc}"})
    out["chunked"] = chunked

    # ---- recurrence T scaling (serial dependency length) -----------------------
    rows = []
    for t_req in (137, 480, 1024):
        rec_t, act_t = build_record(model, t_req)
        t0 = pc()
        model.logits(rec_t, max_length=MAX_INPUT, truncate=False)
        mx.synchronize()
        if Cap.cap is None:
            raise RuntimeError("capture missed")
        xt = Cap.cap
        ops_t = prepare(xt)
        rec_fn = (lambda o=ops_t: twin_rec(o["q"], o["k"], o["v"], o["g"], o["beta"], o["state"])[0])
        slot_fn = (lambda x_in=xt: fast(x_in))
        row = {"T": act_t, "isolated_fenced_ms": isolated(rec_fn, 8),
               "gpu_ms": gpu(rec_fn, 8), "build_ms": build(rec_fn, 8),
               "slot_gpu_ms": gpu(slot_fn, 3)}
        row["us_per_step_gpu"] = round(1000 * row["gpu_ms"] / act_t, 2)
        rows.append(row)
        print(f"[scaling] T={act_t}: recurrence gpu {row['gpu_ms']} ms "
              f"({row['us_per_step_gpu']} us/step), slot gpu {row['slot_gpu_ms']} ms", flush=True)
        del ops_t, xt
        mx.clear_cache()
        out["guards"].append({"tag": f"after_T{act_t}", "swap_used_gb": round(swap_used_gb(), 3),
                              "swapout_pages_delta": swapouts() - swaps0})
    out["recurrence_scaling"] = rows
    out["memory"] = {"peak_mb": round(mx.get_peak_memory() / 2**20, 1),
                     "active_mb": round(mx.get_active_memory() / 2**20, 1)}
    out["disk_end"] = disk_free_gib()
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"[done] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

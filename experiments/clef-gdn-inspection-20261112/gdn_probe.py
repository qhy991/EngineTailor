#!/usr/bin/env python3
"""Round-47 Clef GDN inspection probe (issue #322). READ-ONLY on the shipped m4a012 frontier.

No file under `enginetailor/`, `targets/` or the judge is modified. The probe

  * loads the shipped frontier through `engine.load` (paced ANE load, swapout ledger),
  * runs one real T-token request (the round-45/46 corpus) and measures
      - natural wall            (no hook, median of 3)
      - coarse fenced slots     (one fence before/after each GDN / attention / MLP slot)
      - fine per-op fences      (the shipped GDN call order, one fence per operator)
  * calibrates the per-fence cost from the run itself and from a null-kernel microbench,
  * measures the marginal (queue-full) cost of every GDN operator, the recurrence alone,
    a plain BF16 GEMM ceiling at the projection shapes, and a null-kernel launch,
  * times the upstream chunked parallel scan (`gated_delta_chunked`, C in {32,64,128}) on the
    same captured real activations and reports its numeric distance from the shipped kernel.

The timing twin re-implements only the orchestration glue of `m4a012.create_gdn_core` with the
frontier's own kernel sources (`m4a012._CAUSAL_CONV_SOURCE`, `m4a012.eight_lane_recurrence`) and
the model's own helpers (`gdn._normalize_qk`, `m4a012._compute_g_beta`, `gdn.norm`); same ops,
same order, and it is checked bit-for-bit against the shipped `_core` closure.

Phases:
  forward  one T: full request, coarse/fine passes, microbenchmarks, chunked arms
  scaling  recurrence + GDN slot at T in {137, 480, 1024} in one fresh process
"""
from __future__ import annotations

import argparse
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
LOAD_PACE_S = 0.2
RED_LINE_SWAP_GB = 8.0
ABORT_SWAPOUT_PAGES = 1024


# ------------------------------------------------------------------ host accounting

def swapouts():
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+([\d,]+)", text).group(1).replace(",", ""))


def swap_used_gb():
    text = subprocess.run(["/usr/sbin/sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text).group(1)) / 1024.0


def disk_free_gib():
    out = subprocess.run(["df", "-k", str(Path.home())], capture_output=True, text=True, check=True).stdout
    return round(int(out.splitlines()[1].split()[3]) / 1048576.0, 2)


def guard(tag, rows, swaps0):
    su, so = swap_used_gb(), swapouts() - swaps0
    rows.append({"tag": tag, "swap_used_gb": round(su, 3), "swapout_pages_delta": so,
                 "ts": time.strftime("%H:%M:%S")})
    print(f"[guard] {tag}: swap_used={su:.2f} GB, swapouts_delta={so} pages", flush=True)
    return su > RED_LINE_SWAP_GB


# ------------------------------------------------------------------ request record

def build_record(model, t_target):
    """Longest prefix of the philosophy corpus that encodes to <= t_target tokens."""
    from enginetailor.models.clef_flash.contract import MAX_INPUT
    from enginetailor.models.clef_flash.reference import ContextTooLong, encode_record

    corpus = re.sub(r"\s+", " ", (REPO / "docs/PHILOSOPHY.md").read_text())
    while len(corpus) < 40000:
        corpus = corpus + " " + corpus

    def make_record(state_text):
        return {"state": state_text,
                "questions": {"action": {"type": "choice",
                                         "instructions": "What should happen next in this work?",
                                         "criteria": {"continue": "Proceed with the described plan.",
                                                      "stop": "Stop and escalate to a human reviewer."}}}}

    def tokens_for(text):
        try:
            enc = encode_record(model.tokenizer, make_record(text), processor=model.processor,
                                max_length=MAX_INPUT, truncate=False)
            return len(enc.input_ids)
        except ContextTooLong:
            return MAX_INPUT + 1

    lo, hi = 0, len(corpus)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tokens_for(corpus[:mid]) <= t_target:
            lo = mid
        else:
            hi = mid
    return make_record(corpus[:lo]), tokens_for(corpus[:lo])


# ------------------------------------------------------------------ probe

def phase_forward(args):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_chunked
    from mlx_vlm.models.qwen3_5.language import _precise_swiglu
    from enginetailor.models.clef_flash import ane as ane_mod
    from enginetailor.models.clef_flash import engine, m4a012 as m4
    from enginetailor.models.clef_flash.contract import MAX_INPUT

    out = {
        "phase": "forward", "t_target": args.t,
        "chip": mx.device_info()["device_name"],
        "snapshot": str(SNAPSHOT), "locks": LOCK_NOTE,
        "repo": str(REPO),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "disk_free_gib_start": disk_free_gib(),
        "share": {"int8": m4._ANE_INT8, "fp16": m4._ANE_FP16,
                  "ane": m4._ANE_INT8 + m4._ANE_FP16, "gpu": 12288 - m4._ANE_INT8 - m4._ANE_FP16},
        "guards": [], "natural": [], "coarse": [], "fine": [], "micro": {},
        "twin_validation": {}, "chunked": [], "notes": [],
    }
    swaps0 = swapouts()
    if guard("start", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above red line at start"
        return out

    # paced ANE load (wavefront protocol), swapout ledger around the load window
    orig_compile = ane_mod.compile_program
    load_ledger = []

    def paced_compile(build, inputs, key, compute_units=None):
        import coremltools as ct
        s0 = swapouts()
        model = orig_compile(build, inputs, key,
                             compute_units=compute_units if compute_units is not None else ct.ComputeUnit.CPU_AND_NE)
        time.sleep(LOAD_PACE_S)
        load_ledger.append(swapouts() - s0)
        return model

    ane_mod.compile_program = paced_compile
    load_swaps0 = swapouts()
    try:
        started = time.perf_counter()
        model, _identity = engine.load(str(SNAPSHOT))
        load_s = time.perf_counter() - started
    finally:
        ane_mod.compile_program = orig_compile
    out["load"] = {"seconds": round(load_s, 1), "ane_counts": dict(ane_mod.COUNTS),
                   "paced_per_program_pages": load_ledger,
                   "swapout_pages_growth": swapouts() - load_swaps0}
    if guard("after_load", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above red line after engine.load"
        return out
    mx.clear_cache()

    layers = model._text_model.layers
    kinds = ["gdn" if getattr(layer, "is_linear", False) else "full_attention" for layer in layers]
    gdn_idx = [i for i, k in enumerate(kinds) if k == "gdn"]
    out["layer_kinds"] = kinds
    out["gdn_layers"] = gdn_idx

    record, t_actual = build_record(model, args.t)
    out["t_actual"] = t_actual
    out["padded_rows"] = (t_actual + 63) // 64 * 64
    print(f"[forward] T target {args.t} -> actual {t_actual} tokens, padded {(t_actual + 63) // 64 * 64}",
          flush=True)

    REG = {"mode": None, "rows": {}, "inputs": {}, "capture": {}}

    def fence(*arrays):
        for a in arrays:
            if isinstance(a, (list, tuple)):
                for v in a:
                    mx.eval(v)
            elif a is not None:
                mx.eval(a)
        mx.synchronize()

    # ---- natural passes (no hook) -------------------------------------------------
    REG["mode"] = "warmup"
    t0 = time.perf_counter()
    model.logits(record, max_length=MAX_INPUT, truncate=False)
    mx.synchronize()
    out["warmup_s"] = round(time.perf_counter() - t0, 2)
    out["warmup_swapout_growth"] = swapouts() - load_swaps0
    time.sleep(2.0)

    for name in ("N1", "N2", "N3"):
        t0 = time.perf_counter()
        model.logits(record, max_length=MAX_INPUT, truncate=False)
        mx.synchronize()
        out["natural"].append({"pass": name, "wall_ms": round(1000 * (time.perf_counter() - t0), 1)})
        print(f"[natural] {name}: {out['natural'][-1]['wall_ms']} ms", flush=True)

    # ---- wrap slots (fence only when REG['mode'] is set) --------------------------
    def wrap(module, key, li):
        cls = type(module)

        class Timed(cls):
            def __call__(self, *a, **kw):
                mode = REG["mode"]
                if mode not in ("coarse", "fine"):
                    return super(Timed, self).__call__(*a, **kw)
                x = a[0] if a else None
                if x is not None:
                    fence(x)
                r0 = swapouts()
                t0 = time.perf_counter()
                value = super(Timed, self).__call__(*a, **kw)
                fence(value)
                dt = 1000 * (time.perf_counter() - t0)
                REG["rows"].setdefault(mode, []).append(
                    {"layer": li, "slot": key, "ms": round(dt, 4),
                     "swapout_pages": swapouts() - r0})
                if key == "gdn" and x is not None and li not in REG["inputs"]:
                    REG["inputs"][li] = mx.array(x)
                    REG["capture"][li] = {"input_shape": list(x.shape)}
                return value

        Timed.__name__ = cls.__name__ + "Timed"
        module.__class__ = Timed

    for i, layer in enumerate(layers):
        wrap(layer.mlp, "mlp", i)
        if kinds[i] == "gdn":
            wrap(layer.linear_attn, "gdn", i)
        else:
            wrap(layer.self_attn, "attn", i)

    # ---- coarse pass: one fence per slot -----------------------------------------
    REG["mode"] = "coarse"
    model.logits(record, max_length=MAX_INPUT, truncate=False)
    mx.synchronize()
    REG["mode"] = None
    out["coarse"] = {k: [r for r in v] for k, v in REG["rows"].items()}
    REG["rows"] = {}
    if guard("after_coarse", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above red line after coarse pass"
        return out

    # ---- frontier kernels and the timing twin ------------------------------------
    base = {i: layers[i].linear_attn.stock for i in gdn_idx}
    fast = {i: layers[i].linear_attn.fast for i in gdn_idx}

    first = gdn_idx[0]
    b0 = base[first]
    twin_conv = mx.fast.metal_kernel(
        name="s31_causal_depthwise_conv",
        input_names=["x", "weight", "length", "kernel_size"],
        output_names=["out"], source=m4._CAUSAL_CONV_SOURCE)
    twin_rec = m4.eight_lane_recurrence()
    out["chain_shape"] = {
        "key_dim": int(b0.key_dim), "conv_dim": int(b0.conv_dim),
        "num_k_heads": int(b0.num_k_heads), "num_v_heads": int(b0.num_v_heads),
        "head_k_dim": int(b0.head_k_dim), "head_v_dim": int(b0.head_v_dim),
        "conv_kernel_size": int(b0.conv_kernel_size),
    }
    # weight row counts, read from the shipped quantized projections
    out["chain_shape"]["in_proj_qkv_rows"] = int(b0.in_proj_qkv.weight.shape[0])
    out["chain_shape"]["in_proj_z_rows"] = int(b0.in_proj_z.weight.shape[0])
    out["chain_shape"]["out_proj_rows"] = int(b0.out_proj.weight.shape[0])
    out["chain_shape"]["hidden"] = int(b0.in_proj_qkv.weight.shape[1])

    def core_twin(gdn, mixed_qkv, z, b, a, timings=None):
        """The shipped `create_gdn_core` body, one operator per step (READ-ONLY replica)."""
        T = mixed_qkv.shape[1]
        z = z.reshape(1, T, -1, gdn.head_v_dim)
        time_threads = min(32, 1 << (T.bit_length() - 1))
        conv = twin_conv(
            inputs=[mixed_qkv, gdn.conv1d.weight, T, gdn.conv_kernel_size],
            template=[("InT", mixed_qkv.dtype)],
            grid=(gdn.conv_dim, T, 1),
            threadgroup=(1024 // time_threads, time_threads, 1),
            output_shapes=[mixed_qkv.shape], output_dtypes=[mixed_qkv.dtype])[0]
        act = nn.silu(conv)
        q, k, v = [t.reshape(1, T, h, d) for t, h, d in zip(
            mx.split(act, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim])]
        q, k = gdn._normalize_qk(q, k)
        g, beta = _compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
        state = mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
        y, _ = twin_rec(q, k, v, g, beta, state)
        return gdn.norm(y, z).reshape(1, T, -1), (q, k, v, g, beta, y, z)

    # twin validation on layer-0 real activations: bitwise vs the shipped closure
    li = first
    x0 = REG["inputs"][li]
    qkv = fast[li].in_proj_qkv(x0)
    zz = fast[li].in_proj_z(x0)
    bb = fast[li].in_proj_b(x0)
    aa = fast[li].in_proj_a(x0)
    shipped_core = fast[li]._core(qkv, zz, bb, aa)
    twin_core, parts = core_twin(base[li], qkv, zz, bb, aa)
    mx.eval(shipped_core, twin_core)
    try:
        same = bool(mx.array_equal(shipped_core, twin_core))
    except Exception:
        same = bool(mx.all((shipped_core == twin_core).reshape(-1)))
    diff = float(mx.max(mx.abs(shipped_core.astype(mx.float32) - twin_core.astype(mx.float32))))
    out["twin_validation"] = {"bitwise_equal": same, "max_abs_diff": diff}

    # ---- fine pass: one fence per operator, shipped call order -------------------
    OP_ORDER = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                "z_reshape", "conv", "silu", "split_views", "rms_q", "scale_q", "rms_k", "scale_k",
                "g_beta", "state_zeros", "recurrence", "norm_rms", "norm_swiglu", "out_reshape",
                "out_proj"]

    def fine_chain(li, keep_caps=False):
        gdn, f = base[li], fast[li]
        x = REG["inputs"][li]
        T = x.shape[1]
        row = {"layer": li}
        caps = {}

        def step(name, fn):
            fence()
            t0 = time.perf_counter()
            value = fn()
            if isinstance(value, (list, tuple)):
                fence(*value)
            else:
                fence(value)
            row[name] = round(1000 * (time.perf_counter() - t0), 4)
            return value

        y_qkv = step("in_proj_qkv", lambda: f.in_proj_qkv(x))
        y_z = step("in_proj_z", lambda: f.in_proj_z(x))
        y_b = step("in_proj_b", lambda: f.in_proj_b(x))
        y_a = step("in_proj_a", lambda: f.in_proj_a(x))
        z = step("z_reshape", lambda: y_z.reshape(1, T, -1, gdn.head_v_dim))
        time_threads = min(32, 1 << (T.bit_length() - 1))
        conv = step("conv", lambda: twin_conv(
            inputs=[y_qkv, gdn.conv1d.weight, T, gdn.conv_kernel_size],
            template=[("InT", y_qkv.dtype)],
            grid=(gdn.conv_dim, T, 1),
            threadgroup=(1024 // time_threads, time_threads, 1),
            output_shapes=[y_qkv.shape], output_dtypes=[y_qkv.dtype])[0])
        act = step("silu", lambda: nn.silu(conv))
        q, k, v = step("split_views", lambda: [t.reshape(1, T, h, d) for t, h, d in zip(
            mx.split(act, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim])])
        inv = gdn.head_k_dim ** -0.5
        rms_q = step("rms_q", lambda: mx.fast.rms_norm(q, None, 1e-6))
        q = step("scale_q", lambda: (inv ** 2) * rms_q)
        rms_k = step("rms_k", lambda: mx.fast.rms_norm(k, None, 1e-6))
        k = step("scale_k", lambda: inv * rms_k)
        g, beta = step("g_beta", lambda: _compute_g_beta(gdn.A_log, y_a, y_b, gdn.dt_bias))
        state = step("state_zeros", lambda: mx.zeros(
            (1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32))
        y = step("recurrence", lambda: twin_rec(q, k, v, g, beta, state)[0])
        normed = step("norm_rms", lambda: mx.fast.rms_norm(y, gdn.norm.weight, gdn.norm.eps))
        normed2 = step("norm_swiglu", lambda: _precise_swiglu(y, z, normed))
        y2 = step("out_reshape", lambda: normed2.reshape(1, T, -1))
        out_p = step("out_proj", lambda: f.out_proj(y2))
        if keep_caps:
            caps.update({"q": q, "k": k, "v": v, "g": g, "beta": beta, "y": y, "x": x,
                         "a": y_a, "b": y_b, "z": z, "y_out": y2})
            row["_caps"] = caps
        return row

    fine_pass = []
    for rep in (1, 2):
        rows = []
        for li in gdn_idx:
            r = fine_chain(li, keep_caps=(li == first))
            r["rep"] = rep
            rows.append(r)
        fine_pass.append(rows)
        REG["mode"] = None
        if guard(f"after_fine{rep}", out["guards"], swaps0):
            out["void"], out["void_reason"] = True, "swap above red line after fine pass"
            return out

    # median per (layer, op) over the two reps; keep the captured parts for microbenches
    ops_by_layer = {}
    caps_keep = {}
    for li in gdn_idx:
        opvals = {op: [] for op in OP_ORDER}
        for rows in fine_pass:
            for r in rows:
                if r["layer"] == li:
                    for op in OP_ORDER:
                        opvals[op].append(r[op])
                    if r.get("_caps") is not None:
                        caps_keep[li] = r["_caps"]
        ops_by_layer[li] = {op: round(statistics.median(v), 4) for op, v in opvals.items()}
    out["fine"] = {"ops": OP_ORDER, "by_layer": ops_by_layer}

    # ---- microbench: launch, fence, marginal per-op costs -----------------------
    def measure_fenced(fn, reps):
        ts = []
        for _ in range(reps):
            fence()
            t0 = time.perf_counter()
            fn()
            fence()
            ts.append(1000 * (time.perf_counter() - t0))
        return round(statistics.median(ts), 4)

    def measure_queue_full(fn, reps):
        fence()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        fence()
        return round(1000 * (time.perf_counter() - t0) / reps, 4)

    null_k = mx.fast.metal_kernel(
        name="r47_null", input_names=["d"], output_names=["out"],
        source="uint i = thread_position_in_grid.x; out[i] = d[i];")
    dummy = mx.array([1.0], dtype=mx.float32)

    def null_call():
        return null_k(inputs=[dummy], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                      output_shapes=[(1,)], output_dtypes=[mx.float32])[0]

    null_call()
    mx.eval()
    out["micro"]["null_kernel"] = {
        "fenced_ms": measure_fenced(null_call, 32),
        "queue_full_ms_per_launch": measure_queue_full(null_call, 64),
    }

    li = first
    caps = caps_keep[li]
    gdn, f = base[li], fast[li]
    x = caps["x"]
    T = x.shape[1]
    inv = gdn.head_k_dim ** -0.5

    # full GDN slot marginal (5 projections + core) and the shipped core alone
    pre_qkv, pre_z, pre_b, pre_a = f.in_proj_qkv(x), f.in_proj_z(x), f.in_proj_b(x), f.in_proj_a(x)
    mx.eval(pre_qkv, pre_z, pre_b, pre_a)
    state0 = mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
    mx.eval(state0)

    def slot_call():
        return f(x)

    def shipped_core_call():
        return f._core(pre_qkv, pre_z, pre_b, pre_a)

    def twin_core_call():
        return core_twin(gdn, pre_qkv, pre_z, pre_b, pre_a)[0]

    out["micro"]["slot"] = {
        "gdn_slot_fenced_ms": measure_fenced(slot_call, 8),
        "gdn_slot_queue_full_ms": measure_queue_full(slot_call, 3),
        "shipped_core_fenced_ms": measure_fenced(shipped_core_call, 8),
        "twin_core_fenced_ms": measure_fenced(twin_core_call, 8),
        "twin_core_queue_full_ms": measure_queue_full(twin_core_call, 6),
    }

    # per-operator marginal costs on real captured operands (queue-full, one fence at the end)
    per_op = {}
    per_op["in_proj_qkv"] = {"fenced": measure_fenced(lambda: f.in_proj_qkv(x), 6),
                             "queue_full": measure_queue_full(lambda: f.in_proj_qkv(x), 3)}
    per_op["in_proj_z"] = {"fenced": measure_fenced(lambda: f.in_proj_z(x), 6),
                           "queue_full": measure_queue_full(lambda: f.in_proj_z(x), 3)}
    per_op["out_proj"] = {"fenced": measure_fenced(lambda: f.out_proj(caps["y_out"]), 6),
                          "queue_full": measure_queue_full(lambda: f.out_proj(caps["y_out"]), 3)}
    per_op["in_proj_b"] = {"fenced": measure_fenced(lambda: f.in_proj_b(x), 10),
                           "queue_full": measure_queue_full(lambda: f.in_proj_b(x), 10)}
    per_op["in_proj_a"] = {"fenced": measure_fenced(lambda: f.in_proj_a(x), 10),
                           "queue_full": measure_queue_full(lambda: f.in_proj_a(x), 10)}

    def conv_call():
        return twin_conv(inputs=[f.in_proj_qkv(x), gdn.conv1d.weight, T, gdn.conv_kernel_size],
                         template=[("InT", mx.bfloat16)], grid=(gdn.conv_dim, T, 1),
                         threadgroup=(1024 // min(32, 1 << (T.bit_length() - 1)),
                                      min(32, 1 << (T.bit_length() - 1)), 1),
                         output_shapes=[(1, T, gdn.conv_dim)], output_dtypes=[mx.bfloat16])[0]

    conv_out = conv_call()
    mx.eval(conv_out)
    per_op["conv"] = {"fenced": measure_fenced(conv_call, 10),
                      "queue_full": measure_queue_full(conv_call, 10)}
    per_op["silu"] = {"fenced": measure_fenced(lambda: nn.silu(conv_out), 10),
                      "queue_full": measure_queue_full(lambda: nn.silu(conv_out), 10)}
    per_op["rms_norm_pair"] = {
        "fenced": measure_fenced(lambda: (mx.fast.rms_norm(caps["q"], None, 1e-6),
                                          mx.fast.rms_norm(caps["k"], None, 1e-6)), 10),
        "queue_full": measure_queue_full(lambda: (mx.fast.rms_norm(caps["q"], None, 1e-6),
                                                  mx.fast.rms_norm(caps["k"], None, 1e-6)), 10)}
    per_op["scale_pair"] = {"fenced": measure_fenced(lambda: ((inv ** 2) * caps["q"], inv * caps["k"]), 10),
                            "queue_full": measure_queue_full(lambda: ((inv ** 2) * caps["q"], inv * caps["k"]), 10)}
    per_op["g_beta"] = {"fenced": measure_fenced(
        lambda: _compute_g_beta(gdn.A_log, caps["a"], caps["b"], gdn.dt_bias), 10),
        "queue_full": measure_queue_full(
            lambda: _compute_g_beta(gdn.A_log, caps["a"], caps["b"], gdn.dt_bias), 10)}
    per_op["state_zeros"] = {"fenced": measure_fenced(
        lambda: mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32), 10),
        "queue_full": measure_queue_full(
            lambda: mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32), 10)}
    per_op["recurrence"] = {"fenced": measure_fenced(
        lambda: twin_rec(caps["q"], caps["k"], caps["v"], caps["g"], caps["beta"], state0)[0], 10),
        "queue_full": measure_queue_full(
            lambda: twin_rec(caps["q"], caps["k"], caps["v"], caps["g"], caps["beta"], state0)[0], 10)}
    normed = mx.fast.rms_norm(caps["y"], gdn.norm.weight, gdn.norm.eps)
    mx.eval(normed)
    zc = caps["z"]
    mx.eval(zc)
    per_op["gated_norm_pair"] = {
        "fenced": measure_fenced(lambda: (mx.fast.rms_norm(caps["y"], gdn.norm.weight, gdn.norm.eps),
                                          _precise_swiglu(caps["y"], zc, normed)), 10),
        "queue_full": measure_queue_full(lambda: (mx.fast.rms_norm(caps["y"], gdn.norm.weight, gdn.norm.eps),
                                                  _precise_swiglu(caps["y"], zc, normed)), 10)}
    out["micro"]["per_op"] = per_op

    # BF16 GEMM ceiling at the two projection shapes (rule 3's denominator)
    gemm = {}
    M = out["padded_rows"]
    for name, rows in (("qkv", out["chain_shape"]["in_proj_qkv_rows"]),
                       ("z_out", out["chain_shape"]["in_proj_z_rows"])):
        a = mx.random.normal((M, out["chain_shape"]["hidden"])).astype(mx.bfloat16)
        b = mx.random.normal((rows, out["chain_shape"]["hidden"])).astype(mx.bfloat16)
        mx.eval(a, b)
        ms = measure_queue_full(lambda: mx.matmul(a, b.T), 3)
        flops = 2 * M * rows * out["chain_shape"]["hidden"]
        gemm[name] = {"M": M, "N": rows, "K": out["chain_shape"]["hidden"],
                      "queue_full_ms": ms, "tflops": round(flops / (ms * 1e9), 3)}
    out["micro"]["bf16_gemm_ceiling"] = gemm

    # ---- chunked parallel-scan arm on the same real activations -------------------
    y_shipped = caps["y"]
    for C in (32, 64, 128):
        def call(c=C):
            return gated_delta_chunked(caps["q"], caps["k"], caps["v"], caps["g"], caps["beta"],
                                       mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim),
                                                mx.float32), C=c)[0]
        try:
            t0 = time.perf_counter()
            yc = call()
            fence(yc)
            first_ms = 1000 * (time.perf_counter() - t0)
            ms = measure_fenced(call, 5)
            qf = measure_queue_full(call, 3)
            d = (yc.astype(mx.float32) - y_shipped.astype(mx.float32))
            denom = mx.sqrt(mx.mean(y_shipped.astype(mx.float32) ** 2))
            rel = float(mx.sqrt(mx.mean(d ** 2)) / denom)
            out["chunked"].append({"C": C, "fenced_ms": ms, "queue_full_ms": qf,
                                   "first_call_ms": round(first_ms, 2),
                                   "rel_rmse_vs_shipped": round(rel, 6),
                                   "max_abs": round(float(mx.max(mx.abs(d))), 6)})
            print(f"[chunked] C={C}: fenced {ms} ms, queue_full {qf} ms, rel_rmse {rel:.5f}", flush=True)
        except Exception as exc:  # recorded, not hidden
            out["chunked"].append({"C": C, "error": f"{type(exc).__name__}: {exc}"})

    out["memory"] = {"peak_mb": round(mx.get_peak_memory() / 2**20, 1),
                     "active_mb": round(mx.get_active_memory() / 2**20, 1)}
    out["disk_free_gib_end"] = disk_free_gib()
    guard("end", out["guards"], swaps0)
    return out


def phase_scaling(args):
    """Recurrence and GDN-slot cost as a function of T in one fresh process."""
    import mlx.core as mx
    import mlx.nn as nn
    from enginetailor.models.clef_flash import engine, m4a012 as m4
    from enginetailor.models.clef_flash.contract import MAX_INPUT

    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta

    out = {"phase": "scaling", "chip": mx.device_info()["device_name"], "guards": [], "rows": [],
           "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()}
    swaps0 = swapouts()
    if guard("start", out["guards"], swaps0):
        out["void"] = True
        return out
    model, _ = engine.load(str(SNAPSHOT))
    if guard("after_load", out["guards"], swaps0):
        out["void"] = True
        return out
    mx.clear_cache()
    layers = model._text_model.layers
    gdn_idx = [i for i, l in enumerate(layers) if getattr(l, "is_linear", False)]

    def fence(*arrays):
        for a in arrays:
            mx.eval(a)
        mx.synchronize()

    def measure_fenced(fn, reps):
        ts = []
        for _ in range(reps):
            fence()
            t0 = time.perf_counter()
            fn()
            fence()
            ts.append(1000 * (time.perf_counter() - t0))
        return round(statistics.median(ts), 4)

    for t in (137, 480, 1024):
        record, t_actual = build_record(model, t)
        # capture layer-0 mixer input by wrapping only that mixer for one pass
        cap = {}
        li = gdn_idx[0]
        mixer = layers[li].linear_attn
        cls = type(mixer)

        class Cap(cls):
            def __call__(self, inputs, mask=None, cache=None):
                cap["x"] = mx.array(inputs)
                return super(Cap, self).__call__(inputs, mask=mask, cache=cache)

        Cap.__name__ = cls.__name__ + "Cap"
        mixer.__class__ = Cap
        t0 = time.perf_counter()
        model.logits(record, max_length=MAX_INPUT, truncate=False)
        mx.synchronize()
        wall = 1000 * (time.perf_counter() - t0)
        x = cap["x"]
        base = mixer.stock
        fast = mixer.fast
        qkv = fast.in_proj_qkv(x)
        z = fast.in_proj_z(x)
        b = fast.in_proj_b(x)
        a = fast.in_proj_a(x)
        z4 = z.reshape(1, t_actual, -1, base.head_v_dim)
        tt = min(32, 1 << (t_actual.bit_length() - 1))
        conv_k = mx.fast.metal_kernel(
            name="s31_causal_depthwise_conv",
            input_names=["x", "weight", "length", "kernel_size"],
            output_names=["out"], source=m4._CAUSAL_CONV_SOURCE)
        conv = nn.silu(conv_k(
            inputs=[qkv, base.conv1d.weight, t_actual, base.conv_kernel_size],
            template=[("InT", qkv.dtype)],
            grid=(base.conv_dim, t_actual, 1),
            threadgroup=(1024 // tt, tt, 1),
            output_shapes=[qkv.shape], output_dtypes=[qkv.dtype])[0])
        q, k, v = [tt2.reshape(1, t_actual, h, d) for tt2, h, d in zip(
            mx.split(conv, [base.key_dim, 2 * base.key_dim], -1),
            [base.num_k_heads, base.num_k_heads, base.num_v_heads],
            [base.head_k_dim, base.head_k_dim, base.head_v_dim])]
        q, k = base._normalize_qk(q, k)
        g, beta = _compute_g_beta(base.A_log, a, b, base.dt_bias)
        rec = m4.eight_lane_recurrence()
        state = mx.zeros((1, base.num_v_heads, base.head_v_dim, base.head_k_dim), dtype=mx.float32)
        y = rec(q, k, v, g, beta, state)[0]
        fence(y)
        rec_ms = measure_fenced(lambda: rec(q, k, v, g, beta, state)[0], 10)
        rec_qf = None
        fence()
        t0 = time.perf_counter()
        for _ in range(6):
            rec(q, k, v, g, beta, state)
        fence()
        rec_qf = round(1000 * (time.perf_counter() - t0) / 6, 4)
        row = {"T": t, "t_actual": t_actual, "wall_ms": round(wall, 1),
               "recurrence_fenced_ms": rec_ms, "recurrence_queue_full_ms": rec_qf,
               "recurrence_tflops_est": round(3 * 2 * 32 * 128 * 128 * t_actual / (rec_qf * 1e9), 3)}
        out["rows"].append(row)
        print(f"[scaling] T={t_actual}: wall {row['wall_ms']} ms, recurrence {rec_ms} ms "
              f"(queue-full {rec_qf})", flush=True)
        del cap, x, qkv, z, b, a, z4, conv, q, k, v, g, beta, y
        mx.clear_cache()
        if guard(f"after_T{t}", out["guards"], swaps0):
            out["void"] = True
            return out
    out["memory"] = {"peak_mb": round(mx.get_peak_memory() / 2**20, 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["forward", "scaling"], default="forward")
    ap.add_argument("--t", type=int, default=480)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = phase_forward(args) if args.phase == "forward" else phase_scaling(args)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, sort_keys=True))
    print(f"[done] wrote {path} void={result.get('void', False)}", flush=True)


if __name__ == "__main__":
    main()

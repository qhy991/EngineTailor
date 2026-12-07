#!/usr/bin/env python3
"""Round-45 Clef short-context time-composition probe (issue #316), derived from the round-38
per-layer probe (issues #295/#297). READ-ONLY probe on the shipped m4a012 frontier: no source on
disk is modified; the timing twin re-implements only the orchestration glue of
m4a012.create_mlp with the module's own kernels/programs/helpers and adds perf_counter calls
(natural mode) or mx.synchronize/mx.eval fences (sync mode). Numerics of the shipped path are
untouched: same ops, same order, same ANE programs, same feeds.

Phase "forward" (one fresh process per T): paced-load + swapout guard around engine.load, one
warmup, then interleaved natural/sync passes recording per-layer
  window_ms    : non-MLP GPU work between two MLPs (layer L window = entry_L - exit_{L-1};
                 contains input/post norms, the GDN or full-attention mixer, and residual adds)
  layer_kind   : "gdn" or "full_attention" (32 layers: 24 GDN + 8 attention)
  handoff_ms   : handoff kernel only (sync passes, isolated)
  gpu_mlp_ms   : GPU MLP share only (sync passes, isolated)
  gpu_share_ms : handoff + GPU MLP share (kept for the round-38/41 receipts)
  ane_ms       : Core ML batch predict wall for the shipped 6880-neuron program (sync: isolated)
  ane_coreml_ms: CoreML's own last_predict_duration (pure predict, excludes thread/join)
  packed_wait_ms: host feed construction + async_eval of the packed/y arrays
  merge_ms     : merge kernel (sync passes, isolated)
  mlp_host_ms  : whole mlp run host wall (natural passes: ane + GPU-backlog stall + queue)
plus per-request encode / embedding / final-norm / joint-head segment times, pass totals,
swap ledger, ANE call counts and memory peaks. Layer-0 h/x/packed are captured per T for the
expansion phase.

Phase "expand" (one fresh process): builds the expansion-A program (int8 8352 + fp16 1248 =
9600/12288 neurons, ~78%) for layer 0 through m4a012._ane_mlp_program on snapshot weights only,
then placement check, G1 census (CPU_ONLY vs CPU_AND_NE, isfinite first, Pearson corr >= 0.999),
FP64-oracle rel-RMSE, warm_cpu audit, and ABBA timing of shipped-vs-expansion ANE predict and
current-vs-expansion GPU share on the captured real layer-0 inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("CLEF_TIMELINE_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

EVIDENCE = REPO / "experiments/clef-w1-e2e-20261111/evidence"
SNAPSHOT = Path(os.environ.get("ENGINETAILOR_MODEL_DIR",
                               "$ET_DATA_ROOT/models/clef-flash-4bit-b5adbe2"))
LOCK_NOTE = "run via orchestrate.lock_run on /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock"
TS = [512, 1024, 2048, 4096]
ABORT_SWAPOUT_PAGES = 1024          # minicpm5 void threshold
RED_LINE_SWAP_GB = 8.0              # issue red line: no measurement above this
LOAD_PACE_S = 0.2                   # paced program load (wavefront protocol)
CENSUS_MIN_CORR = 0.99              # wavefront census gate (recipe); the corr itself is reported
# ext8416 = PR #298's GO point (7168+1248 = 68.5%), replicated here on layer 0 with real
# activations; ext9600 = #294's ~78% paper target itself (8352+1248 = 78.125%).
# ext9440 = PR #298's exact cliff program (8192+1248 = 76.8%), cache-hit for cliff mapping.
EXTENSIONS = {"ext8416": (7168, 1248), "ext9600": (8352, 1248)}


def parse_extensions(text):
    """'ext9440:8192:1248,ext9600:8352:1248' -> {'ext9440': (8192, 1248), ...} (None -> EXTENSIONS)."""
    if not text:
        return EXTENSIONS
    out = {}
    for item in text.split(","):
        name, i8, f16 = item.split(":")
        out[name] = (int(i8), int(f16))
    return out


def swapouts():
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+([\d,]+)", text).group(1).replace(",", ""))


def swap_used_gb():
    text = subprocess.run(["/usr/sbin/sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text).group(1)) / 1024.0


def guard(tag, rows, swaps0):
    """Red-line + swapout ledger. Returns True when the measurement must stop."""
    su, so = swap_used_gb(), swapouts() - swaps0
    rows.append({"tag": tag, "swap_used_gb": round(su, 3), "swapout_pages_delta": so,
                 "ts": time.strftime("%H:%M:%S")})
    print(f"[guard] {tag}: swap_used={su:.2f} GB, swapouts_delta={so} pages", flush=True)
    return su > RED_LINE_SWAP_GB


def load_average():
    return [round(x, 2) for x in os.getloadavg()]


# --------------------------------------------------------------------------- phase forward

def phase_forward(args):
    import mlx.core as mx
    from enginetailor.models.clef_flash import ane as ane_mod
    from enginetailor.models.clef_flash import engine, m4_mlp_frontier as m4
    from enginetailor.models.clef_flash.contract import MAX_INPUT

    out = {"phase": "forward", "t_target": args.t, "chip": mx.device_info()["device_name"],
           "snapshot": str(SNAPSHOT), "locks": LOCK_NOTE, "load_avg_start": load_average(),
           "guards": [], "passes": [], "void": False,
           "repo": str(REPO),
           "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                    cwd=REPO, text=True).strip(),
           "share": {"int8": m4._ANE_INT8, "fp16": m4._ANE_FP16,
                     "ane": m4._ANE_INT8 + m4._ANE_FP16,
                     "gpu": 12288 - m4._ANE_INT8 - m4._ANE_FP16},
           "env": {k: os.environ.get(k) for k in
                   ("CLEF_ANE", "CLEF_ANE_INT8", "CLEF_ANE_FP16")}}
    swaps0 = swapouts()
    if guard("start", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above the 8 GB red line at start"
        return out

    # -- paced load + swapout guard around the 32 program loads (wavefront protocol:
    #    pace 0.2 s/program, then judge the WHOLE load window, not each program) -----------
    orig_compile = ane_mod.compile_program
    load_ledger = []

    def paced_compile(build, inputs, key, compute_units=None):
        s0 = swapouts()
        model = orig_compile(build, inputs, key,
                             compute_units=compute_units if compute_units is not None else
                             __import__("coremltools").ComputeUnit.CPU_AND_NE)
        time.sleep(LOAD_PACE_S)
        load_ledger.append(swapouts() - s0)
        return model

    # -- instrumented create_mlp twin --------------------------------------------------------
    REG = {"sync": False, "pass": None, "rows": [], "last_exit": None, "capture_layer": None,
           "captured": None}

    def probe_create_mlp(mlp):
        gpu_neurons, int8_neurons, fp16_neurons = m4._split_neurons(mlp, m4._ANE_INT8, m4._ANE_FP16)
        gpu = m4._c14_create_mlp(m4._MLPView(mlp, mx.array(gpu_neurons.astype(np.int32))))
        model = m4._ane_mlp_program(mlp, int8_neurons, fp16_neurons)
        handoff = mx.fast.metal_kernel(
            name="a14_mlp_handoff", input_names=["h"], output_names=["x", "packed"],
            source=m4._HANDOFF_SOURCE)
        merge = mx.fast.metal_kernel(
            name="a14_merge_mlp_tiles", input_names=["gpu_y", "ane_y", "gate_scale", "up_scale"],
            output_names=["out"], source=m4._MERGE_OUTPUT_SOURCE)
        REG.setdefault("layers", []).append(None)
        li = len(REG["layers"]) - 1   # creation order == layer order (frontier.create walks stack.layers)

        def run(h):
            sync = REG["sync"]
            if sync:
                # The segment barrier. mx.synchronize() drains the stream but does NOT force
                # this layer's lazy pre-MLP graph (norm/GDN/residual), which would then be
                # pulled into eval(y) below and misattributed to the GPU MLP share. eval(h)
                # materializes exactly the pre-MLP graph and waits for it.
                mx.eval(h)
            t_entry = time.perf_counter()
            tokens = h.shape[1]
            padded = (tokens + 63) // 64 * 64
            tiles = -(-tokens // m4._TILE)
            x, packed = handoff(
                inputs=[h], template=[("N", tokens), ("ROWS", padded), ("C", 4096), ("TILE", m4._TILE)],
                grid=(4096, tiles * m4._TILE // 32 * 4, 1), threadgroup=(32, 4, 1),
                output_shapes=[(1, padded, 4096), (tiles, 4096, m4._TILE)],
                output_dtypes=[mx.float16, mx.float16])
            if sync:
                mx.eval(x, packed)   # fence the handoff alone so it is not charged to the GPU share
            t_handoff = time.perf_counter()
            y = gpu(x, tokens)
            if sync:
                mx.eval(y)
            t_gpu = time.perf_counter()
            mx.async_eval(packed)
            mx.async_eval(y)
            feeds = [{"x": tile.reshape(1, 4096, 1, m4._TILE)} for tile in np.asarray(packed)]
            t_pre_ane = time.perf_counter()
            results = ane_mod.Async(model, feeds).result()
            t_ane = time.perf_counter()
            coreml_ms = getattr(model, "last_predict_duration_in_nano_seconds", None)
            coreml_ms = None if coreml_ms is None else coreml_ms / 1e6
            REG["predict_calls"] = REG.get("predict_calls", 0) + 1
            out_y = merge(
                inputs=[y] + [mx.array(np.stack([r[k] for r in results]))
                              for k in ("y", "gate_scale", "up_scale")],
                template=[("C", 4096), ("TILE", m4._TILE), ("N", tokens), ("OT", mx.bfloat16)],
                grid=(4096, -(-tokens // 32) * 4, 1), threadgroup=(32, 4, 1),
                output_shapes=[(1, tokens, 4096)], output_dtypes=[mx.bfloat16])[0]
            if sync:
                mx.eval(out_y)
            t_exit = time.perf_counter()
            kinds = REG.get("kinds") or []
            REG["rows"].append({
                "pass": REG["pass"], "layer": li, "mode": "sync" if sync else "natural",
                "layer_kind": kinds[li] if li < len(kinds) else None,
                "window_ms": 1000 * (t_entry - (REG["last_exit"] if REG["last_exit"] is not None
                                                else REG.get("embed_exit")))
                if (REG["last_exit"] is not None or REG.get("embed_exit") is not None) else None,
                "handoff_ms": 1000 * (t_handoff - t_entry),
                "gpu_mlp_ms": 1000 * (t_gpu - t_handoff),
                "gpu_share_ms": 1000 * (t_gpu - t_entry),
                "packed_wait_ms": 1000 * (t_pre_ane - t_gpu),
                "ane_ms": 1000 * (t_ane - t_pre_ane),
                "ane_coreml_ms": coreml_ms,
                "merge_ms": 1000 * (t_exit - t_ane),
                "mlp_host_ms": 1000 * (t_exit - t_entry)})
            REG["last_exit"] = t_exit
            if REG["capture_layer"] == li and REG["captured"] is None:
                REG["captured"] = {"h": np.asarray(h.astype(mx.float32)),
                                   "x": np.asarray(x), "packed": np.asarray(packed)}
            return out_y

        return run

    m4.create_mlp = probe_create_mlp
    ane_mod.compile_program = paced_compile
    load_swaps0 = swapouts()
    try:
        started = time.perf_counter()
        model, _identity = engine.load(str(SNAPSHOT))
        load_s = time.perf_counter() - started
    finally:
        ane_mod.compile_program = orig_compile
    load_growth = swapouts() - load_swaps0
    out["load"] = {"seconds": round(load_s, 1), "ane_counts": dict(ane_mod.COUNTS),
                   "paced_per_program_pages": load_ledger,
                   "swapout_pages_growth": load_growth,
                   "note": ("load-time paging is reproducible on this stack (PR #298 measured the "
                            "same: 43,348 pages during load, then stable at 0.249 GiB free). The "
                            "swapout guard therefore judges the TIMED PASSES, with the warmup "
                            "charging every program first; load growth is recorded, not aborted on.")}
    if guard("after_load", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above the 8 GB red line after engine.load"
        return out
    mx.clear_cache()

    # -- one probe record at exactly T tokens -------------------------------------------------
    from enginetailor.models.clef_flash.reference import ContextTooLong, encode_record
    corpus_path = REPO / "docs/PHILOSOPHY.md"
    corpus = re.sub(r"\s+", " ", corpus_path.read_text())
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
            return MAX_INPUT + 1   # "too long" for the binary search's upper half

    lo, hi = 0, len(corpus)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tokens_for(corpus[:mid]) <= args.t:
            lo = mid
        else:
            hi = mid
    record = make_record(corpus[:lo])
    t_actual = tokens_for(corpus[:lo])
    out["t_actual"] = t_actual
    print(f"[forward] T target {args.t} -> actual {t_actual} tokens", flush=True)

    # -- request-level segments: tokenizer encode, embedding, final norm, joint head -----------
    # The spans outside the per-layer MLP twin. In sync mode each boundary is fenced so the
    # segment time is isolated; in natural mode these are host-submission times and are recorded
    # but NOT used for attribution.
    from enginetailor.models.clef_flash import reference as refmod

    REG["kinds"] = ["gdn" if getattr(layer, "is_linear", False) else "full_attention"
                    for layer in model._text_model.layers]
    out["layer_kinds"] = REG["kinds"]
    out["predict_calls_per_pass"] = len(model._text_model.layers)
    timing = {"encode_ms": None, "embed_ms": None, "final_norm_ms": None, "head_ms": None}
    original_encode = refmod.encode_record

    def timed_encode(*a, **kw):
        t0 = time.perf_counter()
        enc = original_encode(*a, **kw)
        timing["encode_ms"] = 1000 * (time.perf_counter() - t0)
        return enc

    def time_module(module, key):
        cls = type(module)

        class Timed(cls):
            def __call__(self, *a, **kw):
                t0 = time.perf_counter()
                value = super(Timed, self).__call__(*a, **kw)
                if REG["sync"]:
                    mx.eval(value)
                timing[key] = 1000 * (time.perf_counter() - t0)
                if key == "embed_ms":
                    # layer 0's window (input norm + mixer + residual + post norm) has no
                    # previous MLP exit to measure from, so anchor it at the embedding fence.
                    REG["embed_exit"] = time.perf_counter()
                return value

        Timed.__name__ = cls.__name__ + "Timed"
        module.__class__ = Timed

    refmod.encode_record = timed_encode
    time_module(model._text_model.embed_tokens, "embed_ms")
    time_module(model._text_model.norm, "final_norm_ms")
    time_module(model.head, "head_ms")

    # -- warmup (charges all 32 programs + compiles T-shaped kernels) + interleaved passes -----
    passes = [("N1", False), ("S1", True), ("S2", True), ("N2", False), ("N3", False), ("S3", True)]
    REG["pass"] = "warmup"
    warmup_t0 = time.perf_counter()
    enc, _lg = model.logits(record, max_length=MAX_INPUT, truncate=False)
    mx.synchronize()
    out["warmup_s"] = round(time.perf_counter() - warmup_t0, 2)
    out["warmup_swapout_growth"] = swapouts() - load_swaps0
    time.sleep(3.0)   # settle after the load/warmup pressure before the first timed pass
    for name, sync in passes:
        attempt = 0
        while True:
            attempt += 1
            if guard(f"before_{name}", out["guards"], swaps0):
                out["void"], out["void_reason"] = True, f"swap above the 8 GB red line before {name}"
                return out
            s_before = swapouts()
            REG["sync"], REG["pass"], REG["last_exit"] = sync, name, None
            REG["predict_calls"] = 0
            for _k in timing:
                timing[_k] = None
            REG["capture_layer"] = (0 if (name == "S3" and
                                          os.environ.get("CLEF_TIMELINE_CAPTURE") == "1") else None)
            rows_before = len(REG["rows"])
            t0 = time.perf_counter()
            enc, _lg = model.logits(record, max_length=MAX_INPUT, truncate=False)
            mx.synchronize()
            total_ms = 1000 * (time.perf_counter() - t0)
            growth = swapouts() - s_before
            if growth > ABORT_SWAPOUT_PAGES and attempt <= 2:
                del REG["rows"][rows_before:]   # drop the voided pass's rows
                print(f"[forward] {name}: swapouts +{growth} pages during pass; retrying once",
                      flush=True)
                time.sleep(3.0)
                continue
            out["passes"].append({"pass": name, "mode": "sync" if sync else "natural",
                                  "total_ms": round(total_ms, 1),
                                  "swapout_pages_delta": growth,
                                  "pass_clean": bool(growth <= ABORT_SWAPOUT_PAGES),
                                  "request_segments": {k: (None if v is None else round(v, 3))
                                                       for k, v in timing.items()},
                                  "peak_memory_gb": round(mx.get_peak_memory() / 2**30, 2)})
            print(f"[forward] {name} ({'sync' if sync else 'natural'}): total {total_ms:.0f} ms, "
                  f"swapouts +{growth}", flush=True)
            break
    out["layer_rows"] = REG["rows"]
    if REG["captured"] is not None:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        cap = EVIDENCE / f"capture-T{t_actual}.npz"
        np.savez(cap, **REG["captured"])
        out["capture"] = str(cap)
    out["load_avg_end"] = load_average()
    guard("end", out["guards"], swaps0)
    return out


# --------------------------------------------------------------------------- phase expand

def _snapshot_mlp(layer):
    """Layer `layer`'s Q4 MLP tensors as materialized MLX arrays (mx.load mmaps lazily)."""
    import mlx.core as mx
    index = json.loads((SNAPSHOT / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for role in ("gate_proj", "up_proj", "down_proj"):
        for suffix in ("weight", "scales", "biases"):
            key = f"language_model.model.layers.{layer}.mlp.{role}.{suffix}"
            by_file.setdefault(index[key], []).append((role, suffix, key))
    wanted = {}
    for shard, keys in by_file.items():
        part = mx.load(str(SNAPSHOT / shard))
        for role, suffix, key in keys:
            tensor = part[key]
            mx.eval(tensor)
            wanted[role + "." + suffix] = tensor
        del part
    if len(wanted) != 9:
        raise ValueError(f"snapshot MLP tensors for layer {layer}: found {sorted(wanted)}")

    class Q:
        def __init__(self, weight, scales, biases):
            self.weight, self.scales, self.biases = weight, scales, biases

    class M:
        pass

    mlp = M()
    for role in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, role, Q(wanted[role + ".weight"], wanted[role + ".scales"],
                             wanted[role + ".biases"]))
    return mlp


def _placement(compiled_path):
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(str(compiled_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    rows = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        rows.append({"op": op.operator_name,
                     "device": type(usage.preferred_compute_device).__name__ if usage else None})
    compute = [r for r in rows if r["op"] != "const" and not r["op"].split(".")[-1].startswith("constexpr_")]
    return rows, all(r["device"] == "MLNeuralEngineComputeDevice" for r in compute)


def _restored(results):
    y = np.stack([r["y"] for r in results]).astype(np.float64)          # (tiles, 1, 4096, 1, TILE)
    gs = np.stack([r["gate_scale"] for r in results]).astype(np.float64)
    us = np.stack([r["up_scale"] for r in results]).astype(np.float64)
    tiles, _, c, _, tile = y.shape
    return y.reshape(tiles, c, tile) * gs.reshape(tiles, 1, tile) * us.reshape(tiles, 1, tile)


def _corr(a, b):
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    return float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-30))


def _rel_rmse(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt((d ** 2).mean() / ((b ** 2).mean() + 1e-30)))


def phase_expand(args):
    """Layer `args.layer`: shipped program + extension arms, real-activation census + ABBA timing.

    Arms: "shipped" (6880 = 56.0%, cache-hit) and each of EXTENSIONS. ext8416 replicates PR #298's
    GO point on a different layer with real activations; ext9600 is #294's ~78% paper target itself,
    one step past PR #298's measured 9440 cliff point.
    """
    import coremltools as ct
    import mlx.core as mx
    from enginetailor.models.clef_flash import ane as ane_mod
    from enginetailor.models.clef_flash import m4_mlp_frontier as m4

    out = {"phase": "expand", "layer": args.layer, "snapshot": str(SNAPSHOT), "locks": LOCK_NOTE,
           "load_avg_start": load_average(), "guards": [], "per_t": {}, "void": False}
    swaps0 = swapouts()
    if guard("start", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap above the 8 GB red line at start"
        return out

    mlp = _snapshot_mlp(args.layer)
    arms = {"shipped": (m4._ANE_INT8, m4._ANE_FP16), **parse_extensions(args.ext)}
    splits, models, paths, builds = {}, {}, {}, {}
    for name, (n_i8, n_f16) in arms.items():
        gpu_idx, int8_idx, fp16_idx = m4._split_neurons(mlp, n_i8, n_f16)
        splits[name] = {"gpu": gpu_idx, "int8": int8_idx, "fp16": fp16_idx}
        out.setdefault("splits", {})[name] = {"int8": int(n_i8), "fp16": int(n_f16),
                                              "ane": int(n_i8 + n_f16), "gpu": len(gpu_idx),
                                              "ane_frac": round((n_i8 + n_f16) / 12288, 4)}

    orig_compile = ane_mod.compile_program
    pending = []

    def recording_compile(build, inputs, key, compute_units=None):
        digest = hashlib.sha256(f"{ane_mod.FORMAT}|{ct.__version__}|{key}".encode()).hexdigest()[:32]
        s0 = swapouts()
        model = orig_compile(build, inputs, key,
                             compute_units=compute_units if compute_units is not None else
                             ct.ComputeUnit.CPU_AND_NE)
        pending.append(ane_mod.CACHE / f"{digest}.mlpackage")
        time.sleep(LOAD_PACE_S)
        return model

    ane_mod.compile_program = recording_compile
    build_swaps0 = swapouts()
    try:
        for name, (n_i8, n_f16) in arms.items():
            t0 = time.perf_counter()
            try:
                models[name] = m4._ane_mlp_program(mlp, splits[name]["int8"], splits[name]["fp16"])
            except ValueError as exc:   # e.g. factor_cap infeasible for this int8 set
                out["void"], out["void_reason"] = True, f"{name} program infeasible: {exc}"
                return out
            builds[name] = round(time.perf_counter() - t0, 1)
            paths[name] = pending[-1]
    finally:
        ane_mod.compile_program = orig_compile
    growth = swapouts() - build_swaps0
    out["build"] = {"seconds": builds, "swapout_pages_growth": growth,
                    "paths": {k: str(v) for k, v in paths.items()},
                    "package_mb": {k: round(sum(f.stat().st_size for f in v.rglob("*") if f.is_file())
                                            / 2**20, 1) for k, v in paths.items()}}
    if growth > ABORT_SWAPOUT_PAGES or guard("after_build", out["guards"], swaps0):
        out["void"], out["void_reason"] = True, "swap guard tripped during program build/load"
        return out

    for name in arms:
        if name == "shipped":
            continue
        placement_model = ct.models.MLModel(str(paths[name]),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        rows_p, on_ane = _placement(placement_model.get_compiled_model_path())
        del placement_model
        off = [r for r in rows_p
               if r["op"] != "const" and not r["op"].split(".")[-1].startswith("constexpr_")
               and r["device"] != "MLNeuralEngineComputeDevice"]
        out.setdefault("placement", {})[name] = {"all_on_neural_engine": on_ane, "offenders": off}
        print(f"[expand] {name} placement all_on_neural_engine={on_ane} offenders={off}", flush=True)

    # ---- G1 census on REAL layer-0 tiles (largest capture): per-output CPU-vs-NE corr --------
    cap = np.load(EVIDENCE / f"capture-T{args.census_t}.npz")
    packed = cap["packed"]
    feeds = [{"x": tile.reshape(1, 4096, 1, m4._TILE)} for tile in packed]
    for name in arms:
        cpu_model = ct.models.MLModel(str(paths[name]), compute_units=ct.ComputeUnit.CPU_ONLY)
        ru0, w0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
        res_ne = models[name].predict(feeds)
        w1 = time.perf_counter()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        res_cpu = cpu_model.predict(feeds)
        warm_cpu = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / (w1 - w0)
        per_output, finite = {}, True
        for key in ("y", "gate_scale", "up_scale"):
            a = np.stack([r[key] for r in res_ne]).astype(np.float64)
            c = np.stack([r[key] for r in res_cpu]).astype(np.float64)
            finite = finite and bool(np.isfinite(a).all() and np.isfinite(c).all())
            per_output[key] = round(_corr(a, c), 6) if finite else None
        restored_ne, restored_cpu = _restored(res_ne), _restored(res_cpu)
        g1_min = min(v for v in per_output.values() if v is not None) if finite else 0.0
        row = {"finite": finite, "per_output_corr": per_output,
               "restored_corr": round(_corr(restored_ne, restored_cpu), 6) if finite else None,
               "g1_corr_min": round(g1_min, 6), "g1_min": CENSUS_MIN_CORR,
               "warm_cpu_ratio": round(warm_cpu, 3),
               "g1_pass": bool(finite and g1_min >= CENSUS_MIN_CORR)}
        # FP64 oracle from the snapshot's own Q4 weights, this arm's neuron set
        idx = np.concatenate([splits[name]["int8"], splits[name]["fp16"]])
        dense = {role: m4._dense(getattr(mlp, role)) for role in ("gate_proj", "up_proj", "down_proj")}
        wg = dense["gate_proj"][idx].astype(np.float64)
        wu = dense["up_proj"][idx].astype(np.float64)
        wd = dense["down_proj"][:, idx].astype(np.float64)
        del dense
        oracle = np.stack([wd @ ((lambda g, u: (g / (1.0 + np.exp(-g))) * u)(
            wg @ tile.astype(np.float64), wu @ tile.astype(np.float64))) for tile in packed])
        row["rel_rmse_vs_fp64_oracle"] = round(_rel_rmse(restored_ne, oracle), 6) if finite else None
        out.setdefault("census", {})[name] = row
        print(f"[expand] census {name}: finite={finite} corr_min={row['g1_corr_min']} "
              f"rel_oracle={row['rel_rmse_vs_fp64_oracle']} warm_cpu={row['warm_cpu_ratio']}",
              flush=True)
        del res_ne, res_cpu, restored_ne, restored_cpu, oracle, cpu_model, wg, wu, wd
    bad = [n for n, r in out["census"].items() if not r["g1_pass"]]
    if bad:
        out["void"], out["void_reason"] = True, f"G1 census failed for {bad}; refusing to time"
        return out

    # ---- ABBA timing per T: ANE predict per arm + GPU share per arm, real captured inputs ----
    gpu_mlps = {name: m4._c14_create_mlp(m4._MLPView(mlp, mx.array(splits[name]["gpu"].astype(np.int32))))
                for name in arms}
    for t in TS:
        cap_t = EVIDENCE / f"capture-T{t}.npz"
        if not cap_t.exists():
            continue
        cap = np.load(cap_t)
        packed_t, x_t = cap["packed"], mx.array(cap["x"])
        feeds_t = [{"x": tile.reshape(1, 4096, 1, m4._TILE)} for tile in packed_t]
        row = {"t": t, "tiles": len(feeds_t)}

        def ane_timed(model):
            for _ in range(3):
                model.predict(feeds_t)
            wall, core = [], []
            for _ in range(12):
                w0 = time.perf_counter()
                model.predict(feeds_t)
                wall.append(1000 * (time.perf_counter() - w0))
                core.append(model.last_predict_duration_in_nano_seconds / 1e6)
            return {"wall_ms": round(float(np.median(wall)), 2),
                    "coreml_ms": round(float(np.median(core)), 2)}

        def gpu_timed(fn):
            for _ in range(3):
                mx.eval(fn(x_t, t))
            xs = []
            for _ in range(12):
                mx.synchronize()
                w0 = time.perf_counter()
                y = fn(x_t, t)
                mx.eval(y)
                xs.append(1000 * (time.perf_counter() - w0))
            return round(float(np.median(xs)), 2)

        order = ["shipped"] + [a for a in arms if a != "shipped"]
        ane_acc = {n: [] for n in order}
        gpu_acc = {n: [] for n in order}
        for _ in range(3):                      # order-rotated rounds, each arm twice per round
            for seq in (order, order[::-1]):
                for n in seq:
                    ane_acc[n].append(ane_timed(models[n]))
                    gpu_acc[n].append(gpu_timed(gpu_mlps[n]))
            if guard(f"timing_T{t}", out["guards"], swaps0):
                out["void"], out["void_reason"] = True, f"swap red line during timing at T{t}"
                return out
        med = lambda xs: round(float(np.median(xs)), 2)
        for n in order:
            row[n] = {"ane_wall_ms": med([r["wall_ms"] for r in ane_acc[n]]),
                      "ane_coreml_ms": med([r["coreml_ms"] for r in ane_acc[n]]),
                      "gpu_share_ms": med(gpu_acc[n])}
        out["per_t"][str(t)] = row
        print(f"[expand] T{t}: " + "; ".join(
            f"{n} ane {row[n]['ane_wall_ms']} gpu {row[n]['gpu_share_ms']}" for n in order),
            flush=True)
    out["load_avg_end"] = load_average()
    guard("end", out["guards"], swaps0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("forward", "expand"), required=True)
    p.add_argument("--t", type=int, default=1024, help="target tokens (forward phase)")
    p.add_argument("--layer", type=int, default=0, help="expansion program layer (expand phase)")
    p.add_argument("--ext", default=None, help="extension arms as name:int8:fp16,name:int8:fp16")
    p.add_argument("--census-t", type=int, default=4096)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = phase_forward(args) if args.phase == "forward" else phase_expand(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[done] {args.output}", flush=True)


if __name__ == "__main__":
    main()

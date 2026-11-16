#!/usr/bin/env python3
"""Jev / M4 SDPA dispatch probe (round 93, issue #453; prepared, not executed).

Purpose
-------
Round 92 priced FA SDPA at 13.38 ms/unit from the forced-eval A2 table and
compared it with a 2.744 ms bd128 atlas anchor, leaving two confounds: the MLX
version (0.31.2 vs 0.32.4) and the geometry (16x128 vs 8x256).  Reading the
pinned MLX 0.32.4 dispatch (``ScaledDotProductAttention::use_fallback`` in
mlx/backend/metal/scaled_dot_product_attention.cpp) resolves part of that
without a device: for a prefill call with ``head_dim == 256`` and
``q_len > 8`` the dispatcher deliberately takes the *unfused* fallback
("Unfused path is faster for following shapes"), even though the metallib
ships bd256 steel_attention kernels.  The fallback materializes
``[B, Hk, G, q_len, kv_len]`` scores, applies a right-aligned causal mask
(``offset = kv_len - q_len``), softmaxes in fp32 and runs a second matmul.

That matters for the GPU/ANE wavefront: K=2 splits the row into two 1393-token
chunks, so the wavefront's FA layers drop below the 2048-token threshold at
which the *stock* full-T path (2786 == 2786) is routed to the fused kernel.
The wavefront may therefore pay a dispatch penalty on SDPA that the stock path
does not.

The decisive measurement is not a hand-written split kernel (round 92's Q2):
MLX already exposes the same-geometry floor as ``force_fused=True``.  This
probe measures, at the exact shapes:

  * default  = MLX's chosen path (fallback / unfused for bd256 prefill),
  * fused    = ``force_fused=True`` (bd256 steel_attention),
  * stock    = the full-T shape the stock path would use (fused by dispatch),

on zeros (data-independent timing) and, optionally, on real captured q/k/v from
a GPU-MLP twin of the wavefront (no ANE programs).  The real arm also reports
the numerical delta between the two paths.

This file was written and statically checked in round 93 but NOT executed:
measurement waited for swap used below 3 GiB, and that round ran at 5.9 GiB
(device_runs: 0).  Round 94 (issue #455) restated the hard red line as "stop
above 8 GiB" and explicitly allowed a light, model-free measurement, so the
zeros arm ran under ``--swap-limit-mib`` (the flag defaults to the round-93
3 GiB gate; ``--real`` still requires it).  The decision rule in ``decide()``
is pre-registered here and in runs/round93-sdpa-dispatch-20261117/META.md; it
was fixed before any device number was collected and is unchanged.

Usage
-----
    # static check, no MLX import, no device (default when no --run):
    python3 probe/jev_sdpa_dispatch.py

    # device run (requires both Metal locks and the owner's swap gate):
    python3 orchestrate/lock_run.py \
        --lock /tmp/enginetailor-metal.lock \
        --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
        probe/jev_sdpa_dispatch.py --run --real \
        --out runs/round93-sdpa-dispatch-20261117/receipt.json --execute

    # light zeros-only run (no model, no ANE) under the round-94 8 GiB red line:
    python3 orchestrate/lock_run.py \
        --lock /tmp/enginetailor-metal.lock \
        --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
        probe/jev_sdpa_dispatch.py --run --execute --swap-limit-mib 8192 \
        --out runs/<run>/receipt.json

``--execute`` is required in addition to ``--run`` so an accidental invocation
cannot start a Metal measurement.

This probe does not load ANE programs, does not run a gate or bench, does not
change model values, and does not write repository source.
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOCKS = (
    "/tmp/enginetailor-metal.lock",
    str(Path.home() / ".cache/enginetailor/metal-measure.lock"),
)
JEV_PY = Path(os.environ.get("JEV_PY", "/Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python"))
MODEL_DIR = Path(os.environ.get("JEV_MODEL", "/Users/haiyan-mini/Agent4Kernel/models/MiniCPM-OCR-Jev-56960237"))
WORKLOAD = Path(os.environ.get("JEV_WORKLOAD", "/Users/haiyan-mini/Agent4Kernel/jev-corpus/workload.json"))
SITE = Path(os.environ.get("JEV_SITE", str(JEV_PY.parent.parent / "lib/python3.12/site-packages")))
ROW_ID = os.environ.get("JEV_ROW", "655")

# Row 655 (T=2786) under the wavefront's K=2 schedule, PAD=1408.
TEXT_TOKENS = 2786
CHUNK = 1393
CHUNKS = 2
FA_LAYERS = 6
HEADS, KV_HEADS, HEAD_DIM = 8, 2, 256
PAD = 1408
K_COUNT = 2

# Ledger constants carried from rounds 89/91/92 (lane ms at k = g_lane/g_inv).
LANE_SCALE = 0.69732
C3_THRESHOLD_LANE_MS = 114.7
OTHER_ITEMS_LANE_MS = 49.1          # out_proj 19.8 + o_proj 13.7 + qknorm 15.6 (upper bounds)
SDPA_REQUIRED_LANE_MS = round(C3_THRESHOLD_LANE_MS - OTHER_ITEMS_LANE_MS, 1)  # 65.6
SDPA_SCREEN_LANE_MS = 60.0          # round 92 R2 candidate screen
A2_SDPA_MEDIAN_MS = 13.38
ATLAS_ANCHOR_MS = 2.7439590194262564  # MLX 0.31.2, 16x128, T=1408 causal fp16
SWAP_LIMIT_MIB = 3072.0          # owner gate from round 93 (issue #453)
SWAP_RED_LINE_MIB = 8192.0       # owner red line restated in round 94 (issue #455): stop above this
WARM, ITERS = 5, 21


# ---------------------------------------------------------------------------
# Pure helpers (no MLX / no numpy; importable by the CPU tests)
# ---------------------------------------------------------------------------

def causal_offset(q_len: int, kv_len: int) -> int:
    """Right-aligned causal diagonal used by both the fused and the fallback path."""
    if kv_len < q_len:
        raise ValueError(f"causal prefill requires kv_len >= q_len, got {q_len}/{kv_len}")
    return kv_len - q_len


def parse_swap_used_mib(text: str) -> float:
    match = re.search(r"used = ([\d.]+)([MG])", text)
    if not match:
        raise ValueError(f"cannot parse swap usage: {text!r}")
    value, unit = float(match.group(1)), match.group(2)
    return value * (1024.0 if unit == "G" else 1.0)


def swap_allows(swap_used_mib: float, swap_limit_mib: float = SWAP_LIMIT_MIB) -> bool:
    """Owner swap gate.

    Round 93 set a 3 GiB measurement gate for the full probe; round 94 restated
    the hard red line as "stop above 8 GiB" and explicitly allowed light,
    model-free measurement.  A caller may therefore *lower* the per-run limit
    (never raise it above the red line), and the red line itself is absolute.
    """
    if swap_limit_mib > SWAP_RED_LINE_MIB:
        raise ValueError(
            f"swap limit {swap_limit_mib:.0f} MiB exceeds the owner red line "
            f"{SWAP_RED_LINE_MIB:.0f} MiB"
        )
    return swap_used_mib <= swap_limit_mib


def wavefront_sdpa_totals(c0_ms: float, c1_ms: float, layers: int = FA_LAYERS) -> dict:
    """Wavefront attention total: ``layers`` FA layers x (chunk 0 + chunk 1)."""
    raw = layers * (c0_ms + c1_ms)
    return {"raw_ms": raw, "lane_ms": raw * LANE_SCALE, "layers": layers}


def decide(saved_raw_ms: float, other_lane_ms: float = OTHER_ITEMS_LANE_MS,
           threshold_lane_ms: float = C3_THRESHOLD_LANE_MS,
           lane_scale: float = LANE_SCALE) -> dict:
    """Pre-registered C3 decision from the measured SDPA saving.

    ``saved_raw_ms`` is the sum over the 12 wavefront FA units of
    (default_ms - fused_ms).  Both the other-items budget and the SDPA price are
    upper bounds measured under forced evaluation, so the sum is an upper bound
    on recoverable lane time: if it is below the C3 threshold, C3 can close
    regardless of any in-lane discount.
    """
    saved_lane = saved_raw_ms * lane_scale
    total = saved_lane + other_lane_ms
    if saved_lane < 0:
        verdict = "CLOSE"
        reason = "forced fused is slower than the dispatched fallback; no SDPA headroom on this path"
    elif total >= threshold_lane_ms and saved_lane >= SDPA_REQUIRED_LANE_MS:
        verdict = "CANDIDATE"
        reason = "SDPA saving alone reaches the C3 requirement with the other measured items"
    elif saved_lane >= SDPA_SCREEN_LANE_MS:
        verdict = "MARGINAL"
        reason = "SDPA clears the 60 lane screen but not the 65.6 lane C3 requirement"
    elif saved_lane >= 30.0:
        verdict = "MARGINAL"
        reason = "30-60 lane; report the number, do not open a candidate or close C3"
    else:
        verdict = "CLOSE"
        reason = "SDPA saving is below 30 lane; the other items alone are below the C3 threshold"
    return {
        "saved_raw_ms": saved_raw_ms,
        "saved_lane_ms": saved_lane,
        "other_items_lane_ms": other_lane_ms,
        "upper_bound_total_lane_ms": total,
        "c3_threshold_lane_ms": threshold_lane_ms,
        "required_sdpa_lane_ms": SDPA_REQUIRED_LANE_MS,
        "screen_lane_ms": SDPA_SCREEN_LANE_MS,
        "verdict": verdict,
        "reason": reason,
    }


def median(values):
    return statistics.median(values) if values else None


# ---------------------------------------------------------------------------
# Host / static checks (no device)
# ---------------------------------------------------------------------------

def sh(argv):
    return subprocess.run(argv, capture_output=True, text=True, cwd=ROOT).stdout


def host_snapshot() -> dict:
    vm = sh(["/usr/bin/vm_stat"])
    swapouts = re.search(r"Swapouts:\s+(\d+)", vm)
    thermal = re.search(r"(\d+)\s*$", sh(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"]))
    return {
        "epoch": time.time(),
        "swapouts": int(swapouts.group(1)) if swapouts else None,
        "swap_used_mib": parse_swap_used_mib(sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"])),
        "thermal": int(thermal.group(1)) if thermal else 0,
        "load": list(os.getloadavg()),
    }


def installed_version(site: Path, dist: str) -> str | None:
    matches = sorted(site.glob(f"{dist}-*.dist-info/METADATA"))
    if not matches:
        return None
    for line in matches[-1].read_text(errors="replace").splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def _function_args(path: Path, function: str) -> set[str] | None:
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function:
            args = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
            return set(args)
    return None


def check_static(swap_limit_mib: float = SWAP_LIMIT_MIB) -> dict:
    checks, errors, warnings = {}, [], []

    def check(name, condition, detail=None, fatal=True):
        checks[name] = {"ok": bool(condition)}
        if not condition:
            if detail:
                checks[name]["detail"] = detail
            (errors if fatal else warnings).append(f"{name}: {detail}")

    for label, path in (("jev_python", JEV_PY), ("model_dir", MODEL_DIR), ("workload", WORKLOAD),
                        ("lock_run", ROOT / "orchestrate/lock_run.py"), ("site_packages", SITE)):
        check(label, path.exists(), str(path))
    if not SITE.is_dir():
        return {"schema": "enginetailor.jev-sdpa-dispatch.check.v1", "checks": checks,
                "errors": errors, "warnings": warnings, "ok": False}

    mlx_version = installed_version(SITE, "mlx")
    vlm_version = installed_version(SITE, "mlx_vlm")
    check("mlx_version", mlx_version == "0.32.4", f"installed {mlx_version}, probe requires 0.32.4")
    check("mlx_vlm_version", vlm_version == "0.7.11", f"installed {vlm_version}, probe requires 0.7.11")

    fast_stub = SITE / "mlx/core/fast.pyi"
    check("fast_pyi", fast_stub.exists(), str(fast_stub))
    if fast_stub.exists():
        stub = fast_stub.read_text(errors="replace")
        check("force_fused_binding", "force_fused" in stub, "force_fused kwarg missing from fast.pyi")
    base_sdpa = SITE / "mlx_vlm/models/base.py"
    args = _function_args(base_sdpa, "scaled_dot_product_attention")
    check("vlm_sdpa_signature", args is not None and {"queries", "keys", "values", "cache", "scale", "mask"} <= args,
          f"args={sorted(args) if args else None}")
    language = SITE / "mlx_vlm/models/qwen3_5/language.py"
    check("language_module", language.exists() and "scaled_dot_product_attention" in language.read_text(errors="replace"),
          str(language))
    ane = ROOT / "enginetailor/models/jev/ane.py"
    check("wavefront_module", ane.exists() and "class Wavefront" in ane.read_text(errors="replace"),
          str(ane))
    engine = ROOT / "enginetailor/models/jev/engine.py"
    check("engine_module", engine.exists() and "class Engine" in engine.read_text(errors="replace"),
          str(engine))

    status = sh(["git", "status", "--porcelain", "--untracked-files=normal"]).strip()
    check("clean_checkout", not status, "uncommitted changes; commit the probe before a measurement", fatal=False)
    swap = parse_swap_used_mib(sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"]))
    check("swap_gate", swap_allows(swap, swap_limit_mib),
          f"swap used {swap:.0f} MiB > owner gate {swap_limit_mib:.0f} MiB (do not run this round)", fatal=False)
    thermal = host_snapshot()["thermal"]
    check("thermal_gate", thermal == 0, f"thermal pressure {thermal} != 0", fatal=False)

    return {
        "schema": "enginetailor.jev-sdpa-dispatch.check.v1",
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
        "swap_used_mib": swap,
        "swap_limit_mib": swap_limit_mib,
        "swap_red_line_mib": SWAP_RED_LINE_MIB,
        "mlx_version": mlx_version,
        "mlx_vlm_version": vlm_version,
        "expected_run_command": (
            "python3 orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock "
            "--lock ~/.cache/enginetailor/metal-measure.lock -- "
            f"{JEV_PY} probe/jev_sdpa_dispatch.py --run --execute --real --out <receipt.json>"
        ),
    }


# ---------------------------------------------------------------------------
# Device arm (imports MLX lazily; not executed in round 93)
# ---------------------------------------------------------------------------

def _locks_held() -> list[str]:
    try:
        from orchestrate.lock_run import inherited_lock_fds
    except Exception:
        return []
    fds = inherited_lock_fds(LOCKS)
    if not fds:
        return []
    identities = {}
    for path in LOCKS:
        try:
            st = Path(path).expanduser().resolve().stat()
            identities[(st.st_dev, st.st_ino)] = path
        except FileNotFoundError:
            continue
    held = []
    for fd in fds:
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) in identities:
                held.append(identities[(st.st_dev, st.st_ino)])
        except OSError:
            pass
    return sorted(set(held))


def _time_call(mx, fn, warm=WARM, iters=ITERS):
    for _ in range(warm):
        mx.eval(fn())
    mx.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = fn()
        mx.eval(y)
        mx.synchronize()
        samples.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(samples), samples


def _sdpa(mx, q, k, v, scale, mask, force_fused):
    kwargs = {"scale": scale, "mask": mask}
    if force_fused:
        kwargs["force_fused"] = True
    return mx.fast.scaled_dot_product_attention(q, k, v, **kwargs)


def _zeros_arm(mx, shapes):
    """Data-independent timing at exact shapes; no model, no ANE."""
    results = {}
    for name, (heads, kv_heads, q_len, kv_len, head_dim) in shapes.items():
        q = mx.zeros((1, heads, q_len, head_dim), dtype=mx.float16)
        k = mx.zeros((1, kv_heads, kv_len, head_dim), dtype=mx.float16)
        v = mx.zeros((1, kv_heads, kv_len, head_dim), dtype=mx.float16)
        scale = head_dim ** -0.5
        row = {"q_len": q_len, "kv_len": kv_len, "heads": heads, "kv_heads": kv_heads,
               "head_dim": head_dim, "causal_offset": causal_offset(q_len, kv_len),
               "dtype": "float16"}
        for mode, force in (("default", False), ("fused", True)):
            try:
                med, samples = _time_call(mx, lambda q=q, k=k, v=v, scale=scale, force=force:
                                          _sdpa(mx, q, k, v, scale, "causal", force))
                row[mode] = {"median_ms": med, "samples_ms": samples}
            except Exception as exc:  # a missing fused kernel is data, not a crash
                row[mode] = {"error": f"{type(exc).__name__}: {exc}"}
        row["saving_ms"] = (
            row["default"]["median_ms"] - row["fused"]["median_ms"]
            if "median_ms" in row.get("default", {}) and "median_ms" in row.get("fused", {})
            else None
        )
        results[name] = row
    return results


class _GPUMLP:
    """Wavefront MLP stand-in: the model's real MLP on the GPU, no Core ML program."""

    def __init__(self, mlp):
        self.mlp = mlp

    def predict(self, inputs):
        import numpy as np
        import mlx.core as mx
        host = inputs["x"]  # [1, H, 1, PAD] fp16
        x = mx.array(host)[:, :, 0, :].transpose(0, 2, 1)  # [1, PAD, H]
        y = self.mlp(x)[0][None, None]                     # [1, 1, PAD, H]
        mx.eval(y)
        return {"y": np.asarray(y)}


def _capture_units(mx):
    """Run a GPU-MLP twin of the real wavefront and capture every FA unit's q/k/v."""
    from mlx_vlm.utils import prepare_inputs
    from enginetailor.models.jev import ane
    from enginetailor.models.jev.contract import workload as load_workload
    from enginetailor.models.jev.engine import Engine

    os.environ["JEV_ANE_WAVEFRONT"] = "0"   # Engine loads the stock model only
    engine = Engine(MODEL_DIR)
    cases, meta = load_workload(WORKLOAD, "timing")
    row = next((c for c in cases if c["id"] == ROW_ID), None)
    if row is None:
        raise SystemExit(f"row {ROW_ID} not in the timing split")
    images = [engine.scoring.load_image(row["record"][k]) for k in ("orig_image", "render_image")]
    prompts = engine.scoring.build_prompt(row["record"]["ocr_text"])
    inputs = prepare_inputs(engine.processor, images=images, prompts=prompts, add_special_tokens=False)
    features = engine.model.get_input_embeddings(
        input_ids=inputs["input_ids"],
        pixel_values=inputs.get("pixel_values"),
        mask=inputs.get("attention_mask"),
        image_grid_thw=inputs.get("image_grid_thw"),
    )
    mx.eval(features.inputs_embeds)
    mx.synchronize()

    lm = engine.model.language_model
    wf = ane.Wavefront(MODEL_DIR)
    wf.k, wf.pad = ane._k_and_pad()
    if (wf.k, wf.pad) != (K_COUNT, PAD):
        raise RuntimeError(f"wavefront family changed: K={wf.k} PAD={wf.pad}, expected {K_COUNT}/{PAD}")
    wf.progs = {i: _GPUMLP(layer.mlp) for i, layer in enumerate(lm.layers)}

    captured = []
    original = wf.lang.scaled_dot_product_attention

    def hook(q, k, v, cache=None, scale=None, mask=None, sinks=None):
        captured.append({"q": q, "k": k, "v": v, "scale": float(scale), "mask": mask,
                         "cache": cache})
        return original(q, k, v, cache=cache, scale=scale, mask=mask, sinks=sinks)

    wf.lang.scaled_dot_product_attention = hook
    try:
        out = wf.model_call(lm, None, inputs_embeds=features.inputs_embeds,
                            position_ids=features.position_ids)
        mx.eval(out)
        mx.synchronize()
    finally:
        wf.lang.scaled_dot_product_attention = original

    units = []
    for idx, cap in enumerate(captured):
        q, k, v = cap["q"], cap["k"], cap["v"]
        if q.ndim != 4 or q.shape[1] != HEADS or q.shape[3] != HEAD_DIM or k.shape[1] != KV_HEADS:
            raise RuntimeError(f"unit {idx}: unexpected q/k shape {q.shape} / {k.shape}")
        units.append({
            "index": idx,
            "fa_layer": idx // CHUNKS,
            "chunk": idx % CHUNKS,
            "q_len": int(q.shape[2]),
            "kv_len": int(k.shape[2]),
            "heads": int(q.shape[1]),
            "kv_heads": int(k.shape[1]),
            "head_dim": int(q.shape[3]),
            "dtype": str(q.dtype),
            "scale": cap["scale"],
            "mask_kind": cap["mask"] if isinstance(cap["mask"], str) else type(cap["mask"]).__name__,
            "q": q, "k": k, "v": v, "mask": cap["mask"],
        })
    expected = FA_LAYERS * CHUNKS
    if len(units) != expected:
        raise RuntimeError(f"captured {len(units)} FA units, expected {expected}")
    if sorted({u["kv_len"] for u in units}) != [CHUNK, TEXT_TOKENS]:
        raise RuntimeError(
            "captured kv lengths do not match the K=2 wavefront: "
            + str(sorted({u['kv_len'] for u in units})))
    return units, engine.identity


def _real_arm(mx, units):
    """Per-unit default vs forced-fused on real captured tensors + output delta."""
    rows = []
    for unit in units:
        q, k, v, scale, mask = unit["q"], unit["k"], unit["v"], unit["scale"], unit["mask"]
        default = _sdpa(mx, q, k, v, scale, mask, False)
        fused = _sdpa(mx, q, k, v, scale, mask, True)
        mx.eval(default, fused)
        d = (default.astype(mx.float32) - fused.astype(mx.float32))
        max_abs = float(mx.max(mx.abs(d)))
        rms = float(mx.sqrt(mx.mean(d * d)))
        denom = float(mx.sqrt(mx.mean(default.astype(mx.float32) ** 2)))
        del d
        default_med, default_samples = _time_call(mx, lambda: _sdpa(mx, q, k, v, scale, mask, False))
        fused_med, fused_samples = _time_call(mx, lambda: _sdpa(mx, q, k, v, scale, mask, True))
        del default, fused
        rows.append({
            "index": unit["index"], "fa_layer": unit["fa_layer"], "chunk": unit["chunk"],
            "q_len": unit["q_len"], "kv_len": unit["kv_len"], "mask_kind": unit["mask_kind"],
            "default_ms": default_med, "fused_ms": fused_med,
            "saving_ms": default_med - fused_med,
            "default_samples_ms": default_samples, "fused_samples_ms": fused_samples,
            "delta_max_abs": max_abs, "delta_rms": rms,
            "delta_rel_rms": (rms / denom) if denom else None,
        })
    return rows


def _code_commit() -> str:
    return sh(["git", "rev-parse", "HEAD"]).strip()


def _write_receipt(path: Path, value: dict) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite an existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run(args) -> int:
    if not args.execute:
        raise SystemExit("--run requires --execute as an explicit second confirmation")
    held = _locks_held()
    missing = [lock for lock in LOCKS if lock not in held]
    if missing:
        raise SystemExit(
            "both Metal locks must be held by an ancestor (orchestrate.lock_run); missing: "
            + ", ".join(missing)
        )
    limit = getattr(args, "swap_limit_mib", SWAP_LIMIT_MIB)
    before = host_snapshot()
    if not swap_allows(before["swap_used_mib"], limit):
        raise SystemExit(
            f"owner swap gate not met: {before['swap_used_mib']:.0f} MiB > {limit:.0f} MiB"
        )
    if before["thermal"] != 0:
        raise SystemExit(f"thermal pressure {before['thermal']} != 0; do not measure")

    import mlx.core as mx
    mx.set_cache_limit(1 << 30)
    receipt = {
        "schema": "enginetailor.jev-sdpa-dispatch.v1",
        "kind": "measurement-probe / dispatch",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": _code_commit(),
        "row": {"id": ROW_ID, "text_tokens": TEXT_TOKENS, "chunk": CHUNK, "k": K_COUNT, "pad": PAD,
                "fa_layers": FA_LAYERS, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM},
        "environment": {
            "python": platform.python_version(),
            "macos": platform.mac_ver()[0],
            "machine": platform.machine(),
            "mlx": installed_version(SITE, "mlx"),
            "mlx_vlm": installed_version(SITE, "mlx_vlm"),
            "swap_limit_mib": limit,
            "swap_red_line_mib": SWAP_RED_LINE_MIB,
            "swap_gate_source": (
                "owner round 94 (issue #455): light model-free arm allowed below the 8 GiB red line"
                if limit > SWAP_LIMIT_MIB else
                "owner round 93 (issue #453): full probe requires swap used <= 3072 MiB"
            ),
            "real_arm": bool(getattr(args, "real", False)),
            "lane_scale": LANE_SCALE,
            "other_items_lane_ms": OTHER_ITEMS_LANE_MS,
            "c3_threshold_lane_ms": C3_THRESHOLD_LANE_MS,
            "required_sdpa_lane_ms": SDPA_REQUIRED_LANE_MS,
            "screen_lane_ms": SDPA_SCREEN_LANE_MS,
        },
        "windows": [{"arm": "preflight", **before}],
        "arms": {},
        "capture": None,
        "decision": None,
        "status": "running",
    }

    # Q0 / model-free arm: exact shapes on zeros, default vs force_fused.
    shapes = {
        "atlas_bd128_T1408": (16, 2, 1408, 1408, 128),
        "jev_c0_bd256": (HEADS, KV_HEADS, CHUNK, CHUNK, HEAD_DIM),
        "jev_c1_bd256": (HEADS, KV_HEADS, CHUNK, TEXT_TOKENS, HEAD_DIM),
        "stock_full_bd256": (HEADS, KV_HEADS, TEXT_TOKENS, TEXT_TOKENS, HEAD_DIM),
    }
    t0 = time.perf_counter()
    receipt["arms"]["zeros"] = _zeros_arm(mx, shapes)
    receipt["arms"]["zeros_seconds"] = time.perf_counter() - t0
    receipt["windows"].append({"arm": "zeros", **host_snapshot()})

    if args.real:
        units, identity = _capture_units(mx)
        receipt["capture"] = {
            "identity": {k: identity[k] for k in ("model", "revision", "compute") if k in identity},
            "units": [{k: u[k] for k in ("index", "fa_layer", "chunk", "q_len", "kv_len",
                                           "heads", "kv_heads", "head_dim", "dtype", "mask_kind")}
                      for u in units],
        }
        # The model is no longer needed; drop it before timing the captured tensors.
        gc.collect()
        mx.clear_cache()
        receipt["arms"]["real"] = _real_arm(mx, units)
        del units
        gc.collect()
        mx.clear_cache()
        receipt["windows"].append({"arm": "real", **host_snapshot()})

    # Aggregate: prefer real captured tensors, else the exact-shape zeros arm.
    if args.real and receipt["arms"].get("real"):
        rows = receipt["arms"]["real"]
        total_default = sum(r["default_ms"] for r in rows)
        total_fused = sum(r["fused_ms"] for r in rows)
        per_chunk = {}
        for chunk in (0, 1):
            part = [r for r in rows if r["chunk"] == chunk]
            per_chunk[f"c{chunk}"] = {
                "n": len(part),
                "default_ms": median([r["default_ms"] for r in part]),
                "fused_ms": median([r["fused_ms"] for r in part]),
                "saving_ms": sum(r["saving_ms"] for r in part),
            }
        source = "real"
    else:
        z = receipt["arms"]["zeros"]
        c0, c1 = z["jev_c0_bd256"], z["jev_c1_bd256"]
        c0_def, c1_def = c0["default"]["median_ms"], c1["default"]["median_ms"]
        c0_fus, c1_fus = c0["fused"].get("median_ms"), c1["fused"].get("median_ms")
        if c0_fus is None or c1_fus is None:
            receipt["aggregate"] = {"source": "zeros", "error": "force_fused unavailable for a chunk shape"}
            receipt["decision"] = {"verdict": "ERROR",
                                   "reason": "force_fused raised for a chunk shape; see arms.zeros errors"}
            receipt["status"] = "error"
            receipt["windows"].append({"arm": "postflight", **host_snapshot()})
            _write_receipt(Path(args.out), receipt)
            print(json.dumps({"status": "error", "arms": receipt["arms"]}, indent=2)[:4000])
            return 2
        total_default = FA_LAYERS * (c0_def + c1_def)
        total_fused = FA_LAYERS * (c0_fus + c1_fus)
        per_chunk = {
            "c0": {"n": FA_LAYERS, "default_ms": c0_def, "fused_ms": c0_fus,
                   "saving_ms": FA_LAYERS * (c0_def - c0_fus)},
            "c1": {"n": FA_LAYERS, "default_ms": c1_def, "fused_ms": c1_fus,
                   "saving_ms": FA_LAYERS * (c1_def - c1_fus)},
        }
        source = "zeros"

    saved_raw = total_default - total_fused
    receipt["aggregate"] = {
        "source": source,
        "default_total_ms": total_default,
        "fused_total_ms": total_fused,
        "saved_raw_ms": saved_raw,
        "per_chunk": per_chunk,
        "a2_median_x12_ms": A2_SDPA_MEDIAN_MS * FA_LAYERS * CHUNKS,
        "median_x12_note": (
            "round 92 used median(unit) x 12; the probe sums all 12 unit prices and reports the "
            "difference so the ledger can be corrected without re-litigating the median"
        ),
    }
    receipt["decision"] = decide(saved_raw)

    after = host_snapshot()
    receipt["windows"].append({"arm": "postflight", **after})
    voids = []
    # A window is VOID when swapouts grew or thermal pressure appeared, matching
    # round 92's §6.1 ledger rule.  Compare consecutive arms.
    previous = None
    for window in receipt["windows"]:
        if previous is not None:
            if (window.get("swapouts") is not None and previous.get("swapouts") is not None
                    and window["swapouts"] > previous["swapouts"]):
                voids.append(window.get("arm"))
            if window.get("thermal", 0) > 0:
                voids.append(window.get("arm"))
        previous = window
    receipt["void_arms"] = sorted({v for v in voids if v})
    if receipt["void_arms"]:
        receipt["decision"]["verdict"] = "VOID"
        receipt["decision"]["reason"] = (
            "swapouts grew or thermal pressure appeared in: " + ", ".join(receipt["void_arms"])
        )
    receipt["status"] = "ok"
    _write_receipt(Path(args.out), receipt)

    print(json.dumps({k: receipt[k] for k in ("status", "aggregate", "decision", "void_arms")},
                     indent=2, ensure_ascii=False))
    print(f"receipt: {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="store_true", help="execute the device probe")
    parser.add_argument("--execute", action="store_true", help="second confirmation required with --run")
    parser.add_argument("--real", action="store_true",
                        help="also capture real q/k/v and time every FA unit (requires model load)")
    parser.add_argument("--out", type=Path, help="receipt path (required with --run)")
    parser.add_argument("--allow-dirty", action="store_true", help="skip the clean-checkout check")
    parser.add_argument(
        "--swap-limit-mib", type=float, default=SWAP_LIMIT_MIB,
        help=("per-run swap gate in MiB (default: the round-93 owner gate, 3072). "
              "Round 94 allows a light model-free run up to the 8192 MiB red line; "
              "--real still requires the 3072 MiB gate."),
    )
    args = parser.parse_args(argv)
    if args.swap_limit_mib > SWAP_RED_LINE_MIB:
        raise SystemExit(
            f"--swap-limit-mib {args.swap_limit_mib:.0f} exceeds the owner red line "
            f"{SWAP_RED_LINE_MIB:.0f} MiB"
        )
    if args.real and args.swap_limit_mib > SWAP_LIMIT_MIB:
        raise SystemExit(
            f"--real loads the 4.1 GB model and requires the {SWAP_LIMIT_MIB:.0f} MiB gate; "
            f"got --swap-limit-mib {args.swap_limit_mib:.0f}"
        )

    if not args.run:
        report = check_static(args.swap_limit_mib)
        if args.allow_dirty:
            report["checks"].pop("clean_checkout", None)
            report["warnings"] = [w for w in report["warnings"] if not w.startswith("clean_checkout")]
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1

    if args.out is None:
        raise SystemExit("--run requires --out RECEIPT.json")
    if not args.allow_dirty and sh(["git", "status", "--porcelain", "--untracked-files=normal"]).strip():
        raise SystemExit("--run requires a clean committed checkout (or --allow-dirty)")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

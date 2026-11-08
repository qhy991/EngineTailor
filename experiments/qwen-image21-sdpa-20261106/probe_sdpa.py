#!/usr/bin/env python3
"""Op-level A/A probe for #192 round 8: attention / SDPA kernel candidates.

Prices every *same-math* invocation variant of
``mx.fast.scaled_dot_product_attention`` on the real Qwen-Image 2.1 M4
attention shapes, then places the stock call against two size-matched
floors so falsifier F1b (``stock <= 1.10 x BF16 GEMM ceiling``) can be
decided without writing a kernel.

Baseline / rollback is exact: the ``stock`` arm calls
``mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5[, mask])``
with the identical arguments mflux's ``Qwen21Attention`` uses.  Every
other arm differs only in the lever under test.

Protocol (matches round 6 ``probe_tiles.py``):
  * fresh process, both Metal locks held outside (``run_probe.sh``);
  * one deterministic input set per shape, shared by all arms;
  * warm-up compiles every variant before any timing;
  * each variant is bracketed by stock-before / stock-after, so a
    thermal or clock drift cancels; the bracket's own spread is the
    harness noise floor;
  * A/A is ``mx.array_equal`` plus max abs diff against stock.

Evidence goes to ``runs/probe-run<N>.json`` (local, gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

# Real attention shapes.  Image token counts: 512x512 -> 64x64 latent /
# patch2 -> 32x32 = 1024; 1024x576 -> 128x72 / patch2 -> 64x36 = 2304.
# Text prefix = 55 tokens for the frozen ``composition-en`` prompt.
SHAPES = {
    "image-512": dict(B=1, H=32, Tq=1024, Tkv=1079, D=128, mask=None, reps=21),
    "image-1024x576": dict(B=1, H=32, Tq=2304, Tkv=2359, D=128, mask=None, reps=11),
    "text-55": dict(B=1, H=32, Tq=55, Tkv=55, D=128, mask="causal", reps=101),
}


# ---------------------------------------------------------------- inputs ----
def make_inputs(cfg: dict, seed: int) -> tuple:
    """One deterministic BF16 input set, built once and shared by all arms."""
    mx.random.seed(seed)
    q = mx.random.normal((cfg["B"], cfg["H"], cfg["Tq"], cfg["D"])).astype(mx.bfloat16)
    k = mx.random.normal((cfg["B"], cfg["H"], cfg["Tkv"], cfg["D"])).astype(mx.bfloat16)
    v = mx.random.normal((cfg["B"], cfg["H"], cfg["Tkv"], cfg["D"])).astype(mx.bfloat16)
    return q, k, v


def sdpa_call(q, k, v, scale, mask, force_fused=False):
    kwargs = {"scale": scale}
    if mask is not None:
        kwargs["mask"] = mask
    if force_fused:
        kwargs["force_fused"] = True
    return mx.fast.scaled_dot_product_attention(q, k, v, **kwargs)


# Arm identity, written into every receipt so the baseline and the installed
# rollback are auditable without re-reading this file (AGENTS: "State in the
# probe's receipt which function each arm calls and how the installed
# rollback reaches it").
ARM_DESCRIPTIONS = {
    "stock": ("mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, "
              "mask=cfg['mask']) — byte-for-byte the call in mflux "
              "Qwen21Attention.image_attention (the live path); this arm is "
              "also the rollback target"),
    "force-fused": "same call with force_fused=True",
    "contig-qkv": "same call after mx.contiguous(q), mx.contiguous(k), mx.contiguous(v) (control: inputs are already row-contiguous)",
    "tq-half": "two stock calls over half of the query rows each, concatenated on axis=2 (same K/V, same per-row reduction)",
    "tq-quarter": "four stock calls over quarter query rows each, concatenated on axis=2",
    "heads-8": "four stock calls over 8-head slices each, concatenated on axis=1 (same rows, four launches)",
    "kpad-1088": "K/V padded to the next multiple of bk=16 *inside* the timed call, padded columns masked with -inf (honest integrated price)",
    "kpad-prebuilt": "K/V padded once outside timing, padded columns masked with -inf (kernel-side upper bound on the aligned variant)",
}

# ------------------------------------------------------------- variants ----
def variant_fns(cfg: dict, inputs: tuple) -> dict:
    """name -> zero-arg fn returning the attention output.

    ``stock`` is the exact mflux call and is the rollback path.  All other
    variants preserve the same mathematical expression; ``heads-8`` and
    the query splits only regroup the same rows so each output row still
    reduces over the identical K/V tiles in the identical order.
    """
    q, k, v = inputs
    scale = cfg["D"] ** -0.5
    mask = cfg["mask"]
    Tq = cfg["Tq"]
    Tkv = cfg["Tkv"]
    fns = {
        "stock": lambda: sdpa_call(q, k, v, scale, mask),
        "force-fused": lambda: sdpa_call(q, k, v, scale, mask, force_fused=True),
        # Control: inputs are already row-contiguous on the live path
        # (fused prologue writes Q/K, concat writes K/V), so this must be
        # a no-op.  A non-zero delta here measures harness noise.
        "contig-qkv": lambda: sdpa_call(mx.contiguous(q), mx.contiguous(k),
                                         mx.contiguous(v), scale, mask),
    }
    if mask is None and Tq >= 64:
        # Unmasked image attention: splitting queries over the full K/V is
        # exactly the same per-row reduction, just a different threadgroup
        # assignment.  Tests whether grid/tiling (not math) is the lever.
        fns["tq-half"] = lambda: mx.concatenate(
            [sdpa_call(q[:, :, : Tq // 2], k, v, scale, mask),
             sdpa_call(q[:, :, Tq // 2:], k, v, scale, mask)], axis=2)
        fns["tq-quarter"] = lambda: mx.concatenate(
            [sdpa_call(q[:, :, i * Tq // 4: (i + 1) * Tq // 4], k, v, scale, mask)
             for i in range(4)], axis=2)
    if cfg["H"] >= 16:
        # Head groups: same rows, same K/V, 4 launches of H=8.  If the
        # incumbent already saturates the machine this only adds terms.
        def heads_8():
            return mx.concatenate(
                [sdpa_call(q[:, s:s + 8], k[:, s:s + 8], v[:, s:s + 8], scale, mask)
                 for s in range(0, cfg["H"], 8)], axis=1)
        fns["heads-8"] = heads_8
    if mask is None:
        # K/V length is 1079 (55 text + 1024 image) or 2359, neither a
        # multiple of the stock kernel's bk=16 => align_K=false, so the
        # last key tile is predicated.  Pad to the next multiple of 16 and
        # mask the padded columns with -inf: those terms contribute exp=0,
        # so the result is the same mathematical softmax (bit-exactness is
        # measured, not assumed).
        #   kpad-1088      : pads K/V *inside* the timed fn => the honest
        #                    integrated price (a producer would have to
        #                    write padded buffers to avoid this).
        #   kpad-prebuilt  : K/V padded once outside timing => the
        #                    kernel-side effect only, an UPPER bound on
        #                    any integrated candidate.
        padded = ((Tkv + 15) // 16) * 16
        pad = padded - Tkv
        mask_pad = mx.concatenate(
            [mx.zeros((cfg["B"], 1, Tq, Tkv), dtype=mx.bfloat16),
             mx.full((cfg["B"], 1, Tq, pad), float("-inf"), dtype=mx.bfloat16)],
            axis=-1)
        kp_pre = mx.concatenate([k, mx.zeros((cfg["B"], cfg["H"], pad, cfg["D"]),
                                              dtype=k.dtype)], axis=2)
        vp_pre = mx.concatenate([v, mx.zeros((cfg["B"], cfg["H"], pad, cfg["D"]),
                                              dtype=v.dtype)], axis=2)

        def kpad_inside():
            kp = mx.concatenate([k, mx.zeros((cfg["B"], cfg["H"], pad, cfg["D"]),
                                              dtype=k.dtype)], axis=2)
            vp = mx.concatenate([v, mx.zeros((cfg["B"], cfg["H"], pad, cfg["D"]),
                                              dtype=v.dtype)], axis=2)
            return mx.fast.scaled_dot_product_attention(
                q, kp, vp, scale=scale, mask=mask_pad)

        fns["kpad-1088"] = kpad_inside
        fns["kpad-prebuilt"] = lambda: mx.fast.scaled_dot_product_attention(
            q, kp_pre, vp_pre, scale=scale, mask=mask_pad)
    return fns


# --------------------------------------------------------------- timing ----
def time_fn(fn, reps: int, sync_each: bool = True) -> dict:
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "reps": reps,
        "median_ms": round(statistics.median(samples), 6),
        "min_ms": round(min(samples), 6),
        "max_ms": round(max(samples), 6),
        "mean_ms": round(statistics.mean(samples), 6),
        "samples_ms": [round(s, 6) for s in samples],
    }


def bracket(fn_stock, fn_variant, reps: int) -> dict:
    """stock-before / variant / stock-after; ref = mean of the two stocks."""
    before = time_fn(fn_stock, reps)
    mid = time_fn(fn_variant, reps)
    after = time_fn(fn_stock, reps)
    ref = (before["median_ms"] + after["median_ms"]) / 2.0
    drift_pct = (after["median_ms"] - before["median_ms"]) / ref * 100.0
    delta_pct = (mid["median_ms"] - ref) / ref * 100.0
    return {
        "stock_before_ms": before["median_ms"],
        "variant_ms": mid["median_ms"],
        "stock_after_ms": after["median_ms"],
        "stock_ref_ms": round(ref, 6),
        "stock_bracket_drift_pct": round(drift_pct, 6),
        "delta_pct": round(delta_pct, 6),
        "variant_stats": mid,
        "stock_before_stats": before,
        "stock_after_stats": after,
    }


# ----------------------------------------------------------------- A/A -----
def aa_check(a, b) -> dict:
    same = mx.array_equal(a, b)
    diff = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))
    mx.eval(same, diff)
    return {
        "bit_exact": bool(same.item()),
        "max_abs_diff": float(diff.item()),
    }


# ---------------------------------------------------------------- floors ---
READ_FLOOR_SOURCE = """
    uint tid = thread_position_in_grid.x;
    device const uint4* qp = reinterpret_cast<device const uint4*>(q);
    device const uint4* kp = reinterpret_cast<device const uint4*>(k);
    device const uint4* vp = reinterpret_cast<device const uint4*>(v);
    device const uint4* op = reinterpret_cast<device const uint4*>(o);
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    for (uint i = tid; i < QA4; i += NT) acc += qp[i];
    for (uint i = tid; i < KA4; i += NT) acc += kp[i];
    for (uint i = tid; i < VA4; i += NT) acc += vp[i];
    for (uint i = tid; i < OA4; i += NT) acc += op[i];
    out[0] = float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w);
"""


def _read_floor_kernel():
    global _READ_KERNEL
    if _READ_KERNEL is None:
        _READ_KERNEL = mx.fast.metal_kernel(
            name="sdpa_read_floor",
            input_names=["q", "k", "v", "o"],
            output_names=["out"],
            source=READ_FLOOR_SOURCE,
            ensure_row_contiguous=True,
            compile_options={"math_mode": "safe"},
        )
    return _READ_KERNEL


_READ_KERNEL = None


def read_floor(q, k, v, o, nt_list=(256, 1024, 4096), reps: int = 21) -> dict:
    """Same-layout read floor over the exact Q+K+ V+O element counts.

    Inputs are made contiguous first (outside the timed region) so the
    kernel reads the tight footprint.  ``uint4`` = 16 B = 8 BF16 values.
    The output is a single float, so this is a pure read (no large write).
    The true kernel must also write O, so this is an *optimistic* lower
    bound on achievable time; it is reported as a diagnostic, not as a
    pass/fail bar.
    """
    qc, kc, vc, oc = (mx.contiguous(x) for x in (q, k, v, o))
    mx.eval(qc, kc, vc, oc)
    kernel = _read_floor_kernel()
    rows = []
    for nt in nt_list:
        kwargs = dict(
            inputs=[qc, kc, vc, oc],
            template=[("QA4", qc.size // 8), ("KA4", kc.size // 8),
                      ("VA4", vc.size // 8), ("OA4", oc.size // 8),
                      ("NT", nt)],
            grid=(nt, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1,)], output_dtypes=[mx.float32],
        )
        fn = lambda kw=kwargs: kernel(**kw)[0]
        mx.eval(fn())  # compile
        stats = time_fn(fn, reps)
        total_bytes = (qc.nbytes + kc.nbytes + vc.nbytes + oc.nbytes)
        bw = total_bytes / (stats["median_ms"] / 1000.0) / 1e9
        rows.append({"nt": nt, "median_ms": stats["median_ms"],
                     "effective_gbs": round(bw, 3),
                     "total_bytes": total_bytes})
    best = max(rows, key=lambda r: r["effective_gbs"])
    return {"rows": rows, "best": best,
            "note": "pure-read optimistic floor; the real kernel also writes O"}


def gemm_ceiling(m: int, k: int, n: int, reps: int = 9) -> dict:
    """Attainable BF16 GEMM throughput (F1b denominator)."""
    mx.random.seed(1234)
    x = mx.random.normal((m, k)).astype(mx.bfloat16)
    w = mx.random.normal((n, k)).astype(mx.bfloat16)
    fn = lambda: x @ w.T
    mx.eval(fn())  # compile
    stats = time_fn(fn, reps)
    flops = 2.0 * m * k * n
    tflops = flops / (stats["median_ms"] / 1000.0) / 1e12
    return {"shape": [m, k, n], "median_ms": stats["median_ms"],
            "tflops": round(tflops, 6), "stats": stats}


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return "unknown"


def versions() -> dict:
    import importlib.metadata
    out = {"python": sys.version.split()[0], "mlx": mx.__version__}
    for pkg in ("mflux",):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = "unknown"
    return out


# ------------------------------------------------------------------ main ----
def run(args) -> dict:
    RUNS.mkdir(parents=True, exist_ok=True)
    dev = mx.device_info()
    arch = str(dev.get("architecture", ""))
    # is_nax_available(): macOS >= 26.2 and architecture_gen >= 17
    # (>= 18 when the architecture suffix is 'p').  Parse gNN from
    # strings like 'applegpu_g16g'; M4 = g16 => NAX unavailable.
    gen = None
    import re
    m = re.search(r"g(\d+)", arch)
    if m:
        gen = int(m.group(1))
    nax_threshold = 18 if arch.endswith("p") else 17
    nax_available = gen is not None and gen >= nax_threshold

    receipt: dict = {
        "schema_version": 1,
        "kind": "qwen-image21.sdpa-probe",
        "issue": "https://github.com/qhy991/EngineTailor/issues/192",
        "lever": "attention / SDPA kernel (same-math invocation variants)",
        "baseline": "stock mx.fast.scaled_dot_product_attention, exact mflux call",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "versions": versions(),
        "device": dev,
        "os": {"system": platform.system(), "release": platform.release(),
               "version": platform.mac_ver()[0]},
        "nax_analysis": {"architecture": arch, "architecture_gen": gen,
                         "threshold": nax_threshold,
                         "nax_available": nax_available,
                         "expected_stock_kernel": (
                             "steel_attention_nax bq64/bk32" if nax_available
                             else "steel_attention bq32/bk16 (non-NAX)")},
        "shapes": {},
        "floors": {},
        "baseline_receipt": {
            "baseline_arm": "stock",
            "installed_rollback": (
                "STOP / archive_only: this branch ships no source change, so "
                "mflux Qwen21Attention.image_attention remains on the stock "
                "call; the installed rollback path reaches exactly the "
                "baseline arm above"
            ),
            "arm_meaning": ARM_DESCRIPTIONS,
        },
    }

    names = args.shapes.split(",") if args.shapes else list(SHAPES)
    for name in names:
        cfg = dict(SHAPES[name])
        if args.steps_1024 and name == "image-1024x576":
            pass
        print(f"\n=== shape {name}: B{cfg['B']} H{cfg['H']} "
              f"Tq{cfg['Tq']} Tkv{cfg['Tkv']} D{cfg['D']} mask={cfg['mask']}",
              flush=True)
        inputs = make_inputs(cfg, seed=args.seed + list(SHAPES).index(name))
        q, k, v = inputs
        scale = cfg["D"] ** -0.5
        fns = variant_fns(cfg, inputs)

        # Warm-up: compile stock and every variant before any timing.
        for fn in fns.values():
            mx.eval(fn())

        # A/A against stock, once, from the shared input set.
        stock_out = fns["stock"]()
        mx.eval(stock_out)
        aa = {}
        for vname, fn in fns.items():
            if vname == "stock":
                aa[vname] = {"bit_exact": True, "max_abs_diff": 0.0}
            else:
                aa[vname] = aa_check(fn(), stock_out)

        # Bracketed timing per variant.  stock is bracketed against itself
        # as the harness noise floor (control).
        timing = {}
        for vname, fn in fns.items():
            b = bracket(fns["stock"], fn, cfg["reps"])
            timing[vname] = b
            marker = "" if b["delta_pct"] < 0 else "  <-- no gain"
            print(f"  {vname:14s} {b['variant_ms']:10.4f} ms  "
                  f"ref {b['stock_ref_ms']:10.4f}  "
                  f"delta {b['delta_pct']:+8.3f}%  "
                  f"exact={aa[vname]['bit_exact']}  "
                  f"drift {b['stock_bracket_drift_pct']:+.3f}%{marker}",
                  flush=True)

        receipt["shapes"][name] = {
            "config": cfg,
            "arms_measured": list(timing),
            "aa": aa,
            "timing": timing,
        }

    # Floors / ceilings (only on requested shapes; ceiling is shape-agnostic).
    if not args.skip_floors:
        print("\n=== BF16 GEMM ceilings (F1b denominator)", flush=True)
        ceilings = []
        for (m_, k_, n_) in ((4096, 4096, 4096), (1024, 4096, 4096),
                             (2304, 4096, 4096)):
            c = gemm_ceiling(m_, k_, n_)
            ceilings.append(c)
            print(f"  GEMM {m_}x{k_}x{n_}: {c['median_ms']:.4f} ms  "
                  f"{c['tflops']:.4f} TFLOP/s", flush=True)
        receipt["floors"]["bf16_gemm_ceilings"] = ceilings
        best_tflops = max(c["tflops"] for c in ceilings)
        receipt["floors"]["best_bf16_tflops"] = best_tflops

        if "image-512" in receipt["shapes"]:
            print("\n=== same-layout read floor (diagnostic)", flush=True)
            cfg = SHAPES["image-512"]
            inputs = make_inputs(cfg, seed=args.seed)
            q, k, v = inputs
            stock_out = sdpa_call(q, k, v, cfg["D"] ** -0.5, cfg["mask"])
            mx.eval(stock_out)
            rf = read_floor(q, k, v, stock_out)
            receipt["floors"]["read_floor_image512"] = rf
            print(f"  best {rf['best']['nt']} threads: "
                  f"{rf['best']['median_ms']:.4f} ms  "
                  f"{rf['best']['effective_gbs']:.1f} GB/s", flush=True)

        # F1b verdict per shape: stock effective TFLOP/s vs best GEMM ceiling.
        print("\n=== F1b: stock SDPA vs BF16 GEMM ceiling", flush=True)
        for name, data in receipt["shapes"].items():
            cfg = data["config"]
            stock_ms = data["timing"]["stock"]["stock_ref_ms"]
            flops = 4.0 * cfg["Tq"] * cfg["Tkv"] * cfg["D"] * cfg["H"]
            eff = flops / (stock_ms / 1000.0) / 1e12
            ratio = eff / best_tflops if best_tflops else None
            data["stock_effective_tflops"] = round(eff, 6)
            data["stock_vs_gemm_ceiling"] = (round(ratio, 6)
                                              if ratio is not None else None)
            data["f1b_triggered"] = bool(ratio is not None and ratio >= 0.909)
            print(f"  {name:18s} stock {stock_ms:9.4f} ms  "
                  f"eff {eff:6.3f} TFLOP/s  / ceiling {best_tflops:.3f} "
                  f"= {ratio:.3f}  F1b(>=0.909)={'TRIGGERED' if data['f1b_triggered'] else 'not triggered'}",
                  flush=True)

    receipt["status"] = "complete"
    receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt["rusage_self"] = {k: getattr(resource.getrusage(resource.RUSAGE_SELF), k)
                               for k in ("ru_utime", "ru_stime", "ru_maxrss",
                                         "ru_minflt", "ru_majflt", "ru_nswap")}
    out_path = RUNS / (args.output or "probe.json")
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nwrote {out_path}", flush=True)
    return receipt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="", help="file name under runs/")
    p.add_argument("--shapes", default="", help="comma list; default all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reps-scale", type=float, default=1.0)
    p.add_argument("--skip-floors", action="store_true")
    p.add_argument("--steps-1024", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.reps_scale != 1.0:
        for cfg in SHAPES.values():
            cfg["reps"] = max(5, int(cfg["reps"] * args.reps_scale))
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

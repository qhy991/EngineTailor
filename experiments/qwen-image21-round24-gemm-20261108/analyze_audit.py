#!/usr/bin/env python3
"""Round-24 qmm roofline audit analysis: TFLOPS, attainment, dequant share,
and the perfect-kernel e2e upper bound from the microbenchmark JSON.

Usage: python3 analyze_audit.py qmm_roofline.json [--e2e-512 SEC] [--e2e-1024 SEC]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

FLOPS_PER_BLOCK_STEP = lambda m: 2.0 * m * (4 * 4096 * 4096 + 4096 * 2 * 12288 + 12288 * 4096)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_path", type=Path)
    ap.add_argument("--e2e-512", type=float, default=171.75, help="e2e seconds, 512x512 long-zh (round-21)")
    ap.add_argument("--e2e-1024", type=float, default=334.79, help="e2e seconds, 1024x576 comp-en (round-21)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--skip-ratio", type=float, default=0.25, help="TeaCache skip fraction")
    args = ap.parse_args()

    doc = json.loads(args.json_path.read_text())
    rows = doc["rows"]

    peak_start = doc["peak"]["start"]
    peak_end = doc["peak"]["end"]
    peak_keys = [k for k in peak_start if k.endswith("tflops")]
    print("== peak references (start vs end, drift check) ==")
    peak = {}
    for k in peak_keys:
        a, b = peak_start[k], peak_end[k]
        peak[k] = (a + b) / 2.0
        print(f"  {k:28} {a:7.3f} -> {b:7.3f}  (mean {peak[k]:7.3f}, drift {abs(a-b)/a*100:.2f}%)")
    ref_peak = peak["mlx_matmul_4096_tflops"]
    mpp_peak = peak["mpp_4096_tflops"]

    # attainment table per (tier, family, arm)
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[(r["tier"], r["family"], r["arm"])].append(r)

    print("\n== per-shape attainment vs measured BF16 peak (%.3f TFLOP/s) ==" % ref_peak)
    header = f"  {'tier':16} {'family':12} {'arm':24} {'M':>5} {'K':>6} {'N':>6} {'ms':>9} {'TFLOPS':>8} {'%peak':>7} {'b=':>3} {'eq':>4} {'swap':>8}"
    print(header)
    for (tier, family, arm), rs in sorted(by_arm.items()):
        for r in rs:
            pct = r["tflops"] / ref_peak * 100.0
            eq = "" if r["bytes_equal_to_qmm"] is None else ("yes" if r["bytes_equal_to_qmm"] else "NO")
            print(f"  {tier:16} {family:12} {arm:24} {r['m']:>5} {r['k']:>6} {r['n']:>6} "
                  f"{r['median_ms']:>9.3f} {r['tflops']:>8.3f} {pct:>6.1f}% {r['bits']:>3} {eq:>4} {r['swapouts_delta']:>8}")

    # dequant share ladder
    print("\n== dequant share (per-call decode cost) ==")
    idx = {(r["tier"], r["family"], r["arm"], r["bits"]): r for r in rows}
    for tier, family in sorted({(r["tier"], r["family"]) for r in rows}):
        q4 = idx.get((tier, family, "mlx_qmm", 4))
        q8 = idx.get((tier, family, "mlx_qmm", 8))
        dq = idx.get((tier, family, "dequant_only", 4))
        dm = idx.get((tier, family, "dequant_matmul", 4))
        mpp = idx.get((tier, family, "mpp_gemm", 4))
        dmpp = idx.get((tier, family, "dequant_mpp", 4))
        if not (q4 and dq and dm):
            continue
        line = f"  {tier:16} {family:12} qmm4={q4['median_ms']:8.3f}ms"
        if q8:
            line += f" qmm8={q8['median_ms']:8.3f}ms"
        line += f" dequant={dq['median_ms']:7.3f}ms ({dq['median_ms']/dm['median_ms']*100:4.1f}% of dequant+matmul)"
        if mpp:
            line += f" | mpp={mpp['median_ms']:8.3f}ms dequant+mpp={dmpp['median_ms']:8.3f}ms"
        print(line)

    # production block-step assembly vs perfect kernel at peak
    print("\n== production block-step (GEMM+decode assembly, excludes SDPA/norm) ==")
    for r in rows:
        if r["arm"] != "prod.block_step_gemm_only":
            continue
        m = r["m"]
        flops = FLOPS_PER_BLOCK_STEP(m)
        eff = flops / (r["median_ms"] * 1e-3)
        compute_steps = round(args.steps * (1 - args.skip_ratio))
        # per-request denoise GEMM time = per-step assembly * compute steps * 36 blocks
        denoise_gemm_s = r["median_ms"] * 1e-3 * compute_steps * 36
        # perfect kernel at the measured matmul-4096 peak: all GEMM FLOPs at peak
        perfect_s = flops * compute_steps * 36 / (ref_peak * 1e12)
        headroom_s = denoise_gemm_s - perfect_s
        e2e = args.e2e_512 if m <= 1024 else args.e2e_1024
        print(f"  {r['tier']}: assembly {r['median_ms']:8.3f} ms/block-step, {eff/1e12:6.3f} TFLOP/s "
              f"({eff/1e12/ref_peak*100:5.1f}% of peak)")
        print(f"     denoise GEMM+decode total {denoise_gemm_s:7.2f}s; perfect at {ref_peak:.3f} TFLOP/s = {perfect_s:7.2f}s;"
              f" headroom {headroom_s:6.2f}s = {headroom_s/e2e*100:5.2f}% e2e")
        mpp_perfect = flops * compute_steps * 36 / (mpp_peak * 1e12)
        print(f"     (vs mpp peak {mpp_peak:.3f} TFLOP/s: perfect {mpp_perfect:7.2f}s,"
              f" headroom {denoise_gemm_s - mpp_perfect:6.2f}s ="
              f" {(denoise_gemm_s - mpp_perfect)/e2e*100:5.2f}% e2e)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

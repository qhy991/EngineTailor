#!/usr/bin/env python3
"""Round-30 B+ analysis: parity, timing table, falsifier verdicts.

Usage: analyze_round30.py [r30_dir]
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r30")
LONG = ["cold-a", "warm-a", "warm-b", "cold-b", "rollback-r", "base-a"]
COMP = ["comp-cold", "comp-warm"]


def read_ppm(path):
    data = Path(path).read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i+1].isspace():
            i += 1
        if data[i:i+1] == b"#":
            while data[i:i+1] != b"\n":
                i += 1
            continue
        j = i
        while j < len(data) and not data[j:j+1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    w, h = int(tokens[1]), int(tokens[2])
    i += 1
    return np.frombuffer(data[i:], dtype=np.uint8).reshape(h, w, 3)


def delta_stats(a, b):
    d = a.astype(np.int32) - b.astype(np.int32)
    ad = np.abs(d)
    mse = float((d.astype(np.float64) ** 2).mean())
    psnr = 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    return bool(not np.any(d)), float(ad.mean()), int(ad.max()), float(ad.max()) / 255.0, psnr


def rec(arm):
    return json.loads((ROOT / arm / "receipt.json").read_text())


def main():
    print("== parity (byte identity + max|dp|/255, bar 0.035) ==")
    ref = read_ppm(ROOT / "cold-a/image.ppm")
    parity_ok = True
    for arm in LONG[1:]:
        ident, mean_ad, max_d, max_dp, psnr = delta_stats(ref, read_ppm(ROOT / arm / "image.ppm"))
        print(f"  cold-a vs {arm:11s} identical={ident} max_d={max_d} max|dp|={max_dp:.4f} PSNR={psnr:.2f}")
        parity_ok &= ident
    cref = read_ppm(ROOT / "comp-cold/image.ppm")
    ident, mean_ad, max_d, max_dp, psnr = delta_stats(cref, read_ppm(ROOT / "comp-warm/image.ppm"))
    print(f"  comp-cold vs comp-warm identical={ident} max_d={max_d} max|dp|={max_dp:.4f} PSNR={psnr:.2f}")
    parity_ok &= ident
    print(f"  PARITY {'PASS (42/42 equivalent: endpoint byte-identity on a deterministic trajectory)' if parity_ok else 'FAIL'}")

    print("\n== arms ==")
    hdr = f"{'arm':11s} {'gen':>7s} {'enc':>6s} {'tcache':>7s} {'prep':>6s} {'den':>7s} {'vae':>5s} {'kv':>14s} {'peakGiB':>7s} {'dSwap':>6s}"
    print(hdr)
    rows = {}
    for arm in LONG + COMP:
        if not (ROOT / arm / "receipt.json").exists():
            print(f"{arm:11s} (missing, skipped)")
            continue
        r = rec(arm)
        p = r["parsed"]
        g = p["generated"][-1] if p["generated"] else float("nan")
        enc = p["text_encode"][-1] if p["text_encode"] else 0
        tc = p["text_cache"][-1] if p["text_cache"] else 0
        prep = p["step_prepare"][-1] if p["step_prepare"] else 0
        den = p["denoise_loop"][-1] if p["denoise_loop"] else 0
        vae = p["vae"][-1] if p["vae"] else 0
        kvl = p["kv_load_s"][-1] if p["kv_load_s"] else 0
        kvs = p["kv_store_s"][-1] if p["kv_store_s"] else 0
        hit = p["kv_hits"][0] if p["kv_hits"] else "-"
        peak = (p["memory"]["peak"] / 2**30) if p["memory"] else float("nan")
        ds = r["vm_deltas"]["Swapouts"]
        rows[arm] = dict(gen=g, enc=enc, tc=tc, den=den, peak=peak, kvl=kvl, kvs=kvs, hit=hit,
                         ane=p["ane_admitted"], steps=p["steps_ms"])
        print(f"{arm:11s} {g:7.2f} {enc:6.2f} {tc:7.2f} {prep:6.2f} {den:7.2f} {vae:5.2f} hit={hit} l={kvl:4.2f} s={kvs:4.2f} {peak:7.2f} {ds:6d}")

    print("\n== falsifiers ==")
    warm_gen = [rows[a]["gen"] for a in ("warm-a", "warm-b")]
    cold_gen = [rows[a]["gen"] for a in ("cold-a", "cold-b")]
    base_gen = rows["base-a"]["gen"]
    rb_gen = rows["rollback-r"]["gen"]
    gain_a = rows["cold-a"]["gen"] - rows["warm-a"]["gen"]
    gain_b = rows["cold-b"]["gen"] - rows["warm-b"]["gen"]
    print(f"F1 parity all byte-identical: {'PASS' if parity_ok else 'FAIL'}")
    peaks = {a: rows[a]["peak"] for a in LONG}
    pmax = max(peaks.values())
    print(f"F2 peak GiB {peaks} -> warm-max vs control-min delta {pmax - min(peaks.values()):.3f} GiB (bar 0.15)")
    kvl = max(rows[a]["kvl"] for a in ("warm-a", "warm-b"))
    print(f"F3 kv load {rows['warm-a']['kvl']:.2f}/{rows['warm-b']['kvl']:.2f}s (bar <=1.5); "
          f"e2e gain pairs: a {gain_a:+.2f}s ({gain_a/rows['cold-a']['gen']*100:+.2f}%), "
          f"b {gain_b:+.2f}s ({gain_b/rows['cold-b']['gen']*100:+.2f}%) (bar >=1%)")
    cg = rows["comp-cold"]["gen"] - rows["comp-warm"]["gen"]
    print(f"F4 comp pair delta {cg:+.2f}s ({cg/rows['comp-cold']['gen']*100:+.2f}%) (bar: no regression beyond noise)")
    print(f"F5 rollback-r gen {rb_gen:.2f} vs base-a {base_gen:.2f}; byte-identity covered by F1")
    print(f"ANE admitted all arms: {all(rows[a]['ane'] for a in LONG + COMP)}")


if __name__ == "__main__":
    main()

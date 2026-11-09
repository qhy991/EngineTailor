#!/usr/bin/env python3
"""Round-31 analysis: per-request paired A/B on the resident demo sequence.

Usage: analyze_round31.py [r31_dir]  (default /tmp/r31)

Prints: per-request phase table per arm, paired hit-request savings,
first-render store cost, sequence totals, peaks, vm deltas, step-wall drift,
and the PPM md5 parity table (incl. the round-30 fresh-form anchors).
"""
import hashlib, json, sys
from pathlib import Path

R30_ANCHORS = {
    "r1-long-s44": ("e3dd4e2b01185b21979bd37f56807cf6", "round-30 fresh-form long seed44"),
    "r4-comp-s42": ("a57d67bfeabcb0292401518f01b28179", "round-30 fresh-form comp seed42"),
}
HIT_REQUESTS = ["r2-long-s45", "r3-long-s46", "r5-comp-s43"]
MISS_REQUESTS = ["r1-long-s44", "r4-comp-s42"]
ARMS = ["A1", "B1", "B2", "A2"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r31")
    recs = {}
    for arm in ARMS:
        recs[arm] = json.loads((root / arm / "receipt.json").read_text())
    names = [n for n in recs["A1"]["request_order"]]

    print("== per-request generated_s (engine window) ==")
    hdr = f"{'request':<14}" + "".join(f"{a:>10}" for a in ARMS)
    print(hdr)
    for n in names:
        row = f"{n:<14}"
        for a in ARMS:
            row += f"{recs[a]['requests'][n]['generated_s']:>10.2f}"
        print(row)
    print()

    print("== phase breakdown (s) ==")
    phases = ["text_encode", "kv_load_s", "kv_store_s", "text_cache",
              "step_prepare", "denoise_loop", "vae"]
    for a in ARMS:
        print(f"-- {a} (kv={recs[a]['kv_switch']}) load={recs[a]['requests']['@load']['s']:.2f}s "
              f"seq={recs[a]['requests']['@sequence']['s']:.2f}s")
        for n in names:
            r = recs[a]["requests"][n]
            cells = " ".join(f"{p}={r.get(p, 0.0):.2f}" for p in phases)
            print(f"   {n:<14} gen={r['generated_s']:.2f} {cells} "
                  f"drift={r.get('step_drift_ratio', float('nan')):.3f}")
        print()

    print("== paired savings (KV on vs off, resident form) ==")
    for n in names:
        a_gen = [recs[a]["requests"][n]["generated_s"] for a in ("A1", "A2")]
        b_gen = [recs[a]["requests"][n]["generated_s"] for a in ("B1", "B2")]
        a_m, b_m = sum(a_gen) / 2, sum(b_gen) / 2
        d = b_m - a_m
        kind = "HIT " if n in HIT_REQUESTS else "miss"
        print(f"   {n:<14} [{kind}] A={a_m:.2f} B={b_m:.2f} -> {-d:+.2f}s ({-d / b_m * 100:+.2f}%)")
    a_seq = [recs[a]["requests"]["@sequence"]["s"] for a in ("A1", "A2")]
    b_seq = [recs[a]["requests"]["@sequence"]["s"] for a in ("B1", "B2")]
    a_m, b_m = sum(a_seq) / 2, sum(b_seq) / 2
    print(f"   sequence       A={a_m:.2f} B={b_m:.2f} -> {b_m - a_m:+.2f}s "
          f"({(b_m - a_m) / b_m * 100:+.2f}%)")
    print()

    print("== peaks / vm deltas / churn ==")
    for a in ARMS:
        r = recs[a]
        gib = r["peak_bytes_max"] / 2**30 if r["peak_bytes_max"] else float("nan")
        d = r["vm_deltas"]
        print(f"   {a}: peak={gib:.2f} GiB swapouts_d={d['Swapouts']} "
              f"pageouts_d={d['Pageouts']} swapins_d={d['Swapins']} churn={r['churn_flagged']}")
    print()

    print("== PPM parity (md5) ==")
    for n in names:
        hashes = {a: md5(root / a / f"{n}.ppm") for a in ARMS}
        same = len(set(hashes.values())) == 1
        anchor = R30_ANCHORS.get(n)
        note = ""
        if anchor:
            note = f" anchor={'MATCH' if hashes['A1'] == anchor[0] else 'MISMATCH'} ({anchor[1]})"
        print(f"   {n:<14} {'IDENTICAL' if same else 'DIFFERENT'} "
              f"{hashes['A1'][:12]}{note}")
    print()


if __name__ == "__main__":
    main()

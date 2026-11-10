#!/usr/bin/env python3
"""Round-32 analysis: returning-user (all-HIT) session, paired A/B.

Usage: analyze_round32.py [r32_dir]  (default /tmp/r32)

Prints: per-request phase table per arm, paired per-request savings,
sequence totals, session peaks with the F2 double gate, KV read table,
vm deltas, step-wall drift, and the PPM md5 parity table (cross-arm
16/16 + round-30 anchors + round-31 ledger md5).
"""
import hashlib, json, sys
from pathlib import Path

ANCHORS = {
    "r1-long-s44": ("e3dd4e2b01185b21979bd37f56807cf6", "round-30 fresh-form long seed44"),
    "r2-long-s45": ("4defcdb9bfea7dc051c7449848d8de5e", "round-31 resident long seed45"),
    "r3-comp-s42": ("a57d67bfeabcb0292401518f01b28179", "round-30 fresh-form comp seed42"),
    "r4-comp-s43": ("2a523cceb6384d8b22f9829ec77dae2f", "round-31 resident comp seed43"),
}
LONG_REQUESTS = ["r1-long-s44", "r2-long-s45"]
ARMS = ["A1", "B1", "B2", "A2"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r32")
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
            enc_hit = r.get("encode_cache_hit")
            print(f"   {n:<14} gen={r['generated_s']:.2f} kv_hit={r.get('kv_hit')} "
                  f"enc_hit={enc_hit} {cells} drift={r.get('step_drift_ratio', float('nan')):.3f}")
        print()

    print("== paired savings (KV on vs off, returning-user form) ==")
    pair_rows = []
    for n in names:
        a_gen = [recs[a]["requests"][n]["generated_s"] for a in ("A1", "A2")]
        b_gen = [recs[a]["requests"][n]["generated_s"] for a in ("B1", "B2")]
        a_m, b_m = sum(a_gen) / 2, sum(b_gen) / 2
        d = b_m - a_m
        pair_rows.append((n, a_gen, b_gen, a_m, b_m, d))
        tier = "long" if n in LONG_REQUESTS else "comp"
        print(f"   {n:<14} [{tier} HIT] A={a_m:.2f} B={b_m:.2f} -> {-d:+.2f}s ({-d / b_m * 100:+.2f}%)"
              f"   pairs {b_gen[0]-a_gen[0]:+.2f}/{b_gen[1]-a_gen[1]:+.2f}")
    a_seq = [recs[a]["requests"]["@sequence"]["s"] for a in ("A1", "A2")]
    b_seq = [recs[a]["requests"]["@sequence"]["s"] for a in ("B1", "B2")]
    a_m, b_m = sum(a_seq) / 2, sum(b_seq) / 2
    print(f"   sequence       A={a_m:.2f} B={b_m:.2f} -> {b_m - a_m:+.2f}s "
          f"({(b_m - a_m) / b_m * 100:+.2f}%)  pairs {b_seq[0]-a_seq[0]:+.2f}/{b_seq[1]-a_seq[1]:+.2f}")
    print()

    print("== F3 value gate (long hits) ==")
    for n, a_gen, b_gen, am, bm, d in pair_rows:
        if n in LONG_REQUESTS:
            print(f"   {n}: paired {-d / bm * 100:+.2f}% (gate >= 1%)")
    kv_reads = [(a, n, recs[a]["requests"][n].get("kv_load_s"))
                for a in ("A1", "A2") for n in names]
    for a, n, v in kv_reads:
        print(f"   KV read {a} {n}: {v:.3f}s (gate <= 1.5s)")
    print()

    print("== peaks / F2 double gate / vm deltas / churn ==")
    peaks = {}
    for a in ARMS:
        r = recs[a]
        gib = r["peak_bytes_max"] / 2**30 if r["peak_bytes_max"] else float("nan")
        peaks[a] = gib
        d = r["vm_deltas"]
        print(f"   {a}: peak={gib:.2f} GiB swapouts_d={d['Swapouts']} "
              f"pageouts_d={d['Pageouts']} swapins_d={d['Swapins']} churn={r['churn_flagged']}")
    a_pk = (peaks["A1"] + peaks["A2"]) / 2
    b_pk = (peaks["B1"] + peaks["B2"]) / 2
    print(f"   F2a regression guard: A {a_pk:.2f} <= B {b_pk:.2f} + 0.15 -> "
          f"{'PASS' if a_pk <= b_pk + 0.15 else 'FAIL'}")
    print(f"   F2b manifestation gate: B-A {b_pk - a_pk:.2f} GiB >= 0.30 -> "
          f"{'PASS' if b_pk - a_pk >= 0.30 else 'STOP'} (expected ~0.54)")
    print("   per-request peaks (GiB):")
    for n in names:
        row = f"   {n:<14}"
        for a in ARMS:
            pk = recs[a]["requests"][n].get("memory", {}).get("peak", 0) / 2**30
            row += f"{pk:>10.2f}"
        print(row)
    print()

    print("== PPM parity (md5) ==")
    all_same = True
    for n in names:
        hashes = {a: md5(root / a / f"{n}.ppm") for a in ARMS}
        same = len(set(hashes.values())) == 1
        all_same &= same
        anchor = ANCHORS.get(n)
        note = ""
        if anchor:
            note = f" anchor={'MATCH' if hashes['A1'] == anchor[0] else 'MISMATCH'} ({anchor[1]})"
            if hashes["A1"] != anchor[0]:
                all_same = False
        print(f"   {n:<14} {'IDENTICAL' if same else 'DIFFERENT'} "
              f"{hashes['A1'][:12]}{note}")
    print(f"   overall: {'16/16 + anchors PASS' if all_same else 'PARITY FAIL'}")
    print()


if __name__ == "__main__":
    main()

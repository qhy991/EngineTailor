#!/usr/bin/env python3
"""Round-35 analysis: 1024x1024-tier coverage of the text-K/V cache KEEP.

Usage: analyze_round35.py [r35_dir]  (default /tmp/r35)

Prints: per-request phase table per arm, paired per-request savings,
sequence totals, session peaks with the F2 gates, KV read table, vm
deltas, step-wall drift, and the PPM parity table (cross-arm 8/8 md5 +
W comp vs the round-18 L1 1024^2 sha256-prefix anchor).
"""
import hashlib, json, sys
from pathlib import Path

R18_COMP_ANCHOR_SHA256_PREFIX = "5b86812c46ab"  # round-18 L1 1024^2 comp-en s42
# Era note (round-35 finding): the round-18 anchor is pre-#57 (GPU-only).
# The shipped default since d86a79a3 runs the ANE MLP split, which is NOT
# bit-exact vs GPU (owner-override quality waiver on dense text). A post-#57
# render is therefore EXPECTED to mismatch the round-18 anchor; the check is
# reported as cross-era evidence, never as a parity gate. The hard gate is
# cross-arm byte identity plus arm-vs-W identity (hit == recompute).
LONG_REQUESTS = ["r1-long-s44"]
ARMS = ["A1", "B1", "B2", "A2"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r35")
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
              f"seq={recs[a]['requests']['@sequence']['s']:.2f}s ane_gate={recs[a].get('ane_gate')}")
        for n in names:
            r = recs[a]["requests"][n]
            cells = " ".join(f"{p}={r.get(p, 0.0):.2f}" for p in phases)
            enc_hit = r.get("encode_cache_hit")
            print(f"   {n:<14} gen={r['generated_s']:.2f} kv_hit={r.get('kv_hit')} "
                  f"enc_hit={enc_hit} {cells} drift={r.get('step_drift_ratio', float('nan')):.3f}")
        print()

    print("== paired savings (KV on vs off, returning-user form @1024^2) ==")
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
            print(f"   {n}: paired {-d / bm * 100:+.2f}% (gate >= 1%; absolute {-d:+.2f}s)")
    kv_reads = [(a, n, recs[a]["requests"][n].get("kv_load_s"))
                for a in ("A1", "A2") for n in names]
    for a, n, v in kv_reads:
        print(f"   KV read {a} {n}: {v:.3f}s (gate <= 1.5s)")
    print()

    print("== peaks / F2 gates / vm deltas / churn ==")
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
    print(f"   F2b manifestation: B-A {b_pk - a_pk:+.2f} GiB (>= 0.15 -> session peak benefit "
          f"manifests at this tier; < 0.15 -> peak set by denoise phase, ledger only)")
    print("   per-request peaks (GiB):")
    for n in names:
        row = f"   {n:<14}"
        for a in ARMS:
            pk = recs[a]["requests"][n].get("memory", {}).get("peak", 0) / 2**30
            row += f"{pk:>10.2f}"
        print(row)
    print()

    print("== PPM parity ==")
    print("   KV-variable parity = byte identity across ANE-admitted arms (W miss+store,")
    print("   A1/A2 KV-hit, B1/B2 KV-off recompute). A2 round-1 was VOIDED (memory gate")
    print("   flipped it to ANE-disabled + contamination), so it is excluded from the")
    print("   parity set; its GPU-only renders are the cross-era evidence instead.")
    w_hashes = {}
    for n in names:
        w = root / "W" / f"{n}.ppm"
        w_hashes[n] = md5(w) if w.exists() else None
    all_same = True
    for n in names:
        admitted = ["A1", "B1", "B2"]
        if (root / "A2" / "receipt.json").exists():
            import re as _re
            r2log = (root / "A2" / "run.log").read_text()
            if _re.search(r"ANE MLP split admitted", r2log) and not _re.search(r"ANE MLP split disabled", r2log):
                admitted.append("A2")
        hashes = {a: md5(root / a / f"{n}.ppm") for a in admitted}
        same = len(set(hashes.values())) == 1
        vs_w = w_hashes[n] is not None and all(h == w_hashes[n] for h in hashes.values())
        all_same &= same and vs_w
        note = f" vs_W={'MATCH' if vs_w else 'MISMATCH'}"
        if n == "r2-comp-s42":
            s = sha256(root / "A1" / f"{n}.ppm")
            note += f" ane_line_sha256={s[:12]}…"
            if (root / "A2" / "r2-comp-s42.voided.ppm").exists():
                sg = sha256(root / "A2" / "r2-comp-s42.voided.ppm")
                note += f" gpu_line(A2void)={'MATCHES round-18 anchor 5b86812c46ab' if sg.startswith(R18_COMP_ANCHOR_SHA256_PREFIX) else 'mismatch vs round-18'}"
        print(f"   {n:<14} [{','.join(admitted)}] {'IDENTICAL' if same else 'DIFFERENT'} "
              f"{hashes['A1'][:12]}{note}")
    print(f"   overall: {'KV-variable parity PASS (max|dp|=0)' if all_same else 'PARITY FAIL'}")
    print()


if __name__ == "__main__":
    main()

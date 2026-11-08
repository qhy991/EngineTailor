#!/usr/bin/env python3
"""#222 round 19: tables from /tmp/r19 receipts.

Prints per-arm metrics, the tier B→A pairings, the long@512² ABBA pair, the
A/A and cross-arm PPM equality checks, and the swap/pageout ledger.
"""
import json, re, sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r19")


def load():
    arms = {}
    for d in sorted(OUT.iterdir()):
        r = d / "receipt.json"
        if d.is_dir() and r.exists():
            rec = json.loads(r.read_text())
            arms[d.name] = rec
    return arms


def gb(n):
    return f"{n / (1 << 30):.3f}"


def row(name, rec):
    log = rec.get("log", {})
    enc = log.get("text_encode", {}).get("s")
    gen = log.get("generated_s")
    peak = log.get("peak_bytes")
    rss = rec.get("max_rss_bytes_polled")
    sha = (rec.get("ppm_sha256") or "")[:16]
    pf = log.get("prefetch_enabled")
    return (f"{name:34s} env={rec.get('env_mode', '?'):7s} pf={pf if pf is not None else '-'} "
            f"encode={enc if enc is not None else float('nan'):7.3f} gen={gen if gen is not None else float('nan'):8.2f} "
            f"peak={gb(peak) if peak else '-':>6s} rss={gb(rss) if rss else '-':>6s} "
            f"swap+{rec.get('swapouts_delta', -1):>6d} page+{rec.get('pageouts_delta', -1):>7d} {sha}")


def pair(arms, b, a):
    rb, ra = arms.get(b), arms.get(a)
    if not rb or not ra:
        return f"pair {b} vs {a}: MISSING"
    eb = rb["log"].get("text_encode", {}).get("s")
    ea = ra["log"].get("text_encode", {}).get("s")
    gb_ = rb["log"].get("generated_s")
    ga_ = ra["log"].get("generated_s")
    same = rb.get("ppm_sha256") == ra.get("ppm_sha256")
    out = [f"pair {b} -> {a}: encode {eb:.3f} -> {ea:.3f} ({ea - eb:+.3f} s), "
           f"gen {gb_:.2f} -> {ga_:.2f} ({ga_ - gb_:+.2f} s), "
           f"PPM {'SAME' if same else '*** DIFF ***'}, "
           f"swapouts Δ B{rb['swapouts_delta']:+d}/A{ra['swapouts_delta']:+d}, "
           f"pageouts Δ B{rb['pageouts_delta']:+d}/A{ra['pageouts_delta']:+d}"]
    return "\n".join(out)


def main():
    arms = load()
    tainted = [n for n in arms if "-tainted" in n]
    clean = {n: r for n, r in arms.items() if "-tainted" not in n}
    print("== arms ==")
    for n, r in clean.items():
        print(row(n, r), "" if r["status"] == "complete" else f"  [{r['status']}]")
    if tainted:
        print("\n== quarantined ==")
        for n in tainted:
            print(row(n, arms[n]))
    print("\n== A/A (same arm repeated) ==")
    a1, a2 = clean.get("tier-comp-512x512-B-aa1"), clean.get("tier-comp-512x512-B-aa2")
    if a1 and a2:
        same = a1.get("ppm_sha256") == a2.get("ppm_sha256")
        print(f"aa1 vs aa2: {'SAME' if same else '*** DIFF ***'} "
              f"{(a1.get('ppm_sha256') or '')[:16]} {(a2.get('ppm_sha256') or '')[:16]}")
    print("\n== tier pairs (B forced off -> A default path) ==")
    for t in ["512x512", "1024x576", "1328x1328"]:
        print(pair(clean, f"tier-comp-{t}-B", f"tier-comp-{t}-A"))
    print("\n== long@512² ABBA ==")
    seq = [clean.get(f"tier-long-512x512-{a}-{a.lower()}{i}") for a, i in [("A", 1), ("B", 1), ("B", 2), ("A", 2)]]
    if all(seq):
        enc = [r["log"].get("text_encode", {}).get("s") for r in seq]
        gen = [r["log"].get("generated_s") for r in seq]
        shas = {r.get("ppm_sha256") for r in seq}
        a_enc = (enc[0] + enc[3]) / 2
        b_enc = (enc[1] + enc[2]) / 2
        a_gen = (gen[0] + gen[3]) / 2
        b_gen = (gen[1] + gen[2]) / 2
        print(f"encode A,A={enc[0]:.3f}/{enc[3]:.3f} B,B={enc[1]:.3f}/{enc[2]:.3f} -> "
              f"paired mean {b_enc:.3f} -> {a_enc:.3f} ({a_enc - b_enc:+.3f} s, "
              f"{(a_enc - b_enc) / b_enc * 100:+.1f}%)")
        print(f"gen    A,A={gen[0]:.2f}/{gen[3]:.2f} B,B={gen[1]:.2f}/{gen[2]:.2f} -> "
              f"paired mean {b_gen:.2f} -> {a_gen:.2f} ({a_gen - b_gen:+.2f} s, "
              f"{(a_gen - b_gen) / b_gen * 100:+.2f}%)")
        print(f"PPM: {'ALL SAME' if len(shas) == 1 else '*** DIFF ***'} "
              f"swapouts Δ: {[r['swapouts_delta'] for r in seq]}")
    print("\n== gatecheck ==")
    g = clean.get("tier-comp-512x512-A-gate")
    if g:
        print(f"degrade arm: pf={g['log'].get('prefetch_enabled')} "
              f"gate_log={g['log'].get('prefetch_gate_degraded')} "
              f"encode={g['log'].get('text_encode', {}).get('s'):.3f} sha={(g.get('ppm_sha256') or '')[:16]}")
    w = clean.get("tier-comp-512x512-A-win2")
    if w:
        print(f"window=2 arm: pf={w['log'].get('prefetch_enabled')} window={w['log'].get('prefetch_window')} "
              f"encode={w['log'].get('text_encode', {}).get('s'):.3f} sha={(w.get('ppm_sha256') or '')[:16]}")
    b = clean.get("tier-comp-512x512-B")
    if g and b:
        print(f"degrade==B hash: {g.get('ppm_sha256') == b.get('ppm_sha256')}")
    a = clean.get("tier-comp-512x512-A-canary")
    if w and a:
        print(f"win2==A-canary hash: {w.get('ppm_sha256') == a.get('ppm_sha256')}")


if __name__ == "__main__":
    main()

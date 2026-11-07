#!/usr/bin/env python3
"""#217 round 17 analysis: quantify breakdown, A/A hashes, AB/BA and tiers."""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_round17 import OUT, parse_log  # noqa: E402

FROZEN_R14 = {"short": "706d9dd7cbbf1ee7", "medium": "3afb6a6359d34354", "long": "cd72671651a09de3"}


def load_rec(name):
    p = OUT / name / "receipt.json"
    rec = json.loads(p.read_text()) if p.exists() else {}
    rec["parsed"] = parse_log(name)
    return rec


def phase_s(rec, key):
    v = rec["parsed"].get(key)
    return v["s"] if isinstance(v, dict) and "s" in v else None


def main():
    out = {}

    print("## 0. Canary (comp @512², B=off then A=on)\n")
    can = {}
    for k in ["B", "A"]:
        rec = load_rec(f"canary-comp-512x512-{k}")
        can[k] = {"status": rec.get("status"), "encode": phase_s(rec, "text_encode"),
                  "gen": rec["parsed"].get("generated_s"), "peak": rec["parsed"].get("peak_bytes"),
                  "ppm16": (rec.get("ppm_sha256") or "")[:16],
                  "layers": len(rec["parsed"].get("text_layers", []))}
        print(f"{k}: status={can[k]['status']} encode={can[k]['encode']}s gen={can[k]['gen']}s peak={can[k]['peak']} ppm={can[k]['ppm16']} layers={can[k]['layers']}")
    if can.get("A") and can.get("B"):
        print(f"canary bit-exact (A==B): {can['A']['ppm16'] == can['B']['ppm16'] and bool(can['A']['ppm16'])}")
    out["canary"] = can

    print("\n## 1. Quantify (prefetch=0, per-layer load/compute @512²)\n")
    quant = {}
    for p in ["short", "medium", "long"]:
        rec = load_rec(f"tier-{p}-512x512-B")
        layers = rec["parsed"].get("text_layers", [])
        loads = [l["load"] for l in layers]
        comps = [l["compute"] for l in layers]
        embed = rec["parsed"].get("text_embed_s")
        row = {
            "text_encode_s": phase_s(rec, "text_encode"),
            "embed_s": embed,
            "load_sum_s": round(sum(loads), 3) if loads else None,
            "compute_sum_s": round(sum(comps), 3) if comps else None,
            "load_median_s": round(statistics.median(loads), 4) if loads else None,
            "compute_median_s": round(statistics.median(comps), 4) if comps else None,
            "layers": len(layers),
            "overlap_bound_s": round(sum(min(a, b) for a, b in zip(loads[1:], comps[:-1])), 3) if loads else None,
            "ppm16": (rec.get("ppm_sha256") or "")[:16],
        }
        quant[p] = row
        print(f"{p:7s} encode={row['text_encode_s']}s embed={row['embed_s']}s "
              f"load_sum={row['load_sum_s']}s compute_sum={row['compute_sum_s']}s "
              f"median(load={row['load_median_s']}s compute={row['compute_median_s']}s) "
              f"ideal_overlap={row['overlap_bound_s']}s ppm={row['ppm16']}")
    out["quantify"] = quant

    print("\n## 2. A/A (prefetch=0 twice, PPM SHA-256)\n")
    aa = {}
    for p in ["short", "medium", "long"]:
        r1, r2 = load_rec(f"tier-{p}-512x512-B"), load_rec(f"tier-{p}-512x512-B-aa")
        h1, h2 = r1.get("ppm_sha256", ""), r2.get("ppm_sha256", "")
        # Informational only: main drifted since round 14 (upstream PR #152
        # fused DiT blocks, default-on on M4, rounds differently), so the
        # round-14 frozen hashes are not an equality target this round.
        frozen = FROZEN_R14.get(p, "")
        aa[p] = {"h1": h1[:16], "h2": h2[:16], "aa_equal": h1 == h2,
                 "r14_frozen": frozen, "r14_matches": h1[:16] == frozen}
        print(f"{p:7s} run1={h1[:16]} run2={h2[:16]} equal={h1 == h2} (r14 frozen {frozen}: match={h1[:16] == frozen}, drift expected)")
    out["aa"] = aa

    print("\n## 3. ABBA long @512² (A=prefetch on, B=off)\n")
    arms = {"A1": "tier-long-512x512-A-a1", "A2": "tier-long-512x512-A-a2",
            "B1": "tier-long-512x512-B-b1", "B2": "tier-long-512x512-B-b2"}
    abba = {}
    for k, n in arms.items():
        rec = load_rec(n)
        abba[k] = {"encode": phase_s(rec, "text_encode"), "gen": rec["parsed"].get("generated_s"),
                   "peak": rec["parsed"].get("peak_bytes"), "ppm16": (rec.get("ppm_sha256") or "")[:16],
                   "swapouts_delta": rec.get("swapouts_delta")}
        print(f"{k}: encode={abba[k]['encode']}s generated={abba[k]['gen']}s peak={abba[k]['peak']} ppm={abba[k]['ppm16']} swapouts+{abba[k]['swapouts_delta']}")
    if all(abba[k]["encode"] for k in abba):
        a_enc = [abba["A1"]["encode"], abba["A2"]["encode"]]
        b_enc = [abba["B1"]["encode"], abba["B2"]["encode"]]
        a_gen = [g for g in [abba["A1"]["gen"], abba["A2"]["gen"]] if g]
        b_gen = [g for g in [abba["B1"]["gen"], abba["B2"]["gen"]] if g]
        print(f"paired encode: A={a_enc} B={b_enc} delta={statistics.mean(a_enc) - statistics.mean(b_enc):+.3f}s")
        if a_gen and b_gen:
            print(f"paired generated: A={a_gen} B={b_gen} delta={statistics.mean(a_gen) - statistics.mean(b_gen):+.3f}s")
        out["abba"] = abba

    print("\n## 4. Tiers (composition-en, A=prefetch on vs B=off; 512² / 1024×576 / 1328²)\n")
    tiers = {}
    for p, w, h in [("comp", 512, 512), ("comp", 1024, 576), ("comp", 1328, 1328)]:
        ra, rb = load_rec(f"tier-{p}-{w}x{h}-A"), load_rec(f"tier-{p}-{w}x{h}-B")
        key = f"{p}-{w}x{h}"
        tiers[key] = {"A_encode": phase_s(ra, "text_encode"), "B_encode": phase_s(rb, "text_encode"),
                      "A_gen": ra["parsed"].get("generated_s"), "B_gen": rb["parsed"].get("generated_s"),
                      "A_peak": ra["parsed"].get("peak_bytes"), "B_peak": rb["parsed"].get("peak_bytes"),
                      "A_ppm16": (ra.get("ppm_sha256") or "")[:16], "B_ppm16": (rb.get("ppm_sha256") or "")[:16],
                      "A_swap": ra.get("swapouts_delta"), "B_swap": rb.get("swapouts_delta")}
        t = tiers[key]
        de = (t["A_encode"] - t["B_encode"]) if t["A_encode"] and t["B_encode"] else None
        dg = (t["A_gen"] - t["B_gen"]) if t["A_gen"] and t["B_gen"] else None
        t["encode_delta_s"] = round(de, 3) if de is not None else None
        t["generated_delta_s"] = round(dg, 3) if dg is not None else None
        f = lambda v: f"{v:+.3f}s" if isinstance(v, float) else "n/a (arm missing/invalidated)"
        print(f"{key}: encode {t['B_encode']} -> {t['A_encode']} ({f(t['encode_delta_s'])}) | generated {t['B_gen']} -> {t['A_gen']} ({f(t['generated_delta_s'])}) | peak {t['B_peak']} -> {t['A_peak']} | ppm {'=' if t['A_ppm16'] == t['B_ppm16'] else '!'} {t['B_ppm16']} -> {t['A_ppm16']} | swap {t['B_swap']} -> {t['A_swap']}")
    out["tiers"] = tiers

    json.dump(out, open(OUT / "round17_summary.json", "w"), indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}/round17_summary.json")


if __name__ == "__main__":
    main()

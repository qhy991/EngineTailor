#!/usr/bin/env python
"""oracle-gate-discriminators-a: apply the pre-registered decision rule verbatim.

Rule text: campaigns/minimax-h3-native-m5ultra-stage2/evidence/G-DECISION-RULE-20261128.md

  excess_m(c) = d(v_c, v_R_attn) - d(v_stock, v_R_attn), max over k in {0,6,13,19}
  P_m = max over {p6, r0, hm} of excess_m, floored at 1.0e-3
  N_m = n1 ;  K_m = k2f
  C1: N_m >= 3 * P_m          (both video and audio)
  C2: K_m <= sqrt(P_m * N_m)  (both video and audio)

This script computes and prints those quantities and the reproduction checks.  It
does not interpret: the manager applies the rule.

    python runs/oracle-gate-discriminators-a/rule.py \
        --m2 runs/oracle-gate-discriminators-a/results/m2.json \
        --out runs/oracle-gate-discriminators-a/results/rule.json

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# G2a's measured values, from evidence/oracle-gate-calibration-a/results/m2.json.
G2A = {
    "n1_excess_max": {"v": 8.08788e-2, "a": 1.33663e-1},
    "q1_excess_max": {"v": 2.97134e-2, "a": 1.16344e-1},
    "d_stock_R_attn": {
        "0": {"v": 0.0477464, "a": 0.0389158},
        "6": {"v": 0.0234118, "a": 0.065532},
        "13": {"v": 0.0122391, "a": 0.0305789},
        "19": {"v": 0.0156608, "a": 0.0320016},
    },
}
FLOOR = 1.0e-3


def excess_max(per_step, steps, ref="R_attn"):
    out = {}
    for mod in ("v", "a"):
        vals = {k: per_step[str(k)][mod][ref]["excess"] for k in steps
                if ref in per_step[str(k)][mod]}
        if not vals:
            out[mod] = None
            out[f"{mod}_per_step"] = {}
            continue
        out[mod] = max(vals.values())
        out[f"{mod}_per_step"] = vals
    return out


def fmt(x):
    return "not measured" if x is None else f"{x:.6g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m2", default="runs/oracle-gate-discriminators-a/results/m2.json")
    parser.add_argument("--out", default="runs/oracle-gate-discriminators-a/results/rule.json")
    args = parser.parse_args()

    m2 = json.loads(Path(args.m2).read_text())
    steps = m2["steps"]
    controls = m2["controls"]
    byte_identical = {cid: all(c["byte_identical_to_stock"].values())
                      and bool(c["byte_identical_to_stock"]) for cid, c in controls.items()}

    rows = {}
    for cid, c in controls.items():
        e_attn = excess_max(c["per_step"], steps, "R_attn")
        e_gemm = excess_max(c["per_step"], steps, "R_gemm")
        rows[cid] = {
            "note": c["note"],
            "excess_max_R_attn": {"v": e_attn["v"], "a": e_attn["a"]},
            "excess_max_R_gemm": {"v": e_gemm["v"], "a": e_gemm["a"]},
            "excess_per_step_R_attn": {"v": e_attn["v_per_step"], "a": e_attn["a_per_step"]},
            "d_control_stock_max": {
                mod: max(c["per_step"][str(k)][mod]["stock"]["d_control_stock"] for k in steps)
                for mod in ("v", "a")},
            "byte_identical_to_stock": byte_identical.get(cid, False),
            "real_s": c["real_s"],
        }

    # P_m: the three attention-side positives; a byte-identical member is 0.
    P = {}
    P_members = {}
    for mod in ("v", "a"):
        members = {}
        for cid in ("p6", "r0", "hm"):
            raw = rows[cid]["excess_max_R_attn"][mod]
            members[cid] = {"raw": raw, "byte_identical_to_stock": rows[cid]["byte_identical_to_stock"],
                            "contributes": 0.0 if rows[cid]["byte_identical_to_stock"] else raw}
        best = max(members[c]["contributes"] for c in members)
        members["_max_before_floor"] = best
        P[mod] = max(best, FLOOR)
        P_members[mod] = members
    N = {mod: rows["n1"]["excess_max_R_attn"][mod] for mod in ("v", "a")}
    K = {mod: rows["k2f"]["excess_max_R_attn"][mod] for mod in ("v", "a")}

    C1 = {mod: N[mod] >= 3.0 * P[mod] for mod in ("v", "a")}
    C2 = {mod: K[mod] <= (P[mod] * N[mod]) ** 0.5 for mod in ("v", "a")}

    repro = {
        "zero_floor": "see results/zero-floor.json (out-k byte-identical to the store)",
        "n1_vs_G2a": {"ours": {"v": N["v"], "a": N["a"]}, "g2a": G2A["n1_excess_max"],
                      "match": all(abs(N[m] - G2A["n1_excess_max"][m]) <= 1e-6 for m in ("v", "a"))},
        "q1_vs_G2a": {"ours": {"v": rows["q1"]["excess_max_R_attn"]["v"],
                               "a": rows["q1"]["excess_max_R_attn"]["a"]},
                      "g2a": G2A["q1_excess_max"],
                      "match": all(abs(rows["q1"]["excess_max_R_attn"][m] - G2A["q1_excess_max"][m]) <= 1e-6
                                   for m in ("v", "a"))},
        "d_stock_R_attn_vs_G2a": {},
    }
    # d(stock, R_attn) is not the excess (z0's excess is 0 by construction); read
    # it straight from the per-step record.
    for k in steps:
        entry = {}
        for mod in ("v", "a"):
            ours = controls["z0"]["per_step"][str(k)][mod]["R_attn"]["d_stock_ref"]
            entry[mod] = {"ours": ours, "g2a": G2A["d_stock_R_attn"][str(k)][mod],
                          "delta": ours - G2A["d_stock_R_attn"][str(k)][mod]}
        entry["match"] = all(abs(entry[mod]["delta"]) <= 1e-6 for mod in ("v", "a"))
        repro["d_stock_R_attn_vs_G2a"][str(k)] = entry

    result = {
        "rule_source": "campaigns/minimax-h3-native-m5ultra-stage2/evidence/G-DECISION-RULE-20261128.md",
        "steps": steps,
        "controls": rows,
        "P_members": P_members,
        "P": P, "N": N, "K": K,
        "three_P": {mod: 3.0 * P[mod] for mod in ("v", "a")},
        "sqrt_PN": {mod: (P[mod] * N[mod]) ** 0.5 for mod in ("v", "a")},
        "C1": C1, "C2": C2,
        "reproduction": repro,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))

    print("== rule quantities (this run) ==")
    print(f"{'id':6} {'excess_max_R_attn v':>20} {'a':>14} {'byte-identical':>15}")
    for cid in ("z0", "R_attn", "R_gemm", "n1", "p6", "r0", "hm", "k2f", "q1", "g0"):
        if cid not in rows:
            print(f"{cid:6} ABSENT")
            continue
        r = rows[cid]
        print(f"{cid:6} {fmt(r['excess_max_R_attn']['v']):>20} {fmt(r['excess_max_R_attn']['a']):>14} "
              f"{str(r['byte_identical_to_stock']):>15}")
    print()
    for mod in ("v", "a"):
        print(f"modality {'video' if mod=='v' else 'audio'}:")
        for cid in ("p6", "r0", "hm"):
            m = P_members[mod][cid]
            print(f"  P member {cid:3}: raw={fmt(m['raw'])} byte-identical={m['byte_identical_to_stock']} "
                  f"contributes={fmt(m['contributes'])}")
        print(f"  P_{mod} = max(members, floor {FLOOR:g}) = {P[mod]:.6g}")
        print(f"  N_{mod} (n1) = {N[mod]:.6g}")
        print(f"  K_{mod} (k2f) = {K[mod]:.6g}")
        print(f"  3*P_{mod} = {3.0*P[mod]:.6g}   C1 = {C1[mod]}")
        print(f"  sqrt(P*N)_{mod} = {(P[mod]*N[mod])**0.5:.6g}   C2 = {C2[mod]}")
    print()
    print("== reproduction ==")
    print(f"n1 vs G2a: ours {N} g2a {G2A['n1_excess_max']} match={repro['n1_vs_G2a']['match']}")
    print(f"q1 vs G2a: match={repro['q1_vs_G2a']['match']}")
    for k in steps:
        e = repro["d_stock_R_attn_vs_G2a"][str(k)]
        print(f"  k={k} d(stock,R_attn) v={e['v']['ours']:.6g} a={e['a']['ours']:.6g} "
              f"match={e['match']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

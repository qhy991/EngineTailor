#!/usr/bin/env python3
"""Pair shipped (6880/12288) and candidate (9600/12288) breakdown receipts at the same T.

For each candidate T it picks the shipped receipt with the closest token count and reports
the road not taken: GPU MLP saving, ANE predict growth, exposed tail, actual MLP-path
reduction and the wall-clock gain. The last column checks the Amdahl identity

    wall gain ~= MLP share * MLP-path reduction

which is how the issue's "+3.31% / 28.6% = 12%" inference is supposed to work. If the
measured MLP-path reduction is much smaller than 28.6%, the inferred share is wrong.

Usage: python compare_arms.py summary.json
"""
import json
import sys


def main():
    summary = json.loads(open(sys.argv[1]).read())
    receipts = summary["receipts"]
    shipped = [r for r in receipts if (r.get("share") or {}).get("ane") == 6880]
    candidate = [r for r in receipts if (r.get("share") or {}).get("ane") != 6880]
    print("| T | arm | wall ms | GPU MLP ms | ANE predict ms | exposed ms | MLP phase ms | MLP share |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for c in sorted(candidate, key=lambda r: r["t_actual"]):
        s = min(shipped, key=lambda r: abs(r["t_actual"] - c["t_actual"]))
        for r in (s, c):
            print(f"| {r['t_actual']} | {(r.get('share') or {}).get('ane')}/12288 | "
                  f"{r['natural_total_ms']:.0f} | {r['segments_ms']['gpu_mlp']:.0f} | "
                  f"{r['ane_parallel']['predict_total_ms']:.0f} | "
                  f"{r['ane_parallel']['exposed_tail_ms']:.0f} | "
                  f"{r['mlp_critical_path_ms']:.0f} | {r['mlp_share_pct']:.1f}% |")
        dwall = 1.0 - c["natural_total_ms"] / s["natural_total_ms"]
        dmlp = 1.0 - c["mlp_critical_path_ms"] / s["mlp_critical_path_ms"]
        dgpu = 1.0 - c["segments_ms"]["gpu_mlp"] / s["segments_ms"]["gpu_mlp"]
        print(f"| | **~{c['t_actual']} delta** | **{100*dwall:+.2f}%** | {100*dgpu:+.2f}% | "
              f"{(c['ane_parallel']['predict_total_ms']/s['ane_parallel']['predict_total_ms']-1)*100:+.2f}% | "
              f"{c['ane_parallel']['exposed_tail_ms']-s['ane_parallel']['exposed_tail_ms']:+.1f} | "
              f"**{100*dmlp:+.2f}%** | implied {100*dwall/dmlp if dmlp else float('nan'):.1f}% |")
        print("| | | | | | | | |")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the #521 census JSON as markdown tables.

Usage:
  python experiments/lane-utilization-20261118/make_report.py /tmp/lane117/census.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

# PLAN section 3: which rungs are real production shapes.  Everything not listed
# is curve-only / synthetic-small and may not be counted as a GAP.
PRODUCTION = {
    "gemm.bf16.qkv": {512, 1024},
    "gemm.bf16.gate_up": {512, 1024},
    "gemm.bf16.down": {512, 1024},
    "gemv.bf16.proj": {1024},
    "gemv.bf16.lm_head": {1024},
    "sdpa.prefill.d128.gqa": {512, 1024, 4096, 16384},
    "sdpa.decode.d128.gqa": {512, 1024, 16384},
    "rms_norm.hidden": {1, 512, 2048, 16384},
    "rms_norm.qk.h16": {1, 512, 16384},
    "rms_norm.qk.h8": {1, 512, 16384},
    "rope.d128": {1, 512, 16384},
    "elem.silu": {1, 512, 16384},
    "elem.add": {1, 512, 16384},
    "embed.gather": {1, 512},
    "transpose.bhtd": {512, 16384},
    "vae.conv3x3": set(range(1, 12)),
    "vae.conv1x1": set(range(1, 8)),
    "vae.norm_silu": set(range(1, 7)),
    "vae.attention": {3, 4},
    "vae.add": set(range(1, 7)),
    "vae.dup_up": {1, 2, 3, 4},
    "vae.transpose": {1, 2, 3, 4},
    "vae.norm_only": set(),
    "vae.silu_only": set(),
}


def pct(v):
    return "n/a" if v is None else f"{100*v:.1f}%"


def cell_verdict(c):
    if c["void"]:
        return "VOID"
    u = c.get("utilization")
    if u is None:
        return "n/a"
    if c["metric"] == "tflops":
        return "GAP" if u < 0.80 else "GOOD"
    sm = c.get("util_bw_size_matched")
    if u >= 0.80:
        return "GOOD"
    if sm is not None and sm >= 0.80:
        return "SIZE"
    return "GAP"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("census")
    args = ap.parse_args()
    data = json.load(open(args.census))
    cells = [c for c in data["cells"]]
    by = defaultdict(list)
    for c in cells:
        by[(c["op"], c["metric"])].append(c)

    print("## Curve summary\n")
    print("| op | metric | rungs | platform | platform rung | platform start | "
          "same-size@platform | small | small rung | production verdict |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for (op, metric), rows in sorted(by.items()):
        rows = sorted(rows, key=lambda r: r["rung"])
        live = [r for r in rows if not r["void"]]
        if not live:
            continue
        top = max(live, key=lambda r: r["utilization"])
        first = next((r for r in live if r["utilization"] >= 0.95 * top["utilization"]), top)
        small = min(live, key=lambda r: r["rung"])
        prod = [r for r in live if r["rung"] in PRODUCTION.get(op, set())]
        if not prod:
            verdict = "curve-only"
        else:
            vs = {cell_verdict(r) for r in prod}
            verdict = "GAP" if "GAP" in vs else ("SIZE" if "SIZE" in vs else "GOOD")
        sm = top.get("util_bw_size_matched") if metric == "gbs" else None
        print(f"| `{op}` | {metric} | {len(live)} | {pct(top['utilization'])} | "
              f"{top['rung']} | {first['rung']} | {pct(sm)} | "
              f"{pct(small['utilization'])} | {small['rung']} | {verdict} |")

    print("\n## Production cells\n")
    print("| lane | op | rung | shape | metric | util | same-size | floor-sub | verdict |")
    print("|---|---|---:|---|---|---:|---:|---:|---|")
    for c in cells:
        if c["rung"] not in PRODUCTION.get(c["op"], set()):
            continue
        if c["void"]:
            continue
        sm = c.get("util_bw_size_matched") if c["metric"] == "gbs" else None
        print(f"| {c['lane']} | `{c['op']}` | {c['rung']} | {c['shape']} | "
              f"{c['metric']} | {pct(c.get('utilization'))} | "
              f"{pct(sm)} | "
              f"{pct(c.get('util_floor_sub'))} | {cell_verdict(c)} |")

    print("\n## GAP production cells\n")
    gaps = [c for c in cells
            if not c["void"] and c["rung"] in PRODUCTION.get(c["op"], set())
            and cell_verdict(c) == "GAP"]
    if not gaps:
        print("None.")
    for c in sorted(gaps, key=lambda r: -(r.get("median_ms") or 0)):
        sm = c.get("util_bw_size_matched") if c["metric"] == "gbs" else None
        print(f"- `{c['op']}` {c['shape']} ({c['lane']}): "
              f"{pct(c.get('utilization'))} vs {c['metric']} platform, "
              f"same-size {pct(sm)}, "
              f"floor-sub {pct(c.get('util_floor_sub'))}, "
              f"{c.get('median_ms')} ms")


if __name__ == "__main__":
    main()

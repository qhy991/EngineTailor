#!/usr/bin/env python3
"""Summarize probe CSVs: page-cache (inactive+speculative) residency during
the encode window for the off vs on arm. The encode window is read from the
arm log's text_prefetch .. text_layers lines timing — approximated here as
the first N seconds until the last text_layer line's compute end, taken
from the CSV's own timeline (encode is the first ~11-14 s for long@512²).
"""
import csv, sys
from pathlib import Path

PAGE = 16384


def load(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append({k: (float(v) if k == "t" else int(v)) for k, v in r.items()})
    return rows


def cache_mb(row):
    return (row["inactive"] + row["speculative"]) * PAGE / 2**20


def main():
    for mode in ["0", "1"]:
        p = Path(f"/tmp/r19/probe/probe-{mode}.csv")
        if not p.exists():
            continue
        rows = load(p)
        base = cache_mb(rows[0])
        enc = [r for r in rows if r["t"] <= 20.0]  # encode window (long@512² ~11-14 s)
        peak = max(cache_mb(r) - base for r in enc)
        end = cache_mb(enc[-1]) - base
        tail = [cache_mb(r) - base for r in rows[len(enc):] if rows]
        print(f"prefetch={mode}: encode-window cache above start: peak {peak:+.0f} MB, "
              f"at t=20s {end:+.0f} MB; post-encode min {min(tail):+.0f} / max {max(tail):+.0f} MB "
              f"(samples={len(rows)})")


if __name__ == "__main__":
    main()

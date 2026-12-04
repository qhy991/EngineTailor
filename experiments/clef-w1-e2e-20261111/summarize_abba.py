#!/usr/bin/env python3
"""Render the round-41 ABBA summary.json as the markdown block used in RESULT/reports.

Pure CPU; reads the summary the driver's parser wrote.
"""
import json
import sys
from pathlib import Path


def main():
    out = Path(sys.argv[1])
    s = json.loads((out / "summary.json").read_text())
    lines = ["| case | stratum | A ms | B ms | delta |", "|---|---:|---:|---:|---:|"]
    for row in s["cases"]:
        lines.append(f"| `{row['id']}` | {row['stratum']} | {row['A_ms']:.1f} | "
                     f"{row['B_ms']:.1f} | {row['delta_pct']:+.1f}% |")
    lines += ["",
              f"- geomean: {s['metric_before_ms']:.1f} -> {s['metric_after_ms']:.1f} ms "
              f"({s['median_gain_pct']:+.2f}%)",
              f"- block gains: " + ", ".join(f"{g:+.2f}%" for g in s["gains_pct"]),
              f"- positive blocks: {s['positive_blocks']}/{s['blocks']}"
              + (f" (sign test p={s['sign_test_one_sided_p']:.4f})"
                 if s["sign_test_one_sided_p"] is not None else ""),
              f"- A/A noise floor: {s['noise_floor_pct']:.2f}%",
              f"- worst case regression: {s['worst_case_regression_pct']:+.2f}%",
              f"- timed-window swapouts: A={s['timing_guard_swapouts']['A']} "
              f"B={s['timing_guard_swapouts']['B']}",
              f"- shares: A={s['shares']['A']} B={s['shares']['B']}",
              f"- commits: A={s['commits_in_receipts']['A']} "
              f"B={s['commits_in_receipts']['B']}",
              f"- verdict: **{s['verdict']}** (stable_gain_passed={s['stable_gain_passed']})"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()

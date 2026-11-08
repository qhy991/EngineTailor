#!/usr/bin/env python3
"""Re-parse /tmp/r24bm64 arm logs into the final ABBA table.

Handles the actual log formats (qimage-timing: step N Xms compute/skip;
qimage-timing: denoise_loop Xs; qimage-timing: memory active=.. peak=N bytes;
"Generated in Xs"). Reads each arm dir's stats.json for swap deltas and
bm64 flag, overlays the corrected fields, prints the table.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

OUT = Path("/tmp/r24bm64")


def parse(arm_dir: Path) -> dict:
    row = json.loads((arm_dir / "stats.json").read_text()) if (arm_dir / "stats.json").exists() else {}
    log = (arm_dir / "run.log").read_text(errors="replace")
    steps = [float(m.group(2)) / 1e3 for m in re.finditer(
        r"qimage-timing: step (\d+) ([\d.]+)ms compute", log)]
    row["compute_steps"] = len(steps)
    row["compute_step_median_s"] = round(statistics.median(steps), 3) if steps else None
    m = re.search(r"qimage-timing: denoise_loop ([\d.]+)s", log)
    row["denoise_loop_s"] = float(m.group(1)) if m else None
    m = re.search(r"qimage-timing: memory active=(\d+) cache=(\d+) peak=(\d+) bytes", log)
    if m:
        row["device_peak_gib"] = round(int(m.group(3)) / 2**30, 3)
    m = re.search(r"Generated in ([\d.]+)s", log)
    row["generated_s"] = float(m.group(1)) if m else None
    m = re.search(r"qimage-timing: step_prepare ([\d.]+)s", log)
    row["step_prepare_s"] = float(m.group(1)) if m else None
    m = re.search(r"qimage-timing: vae_decode ([\d.]+)s", log)
    row["vae_s"] = float(m.group(1)) if m else None
    row["ppm_sha256"] = row.get("ppm_sha256")
    return row


def main() -> None:
    arms = sorted(p for p in OUT.iterdir() if p.is_dir() and (p / "run.log").exists())
    rows = []
    for d in arms:
        rows.append(parse(d))
        rows[-1].setdefault("arm", d.name)
        r = rows[-1]
        tainted = abs(r.get("swap_delta", {}).get("swapouts", 0)) > 5000
        print(f"{r.get('arm'):10} bm64={r.get('bm64')!s:5} "
              f"gen={r.get('generated_s')} denoise={r.get('denoise_loop_s')} "
              f"steps={r.get('compute_steps')} median={r.get('compute_step_median_s')} "
              f"peak={r.get('device_peak_gib')} rss={r.get('max_rss_gib')} "
              f"swapouts={r.get('swap_delta', {}).get('swapouts')} "
              f"ppm={(r.get('ppm_sha256') or '')[:16]} {'TAINTED' if tainted else ''}")
    (OUT / "summary_reparsed.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nwrote {OUT / 'summary_reparsed.json'}")


if __name__ == "__main__":
    sys.exit(main())

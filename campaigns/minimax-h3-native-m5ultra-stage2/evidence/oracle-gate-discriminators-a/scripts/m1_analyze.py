#!/usr/bin/env python
"""oracle-gate-discriminators-a Part C analysis: M1 frames and PCM, plus the D6 PNGs.

Per M1 run (TASK section 2C):
  * per-frame PSNR against the stock frozen capture (~/.config/enginetailor/
    minimax-h3-baselines/<cell>/frames) and against the G1 oracle frames
    (~/Research/minimax-h3-oracle/v1/<cell>/frames), over all 107 frames, via
    ffmpeg's psnr filter; min / median / first / middle / last reported;
  * PCM rel-L2 against stock, against the oracle, and stock-vs-oracle;
  * first, middle and last frames as PNG under runs/<slug>/frames/<id>/ for the
    agy + Gemini visual review (D6).

    python runs/oracle-gate-discriminators-a/m1_analyze.py --cell m4-water-107 \
        --runs runs/oracle-gate-discriminators-a/runs \
        --out runs/oracle-gate-discriminators-a/results/m1.json

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

FFMPEG = "/opt/homebrew/bin/ffmpeg"
CAPTURE = Path.home() / ".config" / "enginetailor" / "minimax-h3-baselines"
ORACLE = Path.home() / "Research" / "minimax-h3-oracle" / "v1"


def psnr_all(run_frames: Path, ref_frames: Path, log: Path) -> dict:
    """Per-frame PSNR for every frame, via ffmpeg's psnr filter."""
    if log.exists():
        log.unlink()
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-i", str(run_frames / "frame-%04d.ppm"),
           "-i", str(ref_frames / "frame-%04d.ppm"),
           "-lavfi", f"psnr=stats_file={log}", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[:400]}
    values = []
    for line in log.read_text().splitlines():
        m = re.search(r"psnr_avg:([0-9.]+|inf)", line)
        if m:
            values.append(float("inf") if m.group(1) == "inf" else float(m.group(1)))
    if not values:
        return {"error": "no psnr lines"}
    n = len(values)
    return {
        "frames": n,
        "min": min(values),
        "median": statistics.median(values),
        "first": values[0],
        "middle": values[n // 2],
        "last": values[-1],
        "per_frame": values,
    }


def rel_l2_pcm(a: Path, b: Path) -> float:
    x = array.array("f")
    x.frombytes(a.read_bytes())
    y = array.array("f")
    y.frombytes(b.read_bytes())
    if len(x) != len(y):
        return float("nan")
    num = sum((p - q) ** 2 for p, q in zip(x, y))
    den = sum(q * q for q in y)
    return math.sqrt(num / den) if den else 0.0


def png(ppm: Path, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                           "-i", str(ppm), str(out)], capture_output=True, text=True)
    return proc.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--runs", default="runs/oracle-gate-discriminators-a/runs")
    parser.add_argument("--out", default="runs/oracle-gate-discriminators-a/results/m1.json")
    parser.add_argument("--png-dir", default="runs/oracle-gate-discriminators-a/frames")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    runs = Path(args.runs).resolve()
    cell = args.cell
    index = json.loads((runs / "m1-index.json").read_text())
    cap_frames = CAPTURE / cell / "frames"
    cap_pcm = CAPTURE / cell / "audio.f32le"
    oracle_frames = ORACLE / cell / "frames"
    oracle_pcm = ORACLE / cell / "audio.f32le"

    result = {"cell": cell, "frames_total": None, "controls": {},
              "stock_vs_oracle_pcm_rel_l2": None, "notes": []}
    if oracle_pcm.exists() and cap_pcm.exists():
        result["stock_vs_oracle_pcm_rel_l2"] = rel_l2_pcm(oracle_pcm, cap_pcm)
    else:
        result["notes"].append(f"oracle PCM absent ({oracle_pcm})")

    wanted = [x for x in args.only.split(",") if x] or list(index)
    for cid in wanted:
        row = index.get(cid)
        if not row or "error" in row:
            result["controls"][cid] = {"error": row.get("error") if row else "absent"}
            continue
        d = Path(row["dir"])
        frames = d / "frames"
        entry = {"note": row["note"], "real_s": row["real_s"],
                 "peak_footprint_bytes": row["peak_footprint_bytes"],
                 "frame_count": row["frame_count"]}
        n = len(sorted(frames.glob("frame-*.ppm")))
        result["frames_total"] = n
        entry["frames_vs_stock"] = psnr_all(frames, cap_frames,
                                            Path("/tmp/m1-psnr-stock.log"))
        entry["frames_vs_oracle"] = psnr_all(frames, oracle_frames,
                                             Path("/tmp/m1-psnr-oracle.log"))
        # PCM
        pcm_out = Path("/tmp") / f"m1-{cid}.f32le"
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from enginetailor.models.minimax_h3 import runner as h3runner
            h3runner.decode_pcm(d / "out.mp4", pcm_out, {})
            entry["pcm_vs_stock_rel_l2"] = rel_l2_pcm(pcm_out, cap_pcm) if cap_pcm.exists() else None
            entry["pcm_vs_oracle_rel_l2"] = rel_l2_pcm(pcm_out, oracle_pcm) if oracle_pcm.exists() else None
        except Exception as exc:
            entry["pcm_error"] = str(exc)
        # D6 PNGs: first, middle, last
        pngs = []
        for tag, idx in (("first", 0), ("middle", n // 2), ("last", n - 1)):
            src = frames / f"frame-{idx:04d}.ppm"
            dst = Path(args.png_dir).resolve() / cid / f"frame-{tag}-{idx:04d}.png"
            if src.exists() and png(src, dst):
                pngs.append(str(dst.relative_to(Path.cwd())) if str(dst).startswith(str(Path.cwd()))
                            else str(dst))
        entry["pngs"] = pngs
        result["controls"][cid] = entry
        print(f"{cid}: frames {n}", json.dumps({k: v for k, v in entry.items()
                                                if k in ("frames_vs_stock", "frames_vs_oracle",
                                                         "pcm_vs_stock_rel_l2",
                                                         "pcm_vs_oracle_rel_l2")})[:600], flush=True)

    # stock PNGs for the same three frames, from the frozen capture
    stock_pngs = []
    n = result["frames_total"] or 107
    for tag, idx in (("first", 0), ("middle", n // 2), ("last", n - 1)):
        src = cap_frames / f"frame-{idx:04d}.ppm"
        dst = Path(args.png_dir).resolve() / "stock" / f"frame-{tag}-{idx:04d}.png"
        if src.exists() and png(src, dst):
            stock_pngs.append(str(dst))
    result["stock_pngs"] = stock_pngs

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""oracle-gate-discriminators-a analysis: per-step teacher-forced velocity distances.

For each control c and step k:
  * d(c, R)   = ||v_c - v_R|| / ||v_R|| on out-k.{v,a}, R in {stock, R_gemm, R_attn};
  * excess    = d(c, R) - d(stock, R);
  * per-row worst = max over the latent's rows of the row's own rel-L2 (video_rows x
    VIDEO_PATCH=96, audio_rows x AUDIO_CHANNELS=32), the TASK section 1 statistic.

    python runs/oracle-gate-discriminators-a/analyze.py --cell m4-water-107 \
        --steps 0,6,13,19 --out runs/oracle-gate-discriminators-a/results/m2.json \
        [--rows runs/oracle-gate-discriminators-a/results/m2-rows.json]

Also records, per control, whether out-k.{v,a} is byte-identical to stock at
every step (the "contributes 0" clause of the rule's positive band).

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import sys
from pathlib import Path

VIDEO_PATCH = 96
AUDIO_CHANNELS = 32


def read_vec(path: Path):
    if not path.exists():
        return None
    values = array.array("f")
    values.frombytes(path.read_bytes())
    return values.tolist()


def rel_l2(a, b) -> float:
    if a is None or b is None or len(a) != len(b):
        return float("nan")
    num = 0.0
    den = 0.0
    for x, y in zip(a, b):
        d = x - y
        num += d * d
        den += y * y
    return math.sqrt(num / den) if den else 0.0


def row_norms(b, row_len: int):
    return [sum(y * y for y in b[s:s + row_len])
            for s in range(0, len(b) - row_len + 1, row_len)]


def row_worst(a, b, row_len: int, dens=None) -> float:
    if a is None or b is None or len(a) != len(b):
        return float("nan")
    if dens is None:
        dens = row_norms(b, row_len)
    worst = 0.0
    i = 0
    for den in dens:
        num = 0.0
        for j in range(i, i + row_len):
            d = a[j] - b[j]
            num += d * d
        i += row_len
        if den > 0.0:
            value = math.sqrt(num / den)
            if value > worst:
                worst = value
    return worst


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs/oracle-gate-discriminators-a/runs")
    parser.add_argument("--cell", required=True)
    parser.add_argument("--steps", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=Path, default=None)
    args = parser.parse_args()

    runs_root = Path(args.runs).resolve()
    root = runs_root / args.cell
    steps = [int(x) for x in args.steps.split(",") if x]
    index = json.loads((runs_root / "index.json").read_text())
    refs = ("R_gemm", "R_attn")
    controls = [cid for cid, row in index.items() if "error" not in row and (root / cid).is_dir()]

    report = {"cell": args.cell, "steps": steps, "controls": {}, "errors": {}}
    rows_report = {"cell": args.cell, "steps": steps, "controls": {},
                   "row_len": {"v": VIDEO_PATCH, "a": AUDIO_CHANNELS}}
    for cid in controls:
        report["controls"][cid] = {
            "note": index[cid]["note"], "flags": index[cid]["flags"],
            "env": {k: v for k, v in index[cid]["env"].items()
                    if k not in ("H3_FFMPEG", "H3_FFPROBE")},
            "real_s": index[cid]["real_s"], "per_step": {},
            "byte_identical_to_stock": {},
        }
        rows_report["controls"][cid] = {"note": index[cid]["note"], "per_step": {}}

    for k in steps:
        for mod in ("v", "a"):
            row_len = VIDEO_PATCH if mod == "v" else AUDIO_CHANNELS
            ref_vec = {ref: read_vec(root / ref / f"out-{k}.{mod}") for ref in refs}
            base = read_vec(root / "z0" / f"out-{k}.{mod}")
            present = [ref for ref in refs if ref_vec[ref] is not None]
            dens = {ref: row_norms(ref_vec[ref], row_len) for ref in present} if args.rows else {}
            den_base = row_norms(base, row_len) if args.rows and base else None
            base_sha = sha(root / "z0" / f"out-{k}.{mod}")
            for cid in controls:
                c = read_vec(root / cid / f"out-{k}.{mod}")
                if cid != "z0":
                    report["controls"][cid]["byte_identical_to_stock"][f"{k}.{mod}"] = \
                        sha(root / cid / f"out-{k}.{mod}") == base_sha
                series, rseries = {}, {}
                for ref in present:
                    r = ref_vec[ref]
                    d_cr, d_sr, d_cs = rel_l2(c, r), rel_l2(base, r), rel_l2(c, base)
                    series[ref] = {"d_control_ref": d_cr, "d_stock_ref": d_sr,
                                   "excess": d_cr - d_sr, "d_control_stock": d_cs}
                    if args.rows:
                        rseries[ref] = {
                            "row_worst_control_ref": row_worst(c, r, row_len, dens[ref]),
                            "row_worst_control_stock": row_worst(c, base, row_len, den_base)}
                series["stock"] = {"d_control_stock": rel_l2(c, base)}
                if args.rows:
                    rseries["stock"] = {"row_worst_control_stock": row_worst(c, base, row_len, den_base)}
                report["controls"][cid]["per_step"].setdefault(str(k), {})[mod] = series
                rows_report["controls"][cid]["per_step"].setdefault(str(k), {})[mod] = rseries
            print(f"  step {k} {mod} done", flush=True)

    report["errors"] = {cid: r.get("error") for cid, r in index.items() if "error" in r}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}: {len(report['controls'])} controls, steps {steps}")
    if args.rows:
        args.rows.write_text(json.dumps(rows_report, indent=1))
        print(f"wrote {args.rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

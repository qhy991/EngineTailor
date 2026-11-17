#!/usr/bin/env python3
"""Round 110b (issue #510): recheck the registered MiniCPM5 A/A calibration.

Zero device, stdlib only. The decision rules are imported unchanged from the
measurement-design skill:

    skills/enginetailor-measurement-design/scripts/rank_stats.py
    skills/enginetailor-measurement-design/scripts/admission_power.py

Two questions this script answers:

1. What family did the registered MiniCPM5 bench actually test? Round 110 had
   to infer "six cells, equal weights, 14 directional tests per metric" because
   `enginetailor/models/minicpm/bench_longctx.py` is not on `main`. A retired
   local checkout still has that file; this script checks the decisive lines in
   it (`weights = {cell: 1 for cell in cells}`, `calibration=True`, and the
   `ttft_twin`/`tpot_twin` usable gate) and refuses to run if they are absent.
2. What do a complete 10-block MiniCPM5 A/A receipt and the archived 10-block
   r0 aggregate return under that rule? Round 110 could only feed the 8-block
   M1 Pro aggregate (a 1-cell proxy). Here a full six-cell, 10-block M4 receipt
   supplies per-cell rows, so `usable` and `admission_power` are computed for
   the registered family rather than a proxy.

The 10-block M4 receipt is a host record, not evidence for the M1 Pro lane. It
is copied beside this script under `receipts/` (gitignored) with its SHA-256 in
`runs/round110b-minicpm-calibration-recheck-20261117/RESULT.md`. `--receipt` and
`--module` can point at the original host paths; the defaults use the copies.

Usage:
    python3 experiments/round110b-minicpm-calibration-recheck-20261117/recheck.py

It writes `recheck.json` under `--out` (default `receipts/`). It never imports
MLX, never loads a model, never takes a device lock and never edits a skill
script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKILL = ROOT / "skills" / "enginetailor-measurement-design" / "scripts"
sys.path.insert(0, str(SKILL))

import admission_power  # noqa: E402  (imported unchanged from the skill)
import rank_stats  # noqa: E402

ALPHA = rank_stats.ALPHA
DEFAULT_RECEIPT = HERE / "receipts" / "bench-longctx-m4-20261101.json"
DEFAULT_MODULE = HERE / "receipts" / "bench_longctx.py"

# runs/minicpm-ctx-calibration-r2/RESULT.md:75-90, preserved r0 twin A/A data
# (10 valid blocks, six-cell equal-weight TTFT sums in ms, all uncontaminated).
# Only the per-arm block sums survived; per-cell rows did not. This dataset is
# tracked on main, so the aggregate half of the check is reproducible from a
# clean clone.
R2_10_BLOCKS = {
    "source": "runs/minicpm-ctx-calibration-r2/RESULT.md:75-90",
    "baseline": [44621.572, 44390.875, 44407.799, 44685.549, 44394.523,
                 44316.784, 44498.841, 44292.567, 44314.302, 44309.405],
    "twin": [44467.236, 44349.672, 44531.483, 44356.906, 44302.105,
             44406.902, 44348.595, 44374.390, 44383.812, 44277.416],
}

# M1 Pro, runs/m1p-minicpm-calibration/RESULT.md:76-85: 8 of 10 required blocks.
# Used only to show that the registered family cannot fail at n=8.
M1PRO_8_BLOCKS = {
    "source": "runs/m1p-minicpm-calibration/RESULT.md:76-85",
    "blocks": 8,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family_from_module(path: Path) -> dict:
    text = path.read_text()
    markers = {
        "equal_weights": "weights = {cell: 1 for cell in cells}",
        "twin_calibration": "calibration=True",
        "twin_gate": 'result["ttft_twin"]["usable"] and result["tpot_twin"]["usable"]',
    }
    missing = [name for name, marker in markers.items() if marker not in text]
    if missing:
        raise SystemExit(f"module {path} does not look like the registered version; missing {missing}")
    verdict_blocks = text.count("timing_verdict(")
    return {"markers": markers, "timing_verdict_calls": verdict_blocks,
            "note": "six cells with equal weights; one calibration verdict per metric"}


def pair(block, a, b, metric):
    """The retired module's pair(): keep the two arms' visits as an ABBA/BAAB block."""
    seq = [(arm, calls[metric]) for arm, calls in zip(block["order"], block["calls"]) if arm in (a, b)]
    return {"order": "".join("A" if arm == a else "B" for arm, _ in seq),
            "calls": [calls for _, calls in seq]}


def aggregate_blocks(a, b, cell="equal_cell_ttft_ms_sum"):
    return [{"order": "ABBA", "calls": [{cell: x}, {cell: y}, {cell: y}, {cell: x}]}
            for x, y in zip(a, b)]


def summarise(blocks, weights, metric):
    verdict = rank_stats.timing_verdict(blocks, weights, calibration=True)
    # `workload_gain` is already expm1(HL log-ratio); multiply by 100, do not expm1 again.
    calls = {"workload_gain_pct": round(100.0 * verdict["workload_gain"], 5),
             "p_faster": verdict["p_faster"], "p_slower": verdict["p_slower"],
             "min_p": min([verdict["p_faster"], verdict["p_slower"]] +
                          [c[k] for c in verdict["cells"].values() for k in ("p_faster", "p_slower")]),
             "worst_cell_abs_median_gain_pct": round(
                 100.0 * max(abs(c["median_gain"]) for c in verdict["cells"].values()), 5),
             "usable": verdict["usable"]}
    return calls


def power_table(blocks, weights, n_blocks, draws, effects):
    rows = []
    for gain in effects:
        single = admission_power.power(blocks, weights, gain, n_blocks, draws, "wilcoxon", 0)
        rows.append({"true_gain": gain, "admit_one_run": round(single, 4),
                     "admit_with_confirmation": round(single * single, 4)})
    return rows


def crossing(rows, target=0.8):
    """Linear interpolation of the first gain whose one-run admission reaches target."""
    previous = None
    for row in rows:
        if row["admit_one_run"] >= target:
            if previous is None:
                return row["true_gain"]
            x0, y0 = previous["true_gain"], previous["admit_one_run"]
            x1, y1 = row["true_gain"], row["admit_one_run"]
            return round(x0 + (target - y0) * (x1 - x0) / (y1 - y0), 5)
        previous = row
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT,
                        help="six-cell 10-block bench-longctx.json")
    parser.add_argument("--module", type=Path, default=DEFAULT_MODULE,
                        help="recovered enginetailor/models/minicpm/bench_longctx.py")
    parser.add_argument("--out", type=Path, default=HERE / "receipts",
                        help="directory for recheck.json")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--effects", default="0,0.001,0.002,0.003,0.005,0.01")
    args = parser.parse_args(argv)

    effects = [float(x) for x in args.effects.split(",")]
    receipt = json.loads(args.receipt.read_text())
    if receipt.get("schema") != "enginetailor.minicpm_bench_longctx.v1":
        raise SystemExit(f"unexpected schema: {receipt.get('schema')}")
    cells = receipt["cells"]
    weights = {cell: 1 for cell in cells}
    if receipt["verdict"].get("weights") != weights:
        raise SystemExit("recorded weights differ from the registered equal weights")
    valid = [b for b in receipt["blocks"] if not b.get("contaminated")]
    if len(valid) != 10:
        raise SystemExit(f"expected 10 valid blocks, got {len(valid)}")
    family = family_from_module(args.module)

    per_metric = {}
    for metric in ("ttft", "tpot"):
        blocks = [pair(b, "baseline", "twin", metric) for b in valid]
        summary = summarise(blocks, weights, metric)
        recorded = receipt["verdict"][f"{metric}_twin"]["usable"]
        rows = power_table(blocks, weights, len(blocks), args.draws, effects)
        per_metric[metric] = {
            "recorded_usable": recorded,
            "recomputed_usable": summary["usable"],
            "recomputed_min_directional_p": summary["min_p"],
            "workload_gain_pct": summary["workload_gain_pct"],
            "worst_cell_abs_median_gain_pct": summary["worst_cell_abs_median_gain_pct"],
            "calibration_usable_rate": round(admission_power.calibration_usable(
                blocks, weights, len(blocks), args.draws, 0), 4),
            "power": rows,
            "one_run_80pct_gain": crossing(rows),
            "confirmation_80pct_gain": crossing(rows, target=math.sqrt(0.8)),
        }

    r2_blocks = aggregate_blocks(R2_10_BLOCKS["baseline"], R2_10_BLOCKS["twin"])
    r2_summary = summarise(r2_blocks, {"equal_cell_ttft_ms_sum": 1}, "ttft")
    r2_rows = power_table(r2_blocks, {"equal_cell_ttft_ms_sum": 1}, 10, args.draws, effects)
    r2 = {
        "source": R2_10_BLOCKS["source"],
        "note": "aggregate 1-cell reconstruction (per-cell rows were not archived)",
        "blocks": 10,
        "recorded_twin_stats": "HL -0.0768% (twin/baseline), SD 0.3196%, sign-p 0.7539",
        "recomputed_usable": r2_summary["usable"],
        "recomputed_min_directional_p": r2_summary["min_p"],
        "workload_gain_pct": r2_summary["workload_gain_pct"],
        "calibration_usable_rate": round(admission_power.calibration_usable(
            r2_blocks, {"equal_cell_ttft_ms_sum": 1}, 10, args.draws, 0), 4),
        "power": r2_rows,
        "one_run_80pct_gain": crossing(r2_rows),
        "confirmation_80pct_gain": crossing(r2_rows, target=math.sqrt(0.8)),
    }

    n_tests = 2 + 2 * len(cells)
    threshold = ALPHA / n_tests
    report = {
        "issue": 510,
        "kind": "zero-device calibration source recheck",
        "inputs": {
            "receipt": {"path": str(args.receipt), "sha256": sha256(args.receipt),
                        "blocks": len(valid), "cells": cells,
                        "arms_source_commit": receipt["arms"]["baseline"]["source_commit"]},
            "module": {"path": str(args.module), "sha256": sha256(args.module),
                       "git_commit_source": "92094db5 (local retired checkout; see RESULT.md)"},
        },
        "registered_family": {
            "cells": len(cells), "n_tests": n_tests, "alpha": ALPHA,
            "threshold": threshold,
            "family_arithmetic": {
                "m1pro_8_blocks_min_attainable_p": 2.0 ** -M1PRO_8_BLOCKS["blocks"],
                "m1pro_8_blocks_forced_true": 2.0 ** -M1PRO_8_BLOCKS["blocks"] > threshold,
                "ten_blocks_min_attainable_p": 2.0 ** -10,
                "ten_blocks_can_fail": 2.0 ** -10 < threshold,
            },
            "module": family,
        },
        "minicpm5_m4_10_block_receipt": per_metric,
        "minicpm5_m4_r2_10_block_aggregate": r2,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "recheck.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps({
        "inputs": report["inputs"],
        "family": report["registered_family"]["family_arithmetic"],
        "m4_receipt": {m: {k: v for k, v in row.items() if k != "power"}
                       for m, row in per_metric.items()},
        "m4_r2_aggregate": {k: r2[k] for k in ("recomputed_usable", "recomputed_min_directional_p",
                                               "calibration_usable_rate", "one_run_80pct_gain")},
        "power": {m: per_metric[m]["power"] for m in per_metric},
        "written": str(out),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()

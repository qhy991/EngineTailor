#!/usr/bin/env python3
"""Run the frozen reviewed-tolerance-v1 quality review for all A007 cells.

For each (case, ratio) cell this drives the two apparatus tools:

  compare_quality.py   -- pixel metrics + labelled side-by-side panel
  vision_semantics.py  -- Vision semantic evidence + five-dimension rubric

and writes one receipt per cell plus a combined summary table.  The rubric
thresholds are frozen in vision_semantics.py (semantic-five-dim-v1) and
calibrated in evidence/SEMANTIC_CALIBRATION.json (8/8 controls matching
expectation).  Run only when no performance measurement is in flight (Vision
uses the Neural Engine and host CPU; the DISPATCH-TEMPLATE requires one
measurement at a time).

Usage:
  PY=/tmp/qwenane313/bin/python python analyze_quality.py \
      [--runs RUNS_DIR] [--out OUT.json] [--only CASE[:RATIO],...]

Cell baselines/candidates are declared in CELLS below; the poster-1024
baseline is the frozen PR #170 stock PNG, and the 512 poster baseline is the
fresh stock arm that verifies our harness reproduces that stock RGB.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RUNS = HERE / "runs"
FROZEN = DEFAULT_RUNS / "frozen-reference"

# case key -> (family, case-id, baseline, {ratio: candidate})
# Paths are relative to the runs directory unless absolute.
CELLS = {
    "composition-en-512x512": {
        "family": "composition",
        "baseline": "perf-off-40-512-a/image.png",
        "candidates": {"0.25": "perf-sc025-40-512-a/image.png",
                       "0.5": "perf-sc050-40-512-c/image.png"},
    },
    "composition-en-1024x576": {
        "family": "composition",
        "baseline": "perf-off-40-1024-e/image.png",
        "candidates": {"0.25": "perf-sc025-40-1024-e/image.png",
                       "0.5": "perf-sc050-40-1024-g/image.png"},
    },
    "poster-zh-512x512": {
        "family": "poster",
        "baseline": "quality-poster-512-off/image.png",
        "candidates": {"0.25": "quality-poster-512-sc025/image.png",
                       "0.5": "quality-poster-512-sc050/image.png"},
    },
    "poster-zh-1024x576": {
        "family": "poster",
        # Frozen stock from PR #170 (RGB 7e81a6fd...); no 1024 stock arm
        # because the 512 stock arm already proves harness fidelity and the
        # lever is resolution-independent (skip set depends only on schedule).
        "baseline": str(FROZEN / "stock-poster-zh-1024x576.png"),
        "candidates": {"0.25": "quality-poster-1024-sc025/image.png",
                       "0.5": "quality-poster-1024-sc050/image.png"},
    },
}

RATIOS = ("0.25", "0.5")


def resolve(runs: Path, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else runs / p


def run_tool(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"tool failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout[-2000:]}\nstderr:\n{completed.stderr[-2000:]}"
        )
    return completed.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--only", default="",
                        help="comma-separated case[:ratio] filters")
    parser.add_argument("--py", default=sys.executable,
                        help="python used to run the two tools")
    args = parser.parse_args(argv)

    runs = args.runs.resolve()
    out_path = (args.out or (HERE / "evidence" / "QUALITY_SUMMARY.json")).resolve()
    only: set[tuple[str, str | None]] = set()
    for token in filter(None, (x.strip() for x in args.only.split(","))):
        case, _, ratio = token.partition(":")
        only.add((case, ratio or None))

    def want(case: str, ratio: str) -> bool:
        """True when no --only filter excludes this (case, ratio) cell.

        A filter key may be the full case id, the family case stem
        (composition-en / poster-zh), or a full case plus :ratio.
        """
        if not only:
            return True
        family_stem = case.rsplit("-", 2)[0]
        for key, key_ratio in only:
            case_matches = (key == case or key == family_stem
                            or case.startswith(key + "-"))
            if case_matches and (key_ratio is None or key_ratio == ratio):
                return True
        return False

    work = out_path.parent / "vision_work"
    work.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cells: dict[str, dict] = {}
    for case, spec in CELLS.items():
        baseline = resolve(runs, spec["baseline"])
        ratios = [ratio for ratio in RATIOS if want(case, ratio)]
        if not ratios:
            continue
        if not baseline.is_file():
            raise FileNotFoundError(f"baseline missing for {case}: {baseline}")
        cells[case] = {
            "family": spec["family"],
            "baseline": str(baseline),
            "ratios": {},
        }
        for ratio in ratios:
            candidate = resolve(runs, spec["candidates"][ratio])
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"candidate missing for {case} ratio {ratio}: {candidate}")
            stem = f"{case}-r{ratio.replace('.', '')}"
            pixel_json = out_path.parent / f"pixel-{stem}.json"
            panel_png = out_path.parent / f"panel-{stem}.png"
            vision_json = out_path.parent / f"vision-{stem}.json"

            run_tool([
                args.py, str(HERE / "compare_quality.py"),
                "--baseline", str(baseline), "--candidate", str(candidate),
                "--case", stem, "--out", str(pixel_json),
                "--side-by-side", str(panel_png),
            ])
            vision_stdout = run_tool([
                args.py, str(HERE / "vision_semantics.py"),
                "--case", f"{spec['family']}-{case.split('-', 1)[1]}-{stem.rsplit('-', 1)[-1]}",
                "--baseline", str(baseline), "--candidate", str(candidate),
                "--out", str(vision_json), "--work-dir", str(work),
            ])
            pixel = json.loads(pixel_json.read_text())["metrics"]
            vision = json.loads(vision_json.read_text())
            cells[case]["ratios"][ratio] = {
                "candidate": str(candidate),
                "pixel_metrics": pixel,
                "side_by_side": str(panel_png),
                "vision_receipt": str(vision_json),
                "rubric": vision["rubric"],
                "vision_stdout": json.loads(vision_stdout),
            }

    # Flatten for the RESULT table: 8 verdicts (4 cases x 2 ratios).
    rows = []
    for case, cell in cells.items():
        for ratio, data in sorted(cell["ratios"].items()):
            p = data["pixel_metrics"]
            rub = data["rubric"]
            rows.append({
                "case": case,
                "ratio": float(ratio),
                "max_abs_diff": p["max_abs_diff"],
                "relerr_l2": p["relerr_l2"],
                "ssim": p["ssim"],
                "psnr_db": p["psnr_db"],
                "changed_pixels_pct": p["changed_pixels_pct"],
                "large_diff_ge32_pct": p["large_diff_pixels_pct_ge32"],
                "verdict": rub["verdict"],
                "failed_dimensions": rub["failed_dimensions"],
                "fp_distance": rub["evidence"]["subject"]["feature_print_official_distance"],
                "foreground_iou": rub["evidence"]["composition"]["foreground_mask_iou"],
                "saliency_pearson": rub["evidence"]["composition"]["saliency_map_pearson"],
                "hottest_window": rub["evidence"]["artifacts"]["hottest_window_mean_abs_diff"],
                "hf_ratio": rub["evidence"]["artifacts"]["high_frequency_energy_ratio"],
                "ssim_collapse": rub["evidence"]["collapse"]["ssim"],
                "aesthetics_delta": rub["evidence"]["collapse"]["aesthetics_score_delta"],
                "side_by_side": data["side_by_side"],
            })

    summary = {
        "schema_version": 1,
        "kind": "qwen-image21.step-cache.quality-review",
        "issue": "https://github.com/qhy991/EngineTailor/issues/195",
        "policy": "reviewed-tolerance-v1",
        "rubric_version": "semantic-five-dim-v1",
        "reviewer_limitation": ("worker model has no image input; verdicts rest on "
                                "Vision-objective evidence and calibrated pixel-diff "
                                "structure, not direct visual inspection. The owner "
                                "independently viewed and accepted the 512 r=0.25 pair."),
        "cells": cells,
        "rows": rows,
        "f1": {
            ratio: {
                "cases": [r["case"] for r in rows
                          if f"{r['ratio']:g}" == ratio],
                "all_pass": (bool([r for r in rows if f"{r['ratio']:g}" == ratio])
                             and all(r["verdict"] == "PASS" for r in rows
                                     if f"{r['ratio']:g}" == ratio)),
                "failures": [r["case"] for r in rows
                             if f"{r['ratio']:g}" == ratio
                             and r["verdict"] != "PASS"],
            }
            for ratio in RATIOS
        },
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Compact human-readable table (also the source for RESULT §5).
    print(f"{'case':26s} {'ratio':>5s} {'max|d|':>6s} {'relerr':>8s} {'SSIM':>7s} "
          f"{'PSNR':>6s} {'chg%':>6s} {'lg%':>6s} {'fp':>6s} {'fgIoU':>6s} {'hot':>6s} "
          f"{'HF':>6s} {'verdict':>7s} failed")
    for row in rows:
        print(f"{row['case']:26s} {row['ratio']:5.2f} {row['max_abs_diff']:6.0f} "
              f"{row['relerr_l2']:8.5f} {row['ssim']:7.4f} {row['psnr_db']:6.2f} "
              f"{row['changed_pixels_pct']:6.1f} {row['large_diff_ge32_pct']:6.3f} "
              f"{(row['fp_distance'] or 0):6.3f} {(row['foreground_iou'] or 0):6.3f} "
              f"{(row['hottest_window'] or 0):6.2f} {(row['hf_ratio'] or 0):6.3f} "
              f"{row['verdict']:>7s} {','.join(row['failed_dimensions']) or '-'}")
    print("\nF1:", json.dumps(summary["f1"], ensure_ascii=False))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

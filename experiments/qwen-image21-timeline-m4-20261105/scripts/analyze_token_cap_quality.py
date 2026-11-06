#!/usr/bin/env python3
"""reviewed-tolerance-v1 quality review for the #200 round-12 token-cap lever.

Same apparatus as the step-cache experiment's ``analyze_quality.py`` (pixel
``compare_quality.py`` + Vision ``vision_semantics.py``, frozen
semantic-five-dim-v1 rubric), but the candidate cells are the token-cap=512
arms and the baselines are the frozen stock references.  The A007 prompts are
all well under the 512-token cap, so they are expected to be bit-exact — that
is the "no regression" control, not evidence about the long-zh semantics.
The long-zh case is reviewed separately against its stock arm.

Usage::

    PY=/tmp/qwenane313/bin/python analyze_token_cap_quality.py \
        [--caps-runs DIR] [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # timeline experiment root
SCRIPTS = HERE / "scripts"
STEP = HERE.parent / "qwen-image21-step-cache-20261106"
# Frozen stock references live in the step-cache experiment's worktree (their
# runs/ is gitignored; the checkout is a sibling worktree on this host).
STEP_RUNS = Path("/Users/haiyan-mini/src/EngineTailor/step-cache-teacache-20b3a71e1ad2"
                 "/experiments/qwen-image21-step-cache-20261106/runs")
FROZEN = STEP_RUNS / "frozen-reference"

# case -> (family, frozen stock baseline, token-cap candidate path)
CELLS = {
    "composition-en-512x512": {
        "family": "composition",
        "baseline": str(FROZEN / "stock-composition-en-512x512.png"),
        "candidate": str(HERE / "runs" / "round12" / "cap512-comp512-40step" / "image.png"),
    },
    "composition-en-1024x576": {
        "family": "composition",
        "baseline": str(FROZEN / "stock-composition-en-1024x576.png"),
        "candidate": str(HERE / "runs" / "round12" / "cap512-comp1024-40step" / "image.png"),
    },
    "poster-zh-512x512": {
        "family": "poster",
        "baseline": str(FROZEN / "stock-poster-zh-512x512.png"),
        "candidate": str(HERE / "runs" / "round12" / "cap512-poster512-40step" / "image.png"),
    },
    "poster-zh-1024x576": {
        "family": "poster",
        "baseline": str(FROZEN / "stock-poster-zh-1024x576.png"),
        "candidate": str(HERE / "runs" / "round12" / "cap512-poster1024-40step" / "image.png"),
    },
}


def run_tool(command: list[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(
            f"tool failed ({done.returncode}): {' '.join(command)}\n"
            f"stdout:\n{done.stdout[-2000:]}\nstderr:\n{done.stderr[-2000:]}")
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--py", default=sys.executable)
    args = parser.parse_args(argv)

    out_path = (args.out or (HERE / "runs" / "round12" / "token-cap-QUALITY.json")).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / "vision_work"
    work.mkdir(parents=True, exist_ok=True)

    cells: dict[str, dict] = {}
    rows = []
    for case, spec in CELLS.items():
        baseline = Path(spec["baseline"])
        candidate = Path(spec["candidate"])
        if not baseline.is_file():
            raise FileNotFoundError(f"baseline missing for {case}: {baseline}")
        if not candidate.is_file():
            raise FileNotFoundError(f"token-cap candidate missing for {case}: {candidate}")
        stem = f"{case}-cap512"
        pixel_json = out_path.parent / f"pixel-{stem}.json"
        panel_png = out_path.parent / f"panel-{stem}.png"
        vision_json = out_path.parent / f"vision-{stem}.json"

        run_tool([args.py, str(STEP / "compare_quality.py"),
                  "--baseline", str(baseline), "--candidate", str(candidate),
                  "--case", stem, "--out", str(pixel_json),
                  "--side-by-side", str(panel_png)])
        vision_stdout = run_tool([args.py, str(STEP / "vision_semantics.py"),
                                  "--case", f"{spec['family']}-{case.split('-', 1)[1]}-cap512",
                                  "--baseline", str(baseline), "--candidate", str(candidate),
                                  "--out", str(vision_json), "--work-dir", str(work),
                                  # Prebuilt Swift binary lives in the step-cache worktree.
                                  "--bin", str(STEP_RUNS.parent / "vision_semantics")])
        pixel = json.loads(pixel_json.read_text())["metrics"]
        vision = json.loads(vision_json.read_text())
        rub = vision["rubric"]
        cells[case] = {
            "family": spec["family"],
            "baseline": str(baseline),
            "candidate": str(candidate),
            "pixel_metrics": pixel,
            "side_by_side": str(panel_png),
            "rubric": rub,
            "vision_stdout": json.loads(vision_stdout),
        }
        rows.append({
            "case": case,
            "max_abs_diff": pixel["max_abs_diff"],
            "relerr_l2": pixel["relerr_l2"],
            "ssim": pixel["ssim"],
            "psnr_db": pixel["psnr_db"],
            "changed_pixels_pct": pixel["changed_pixels_pct"],
            "large_diff_ge32_pct": pixel["large_diff_pixels_pct_ge32"],
            "verdict": rub["verdict"],
            "failed_dimensions": rub["failed_dimensions"],
        })

    summary = {
        "schema_version": 1,
        "kind": "qwen-image21.round12.token-cap.quality-review",
        "issue": "https://github.com/qhy991/EngineTailor/issues/200",
        "policy": "reviewed-tolerance-v1",
        "rubric_version": "semantic-five-dim-v1",
        "lever": "token-cap=512 (LanguageTokenizer.max_length 2048 -> 512)",
        "note": ("A007 prompts are all <512 tokens, so these four cells are "
                 "expected bit-exact and only prove no regression on the short "
                 "suite; long-zh semantics are reviewed separately."),
        "cells": cells,
        "rows": rows,
        "all_pass": all(r["verdict"] == "PASS" for r in rows),
        "failures": [r["case"] for r in rows if r["verdict"] != "PASS"],
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(f"{'case':26s} {'max|d|':>6s} {'relerr':>8s} {'SSIM':>7s} {'PSNR':>6s} "
          f"{'chg%':>6s} {'lg%':>6s} {'verdict':>7s} failed")
    for row in rows:
        # PSNR is undefined (None) when the images are bit-identical.
        psnr = "inf" if row["psnr_db"] is None else f"{row['psnr_db']:6.2f}"
        print(f"{row['case']:26s} {row['max_abs_diff']:6.0f} {row['relerr_l2']:8.5f} "
              f"{row['ssim']:7.4f} {psnr:>6s} "
              f"{row['changed_pixels_pct']:6.1f} {row['large_diff_ge32_pct']:6.3f} "
              f"{row['verdict']:>7s} {','.join(row['failed_dimensions']) or '-'}")
    print("all_pass:", summary["all_pass"], "wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

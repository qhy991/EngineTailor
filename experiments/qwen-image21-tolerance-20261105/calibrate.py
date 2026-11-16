#!/usr/bin/env python3
"""Produce negative-control separation evidence for the reviewed tolerance bar.

CPU-only.  Each stock image is compared with itself and with a small set of
known-good/bad transformations.  The ``must_fail`` controls must be rejected by
the per-case thresholds in the target protocol; otherwise the tolerance bar is
vacuous.  Run from the repository root after the four stock runs exist.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter


HERE = Path(__file__).resolve().parent
FC25_REL = Path("targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25")
CASES = (
    ("composition-en-512x512", "stock-512-1"),
    ("poster-zh-512x512", "stock-poster-512-tol1"),
    ("composition-en-1024x576", "stock-1024x576-tol1"),
    ("poster-zh-1024x576", "stock-poster-1024x576-tol1"),
)
CONTEXT_CONTROLS = ("blur0.5", "jpeg90")


def repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / FC25_REL / "protocol.json").is_file():
            return candidate
    raise SystemExit("cannot locate repository root with the fc25 protocol")


def load_tolerance(root: Path):
    sys.path.insert(0, str(root / FC25_REL))
    import tolerance
    return tolerance


def controls(values: np.ndarray) -> dict[str, np.ndarray]:
    height, width = values.shape[:2]
    shifted = np.zeros_like(values)
    shifted[:, : width - 1, :] = values[:, 1:, :]
    blurred_half = np.asarray(
        Image.fromarray(values).filter(ImageFilter.GaussianBlur(0.5))
    )
    blurred_one = np.asarray(
        Image.fromarray(values).filter(ImageFilter.GaussianBlur(1.0))
    )
    jpeg = BytesIO()
    Image.fromarray(values).save(jpeg, format="JPEG", quality=90)
    jpeg.seek(0)
    jpeg_values = np.asarray(Image.open(jpeg).convert("RGB"))
    swapped = values[:, :, [1, 2, 0]]
    return {
        "exact": values,
        "shift1px": shifted,
        "blur0.5": blurred_half,
        "blur1": blurred_one,
        "jpeg90": jpeg_values,
        "channel_swap": swapped,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=HERE / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "evidence/CALIBRATION.json")
    args = parser.parse_args(argv)

    root = repo_root(HERE)
    tolerance = load_tolerance(root)
    protocol = tolerance.load_protocol(root / FC25_REL / "protocol.json")
    must_fail = set(protocol["quality"]["calibration"]["must_fail_controls"])
    rows = []
    for case_id, run_label in CASES:
        case = next(row for row in protocol["cases"] if row["id"] == case_id)
        reference_dir = args.runs_root / run_label
        reference_receipt = json.loads((reference_dir / "receipt.json").read_text())
        with Image.open(reference_dir / "image.png") as image:
            values = np.asarray(image.convert("RGB"))
        thresholds = dict(protocol["quality"]["thresholds"][case_id])
        control_rows = {}
        for name, transformed in controls(values).items():
            metrics = tolerance.image_metrics(values, transformed)
            checks, passed = tolerance.evaluate(metrics, thresholds)
            control_rows[name] = {
                "metrics": metrics,
                "checks": checks,
                "passed": passed,
                "role": (
                    "known_answer" if name == "exact"
                    else "must_fail" if name in must_fail
                    else "context"
                ),
            }
        rows.append({
            "case_id": case_id,
            "stock_run": str(reference_dir.resolve()),
            "stock_rgb_sha256": reference_receipt["rgb_sha256"],
            "stock_image_sha256": reference_receipt["image_sha256"],
            "thresholds": thresholds,
            "controls": control_rows,
            "known_answer_passed": control_rows["exact"]["passed"],
            "all_must_fail_rejected": all(
                not control_rows[name]["passed"]
                for name in must_fail
                if name in control_rows
            ),
        })

    result = {
        "schema_version": 1,
        "kind": "qwen-image21.image-tolerance-calibration",
        "policy": tolerance.TOLERANCE_POLICY,
        "known_answer": protocol["quality"]["calibration"]["known_answer"],
        "must_fail_controls": sorted(must_fail),
        "context_controls": list(CONTEXT_CONTROLS),
        "cases": rows,
        "all_known_answers_pass": all(row["known_answer_passed"] for row in rows),
        "all_must_fail_rejected": all(row["all_must_fail_rejected"] for row in rows),
    }
    tolerance.write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["all_known_answers_pass"] and result["all_must_fail_rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

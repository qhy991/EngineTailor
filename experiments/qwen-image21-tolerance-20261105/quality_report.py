#!/usr/bin/env python3
"""Evaluate A007's four quality cases with the reviewed tolerance protocol.

CPU-only; it never loads a model.  The four stock/ANE run pairs must already
exist under ``--runs-root``.  Each comparison receipt is written under
``evidence/tolerance/`` and a summary binds the protocol, calibration and raw
receipt hashes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
FC25_REL = Path("targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25")
CASES = (
    ("composition-en-512x512", "stock-512-1", "ane-composition-512-tol1"),
    ("poster-zh-512x512", "stock-poster-512-tol1", "ane-poster-512-tol1"),
    ("composition-en-1024x576", "stock-1024x576-tol1", "ane-composition-1024x576-tol1"),
    ("poster-zh-1024x576", "stock-poster-1024x576-tol1", "ane-poster-1024x576-tol1"),
)
FROZEN = {
    "composition-en-512x512": "reference/512x512.png",
    "composition-en-1024x576": "reference/1024x576.png",
}


def repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / FC25_REL / "protocol.json").is_file():
            return candidate
    raise SystemExit("cannot locate repository root with the fc25 protocol")


def rgb_bytes(path: Path) -> tuple[tuple[int, int], bytes]:
    with Image.open(path) as image:
        return image.size, image.convert("RGB").tobytes()


def resource_row(path: Path) -> dict:
    receipt = json.loads((path / "receipt.json").read_text())
    return {
        "mlx_peak_bytes": receipt.get("mlx_peak_bytes"),
        "max_rss_bytes": receipt.get("max_rss_bytes"),
        "swap_mb_before": receipt.get("swap_mb_before"),
        "swap_mb_after": receipt.get("swap_mb_after"),
        "swap_delta_mb": (
            receipt.get("swap_mb_after") - receipt.get("swap_mb_before")
            if receipt.get("swap_mb_before") is not None and receipt.get("swap_mb_after") is not None
            else None
        ),
        "process_seconds": receipt.get("process_seconds"),
        "generate_seconds": receipt.get("generate_seconds"),
        "image_sha256": receipt.get("image_sha256"),
        "rgb_sha256": receipt.get("rgb_sha256"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=HERE / "runs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "evidence/tolerance")
    parser.add_argument("--copy-images", action="store_true")
    args = parser.parse_args(argv)

    root = repo_root(HERE)
    fc25 = root / FC25_REL
    sys_path = str(fc25)
    import sys
    sys.path.insert(0, sys_path)
    import tolerance

    protocol_path = fc25 / "protocol.json"
    tolerance.load_protocol(protocol_path)  # refuse a malformed protocol up front
    frozen_checks = {}
    for case_id, frozen_relative in FROZEN.items():
        frozen = fc25 / frozen_relative
        stock_label = next(stock for cid, stock, _ in CASES if cid == case_id)
        stock_image = args.runs_root / stock_label / "image.png"
        equal = rgb_bytes(stock_image) == rgb_bytes(frozen)
        frozen_checks[case_id] = {
            "stock_run": str(stock_image.resolve()),
            "stock_image_sha256": tolerance.file_sha256(stock_image),
            "frozen_reference": str(frozen.resolve()),
            "frozen_sha256": tolerance.file_sha256(frozen),
            "rgb_equal": equal,
        }
        if not equal:
            raise SystemExit(f"stock reference does not reproduce the frozen PNG: {case_id}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    resource_rows = {}
    for case_id, stock_label, ane_label in CASES:
        reference = args.runs_root / stock_label
        candidate = args.runs_root / ane_label
        receipt_path = args.output_dir / f"{case_id}.json"
        receipt = tolerance.compare(reference, candidate, case_id, tolerance.TOLERANCE_POLICY,
                                     protocol_path=protocol_path)
        receipt["reference_run"].update({"label": stock_label,
                                          "receipt": str((reference / "receipt.json").resolve())})
        # candidate_run["frontier"] is already the run's own record of what it
        # installed (path, digest, install time).  Do not overwrite it with a
        # name from the protocol: the run is the witness, the protocol is not.
        receipt["candidate_run"].update({
            "label": ane_label,
            "receipt": str((candidate / "receipt.json").resolve()),
        })
        receipt["frozen_reference_check"] = frozen_checks.get(case_id)
        tolerance.write_json(receipt_path, receipt)
        if args.copy_images:
            for role, run in (("stock", reference), ("ane", candidate)):
                source = run / "image.png"
                destination = args.output_dir / f"{role}-{case_id}.png"
                destination.write_bytes(source.read_bytes())
        metrics, verdict = receipt["metrics"], receipt["verdict"]
        rows.append({
            "case": case_id,
            "psnr_db": metrics["psnr_db"],
            "ssim": metrics["ssim"],
            "changed_fraction": metrics["changed_fraction"],
            "abs_diff_ge_32_fraction": metrics["abs_diff_ge_32_fraction"],
            "passed": verdict["passed"],
            "checks": verdict["checks"],
            "receipt": str(receipt_path.resolve()),
            "stock_rgb_sha256": receipt["reference_run"]["rgb_sha256"],
            "ane_rgb_sha256": receipt["candidate_run"]["rgb_sha256"],
        })
        resource_rows[case_id] = {
            "stock": resource_row(reference),
            "ane": resource_row(candidate),
        }

    summary = {
        "kind": "qwen-image21.image-quality-cases",
        "policy": tolerance.TOLERANCE_POLICY,
        "frozen_reference_checks": frozen_checks,
        "cases": rows,
        "resource_rows": resource_rows,
        "all_passed": all(row["passed"] for row in rows),
    }
    tolerance.write_json(args.output_dir / "SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

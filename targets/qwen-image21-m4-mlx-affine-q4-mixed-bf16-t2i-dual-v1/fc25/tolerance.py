"""Reviewed image-tolerance protocol for the qwen-image21 fc25 snapshot.

The registered ``collector.compare_cases`` remains the exact-no-drift authority
for the gate and frozen-reference qualification.  This module evaluates an
owner-approved approximate candidate against a stock image using the per-case
thresholds in ``protocol.json``.  It is deliberately a separate policy: a
tolerance PASS is research admission, not a replacement for the exact gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "protocol.json"
EXACT_POLICY = "exact-no-drift-v1"
TOLERANCE_POLICY = "reviewed-tolerance-v1"
SUPPORTED_POLICIES = {EXACT_POLICY, TOLERANCE_POLICY}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    path = Path(path)
    protocol = json.loads(path.read_text())
    quality = protocol.get("quality")
    if not isinstance(quality, dict):
        raise ValueError("protocol has no quality section")
    strategies = quality.get("strategies", {})
    if EXACT_POLICY not in strategies or TOLERANCE_POLICY not in strategies:
        raise ValueError("protocol must declare both exact and tolerance strategies")
    if strategies[TOLERANCE_POLICY].get("status") != "reviewed":
        raise ValueError("tolerance strategy is not marked reviewed")
    thresholds = quality.get("thresholds", {})
    case_ids = [case["id"] for case in protocol.get("cases", [])]
    if (
        not case_ids
        or len(case_ids) != len(set(case_ids))
        or set(case_ids) != set(thresholds)
    ):
        raise ValueError("quality thresholds must cover every protocol case exactly")
    for case_id, row in thresholds.items():
        required = {
            "min_psnr_db", "min_ssim", "max_changed_fraction",
            "max_abs_diff_ge_32_fraction",
        }
        if not required <= row.keys():
            raise ValueError(f"quality threshold is incomplete: {case_id}")
        if row["min_psnr_db"] < 0 or not 0.0 <= row["min_ssim"] <= 1.0:
            raise ValueError(f"quality threshold is out of range: {case_id}")
        if not 0.0 <= row["max_changed_fraction"] <= 1.0:
            raise ValueError(f"changed-fraction limit is out of range: {case_id}")
        if not 0.0 <= row["max_abs_diff_ge_32_fraction"] <= 1.0:
            raise ValueError(f"large-difference limit is out of range: {case_id}")
    return protocol


def _case(protocol: dict, case_id: str) -> dict:
    for row in protocol["cases"]:
        if row["id"] == case_id:
            return row
    raise ValueError(f"unknown image case: {case_id}")


def _thresholds(protocol: dict, case_id: str) -> dict:
    _case(protocol, case_id)
    return dict(protocol["quality"]["thresholds"][case_id])


def _gaussian_kernel1d(sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(positions * positions) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _separable_filter(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Reflect-padded separable convolution for one 2-D plane."""
    radius = kernel.size // 2
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.size, axis=1)
    horizontal = np.tensordot(windows, kernel, axes=([2], [0]))
    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.size, axis=0)
    return np.tensordot(windows, kernel, axes=([2], [0]))


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Mean RGB SSIM with the standard 11x11, sigma=1.5 Gaussian window."""
    if reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("SSIM requires matching HxWx3 images")
    left = reference.astype(np.float64)
    right = candidate.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kernel = _gaussian_kernel1d()
    channel_scores = []
    for channel in range(3):
        x = left[:, :, channel]
        y = right[:, :, channel]
        mean_x = _separable_filter(x, kernel)
        mean_y = _separable_filter(y, kernel)
        mean_x2 = mean_x * mean_x
        mean_y2 = mean_y * mean_y
        mean_xy = mean_x * mean_y
        variance_x = _separable_filter(x * x, kernel) - mean_x2
        variance_y = _separable_filter(y * y, kernel) - mean_y2
        covariance_xy = _separable_filter(x * y, kernel) - mean_xy
        score = ((2.0 * mean_xy + c1) * (2.0 * covariance_xy + c2)) / (
            (mean_x2 + mean_y2 + c1) * (variance_x + variance_y + c2)
        )
        channel_scores.append(float(score.mean()))
    return float(np.mean(channel_scores))


def image_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape:
        raise ValueError(f"image shapes differ: {reference.shape} vs {candidate.shape}")
    if reference.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError("tolerance metrics require uint8 RGB images")
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    absolute = np.abs(difference)
    mse = float((difference * difference).mean())
    changed = np.any(reference != candidate, axis=-1)
    large = absolute.max(axis=-1) >= 32.0
    return {
        "psnr_db": None if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse),
        "ssim": ssim(reference, candidate),
        "changed_fraction": float(changed.mean()),
        "mean_abs": float(absolute.mean()),
        "max_abs": float(absolute.max()),
        "abs_diff_ge_32_fraction": float(large.mean()),
        "pixels_equal": bool(np.array_equal(reference, candidate)),
    }


def evaluate(metrics: dict, thresholds: dict) -> tuple[dict, bool]:
    """Apply the four tolerance guards to a metrics row."""
    psnr = metrics["psnr_db"]
    checks = {
        "psnr_db": {
            "value": psnr,
            "min": thresholds["min_psnr_db"],
            "passed": metrics["pixels_equal"] or (psnr is not None and psnr >= thresholds["min_psnr_db"]),
        },
        "ssim": {
            "value": metrics["ssim"],
            "min": thresholds["min_ssim"],
            "passed": metrics["ssim"] >= thresholds["min_ssim"],
        },
        "changed_fraction": {
            "value": metrics["changed_fraction"],
            "max": thresholds["max_changed_fraction"],
            "passed": metrics["changed_fraction"] <= thresholds["max_changed_fraction"],
        },
        "abs_diff_ge_32_fraction": {
            "value": metrics["abs_diff_ge_32_fraction"],
            "max": thresholds["max_abs_diff_ge_32_fraction"],
            "passed": metrics["abs_diff_ge_32_fraction"] <= thresholds["max_abs_diff_ge_32_fraction"],
        },
    }
    return checks, all(row["passed"] for row in checks.values())


def _receipt(directory: Path) -> dict:
    path = Path(directory) / "receipt.json"
    if not path.is_file():
        raise ValueError(f"missing receipt: {path}")
    receipt = json.loads(path.read_text())
    if receipt.get("status") != "complete":
        raise ValueError(f"image run is not complete: {path}")
    if not str(receipt.get("kind", "")).startswith("qwen-image21."):
        raise ValueError(f"unrecognized image receipt kind: {path}")
    return receipt


def _expected_settings(protocol: dict, case: dict) -> dict:
    settings = protocol["settings"]
    return {
        "steps": settings["num_inference_steps"],
        "guidance": settings["guidance"],
        "scheduler": settings["scheduler"],
        "low_ram": settings["low_ram"],
        "seed": case["seed"],
        "width": case["width"],
        "height": case["height"],
    }


def _read_rgb(directory: Path, receipt: dict, expected_shape: tuple[int, int, int]) -> np.ndarray:
    directory = Path(directory)
    image_path = directory / "image.png"
    if image_path.is_file():
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if file_sha256(image_path) != receipt.get("image_sha256"):
            raise ValueError(f"image hash differs: {image_path}")
    else:
        array_path = directory / "rgb.npy"
        if not array_path.is_file():
            raise ValueError(f"image run has neither image.png nor rgb.npy: {directory}")
        rgb = np.load(array_path, allow_pickle=False)
    if rgb.dtype != np.uint8 or rgb.shape != expected_shape:
        raise ValueError(f"decoded image differs from expected shape/dtype: {rgb.shape} {rgb.dtype}")
    if list(rgb.shape) != receipt.get("shape"):
        raise ValueError("decoded image differs from receipt shape")
    rgb_digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    if rgb_digest != receipt.get("rgb_sha256"):
        raise ValueError("decoded RGB differs from receipt rgb hash")
    return rgb


def _validate_run(
    directory: Path,
    receipt: dict,
    *,
    protocol: dict,
    case: dict,
    role: str,
) -> np.ndarray:
    case_id = case["id"]
    if receipt.get("case") != case_id:
        raise ValueError(f"{role} run is for another case")
    if receipt.get("settings") != _expected_settings(protocol, case):
        raise ValueError(f"{role} run settings differ from the frozen workload")
    if Path(str(receipt.get("snapshot", ""))).name != protocol["model_revision"]:
        raise ValueError(f"{role} run does not use the pinned model revision")
    expected_arm = "stock" if role == "reference" else "ane"
    if receipt.get("arm") != expected_arm:
        raise ValueError(f"{role} run arm must be {expected_arm}")
    if role == "reference" and receipt.get("frontier") is not None:
        raise ValueError("stock reference must not install an ANE frontier")
    # No check that the candidate is a particular frontier. Which frontier ran
    # is provenance, and this gate does not judge provenance -- it judges the
    # numeric tolerance of two images. The run still records frontier.path and
    # frontier.sha256 about itself, which a reader can audit; the commit and PR
    # that produced that frontier live in the run archive and the PR body.
    expected_shape = (case["height"], case["width"], 3)
    return _read_rgb(directory, receipt, expected_shape)


def compare(
    reference: Path,
    candidate: Path,
    case_id: str,
    policy: str = TOLERANCE_POLICY,
    *,
    protocol_path: Path = PROTOCOL_PATH,
) -> dict:
    """Compare one stock reference run with one candidate run."""
    if policy not in SUPPORTED_POLICIES:
        raise ValueError(f"unsupported quality policy: {policy}")
    protocol_path = Path(protocol_path)
    protocol = load_protocol(protocol_path)
    case = _case(protocol, case_id)
    reference, candidate = Path(reference), Path(candidate)
    reference_receipt, candidate_receipt = _receipt(reference), _receipt(candidate)
    reference_rgb = _validate_run(
        reference, reference_receipt, protocol=protocol, case=case, role="reference"
    )
    candidate_rgb = _validate_run(
        candidate, candidate_receipt, protocol=protocol, case=case, role="candidate"
    )
    metrics = image_metrics(reference_rgb, candidate_rgb)
    thresholds = _thresholds(protocol, case_id)
    checks, tolerance_passed = evaluate(metrics, thresholds)
    if policy == EXACT_POLICY:
        for row in checks.values():
            row["passed"] = metrics["pixels_equal"]
        passed = metrics["pixels_equal"]
    else:
        passed = tolerance_passed
    return {
        "schema_version": 1,
        "kind": "qwen-image21.image-tolerance-comparison",
        "policy": policy,
        "case_id": case_id,
        "passed": passed,
        "image_pixels_equal": metrics["pixels_equal"],
        "thresholds": thresholds,
        "metrics": metrics,
        "verdict": {"passed": passed, "checks": checks},
        "strategy_review": protocol["quality"]["strategies"][policy],
        "reference_run": {"arm": reference_receipt["arm"], "case": reference_receipt["case"],
                           "rgb_sha256": reference_receipt["rgb_sha256"]},
        "candidate_run": {"arm": candidate_receipt["arm"], "case": candidate_receipt["case"],
                           "rgb_sha256": candidate_receipt["rgb_sha256"],
                           "frontier": candidate_receipt.get("frontier")},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--policy", choices=sorted(SUPPORTED_POLICIES), default=TOLERANCE_POLICY)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    args = parser.parse_args(argv)
    try:
        result = compare(args.reference, args.candidate, args.case_id, args.policy,
                         protocol_path=args.protocol)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"tolerance comparison refused: {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

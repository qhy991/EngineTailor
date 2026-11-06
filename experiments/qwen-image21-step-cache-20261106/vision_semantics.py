#!/usr/bin/env python3
"""Compare Vision-axis semantic evidence for a stock/candidate image pair.

The worker model in this session has no image input (``read_image`` reports
``model "naive-n0.5-flash" does not declare image input``), so #195's per-case
semantic review cannot be a direct visual inspection.  This wrapper runs the
Swift ``vision_semantics`` tool on both arms and compares the strongest
objective signals Vision exposes for the dimensions the owner ruling names:

* **文字 (text)**: OCR lines, full-string normalized equality, per-line
  normalized equality matched by bounding-box IoU.
* **主体 (subject)**: ImageNet classification top-k overlap and whether the
  case's expected subject labels survive in both arms.
* **构图 (composition)**: foreground-mask IoU/coverage and saliency-map
  Pearson correlation + salient-object box overlap.
* **崩坏 / 伪影 (collapse / artifacts)**: pixel diff concentration (top-1% of
  pixels' share of squared-diff energy, hottest 32x32 mean-|Δ| window) and the
  candidate/baseline Laplacian-energy ratio -- a localized artifact concentrates
  diff energy and raises high-frequency energy, whereas tolerance noise is
  diffuse.

Pure CPU; never part of a timed measurement.  The compiled Swift binary is a
local build artifact (``build`` command in the experiment README).

Example::

    python vision_semantics.py --case poster-zh-512x512-sc025 \\
      --baseline runs/quality-poster-512-off/image.png \\
      --candidate runs/quality-poster-512-sc025/image.png \\
      --out runs/comparison/poster-zh-512x512-sc025-vision.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Same pixel-metric implementation the labelled-panel tool uses, so the
# semantic receipt's numeric evidence and compare_quality.py's panels agree.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_quality import compute_metrics as _compute_metrics  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_BIN = HERE / "vision_semantics"

# Expected subject labels for the two A007 prompt families (ImageNet stems).
KEYWORDS = {
    "composition-en": ["cup", "mug", "coffee"],
    "poster-zh": ["cup", "mug", "coffee", "espresso"],
}
# Text the prompts explicitly require (poster-zh: top “今日咖啡”, bottom “COFFEE”;
# composition-en requests no text).  Used to distinguish a candidate regression
# from a case where both arms would equally miss required text.
REQUIRED_TEXT = {
    "poster-zh": ["今日咖啡", "COFFEE"],
    "composition-en": [],
}
PUNCTUATION = re.compile(r"[\W_]+", flags=re.UNICODE)

# Frozen reviewed-tolerance-v1 rubric (#195).  Thresholds were calibrated on
# the frozen A007 composition 512x512 stock plus six perturbation controls
# (near-invisible +/-1 LSB noise, 1-px shift, mild blur sigma=0.4, blur-1,
# JPEG-q70, 2x downsample) and one semantic negative control (poster vs
# composition) -- see evidence/SEMANTIC_CALIBRATION.json.  Frozen before the
# first valid candidate arm so the verdict cannot be tuned to the result.
RUBRIC = {
    "text": {
        "ocr_full_normalized_equal": True,
        "ocr_lines_all_equal": True,
        "candidate_required_text_all_present": True,
    },
    "subject": {"feature_print_official_distance_max": 0.25},
    "composition": {"foreground_mask_iou_min": 0.85,
                    "saliency_map_pearson_min": 0.90},
    "artifacts": {"hottest_32x32_mean_abs_diff_max": 8.0,
                  "high_frequency_energy_ratio_min": 0.60,
                  "high_frequency_energy_ratio_max": 1.40},
    "collapse": {"ssim_min": 0.90,
                 "aesthetics_score_delta_min": -0.08,
                 "utility_flip_to_true_forbidden": True},
}


def normalize_text(text: str) -> str:
    """Case-fold, drop whitespace and punctuation; CJK is a word character."""
    return PUNCTUATION.sub("", text).casefold()


def bbox_iou(a: dict, b: dict) -> float:
    ax0, ay0 = a["x"], a["y_top_left"]
    bx0, by0 = b["x"], b["y_top_left"]
    ax1, ay1 = ax0 + a["w"], ay0 + a["h"]
    bx1, by1 = bx0 + b["w"], by0 + b["h"]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0.0 else 0.0


def run_vision(binary: Path, image: Path, work: Path, stem: str,
               reference: Path | None = None) -> dict:
    json_path = work / f"{stem}.json"
    mask_path = work / f"{stem}-mask.png"
    saliency_path = work / f"{stem}-saliency.png"
    command = [str(binary), "--image", str(image), "--out", str(json_path),
               "--mask-out", str(mask_path), "--saliency-out", str(saliency_path)]
    if reference is not None:
        command += ["--reference", str(reference)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}): "
                           f"{result.stderr.strip()}")
    payload = json.loads(json_path.read_text())
    payload["_mask_path"] = str(mask_path) if mask_path.exists() else None
    payload["_saliency_path"] = str(saliency_path) if saliency_path.exists() else None
    return payload


def compare_ocr(base: dict, cand: dict) -> dict:
    base_lines = [str(row["text"]) for row in base.get("ocr", [])]
    cand_lines = [str(row["text"]) for row in cand.get("ocr", [])]
    base_norm = normalize_text("".join(base_lines))
    cand_norm = normalize_text("".join(cand_lines))

    # Greedy one-to-one line matching by bbox IoU (order is usually the same,
    # but OCR may merge/split lines; IoU matching is robust to that).
    matched: list[dict] = []
    used: set[int] = set()
    for base_row in base.get("ocr", []):
        best_index, best_iou = -1, 0.35
        for index, cand_row in enumerate(cand.get("ocr", [])):
            if index in used:
                continue
            iou = bbox_iou(base_row["bbox"], cand_row["bbox"])
            if iou > best_iou:
                best_index, best_iou = index, iou
        if best_index >= 0:
            used.add(best_index)
            cand_row = cand["ocr"][best_index]
            matched.append({
                "baseline_text": base_row["text"],
                "candidate_text": cand_row["text"],
                "bbox_iou": round(best_iou, 4),
                "normalized_equal": (normalize_text(str(base_row["text"]))
                                     == normalize_text(str(cand_row["text"]))),
            })
    unmatched_base = len(base_lines) - len(matched)
    unmatched_cand = len(cand_lines) - len(matched)
    line_equal = all(row["normalized_equal"] for row in matched) \
        and unmatched_base == 0 and unmatched_cand == 0
    return {
        "baseline_lines": base_lines,
        "candidate_lines": cand_lines,
        "baseline_normalized": base_norm,
        "candidate_normalized": cand_norm,
        "full_normalized_equal": base_norm == cand_norm,
        "line_matches": matched,
        "unmatched_baseline_lines": unmatched_base,
        "unmatched_candidate_lines": unmatched_cand,
        "lines_all_equal": line_equal,
        "baseline_error": base.get("ocr_error"),
        "candidate_error": cand.get("ocr_error"),
    }


def compare_classifications(base: dict, cand: dict, keywords: list[str]) -> dict:
    base_ids = [str(row["identifier"]) for row in base.get("classifications", [])]
    cand_ids = [str(row["identifier"]) for row in cand.get("classifications", [])]
    base_top5, cand_top5 = set(base_ids[:5]), set(cand_ids[:5])
    union5 = base_top5 | cand_top5
    base_subject = sorted({word for word in keywords
                           if any(word in label for label in base_ids)})
    cand_subject = sorted({word for word in keywords
                           if any(word in label for label in cand_ids)})
    return {
        "baseline_top10": base_ids,
        "candidate_top10": cand_ids,
        "baseline_top5": sorted(base_top5),
        "candidate_top5": sorted(cand_top5),
        "top5_jaccard": round(len(base_top5 & cand_top5) / len(union5), 4)
        if union5 else None,
        "top10_overlap_count": len(set(base_ids) & set(cand_ids)),
        "expected_keywords": keywords,
        "baseline_keywords_present": base_subject,
        "candidate_keywords_present": cand_subject,
        # Vacuous when the ImageNet vocabulary carries no expected keyword in
        # the baseline (the composition stock labels are structure/wood/tableware);
        # the feature-print distance is then the primary subject axis.
        "keywords_preserved": (base_subject == cand_subject),
        "keyword_evidence_available": bool(base_subject),
        "baseline_error": base.get("classification_error"),
        "candidate_error": cand.get("classification_error"),
    }


def compare_feature_print(base: dict, cand: dict) -> dict:
    """Deep semantic embedding distance (primary 主体 axis).

    ``official_distance`` is Vision's own ``computeDistance`` between the
    candidate and the baseline feature prints (the Swift tool reports it when
    invoked with ``--reference``).  The Python L2/cosine values decode the
    dumped vectors and independently cross-check it; on unit-norm prints the
    three agree.
    """
    import base64

    base_fp = base.get("feature_print") or {}
    cand_fp = cand.get("feature_print") or {}

    def decode(fp: dict) -> np.ndarray | None:
        encoded = fp.get("data_base64")
        if not encoded:
            return None
        dtype = {"float32": "<f4", "float64": "<f8"}.get(str(fp.get("element_type")))
        if dtype is None:
            return None
        array = np.frombuffer(base64.b64decode(encoded), dtype=dtype).astype(np.float64)
        expected = int(fp.get("element_count", array.size))
        return array if array.size == expected else None

    left, right = decode(base_fp), decode(cand_fp)
    result: dict = {
        "available": bool(base_fp.get("available")) and bool(cand_fp.get("available")),
        "baseline_element_count": base_fp.get("element_count"),
        "candidate_element_count": cand_fp.get("element_count"),
        "baseline_element_type": base_fp.get("element_type"),
        "candidate_element_type": cand_fp.get("element_type"),
        "official_distance": cand_fp.get("distance_to_reference"),
        "official_distance_reference": cand_fp.get("reference"),
        "official_distance_error": cand_fp.get("distance_error"),
        "baseline_official_distance_self": base_fp.get("distance_to_reference"),
        "baseline_error": base.get("feature_print_error"),
        "candidate_error": cand.get("feature_print_error"),
    }
    if left is not None and right is not None and left.shape == right.shape:
        delta = left - right
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        result.update({
            "python_l2_distance": round(float(np.linalg.norm(delta)), 6),
            "python_cosine_distance": (round(1.0 - float(left @ right) / denominator, 6)
                                        if denominator > 0.0 else None),
            "elementwise_max_abs": round(float(np.abs(delta).max()), 6),
            "elements_changed": int(np.count_nonzero(delta)),
            "baseline_norm": round(float(np.linalg.norm(left)), 6),
            "candidate_norm": round(float(np.linalg.norm(right)), 6),
        })
    else:
        result.update({"python_l2_distance": None, "python_cosine_distance": None,
                       "decode_error": "cannot decode vectors or shape mismatch"})
    return result


def compare_aesthetics(base: dict, cand: dict) -> dict:
    """Overall aesthetic/failure score and utility label (崩坏 axis)."""
    baseline = base.get("aesthetics") or {}
    candidate = cand.get("aesthetics") or {}
    base_score = baseline.get("overall_score")
    cand_score = candidate.get("overall_score")
    both = bool(baseline.get("available")) and bool(candidate.get("available"))
    return {
        "available": both,
        "baseline_score": base_score,
        "candidate_score": cand_score,
        "score_delta": (round(cand_score - base_score, 6)
                        if both and isinstance(base_score, (int, float))
                        and isinstance(cand_score, (int, float)) else None),
        "baseline_is_utility": baseline.get("is_utility"),
        "candidate_is_utility": candidate.get("is_utility"),
        "utility_flip": (baseline.get("is_utility") != candidate.get("is_utility"))
        if both else None,
        "baseline_error": base.get("aesthetics_error"),
        "candidate_error": cand.get("aesthetics_error"),
    }


def required_text_check(vision: dict, required: list[str]) -> dict:
    """Whether an arm's OCR covers the text the prompt explicitly requests."""
    lines = [str(row["text"]) for row in vision.get("ocr", [])]
    joined = normalize_text("".join(lines))
    present = {text: normalize_text(text) in joined for text in required}
    return {
        "required": required,
        "present": present,
        "all_present": all(present.values()) if required else True,
        "lines": lines,
        "error": vision.get("ocr_error"),
    }


def load_binary_mask(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    return np.asarray(Image.open(path).convert("L")) >= 128


def compare_foreground(base: dict, cand: dict) -> dict:
    base_mask = load_binary_mask(base.get("_mask_path"))
    cand_mask = load_binary_mask(cand.get("_mask_path"))
    if base_mask is None or cand_mask is None:
        return {
            "available": False,
            "baseline_coverage": base.get("foreground", {}).get("coverage"),
            "candidate_coverage": cand.get("foreground", {}).get("coverage"),
            "iou": None,
            "baseline_error": base.get("foreground_error") or base.get("foreground", {}),
            "candidate_error": cand.get("foreground_error") or cand.get("foreground", {}),
        }
    intersection = int(np.logical_and(base_mask, cand_mask).sum())
    union = int(np.logical_or(base_mask, cand_mask).sum())
    return {
        "available": True,
        "baseline_coverage": round(float(base_mask.mean()), 6),
        "candidate_coverage": round(float(cand_mask.mean()), 6),
        "coverage_delta": round(float(cand_mask.mean() - base_mask.mean()), 6),
        "iou": round(intersection / union, 6) if union else None,
        "intersection_pixels": intersection,
        "union_pixels": union,
    }


def load_scalar_map(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    x, y = a.ravel(), b.ravel()
    if x.size != y.size or x.size == 0:
        return None
    if x.std() == 0.0 or y.std() == 0.0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 6)


def salient_box(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    x0 = min(row["x"] for row in rows)
    y0 = min(row["y_top_left"] for row in rows)
    x1 = max(row["x"] + row["w"] for row in rows)
    y1 = max(row["y_top_left"] + row["h"] for row in rows)
    return {"x": x0, "y_top_left": y0, "w": x1 - x0, "h": y1 - y0}


def compare_saliency(base: dict, cand: dict) -> dict:
    base_map = load_scalar_map(base.get("_saliency_path"))
    cand_map = load_scalar_map(cand.get("_saliency_path"))
    base_objects = base.get("saliency", {}).get("salient_objects", []) or []
    cand_objects = cand.get("saliency", {}).get("salient_objects", []) or []
    base_box, cand_box = salient_box(base_objects), salient_box(cand_objects)
    return {
        "available": base_map is not None and cand_map is not None,
        "map_pearson": pearson(base_map, cand_map) if base_map is not None
        and cand_map is not None else None,
        "baseline_salient_objects": len(base_objects),
        "candidate_salient_objects": len(cand_objects),
        "salient_box_iou": (round(bbox_iou(base_box, cand_box), 6)
                            if base_box and cand_box else None),
        "baseline_salient_box": base_box,
        "candidate_salient_box": cand_box,
        "baseline_error": base.get("saliency_error"),
        "candidate_error": cand.get("saliency_error"),
    }


def laplacian_energy(gray: np.ndarray) -> float:
    """Variance of the discrete Laplacian (artifact / high-frequency energy)."""
    image = gray.astype(np.float64)
    lap = (image[1:-1, :-2] + image[1:-1, 2:] - 4.0 * image[1:-1, 1:-1]
           + image[:-2, 1:-1] + image[2:, 1:-1])
    return float(lap.var())


def diff_structure(baseline: np.ndarray, candidate: np.ndarray,
                   window: int = 32) -> dict:
    """Detect *localized* differences (artifacts) vs diffuse tolerance noise."""
    a = baseline.astype(np.int16)
    b = candidate.astype(np.int16)
    per_pixel = np.abs(a - b).max(axis=2).astype(np.float64)
    squared = per_pixel * per_pixel
    total = float(squared.sum())
    flat = squared.ravel()
    count = flat.size
    top_count = max(1, int(round(0.01 * count)))
    top_share = (float(np.partition(flat, count - top_count)[count - top_count:].sum())
                 / total) if total > 0.0 else 0.0

    # Hottest NxN mean-|diff| window via an integral image.
    integral = np.zeros((per_pixel.shape[0] + 1, per_pixel.shape[1] + 1),
                        dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(per_pixel, axis=0), axis=1)
    h, w = per_pixel.shape
    win = min(window, h, w)
    summed = (integral[win:, win:] - integral[:-win, win:]
              - integral[win:, :-win] + integral[:-win, :-win])
    hottest = float((summed / float(win * win)).max()) if summed.size else 0.0

    base_gray = baseline.astype(np.float64).mean(axis=2)
    cand_gray = candidate.astype(np.float64).mean(axis=2)
    base_energy = laplacian_energy(base_gray)
    cand_energy = laplacian_energy(cand_gray)
    return {
        "diff_energy_top1pct_share": round(top_share, 6),
        "hottest_window_mean_abs_diff": round(hottest, 4),
        "window_size_px": win,
        "baseline_laplacian_variance": round(base_energy, 4),
        "candidate_laplacian_variance": round(cand_energy, 4),
        "high_frequency_energy_ratio": (round(cand_energy / base_energy, 6)
                                         if base_energy > 0.0 else None),
        "interpretation": "Diffuse tolerance noise spreads squared-diff energy "
                          "(low top-1% share, low hottest window); a localized "
                          "artifact concentrates it and usually raises the "
                          "candidate/baseline Laplacian-energy ratio.",
    }


def family_for_case(case: str) -> str:
    return "poster-zh" if "poster" in case else "composition-en"


def keywords_for_case(case: str) -> list[str]:
    return KEYWORDS[family_for_case(case)]


def required_text_for_case(case: str) -> list[str]:
    return REQUIRED_TEXT[family_for_case(case)]


def _at_least(value, floor: float) -> bool:
    """False when the evidence is missing (None), not when it is 0."""
    return value is not None and float(value) >= floor


def _at_most(value, ceiling: float) -> bool:
    return value is not None and float(value) <= ceiling


def evaluate_rubric(receipt: dict) -> dict:
    """Apply the frozen five-dimension rubric to one comparison receipt.

    Missing evidence counts as a failed dimension (the owner ruling: 不确定 =
    不通过), unless the dimension is explicitly vacuous for the case.
    """
    text = receipt["text"]
    text_ok = (
        text["full_normalized_equal"] is True
        and text["lines_all_equal"] is True
        and text["candidate_required_text"]["all_present"] is True
    )
    fp = receipt["feature_print"]["official_distance"]
    subject_ok = _at_most(fp, RUBRIC["subject"]["feature_print_official_distance_max"])

    foreground = receipt["composition"]["foreground"]["iou"]
    saliency = receipt["composition"]["saliency"]["map_pearson"]
    composition_ok = (
        _at_least(foreground, RUBRIC["composition"]["foreground_mask_iou_min"])
        and _at_least(saliency, RUBRIC["composition"]["saliency_map_pearson_min"])
    )

    hottest = receipt["artifact_structure"]["hottest_window_mean_abs_diff"]
    hf_ratio = receipt["artifact_structure"]["high_frequency_energy_ratio"]
    artifacts_ok = (
        _at_most(hottest, RUBRIC["artifacts"]["hottest_32x32_mean_abs_diff_max"])
        and hf_ratio is not None
        and RUBRIC["artifacts"]["high_frequency_energy_ratio_min"] <= float(hf_ratio)
        <= RUBRIC["artifacts"]["high_frequency_energy_ratio_max"]
    )

    pixel = receipt.get("pixel_metrics") or {}
    ssim = pixel.get("ssim")
    aesthetics = receipt["aesthetics"]
    score_delta = aesthetics.get("score_delta")
    utility_flip = aesthetics.get("utility_flip")
    collapse_ok = (
        _at_least(ssim, RUBRIC["collapse"]["ssim_min"])
        and _at_least(score_delta, RUBRIC["collapse"]["aesthetics_score_delta_min"])
        and not (RUBRIC["collapse"]["utility_flip_to_true_forbidden"]
                 and utility_flip is True)
    )

    dimensions = {
        "text": text_ok,
        "subject": subject_ok,
        "composition": composition_ok,
        "artifacts": artifacts_ok,
        "collapse": collapse_ok,
    }
    failed = [name for name, ok in dimensions.items() if not ok]
    return {
        "policy": "reviewed-tolerance-v1",
        "rubric_version": "semantic-five-dim-v1",
        "thresholds": RUBRIC,
        "dimensions": dimensions,
        "failed_dimensions": failed,
        "verdict": "PASS" if not failed else "FAIL",
        "evidence": {
            "text": {
                "full_normalized_equal": text["full_normalized_equal"],
                "lines_all_equal": text["lines_all_equal"],
                "candidate_required_text": text["candidate_required_text"],
            },
            "subject": {"feature_print_official_distance": fp},
            "composition": {"foreground_mask_iou": foreground,
                            "saliency_map_pearson": saliency},
            "artifacts": {"hottest_window_mean_abs_diff": hottest,
                          "high_frequency_energy_ratio": hf_ratio,
                          "note": ("diff_energy_top1pct_share is descriptive only: "
                                   "even mild blur (PSNR 48.4, SSIM 0.9993) scores "
                                   "0.56 because the diff concentrates at edges.")},
            "collapse": {"ssim": ssim, "aesthetics_score_delta": score_delta,
                         "utility_flip": utility_flip},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN,
                        help="compiled vision_semantics Swift binary")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="intermediate per-arm JSON/mask/saliency files "
                             "(default: directory of --out)")
    args = parser.parse_args(argv)

    binary = args.bin
    if not binary.exists():
        parser.error(f"vision binary not found: {binary}\n"
                     "build it first:\n"
                     f"  cd {HERE} && DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer "
                     "xcrun --sdk macosx swiftc -O vision_semantics.swift -o vision_semantics")

    work = args.work_dir or args.out.parent
    work.mkdir(parents=True, exist_ok=True)
    # The baseline is run against itself so its official feature-print distance
    # must be 0 (a built-in A/A admission check); the candidate runs against
    # the baseline so the same official metric prices semantic drift.
    base_vision = run_vision(binary, args.baseline, work,
                             f"{args.case}-baseline-vision",
                             reference=args.baseline)
    cand_vision = run_vision(binary, args.candidate, work,
                             f"{args.case}-candidate-vision",
                             reference=args.baseline)

    from PIL import Image as _Image  # local: baseline/candidate already loaded below
    baseline = np.asarray(_Image.open(args.baseline).convert("RGB"))
    candidate = np.asarray(_Image.open(args.candidate).convert("RGB"))
    if baseline.shape != candidate.shape:
        parser.error(f"shape mismatch: {baseline.shape} vs {candidate.shape}")

    required = required_text_for_case(args.case)
    receipt = {
        "schema_version": 2,
        "kind": "qwen-image21.step-cache.semantic-evidence",
        "case": args.case,
        "reviewer_note": ("worker model has no image input; evidence collected "
                          "via macOS Vision (OCR, ImageNet classification, image "
                          "feature print + official distance, foreground instance "
                          "mask, attention saliency, aesthetics) plus pixel-diff "
                          "structure analysis"),
        "baseline": {"path": str(args.baseline)},
        "candidate": {"path": str(args.candidate)},
        "text": {
            "required": required,
            "baseline_required_text": required_text_check(base_vision, required),
            "candidate_required_text": required_text_check(cand_vision, required),
            **compare_ocr(base_vision, cand_vision),
        },
        "subject": compare_classifications(base_vision, cand_vision,
                                           keywords_for_case(args.case)),
        "feature_print": compare_feature_print(base_vision, cand_vision),
        "aesthetics": compare_aesthetics(base_vision, cand_vision),
        "composition": {
            "foreground": compare_foreground(base_vision, cand_vision),
            "saliency": compare_saliency(base_vision, cand_vision),
        },
        "pixel_metrics": _compute_metrics(baseline, candidate),
        "artifact_structure": diff_structure(baseline, candidate),
        "raw_evidence": {
            "baseline_vision": {k: v for k, v in base_vision.items()
                                if not k.startswith("_")},
            "candidate_vision": {k: v for k, v in cand_vision.items()
                                 if not k.startswith("_")},
            "baseline_mask": base_vision.get("_mask_path"),
            "candidate_mask": cand_vision.get("_mask_path"),
            "baseline_saliency": base_vision.get("_saliency_path"),
            "candidate_saliency": cand_vision.get("_saliency_path"),
        },
    }
    receipt["rubric"] = evaluate_rubric(receipt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    compact = {
        "case": args.case,
        "rubric_verdict": receipt["rubric"]["verdict"],
        "rubric_failed_dimensions": receipt["rubric"]["failed_dimensions"],
        "ocr_full_equal": receipt["text"]["full_normalized_equal"],
        "ocr_lines_equal": receipt["text"]["lines_all_equal"],
        "required_text_candidate": receipt["text"]["candidate_required_text"]["all_present"],
        "keywords_preserved": receipt["subject"]["keywords_preserved"],
        "top5_jaccard": receipt["subject"]["top5_jaccard"],
        "fp_official_distance": receipt["feature_print"]["official_distance"],
        "aesthetics_delta": receipt["aesthetics"]["score_delta"],
        "foreground_iou": receipt["composition"]["foreground"]["iou"],
        "saliency_pearson": receipt["composition"]["saliency"]["map_pearson"],
        "hottest_window": receipt["artifact_structure"]["hottest_window_mean_abs_diff"],
        "hf_energy_ratio": receipt["artifact_structure"]["high_frequency_energy_ratio"],
        "psnr_db": receipt["pixel_metrics"]["psnr_db"],
        "ssim": receipt["pixel_metrics"]["ssim"],
        "max_abs_diff": receipt["pixel_metrics"]["max_abs_diff"],
        "relerr_l2": receipt["pixel_metrics"]["relerr_l2"],
    }
    print(json.dumps(compact, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"vision_semantics: {exc}", file=sys.stderr)
        raise SystemExit(1)

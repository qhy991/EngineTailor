#!/usr/bin/env python3
"""Pixel-difference + SSIM comparison for two same-shape RGB images.

Review aid for #195 round 10's reviewed-tolerance-v1 quality gate: reports the
difference magnitude the owner ruling asks for (``max|Δpixel|``, ``relerr``;
SSIM/PSNR as optional supporting numbers), writes a labelled side-by-side PNG
with a capped diff heatmap, and saves any requested inspection crops (e.g. the
poster's text bands) for per-case semantic review.

Pure CPU, numpy + Pillow only; never part of a timed measurement.

Definitions
-----------
* ``relerr_l2 = ||a-b||_2 / ||a||_2`` over all samples (a = baseline).
* ``changed_pixels_pct`` = pixels whose max-over-channels |Δ| is > 0.
* ``large_diff_pixels_pct`` = pixels whose max-over-channels |Δ| >= 32.
* ``ssim`` = mean SSIM (C1=(0.01*255)^2, C2=(0.03*255)^2) over the three
  channels with an 11x11 Gaussian window (sigma 1.5), computed here because
  scikit-image is intentionally not installed in the pinned measurement venv.
* heatmap values are the per-pixel max-over-channels |Δ|, clipped at
  ``--diff-cap`` (default 64) and shown with the classic "hot" colormap.

Example::

    python compare_quality.py --case poster-zh-512x512 \\
      --baseline runs/.../image.png --candidate runs/.../image.png \\
      --out runs/.../quality.json --side-by-side runs/.../quality.png \\
      --region top-text 0 0 1 0.20 --region bottom-text 0 0.78 1 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def gaussian_kernel1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-(axis ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def filter2d(array: np.ndarray, kernel1d: np.ndarray) -> np.ndarray:
    """Separable 'same' convolution with reflected borders (no scipy)."""
    pad = len(kernel1d) // 2
    rows = [np.convolve(np.pad(row, pad, mode="reflect"), kernel1d, mode="valid")
            for row in array]
    horizontal = np.vstack(rows)
    columns = [np.convolve(np.pad(horizontal[:, col], pad, mode="reflect"),
                           kernel1d, mode="valid")
               for col in range(horizontal.shape[1])]
    return np.stack(columns, axis=1)


def ssim_gaussian11(a: np.ndarray, b: np.ndarray) -> float:
    """Mean 3-channel SSIM; a, b are float64 arrays in [0, 255]."""
    kernel = gaussian_kernel1d()
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    channel_scores: list[float] = []
    for channel in range(a.shape[2]):
        x = a[:, :, channel]
        y = b[:, :, channel]
        mu_x = filter2d(x, kernel)
        mu_y = filter2d(y, kernel)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sigma_x2 = filter2d(x * x, kernel) - mu_x2
        sigma_y2 = filter2d(y * y, kernel) - mu_y2
        sigma_xy = filter2d(x * y, kernel) - mu_xy
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        channel_scores.append(float(np.mean(numerator / denominator)))
    return float(np.mean(channel_scores))


def compute_metrics(baseline: np.ndarray, candidate: np.ndarray) -> dict:
    a = baseline.astype(np.int16)
    b = candidate.astype(np.int16)
    diff = np.abs(a - b)
    signed = a.astype(np.float64) - b.astype(np.float64)
    baseline_f = a.astype(np.float64)

    max_abs = int(diff.max())
    mean_abs = float(diff.mean())
    norm_diff = float(np.linalg.norm(signed.ravel()))
    norm_base = float(np.linalg.norm(baseline_f.ravel()))
    relerr_l2 = (norm_diff / norm_base) if norm_base > 0.0 else 0.0

    mse = float(np.mean(signed * signed))
    bit_exact = mse == 0.0
    psnr_db = None if bit_exact else float(10.0 * math.log10((255.0 ** 2) / mse))
    per_pixel = diff.max(axis=2)  # max over RGB channels
    changed_pct = float((per_pixel > 0).mean() * 100.0)
    large_pct = float((per_pixel >= 32).mean() * 100.0)
    ssim_value = ssim_gaussian11(baseline_f, candidate.astype(np.float64))

    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": round(mean_abs, 6),
        "relerr_l2": round(relerr_l2, 8),
        "relerr_l2_definition": "||baseline-candidate||_2 / ||baseline||_2 over all samples",
        "psnr_db": None if psnr_db is None else round(psnr_db, 4),
        "ssim": round(ssim_value, 6),
        "ssim_method": "mean over RGB channels, 11x11 Gaussian window sigma=1.5, "
                       "C1=(0.01*255)^2 C2=(0.03*255)^2",
        "changed_pixels_pct": round(changed_pct, 4),
        "large_diff_pixels_pct_ge32": round(large_pct, 4),
        "bit_exact": bit_exact,
    }


def hot_colormap(values01: np.ndarray) -> np.ndarray:
    """Classic 'hot': black -> red -> yellow -> white, array in [0,1]."""
    t = np.clip(values01, 0.0, 1.0)
    red = np.clip(3.0 * t, 0.0, 1.0)
    green = np.clip(3.0 * t - 1.0, 0.0, 1.0)
    blue = np.clip(3.0 * t - 2.0, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255.0).astype(np.uint8)


def labelled_panel(array: np.ndarray, label: str) -> Image.Image:
    image = Image.fromarray(array)
    caption_height = 26
    panel = Image.new("RGB", (image.width, image.height + caption_height), (24, 24, 28))
    panel.paste(image, (0, caption_height))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 6), label, fill=(235, 235, 240))
    return panel


def write_side_by_side(baseline: np.ndarray, candidate: np.ndarray, out: Path,
                       case: str, diff_cap: int) -> None:
    per_pixel = np.abs(baseline.astype(np.int16) - candidate.astype(np.int16)).max(axis=2)
    heatmap = hot_colormap(per_pixel.astype(np.float64) / float(diff_cap))
    separator = np.full((baseline.shape[0], 4, 3), 90, dtype=np.uint8)
    joined = np.concatenate(
        [baseline, separator, candidate, separator, heatmap], axis=1)
    header = f"{case}   |   diff heatmap clipped at |d|={diff_cap} (hot colormap)"
    header_height = 24
    canvas = Image.new("RGB", (joined.shape[1], joined.shape[0] + header_height),
                       (16, 16, 20))
    canvas.paste(Image.fromarray(joined), (0, header_height))
    ImageDraw.Draw(canvas).text((6, 6), header, fill=(235, 235, 240))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def save_regions(baseline: np.ndarray, candidate: np.ndarray, out: Path,
                 regions: list[tuple[str, float, float, float, float]]) -> list[dict]:
    height, width = baseline.shape[:2]
    saved: list[dict] = []
    for name, fx0, fy0, fx1, fy1 in regions:
        box = (max(0, min(width, int(round(fx0 * width)))),
               max(0, min(height, int(round(fy0 * height)))),
               max(0, min(width, int(round(fx1 * width)))),
               max(0, min(height, int(round(fy1 * height)))))
        if box[2] <= box[0] or box[3] <= box[1]:
            saved.append({"name": name, "box_px": box, "error": "empty region"})
            continue
        base_path = out.parent / f"{out.stem}-{name}-baseline.png"
        cand_path = out.parent / f"{out.stem}-{name}-candidate.png"
        Image.fromarray(baseline[box[1]:box[3], box[0]:box[2]]).save(base_path)
        Image.fromarray(candidate[box[1]:box[3], box[0]:box[2]]).save(cand_path)
        saved.append({"name": name, "box_px": box,
                      "baseline_path": str(base_path),
                      "candidate_path": str(cand_path)})
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", type=Path, required=True, help="comparison receipt JSON")
    parser.add_argument("--side-by-side", type=Path, default=None,
                        help="labelled baseline|candidate|heatmap PNG")
    parser.add_argument("--diff-cap", type=int, default=64,
                        help="heatmap clip value for max|d| (default 64)")
    parser.add_argument("--region", action="append", default=[], nargs=5,
                        metavar=("NAME", "X0", "Y0", "X1", "Y1"),
                        help="fractions in [0,1]; saves baseline/candidate crops "
                             "next to --out. Repeatable.")
    args = parser.parse_args(argv)

    baseline = load_rgb(args.baseline)
    candidate = load_rgb(args.candidate)
    if baseline.shape != candidate.shape:
        parser.error(f"shape mismatch: baseline {baseline.shape} vs candidate {candidate.shape}")

    metrics = compute_metrics(baseline, candidate)
    regions = [(name, float(x0), float(y0), float(x1), float(y1))
               for name, x0, y0, x1, y1 in args.region]
    saved_regions = save_regions(baseline, candidate, args.out, regions)
    if args.side_by_side:
        write_side_by_side(baseline, candidate, args.side_by_side, args.case, args.diff_cap)

    receipt = {
        "schema_version": 1,
        "kind": "qwen-image21.step-cache.quality-comparison",
        "case": args.case,
        "baseline": {"path": str(args.baseline), "sha256": sha256_file(args.baseline),
                     "shape": list(baseline.shape)},
        "candidate": {"path": str(args.candidate), "sha256": sha256_file(args.candidate),
                      "shape": list(candidate.shape)},
        "metrics": metrics,
        "side_by_side": str(args.side_by_side) if args.side_by_side else None,
        "diff_cap": args.diff_cap,
        "regions": saved_regions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"case": args.case, **metrics}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

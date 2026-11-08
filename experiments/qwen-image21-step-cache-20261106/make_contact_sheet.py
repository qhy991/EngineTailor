#!/usr/bin/env python3
"""Build the A007 four-case before/after contact sheet from QUALITY_SUMMARY.json.

Rows are the four A007 cases; columns are the frozen stock baseline and the two
measured step-cache tiers.  Each tile is labelled with its role and carries the
pixel-diff headline plus the rubric verdict, so the sheet is a self-contained
visual record of the per-case review (RESULT §5).

GitHub gists are text-only, so the PNG is committed to a gist and linked from
the PR; the raw runs/ PNGs stay local (docs/ARCHIVE.md).

Usage:
  make_contact_sheet.py [--summary evidence/QUALITY_SUMMARY.json]
                         [--out evidence/a007-contact-sheet.png]
                         [--cell-width 460]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

# A007 order matches the collector's CASES order: EN/ZH x 512x512/1024x576.
CASE_ORDER = ["composition-en-512x512", "poster-zh-512x512",
              "composition-en-1024x576", "poster-zh-1024x576"]
RATIO_ORDER = ["0.25", "0.5"]
COL_TITLES = ["stock (frozen reference)", "step-cache r=0.25 (default)",
              "step-cache r=0.5 (upper bound)"]
BG = (245, 245, 245)
LABEL_BG = (30, 30, 30)
LABEL_FG = (255, 255, 255)
PASS_BG = (20, 110, 55)
FAIL_BG = (150, 35, 35)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


TITLE_FONT = load_font(30, bold=True)
COL_FONT = load_font(21, bold=True)
CASE_FONT = load_font(20, bold=True)
METRIC_FONT = load_font(17)
VERDICT_FONT = load_font(19, bold=True)


def fit(path: str | Path, width: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    height = max(1, round(img.height * width / img.width))
    return img.resize((width, height), Image.LANCZOS)


def draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float],
                  text: str, fnt, fill) -> None:
    left, top, right, bottom = draw.textbbox(xy, text, font=fnt)
    draw.text((xy[0] - (right - left) / 2, xy[1] - (bottom - top) / 2),
              text, font=fnt, fill=fill)


def headline(row: dict) -> str:
    return (f"max|Δ| {row['max_abs_diff']:.0f}  relerr {row['relerr_l2']:.4f}  "
            f"PSNR {row['psnr_db']:.2f}  SSIM {row['ssim']:.4f}  "
            f"chg {row['changed_pixels_pct']:.1f}%  "
            f"≥32 {row['large_diff_ge32_pct']:.3f}%")


def build_tile(case: str, role: str, path: str, cell_w: int, label_h: int,
               row: dict | None) -> Image.Image:
    """One labelled tile: dark label bar, image, and (for candidates) verdict badge."""
    img = fit(path, cell_w)
    if row is not None:
        strip_h = 26
        with_strip = Image.new("RGB", (cell_w, img.height + strip_h), BG)
        with_strip.paste(img, (0, 0))
        ImageDraw.Draw(with_strip).text((8, img.height + 4), headline(row),
                                        font=METRIC_FONT, fill=(40, 40, 40))
        img = with_strip

    tile = Image.new("RGB", (cell_w, label_h + img.height), BG)
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, cell_w, label_h], fill=LABEL_BG)
    draw.text((10, 7), case, font=CASE_FONT, fill=LABEL_FG)
    sub = ("stock · frozen reference" if row is None
           else f"{role} · skip {round(row['ratio'] * 40)}/40")
    draw.text((10, 33), sub, font=METRIC_FONT, fill=(210, 210, 210))

    if row is not None:
        verdict = row["verdict"]
        text = verdict
        if row["failed_dimensions"]:
            text += " · " + ",".join(row["failed_dimensions"])
        badge = PASS_BG if verdict == "PASS" else FAIL_BG
        bbox = draw.textbbox((0, 0), text, font=VERDICT_FONT)
        bw, bh = (bbox[2] - bbox[0]) + 16, (bbox[3] - bbox[1]) + 10
        bx, by = cell_w - bw - 10, (label_h - bh) // 2
        draw.rectangle([bx, by, bx + bw, by + bh], fill=badge)
        draw.text((bx + 8, by + 4), text, font=VERDICT_FONT, fill=LABEL_FG)

    tile.paste(img, (0, label_h))
    return tile


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path,
                   default=HERE / "evidence" / "QUALITY_SUMMARY.json")
    p.add_argument("--out", type=Path,
                   default=HERE / "evidence" / "a007-contact-sheet.png")
    p.add_argument("--cell-width", type=int, default=460)
    p.add_argument("--label-height", type=int, default=58)
    args = p.parse_args(argv)

    summary = json.loads(args.summary.read_text())
    rows_by_key = {(r["case"], f"{r['ratio']:g}"): r for r in summary["rows"]}

    cell_w, label_h, gutter = args.cell_width, args.label_height, 14
    left_pad, header_h, top_pad = gutter, 76, 22
    canvas_w = left_pad * 2 + cell_w * 3 + gutter * 2

    header = Image.new("RGB", (canvas_w, top_pad + header_h), BG)
    ImageDraw.Draw(header).text(
        (left_pad, top_pad + 4),
        "A007 four-case review — stock vs step-cache\n"
        "reviewed-tolerance-v1 · semantic-five-dim-v1",
        font=TITLE_FONT, fill=(20, 20, 20))

    bar = Image.new("RGB", (canvas_w, 46), BG)
    bar_draw = ImageDraw.Draw(bar)
    for i, title in enumerate(COL_TITLES):
        x = left_pad + i * (cell_w + gutter) + cell_w / 2
        draw_centered(bar_draw, (x, 23), title, COL_FONT, (20, 20, 20))

    row_images: list[Image.Image] = []
    for case in CASE_ORDER:
        cell = summary["cells"].get(case)
        if cell is None:
            raise SystemExit(f"case {case} missing from {args.summary}; "
                             "did the campaign finish?")
        sources: list[tuple[str, str, str, dict | None]] = [
            ("stock", "stock", cell["baseline"], None),
        ]
        for ratio in RATIO_ORDER:
            data = cell["ratios"].get(ratio)
            if data is None:
                raise SystemExit(f"{case} ratio {ratio} missing from {args.summary}")
            sources.append((f"r={ratio}", f"r={ratio}", data["candidate"],
                            rows_by_key[(case, ratio)]))

        tiles = [build_tile(case, role, path, cell_w, label_h, row)
                 for role, _label, path, row in sources]
        row_h = max(t.height for t in tiles)
        row = Image.new("RGB", (canvas_w, row_h), BG)
        for i, tile in enumerate(tiles):
            row.paste(tile, (left_pad + i * (cell_w + gutter), 0))
        row_images.append(row)

    total_h = header.height + bar.height + sum(r.height for r in row_images) \
        + gutter * len(row_images)
    sheet = Image.new("RGB", (canvas_w, total_h), BG)
    y = 0
    sheet.paste(header, (0, y)); y += header.height
    sheet.paste(bar, (0, y)); y += bar.height
    for row in row_images:
        sheet.paste(row, (0, y)); y += row.height + gutter

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, "PNG")
    print(json.dumps({"sheet": str(args.out), "cases": len(row_images),
                      "ratios": RATIO_ORDER, "size": list(sheet.size)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

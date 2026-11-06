#!/usr/bin/env python3
"""Wrap a PNG as a base64 data-URI inside an SVG so GitHub gists can carry it.

Gists are text-only (``gh gist create`` rejects binary).  This renderer embeds
the PNG **base64-identical** (decoded bytes hash to the same SHA-256 as the
local record) inside an ``<image href="data:image/png;base64,...">`` element.
The wrapper is a display container, not a redraw.  GitHub's camo proxy serves
SVG with ``Content-Security-Policy: img-src data:``, so the inline data URI
renders in an ``<img>`` context inside issues and PRs.

Usage:
  wrap_png_svg.py <png> <out.svg> [--title TEXT]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("png", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--title", default="")
    args = p.parse_args(argv)

    data = args.png.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise SystemExit(f"{args.png} is not a PNG")
    rgb_note = hashlib.sha256(data).hexdigest()
    b64 = base64.b64encode(data).decode("ascii")

    # Natural size: parse the IHDR width/height (bytes 16-24).
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    title = html.escape(args.title or args.png.name)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h + 28}" viewBox="0 0 {w} {h + 28}">\n'
        f'  <rect width="100%" height="100%" fill="#f6f8fa"/>\n'
        f'  <text x="10" y="19" font-family="-apple-system,Helvetica,Arial,sans-serif" '
        f'font-size="14" fill="#24292f">{title}</text>\n'
        f'  <image x="0" y="28" width="{w}" height="{h}" '
        f'href="data:image/png;base64,{b64}"/>\n'
        f'</svg>\n'
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg)
    print({"svg": str(args.out), "width": w, "height": h + 28,
           "png_bytes": len(data), "png_sha256": rgb_note,
           "svg_bytes": len(svg)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

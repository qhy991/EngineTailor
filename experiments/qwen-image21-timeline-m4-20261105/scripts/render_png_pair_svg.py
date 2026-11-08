#!/usr/bin/env python3
"""Render the same-recorder Before/After evidence wrapper as one SVG.

GitHub gists are text-only, so the two canonical 1800x834 ``timeline.png``
captures cannot be uploaded as binary files.  This renderer embeds each PNG
**base64-identical** (the decoded bytes hash to the same SHA-256 as the local
record) inside an ``<image href="data:image/png;base64,...">`` element of a
single SVG wrapper, with the headline window / GPU-busy / bubble numbers read
from the two run directories' ``crosscheck.json`` and ``sw.json``.

The wrapper is a *display container*: the embedded bytes are the actual capture
PNGs, not a redraw.  GitHub's camo proxy serves SVG with
``Content-Security-Policy: default-src 'none'; img-src data:; ...``, so the
inline data URIs are allowed to render in an ``<img>`` context.

Usage:
  render_png_pair_svg.py <baseline-run-dir> <candidate-run-dir> <out.svg>
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path


def load(run: Path) -> dict:
    cc = json.loads((run / "crosscheck.json").read_text())
    sw = json.loads((run / "sw.json").read_text())
    receipt = json.loads((run / "receipt.json").read_text())
    g = cc["request"]["generate_window_gpu"]
    phases = sw.get("phases_ms", {})
    headline = sw.get("headline_seconds", {})
    first_step = (sw.get("step", {}).get("steps") or [{}])[0]
    return {
        "run": run,
        "cc": cc,
        "sw": sw,
        "receipt": receipt,
        "window_ms": g["window_ms"],
        "gpu_busy_pct": g["gpu_busy_pct"],
        "true_bubble_pct": g["buckets_10ms"]["true_bubble_pct"],
        "process_s": headline.get("process_seconds"),
        "generate_s": headline.get("generate_seconds"),
        "text_cache_ms": phases.get("text_cache", {}).get("sum_ms"),
        "model_load_ms": phases.get("model_load", {}).get("sum_ms"),
        "prefault_ms": phases.get("prefault", {}).get("sum_ms"),
        "first_step_host_ms": first_step.get("host_ms"),
        "first_step_eval_ms": first_step.get("eval_ms"),
        "rgb": receipt.get("rgb_sha256"),
    }


def panel(label: str, env: str, arm: dict, extra: str = "") -> str:
    bubble = 100.0 - float(arm["gpu_busy_pct"])
    lines = [
        f"{label}  ({env})",
        f"window {arm['window_ms']:,.1f} ms · GPU busy {arm['gpu_busy_pct']:.3f}% · "
        f"true bubble {bubble:.3f}%",
        f"trace-ON process {arm['process_s']:.4f} s · generate {arm['generate_s']:.4f} s · "
        f"text_cache {arm['text_cache_ms']:,.1f} ms · model_load {arm['model_load_ms']:,.1f} ms",
        f"first step host {arm['first_step_host_ms']:,.1f} ms · eval {arm['first_step_eval_ms']:,.1f} ms · "
        f"RGB {arm['rgb'][:12]}…",
    ]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline_run", type=Path)
    ap.add_argument("candidate_run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default=(
        "Qwen-Image 2.1 / Apple M4 — same-recorder Before/After timeline captures "
        "(trace-ON; structure only, not a performance claim)"))
    ap.add_argument("--subtitle", default=(
        "512×512 · 8 steps · seed 42 · prompt composition-en · fresh process · "
        "dual Metal locks · one measurement at a time · structure only "
        "(trace-ON numbers are never performance claims)"))
    ap.add_argument("--mechanism", default=(
        "Mechanism: BM=64 halves the qmm threadgroup count, so each dequantized weight tile "
        "load serves twice as many M rows; activation traffic and the per-output FP32 "
        "accumulation order are unchanged (bit-exact).  Numbers and falsifier disposition "
        "are in the run's RESULT.md."))
    args = ap.parse_args()

    base = load(args.baseline_run)
    cand = load(args.candidate_run)
    pngs = [base["run"] / "timeline.png", cand["run"] / "timeline.png"]
    enc = [base64.b64encode(p.read_bytes()).decode("ascii") for p in pngs]
    cand_stats = cand["receipt"].get("candidate") or {}
    cand_mode = cand_stats.get("mode") or "candidate"
    caps = [
        panel("BEFORE — baseline", "--candidate none", base,
              "stock mx.quantized_matmul (rollback path) · qmm tile BM=BK=BN=32"),
        panel(f"AFTER — {cand_mode}", f"--candidate {cand_mode}", cand,
              f"retiled qmm · tiled_calls {cand_stats.get('tiled_calls', 'n/a')} · "
              f"header inline {cand_stats.get('header_inline_ms', 'n/a')} ms · "
              f"one Metal JIT compile per process"),
    ]

    width, height = 1860, 800
    px, py, pw, ph, gap = 20, 190, 900, 417, 20
    esc = html.escape

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}'
        '.t{font-size:25px;font-weight:700;fill:#0f172a}.cap{font-size:18px;fill:#0f172a}'
        '.lab{font-size:16px;fill:#334155}.m{font-size:16px;fill:#475569}'
        '.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}</style>',
        f'<text class="t" x="{width // 2}" y="32" text-anchor="middle">{esc(args.title)}</text>',
        f'<text class="lab" x="{width // 2}" y="58" text-anchor="middle">'
        f'{esc(args.subtitle)}</text>',
    ]

    for i, (captext, data) in enumerate(zip(caps, enc)):
        x = px + i * (pw + gap)
        y = 92
        for j, line in enumerate(captext.split("\n")):
            cls = "cap" if j == 0 else "lab"
            parts.append(f'<text class="{cls}" x="{x}" y="{y}">{esc(line)}</text>')
            y += 22
        parts.append(
            f'<image x="{x}" y="{py}" width="{pw}" height="{ph}" '
            f'preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{data}"/>')
        parts.append(f'<rect x="{x}" y="{py}" width="{pw}" height="{ph}" '
                     'fill="none" stroke="#cbd5e1" stroke-width="1"/>')

    mechanism = args.mechanism
    my = py + ph + 30
    for start in range(0, len(mechanism), 150):
        parts.append(f'<text class="m" x="{px}" y="{my}">{esc(mechanism[start:start + 150])}</text>')
        my += 22
    parts.append(
        f'<text class="lab mono" x="{px}" y="{height - 14}">'
        'PNG bytes embedded base64-identical to the local timeline.png records '
        '(SHA-256 in RESULT §12). Canonical raw evidence stays local per docs/ARCHIVE.md.</text>')
    parts.append("</svg>")

    args.out.write_text("\n".join(parts) + "\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

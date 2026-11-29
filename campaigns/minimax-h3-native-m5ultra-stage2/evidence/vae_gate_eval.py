"""Pinned frame evaluator for VAE-GATE-RULE-20261129 section 3 "Statistics" (stdlib only).

The calibration (vae-gate-calibration-*) and the judge's A3 call this file, pinned by sha256.

For one cell it compares the engine's own PPM frames against the reference-store PPMs.
- Every reference frame is verified against its capture pin first.
- MSE_f = mean over H x W x 3 of (u8_c - u8_ref)^2, accumulated as exact integers and divided as float64.
- e_worst = max_f MSE_f.
- e_med = the median of {MSE_f}, the mean of the two middle values for an even count.
- Nothing is rounded.

Reported, not in the rule: per-frame PSNR, and the worst 64x64-block MSE on the worst frame.

Usage:
  python vae_gate_eval.py --cell m4-water-107 --frames <dir with frame-NNNN.ppm> --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CAPTURE = REPO / "enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json"
STORE = Path.home() / ".config/enginetailor/minimax-h3-baselines"
FLOOR_MSE = 255.0 ** 2 * 1e-6  # 60 dB, rule section 3 (F)


def read_ppm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    fields, pos = [], 0
    while len(fields) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[pos:end])
        pos = end
    pos += 1  # exactly one whitespace byte after maxval
    magic, width, height, maxval = fields[0], int(fields[1]), int(fields[2]), int(fields[3])
    if magic != b"P6" or maxval != 255:
        raise ValueError(f"{path}: not an 8-bit P6 PPM")
    pixels = data[pos:pos + width * height * 3]
    if len(pixels) != width * height * 3:
        raise ValueError(f"{path}: truncated pixel data")
    return width, height, pixels


def sumsq(a: bytes, b: bytes) -> int:
    d = list(map(operator.sub, a, b))
    return sum(map(operator.mul, d, d))


def worst_block(a: bytes, b: bytes, width: int, height: int, size: int = 64) -> dict:
    row = width * 3
    best = (-1.0, 0, 0)
    for by in range(0, height - size + 1, size):
        for bx in range(0, width - size + 1, size):
            total = 0
            for y in range(by, by + size):
                start = y * row + bx * 3
                total += sumsq(a[start:start + size * 3], b[start:start + size * 3])
            mse = total / (size * size * 3)
            if mse > best[0]:
                best = (mse, bx, by)
    return {"mse": best[0], "x": best[1], "y": best[2], "size": size}


def evaluate(cell: str, frames_dir: Path, capture_path: Path = CAPTURE, store: Path = STORE) -> dict:
    pins = json.loads(capture_path.read_text())["cells"][cell]["frames"]
    got = sorted(frames_dir.glob("frame-*.ppm"))
    if [p.name for p in got] != [e["name"] for e in pins]:
        raise ValueError(f"{cell}: candidate frame set differs from the capture ({len(got)} vs {len(pins)})")
    mse = []
    worst = None
    for entry, cand in zip(pins, got):
        ref_path = store / cell / "frames" / entry["name"]
        ref_bytes = ref_path.read_bytes()
        if hashlib.sha256(ref_bytes).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"reference frame {ref_path} does not match the capture pin")
        rw, rh, rp = read_ppm(ref_path)
        cw, ch, cp = read_ppm(cand)
        if (rw, rh) != (cw, ch):
            raise ValueError(f"{cand}: dims {cw}x{ch} != reference {rw}x{rh}")
        value = sumsq(cp, rp) / (rw * rh * 3)
        mse.append(value)
        if worst is None or value > worst[0]:
            worst = (value, len(mse) - 1, cp, rp, rw, rh)
    e_worst = max(mse)
    e_med = statistics.median(mse)
    psnr = [(10 * math.log10(255.0 ** 2 / m)) if m > 0 else math.inf for m in mse]
    block = worst_block(worst[2], worst[3], worst[4], worst[5]) if worst[0] > 0 else {"mse": 0.0}
    return {
        "cell": cell,
        "frames": len(mse),
        "mse": mse,
        "e_worst": e_worst,
        "e_med": e_med,
        "worst_frame_index": worst[1],
        "psnr_min": min(psnr),
        "psnr_first": psnr[0],
        "psnr_middle": psnr[len(psnr) // 2],
        "psnr_last": psnr[-1],
        "worst_block_64": block,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cell", required=True)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--capture", type=Path, default=CAPTURE)
    ap.add_argument("--store", type=Path, default=STORE)
    args = ap.parse_args()
    result = evaluate(args.cell, args.frames, args.capture, args.store)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("cell", "frames", "e_worst", "e_med", "psnr_min", "worst_frame_index")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""PPM parity/delta stats for the to_v split A/B (#242).

Usage: compare_ppm.py control.ppm candidate.ppm
Prints: byte-identical flag, mean|d|, max d, %pixels >= 32, PSNR dB.
Exit 0 when the pair passes the round's parity bar (PSNR >= 40 dB,
mean|d| <= 0.5, no pixel >= 32), 1 otherwise.
"""
import math
import sys

import numpy as np


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    # P6 header: magic, whitespace-separated w h, maxval, then binary data.
    tokens = []
    i = 0
    while len(tokens) < 4:
        while i < len(data) and data[i:i+1].isspace():
            i += 1
        if data[i:i+1] == b"#":
            while i < len(data) and data[i:i+1] != b"\n":
                i += 1
            continue
        j = i
        while j < len(data) and not data[j:j+1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    assert tokens[0] == b"P6", f"{path}: not a P6 ppm"
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    assert maxval == 255
    i += 1  # single whitespace after maxval
    arr = np.frombuffer(data[i:], dtype=np.uint8)
    assert arr.size == w * h * 3, f"{path}: {arr.size} != {w*h*3}"
    return arr.reshape(h, w, 3)


def main():
    a = read_ppm(sys.argv[1])
    b = read_ppm(sys.argv[2])
    if a.shape != b.shape:
        print(f"SHAPE MISMATCH {a.shape} vs {b.shape}")
        return 1
    d = a.astype(np.int32) - b.astype(np.int32)
    identical = not np.any(d)
    ad = np.abs(d)
    mean_ad = float(ad.mean())
    max_d = int(ad.max())
    ge32 = float((ad >= 32).mean() * 100.0)
    mse = float((d.astype(np.float64) ** 2).mean())
    psnr = 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    print(f"byte_identical={identical}")
    print(f"mean|d|={mean_ad:.4f} max_d={max_d} pct>=32={ge32:.4f}% PSNR={psnr:.2f}dB")
    ok = psnr >= 40.0 and mean_ad <= 0.5 and max_d < 32
    print(f"parity_gate={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

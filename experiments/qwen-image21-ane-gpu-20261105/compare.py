#!/usr/bin/env python3
"""Compare two saved RGB arrays from measure.py (PSNR, pixel equality)."""

import json
import math
import sys

import numpy as np


def main() -> int:
    reference, candidate = (np.load(path).astype(np.float64) for path in sys.argv[1:3])
    if reference.shape != candidate.shape:
        raise SystemExit(f"shape differs: {reference.shape} vs {candidate.shape}")
    difference = reference - candidate
    mse = float((difference**2).mean())
    row = {
        "shape": list(reference.shape),
        "pixels_equal": bool((reference == candidate).all()),
        "psnr_db": math.inf if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse),
        "max_abs": float(np.abs(difference).max()),
        "mean_abs": float(np.abs(difference).mean()),
        "changed_fraction": float((reference != candidate).any(axis=-1).mean()),
    }
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

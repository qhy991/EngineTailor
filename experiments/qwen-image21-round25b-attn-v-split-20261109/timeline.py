#!/usr/bin/env python3
"""Dual-axis before/after timeline from the ANE block traces (#242).

Usage: timeline.py control.json candidate.json out.png

Each panel is one render, x = block call over the denoise loop (30 steps x
32 blocks), y = ms per call, with a 32-call (one-step) rolling mean. The
per-call wall decomposes into GPU-blocking (wait + attn_wait), ANE busy
(predict + attn_predict + convert), and the residual GPU work that overlaps
the Engine.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with open(path) as f:
        return json.load(f)


def roll(x, w=32):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="same")


def panel(ax, rec, title):
    x = np.arange(len(rec))
    gpu_block = roll([r["wait_ms"] + r["attn_wait_ms"] for r in rec])
    ane = roll([r["predict_ms"] + r["attn_predict_ms"] + r["convert_ms"] for r in rec])
    wall = roll([r["wall_ms"] for r in rec])
    overlap_ub = np.clip(wall - gpu_block - ane, 0, None)
    ax.fill_between(x, 0, gpu_block, color="#1f77b4", alpha=0.9,
                    label="GPU-blocking (wait + attn_wait)")
    ax.fill_between(x, gpu_block, gpu_block + ane, color="#d62728", alpha=0.85,
                    label="ANE busy (predict + attn_predict + convert)")
    ax.fill_between(x, gpu_block + ane, gpu_block + ane + overlap_ub,
                    color="#bbbbbb", alpha=0.7,
                    label="GPU work overlapped w/ Engine (upper bound)")
    ax.plot(x, wall, color="k", lw=0.8, label="block wall")
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("ms per call (step-mean)")
    ax.legend(fontsize=7, loc="upper right")


def main():
    control, candidate, out = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    panel(axes[0], control, "control (to_v share off)")
    panel(axes[1], candidate, "candidate (to_v 2048/4096 cols on ANE)")
    axes[1].set_xlabel("block call (32 per step, 30 computed steps)")
    fig.suptitle("to_v contracted-split A/B - per-block-call dual-axis timeline "
                 "(reconstructed from dit.rs phase counters)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

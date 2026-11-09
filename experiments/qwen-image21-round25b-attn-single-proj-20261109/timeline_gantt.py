#!/usr/bin/env python3
"""Dual-axis before/after Gantt timeline from the ANE block traces (#242/#245).

Usage: timeline_gantt.py control.json candidate.json out.png

Two panels (before = share off, after = to_v share on), two lanes each:
GPU on top, ANE below. x = wall-clock time reconstructed by laying the 960
block calls end to end.

Per call the *measured* host-serial segments are, in order:
  attn_wait   host blocked on the to_v feed (GPU retiring q/k behind it)
  attn_predict  ANE to_v share predict (GPU has q/k/sdpa queued = overlap)
  gpu_async   unaccounted wall: sdpa, to_out, residual_norm, feed transform
  wait        host blocked on the MLP feed (GPU retiring the queue behind it)
  convert     host f16 round trip (nothing queued: the honest bubble)
  predict     ANE MLP predict, concurrent with the GPU's own MLP rows
              (the shipped column split — that concurrency is its design)

GPU busy is therefore wall minus the convert spans (labeled "reconstructed";
the counters cannot see a GPU that finishes early inside a busy span).
Overlap is wherever the ANE lane is busy, because the GPU lane is busy then
by construction — that is what the column split and the early v-feed are
for. Bubbles are the convert spans: GPU idle, no ANE work.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def load(path):
    with open(path) as f:
        return json.load(f)


def segments(rec):
    """Ordered (name, duration_ms) segments of one call's wall."""
    segs = [
        ("attn_wait", rec["attn_wait_ms"]),
        ("attn_predict", rec["attn_predict_ms"]),
    ]
    tail = rec["wait_ms"] + rec["convert_ms"] + rec["predict_ms"]
    gpu_async = max(0.0, rec["wall_ms"] - rec["attn_wait_ms"]
                    - rec["attn_predict_ms"] - tail)
    segs += [
        ("gpu_async", gpu_async),
        ("wait", rec["wait_ms"]),
        ("convert", rec["convert_ms"]),
        ("predict", rec["predict_ms"]),
    ]
    return segs


# Which segments put which lane in which state.
GPU_BUSY = {"attn_wait", "attn_predict", "gpu_async", "wait", "predict"}
ANE_BUSY = {"attn_predict", "predict"}
BUBBLE = {"convert"}


def panel(ax, records, title):
    gpu_y, ane_y, h = 1.0, 0.0, 0.9
    t = 0.0
    for rec in records:
        for name, dur in segments(rec):
            if dur <= 0:
                continue
            if name in GPU_BUSY:
                ax.add_patch(plt.Rectangle((t, gpu_y), dur, h,
                                           color="#1f77b4", alpha=0.9))
            if name in ANE_BUSY:
                color = "#d62728" if name == "attn_predict" else "#9467bd"
                ax.add_patch(plt.Rectangle((t, ane_y), dur, h,
                                           color=color, alpha=0.9))
            if name in BUBBLE:
                ax.add_patch(plt.Rectangle((t, gpu_y), dur, h,
                                           color="#bbbbbb", alpha=0.9))
            t += dur
    ax.set_xlim(0, t)
    ax.set_ylim(-0.5, 2.4)
    ax.set_yticks([ane_y + h / 2, gpu_y + h / 2])
    ax.set_yticklabels(["ANE", "GPU"])
    ax.set_title(title, fontsize=9)
    return t


def main():
    control, candidate, out = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=False)
    t0 = panel(axes[0], control, f"before (to_v share off): {len(control)} calls")
    t1 = panel(axes[1], candidate,
               f"after (to_v 2048/4096 contraction cols on ANE): {len(candidate)} calls")
    axes[1].set_xlabel("wall time (ms), calls laid end to end")
    fig.legend(handles=[
        Patch(color="#1f77b4", label="GPU busy (reconstructed)"),
        Patch(color="#d62728", label="ANE attn_predict (to_v share)"),
        Patch(color="#9467bd", label="ANE predict (MLP share)"),
        Patch(color="#bbbbbb", label="bubble (convert: GPU idle, ANE idle)"),
    ], loc="upper right", fontsize=8)
    fig.suptitle(f"denoise wall: before {t0 / 1e3:.1f}s vs after {t1 / 1e3:.1f}s "
                 f"({(t1 / t0 - 1) * 100:+.1f}%) — overlap = ANE busy while GPU busy")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

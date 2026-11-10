#!/usr/bin/env python3
"""Round-32 before/after dual-axis timeline (returning-user all-HIT session).

Usage: timeline_round32.py <r32_dir> <before_arm> <after_arm> <out.png>

Grid: one row per request in the demo sequence, left column = before arm
(KV off), right column = after arm (KV on); x = wall seconds inside that
request's generate() (model load excluded on both; it is identical for the
two arms and amortized once per process). Segment legend follows round 30
(round-25 semantics):
  - text_encode / text_cache / step_prepare / vae phase walls from the
    qimage-timing lines;
  - the denoise segment decomposed with the ane_block counters, differenced
    per request (they are process-global aggregates; round 30 ran one
    request per process so no differencing was needed there):
    GPU-blocking (wait) = blue, ANE busy (predict + convert) = red,
    GPU work overlapped with the Engine (upper bound, the remainder) = gray;
  - cache reads/writes (encode-cache read, KV load, KV store) are neither
    GPU nor ANE compute: bubble = yellow; a real text encode (miss) is GPU.
A per-step wall strip under each bar shows the 40 step walls (compute vs
skip), proving the denoise trajectory itself is unchanged across arms.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r32_common import load_receipt, ane_per_request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPU = "#1f77b4"
ANE = "#d62728"
OVL = "#bbbbbb"
BUB = "#e5c10e"


def segments(req, ane):
    enc = req.get("text_encode", 0.0)
    tc = req.get("text_cache", 0.0)
    prep = req.get("step_prepare", 0.0)
    den = req.get("denoise_loop", 0.0)
    vae = req.get("vae", 0.0)
    kv_hit = req.get("kv_hit", False)
    kv_load = req.get("kv_load_s", 0.0)
    kv_store = req.get("kv_store_s", 0.0)
    segs = []
    if kv_hit:
        segs.append(("KV load (bubble)", kv_load, BUB))
        rest = max(enc - kv_load, 0.0)
        if rest > 0.005:
            segs.append(("tokenize/misc (bubble)", rest, BUB))
    else:
        if req.get("encode_cache_hit"):
            segs.append(("encode cache read (bubble)", enc, BUB))
        else:
            segs.append(("text encode compute (GPU)", enc, GPU))
        segs.append(("text_cache compute (GPU)", max(tc - kv_store, 0.0), GPU))
        if kv_store > 0.005:
            segs.append(("KV store (bubble)", kv_store, BUB))
    segs.append(("step_prepare (GPU)", prep, GPU))
    den_start = sum(d for _, d, _ in segs)
    if ane and den > 0:
        wait, conv, pred = ane["wait"], ane["convert"], ane["predict"]
        ane_busy = pred + conv
        overlap = max(den - wait - ane_busy, 0.0)
        segs.append(("denoise GPU-blocking (wait)", wait, GPU))
        segs.append(("denoise ANE busy (predict+convert)", ane_busy, ANE))
        segs.append(("denoise GPU overlapped w/ Engine (UB)", overlap, OVL))
    else:
        segs.append(("denoise (GPU)", den, GPU))
    segs.append(("vae (GPU)", vae, GPU))
    return segs, req.get("step_walls_ms", []), den_start


def panel(ax, req, ane, title):
    segs, steps, den_start = segments(req, ane)
    x = 0.0
    for label, dur, color in segs:
        ax.barh(1, dur, left=x, color=color, edgecolor="white", height=0.55)
        if dur > 3.0:
            ax.text(x + dur / 2, 1, f"{label.split(' (')[0]}\n{dur:.1f}s",
                    ha="center", va="center", fontsize=6.5,
                    color="black" if color in (BUB, OVL) else "white")
        x += dur
    gen = req.get("generated_s", x)
    ax.text(x + 0.6, 1, f"{gen:.1f}s", va="center", fontsize=8)
    if steps:
        total = sum(steps) / 1000.0
        sx = den_start
        for ms in steps:
            w = ms / 1000.0
            ax.barh(0, w, left=sx, color="#555555", height=0.30)
            sx += w
        ax.text(den_start, -0.42, f"40 step walls (sum {total:.1f}s)",
                fontsize=6, va="top")
    ax.set_xlim(-0.5, max(x + 6, 25))
    ax.set_ylim(-0.9, 1.7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["steps", "phases"], fontsize=6.5)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("wall seconds inside generate()", fontsize=7)


def main():
    root, before, after, out = sys.argv[1:5]
    rb = load_receipt(root, before)
    ra = load_receipt(root, after)
    ane_b = ane_per_request(rb)
    ane_a = ane_per_request(ra)
    names = rb["request_order"]
    fig, axes = plt.subplots(len(names), 2, figsize=(15, 2.1 * len(names)),
                             squeeze=False)
    for i, n in enumerate(names):
        panel(axes[i][0], rb["requests"][n], ane_b.get(n),
              f"before {before}: {n} (KV off)")
        panel(axes[i][1], ra["requests"][n], ane_a.get(n),
              f"after {after}: {n} (KV on)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GPU, ANE, OVL, BUB)]
    axes[0][0].legend(handles, ["GPU busy (blocking)", "ANE busy",
                                "GPU overlapped w/ Engine (UB)", "bubble (disk/host)"],
                      fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(1.1, 1.65))
    b_seq = rb["requests"]["@sequence"]["s"]
    a_seq = ra["requests"]["@sequence"]["s"]
    fig.suptitle(
        "Round 32 — returning-user (first-request-HIT) session, round-30/31 text-K/V cache "
        f"(one process, 4-request all-HIT session; before seq {b_seq:.1f}s vs after seq {a_seq:.1f}s; "
        "aggregate ane_block counters, round-25 legend)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

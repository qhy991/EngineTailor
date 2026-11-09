#!/usr/bin/env python3
"""Round-30 before/after dual-axis timeline (B+ text-K/V cache).

Usage: timeline_round30.py <r30_dir> <before_arm> <after_arm> <out.png>

Two panels, x = wall seconds inside generate() (the "Generated in" window;
model load excluded on both). Each panel is one render's stacked phase bar:
  - text_encode / text_cache / step_prepare / vae phase walls from the
    qimage-timing lines;
  - the denoise segment decomposed with the shipped aggregate ane_block
    counters using round-25's per-call legend semantics:
    GPU-blocking (wait) = blue, ANE busy (predict + convert) = red,
    GPU work overlapped with the Engine (upper bound, the remainder) = gray;
  - cache reads/writes (encode-cache read, KV load, KV store) are neither
    GPU nor ANE compute: bubble = yellow.
A per-step wall strip under each bar shows the 40 step walls (compute vs
skip), proving the denoise trajectory itself is unchanged by the cache.
"""
import json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPU = "#1f77b4"
ANE = "#d62728"
OVL = "#bbbbbb"
BUB = "#e5c10e"


def receipt(root, arm):
    rec = json.loads((Path(root) / arm / "receipt.json").read_text())
    # vae_decode was missed by the runner's parse (regex said `vae `); read it
    # back off the log.
    log = (Path(root) / arm / "run.log").read_text()
    m = re.findall(r"qimage-timing: vae_decode ([\d.]+)s", log)
    rec["parsed"]["vae"] = [float(x) for x in m]
    return rec


def segments(rec):
    p = rec["parsed"]
    enc = p["text_encode"][-1] if p["text_encode"] else 0.0
    tc = p["text_cache"][-1] if p["text_cache"] else 0.0
    prep = p["step_prepare"][-1] if p["step_prepare"] else 0.0
    den = p["denoise_loop"][-1] if p["denoise_loop"] else 0.0
    vae = p["vae"][-1] if p["vae"] else 0.0
    kv_hit = p["kv_hits"] and p["kv_hits"][0] == "1"
    kv_load = p["kv_load_s"][-1] if p["kv_load_s"] else 0.0
    kv_store = p["kv_store_s"][-1] if p["kv_store_s"] else 0.0
    segs = []
    if kv_hit:
        segs.append(("KV load (bubble)", kv_load, BUB))
        rest = max(enc - kv_load, 0.0)
        if rest > 0.005:
            segs.append(("tokenize/misc (bubble)", rest, BUB))
    else:
        segs.append(("encode cache read (bubble)", enc, BUB))
        segs.append(("text_cache compute (GPU)", max(tc - kv_store, 0.0), GPU))
        if kv_store > 0.005:
            segs.append(("KV store (bubble)", kv_store, BUB))
    segs.append(("step_prepare (GPU)", prep, GPU))
    den_start = sum(d for _, d, _ in segs)
    ab = p["ane_block"]
    if ab and den > 0:
        wait, conv, pred = ab["wait"], ab["convert"], ab["predict"]
        ane = pred + conv
        overlap = max(den - wait - ane, 0.0)
        segs.append(("denoise GPU-blocking (wait)", wait, GPU))
        segs.append(("denoise ANE busy (predict+convert)", ane, ANE))
        segs.append(("denoise GPU overlapped w/ Engine (UB)", overlap, OVL))
    else:
        segs.append(("denoise (GPU)", den, GPU))
    segs.append(("vae (GPU)", vae, GPU))
    return segs, p["steps_ms"], den_start


def panel(ax, rec, title):
    segs, steps, den_start = segments(rec)
    x = 0.0
    for label, dur, color in segs:
        ax.barh(1, dur, left=x, color=color, edgecolor="white", height=0.55,
                label=label)
        if dur > 2.0:
            ax.text(x + dur / 2, 1, f"{label.split(' (')[0]}\n{dur:.1f}s",
                    ha="center", va="center", fontsize=7,
                    color="black" if color in (BUB, OVL) else "white")
        x += dur
    gen = rec["parsed"]["generated"][-1] if rec["parsed"]["generated"] else x
    ax.text(x + 0.6, 1, f"generate {gen:.1f}s", va="center", fontsize=8)
    # Per-step wall strip: x aligned to the denoise segment start.
    if steps:
        total = sum(steps) / 1000.0
        sx = den_start
        for ms in steps:
            w = ms / 1000.0
            ax.barh(0, w, left=sx, color="#555555", height=0.30)
            sx += w
        ax.text(den_start, -0.42, f"40 step walls (sum {total:.1f}s, skips are thin)",
                fontsize=6.5, va="top")
    ax.set_xlim(-0.5, max(x + 8, 30))
    ax.set_ylim(-0.9, 1.7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["steps", "phases"], fontsize=7)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("wall seconds inside generate()")


def main():
    root, before, after, out = sys.argv[1:5]
    rb, ra = receipt(root, before), receipt(root, after)
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.2), sharex=True)
    panel(axes[0], rb, f"before: {before} (KV miss: encode hit + text_cache compute + store)")
    panel(axes[1], ra, f"after: {after} (KV hit: encode + text_cache skipped)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GPU, ANE, OVL, BUB)]
    axes[0].legend(handles, ["GPU busy (blocking)", "ANE busy",
                             "GPU overlapped w/ Engine (UB)", "bubble (disk/host)"],
                   fontsize=7, ncol=4, loc="upper right")
    fig.suptitle("Round 30 B+ text-K/V cache — before/after dual-axis timeline "
                 "(512² long-zh seed 44; aggregate ane_block counters, round-25 legend)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

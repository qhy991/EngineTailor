#!/usr/bin/env python3
"""Round-41 before/after dual-axis timeline for the Clef W1 ANE-share extension.

Reads two `timeline_probe.py --phase forward` receipts (shipped 56% and extended
78.125%) and draws, per arm, the measured per-layer MLP phase segments on two
lanes: GPU busy (non-MLP window, handoff+GPU share, merge) and ANE busy
(predict). Overlap is min(gpu_share, ane); bubble is an exposed ANE tail
(max(ane-gpu_share, 0)) where the GPU is idle waiting for the Neural Engine.

The per-layer segments are measured in the probe's *sync* passes (each segment
fenced, so its duration is isolated); the concurrent ordering shown here is a
reconstruction: GPU-share and ANE-predict start together and merge after both.
The measured natural total is printed beside the reconstructed total, so the
gap between reconstruction and the real schedule is visible, not hidden.

Usage: /usr/bin/python3 timeline_render.py before.json after.json out.png
"""
import json
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

GPU_WINDOW = "#9ecae1"
GPU_SHARE = "#1f77b4"
GPU_MERGE = "#17becf"
ANE = "#d62728"
OVL = "#9467bd"
BUB = "#e5c10e"


def med(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(vals) if vals else 0.0


def load(path):
    data = json.loads(open(path).read())
    clean = {p["pass"] for p in data["passes"]
             if p["mode"] == "sync" and p.get("pass_clean", True)}
    sync = [r for r in data["layer_rows"]
            if r["mode"] == "sync" and r["pass"] in clean]
    natural = [p for p in data["passes"] if p["mode"] == "natural"]
    nlayers = len({r["layer"] for r in sync})
    layers = []
    for i in range(nlayers):
        rows = [r for r in sync if r["layer"] == i]
        layers.append({"layer": i,
                       "window": med(rows, "window_ms"),
                       "gpu": med(rows, "gpu_share_ms"),
                       "ane": med(rows, "ane_ms"),
                       "merge": med(rows, "merge_ms"),
                       "packed_wait": med(rows, "packed_wait_ms")})
    return {"data": data, "layers": layers,
            "sync_total_ms": statistics.median(p["total_ms"] for p in
                                               [p for p in data["passes"] if p["mode"] == "sync"]),
            "natural_total_ms": statistics.median(p["total_ms"] for p in natural) if natural else None,
            "t_actual": data["t_actual"]}


def draw(ax, arm, title):
    layers = arm["layers"]
    cursor = 0.0
    totals = {"window": 0.0, "gpu": 0.0, "ane": 0.0, "merge": 0.0,
              "overlap": 0.0, "bubble": 0.0}
    for row in layers:
        w, g, a, m = row["window"], row["gpu"], row["ane"], row["merge"]
        ov = min(g, a)
        bub = max(a - g, 0.0)
        t0 = cursor
        # GPU lane
        ax.barh(1.0, w, left=t0, height=0.42, color=GPU_WINDOW, edgecolor="none")
        ax.barh(1.0, g, left=t0 + w, height=0.42, color=GPU_SHARE, edgecolor="none")
        ax.barh(1.0, m, left=t0 + w + max(g, a), height=0.42, color=GPU_MERGE, edgecolor="none")
        # ANE lane
        ax.barh(0.0, a, left=t0 + w, height=0.42, color=ANE, edgecolor="none")
        # overlap + bubble on the middle strip
        ax.barh(0.5, ov, left=t0 + w, height=0.16, color=OVL, edgecolor="none")
        if bub > 0:
            ax.barh(0.5, bub, left=t0 + w + g, height=0.16, color=BUB, edgecolor="none")
        for k, v in (("window", w), ("gpu", g), ("ane", a), ("merge", m),
                     ("overlap", ov), ("bubble", bub)):
            totals[k] += v
        cursor = t0 + w + max(g, a) + m
        if row["layer"] % 4 == 0:
            ax.axvline(t0, color="#dddddd", lw=0.4, zorder=0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["ANE busy", "overlap / bubble", "GPU busy"], fontsize=7)
    ax.set_xlim(0, cursor)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlabel("reconstructed wall ms (sum of measured per-layer segments)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title(title, fontsize=8.5, loc="left")
    nat = arm["natural_total_ms"]
    nat_s = f"{nat:.0f} ms" if nat else "n/a"
    sync_s = f"{arm['sync_total_ms']:.0f} ms"
    ax.text(0.995, 0.04,
            f"reconstructed {cursor:.0f} ms vs measured sync total {sync_s} | "
            f"measured natural total {nat_s}\n"
            f"GPU share {totals['gpu']:.0f} | ANE {totals['ane']:.0f} | "
            f"overlap(<=) {totals['overlap']:.0f} | exposed ANE tail {totals['bubble']:.0f} | "
            f"merge {totals['merge']:.0f}\n"
            f"layer-0 pre-MLP window and final norm/LM head are outside the per-layer loop",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
    return totals


def main():
    before_path, after_path, out = sys.argv[1:4]
    before = load(before_path)
    after = load(after_path)
    assert before["t_actual"] == after["t_actual"], "arms measured different token counts"
    t = before["t_actual"]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 5.6), sharex=False)
    def label(arm, prefix):
        d = arm["data"]
        sh = d.get("share", {})
        commit = d.get("source_commit", "?")[:8]
        env = d.get("env", {}) or {}
        override = env.get("CLEF_ANE_INT8") or "default"
        return (f"{prefix}: commit {commit}, ANE {sh.get('ane', '?')}/12288 "
                f"({100.0 * sh.get('ane', 0) / 12288:.3f}%), CLEF_ANE_INT8={override} — T={t}")

    draw(axes[0], before, label(before, "before"))
    draw(axes[1], after, label(after, "after"))
    handles = [Patch(color=GPU_WINDOW), Patch(color=GPU_SHARE), Patch(color=GPU_MERGE),
               Patch(color=ANE), Patch(color=OVL), Patch(color=BUB)]
    axes[0].legend(handles, ["GPU non-MLP window", "GPU MLP share (handoff+GPU)",
                             "GPU merge", "ANE predict", "overlap",
                             "GPU idle waiting for ANE (bubble)"],
                   fontsize=6.2, ncol=3, loc="lower center",
                   bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("Clef W1 ANE-share extension — per-layer dual-axis timeline "
                 "(sync-fenced per-layer segments; concurrent order reconstructed; "
                 "layer-0 pre-MLP window is not separately measured)",
                 fontsize=9.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

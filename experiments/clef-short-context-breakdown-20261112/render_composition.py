#!/usr/bin/env python3
"""Render the issue-#316 composition figure from `analyze_breakdown.py --out` JSON.

Panels:
  1. shipped-default (6880/12288 ANE) additive GPU critical path at T~480 and T~1850;
     the ANE predict is drawn as a separate parallel lane, not stacked into the wall.
  2. the 78.125% candidate (9600/12288) at the same two T, where the ANE predict can
     exceed the GPU share and its exposed tail becomes wall clock.
  3. per-call ANE predict vs tile count with the fitted fixed + per-tile line.

Run with the system python (the measurement venv hides matplotlib via PYTHONNOUSERSITE):
  /usr/bin/python3 render_composition.py summary.json composition.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {
    "encode": "#d9d9d9",
    "embedding": "#bdbdbd",
    "window_gdn": "#6baed6",
    "window_attention": "#2171b5",
    "handoff": "#fdd0a2",
    "gpu_mlp": "#e6550d",
    "merge": "#a63603",
    "final_norm": "#969696",
    "joint_head": "#737373",
    "exposed": "#d62728",
    "unclassified": "#ffffff",
}
LABELS = {
    "encode": "encode/tokenize",
    "embedding": "embedding",
    "window_gdn": "24 GDN layers (mixer+norms+residual)",
    "window_attention": "8 attention layers (mixer+norms+residual)",
    "handoff": "MLP handoff",
    "gpu_mlp": "GPU MLP share",
    "merge": "MLP merge",
    "final_norm": "final norm",
    "joint_head": "joint head",
    "exposed": "exposed ANE tail",
    "unclassified": "unclassified",
}
ORDER = ["encode", "embedding", "window_gdn", "window_attention",
         "handoff", "gpu_mlp", "merge", "final_norm", "joint_head", "unclassified"]


def stack(ax, receipt, title):
    seg = dict(receipt["segments_ms"])
    unclassified = receipt["unclassified_ms"] or 0.0
    seg["unclassified"] = unclassified
    left = 0.0
    for key in ORDER:
        value = seg.get(key, 0.0)
        if value <= 0:
            continue
        ax.barh(0.62, value, left=left, height=0.42, color=COLORS[key],
                edgecolor="black" if key == "unclassified" else "none",
                linewidth=0.6, hatch="//" if key == "unclassified" else None)
        left += value
    total = receipt["natural_total_ms"]
    ane = receipt["ane_parallel"]
    ax.barh(0.18, ane["predict_total_ms"], left=0, height=0.16, color="#9467bd", alpha=0.35,
            edgecolor="#9467bd")
    ax.barh(0.18, ane["overlap_ms"], left=0, height=0.16, color="#9467bd", alpha=0.85)
    if ane["exposed_tail_ms"] > 0.5:
        ax.barh(0.62, ane["exposed_tail_ms"], left=receipt["gpu_critical_path_ms"],
                height=0.42, color=COLORS["exposed"])
    ax.axvline(total, color="black", lw=0.9, ls="--")
    ax.set_yticks([0.18, 0.62])
    ax.set_yticklabels(["ANE predict\n(parallel)", "GPU critical path"], fontsize=7)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(0, max(total, receipt.get("wall_critical_path_ms", receipt["gpu_critical_path_ms"] + ane["exposed_tail_ms"])) * 1.04)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.text(0.995, 0.02,
            f"wall {total:.0f} ms | ANE {ane['predict_total_ms']:.0f} ms "
            f"(overlap {ane['overlap_ms']:.0f}, exposed {ane['exposed_tail_ms']:.0f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))


def main():
    summary = json.loads(open(sys.argv[1]).read())
    out = sys.argv[2]
    receipts = summary["receipts"]
    fit = summary.get("ane_fit")
    shipped = [r for r in receipts if (r.get("share") or {}).get("ane") == 6880]
    candidate = [r for r in receipts if (r.get("share") or {}).get("ane") not in (None, 6880)]
    def pick(rs, target):
        return min(rs, key=lambda r: abs(r["t_actual"] - target)) if rs else None

    arms = [r for r in (pick(shipped, 480), pick(shipped, 1850),
                        pick(candidate, 480), pick(candidate, 1850)) if r]
    arms = list({r["path"]: r for r in arms}.values())
    fig, axes = plt.subplots(len(arms) + 1, 1, figsize=(11.5, 2.05 * len(arms) + 3.2),
                             gridspec_kw={"height_ratios": [1] * len(arms) + [1.45]})
    for ax, r in zip(axes[:-1], arms):
        share = r.get("share") or {}
        ane_share = share.get("ane")
        arm = "shipped 6880/12288" if ane_share == 6880 else "candidate %s/12288" % ane_share
        title = f"{arm}  T={r['t_actual']} ({r['tiles']} tiles)"
        stack(ax, r, title)
    axes[-1].set_title("ANE per-call predict vs tiles (fitted fixed + per-tile)", fontsize=8.5)
    colors = {"6880": "#1f77b4", "9600": "#d62728"}
    for r in receipts:
        share = (r.get("share") or {}).get("ane")
        axes[-1].scatter([r["tiles"]], [r["ane_parallel"]["predict_total_ms"] / 32],
                         s=26, color=colors.get(str(share), "#555555"),
                         label=f"{share}/12288" if share else None, zorder=3)
    if fit:
        xs = [r["tiles"] for r in receipts]
        for share in {str((r.get("share") or {}).get("ane")) for r in receipts}:
            rs = [r for r in receipts if str((r.get("share") or {}).get("ane")) == share]
            if len(rs) < 2:
                continue
            f = fit[share] if share in fit else None
            if f:
                lo, hi = min(xs), max(xs)
                axes[-1].plot([lo, hi],
                              [f["fixed_ms_per_call"] + f["per_tile_ms"] * lo,
                               f["fixed_ms_per_call"] + f["per_tile_ms"] * hi],
                              color=colors.get(share, "#555555"), lw=1.2,
                              label=f"fit {share}: {f['fixed_ms_per_call']:.2f} + "
                                    f"{f['per_tile_ms']:.2f}/tile")
    axes[-1].set_xlabel("tiles (T/128, one call per layer)", fontsize=7)
    axes[-1].set_ylabel("ms per ANE call", fontsize=7)
    axes[-1].tick_params(labelsize=6)
    axes[-1].legend(fontsize=6, frameon=False)
    handles = [Patch(facecolor=COLORS[k], label=LABELS[k]) for k in ORDER if k != "unclassified"]
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="//",
                         label="unclassified (natural - GPU path)"))
    handles.append(Patch(facecolor=COLORS["exposed"], label="exposed ANE tail"))
    handles.append(Patch(facecolor="#9467bd", label="ANE predict (dark = overlapped)"))
    fig.legend(handles=handles, ncol=4, fontsize=6, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=180)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()

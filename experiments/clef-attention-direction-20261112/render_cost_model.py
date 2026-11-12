#!/usr/bin/env python3
"""Render the round 46 attention cost model (CPU only, modeled numbers)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "cost_model.json").read_text())
ROWS = DATA["table_central"]
REG = [r for r in ROWS if r["T"] in (448, 853, 1873, 3514)]
ANCH = [r for r in ROWS if r["T"] in (480, 1850)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

# Panel A: modeled attention composition at the four registered strata.
ts = [r["T"] for r in REG]
proj = [r["proj_ms"] for r in REG]
sdpa = [r["sdpa_ms"] for r in REG]
other = [r["other_ms"] for r in REG]
x = range(len(ts))
ax1.bar(x, proj, width=0.56, label="projections (q/k/v/o)", color="#c8553d")
ax1.bar(x, sdpa, width=0.56, bottom=proj, label="SDPA (QK$^T$+AV)", color="#2b6cb0")
ax1.bar(x, other, width=0.56, bottom=[p + s for p, s in zip(proj, sdpa)],
        label="norms/RoPE/gate/pad", color="#7a7a7a")
for i, r in enumerate(REG):
    ax1.text(i, r["attention_ms"] + 18, f'{r["sdpa_share_attention_pct"]:.0f}% SDPA',
             ha="center", fontsize=8, color="#2b6cb0")
# measured anchors (round 45) as markers, not model output.
anchor_x = [len(ts) + 0.7, len(ts) + 1.7]
ax1.scatter(anchor_x, [r["attention_ms"] for r in ANCH], marker="D", s=36,
            color="black", zorder=5, label="measured anchor (round 45)")
for xx, r in zip(anchor_x, ANCH):
    ax1.annotate(f'T={r["T"]}\n{r["attention_ms"]:.0f} ms',
                 (xx, r["attention_ms"]), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=8)
ax1.set_xticks(list(x) + anchor_x)
ax1.set_xticklabels([f'T={t}' for t in ts] + [f'T={r["T"]}' for r in ANCH], fontsize=8)
ax1.set_ylabel("attention segment (ms, 8 layers)")
ax1.set_title("A. Modeled attention composition (measured anchors)")
ax1.legend(fontsize=7.5, loc="upper left")
ax1.grid(axis="y", alpha=0.25)

# Panel B: same-math ceiling converted to wall share.
tline = [r for r in ROWS if r["T"] in (448, 853, 1873, 3514)]
tt = [r["T"] for r in tline]
ax2.plot(tt, [r["proj_ceiling_wall_pct"] for r in tline], "-o", color="#c8553d",
         label="projection path: perfect same-math GEMM")
ax2.plot(tt, [0.5 * r["proj_ceiling_wall_pct"] for r in tline], "--o",
         color="#c8553d", alpha=0.65, label="projection path: 50% of ideal gap")
ax2.plot(tt, [r["sdpa_ceiling_wall_pct"] for r in tline], "-s", color="#2b6cb0",
         label="SDPA path: perfect same-math kernel")
ax2.plot(tt, [0.5 * r["sdpa_ceiling_wall_pct"] for r in tline], "--s",
         color="#2b6cb0", alpha=0.65, label="SDPA path: 50% of ideal gap")
for y, lab in [(0.81, "A/A floor 2048-4096"), (1.38, "A/A floor 1024-2047"),
               (1.64, "A/A floor 512-1023"), (1.87, "A/A floor 0-511")]:
    ax2.axhline(y, color="#444444", linestyle=":", linewidth=0.9)
    ax2.text(460, y + 0.03, lab, fontsize=6.8, color="#444444", va="bottom")
ax2.set_xscale("log")
ax2.set_xticks(tt)
ax2.set_xticklabels([str(t) for t in tt])
ax2.set_xlabel("request length T (tokens)")
ax2.set_ylabel("max e2e gain (% of wall)")
ax2.set_title("B. Same-math ceiling vs A/A resolution")
ax2.legend(fontsize=7.2, loc="upper left")
ax2.grid(alpha=0.25)

fig.suptitle("Round 46 cost model - modeled, not measured (no device run)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = HERE / "cost_model.png"
fig.savefig(out, dpi=150)
print(f"wrote {out}")

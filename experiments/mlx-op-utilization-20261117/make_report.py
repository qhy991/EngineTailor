#!/usr/bin/env python3
"""Turn probe_ops.py's census JSON into the report's tables.

The point of generating these rather than writing them by hand is that the
PLAN's definitions get applied the same way to every operator:

  plateau value  = the highest utilization across that operator's shape rungs
  plateau onset  = the smallest rung within 95% of the plateau value
  small-shape    = the utilization at the smallest rung

and the verdict line (>=60% good / 40-60% marginal / <40% low) is read off the
plateau value by the same comparison every time.  Nothing here chooses a
metric: probe_ops.py already stamped `metric` on each cell from the roofline
rule, and this only reads it.

    python experiments/mlx-op-utilization-20261117/make_report.py \
        --census /tmp/r104/census.json
"""

from __future__ import annotations

import argparse
import json
import re


GOOD, MARGINAL = 0.60, 0.40


def verdict(u):
    if u is None:
        return "n/a"
    if u >= GOOD:
        return "GOOD"
    if u >= MARGINAL:
        return "MARGINAL"
    return "LOW"


def rung_key(cell):
    """Order rungs by problem size, using the largest integer in the label.

    Shape labels are written so the varying dimension is the token or sequence
    count (M1024, T2304, Tkv4096), which is also the largest number in them.
    """
    nums = [int(x) for x in re.findall(r"\d+", cell["shape"])]
    return (cell["bytes"] or 0, max(nums) if nums else 0)


# The token-count dimension, wherever it appears in a shape label.  Tkv and Tq
# come first so neither is clipped to a bare T.  The lookbehind stops `N4096`
# inside `K4096xN4096` from being read as a count, and \b is unusable here
# because labels run the dimensions together as `T1024xD4096`.
_TOKEN_DIM = re.compile(r"(?<![A-Za-z0-9])(Tkv|Tq|M|T|L)\d+")
_BARE_PAIR = re.compile(r"(?<![A-Za-z0-9])\d+x\d+(?![A-Za-z0-9])")


def group_key(cell):
    """One curve per (op, fixed shape), varying only the token count.

    `gemm.bf16 M1024xK4096xN4096` and `... M448xK4096xN4096` belong to the same
    curve; a different K or N is a different curve.
    """
    s = _TOKEN_DIM.sub(lambda m: m.group(1) + "*", cell["shape"])
    s = _BARE_PAIR.sub("*x*", s)          # softmax labels are `B1 H32 55x55`
    # A GEMV is swept over K, not over a token count: M is pinned at 1 and the
    # weight column depth is what grows the transfer.  K is its rung dimension.
    if cell["op"].startswith("gemv."):
        s = re.sub(r"K\d+", "K*", s)
    # The metric is part of the identity of a curve.  Some operators cross the
    # roofline as the token count grows (sdpa.prefill is bandwidth-bound at
    # Tq=55 and compute-bound by Tq=448), and a plateau taken over a mix of
    # compute-% and bandwidth-% would be comparing two different ceilings.
    return (cell["op"], s, cell["metric"])


DECOMP = ("qmm.", "dequant.", "elemdec.")


def curves(cells):
    out = {}
    for c in cells:
        # The dequant decomposition rows are a time ratio, not a utilization
        # curve, so they get their own table and stay out of this one.
        if c["op"].startswith(DECOMP):
            continue
        if c.get("void") or c.get("utilization") is None:
            continue
        out.setdefault(group_key(c), []).append(c)
    for k in out:
        out[k].sort(key=rung_key)
    return out


def summarize(rows):
    us = [r["utilization"] for r in rows]
    top = max(us)
    onset = next(r for r in rows if r["utilization"] >= 0.95 * top)
    small = rows[0]
    peak = max(rows, key=lambda r: r["utilization"])
    # The size-matched bandwidth reference only means something for a cell the
    # rule put on the bandwidth side; against a compute cell it would be
    # dividing TFLOP/s-derived work by a GB/s ceiling.
    bw = rows[0]["metric"] == "gbs"
    # The family's provenance is the production target it came from, not
    # whichever rung happens to be smallest; curve-only rungs are labelled
    # synthetic and must not relabel a production family.
    real = [r["source"] for r in rows if not r["source"].startswith("synthetic")]
    return {
        "metric": rows[0]["metric"],
        "plateau": top,
        "plateau_at": peak["shape"],
        "onset_at": onset["shape"],
        "small_shape": small["utilization"],
        "small_at": small["shape"],
        "small_floor_sub": small.get("util_floor_sub"),
        "plateau_size_matched": peak.get("util_bw_size_matched") if bw else None,
        "small_size_matched": small.get("util_bw_size_matched") if bw else None,
        "rungs": len(rows),
        "source": real[0] if real else rows[0]["source"],
        "phase": rows[0]["phase"],
        "verdict": verdict(top),
    }


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", required=True)
    args = ap.parse_args()
    d = json.load(open(args.census))

    ce = d["ceilings"]
    fl = d["submission_floor"]
    print("## 本机可实测峰值（分母，本轮实测）\n")
    print("| 量 | 值 | 测法 | 离散度 |")
    print("|---|---|---|---|")
    for r in ce["compute_matmul_bf16"]:
        m = r["shape"][0]
        print(f"| matmul bf16 {m}^3 | {r['tflops']:.4f} TFLOP/s | "
              f"{r['reps']} reps 中位 | {100*r['spread_rel']:.1f}% |")
    for r in ce["stream_rw"]:
        print(f"| stream R+W {r['mb']} MB | {r['gbs']:.1f} GB/s | "
              f"mx.negative, 2*nbytes | {100*r['spread_rel']:.1f}% |")
    for r in ce["stream_read"]:
        print(f"| stream read {r['mb']} MB | {r['gbs']:.1f} GB/s | "
              f"mx.sum, 1*nbytes（仅诊断） | {100*r['spread_rel']:.1f}% |")
    print(f"\n- `C_compute` = **{ce['C_compute_tflops']:.4f} TFLOP/s**")
    print(f"- `C_bw_rw` = **{ce['C_bw_rw_gbs']:.1f} GB/s**（R+W op 的分母）")
    print(f"- `C_bw_read` = {ce['C_bw_read_gbs']:.1f} GB/s（仅诊断）")
    print(f"- `AI*` = {ce['AI_star_flop_per_byte']:.2f} FLOP/byte")
    print(f"- 提交地板 `t_floor` = **{fl['t_floor_ms']:.4f} ms**，"
          f"跨形状跨度 {fl['shape_span_ms']:.4f} ms，"
          f"与形状无关：**{fl['shape_independent']}**")

    cs = curves(d["cells"])
    rows = sorted(((k, summarize(v)) for k, v in cs.items()),
                  key=lambda kv: -kv[1]["plateau"])
    print("\n## 每个 op 的平台值与小 shape 值\n")
    print("| op | 固定形状 | 指标 | 平台值 | 平台档 | 平台起点 | 平台(同尺寸基) | "
          "小 shape 值 | 小 shape 档 | 扣地板后 | 小shape(同尺寸基) | 档数 | 判定 | 来源 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (op, shp, _m), s in rows:
        print(f"| `{op}` | {shp} | {s['metric']} | **{pct(s['plateau'])}** | "
              f"{s['plateau_at']} | {s['onset_at']} | {pct(s['plateau_size_matched'])} | "
              f"{pct(s['small_shape'])} | {s['small_at']} | "
              f"{pct(s['small_floor_sub'])} | {pct(s['small_size_matched'])} | "
              f"{s['rungs']} | {s['verdict']} | {s['source']} |")

    # #488 criterion 3 wants >=4 rungs per operator.  A curve with fewer cannot
    # separate a plateau from a single point, so it is named here instead of
    # being quoted as if it had one.
    thin = [(k, s) for k, s in rows if s["rungs"] < 4]
    if thin:
        print(f"\n**档数 <4 的曲线（不满足判据 3，其「平台值」不得当平台引用）：**")
        for (op, shp, _m), s in thin:
            print(f"- `{op}` {shp}（{s['metric']}）：只有 {s['rungs']} 档")
    else:
        print("\n所有曲线均 ≥4 档（满足判据 3）。")

    n = {"GOOD": 0, "MARGINAL": 0, "LOW": 0}
    for _, s in rows:
        n[s["verdict"]] += 1
    goods = [s["plateau"] for _, s in rows if s["verdict"] == "GOOD"]
    print(f"\nGOOD {n['GOOD']} / MARGINAL {n['MARGINAL']} / LOW {n['LOW']}"
          f"（共 {len(rows)} 条曲线）")
    if goods:
        print(f"GOOD 组的平台区间：{pct(min(goods))} – {pct(max(goods))}")
    for v in ("MARGINAL", "LOW"):
        bad = [(k, s) for k, s in rows if s["verdict"] == v]
        if bad:
            print(f"\n{v}：")
            for (op, shp, _m), s in bad:
                print(f"  - `{op}` {shp}: 平台 {pct(s['plateau'])} "
                      f"({s['metric']})，小 shape {pct(s['small_shape'])}，"
                      f"扣地板 {pct(s['small_floor_sub'])}")

    # A utilization above 100% is not a win, it is a sign that the cell's
    # traffic class does not match the denominator the rule assigned it.  The
    # pre-registered denominator stays (PLAN section 1.2); this names every
    # such cell and shows the read-only ceiling beside it so the mismatch is
    # visible rather than buried.
    over = [c for c in d["cells"]
            if not c.get("void") and (c.get("utilization") or 0) > 1.0]
    print("\n## 超过 100% 的 cell（分母/流量类别不匹配的证据，不是「超过极限」）\n")
    if not over:
        print("无。")
    else:
        print("| op | shape | 指标 | 对 C_bw_rw | 对 C_bw_read（纯读基） | 实测 |")
        print("|---|---|---|---|---|---|")
        for c in sorted(over, key=lambda c: -c["utilization"]):
            rd = (c["gbs"] / ce["C_bw_read_gbs"]) if c["gbs"] else None
            val = (f"{c['gbs']:.1f} GB/s" if c["metric"] == "gbs"
                   else f"{c['tflops']:.3f} TFLOP/s")
            print(f"| `{c['op']}` | {c['shape']} | {c['metric']} | "
                  f"{pct(c['utilization'])} | {pct(rd)} | {val} |")

    print("\n## 段状态\n")
    print("| 段 | cells | wall s | swapouts Δ | thermal | VOID | error |")
    print("|---|---|---|---|---|---|---|")
    for s in d["sections"]:
        print(f"| {s['name']} | {s['cells']} | {s['wall_s']} | "
              f"{s['swapouts_delta']:+d} | {s['after']['thermal']} | "
              f"{s['void']} | {s['error'] or '-'} |")
    print(f"\nwall {d['wall_s']}s，stopped_early_at={d['stopped_early_at']}，"
          f"device={d['machine']['device']}，mlx={d['machine']['mlx']}")

    print("\n## 量化分解（不是利用率）\n")
    dec = [c for c in d["cells"] if c["op"].startswith(("qmm.", "dequant."))]
    if dec:
        print("| M | 融合 qmm ms | 两段式 ms | 融合/两段式 | dequant 单独 ms |")
        print("|---|---|---|---|---|")
        ms = {}
        for c in dec:
            m = re.search(r"M(\d+)", c["shape"])
            ms.setdefault(m.group(1) if m else "-", {})[c["op"]] = c["median_ms"]
        for m, v in ms.items():
            f = v.get("qmm.fused")
            t = v.get("qmm.dequant_then_matmul")
            dq = v.get("dequant.only")
            ratio = f"{f/t:.3f}" if (f and t) else "n/a"
            print(f"| {m} | {f} | {t} | {ratio} | {dq if dq else '-'} |")


if __name__ == "__main__":
    main()

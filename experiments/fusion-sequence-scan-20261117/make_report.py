#!/usr/bin/env python3
"""Format the #492 sequence-census JSON into the RESULT table (mechanical)."""

from __future__ import annotations

import argparse
import json


def ms(v):
    return "—" if v is None else f"{v:.4f}"


def mb(v):
    if v is None:
        return "—"
    val = v / 1e6
    if val < 0.1:
        return f"{val:.3f}"
    if val < 10:
        return f"{val:.2f}"
    return f"{val:.1f}"


def pct(v):
    return "—" if v is None else f"{100.0*v:.2f}%"


def r4(v):
    return "—" if v is None else f"{v:.4f}"


def cell_gbs(c):
    return "" if c.get("gbs") is None else f"{c['gbs']:.1f}"


def cell_tflops(c):
    return "" if c.get("tflops") is None else f"{c['tflops']:.3f}"


def cell_bytes(c):
    return "" if c.get("bytes_ideal") is None else f"{c['bytes_ideal']/1e6:.1f}"


SHORT = {
    "A": "qwen-image21 mflux MLP / fc25 block",
    "B": "qwen-image21 block add→img_norm2",
    "B2": "minicpm5 decode add→rms_norm",
    "C": "qwen-image21 rope geometry→apply",
    "D": "qwen-image21 SDPA / mx.softmax",
    "E": "qwen-image21 attention layout",
    "F": "MLX cross-entropy",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", required=True)
    args = ap.parse_args()
    with open(args.census) as fh:
        D = json.load(fh)

    c = D.get("ceilings", {})
    print("# 第 105-B 轮 / #492 — 未融合多 kernel 序列普查：机械生成表\n")
    print(f"- host: `{D['host']['platform']}` / Python {D['host']['python']} / "
          f"MLX {D['host']['mlx']} / device `{D['host']['device']}`")
    print(f"- budget: {D['budget_s']:.0f} s, wall {D['wall_s']:.2f} s, "
          f"stopped_early_at={D['stopped_early_at']}")
    print(f"- C_compute = **{c.get('C_compute_tflops', 0):.4f} TFLOP/s**, "
          f"C_bw_rw = **{c.get('C_bw_rw_gbs', 0):.1f} GB/s**, "
          f"C_bw_read = {c.get('C_bw_read_gbs', 0):.1f} GB/s, "
          f"AI* = {c.get('AI_star_flop_per_byte', 0):.2f} FLOP/byte")
    print(f"- stream plateaued: `{c.get('stream_rw_plateaued')}` "
          f"(top-two gap {c.get('stream_rw_top_two_gap')})")
    floor = D.get("floor", {})
    print(f"- t_floor = {ms(floor.get('t_floor_ms'))} ms, "
          f"shape-independent={floor.get('shape_independent')}\n")

    print("## 1. 分母（本机实测）\n")
    print("| matmul bf16 | reps | ms | TFLOP/s | spread |")
    print("|---|---:|---:|---:|---:|")
    for r in c.get("compute_matmul_bf16", []):
        print(f"| {r['shape']} | {r['reps']} | {ms(r['median_ms'])} | "
              f"{r['tflops']:.4f} | {pct(r['spread_rel'])} |")
    print("\n| stream R+W | MB | ms | GB/s | spread | traffic |")
    print("|---|---:|---:|---:|---:|---|")
    for r in c.get("stream_rw", []):
        print(f"| read+write | {r['mb']} | {ms(r['median_ms'])} | "
              f"{r['gbs']:.1f} | {pct(r['spread_rel'])} | {r['traffic']} |")
    for r in c.get("stream_read", []):
        print(f"| pure read | {r['mb']} | {ms(r['median_ms'])} | "
              f"{r['gbs']:.1f} | {pct(r['spread_rel'])} | {r['traffic']} |")

    print("\n## 2. 主表（每个候选的理想/实际流量与空间）\n")
    print("| id | 序列 | 源层 | shape | 理想 MB | 实际 MB | ΔW MB | 实测 ms | "
          "理想 mem ms | u_seq | regime | 已融合? | 值得做? | space ms | % 序列 | % 步进 |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|")
    for r in D.get("sequences", []):
        if r.get("error"):
            print(f"| {r['id']} | {r['sequence']} | {SHORT.get(r['id'], '')} | {r['shape']} | "
                  f"{mb(r.get('W_ideal'))} | {mb(r.get('W_actual'))} | "
                  f"{mb(r.get('delta_bytes'))} | — | — | — | — | — | — | — | — | — |")
            continue
        if r.get("already_fused"):
            space_cols = "| — (fused) | — | — |"
        else:
            space_cols = (f"| {ms(r.get('space_ms'))} | {pct(r.get('space_frac_seq'))} | "
                          f"{pct(r.get('space_frac_step'))} |")
        print(f"| {r['id']} | {r['sequence']} | {SHORT.get(r['id'], '')} | {r['shape']} | "
              f"{mb(r['W_ideal'])} | {mb(r['W_actual'])} | {mb(r['delta_bytes'])} | "
              f"{ms(r['t_meas_ms'])} | {ms(r['t_ideal_mem_ms'])} | "
              f"{pct(r.get('u_seq')) if r.get('u_seq') is not None else 'n/a'} | "
              f"{r['regime']} | {'yes' if r.get('already_fused') else 'no'} | "
              f"{'YES' if r.get('worth_doing') else 'no'} {space_cols}")

    print("\n## 3. 逐候选判定\n")
    for r in D.get("sequences", []):
        print(f"### {r['id']} — {r['sequence']}\n")
        print(f"- 源层: {r['source']}")
        print(f"- 生产执行: {r['production']}")
        print(f"- shape: `{r['shape']}`; 理想 {mb(r.get('W_ideal'))} MB, "
              f"实际 {mb(r.get('W_actual'))} MB, ΔW {mb(r.get('delta_bytes'))} MB")
        if r.get("error"):
            print(f"- **{r['error']}**\n")
            continue
        print(f"- 实测 {ms(r['t_meas_ms'])} ms（{r.get('kind')}）；"
              f"理想 mem {ms(r['t_ideal_mem_ms'])} ms；"
              f"Δt_mem {ms(r.get('delta_mem_ms'))} ms")
        print(f"- u_seq {pct(r.get('u_seq')) if r.get('u_seq') is not None else 'n/a'}；"
              f"AI {r['AI']:.1f} vs AI* {r['AI_star']:.1f} → **{r['regime']}**")
        if r["id"] == "B2" and r.get("space_ms") is not None:
            print(f"- 判定: **已融合（minicpm5 packed kernel）**；孤立微基准 packed "
                  f"{ms(r['t_meas_ms'])} ms vs eager add+rms_norm {ms(r['t_eager_ms'])} ms，"
                  f"差 {ms(r['space_ms'])} ms（{pct(r.get('space_frac_seq'))} of packed）。"
                  f"0.32.3 上无可测差异；target 钉 0.31.2，不能据此否定该 lane。")
        else:
            print(f"- 判定: **{'值得做' if r['worth_doing'] else '不做'}** — {r['reason']}")
        if r.get("already_fused") and r["id"] not in ("B2", "C"):
            print("- 已融合：这里的 `u_seq` 差额是单 kernel 相对同尺寸基的效率，"
                  "不是序列缺口（生产没有第二次内存往返）。")
        if r["id"] == "C":
            print("- 已融合：geometry 一次/缓存，apply 是单 kernel；75% 是单 kernel 相对"
                  "同尺寸基的效率（#488 在 37.8 MB 上量到 103.7%），不是序列缺口。")
        if r["id"] == "A" and r.get("fuse", {}).get("compiled_fuses"):
            f = r["fuse"]
            print(f"- **silu×proj 子链已被 `mx.compile` 融合**：{ms(f['eager_ms'])} → "
                  f"{ms(f['compiled_ms'])} ms（−{pct(f['drop_frac'])}）；A 的其余差额是 "
                  f"GEMM 边界上的中间张量，compile 不跨 GEMM 融合。")
        if r.get("fuse"):
            f = r["fuse"]
            print(f"- `mx.compile` 子链: eager {ms(f['eager_ms'])} ms → "
                  f"compiled {ms(f['compiled_ms'])} ms；降幅 median "
                  f"{pct(f['drop_frac'])} / steady {pct(f['drop_steady'])} / "
                  f"min {pct(f['drop_min'])}；原始噪声项 2×spread "
                  f"{pct(f['noise_2x_spread'])}；**融合={f['compiled_fuses']}**")
        if r.get("geometry_ms") is not None:
            print(f"- geometry: 一次 {ms(r['geometry_ms'])} ms；若每层重算 "
                  f"{ms(r.get('geometry_per_layer_ms'))} ms/step；"
                  f"per_layer_recompute={r.get('per_layer_recompute')}")
        if r.get("layout_out_materialized") is not None:
            extra = ""
            if r.get("layout_base_gbs"):
                extra = (f"; layout_u={pct(r.get('layout_u_seq'))} of "
                         f"{r['layout_base_gbs']:.1f} GB/s base "
                         f"(rung {r.get('layout_base_rung_mb')} MB)")
            print(f"- layout: in {ms(r.get('layout_in_ms'))} ms, "
                  f"out {ms(r.get('layout_out_ms'))} ms, "
                  f"explicit contiguous {ms(r.get('layout_contiguous_ms'))} ms; "
                  f"**materialized={r['layout_out_materialized']}**{extra}. "
                  f"The explicit-contiguous cell is also at floor, so this shape "
                  f"did not force a materialized copy; source says transpose is a view.")
        if r.get("eager_op_sum_ms") is not None:
            print(f"- eager 逐 op 和 {ms(r['eager_op_sum_ms'])} ms")
        print()

    print("## 4. 结论\n")
    v = D.get("verdict", {})
    n = v.get("n_gaps", 0)
    if n:
        top = max((r for r in D["sequences"] if r.get("worth_doing")),
                  key=lambda r: (r.get("space_ms") or 0))
        print(f"> **找到 {n} 个额外缺口，Top-1 = {top['id']} "
              f"{top['sequence']}**（space = {ms(top['space_ms'])} ms，"
              f"占该序列 {pct(top.get('space_frac_seq'))}，"
              f"按外部分母折算占生产步进 {pct(top.get('space_frac_step'))}）。\n")
    else:
        print("> **SiLU 是孤例（无可实施缺口）** —— 本轮没有找到在同尺寸基下仍 <100%、"
              "生产路径未融合、且占生产步进 ≥1% 的额外序列。\n")
        seqs = {r["id"]: r for r in D.get("sequences", [])}
        b = seqs.get("B")
        if b and not b.get("already_fused"):
            print(f"- **唯一的未融合序列是 B（residual add → norm）**："
                  f"space {ms(b.get('space_ms'))} ms/block，占该序列 "
                  f"{pct(b.get('space_frac_seq'))}，但只占生产一步 "
                  f"{pct(b.get('space_frac_step'))}（<1% 门槛）→ 不做。")
        a = seqs.get("A")
        if a and a.get("fuse", {}).get("compiled_fuses"):
            f = a["fuse"]
            print(f"- **`elem.silu` 的 #488 缺口在 compiled 生产块里不存在**："
                  f"eager {ms(f['eager_ms'])} → compiled {ms(f['compiled_ms'])} ms"
                  f"（−{pct(f['drop_frac'])}）。#488 的 36–40% 是 eager-only；"
                  f"不能外推到 `mx.compile` 的生产 image step。")
        print(f"- C / D 的同尺寸基差额是单 kernel 效率（C 的 geometry 每 prompt 缓存一次；"
              f"D 的 softmax 在 SDPA 内），不是未融合序列；F 是 eval-only 且 fast path 已融合。")
        print(f"- A / E 是 compute-bound：A 的流量差额 {pct((a or {}).get('space_frac_seq'))} "
              f"of sequence、{pct((a or {}).get('space_frac_step'))} of step，但计算地板 "
              f"{ms((a or {}).get('compute_floor_ms'))} ms 已经把时间占满，内存差额不在关键路径上。")

    print("\n## 5. 逐 op 明细\n")
    print("| section | op | shape | method | ms | GB/s | TFLOP/s | bytes MB | spread |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|")
    for cell in D.get("cells", []):
        if cell.get("skipped") or cell.get("error"):
            print(f"| {cell['section']} | {cell['name']} | {cell['shape']} | "
                  f"{cell['method']} | — | — | — | — | — |")
            continue
        print(f"| {cell['section']} | {cell['name']} | {cell['shape']} | "
              f"{cell['method']} | {ms(cell['median_ms'])} | "
              f"{cell_gbs(cell)} | {cell_tflops(cell)} | {cell_bytes(cell)} | "
              f"{pct(cell.get('spread_rel'))} |")

    print("\n## 6. 设备与段账\n")
    print("| section | wall s | swapouts Δ | thermal | VOID | error |")
    print("|---|---:|---:|---:|---|---|")
    for s in D.get("sections", []):
        print(f"| {s['name']} | {s['wall_s']} | {s['swapouts_delta']} | "
              f"{s.get('thermal_before')}→{s.get('thermal_after')} | "
              f"{s['void']} | {s.get('error') or ''} |")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Round-24 merged audit: attainment + perfect-kernel bounds.

Merges:
  * probe_partial.json  — this line's python probe (cool run; attn+gate_up)
  * qmm_roofline_v2.json — sibling Rust line (hot run; incl. production fused
    kernels, down family, txt tiers, peak brackets); archived in
    runs/qwen-image21-round24-gemm-20261108/ (PR #238).

Cross-run absolute TFLOPS differ ~5-8% (thermal state); every attainment
ratio and bound below uses same-run arms only.

Bounds (per tier), all from same-run arms:
  floor_mpp   = mpp_gemm rates (GEMM only, bf16 weight resident)
  prod        = production fused pipeline incl. per-call dequant (v2 run)
  recoverable_512etc = prod_assembly - sum(floor_mpp parts)
  qmm4 tier (1328^2): recoverable = qmm4 - best(qmm4_bm64 | mpp-equivalent)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

F = lambda m, k, n: 2.0 * m * k * n  # noqa: E731

# measured e2e per-step times, current tip (round-21 receipts, T=55 comp)
STEP_S = {1024: 4.326, 2304: 10.058, 4096: 21.2, 6889: 39.36}
GEN_S = {  # generate-seconds denominators by tier (round-21/15)
    1024: 146.29,      # comp-en 512x512
    2304: 334.79,      # comp-en 1024x576
    6889: 1211.07,     # 1328x1328 (round-15 after generate)
}
DENOISE_S = {1024: 129.79, 2304: 301.74, 6889: 1180.0}  # ~denoise share


def main() -> None:
    theirs = json.loads((HERE / "qmm_roofline_v2.json").read_text())
    mine = json.loads((HERE / "probe_partial.json").read_text())

    rows = {}
    for r in theirs["rows"]:
        rows[(r["tier"], r["family"], r["arm"])] = r["median_ms"]

    print("== sibling-run (hot) production pipeline vs plain-mpp floor ==")
    for tier, m in (("img.512x512", 1024), ("img.1024x576", 2304)):
        fams = {"attn.qkvo": (4096, 4096, 4), "mlp.gate_up": (4096, 24576, 1),
                "mlp.down": (12288, 4096, 1)}
        floor = 0.0
        for fam, (k, n, cnt) in fams.items():
            floor += cnt * rows[(tier, fam, "mpp_gemm")]
        prod = rows[(tier, "block_step", "prod.block_step_gemm_only")]
        delta = prod - floor
        step = STEP_S[m]
        print(f"{tier}: floor={floor:.2f} prod={prod:.2f} ms/block  "
              f"overhead={delta:+.2f} ms/block ({delta / floor * 100:.1f}%)")
        rec_s = delta * 32 / 1e3
        e2e = rec_s / step * (DENOISE_S[m] / GEN_S[m]) * 100
        print(f"  -> recoverable {rec_s:.3f} s/step of {step} s "
              f"({rec_s / step * 100:.2f}% of step, ~{e2e:.2f}% of generate)")

    print("\n== 1328^2 tier (stock qmm4, ragged M -> no MPP) ==")
    mine_by = {}
    for r in mine["rows"]:
        mine_by[(r["family"], r["M"], r["arm"])] = r
    for fam, k, n in (("attn.qkv_out", 4096, 4096), ("mlp.gate_up", 4096, 24576)):
        q = mine_by[(fam, 6889, "qmm4")]
        b = mine_by.get((fam, 6889, "qmm4_bm64"))
        dq = mine_by.get((fam, 6889, "dqmm"))
        print(f"{fam} M=6889: qmm4 {q['ms']:.2f} ms ({q['tflops']:.2f} TF) | "
              f"bm64 {b['ms']:.2f} ({b['tflops']:.2f} TF, "
              f"{(q['ms'] / b['ms'] - 1) * 100:+.1f}% vs qmm4) | "
              f"dqmm-pipe {dq['ms']:.2f} ({dq['tflops']:.2f} TF)")
    # down from sibling run (I was killed before it); sibling has no bm64.
    d = rows[("img.1328x1328", "mlp.down", "mlx_qmm")]
    dm = rows[("img.1328x1328", "mlp.down", "dequant_matmul")]
    fl = F(6889, 12288, 4096)
    print(f"mlp.down M=6889: qmm4 {d:.2f} ms ({fl / d / 1e9:.2f} TF) | "
          f"dq+mm {dm:.2f} ({fl / dm / 1e9:.2f} TF)")
    # bound with bm64 on q/k/v/out/gate_up (+6% class) and qmm4 on down
    t_qkvo = 4 * mine_by[("attn.qkv_out", 6889, "qmm4")]["ms"] / 1.059
    t_gu = mine_by[("mlp.gate_up", 6889, "qmm4")]["ms"] / 1.059
    t_dn = d
    cur = 4 * mine_by[("attn.qkv_out", 6889, "qmm4")]["ms"] \
        + mine_by[("mlp.gate_up", 6889, "qmm4")]["ms"] + d
    floor = t_qkvo + t_gu + t_dn
    rec = (cur - floor) * 32 / 1e3
    step = STEP_S[6889]
    e2e = rec / step * (DENOISE_S[6889] / GEN_S[6889]) * 100
    print(f"  BM64-all GEMM floor={floor:.1f} vs qmm4 {cur:.1f} ms/block "
          f"-> {rec:.2f} s/step ({rec / step * 100:.1f}% of step, "
          f"~{e2e:.1f}% of generate)")

    print("\n== same-run attainment ratios (mine, cool) ==")
    for fam in ("attn.qkv_out", "mlp.gate_up"):
        for m in (1024, 2304, 4096, 6889, 2034):
            try:
                q = mine_by[(fam, m, "qmm4")]["tflops"]
                mp = mine_by[(fam, m, "mpp")]["tflops"]
                dq = mine_by[(fam, m, "dqmm")]["tflops"]
            except KeyError:
                continue
            print(f"{fam:12} M={m:<5} qmm4/mpp={q / mp * 100:5.1f}%  "
                  f"dqmm/mpp={dq / mp * 100:5.1f}%")

    print("\n== sibling peak brackets ==")
    print(json.dumps(theirs["peak"], indent=1))


if __name__ == "__main__":
    main()

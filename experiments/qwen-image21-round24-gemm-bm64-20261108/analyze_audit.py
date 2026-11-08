#!/usr/bin/env python3
"""Analyze the round-24 qmm attainment probe into an audit table.

Computes per (family, M):
  * measured TFLOPS per arm
  * attainment vs the per-family floor arm (mmpre at FLOOR_M rows)
  * dequant share: dequant4 / (dequant4 + mmpre), dqmm vs mmpre
And the bottom-up per-step floor for each image tier:
  step_floor_s = 32 blocks * (t_attn + t_gateup + t_down) per arm mix
compared against the measured current-tip per-step times.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "probe.json"
    d = json.loads(src.read_text())
    rows = d["rows"]

    floors = {}
    for r in rows:
        if r["floor"]:
            floors.setdefault((r["family"], r["arm"]), r)

    def floor_ms(family: str, arm: str) -> float | None:
        f = floors.get((family, arm))
        return None if f is None else f["median_ms"]

    print(f"{'family':12} {'M':>6} {'arm':10} {'ms':>9} {'TFLOPS':>7} "
          f"{'/mmpre_floor':>12} {'/qmm4_floor':>11}")
    table = []
    for r in rows:
        tf = r["flops"] / r["median_ms"] / 1e9
        fl = floor_ms(r["family"], "mmpre")
        fq = floor_ms(r["family"], "qmm4")
        att_mp = None if not fl or r["floor"] else fl * r["flops"] / (
            floors[(r["family"], "mmpre")]["flops"] * r["median_ms"])
        att_q = None if not fq else fq * r["flops"] / (
            floors[(r["family"], "qmm4")]["flops"] * r["median_ms"])
        # attainment vs floor: floor_tflops = flops_floor/median_floor;
        # attainment = tflops / floor_tflops
        floor_tf_mp = (floors[(r["family"], "mmpre")]["flops"] / fl / 1e9
                       if fl else None)
        att_mp = tf / floor_tf_mp if floor_tf_mp else None
        floor_tf_q = (floors[(r["family"], "qmm4")]["flops"] / fq / 1e9
                      if fq else None)
        att_q = tf / floor_tf_q if floor_tf_q else None
        print(f"{r['family']:12} {r['M']:>6} {r['arm']:10} "
              f"{r['median_ms']:>9.3f} {tf:>7.3f} "
              f"{('%+.2f%%' % ((att_mp - 1) * 100)) if att_mp is not None else '':>12} "
              f"{('%+.2f%%' % ((att_q - 1) * 100)) if att_q is not None else '':>11}")
        table.append({**r, "tflops": round(tf, 4),
                      "attain_vs_mmpre_floor": None if att_mp is None else round(att_mp, 4),
                      "attain_vs_qmm4_floor": None if att_q is None else round(att_q, 4)})

    # dequant share per family/M
    print("\n=== dequant share (dequant4 / (dequant4 + mmpre)) ===")
    by = {}
    for r in rows:
        if r["floor"]:
            continue
        by.setdefault((r["family"], r["M"]), {})[r["arm"]] = r["median_ms"]
    for (fam, m), arms in sorted(by.items()):
        if "dequant4" in arms and "mmpre" in arms:
            share = arms["dequant4"] / (arms["dequant4"] + arms["mmpre"]) * 100
            dqmm = arms.get("dqmm")
            print(f"{fam:12} M={m:<6} share={share:5.2f}%  "
                  f"dqmm={dqmm:.3f} vs mmpre={arms['mmpre']:.3f} "
                  f"dqmm_overhead={((dqmm / arms['mmpre']) - 1) * 100:+6.2f}%"
                  if dqmm else f"{fam} M={m} share={share:.2f}%")

    # per-step bottom-up floor (32 blocks), ns = non-step shapes excluded
    print("\n=== per-step bottom-up floor (32 blocks, s) ===")
    BLOCKS = 32
    mixes = {
        "current_tip_fused_approx": {  # fused path: q/k/v/out via mmpre+dq,
            # gate_up swiglu reads in-kernel-decoded bf16: cost ~= mmpre on
            # N=24576 + half-rate decode; approximated as mmpre here,
            # decode priced separately below.
            "attn.qkv_out": "dqmm", "mlp.gate_up": "dqmm",
            "mlp.down": "dqmm"},
        "all_mmpre": {f: "mmpre" for f, _, _ in
                      [(x, 0, 0) for x in ("attn.qkv_out", "mlp.gate_up", "mlp.down")]},
        "all_qmm4": {f: "qmm4" for f in
                     ("attn.qkv_out", "mlp.gate_up", "mlp.down")},
        "all_mpp": {f: "mpp" for f in
                    ("attn.qkv_out", "mlp.gate_up", "mlp.down")},
    }
    for tier in d["tiers"]:
        if tier == 2034:
            continue
        step = {}
        for mix_name, mix in mixes.items():
            total = 0.0
            ok = True
            for fam, arm in mix.items():
                hit = [r for r in rows
                       if r["family"] == fam and r["M"] == tier
                       and not r["floor"] and r["arm"] == arm]
                if not hit:
                    ok = False
                    break
                total += hit[0]["median_ms"]
            if ok:
                step[mix_name] = round(total * BLOCKS / 1e3, 4)
        print(f"M={tier:<6} {step}")

    out = src.with_name("analysis.json")
    out.write_text(json.dumps({"table": table}, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

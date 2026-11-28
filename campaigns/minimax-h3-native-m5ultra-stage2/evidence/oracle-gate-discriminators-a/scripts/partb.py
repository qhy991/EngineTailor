#!/usr/bin/env python
"""oracle-gate-discriminators-a Part B analysis: the M4 bridge tables.

Reads the harness JSON (results/m4-harness.json) and prints, per point and per
sequence segment, the K0 error, every kernel's m4, the three QDQ emulations, and
the emulation-vs-kernel agreement (TASK sections 2B.3 and 2B.4).

    python runs/oracle-gate-discriminators-a/partb.py \
        --harness runs/oracle-gate-discriminators-a/results/m4-harness.json \
        --out runs/oracle-gate-discriminators-a/results/m4-tables.txt

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEGNAMES = ("text/cond", "video", "audio")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harness", default="runs/oracle-gate-discriminators-a/results/m4-harness.json")
    parser.add_argument("--out", default="runs/oracle-gate-discriminators-a/results/m4-tables.txt")
    args = parser.parse_args()

    data = json.loads(Path(args.harness).read_text())
    points = data["points"]
    lines = []

    def emit(s=""):
        lines.append(s)
        print(s)

    emit(f"harness device={data['device']} heads={data['heads']} head_dim={data['head_dim']} "
         f"warmups={data['warmups']} timed={data['timed']} random_inputs={data['random_inputs']}")
    emit(f"points={len(points)}")
    emit()
    emit("== layout pin (K0 MPSGraph BF16 SDPA vs the engine's own SDPA dump) ==")
    emit(f"{'point':10} {'N':>7} {'engine_head_major':>17} {'mismatch':>9} {'rel_l2':>10} {'max_abs':>10}")
    for p in points:
        emit(f"{p['point']:10} {p['N']:>7} {p.get('sdpa_engine_head_major'):>17} "
             f"{p.get('sdpa_vs_engine_mismatch'):>9} {p.get('sdpa_vs_engine_rel_l2'):>10.4g} "
             f"{p.get('sdpa_vs_engine_max_abs'):>10.4g}")
    emit()
    emit("== M4 per point: kernel error - K0 error ==")
    emit(f"{'point':10} {'K0_err':>10} " + " ".join(f"{n:>12}" for n in
         ("K1", "K2", "N1", "qdq_n1", "qdq_q1", "qdq_k2f")))
    names_wanted = ("attn_nax_bf16", "attn_nax_int8qk", "attn_nax_int8_perscale",
                    "qdq_n1", "qdq_q1", "qdq_k2f")
    for p in points:
        by = {k["name"]: k for k in p["kernels"]}
        cells = []
        for n in names_wanted:
            k = by.get(n)
            cells.append(f"{k['m4_rel_l2']:>12.4g}" if k and k.get("status") == "ok" else f"{'-':>12}")
        emit(f"{p['point']:10} {p['k0_err_rel_l2']:>10.4g} " + " ".join(cells))
    emit()
    emit("== per-segment rel-L2 and m4 (text/condition | video | audio) ==")
    for p in points:
        emit(f"-- {p['point']} (N={p['N']})")
        emit(f"   {'row':16} {'seg_rel_l2 [tc, vid, aud]':>44}   {'seg_m4 [tc, vid, aud]':>42}")
        if p.get("k0_seg_rel_l2"):
            emit(f"   {'K0 (reference)':16} [" +
                 ", ".join(f"{v:.4g}" for v in p["k0_seg_rel_l2"]) + "]   [0, 0, 0]")
        for k in p["kernels"]:
            if k.get("status") != "ok":
                continue
            seg = k.get("seg_rel_l2")
            segm = k.get("seg_m4_rel_l2")
            if not seg:
                continue
            emit(f"   {k['name']:16} [" + ", ".join(f"{v:.4g}" for v in seg) + "]   [" +
                 ", ".join(f"{v:.4g}" for v in segm) + "]")
    emit()
    emit("== emulation-vs-kernel agreement (QDQ emulation vs the same numerics' kernel) ==")
    emit("raw = agreement of the two outputs' rel-L2; m4 = agreement of the M4 placement")
    emit(f"{'point':10} {'emulation':10} {'kernel':24} {'raw_rel_l2':>11} {'raw_max_abs':>12} "
         f"{'emul_m4':>10} {'kernel_m4':>10} {'d_m4':>10} {'rel_d_m4':>9}")
    for p in points:
        by = {k['name']: k for k in p['kernels']}
        for k in p["kernels"]:
            if k.get("kind") != "qdq":
                continue
            kern = by.get(k.get("agree_kernel"))
            km4 = kern.get("m4_rel_l2") if kern else None
            em4 = k.get("m4_rel_l2")
            dm4 = (em4 - km4) if (km4 is not None and em4 is not None) else None
            rel = (dm4 / km4) if (dm4 is not None and km4) else None
            emit(f"{p['point']:10} {k['name']:10} {k.get('agree_kernel',''):24} "
                 f"{k.get('agree_rel_l2', float('nan')):>11.5g} {k.get('agree_max_abs', float('nan')):>12.5g} "
                 f"{em4 if em4 is not None else float('nan'):>10.6g} "
                 f"{km4 if km4 is not None else float('nan'):>10.6g} "
                 f"{dm4 if dm4 is not None else float('nan'):>10.3g} "
                 f"{rel if rel is not None else float('nan'):>9.3g}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

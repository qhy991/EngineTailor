#!/usr/bin/env python3
"""Analyze `breakdown_probe.py --phase forward` receipts (issue #316).

For each receipt it builds an additive request budget from the fenced (sync) passes:

  encode | embedding | layer window (GDN + attention + norms/residual) |
  handoff | GPU MLP share | merge | final norm | joint head

Those spans are measured with a fence at every boundary, so they add up to the probe's
measured sync total.  The *natural* passes are the real wall clock; the difference between
the reconstructed GPU critical path and the natural total is reported as `unclassified`
(negative means the fenced reconstruction over-counts, e.g. fence drain/launch bubbles).

The ANE predict is a parallel lane: it runs under the GPU work, so it is reported as
`ane_total` with `ane_overlap` / `ane_exposed` rather than added to the wall.  Across
receipts at different token counts the script fits, per layer,

    ane_ms = fixed_ms_per_call + per_tile_ms * tiles

which is the machine-local answer to "what does one ANE call cost before it does any work".

Usage:
  python analyze_breakdown.py receipts/*.json --out summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def _median(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(values) if values else None


def _sum(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) if values else 0.0


def _clean_passes(data, mode):
    """Clean passes of one mode; drop a single drift outlier >10 % over the others."""
    passes = [p for p in data["passes"] if p["mode"] == mode and p.get("pass_clean", True)]
    if len(passes) >= 3:
        totals = [p["total_ms"] for p in passes]
        for _ in range(2):
            if len(passes) < 3:
                break
            slowest = max(passes, key=lambda p: p["total_ms"])
            others = [p["total_ms"] for p in passes if p is not slowest]
            if slowest["total_ms"] > 1.10 * statistics.median(others):
                passes = [p for p in passes if p is not slowest]
            else:
                break
    return passes


def composition(path):
    data = json.loads(Path(path).read_text())
    sync_passes = _clean_passes(data, "sync")
    natural_passes = _clean_passes(data, "natural")
    if not sync_passes:
        raise ValueError(f"{path}: no clean sync pass")
    selected = {p["pass"] for p in sync_passes}
    natural_selected = {p["pass"] for p in natural_passes}
    rows = data["layer_rows"]

    def med_rows(pred):
        out = {}
        for layer in sorted({r["layer"] for r in rows if r["mode"] == "sync" and r["pass"] in selected}):
            rr = [r for r in rows if r["mode"] == "sync" and r["pass"] in selected and r["layer"] == layer]
            out[layer] = {
                "kind": rr[0].get("layer_kind"),
                "window": _median(r["window_ms"] for r in rr),
                "handoff": _median(r["handoff_ms"] for r in rr),
                "gpu_mlp": _median(r["gpu_mlp_ms"] for r in rr),
                "merge": _median(r["merge_ms"] for r in rr),
                "ane": _median(r["ane_ms"] for r in rr),
                "ane_coreml": _median(r["ane_coreml_ms"] for r in rr),
                "packed_wait": _median(r["packed_wait_ms"] for r in rr),
            }
        return out

    layers = med_rows(None)
    nonzero = [v for v in layers.values() if v["window"] is not None]
    if not nonzero:
        raise ValueError(f"{path}: no layer windows")

    window_gdn = _sum(v["window"] for v in layers.values() if v["kind"] == "gdn")
    window_attn = _sum(v["window"] for v in layers.values() if v["kind"] == "full_attention")
    handoff = _sum(v["handoff"] for v in layers.values())
    gpu_mlp = _sum(v["gpu_mlp"] for v in layers.values())
    merge = _sum(v["merge"] for v in layers.values())
    ane = _sum(v["ane"] for v in layers.values())
    ane_coreml = _sum(v["ane_coreml"] for v in layers.values())
    packed_wait = _sum(v["packed_wait"] for v in layers.values())
    elasticity = _sum(min(v["gpu_mlp"] or 0.0, v["ane"] or 0.0) for v in layers.values())
    exposed = _sum(max((v["ane"] or 0.0) - (v["gpu_mlp"] or 0.0), 0.0) for v in layers.values())

    segments = {}
    for key in ("encode_ms", "embed_ms", "final_norm_ms", "head_ms"):
        segments[key] = _median((p.get("request_segments") or {}).get(key) for p in sync_passes)
    encode = segments["encode_ms"] or 0.0
    embed = segments["embed_ms"] or 0.0
    final_norm = segments["final_norm_ms"] or 0.0
    head = segments["head_ms"] or 0.0

    nat_rows = [r for r in rows if r["mode"] == "natural" and r["pass"] in natural_selected]
    ane_nat = _median(r["ane_ms"] for r in nat_rows)
    ane_nat_coreml = _median(r["ane_coreml_ms"] for r in nat_rows)
    n_layers = len(layers)

    gpu_path = (encode + embed + window_gdn + window_attn + handoff + gpu_mlp
                + merge + final_norm + head)
    wall_critical = gpu_path + exposed   # exposed ANE replaces a smaller GPU share per layer
    # The MLP phase as the issue means it: handoff + max(GPU share, ANE predict) + merge.
    # On the shipped split the ANE is hidden, so this equals handoff+GPU+merge; on the
    # 78.125% candidate the exposed ANE tail makes the max pick the Engine for some layers.
    mlp_path = _sum((v["handoff"] or 0.0) + max(v["gpu_mlp"] or 0.0, v["ane"] or 0.0)
                    + (v["merge"] or 0.0) for v in layers.values())
    serial_reconstructed = gpu_path + ane + packed_wait
    sync_total = _median(p["total_ms"] for p in sync_passes)
    natural_total = _median(p["total_ms"] for p in natural_passes) if natural_passes else None

    names = {
        "encode": encode,
        "embedding": embed,
        "window_gdn": window_gdn,
        "window_attention": window_attn,
        "handoff": handoff,
        "gpu_mlp": gpu_mlp,
        "merge": merge,
        "final_norm": final_norm,
        "joint_head": head,
    }
    out = {
        "path": str(path),
        "t_actual": data["t_actual"],
        "tiles": math.ceil(data["t_actual"] / 128),
        "share": data.get("share"),
        "source_commit": data.get("source_commit"),
        "sync_passes": [p["pass"] for p in sync_passes],
        "natural_passes": [p["pass"] for p in natural_passes],
        "sync_total_ms": sync_total,
        "natural_total_ms": natural_total,
        "segments_ms": {k: round(v, 2) for k, v in names.items()},
        "gpu_critical_path_ms": round(gpu_path, 2),
        "mlp_critical_path_ms": round(mlp_path, 2),
        "mlp_share_pct": round(100.0 * mlp_path / natural_total, 2) if natural_total else None,
        "serial_reconstructed_ms": round(serial_reconstructed, 2),
        "serial_residual_ms": None if sync_total is None else round(sync_total - serial_reconstructed, 2),
        "wall_critical_path_ms": round(wall_critical, 2),
        "unclassified_ms": None if natural_total is None else round(natural_total - wall_critical, 2),
        "ane_parallel": {
            "calls": n_layers,
            # Natural-mode per-call wall is the real predict+join cost; the sync per-layer
            # sum is inflated by the fence and is kept only for the overlap/exposed estimate.
            "predict_total_ms": round(ane_nat * n_layers, 2) if ane_nat is not None else round(ane, 2),
            "sync_predict_total_ms": round(ane, 2),
            "coreml_total_ms": round(ane_nat_coreml * n_layers, 2) if ane_nat_coreml is not None else round(ane_coreml, 2),
            "wall_minus_coreml_total_ms": round((ane_nat - ane_nat_coreml) * n_layers, 2)
            if ane_nat is not None and ane_nat_coreml is not None else None,
            "overlap_ms": round(elasticity, 2),
            "exposed_tail_ms": round(exposed, 2),
            "exposed_is_fenced_estimate": True,
            "hidden_frac": round(elasticity / ane, 4) if ane else None,
            "packed_wait_total_ms": round(packed_wait, 2),
        },
        "ane_natural": {
            "calls_sampled": len(nat_rows),
            "per_call_wall_ms": round(ane_nat, 3) if ane_nat is not None else None,
            "per_call_coreml_ms": round(ane_nat_coreml, 3) if ane_nat_coreml is not None else None,
        },
        "percent_of_natural": {
            k: (round(100.0 * v / natural_total, 2) if natural_total else None)
            for k, v in names.items()
        },
        "layers": {
            "window_gdn_per_layer_ms": round(window_gdn / max(sum(1 for v in layers.values()
                                                                   if v["kind"] == "gdn"), 1), 2),
            "window_attention_per_layer_ms": round(window_attn / max(sum(1 for v in layers.values()
                                                                         if v["kind"] == "full_attention"), 1), 2),
            "gpu_mlp_per_layer_ms": round(gpu_mlp / len(layers), 2) if layers else None,
            "ane_per_layer_ms": round(ane / len(layers), 2) if layers else None,
            "handoff_per_layer_ms": round(handoff / len(layers), 2) if layers else None,
            "merge_per_layer_ms": round(merge / len(layers), 2) if layers else None,
        },
        "per_layer": {str(k): {kk: (None if vv is None else round(vv, 3))
                               for kk, vv in v.items() if kk != "kind"} | {"kind": v["kind"]}
                      for k, v in layers.items()},
    }
    if natural_total:
        out["percent_of_natural"]["exposed_ane"] = round(100.0 * exposed / natural_total, 2)
        out["percent_of_natural"]["unclassified"] = round(100.0 * (natural_total - wall_critical) / natural_total, 2)
    return out


def ane_fit(receipts):
    """Per-share, per-layer OLS fit ane_ms = fixed + per_tile*tiles over receipts at different T."""
    groups = {}
    for r in receipts:
        key = str((r.get("share") or {}).get("ane"))
        groups.setdefault(key, []).append(r)
    fits = {key: _fit_group(rs) for key, rs in groups.items()}
    fits = {k: v for k, v in fits.items() if v}
    return fits or None


def _fit_group(receipts):
    """Fit ane per call = fixed + per_tile*tiles.

    Primary fit: one point per T, the median of every natural per-call wall sample at that T.
    Secondary: per-layer fits across T (reported in `fits` for inspection only).
    """
    usable = [r for r in receipts if (r.get("ane_natural") or {}).get("per_call_wall_ms") is not None]
    per_t = [(r["tiles"], r["ane_natural"]["per_call_wall_ms"],
              r["ane_natural"].get("per_call_coreml_ms")) for r in usable]
    per_t = sorted({(t, w, c) for t, w, c in per_t})
    if len(per_t) < 3:
        return None
    xs = [p[0] for p in per_t]
    ys = [p[1] for p in per_t]
    cs = [p[2] for p in per_t]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    fixed = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (fixed + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else None
    my_c = sum(c for c in cs if c is not None) / max(sum(1 for c in cs if c is not None), 1)
    sxy_c = sum((x - mx) * (c - my_c) for x, c in zip(xs, cs) if c is not None)
    sxx_c = sum((x - mx) ** 2 for x, c in zip(xs, cs) if c is not None)
    slope_c = sxy_c / sxx_c if sxx_c else None
    fixed_c = my_c - slope_c * mx if slope_c is not None else None
    # Per-layer secondary fit (inspection only; the fence adds layer-level noise).
    common = set(usable[0]["per_layer"])
    for r in usable[1:]:
        common &= set(r["per_layer"])
    layer_fits = []
    for layer in sorted(common, key=int):
        lx, ly = [], []
        for r in usable:
            row = r["per_layer"][layer]
            if row.get("ane") is None:
                continue
            lx.append(r["tiles"])
            ly.append(row["ane"])
        if len(lx) < 3 or len(set(lx)) < 2:
            continue
        lmx = sum(lx) / len(lx)
        lmy = sum(ly) / len(ly)
        lsxx = sum((x - lmx) ** 2 for x in lx)
        if not lsxx:
            continue
        lslope = sum((x - lmx) * (y - lmy) for x, y in zip(lx, ly)) / lsxx
        layer_fits.append({"layer": int(layer), "fixed_ms": lmy - lslope * lmx,
                           "per_tile_ms": lslope})
    return {
        "points": [{"tiles": t, "per_call_wall_ms": round(w, 3),
                    "per_call_coreml_ms": None if c is None else round(c, 3)}
                   for t, w, c in sorted(per_t)],
        "fixed_ms_per_call": round(fixed, 3),
        "per_tile_ms": round(slope, 3),
        "r2": round(r2, 4) if r2 is not None else None,
        "calls_per_request": 32,
        "fixed_cost_per_request_ms": round(fixed * 32, 1),
        "coreml_fixed_ms_per_call": None if fixed_c is None else round(fixed_c, 3),
        "coreml_per_tile_ms": None if slope_c is None else round(slope_c, 3),
        "per_layer_fits": layer_fits,
    }

def print_markdown(result, fit=None):
    r = result
    t = r["t_actual"]
    print(f"\n## T={t} tokens ({r['tiles']} tiles, ANE share {r['share']})\n")
    total = r["natural_total_ms"]
    print(f"natural wall **{total:.0f} ms**; sync total {r['sync_total_ms']:.0f} ms; "
          f"reconstructed serial {r['serial_reconstructed_ms']:.0f} ms "
          f"(residual {r['serial_residual_ms']:+.0f} ms); "
          f"GPU critical path {r['gpu_critical_path_ms']:.0f} ms; "
          f"MLP phase **{r['mlp_critical_path_ms']:.0f} ms = {r['mlp_share_pct']:.1f}% of wall**\n")
    print("| segment | ms | % of natural wall |")
    print("|---|---:|---:|")
    for key, label in (("encode", "request encode/tokenize"), ("embedding", "embedding"),
                       ("window_gdn", "layer window: 24 GDN"), ("window_attention", "layer window: 8 attention"),
                       ("handoff", "MLP handoff"), ("gpu_mlp", "GPU MLP share"),
                       ("merge", "MLP merge"), ("final_norm", "final norm"),
                       ("joint_head", "joint head")):
        pct = r["percent_of_natural"].get(key)
        print(f"| {label} | {r['segments_ms'][key]:.1f} | {pct:.1f}% |")
    if r["ane_parallel"]["exposed_tail_ms"] > 0.5:
        print(f"| exposed ANE tail (wall) | {r['ane_parallel']['exposed_tail_ms']:.1f} | "
              f"{r['percent_of_natural'].get('exposed_ane', 0):.1f}% |")
    print(f"| ANE predict total (parallel lane, natural per-call) | {r['ane_parallel']['predict_total_ms']:.1f} | "
          f"overlap {r['ane_parallel']['overlap_ms']:.1f} ms |")
    print(f"| unclassified (natural - wall critical) | {r['unclassified_ms']:+.1f} | "
          f"{r['percent_of_natural'].get('unclassified', 0):+.1f}% |")
    if fit:
        for share, f in fit.items():
            print(f"\nANE {share}/12288 per call: fixed **{f['fixed_ms_per_call']:.2f} ms** + "
                  f"{f['per_tile_ms']:.2f} ms/tile (R² {f['r2']}), "
                  f"CoreML-only fixed {f['coreml_fixed_ms_per_call']:.2f} ms; "
                  f"32 calls → {f['fixed_cost_per_request_ms']:.0f} ms fixed per request.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    results = [composition(path) for path in args.receipts]
    fit = ane_fit(results)
    for r in results:
        print_markdown(r)
    if fit:
        print("\n## ANE per-call fit\n")
        print(json.dumps({k: v for k, v in fit.items() if k != "fits"}, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"receipts": results, "ane_fit": fit}, indent=2) + "\n")
        print(f"\n[done] {args.out}")


if __name__ == "__main__":
    main()

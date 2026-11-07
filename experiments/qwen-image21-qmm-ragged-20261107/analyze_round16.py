#!/usr/bin/env python3
"""Analysis for #214 round 16 (qmm BM64 ragged-M) receipts.

Reads experiments/qwen-image21-qmm-ragged-20261107/runs/r16-ragged/*/receipt.json
and writes analysis_round16.json next to this script.  Prints the A/A table
(candidate vs stock reference per tier) and the 1328^2 AB/BA pairing.

Falsifiers (see DESIGN.md):
  F1 bit-exact   -- candidate rgb_sha256 == reference rgb_sha256 per tier
  F2 perf/memory -- A (ragged on) faster than B (ragged off) in both pairings;
                    no tier gains > 0.1 GB mlx peak; arm-internal Swapouts 0
  F3 hygiene     -- 1328^2 candidate tiled_calls == 461, ragged_calls == 461
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "r16-ragged"

TIERS = (("512x512", "512²"), ("1024x576", "1024×576"), ("1328x1328", "1328²"))
ROUND15_AFTER_1328 = 1214.46  # s, round-15 tip arm (BM64 all-fallback + sc 0.25)


def load(name: str) -> dict | None:
    path = RUNS / name / "receipt.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def arm_row(name: str) -> dict:
    r = load(name)
    if r is None:
        return {"name": name, "status": "missing"}
    qmm_rcpt = r.get("qmm_bm64") or {}
    sc = r.get("step_cache") or {}
    swap_delta = None
    if r.get("swap_mb_before") is not None and r.get("swap_mb_after") is not None:
        swap_delta = round(r["swap_mb_after"] - r["swap_mb_before"], 2)
    return {
        "name": name,
        "status": r.get("status"),
        "process_s": r.get("process_seconds"),
        "generate_s": r.get("generate_seconds"),
        "rgb_sha256": (r.get("rgb_sha256") or "")[:16],
        "mlx_peak_gb": (None if r.get("mlx_peak_bytes") is None
                        else round(r["mlx_peak_bytes"] / 1e9, 3)),
        "max_rss_gb": (None if r.get("max_rss_bytes") is None
                       else round(r["max_rss_bytes"] / 1e9, 3)),
        "swap_delta_mb": swap_delta,
        "qmm": {
            "installed": qmm_rcpt.get("installed"),
            "ragged": qmm_rcpt.get("ragged"),
            "tiled_calls": qmm_rcpt.get("tiled_calls"),
            "ragged_calls": qmm_rcpt.get("ragged_calls"),
            "fallback_calls": qmm_rcpt.get("fallback_calls"),
            "fallback_reasons": qmm_rcpt.get("fallback_reasons"),
        },
        "step_cache_reused": sc.get("reuse_hits"),
    }


def main() -> int:
    out: dict = {"arms": {}, "aa": [], "abba": None, "falsifiers": {}}

    print("== arms ==")
    for name in (
        "aa-cand-512x512", "aa-ref-512x512",
        "aa-cand-1024x576", "aa-ref-1024x576",
        "aa-cand-1328x1328", "aa-ref-1328x1328",
        "abba-A1-1328x1328", "abba-B1-1328x1328",
        "abba-B2-1328x1328", "abba-A2-1328x1328",
    ):
        row = arm_row(name)
        out["arms"][name] = row
        print(json.dumps(row, ensure_ascii=False))

    print("\n== A/A (F1: candidate == stock reference) ==")
    f1_ok = True
    for key, label in TIERS:
        cand = out["arms"][f"aa-cand-{key}"]
        ref = out["arms"][f"aa-ref-{key}"]
        if cand.get("status") != "complete" or ref.get("status") != "complete":
            out["aa"].append({"tier": label, "complete": False})
            print(f"  {label}: INCOMPLETE")
            f1_ok = False
            continue
        exact = cand["rgb_sha256"] == ref["rgb_sha256"]
        f1_ok = f1_ok and exact
        out["aa"].append({
            "tier": label,
            "complete": True,
            "bit_exact": exact,
            "cand_rgb": cand["rgb_sha256"],
            "ref_rgb": ref["rgb_sha256"],
            "cand_process_s": cand["process_s"],
            "ref_process_s": ref["process_s"],
            "cand_peak_gb": cand["mlx_peak_gb"],
            "ref_peak_gb": ref["mlx_peak_gb"],
        })
        print(f"  {label}: bit_exact={exact}  "
              f"cand {cand['process_s']:.2f} s / ref {ref['process_s']:.2f} s  "
              f"peak {cand['mlx_peak_gb']}/{ref['mlx_peak_gb']} GB")

    print("\n== 1328² AB/BA (F2/F3) ==")
    a1, b1 = out["arms"]["abba-A1-1328x1328"], out["arms"]["abba-B1-1328x1328"]
    b2, a2 = out["arms"]["abba-B2-1328x1328"], out["arms"]["abba-A2-1328x1328"]
    f2_ok = f3_ok = None
    if all(x.get("status") == "complete" for x in (a1, b1, b2, a2)):
        pair1 = b1["process_s"] / a1["process_s"]   # >1 => A faster
        pair2 = b2["process_s"] / a2["process_s"]
        mean_ratio = (pair1 + pair2) / 2.0
        mean_a = (a1["process_s"] + a2["process_s"]) / 2.0
        mean_b = (b1["process_s"] + b2["process_s"]) / 2.0
        out["abba"] = {
            "A1_s": a1["process_s"], "B1_s": b1["process_s"],
            "B2_s": b2["process_s"], "A2_s": a2["process_s"],
            "pair1_B_over_A": round(pair1, 4),
            "pair2_B_over_A": round(pair2, 4),
            "mean_B_over_A": round(mean_ratio, 4),
            "mean_A_s": round(mean_a, 2),
            "mean_B_s": round(mean_b, 2),
            "expected_B_s": ROUND15_AFTER_1328,
            "a_peak_gb": [a1["mlx_peak_gb"], a2["mlx_peak_gb"]],
            "b_peak_gb": [b1["mlx_peak_gb"], b2["mlx_peak_gb"]],
            "a_ragged_calls": [a1["qmm"]["ragged_calls"], a2["qmm"]["ragged_calls"]],
            "a_tiled_calls": [a1["qmm"]["tiled_calls"], a2["qmm"]["tiled_calls"]],
            "b_tiled_calls": [b1["qmm"]["tiled_calls"], b2["qmm"]["tiled_calls"]],
        }
        f2_ok = mean_ratio > 1.0
        f3_ok = (all(x == 461 for x in out["abba"]["a_tiled_calls"])
                 and all(x == 461 for x in out["abba"]["a_ragged_calls"])
                 and all(x == 0 for x in out["abba"]["b_tiled_calls"]))
        print(json.dumps(out["abba"], ensure_ascii=False, indent=2))
        print(f"  mean B/A = {mean_ratio:.4f}  (A mean {mean_a:.2f} s vs "
              f"B mean {mean_b:.2f} s; round-15 after = {ROUND15_AFTER_1328} s)")
    else:
        print("  INCOMPLETE")

    out["falsifiers"] = {"F1_bit_exact": f1_ok, "F2_perf": f2_ok, "F3_hygiene": f3_ok}
    (HERE / "analysis_round16.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'analysis_round16.json'}")
    print(f"F1={f1_ok} F2={f2_ok} F3={f3_ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

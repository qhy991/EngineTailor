#!/usr/bin/env python3
"""Round 16 (#214): BM64 ragged-M analysis.

Reads receipts from runs/r16-ragged/<arm>/receipt.json and checks the frozen
falsifiers from the issue #214 comment:

* F2 bit-level: 512^2 ragged-on/off rgb == round-15 after frozen full hash;
  1024x576 ragged-on == ragged-off (in-round A/A) and matches the round-11
  combined-baseline prefix d9534f86; 1328^2 ragged-on rgb == round-15 after
  frozen full hash.
* qmm receipts: ragged-on 1328^2 must show tiled_calls == 224, ragged_calls
  == 224 and NO M_not_divisible_by_BM fallback; ragged-off must reproduce the
  round-15 receipt exactly (tiled_calls 0, M_not_divisible_by_BM 224).
* F3 perf: 1328^2 pairs (A1,B1) and (B2,A2) both positive (B faster than A).

Prints a comparison table and writes analysis_round16.json next to receipts.
"""
import json
import math
import statistics as st
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "r16-ragged"

# Frozen references (see runs/qwen-image21-round15-hires-3tier-validate-20261107
# and runs/qwen-image21-round11-highres-path-baseline-20261106).
FROZEN_512_AFTER = "33cf2be0823b3d485d47eeac18bcfa09f81754d98ad37ba354a4f34125caff91"
FROZEN_1328_AFTER = "0ef686a125ec59986ffc1abc7b3425ae656598d948003cc1e057e301d1079850"
FROZEN_576_PREFIX = "d9534f86"  # round-11 combined baseline (BM64+sc0.25, 1024x576)

CORRECTNESS_ARMS = ["c-512-ragged-on", "c-512-ragged-off",
                    "c-576-ragged-on", "c-576-ragged-off"]
PERF_ARMS = ["A1-1328-ragged-off", "B1-1328-ragged-on",
             "B2-1328-ragged-on", "A2-1328-ragged-off"]


def load(arm: str):
    p = RUNS / arm / "receipt.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def per_step_median(receipt):
    rows = receipt.get("per_step") or []
    reused = set((receipt.get("step_cache") or {}).get("reused_steps") or [])
    vals = [
        r.get("eval_ms")
        for r in rows
        if r.get("eval_ms") is not None and r.get("t") != 0 and r.get("t") not in reused
    ]
    return (st.median(vals) if vals else None), len(vals)


def gb(b):
    return round(b / 2**30, 2)


checks = []
rows = {}
for arm in CORRECTNESS_ARMS + PERF_ARMS:
    r = load(arm)
    rows[arm] = r
    if not r:
        checks.append({"arm": arm, "ok": False, "check": "receipt present"})
        continue
    q = r.get("qmm_bm64") or {}
    entry = {
        "arm": arm,
        "rgb_sha256": r.get("rgb_sha256"),
        "process_seconds": r.get("process_seconds"),
        "generate_seconds": r.get("generate_seconds"),
        "vae_seconds": r.get("vae_seconds"),
        "mlx_peak_gb": gb(r.get("mlx_peak_bytes", 0)),
        "max_rss_gb": gb(r.get("max_rss_bytes", 0)),
        "swap_mb_before": r.get("swap_mb_before"),
        "swap_mb_after": r.get("swap_mb_after"),
        "qmm_tiled_calls": q.get("tiled_calls"),
        "qmm_ragged_calls": q.get("ragged_calls"),
        "qmm_fallback_reasons": q.get("fallback_reasons"),
        "step_cache_reused": (r.get("step_cache") or {}).get("reuse_hits"),
    }
    med, n = per_step_median(r)
    entry["per_step_median_ms"] = med
    checks.append({"arm": arm, "ok": True, "check": "receipt present", **entry})

# ---- F2 bit-level checks ---------------------------------------------------
def add_check(name, ok, detail):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


r = rows.get("c-512-ragged-on") or {}
add_check("F2 512 ragged-on == frozen round-15 after",
          r.get("rgb_sha256") == FROZEN_512_AFTER, r.get("rgb_sha256"))
r = rows.get("c-512-ragged-off") or {}
add_check("F2 512 ragged-off == frozen round-15 after",
          r.get("rgb_sha256") == FROZEN_512_AFTER, r.get("rgb_sha256"))
on = (rows.get("c-576-ragged-on") or {}).get("rgb_sha256")
off = (rows.get("c-576-ragged-off") or {}).get("rgb_sha256")
add_check("F2 576 ragged-on == ragged-off (in-round A/A)", on is not None and on == off,
          {"on": on, "off": off})
add_check("F2 576 matches round-11 combined-baseline prefix",
          isinstance(on, str) and on.startswith(FROZEN_576_PREFIX), on)
for arm in ("B1-1328-ragged-on", "B2-1328-ragged-on"):
    r = rows.get(arm) or {}
    add_check(f"F2 1328 {arm} == frozen round-15 after",
              r.get("rgb_sha256") == FROZEN_1328_AFTER, r.get("rgb_sha256"))
for arm in ("A1-1328-ragged-off", "A2-1328-ragged-off"):
    r = rows.get(arm) or {}
    add_check(f"1328 {arm} (A arm) == frozen round-15 after (path unchanged)",
              r.get("rgb_sha256") == FROZEN_1328_AFTER, r.get("rgb_sha256"))

# ---- qmm receipt checks -----------------------------------------------------
for arm in ("B1-1328-ragged-on", "B2-1328-ragged-on"):
    q = (rows.get(arm) or {}).get("qmm_bm64") or {}
    reasons = q.get("fallback_reasons") or {}
    add_check(f"1328 {arm} tiled==224 ragged==224 no-M-fallback",
              q.get("tiled_calls") == 224 and q.get("ragged_calls") == 224
              and "M_not_divisible_by_BM" not in reasons,
              {"tiled": q.get("tiled_calls"), "ragged": q.get("ragged_calls"),
               "fallback": reasons})
for arm in ("A1-1328-ragged-off", "A2-1328-ragged-off"):
    q = (rows.get(arm) or {}).get("qmm_bm64") or {}
    reasons = q.get("fallback_reasons") or {}
    add_check(f"1328 {arm} reproduces round-15 (tiled 0, M-fallback 224)",
              q.get("tiled_calls") == 0
              and reasons.get("M_not_divisible_by_BM") == 224,
              {"tiled": q.get("tiled_calls"), "fallback": reasons})

# ---- F3 perf pairs ----------------------------------------------------------
pairs = []
for a_arm, b_arm in (("A1-1328-ragged-off", "B1-1328-ragged-on"),
                     ("A2-1328-ragged-off", "B2-1328-ragged-on")):
    A, B = rows.get(a_arm), rows.get(b_arm)
    if not A or not B:
        continue
    d = B["process_seconds"] - A["process_seconds"]
    dp = d / A["process_seconds"] * 100
    pairs.append({"pair": f"{a_arm} vs {b_arm}",
                  "A_process_s": round(A["process_seconds"], 2),
                  "B_process_s": round(B["process_seconds"], 2),
                  "delta_s": round(d, 2), "delta_pct": round(dp, 2),
                  "positive": d < 0})
if len(pairs) == 2 and all(p["positive"] for p in pairs):
    geo = math.sqrt(pairs[0]["delta_pct"] * pairs[1]["delta_pct"])
    add_check("F3 1328 AB/BA both positive", True,
              {"pairs": pairs, "geomean_delta_pct": round(geo, 2)})
else:
    add_check("F3 1328 AB/BA both positive", False, {"pairs": pairs})

# ---- report -----------------------------------------------------------------
print(f"{'arm':<22}{'process s':>11}{'per-step ms':>13}{'VAE s':>8}"
      f"{'peak GB':>9}{'tiled':>7}{'ragged':>8}")
print("-" * 78)
for arm in CORRECTNESS_ARMS + PERF_ARMS:
    e = next((c for c in checks if c.get("arm") == arm and "process_seconds" in c), None)
    if not e:
        print(f"{arm:<22}  MISSING")
        continue
    med = f"{e['per_step_median_ms']:.0f}" if e.get("per_step_median_ms") else "n/a"
    print(f"{arm:<22}{e['process_seconds']:>11.2f}{med:>13}{e['vae_seconds']:>8.2f}"
          f"{e['mlx_peak_gb']:>9.2f}{e['qmm_tiled_calls'] or 0:>7}"
          f"{e['qmm_ragged_calls'] or 0:>8}")

print("\nchecks:")
all_ok = True
for c in checks:
    if "process_seconds" in c:
        continue
    all_ok = all_ok and c["ok"]
    print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['check']}: {c.get('detail')}")
print(f"\nALL_OK={all_ok}")

out = RUNS / "analysis_round16.json"
out.write_text(json.dumps({"checks": checks}, indent=2))
print(f"wrote {out}")
raise SystemExit(0 if all_ok else 1)

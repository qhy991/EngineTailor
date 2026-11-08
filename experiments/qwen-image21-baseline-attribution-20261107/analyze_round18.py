#!/usr/bin/env python3
"""Round 18 (#220): L0/L1 re-baseline analysis + attribution decomposition.

Reads /tmp/r18/<arm>/receipt.json (12 arms) and emits:
  1. per-line per-tier L0/L1 measurement table (time, per-step, peak, swap,
     hashes, hygiene);
  2. attribution decomposition of the L0->L1 delta into
       upstream features  (step-cache; ApxInf MPP + fused DiT blocks)
       our engine changes (mflux BM64 retile; ApxInf text-encoder prefetch)
     using only this round's paired arms (per-step medians on computed steps,
     reused-step counts, encode-segment recorder);
  3. analysis_round18.json beside the receipts.

Decomposition model per line/tier (T = generate/Generated seconds,
m = per-step median of COMPUTED steps in seconds, r = L1 reused-step count,
E = encode segment seconds):

  denoise gain from faster computed steps = 40 * (m_L0 - m_L1)
    -> mflux: ours (BM64 retile; ragged-M is a no-op at these tiers)
    -> apxinf: upstream (MPP GEMM + fused DiT blocks, --model-variant auto)
  step-count gain from reuse            = r * m_L1   -> upstream step-cache
  encode gain (apxinf only)             = E_L0 - E_L1 -> ours (text prefetch;
    gated off at 1024x1024, so ~0 there by construction)
  residual = (T_L0 - T_L1) - parts      (small: VAE/load/scheduling noise)
"""
import json, statistics as st, sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r18")
TIERS = [(512, 512), (1024, 576), (1024, 1024)]


def load(name):
    p = OUT / name / "receipt.json"
    return json.loads(p.read_text()) if p.exists() else None


def mflux_step_median(rec):
    rows = rec.get("per_step") or []
    reused = set((rec.get("step_cache") or {}).get("reused_steps") or [])
    vals = [r["eval_ms"] for r in rows
            if r.get("eval_ms") is not None and r.get("t") != 0 and r.get("t") not in reused]
    return (st.median(vals) / 1000.0, len(vals)) if vals else (None, 0)


def apxinf_step_median(rec):
    steps = (rec.get("timing") or {}).get("steps") or []
    vals = [s["ms"] for s in steps
            if s.get("t") != 0 and "reus" not in str(s.get("kind", "")).lower()
            and "skip" not in str(s.get("kind", "")).lower()]
    return (st.median(vals) / 1000.0, len(vals)) if vals else (None, 0)


def apxinf_reused(rec):
    steps = (rec.get("timing") or {}).get("steps") or []
    return sum(1 for s in steps
               if "reus" in str(s.get("kind", "")).lower()
               or "skip" in str(s.get("kind", "")).lower())


def gb(b):
    return round((b or 0) / 2**30, 3)


report = {"tiers": {}, "attribution": {}}
print(f"{'arm':<26}{'status':<9}{'gen/proc s':>11}{'step med s':>11}"
      f"{'reused':>7}{'peak GB':>9}{'RSS GB':>8}{'swpout+':>9}  sha")
for line in ("mflux", "apxinf"):
    for w, h in TIERS:
        tier = f"{w}x{h}"
        pair = {}
        for level in ("L0", "L1"):
            rec = load(f"{line}-{level}-{tier}")
            pair[level] = rec
            if not rec:
                print(f"{line}-{level}-{tier:<13} MISSING")
                continue
            run = rec.get("runner", rec)
            if line == "mflux":
                total = rec.get("generate_seconds")
                med, nmed = mflux_step_median(rec)
                reused = len((rec.get("step_cache") or {}).get("reused_steps") or [])
                peak, rss = rec.get("mlx_peak_bytes"), rec.get("max_rss_bytes")
                sha = (rec.get("rgb_sha256") or "")[:12]
            else:
                total = (rec.get("timing") or {}).get("generated_s")
                med, nmed = apxinf_step_median(rec)
                reused = apxinf_reused(rec)
                peak, rss = (rec.get("timing") or {}).get("peak_bytes"), None
                sha = (rec.get("ppm_sha256") or "")[:12]
            print(f"{line}-{level}-{tier:<13}{rec.get('status','?'):<9}"
                  f"{total if total is not None else float('nan'):>11.2f}"
                  f"{med if med is not None else float('nan'):>11.3f}"
                  f"{reused:>7}{gb(peak):>9}{gb(rss):>8}"
                  f"{run.get('swapouts_delta', 0):>9}  {sha}")
        if pair.get("L0") and pair.get("L1"):
            report["tiers"].setdefault(tier, {})[line] = pair

print("\n== attribution decomposition (seconds; residual = unassigned) ==")
print(f"{'line':<7}{'tier':<11}{'T_L0':>9}{'T_L1':>9}{'dTotal':>9}"
      f"{'compute*':>9}{'stepcache':>10}{'encode':>8}{'resid':>8}")
for tier, lines in report["tiers"].items():
    for line, pair in lines.items():
        L0, L1 = pair["L0"], pair["L1"]
        if line == "mflux":
            T0, T1 = L0["generate_seconds"], L1["generate_seconds"]
            m0, _ = mflux_step_median(L0)
            m1, _ = mflux_step_median(L1)
            r = len((L1.get("step_cache") or {}).get("reused_steps") or [])
            enc = 0.0
        else:
            T0 = L0["timing"]["generated_s"]
            T1 = L1["timing"]["generated_s"]
            m0, _ = apxinf_step_median(L0)
            m1, _ = apxinf_step_median(L1)
            r = apxinf_reused(L1)
            e0 = (L0["timing"].get("text_encode") or {}).get("s")
            e1 = (L1["timing"].get("text_encode") or {}).get("s")
            enc = (e0 - e1) if (e0 is not None and e1 is not None) else 0.0
        compute = 40 * (m0 - m1)
        stepcache = r * m1
        resid = (T0 - T1) - compute - stepcache - enc
        who = {"mflux": {"compute": "ours:BM64"},
               "apxinf": {"compute": "upstream:MPP+fused"}}[line]
        report["attribution"].setdefault(tier, {})[line] = {
            "T_L0": T0, "T_L1": T1, "delta": T0 - T1,
            "compute_gain_s": compute, "compute_who": who["compute"],
            "stepcache_gain_s": stepcache, "stepcache_who": "upstream:step-cache",
            "encode_gain_s": enc,
            "encode_who": "ours:prefetch" if line == "apxinf" else "",
            "residual_s": resid,
            "pct_of_L1": {"compute": 100 * compute / T1,
                          "stepcache": 100 * stepcache / T1,
                          "encode": 100 * enc / T1,
                          "total": 100 * (T0 - T1) / T1},
        }
        print(f"{line:<7}{tier:<11}{T0:>9.2f}{T1:>9.2f}{T0-T1:>9.2f}"
              f"{compute:>9.2f}{stepcache:>10.2f}{enc:>8.2f}{resid:>8.2f}")

(OUT / "analysis_round18.json").write_text(
    json.dumps(report["attribution"], indent=1, ensure_ascii=False))
print(f"\nwrote {OUT/'analysis_round18.json'}")

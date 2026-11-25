"""Mechanical application of PREREG-verify-attention-drift-20261125T0410Z.md (+ erratum, amendment 2, 04:28Z reading).

Written by the manager at 2026-11-25T04:50Z, BEFORE R (the s2b trial) has a result. Read-only.
Usage: python3 -I prereg-verify-attention-apply.py [R_trial_id]
"""
import csv, json, statistics, sys
from pathlib import Path

EVID = Path("/Users/infini-studio/Research/inkling2-native-judge-evidence")
C_ID = "native-verify-attention-exact-a-full-1"      # ledger trial 36, 9207350d
R_ID = sys.argv[1] if len(sys.argv) > 1 else "native-final-qualification-s2b-1"
T34_ID = "native-prefill-glue-b-full-1"               # ledger trial 34, tree == af5b9d2a
T34_SUITE = 453.0980615410226

ledger = {row["round"]: row for row in csv.DictReader(open(EVID / "ledger/progress.csv"))}

def cells(trial):
    s = json.load(open(EVID / "trials" / trial / "e2e.json"))["summary"]
    return {k: (statistics.median(v["ttft_s_samples"]), statistics.median(v["tpot_ms_samples"])) for k, v in s.items()}

r_row = ledger.get(R_ID)
out = {"R": R_ID, "R_ledger": r_row, "C": C_ID}
usable = bool(r_row) and r_row["status"] == "measured" and r_row["verdict"] == "ADMITTED"
r_suite = float(r_row["suite_request_latency_s"]) if r_row and r_row["suite_request_latency_s"] else None
if usable and abs(r_suite / T34_SUITE - 1) > 0.03:
    usable, out["unusable_reason"] = False, "R suite differs from 453.10 s by more than 3%"
elif not usable:
    out["unusable_reason"] = "R not measured or not ADMITTED"
out["R_usable"] = usable
if usable:
    c, r, t34 = cells(C_ID), cells(R_ID), cells(T34_ID)
    rows, ok = [], True
    for k in sorted(c):
        tt = c[k][0] <= 1.02 * r[k][0]
        tp = c[k][1] <= r[k][1]
        ok &= tt and tp
        rows.append({"cell": k, "ttft_C_s": c[k][0], "ttft_R_s": r[k][0], "ttft_C_vs_R_pct": 100 * (c[k][0] / r[k][0] - 1), "T": tt,
                     "tpot_C_ms": c[k][1], "tpot_R_ms": r[k][1], "tpot_C_vs_R_pct": 100 * (c[k][1] / r[k][1] - 1), "P": tp,
                     "ttft_R_vs_t34_pct": 100 * (r[k][0] / t34[k][0] - 1), "tpot_R_vs_t34_pct": 100 * (r[k][1] / t34[k][1] - 1)})
    out["cells"] = rows
    out["drift_ttft_up_gt1pct_cells"] = sum(x["ttft_R_vs_t34_pct"] > 1 for x in rows)
    out["R_suite_vs_t34_pct"] = 100 * (r_suite / T34_SUITE - 1)
    out["decision"] = "INTEGRATE 9207350d" if ok else "NO INTEGRATION (tip stays af5b9d2a, qualified by R)"
else:
    out["decision"] = "NO INTEGRATION; Stage-2 tip has no qualification in this window (amendment 2)"
print(json.dumps(out, indent=1, default=str))

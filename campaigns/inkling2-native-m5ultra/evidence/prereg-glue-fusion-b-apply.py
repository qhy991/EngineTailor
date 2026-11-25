"""Mechanical application of PREREG-glue-fusion-b-reference-20261125T1550Z.md. Written BEFORE R' exists. Read-only.

Usage: python3 -I prereg-glue-fusion-b-apply.py [out.json]
"""
import json, statistics, sys
from pathlib import Path

LEDGER = Path("/Users/infini-studio/Research/inkling2-native-judge-evidence/ledger/trials.jsonl")
C_ROUND, R_ROUND = "native-verify-glue-fusion-exact-b-full-1", "manager-ref-a0d621d8-1"
C_COMMIT, R_COMMIT = "f5538fb0", "a0d621d8"
T45_SUITE = 360.95

rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
by_round = {r["round"]: r for r in rows}
t45 = next(r for r in rows if r["trial"] == 45)

def cells(row):
    s = json.loads((Path(row["evidence"]) / "e2e.json").read_text())["summary"]
    return {k: (statistics.median(v["ttft_s_samples"]), statistics.median(v["tpot_ms_samples"])) for k, v in s.items()}

c_row, r_row = by_round.get(C_ROUND), by_round.get(R_ROUND)
out = {"prereg": "PREREG-glue-fusion-b-reference-20261125T1550Z.md", "C_round": C_ROUND, "R_round": R_ROUND}
assert c_row and c_row["trial"] == 47 and c_row["candidate_commit"].startswith(C_COMMIT) and c_row["verdict"] == "ADMITTED"
usable = bool(r_row) and r_row.get("status") == "measured" and r_row.get("verdict") == "ADMITTED" \
    and r_row["candidate_commit"].startswith(R_COMMIT)
if usable and abs(r_row["suite_request_latency_s"] / T45_SUITE - 1) > 0.03:
    usable, out["unusable_reason"] = False, "R' suite differs from 360.95 s by more than 3%"
elif not usable:
    out["unusable_reason"] = "R' missing, not measured, not ADMITTED, or wrong commit"
out["R_usable"] = usable
if usable:
    out["R_trial"], out["R_suite_s"] = r_row["trial"], r_row["suite_request_latency_s"]
    c, r, ref45 = cells(c_row), cells(r_row), cells(t45)
    ok, table = True, []
    for k in sorted(c):
        t_ok, p_ok = c[k][0] <= 1.02 * r[k][0], c[k][1] <= r[k][1]
        ok &= t_ok and p_ok
        table.append({"cell": k, "ttft_C_s": c[k][0], "ttft_R_s": r[k][0], "ttft_ratio": c[k][0] / r[k][0], "T": t_ok,
                      "tpot_C_ms": c[k][1], "tpot_R_ms": r[k][1], "tpot_pct": 100 * (c[k][1] / r[k][1] - 1), "P": p_ok,
                      "ttft_Rprime_vs_t45_pct": 100 * (r[k][0] / ref45[k][0] - 1),
                      "tpot_Rprime_vs_t45_pct": 100 * (r[k][1] / ref45[k][1] - 1)})
    out["cells"] = table
    out["decision"] = "INTEGRATE f5538fb0" if ok else "NO INTEGRATION (tip stays a0d621d8; R := R')"
else:
    out["decision"] = "NO INTEGRATION (R' unusable; no retry)"
text = json.dumps(out, indent=1, default=str)
print(text)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(text + "\n")

"""Mechanical application of PREREG-small-kernel-reference-20261126T0850Z.md. Written BEFORE R' exists. Read-only.

Usage: python3 -I prereg-lmhead-screen-apply.py [out.json]
"""
import json, statistics, sys
from pathlib import Path

LEDGER = Path("/Users/infini-studio/Research/inkling2-native-judge-evidence/ledger/trials.jsonl")
C_ROUND, R_ROUND = "native-verify-small-kernel-latency-b-full-1", "manager-ref-8b5661da-1"
C_COMMIT, R_COMMIT = "50ddec91", "8b5661da"
C_TRIAL, T59_SUITE = 66, 310.83
LENGTHS = ("e1k", "e10k", "e100k")

rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
by_round = {r.get("round"): r for r in rows}
t59 = next(r for r in rows if r.get("trial") == 64)


def cells(row):
    s = json.loads((Path(row["evidence"]) / "e2e.json").read_text())["summary"]
    return {k: (statistics.median(v["ttft_s_samples"]), statistics.median(v["tpot_ms_samples"])) for k, v in s.items()}


c_row, r_row = by_round.get(C_ROUND), by_round.get(R_ROUND)
out = {"prereg": "PREREG-small-kernel-reference-20261126T0850Z.md", "C_round": C_ROUND, "R_round": R_ROUND}
assert c_row and c_row["trial"] == C_TRIAL and c_row["candidate_commit"].startswith(C_COMMIT) \
    and c_row["verdict"] == "ADMITTED" and c_row["tier"] == "full"
usable = bool(r_row) and r_row.get("status") == "measured" and r_row.get("verdict") == "ADMITTED" \
    and r_row.get("tier") == "full" and r_row["candidate_commit"].startswith(R_COMMIT)
if usable and abs(r_row["suite_request_latency_s"] / T59_SUITE - 1) > 0.03:
    usable, out["unusable_reason"] = False, "R' suite differs from 310.83 s by more than 3%"
elif not usable:
    out["unusable_reason"] = "R' missing, not measured, not ADMITTED, not full tier, or wrong commit"
out["R_usable"] = usable
if usable:
    out["R_trial"], out["R_suite_s"] = r_row["trial"], r_row["suite_request_latency_s"]
    c, r, ref59 = cells(c_row), cells(r_row), cells(t59)
    ok = True
    lengths = []
    for p in LENGTHS:
        a, b = f"{p}/o1024", f"{p}/o8192"
        cs, rs, s59 = c[a][0] + c[b][0], r[a][0] + r[b][0], ref59[a][0] + ref59[b][0]
        t_ok = cs <= 1.02 * rs
        ok &= t_ok
        lengths.append({"prompt": p, "ttft_sum_C_s": cs, "ttft_sum_Rprime_s": rs, "ratio": cs / rs, "T": t_ok,
                        "ttft_sum_Rprime_vs_t64_pct": 100 * (rs / s59 - 1)})
    table = []
    for k in sorted(c):
        p_ok = c[k][1] <= r[k][1]
        ok &= p_ok
        table.append({"cell": k, "tpot_C_ms": c[k][1], "tpot_Rprime_ms": r[k][1],
                      "tpot_pct": 100 * (c[k][1] / r[k][1] - 1), "P": p_ok,
                      "ttft_Rprime_vs_t64_pct": 100 * (r[k][0] / ref59[k][0] - 1),
                      "tpot_Rprime_vs_t64_pct": 100 * (r[k][1] / ref59[k][1] - 1)})
    out["ttft_by_prompt_length"], out["tpot_by_cell"] = lengths, table
    out["decision"] = "INTEGRATE 50ddec91" if ok else "NO INTEGRATION (tip stays 8b5661da; R := R')"
else:
    out["decision"] = "NO INTEGRATION (R' unusable; no retry)"
text = json.dumps(out, indent=1, default=str)
print(text)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(text + "\n")

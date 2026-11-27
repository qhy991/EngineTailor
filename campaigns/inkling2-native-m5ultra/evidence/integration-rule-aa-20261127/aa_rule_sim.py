#!/usr/bin/env python3
"""Replay the integration rule on same-tree judge trial pairs (A/A): how often does an UNCHANGED tree fail it, and how
often does a tree that is truly 0.5% faster fail it? Ledger: inkling2 native judge trials.jsonl (full tier,
ADMITTED/NOT_SIGNIFICANT, grouped by overlay_sha256). Read-only. argv[1] = ledger, argv[2] = output JSON."""
import collections
import json
import statistics as st
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
full = [r for r in rows if r.get("tier") == "full" and r.get("verdict") in ("ADMITTED", "NOT_SIGNIFICANT") and r.get("cells")]
by = collections.defaultdict(list)
for r in full:
    by[r["overlay_sha256"]].append(r)
groups = [v for v in by.values() if len(v) >= 2]
suite = lambda r: sum(c["request_latency_s"] for c in r["cells"].values())
LENGTHS = ("e1k", "e10k", "e100k")


def ttft_sum(r, L):
    return sum(c["ttft_s"] for k, c in r["cells"].items() if k.startswith(L + "/"))


def old_rule(c, R, gain=0.0):
    ok_ttft = all(ttft_sum(c, L) * (1 - gain) <= 1.02 * ttft_sum(R, L) for L in LENGTHS)
    ok_tpot = all(c["cells"][k]["tpot_ms"] * (1 - gain) <= R["cells"][k]["tpot_ms"] for k in R["cells"])
    return ok_ttft and ok_tpot


def new_guards(c, R, gain=0.0, tol=0.010):
    ok_ttft = all(ttft_sum(c, L) * (1 - gain) <= 1.02 * ttft_sum(R, L) for L in LENGTHS)
    ok_tpot = all(c["cells"][k]["tpot_ms"] * (1 - gain) <= (1 + tol) * R["cells"][k]["tpot_ms"] for k in R["cells"])
    return ok_ttft and ok_tpot


def suite_below(c, R, gain=0.0, margin=0.0):
    return suite(c) * (1 - gain) <= (1 - margin) * suite(R)


out = {"groups": [[r["trial"] for r in v] for v in groups], "subsets": {}}
for label, gs in (("all", groups), ("trials>=54", [v for v in groups if min(r["trial"] for r in v) >= 54])):
    pairs = [(a, b) for v in gs for a in v for b in v if a is not b]
    n = len(pairs)
    res = {"pairs": n}
    for g in (0.0, 0.005):
        res[f"old_rule_fail_share_gain{g}"] = round(sum(not old_rule(a, b, g) for a, b in pairs) / n, 3)
        for tol in (0.008, 0.010, 0.012):
            res[f"new_guard_fail_share_gain{g}_tol{tol}"] = round(sum(not new_guards(a, b, g, tol) for a, b in pairs) / n, 3)
        res[f"suite_below_R_share_gain{g}"] = round(sum(suite_below(a, b, g) for a, b in pairs) / n, 3)
        res[f"suite_below_0.995R_share_gain{g}"] = round(sum(suite_below(a, b, g, 0.005) for a, b in pairs) / n, 3)
    res["suite_ratio_abs_max_pct"] = round(100 * max(abs(suite(a) / suite(b) - 1) for a, b in pairs), 3)
    res["worst_cell_tpot_excess_max_pct"] = round(100 * max(max(a["cells"][k]["tpot_ms"] / b["cells"][k]["tpot_ms"] - 1
                                                                for k in b["cells"]) for a, b in pairs), 3)
    out["subsets"][label] = res
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)

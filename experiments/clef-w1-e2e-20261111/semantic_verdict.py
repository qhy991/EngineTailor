#!/usr/bin/env python3
"""Round-41 semantic verdict from the four-arm GPU-only-reference comparison.

The target's registered gate (margin-aware qualify against frozen stock) cannot run:
its m4 campaign data root is absent and the campaign deadline has passed. This
script states the strongest surviving checks explicitly instead of copying the
script's single `candidate_not_worse_than_shipped` boolean:

  * all four arms on one commit, one snapshot, one corpus; candidate/repeat share equal;
  * per-suite and overall: candidate argmax agreement, decision flips, max|dp|,
    mean symmetric KL, compared against the shipped arm and the same-session
    candidate-vs-repeat determinism floor;
  * the owner's max|dp| <= 0.035 bar on the candidate-vs-reference probability drift;
  * score-surface expected-value and noul-probability deltas, which the stock
    systemone_flip helper cannot turn into a flip.

Usage: semantic_verdict.py semantic-compare.json arm1.json arm2.json arm3.json arm4.json
"""
import json
import sys
from pathlib import Path

ARM_LABELS = ("share78", "gpuonly", "share56", "share78b")


def main():
    report = json.loads(Path(sys.argv[1]).read_text())
    arms = {label: json.loads(Path(p).read_text()) for label, p in zip(ARM_LABELS, sys.argv[2:])}
    problems, notes = [], []

    commits = {a["source_commit"] for a in arms.values()}
    snapshots = {a["snapshot"] for a in arms.values()}
    corpora = {json.dumps(a["corpus_sha256"], sort_keys=True) for a in arms.values()}
    if len(commits) != 1:
        problems.append(f"arms disagree on commit: {sorted(commits)}")
    if len(snapshots) != 1:
        problems.append(f"arms disagree on snapshot: {sorted(snapshots)}")
    if len(corpora) != 1:
        problems.append("arms disagree on corpus hashes")
    want = {"share78": (8352, 1248), "gpuonly": (0, 0), "share56": (5632, 1248),
            "share78b": (8352, 1248)}
    for label, (i8, f16) in want.items():
        s = arms[label]["share"]
        if (s["int8"], s["fp16"]) != (i8, f16):
            problems.append(f"{label}: share {(s['int8'], s['fp16'])} != {(i8, f16)}")
    if arms["share78b"]["share"] != arms["share78"]["share"]:
        problems.append("repeat arm share differs from candidate")

    floor = report["determinism_floor"]["overall"]
    cand = report["candidate_vs_reference"]["overall"]
    ship = report["shipped_vs_reference"]["overall"]
    cvs = report["candidate_vs_shipped"]["overall"]
    rows = [("determinism floor", floor), ("shipped vs gpuonly", ship),
            ("candidate vs gpuonly", cand), ("candidate vs shipped", cvs)]
    print(f"{'comparison':22s} {'q':>5s} {'argmax':>9s} {'flips':>6s} {'max|dp|':>9s} "
          f"{'meanKL':>9s} {'score_d':>9s} {'noul_d':>9s}")
    for name, r in rows:
        print(f"{name:22s} {r['questions']:5d} {r['argmax_agreement']:9.5f} "
              f"{r['systemone_decision_flips']:6d} {r['max_abs_dp']['max']:9.5f} "
              f"{r['symmetric_kl_nats']['mean']:9.5f} "
              f"{str(r['score_delta_max']):>9s} {str(r['noul_delta_max']):>9s}")
    print("\nper-suite candidate vs reference:")
    for suite, r in sorted(report["candidate_vs_reference"]["per_suite"].items()):
        s = report["shipped_vs_reference"]["per_suite"][suite]
        print(f"  {suite:14s} q={r['questions']:4d} argmax={r['argmax_agreement']:.5f} "
              f"flips={r['systemone_decision_flips']} (shipped {s['systemone_decision_flips']}) "
              f"max|dp|={r['max_abs_dp']['max']:.5f}")

    # Checks that the single boolean does not make.
    checks = {
        "max_abs_dp_vs_reference_le_0.035": cand["max_abs_dp"]["max"] <= 0.035,
        "candidate_flips_le_shipped": cand["systemone_decision_flips"] <= ship["systemone_decision_flips"],
        "candidate_mean_kl_le_shipped": cand["symmetric_kl_nats"]["mean"] <= ship["symmetric_kl_nats"]["mean"],
        "argmax_agreement_ge_shipped": cand["argmax_agreement"] >= ship["argmax_agreement"],
        "candidate_flips_le_shipped_plus_floor":
            cand["systemone_decision_flips"] <= ship["systemone_decision_flips"] + floor["systemone_decision_flips"],
        "candidate_mean_kl_le_shipped_plus_floor":
            cand["symmetric_kl_nats"]["mean"] <= ship["symmetric_kl_nats"]["mean"] + floor["symmetric_kl_nats"]["mean"],
    }
    # Score/noul surfaces: blank means no question of that type in the comparison.
    for surface, key in (("score", "score_delta_max"), ("noul", "noul_delta_max")):
        c, s, f = cand.get(key), ship.get(key), floor.get(key)
        if c is None:
            notes.append(f"{surface}: no surfaced delta")
            continue
        base = max([x for x in (s, f) if x is not None], default=0.0)
        checks[f"{surface}_delta_within_shipped_and_floor_1e-3"] = (c <= base + 1e-3)
    # per-suite flip regression beyond the floor
    worst = []
    for suite, r in report["candidate_vs_reference"]["per_suite"].items():
        s = report["shipped_vs_reference"]["per_suite"][suite]
        worst.append((r["systemone_decision_flips"] - s["systemone_decision_flips"], suite,
                      r["systemone_decision_flips"], s["systemone_decision_flips"]))
    worst.sort(reverse=True)
    checks["no_suite_flip_regression_beyond_floor"] = worst[0][0] <= floor["systemone_decision_flips"]
    print("\nchecks:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("\nworst suite flip deltas (candidate - shipped):",
          ", ".join(f"{d:+d} {s}({c}/{sh})" for d, s, c, sh in worst[:3]))
    for note in notes:
        print("NOTE", note)
    for p in problems:
        print("PROBLEM", p)
    print("VERDICT", "PASS" if (all(checks.values()) and not problems) else "FAIL")


if __name__ == "__main__":
    main()

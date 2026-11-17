#!/usr/bin/env python3
"""Round 110 (issue #508): compute the A/A `usable` verdict from archived M1 Pro data.

Zero device, stdlib only. The decision rules live in the measurement-design skill
and are imported unchanged:

    skills/enginetailor-measurement-design/scripts/rank_stats.py
    skills/enginetailor-measurement-design/scripts/admission_power.py

What this script does:

1. Rebuilds the only per-block M1 Pro A/A table in the archive
   (`runs/m1p-minicpm-calibration/RESULT.md:74-98`, MiniCPM5-2B, 8 valid blocks)
   as aggregate ABBA blocks. Per-cell rows were not archived, so the two A/A
   pairs are tested on the equal-cell TTFT sum only; `usable` is recomputed with
   that 1-cell family (4 directional tests) and reported as a proxy.
2. Recomputes the per-block twin drift and the Hodges-Lehmann shift, and checks
   the numbers against the ones the RESULT already printed.
3. Shows why the missing blocks 9-10 matter: with the registered 6-cell family
   (14 directional tests), 8 blocks cannot reach the Bonferroni threshold at all
   (min attainable exact p = 2^-8 = 0.003906 > 0.05/14 = 0.003571), so
   `usable=True` is forced. With 10 blocks the test can fail (2^-10 = 0.000977).
4. Runs `admission_power.py` (unmodified) on the aggregate receipt at 8 and at a
   simulated 10 blocks: false-admission rate, admission probability per true
   gain, and the calibration-usable rate.
5. Recomputes the Qwen3-0.6B M1 Pro `twin usable` verdict from the p-values the
   archived bench receipt recorded. Its raw 10 blocks are not in the archive, so
   admission power cannot be rerun for that lane.

Usage:
    python3 experiments/round110-m1pro-usable-audit-20261117/usable_audit.py

It writes `receipts/*.json`, `admission-power-*.json` and `usable-audit.json`
next to itself. It never imports MLX, never loads a model, never takes a lock
and never edits a skill script.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKILL = ROOT / "skills" / "enginetailor-measurement-design" / "scripts"
sys.path.insert(0, str(SKILL))

import admission_power  # noqa: E402  (imported unchanged from the skill)
import rank_stats  # noqa: E402

ALPHA = rank_stats.ALPHA

# runs/m1p-minicpm-calibration/RESULT.md:76-85, equal-cell TTFT sums (ms), all
# six cells at weight 1, fresh KV, 128 output tokens, greedy; 8 valid blocks,
# 0 contaminated. `candidate` is the same commit/variant as `baseline`; `twin`
# is a second baseline process. All three arms are A/A by construction.
MINICPM5_8_BLOCKS = {
    "source": "runs/m1p-minicpm-calibration/RESULT.md:74-98",
    "metric": "equal_cell_ttft_ms_sum",
    "weights": {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1},
    "baseline": [50872.52, 50885.93, 50747.86, 50797.88, 50785.44, 50804.07, 50709.42, 50694.51],
    "twin": [50742.59, 50871.03, 50886.68, 50738.35, 50750.36, 50835.97, 50846.35, 50856.61],
    "candidate": [50846.67, 50761.92, 50806.23, 50760.29, 50834.58, 50776.09, 50733.65, 50839.07],
}


def aggregate_blocks(a, b):
    """One-cell ABBA blocks from per-arm block sums.

    A cell's block statistic in rank_stats is the geometric mean of the arm's two
    visits. The archive kept only the per-arm block sum, so both visits carry that
    same sum; the per-block log ratio is therefore exact and the verdict is the
    one the recorded sums support. It is not the six-cell verdict.
    """
    return [{"order": "ABBA", "calls": [{"equal_cell_ttft_ms_sum": x}, {"equal_cell_ttft_ms_sum": y},
                                      {"equal_cell_ttft_ms_sum": y}, {"equal_cell_ttft_ms_sum": x}]}
            for x, y in zip(a, b)]


def receipt(name, a, b, source):
    return {
        "receipt": name,
        "source": source,
        "note": ("aggregate-only reconstruction: the archive kept per-block "
                 "per-arm equal-cell TTFT sums, not per-cell rows"),
        "weights": {"equal_cell_ttft_ms_sum": 1},
        "blocks": aggregate_blocks(a, b),
    }


def pct(x):
    return 100.0 * math.expm1(x)


def summarise(name, a, b, source):
    blocks = aggregate_blocks(a, b)
    verdict = rank_stats.timing_verdict(blocks, {"equal_cell_ttft_ms_sum": 1}, calibration=True)
    diffs = [math.log(y / x) for x, y in zip(a, b)]  # B / A, positive = B slower
    tests = [verdict["p_faster"], verdict["p_slower"]] + [
        cell[k] for cell in verdict["cells"].values() for k in ("p_faster", "p_slower")]
    return {
        "name": name,
        "source": source,
        "blocks": len(a),
        "per_block_b_minus_a_pct": [round(pct(d), 4) for d in diffs],
        "hodges_lehmann_b_minus_a_pct": round(pct(rank_stats.hodges_lehmann(diffs)), 4),
        "median_b_minus_a_pct": round(pct(rank_stats.median(diffs)), 4),
        "worst_abs_block_pct": round(max(abs(pct(d)) for d in diffs), 4),
        "p_faster": verdict["p_faster"],
        "p_slower": verdict["p_slower"],
        "n_tests_aggregate_family": len(tests),
        "min_p_aggregate_family": min(tests),
        "alpha_over_tests": ALPHA / len(tests),
        "usable_aggregate_family": verdict["usable"],
        "bench_workload_gain_pct": round(100.0 * verdict["workload_gain"], 4),
        "bench_workload_gain_sign": ("B faster" if verdict["workload_gain"] > 0 else "B slower"),
    }


# Qwen3-0.6B / M1 Pro: the archived bench-context.json verdict quoted in
# runs/m1pro-starting-source-measure/RESULT.md:178-259 (10 valid blocks, 3 of 13
# void, contended). `bench_context.judge()` calls
# timing_verdict(..., calibration=True) per metric over 3 tiers, so the family is
# 2 + 2*3 = 8 directional tests and the threshold is 0.05/8 = 0.00625.
QWEN3_TWIN = {
    "source": "runs/m1pro-starting-source-measure/RESULT.md:178-259",
    "blocks": 10,
    "cells": 3,
    "metrics": {
        "tpot": {
            "workload_gain": 0.0002092362703465479,
            "workload": {"p_faster": 0.4609375, "p_slower": 0.5771484375},
            "cell_p": {"1024": [0.052734375, 0.9580078125],
                       "4096": [0.8388671875, 0.1875],
                       "16384": [0.4609375, 0.5771484375]},
            "cell_median_gain_pct": {"1024": 0.3827, "4096": -0.1844, "16384": 0.1197},
            "recorded_usable": True,
        },
        "ttft": {
            "workload_gain": 0.0006220814743624982,
            "workload": {"p_faster": 0.2158203125, "p_slower": 0.8125},
            "cell_p": {"1024": [0.4228515625, 0.615234375],
                       "4096": [0.75390625, 0.2783203125],
                       "16384": [0.24609375, 0.7841796875]},
            "cell_median_gain_pct": {"1024": 0.1700, "4096": -0.1137, "16384": 0.0760},
            "recorded_usable": True,
        },
    },
}


def qwen3_summary():
    cells = QWEN3_TWIN["cells"]
    n_tests = 2 + 2 * cells
    out = {"source": QWEN3_TWIN["source"], "blocks": QWEN3_TWIN["blocks"],
           "cells": cells, "n_tests": n_tests, "alpha_over_tests": ALPHA / n_tests,
           "min_attainable_p": 2 ** -QWEN3_TWIN["blocks"], "metrics": {}}
    for metric, row in QWEN3_TWIN["metrics"].items():
        ps = [row["workload"]["p_faster"], row["workload"]["p_slower"]] + [
            p for pair in row["cell_p"].values() for p in pair]
        out["metrics"][metric] = {
            "workload_gain_pct": round(100.0 * row["workload_gain"], 4),
            "cell_median_gain_pct": row["cell_median_gain_pct"],
            "min_p": min(ps),
            "usable_recomputed": min(ps) > ALPHA / n_tests,
            "recorded_usable": row["recorded_usable"],
        }
    return out


def family_arithmetic():
    """Can the calibration family ever fail at n blocks?"""
    rows = []
    for label, cells, blocks in (("aggregate proxy, 1 cell, 8 blocks", 1, 8),
                                 ("registered 6-cell family, 8 blocks", 6, 8),
                                 ("registered 6-cell family, 10 blocks", 6, 10),
                                 ("Qwen3 3-cell family, 10 blocks", 3, 10)):
        n_tests = 2 + 2 * cells
        threshold = ALPHA / n_tests
        min_p = 2.0 ** -blocks
        rows.append({"family": label, "cells": cells, "n_tests": n_tests,
                     "blocks": blocks, "threshold": threshold,
                     "min_attainable_p": min_p,
                     "usable_forced_true": min_p > threshold})
    return rows


def run_power(receipt_path, blocks, effects="0,0.001,0.002,0.003,0.005,0.01", draws=4000):
    argv = [str(receipt_path), "--blocks", str(blocks), "--draws", str(draws),
            "--effects", effects]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report = admission_power.main(argv)
    return json.loads(buf.getvalue())


def main():
    twin = summarise("minicpm5_m1pro_twin_vs_baseline", MINICPM5_8_BLOCKS["baseline"],
                     MINICPM5_8_BLOCKS["twin"], MINICPM5_8_BLOCKS["source"])
    candidate = summarise("minicpm5_m1pro_candidate_vs_baseline",
                          MINICPM5_8_BLOCKS["baseline"], MINICPM5_8_BLOCKS["candidate"],
                          MINICPM5_8_BLOCKS["source"])

    paths = {}
    for name, a, b in (("minicpm5_m1pro_twin_8blocks", MINICPM5_8_BLOCKS["baseline"],
                        MINICPM5_8_BLOCKS["twin"]),
                       ("minicpm5_m1pro_candidate_8blocks", MINICPM5_8_BLOCKS["baseline"],
                        MINICPM5_8_BLOCKS["candidate"])):
        path = HERE / "receipts" / f"{name}.json"
        path.write_text(json.dumps(receipt(name, a, b, MINICPM5_8_BLOCKS["source"]), indent=2) + "\n")
        paths[name] = path

    power8 = run_power(paths["minicpm5_m1pro_twin_8blocks"], 8)
    power10 = run_power(paths["minicpm5_m1pro_twin_8blocks"], 10)
    (HERE / "admission-power-twin-8blocks.json").write_text(json.dumps(power8, indent=2) + "\n")
    (HERE / "admission-power-twin-10blocks-simulated.json").write_text(json.dumps(power10, indent=2) + "\n")

    result = {
        "issue": 508,
        "kind": "zero-device usable audit",
        "usable_definition": {
            "script": "skills/enginetailor-measurement-design/scripts/rank_stats.py",
            "line": 104,
            "rule": "usable = min(tests) > ALPHA / len(tests)",
            "family": "workload p_faster, workload p_slower, and both directional p per weighted cell",
            "note": "Bonferroni over the family; no effect-size waiver, so this is a directional-symmetry guard, not an admission-power measure",
        },
        "admission_power_definition": {
            "script": "skills/enginetailor-measurement-design/scripts/admission_power.py",
            "line": 60,
            "rule": "calibration_usable_rate = fraction of label-swapped A/A resamples whose single-run verdict is usable; rows[] = admission probability per true gain",
        },
        "minicpm5_m1pro": {
            "blocks": 8,
            "required_blocks": 10,
            "twin_pair": twin,
            "candidate_pair": candidate,
            "admission_power_8_blocks": power8,
            "admission_power_10_blocks_simulated_from_8": power10,
            "module_usable_computed": False,
            "module_usable_reason": "bench-longctx source and per-cell rows are not on main; the run was killed at the 90-minute ceiling after block 8 and wrote no bench-longctx.json",
        },
        "qwen3_m1pro": qwen3_summary(),
        "family_arithmetic": family_arithmetic(),
    }
    (HERE / "usable-audit.json").write_text(json.dumps(result, indent=2) + "\n")

    # Compact console report.
    print(json.dumps({
        "minicpm5_twin": {k: twin[k] for k in ("blocks", "hodges_lehmann_b_minus_a_pct",
                                               "worst_abs_block_pct", "min_p_aggregate_family",
                                               "alpha_over_tests", "usable_aggregate_family",
                                               "bench_workload_gain_pct")},
        "minicpm5_candidate": {k: candidate[k] for k in ("blocks", "hodges_lehmann_b_minus_a_pct",
                                                         "worst_abs_block_pct", "min_p_aggregate_family",
                                                         "alpha_over_tests", "usable_aggregate_family")},
        "power8": {"calibration_usable_rate": power8["calibration_usable_rate"],
                   "rows": power8["rows"]},
        "power10": {"calibration_usable_rate": power10["calibration_usable_rate"],
                    "rows": power10["rows"]},
        "qwen3": result["qwen3_m1pro"],
        "families": result["family_arithmetic"],
    }, indent=2))
    return result


if __name__ == "__main__":
    main()

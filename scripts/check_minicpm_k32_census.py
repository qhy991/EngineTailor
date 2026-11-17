#!/usr/bin/env python3
"""Verify a real K=32 fp16 ANE activation census receipt against the gate.

This is an operator check, not a pytest gate.  Round 100 (#475): the pytest
suite used to load
`runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json` directly, but
`docs/ARCHIVE.md` keeps that record on the producing host, so the check was
UNRUNNABLE on every other checkout and in CI.  A gate that guards host state
does not belong in pytest; `tests/test_minicpm_wavefront.py` keeps the part
that is repository content (the recorded summary and the shipped criterion),
and this script re-verifies all 32 rows wherever the receipt actually lives.

    python scripts/check_minicpm_k32_census.py <receipt.json>
    ENGINETAILOR_MINICPM_K32_RECEIPT=<path> python scripts/check_minicpm_k32_census.py

Exits 0 when every row passes the shipped criterion and the summary matches
the tracked reports, 1 on any mismatch, 2 when the receipt is unreadable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enginetailor.models.minicpm import wavefront

# The summary recorded in the tracked reports, which the receipt must match:
# runs/minicpm-census-residual-gate-20261115/RESULT.md:45-46 and
# runs/minicpm5-wf-k32-deliver/RESULT.md.
EXPECTED_ROWS = 32
EXPECTED_WORST_REL_RMSE = 0.004482


def load(path: Path) -> list[dict]:
    receipt = json.loads(path.read_text())
    return receipt["activation"]["census"]


def check(rows: list[dict]) -> list[str]:
    problems = []
    if len(rows) != EXPECTED_ROWS:
        problems.append(f"row count {len(rows)}, tracked reports say {EXPECTED_ROWS}")

    not_ok = [row["layer"] for row in rows if not row.get("ok")]
    if not_ok:
        problems.append(f"rows not marked ok: {not_ok}")

    worst = max(row["rel_rmse"] for row in rows)
    if worst != EXPECTED_WORST_REL_RMSE:
        problems.append(
            f"worst rel-RMSE {worst}, tracked reports say {EXPECTED_WORST_REL_RMSE}")

    rejected = wavefront.census_band_rejects(rows)
    if rejected:
        problems.append(
            f"the shipped criterion rejects layers {[r['layer'] for r in rejected]}")

    for row in rows:
        if not wavefront.census_ok(row["finite"], row["corr"], row["rel_rmse"]):
            problems.append(
                f"layer {row['layer']} fails census_ok: finite={row['finite']} "
                f"corr={row['corr']} rel_rmse={row['rel_rmse']}")

    selected = wavefront.ane_layers_for_k(EXPECTED_ROWS)
    measured = sorted(row["layer"] for row in rows)
    if measured != sorted(selected):
        problems.append(f"census layers {measured} are not the K=32 selection {selected}")

    return problems


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        path = Path(argv[1])
    elif os.environ.get("ENGINETAILOR_MINICPM_K32_RECEIPT"):
        path = Path(os.environ["ENGINETAILOR_MINICPM_K32_RECEIPT"])
    else:
        print(__doc__.strip(), file=sys.stderr)
        return 2

    try:
        rows = load(path)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot read a census from {path}: {exc}", file=sys.stderr)
        return 2

    problems = check(rows)
    if problems:
        print(f"FAIL {path}")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"PASS {path}: {len(rows)}/{EXPECTED_ROWS} rows admitted, "
          f"worst rel-RMSE {EXPECTED_WORST_REL_RMSE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

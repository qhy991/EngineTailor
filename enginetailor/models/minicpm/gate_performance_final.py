"""New-corpus final quality: unchanged untapped OFF, tapped T1/block and22 edges."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm import gate_dspark_final as historical
from enginetailor.models.minicpm import performance_contract as pins
from enginetailor.models.minicpm.contract import SUITE_PATH, sha256_file


def run(snapshot, draft_snapshot, *, runtime_worktree=CONTROL_ROOT, corrupt=False):
    streamed = historical.ComponentOutput(sys.stdout)
    try:
        with pins.numerical_corpus(), contextlib.redirect_stdout(streamed):
            result, code = historical.run(snapshot, draft_snapshot,
                runtime_worktree=runtime_worktree, corrupt=corrupt,
                reference_path=pins.REFERENCE_PATH, suite_path=SUITE_PATH)
    finally:
        streamed.finish()
    if result["reference_sha256"] != pins.REFERENCE_SHA256:
        raise ValueError("new-corpus final authority escaped its frozen reference")
    if len(result["historical_joint"]["edges"]) != 22:
        raise ValueError("all22 genuine DSpark state edges are required")
    result = {**result, "trusted_gate_sha256": sha256_file(__file__),
              "original_sha256": pins.ORIGINAL_SHA256,
              "numerical_algorithm_sha256": sha256_file(historical.__file__),
              "campaign": pins.CAMPAIGN}
    print("MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if code == 0 else " FAIL"), flush=True)
    return result, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("pinned target and official BF16 draft snapshots are required")
    _, code = run(args.snapshot, args.draft_snapshot,
                 runtime_worktree=args.runtime_worktree, corrupt=args.negative_control)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

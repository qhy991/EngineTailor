"""Own-corpus quality plus one fresh forty-arm immutable source-gain draw."""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm import gate_performance_final as quality
from enginetailor.models.minicpm import gate_dspark_final as streaming
from enginetailor.models.minicpm.bench_performance_pair import run_study
from enginetailor.models.minicpm.bench_dspark_pair import source_pair
from enginetailor.models.minicpm.contract import sha256_file


def run(snapshot, draft_snapshot, *, runtime_worktree, selection, corrupt=False):
    if selection not in {"off", "on"}:
        raise ValueError("source gate requires explicit primary OFF/ON")
    root, base, candidate = source_pair(runtime_worktree)
    streamed = streaming.ComponentOutput(sys.stdout)
    try:
        with contextlib.redirect_stdout(streamed):
            numerical, code = quality.run(snapshot, draft_snapshot,
                                         runtime_worktree=root, corrupt=corrupt)
    finally:
        streamed.finish()
    if numerical["source_commit"] != candidate:
        raise ValueError("quality/source candidate mismatch")
    draw = None
    if not corrupt and code == 0:
        draw = run_study(snapshot, draft_snapshot, root, selection)
    ok = code == 0 and (corrupt or draw["incremental_gain_passed"])
    result = {"schema_version": 1, "source_commit": candidate, "base_commit": base,
              "trusted_gate_sha256": sha256_file(__file__), "selection": selection,
              "quality": numerical, "source_pair": draw, "passed": bool(not corrupt and ok),
              "control_passed": bool(corrupt and ok), "corrupt": corrupt,
              "dspark_default_on": False, "default_on_admission": False,
              "source_default_active": selection == "off"}
    print("MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--selection", choices=("off", "on"), required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("pinned target and official BF16 drafter required")
    _, code = run(args.snapshot, args.draft_snapshot, runtime_worktree=args.runtime_worktree,
                  selection=args.selection, corrupt=args.negative_control)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

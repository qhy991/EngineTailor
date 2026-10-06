"""Incremental manual DSpark-ON source gain plus unchanged final quality.

Each faithful invocation actually repeats all five fixed source pairs. Worker
and supervisor invocations are separate sessions; neither reuses a timing file.
Default ON remains subject to the separate two40-arm OFF/ON authority.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm import gate_dspark_final as quality
from enginetailor.models.minicpm.bench_dspark_pair import run_pair, source_pair
from enginetailor.models.minicpm.contract import sha256_file


def run(snapshot, draft_snapshot, *, runtime_worktree, corrupt=False):
    root, base, candidate = source_pair(runtime_worktree)
    streamed = quality.ComponentOutput(sys.stdout)
    try:
        with contextlib.redirect_stdout(streamed):
            numerical, code = quality.run(snapshot, draft_snapshot,
                                         runtime_worktree=root, corrupt=corrupt)
    finally:
        streamed.finish()
    if numerical["source_commit"] != candidate:
        raise ValueError("quality/source pairing candidate mismatch")
    paired = None
    # A corrupt numerical control convicts without wasting the timing set;
    # a faithful red numerical candidate is never a latency admission.
    if not corrupt and code == 0:
        paired = run_pair(snapshot, draft_snapshot, root)
    ok = code == 0 and (corrupt or paired["incremental_gain_passed"])
    result = {"schema_version": 1, "source_commit": candidate, "base_commit": base,
              "trusted_gate_sha256": sha256_file(__file__), "quality": numerical,
              "source_pair": paired, "passed": bool(not corrupt and ok),
              "control_passed": bool(corrupt and ok), "corrupt": corrupt,
              "default_on": False, "default_on_admission": False}
    print("MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("pinned target and official BF16 draft are required")
    _, code = run(args.snapshot, args.draft_snapshot,
                  runtime_worktree=args.runtime_worktree, corrupt=args.negative_control)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

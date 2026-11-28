#!/usr/bin/env python
"""oracle-gate-discriminators-a Part B.2-4: the op-level M4 bridge.

Runs the (extended) attn_bench over the 9 dumped stock (step, block) points with
the three QDQ emulations and the packed-sequence segment split, and writes the
harness JSON to results/m4-harness.json.

    python runs/oracle-gate-discriminators-a/run_harness.py \
        --dumps runs/oracle-gate-discriminators-a/runs/m4-water-107/stock-dump \
        --out runs/oracle-gate-discriminators-a/results/m4-harness.json

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / "harness" / "attn_bench"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dumps", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--qdq", default="n1,q1,k2f")
    parser.add_argument("--segments", default="")
    parser.add_argument("--steps", default="0,6,19")
    parser.add_argument("--blocks", default="2,25,47")
    args = parser.parse_args()

    env = dict(os.environ)
    env["H3_DIAG_STEPS"] = args.steps
    env["H3_DIAG_BLOCKS"] = args.blocks
    cmd = [str(HARNESS), "--real", str(Path(args.dumps).resolve()),
           "--engine-head-major", "--qdq", args.qdq, "--out", str(Path(args.out).resolve())]
    if args.segments:
        cmd += ["--segments", args.segments]
    print(" ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT / "harness"), env=env, text=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

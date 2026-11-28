#!/usr/bin/env python
"""oracle-gate-discriminators-a Part B.1: re-dump the 9 stock Q/K/V points.

One stock teacher-forced run at H3_DIAG_TF_STEPS=0,6,13,19 that also writes the
QKV dumps at steps {0, 6, 19} x blocks {2, 25, 47} (TASK section 2B.1).  The run
is stock, so its out-k.{v,a} are the zero floor again -- this is also the
zero-floor check for the instrument build that Part B and the rest of the M2
controls use.

    python runs/oracle-gate-discriminators-a/run_dump.py --cell m4-water-107 \
        --steps 0,6,13,19 --out runs/oracle-gate-discriminators-a/runs

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/"
                   "minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a")

from enginetailor.models.minimax_h3 import runner

import ps_shim

ps_shim.install()

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build-diag"
STORE = Path.home() / "Research" / "minimax-h3-oracle" / "v1" / "stock"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--steps", default="0,6,13,19")
    parser.add_argument("--dump-steps", default="0,6,19")
    parser.add_argument("--dump-blocks", default="2,25,47")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    build = json.loads((BUILD / "build.json").read_text())
    out = (args.out.resolve() / args.cell / "stock-dump")
    if out.exists() and (out / "record.json").exists():
        print(f"skip: {out} exists")
        return 0
    env = {
        "H3_CPU_SAMPLER": "1",
        "H3_DIAG_TF_LOAD": str(STORE / args.cell / "dumps"),
        "H3_DIAG_TF_STEPS": args.steps,
        "H3_DIAG_TF_DUMP": str(out),
        "H3_DIAG_QKV_DUMP": str(out),
        "H3_DIAG_STEPS": args.dump_steps,
        "H3_DIAG_BLOCKS": args.dump_blocks,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"run  stock-dump: steps={args.steps} dump={args.dump_steps}x{args.dump_blocks}", flush=True)
    started = time.time()
    record = runner.run_cell(build, args.cell, out, env_overrides=env)
    print(f"done stock-dump: exit={record['exit_code']} real={record['real_s']}s "
          f"peaks={record['peak_footprint_bytes']} wall={round(time.time()-started,1)}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

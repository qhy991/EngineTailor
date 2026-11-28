#!/usr/bin/env python
"""oracle-gate-discriminators-a Part C: M1 free-running runs at production length.

No teacher forcing and no dumps: the production path, so the frames and the
decoded PCM are the M1 evidence (TASK section 2C).

    python runs/oracle-gate-discriminators-a/run_m1.py --cell m4-water-107 \
        --out runs/oracle-gate-discriminators-a/runs --only n1,k2f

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

# TASK section 2C: n1 and k2f.  q1 is kept as an optional extra.
CONTROLS = [
    ("n1", "per-tensor int8 QK (harm anchor)", {"H3_DIAG_ATTN_MODE": "qdq-tensor8"}),
    ("k2f", "real K2 numerics (K-smoothed per-(head,64) int8, FP32 SDPA)",
     {"H3_DIAG_ATTN_MODE": "k2f"}),
    ("q1", "G2a qdq-block8 K-smoothed (optional extra)", {"H3_DIAG_ATTN_MODE": "qdq-block8"}),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", default="n1,k2f")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for cid, note, env in CONTROLS:
            print(cid, note, sorted(env))
        return 0

    wanted = [x for x in args.only.split(",") if x]
    build = json.loads((BUILD / "build.json").read_text())
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "m1-index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    for cid, note, env in CONTROLS:
        if cid not in wanted:
            continue
        out = args.out / args.cell / f"m1-{cid}"
        if out.exists():
            print(f"skip m1-{cid}: {out} exists", flush=True)
            continue
        run_env = {"H3_CPU_SAMPLER": "1"}
        run_env.update(env)
        started = time.time()
        print(f"run  m1-{cid}: {note}", flush=True)
        try:
            record = runner.run_cell(build, args.cell, out, env_overrides=run_env)
        except Exception as exc:
            print(f"FAIL m1-{cid}: {exc}", flush=True)
            index[cid] = {"id": cid, "note": note, "error": str(exc)}
            index_path.write_text(json.dumps(index, indent=1))
            continue
        index[cid] = {
            "id": cid, "note": note, "env": run_env,
            "exit_code": record["exit_code"], "real_s": record["real_s"],
            "peak_footprint_bytes": record["peak_footprint_bytes"],
            "frames_digest": record["frames_digest"],
            "audio_pcm_f32le_sha256": record["audio_pcm_f32le_sha256"],
            "frame_count": record["frame_count"], "dir": str(out),
            "wall_s": round(time.time() - started, 1),
        }
        index_path.write_text(json.dumps(index, indent=1))
        print(f"done m1-{cid}: exit={record['exit_code']} frames={record['frame_count']} "
              f"real={record['real_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

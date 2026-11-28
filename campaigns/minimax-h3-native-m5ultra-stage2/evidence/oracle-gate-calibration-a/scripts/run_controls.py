#!/usr/bin/env python
"""G2a control driver: run the TASK.md section 3A control family through runner.run_cell.

Every run is teacher-forced on the frozen stock trajectory
(``H3_DIAG_TF_LOAD`` = the oracle store's ``stock/<cell>/dumps``) and dumps its own
velocity to ``<out>/<id>/``.  ``H3_DIAG_TF_STEPS`` teacher-forces only the listed
steps and takes the reference velocity for the rest, so a 4-step run costs about a
fifth of a 20-step one.

    python runs/oracle-gate-calibration-a/run_controls.py --cell m4-water-107 \
        --steps 0,6,13,19 --out runs/oracle-gate-calibration-a/runs [--only z0,n1]

Untracked runtime artifact; never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# The worker seatbelt denies exec of the setuid /bin/ps that runner._user_processes
# shells out to; the previous task's libproc shim rebinds that single primitive
# (TASK.md #1).  runner.py itself is protected and is not edited.
sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/"
                   "minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a")

from enginetailor.models.minimax_h3 import runner

import ps_shim

ps_shim.install()

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build-diag"
STORE = Path.home() / "Research" / "minimax-h3-oracle" / "v1" / "stock"

ORACLE_FLAGS = ("--use-slower-bf16-qkv", "--use-slower-bf16-attention-output",
                "--use-slower-bf16-mlp")


def control_table(cell: str, steps: str) -> list[dict]:
    load = STORE / cell / "dumps"

    def env(**kw) -> dict:
        base = {"H3_CPU_SAMPLER": "1", "H3_DIAG_TF_LOAD": str(load)}
        if steps:
            base["H3_DIAG_TF_STEPS"] = steps
        base.update(kw)
        return base

    return [
        {"id": "z0", "note": "stock (zero floor)", "flags": (), "env": env()},
        {"id": "R_gemm", "note": "oracle flag set O", "flags": ORACLE_FLAGS, "env": env()},
        {"id": "R_attn", "note": "stock GEMMs + FP32 SDPA", "flags": (),
         "env": env(H3_DIAG_ATTN_MODE="fp32")},
        {"id": "p1", "note": "--use-slower-bf16-qkv", "flags": ("--use-slower-bf16-qkv",), "env": env()},
        {"id": "p2", "note": "--use-slower-bf16-attention-output",
         "flags": ("--use-slower-bf16-attention-output",), "env": env()},
        {"id": "p3", "note": "--use-slower-bf16-mlp", "flags": ("--use-slower-bf16-mlp",), "env": env()},
        {"id": "p4", "note": "H3_NAX=0", "flags": (), "env": env(H3_NAX="0")},
        {"id": "p5", "note": "--use-slower-unfused-qkv-rope",
         "flags": ("--use-slower-unfused-qkv-rope",), "env": env()},
        {"id": "n1", "note": "per-tensor int8 QK", "flags": (),
         "env": env(H3_DIAG_ATTN_MODE="qdq-tensor8")},
        {"id": "n2", "note": "6-bit QK", "flags": (), "env": env(H3_DIAG_ATTN_MODE="qdq-block6")},
        {"id": "n3", "note": "4-bit QK", "flags": (), "env": env(H3_DIAG_ATTN_MODE="qdq-block4")},
        {"id": "n0", "note": "gain x1.00 block 25 (identity; must equal z0)", "flags": (),
         "env": env(H3_DIAG_TF_PERTURB="25:1.00")},
        {"id": "n4", "note": "gain x1.02 block 2", "flags": (), "env": env(H3_DIAG_TF_PERTURB="2:1.02")},
        {"id": "n5", "note": "gain x1.02 block 25", "flags": (), "env": env(H3_DIAG_TF_PERTURB="25:1.02")},
        {"id": "n6", "note": "gain x1.02 block 47", "flags": (), "env": env(H3_DIAG_TF_PERTURB="47:1.02")},
        {"id": "n7", "note": "gain x1.01 block 25", "flags": (), "env": env(H3_DIAG_TF_PERTURB="25:1.01")},
        {"id": "n8", "note": "gain x1.05 block 25", "flags": (), "env": env(H3_DIAG_TF_PERTURB="25:1.05")},
        {"id": "n7x", "note": "gain x1.10 block 25 (gain-response probe)", "flags": (),
         "env": env(H3_DIAG_TF_PERTURB="25:1.10")},
        {"id": "n7y", "note": "gain x1.20 block 25 (gain-response probe)", "flags": (),
         "env": env(H3_DIAG_TF_PERTURB="25:1.20")},
        {"id": "n9", "note": "--layers 46 (crude)", "flags": ("--layers", "46"), "env": env()},
        {"id": "q1", "note": "8-bit block QK, K-smoothed (candidate probe)", "flags": (),
         "env": env(H3_DIAG_ATTN_MODE="qdq-block8")},
        {"id": "q2", "note": "8-bit block QK, no smoothing", "flags": (),
         "env": env(H3_DIAG_ATTN_MODE="qdq-block8s")},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--steps", default="")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", default="")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    table = control_table(args.cell, args.steps)
    if args.list:
        for row in table:
            print(row["id"], row["note"], row["flags"], sorted(row["env"]))
        return 0

    wanted = [x for x in args.only.split(",") if x] or [row["id"] for row in table]
    build = json.loads((BUILD / "build.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    for row in table:
        if row["id"] not in wanted:
            continue
        out = args.out.resolve() / args.cell / row["id"]
        if out.exists():
            print(f"skip {row['id']}: {out} exists", flush=True)
            continue
        env = dict(row["env"])
        env["H3_DIAG_TF_DUMP"] = str(out)
        started = time.time()
        print(f"run  {row['id']}: {row['note']} flags={list(row['flags'])}", flush=True)
        try:
            record = runner.run_cell(build, args.cell, out, extra_flags=tuple(row["flags"]),
                                     env_overrides=env)
        except Exception as exc:  # a failed run is evidence too
            print(f"FAIL {row['id']}: {exc}", flush=True)
            index[row["id"]] = {"id": row["id"], "note": row["note"], "error": str(exc)}
            index_path.write_text(json.dumps(index, indent=1))
            continue
        entry = {
            "id": row["id"], "note": row["note"], "flags": list(row["flags"]),
            "env": {k: v for k, v in env.items()},
            "exit_code": record["exit_code"], "real_s": record["real_s"],
            "peak_footprint_bytes": record["peak_footprint_bytes"],
            "frames_digest": record["frames_digest"],
            "audio_pcm_f32le_sha256": record["audio_pcm_f32le_sha256"],
            "frame_count": record["frame_count"],
            "escaped": record["escaped"], "suspicious_stderr": record["suspicious_stderr"],
            "wall_s": round(time.time() - started, 1),
            "dir": str(out),
        }
        index[row["id"]] = entry
        index_path.write_text(json.dumps(index, indent=1))
        print(f"done {row['id']}: exit={record['exit_code']} frames={record['frame_count']} "
              f"real={record['real_s']}s peaks={record['peak_footprint_bytes']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

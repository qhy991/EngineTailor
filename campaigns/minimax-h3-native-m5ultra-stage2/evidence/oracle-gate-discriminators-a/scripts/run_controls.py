#!/usr/bin/env python
"""oracle-gate-discriminators-a control driver: the TASK.md section 2A control set.

Every run is teacher-forced on the frozen stock trajectory (``H3_DIAG_TF_LOAD`` =
the read-only oracle store's ``stock/<cell>/dumps``) and dumps its own velocity to
``<out>/<cell>/<id>/``.  ``H3_DIAG_TF_STEPS`` teacher-forces only the listed steps
and takes the reference velocity for the rest, so a 4-step run costs about a fifth
of the 20-step one.

    python runs/oracle-gate-discriminators-a/run_controls.py --cell m4-water-107 \
        --steps 0,6,13,19 --out runs/oracle-gate-discriminators-a/runs [--only z0,n1]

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
# shells out to; the census task's libproc shim rebinds that single primitive
# (TASK.md worker-host facts).  runner.py itself is protected and is not edited.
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
        # A. M2 controls (TASK section 2A table, in the TASK's order).
        {"id": "z0", "note": "stock (zero floor)", "flags": (), "env": env()},
        {"id": "R_attn", "note": "reference: stock GEMMs + FP32 SDPA",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="fp32")},
        {"id": "n1", "note": "harm anchor N: per-tensor int8 QK",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="qdq-tensor8")},
        {"id": "p6", "note": "attention-side positive: faithful BF16 flash attention (K1)",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="k1")},
        {"id": "r0", "note": "attention-side positive: QDQ host round trip, row-major SDPA, no quantization",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="r0")},
        {"id": "hm", "note": "attention-side positive: H3_DISABLE_HEAD_MAJOR_SDPA=1",
         "flags": (), "env": env(H3_DISABLE_HEAD_MAJOR_SDPA="1")},
        {"id": "k2f", "note": "candidate numerics K: real K2 (K-smoothed per-(head,64-token) int8, FP32 SDPA)",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="k2f")},
        {"id": "q1", "note": "G2a reproduction: qdq-block8 K-smoothed (pow2 block scales)",
         "flags": (), "env": env(H3_DIAG_ATTN_MODE="qdq-block8")},
        {"id": "g0", "note": "floor probe: gain x1.0001 block 25 (reported only)",
         "flags": (), "env": env(H3_DIAG_TF_PERTURB="25:1.0001")},
        # Reported, not in the rule: the GEMM-side reference, so the R_gemm columns
        # of section 2A are measured in this run rather than reused from G2a.
        {"id": "R_gemm", "note": "reference: oracle flag set O (reported only)",
         "flags": ORACLE_FLAGS, "env": env()},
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

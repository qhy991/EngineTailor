#!/usr/bin/env python3
"""Read-only MLX commit-policy sweep on the real engine (tip dd4cfdf3), manager, 2026-11-27.

Each config = a fresh engine process with MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER set in the environment before
python starts (MLX reads them when the Metal device is built at `import mlx.core`), running the trusted capture driver
(`orchestrate/inkling2_capture_driver.py`, control checkout) on one cell. Rounds interleave the configs. Records
cycle_ms_median, build/encode/wait medians, tpot, ttft and tokens_sha per run. Run the whole sweep under the
accelerator lock. argv: cell tokens rounds out.json config...   config = "default" | "ops=N,mb=M" (either part optional)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CONTROL = Path("/Users/infini-studio/Research/EngineTailor-internal")
CHECKOUT = Path("/tmp/mgr-cp-dd4cfdf3")
APP = Path("/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11")
SITE = "/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
MODEL = "/Users/infini-studio/ApxInf-Model/Inkling-2-Mini"
DRIVER = CONTROL / "orchestrate" / "inkling2_capture_driver.py"


def env_for(cfg):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "ENGINETAILOR_INKLING2", "MLX_"))}
    env.update(PYTHONHOME=str(APP), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=f"{CHECKOUT}:{SITE}", PYTHONSAFEPATH="1")
    if cfg != "default":
        for part in cfg.split(","):
            k, v = part.split("=")
            env[{"ops": "MLX_MAX_OPS_PER_BUFFER", "mb": "MLX_MAX_MB_PER_BUFFER"}[k]] = v
    return env


def main(argv):
    cell, tokens, rounds, out = argv[1], int(argv[2]), int(argv[3]), Path(argv[4])
    configs = argv[5:]
    results = []
    for rnd in range(rounds):
        order = configs if rnd % 2 == 0 else list(reversed(configs))
        for cfg in order:
            tag = f"{cfg.replace(',', '_').replace('=', '')}-r{rnd}"
            dj = out.parent / f"driver-{cell}-{tag}.json"
            t0 = time.time()
            p = subprocess.run([str(APP / "bin" / "python3"), str(DRIVER), "--model-dir", MODEL, "--out", str(dj),
                                "--cells", cell, "--tokens", str(tokens), "--suffix", "cp"],
                               cwd=CHECKOUT, env=env_for(cfg), capture_output=True, text=True, timeout=1800)
            rec = {"config": cfg, "round": rnd, "rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
            try:
                d = json.loads(dj.read_text())
                ph = d["phases"][f"{cell}_cp"]
                rec.update(env=d.get("env"), **{k: ph.get(k) for k in ("cycle_ms_median", "build_ms_median",
                           "encode_ms_median", "wait_ms_median", "host_ms_median", "tpot_ms", "ttft_s", "tokens_sha",
                           "tokens_per_cycle", "cycles")})
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}; stderr tail: {p.stderr[-400:]}"
            results.append(rec)
            print(json.dumps(rec), flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv)

#!/usr/bin/env python3
"""#222 round 19 mechanism probe (NOT an acceptance arm): sample vm_stat at
4 Hz while a long@512² run streams the text encoder, once with prefetch
forced off and once forced on. The off arm's file cache (inactive +
speculative) climbs the full 15.1 GB; the on arm's must plateau near the
~0.8 GB window because consumed layers are evicted. Output: CSV per arm.
"""
import os, re, subprocess, sys, threading, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/prefetch-small-window-a2eda78e07f3"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/prefetch-small-window-a2eda78e07f3/target/release/apxinf",
)
PY = "/tmp/qwenane313/bin/python"
OUT = Path("/tmp/r19/probe"); OUT.mkdir(parents=True, exist_ok=True)
LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()

LOCKS = [PY, "-m", "orchestrate.lock_run",
         "--lock", "/tmp/enginetailor-metal.lock",
         "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
         "--"]

FIELDS = ["free", "active", "inactive", "speculative", "wired", "purgeable"]


def vmstat_pages():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    vals = {k.lower(): int(v) for k, v in
            re.findall(r"^Pages (free|active|inactive|speculative|wired down|purgeable):\s+(\d+)", out, re.M)}
    swap = {k.lower(): int(v) for k, v in re.findall(r"^(Swapouts):\s+(\d+)", out, re.M)}
    vals.update(swap)
    return vals


def probe(mode):
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1",
               APXINF_QWEN_IMAGE_TEXT_PREFETCH=mode)
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP, "--model-variant", "auto",
                   "--step-cache-ratio", "0.25", "--prompt", LONG_ZH,
                   "--width", "512", "--height", "512", "--seed", "44",
                   "--steps", "40", "--output", str(OUT / f"probe-{mode}.ppm")]
    log = open(OUT / f"probe-{mode}.log", "w")
    proc = subprocess.Popen(cmd, cwd=ET, env=env, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    t0 = time.time()
    while proc.poll() is None:
        v = vmstat_pages()
        rows.append((time.time() - t0, v))
        time.sleep(0.25)
    log.close()
    csv = OUT / f"probe-{mode}.csv"
    keys = ["free", "active", "inactive", "speculative", "wired down", "purgeable", "swapouts"]
    with open(csv, "w") as fh:
        fh.write("t," + ",".join(k.replace(" ", "_") for k in keys) + "\n")
        for t, v in rows:
            fh.write(f"{t:.2f}," + ",".join(str(v.get(k, "")) for k in keys) + "\n")
    print(f"probe-{mode}: rc={proc.returncode} samples={len(rows)} -> {csv}", flush=True)


if __name__ == "__main__":
    for mode in (sys.argv[1:] or ["0", "1"]):
        probe(mode)
    print("DONE", flush=True)

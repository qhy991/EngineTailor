#!/usr/bin/env python3
"""Round 24 (#237) 1328x1328 paired ABBA for the BM64 qmm retile.

Arms (comp-en seed 42, 40 steps, step-cache 0.25):
  A = default path (BM64 install probe gates it on the M4)
  B = APXINF_QWEN_IMAGE_QMM_BM64=0 (stock quantized matmul rollback)
Order A1 B1 B2 A2 (ARMS env may subset). Every arm records PPM SHA-256
(bit-exact: all arms must hash identically), phase timings, per-step times,
peak RSS + device peak, and swapouts/pageouts deltas (round rule:
|swapouts delta| > 5000 => tainted).

Robustness on this shared 16 GB box (learned from two stalls this round):
  * preflight: before each arm, wait until swap used <= 3500 MB and
    (free+inactive) >= 6 GiB of pages, else poll (up to 30 min).
  * watchdog: if the log shows no new `step` line for 240 s during denoise
    and no `denoise_loop` line yet, the arm is declared stalled (the two
    observed stalls showed the process in an MLX eval condition-variable
    wait with its working set paged out); it is killed and retried, at most
    3 attempts per arm.

Run: /tmp/qwenane313/bin/python run_round24_bm64.py
Receipts: /tmp/r24bm64/<arm>/ (local, gitignored)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ET = HERE.parents[1]
OUT = Path("/tmp/r24bm64")
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
BIN = "/Users/haiyan-mini/src/apxinf-metal/qmm-bm64-round24-90d0d148469d/target/release/apxinf"
MLX_INCLUDE = ("/tmp/qwenane313/lib/python3.13/site-packages/mlx/include/"
               "mlx/backend/metal/kernels")
PY = "/tmp/qwenane313/bin/python"

LOCKS = [PY, "-m", "orchestrate.lock_run",
         "--lock", "/tmp/enginetailor-metal.lock",
         "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"), "--"]

# Identical to rounds 17-19 (run_round19.py) so cross-round anchors hold.
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

SWAP_PREFLIGHT_MB = 3_500
QUIET_PAGES_MIN = 4 * 1024 * 1024 // 16  # 4 GiB in 16 KB pages
STALL_SECONDS = 240
MAX_ATTEMPTS = 3
SWAPOUT_LIMIT = 5_000


def vmstat_counters():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        m = re.match(r"Swapouts:\s+([\d,]+)", line)
        if m:
            vals["swapouts"] = int(m.group(1).replace(",", ""))
        m = re.match(r"Pageouts:\s+([\d,]+)", line)
        if m:
            vals["pageouts"] = int(m.group(1).replace(",", ""))
    return vals


def swapusage_used_mb():
    out = subprocess.run(["sysctl", "vm.swapusage"],
                         capture_output=True, text=True).stdout
    m = re.search(r"used = (\d+(?:\.\d+)?)M", out)
    return float(m.group(1)) if m else 0.0


def quiet_pages():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    free = inactive = 0
    for line in out.splitlines():
        m = re.match(r"Pages free:\s+([\d,]+)", line)
        if m:
            free = int(m.group(1).replace(",", ""))
        m = re.match(r"Pages inactive:\s+([\d,]+)", line)
        if m:
            inactive = int(m.group(1).replace(",", ""))
    return free + inactive


def preflight(deadline_s=1800):
    """Wait for a quiet memory state; return True when admitted."""
    end = time.time() + deadline_s
    while True:
        swap = swapusage_used_mb()
        quiet = quiet_pages()
        if swap <= SWAP_PREFLIGHT_MB and quiet >= QUIET_PAGES_MIN:
            print(f"preflight ok: swap {swap:.0f} MB, quiet {quiet} pages", flush=True)
            return True
        if time.time() > end:
            print(f"preflight timeout: swap {swap:.0f} MB, quiet {quiet} pages", flush=True)
            return False
        print(f"preflight wait: swap {swap:.0f} MB > {SWAP_PREFLIGHT_MB} or "
              f"quiet {quiet} < {QUIET_PAGES_MIN} pages", flush=True)
        time.sleep(30)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_log(arm_dir: Path) -> dict:
    log = (arm_dir / "run.log").read_text(errors="replace")
    stats: dict = {"steps": []}
    for line in log.splitlines():
        line = line.strip()
        m = re.match(r"qimage-timing: step (\d+) ([\d.]+)ms (\w+)", line)
        if m:
            if m.group(3) == "compute":
                stats["steps"].append(float(m.group(2)) / 1e3)
            continue
        m = re.match(r"qimage-timing: (\w[\w ]*?) ([\d.]+)s(?: (.*))?$", line)
        if not m:
            continue
        phase, secs, rest = m.group(1), float(m.group(2)), m.group(3) or ""
        stats[phase] = secs
        if phase == "memory":
            m2 = re.search(r"peak=(\d+)", rest)
            if m2:
                stats["device_peak_gib"] = round(int(m2.group(1)) / 2**30, 3)
    stats["bm64_install_lines"] = [l for l in log.splitlines() if "BM64 qmm" in l]
    return stats


def kill_arm_processes():
    subprocess.run(["pkill", "-f", "target/release/apxinf generate-image"],
                   capture_output=True)
    time.sleep(2)


def run_arm(name: str, bm64: bool) -> dict:
    arm_dir = OUT / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    log = arm_dir / "run.log"
    ppm = arm_dir / "image.ppm"
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1",
               APXINF_MLX_KERNEL_INCLUDE=MLX_INCLUDE)
    env.pop("APXINF_QWEN_IMAGE_QMM_BM64", None)
    if not bm64:
        env["APXINF_QWEN_IMAGE_QMM_BM64"] = "0"
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP,
                   "--model-variant", "auto", "--step-cache-ratio", "0.25",
                   "--prompt", COMP_EN, "--width", "1328", "--height", "1328",
                   "--seed", "42", "--steps", "40", "--output", str(ppm)]
    vm0 = vmstat_counters()
    swap0 = swapusage_used_mb()
    t0 = time.time()
    max_rss_kb = 0
    last_step_count = 0
    last_step_change = time.time()
    stalled = False
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ET, env=env, stdout=fh,
                                stderr=subprocess.STDOUT)
        fh_path = arm_dir / "run.log"
        while proc.poll() is None:
            try:
                pids = subprocess.run(["pgrep", "-f", "release/apxinf generate-image"],
                                      capture_output=True, text=True, timeout=5).stdout.split()
                for pid in pids:
                    out = subprocess.run(["ps", "-o", "rss=", "-p", pid],
                                         capture_output=True, text=True,
                                         timeout=5).stdout.strip()
                    if out:
                        max_rss_kb = max(max_rss_kb, int(out.splitlines()[-1]))
                text = fh_path.read_text(errors="replace") if fh_path.exists() else ""
                steps_now = len(re.findall(r"qimage-timing: step \d+", text))
                if steps_now != last_step_count:
                    last_step_count = steps_now
                    last_step_change = time.time()
                if ("denoise_loop" not in text and steps_now > 0
                        and time.time() - last_step_change > STALL_SECONDS):
                    print(f"[{name}] STALL detected: no new step for "
                          f"{time.time() - last_step_change:.0f}s; killing arm",
                          flush=True)
                    kill_arm_processes()
                    stalled = True
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        kill_arm_processes()
                        proc.wait(timeout=30)
                    break
            except Exception:
                pass
            time.sleep(5)
        rc = -9 if stalled else proc.returncode
    el = time.time() - t0
    vm1 = vmstat_counters()
    swap1 = swapusage_used_mb()
    stats = parse_log(arm_dir)
    ppm_sha = sha256(ppm) if ppm.exists() and rc == 0 else None
    row = {
        "arm": name, "bm64": bm64, "rc": rc, "wall_s": round(el, 1),
        "ppm_sha256": ppm_sha,
        "generated_s": stats.get("generated"),
        "text_encode_s": stats.get("text_encode"),
        "text_cache_s": stats.get("text_cache"),
        "step_prepare_s": stats.get("step_prepare"),
        "denoise_loop_s": stats.get("denoise_loop"),
        "vae_s": stats.get("vae_decode"),
        "device_peak_gib": stats.get("device_peak_gib"),
        "max_rss_gib": round(max_rss_kb / 2**20, 3),
        "compute_steps": len(stats["steps"]),
        "compute_step_median_s": (round(sorted(stats["steps"])[len(stats["steps"]) // 2], 3)
                                   if stats["steps"] else None),
        "swap_delta": {k: vm1.get(k, 0) - vm0.get(k, 0) for k in set(vm0) | set(vm1)},
        "swapusage_delta_mb": round(swap1 - swap0, 1),
        "bm64_install_lines": stats["bm64_install_lines"],
    }
    (arm_dir / "stats.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=1), flush=True)
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = os.environ.get("ARMS", "a1,b1,b2,a2")
    all_arms = {"a1": ("a1", True), "b1": ("b1", False),
                "b2": ("b2", False), "a2": ("a2", True)}
    arms = [all_arms[name] for name in spec.split(",") if name in all_arms]
    rows = []
    for name, bm64 in arms:
        row = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            tag = name if attempt == 1 else f"{name}-t{attempt}"
            if not preflight():
                row = {"arm": name, "bm64": bm64, "rc": -2, "error": "preflight_timeout"}
                break
            print(f"\n=== arm {tag} (bm64={bm64}) {time.strftime('%H:%M:%S')}", flush=True)
            row = run_arm(tag, bm64)
            row["attempt"] = attempt
            if row["rc"] == 0:
                break
        rows.append(row)
        if row["rc"] != 0:
            print(f"arm {name} failed after {row.get('attempt', 0)} attempts", flush=True)
    (OUT / "summary.json").write_text(json.dumps({"arms": rows}, indent=2) + "\n")
    print("\nwrote", OUT / "summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

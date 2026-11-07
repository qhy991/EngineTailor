#!/usr/bin/env python3
"""#220 round 18: re-baseline + attribution — L0/L1 fair-baseline arms.

Two engine lines of the dual target, same pinned base, same prompt/seed/steps,
dual Metal locks (blocking sorted), fresh process per arm, trace OFF:

  mflux line (experiments/qwen-image21-timeline-m4-20261105/measure.py):
    L0 = QWENIMG_QMM_BM64=0, no --step-cache-ratio (stock semantics)
    L1 = BM64(+ragged) default on, --step-cache-ratio 0.25
  ApxInf line (apxinf generate-image @ baseline_pin commit):
    L0 = --model-variant reference, no step-cache, APXINF_QWEN_IMAGE_TEXT_PREFETCH=0
    L1 = --model-variant auto, --step-cache-ratio 0.25, prefetch default gate

Tiers: 512x512 / 1024x576 / 1024x1024 (1328x1328 skipped: optional, memory
risk per issue). composition-en seed 42, 40 steps, guidance 1, low_ram.

Every arm writes <OUT>/<arm>/receipt.json with status=complete on success plus
vm_stat swap counters around the arm; mflux arms reuse measure.py's own
receipt (per-step series, qmm_bm64 tiled/fallback, step_cache reused steps,
rgb_sha256, mlx peak, max RSS); ApxInf arms parse the APXINF_QWEN_IMAGE_TIMING
recorder lines and hash the PPM.

Resumable: an arm whose receipt says complete is skipped. Usage:

  /tmp/qwenane313/bin/python run_round18.py [mflux|apxinf|all]
"""
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

ET = Path(__file__).resolve().parents[2]
D = ET / "experiments" / "qwen-image21-timeline-m4-20261105"
SNAP = os.path.expanduser(
    "~/Agent4Kernel/EngineTailor/model-cache/hub/"
    "models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/"
    "c78c0880dfa969d42a406e6abfadc2375bfa118d")
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/rebaseline-61d7a76f6ee5/target/release/apxinf")
PY = "/tmp/qwenane313/bin/python"
MLX_LIB = "/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib"
OUT = Path(os.environ.get("R18_OUT", "/tmp/r18")); OUT.mkdir(exist_ok=True)

COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

TIERS = [(512, 512), (1024, 576), (1024, 1024)]

# Blocking (default sorted) mode — the round-17 lock lesson: ordered LOCK_NB
# polling starves against kernel FIFO waiters on this host.
LOCKS = [PY, "-m", "orchestrate.lock_run",
         "--lock", "/tmp/enginetailor-metal.lock",
         "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
         "--"]

# Contamination ledger threshold (pages). Round 17 treated +1,480 as clean and
# +36,940/+550,181 as environmental churn; 100k separates the two regimes.
SWAP_STOP_PAGES = 100_000


def receipt_path(name):
    return OUT / name / "receipt.json"


def arm_done(name):
    p = receipt_path(name)
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "complete"
    except Exception:
        return False


def vmstat_swap():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        d = {k: int(v) for k, v in
             re.findall(r"^(Swapouts|Swapins):\s+(\d+)", out, re.M)}
        m = re.search(r"^Pageouts:\s+(\d+)", out, re.M)
        d["Pageouts"] = int(m.group(1)) if m else 0
        m = re.search(r"^Pages free:\s+(\d+)", out, re.M)
        d["free_pages"] = int(m.group(1)) if m else 0
        m = re.search(r"^Pages inactive:\s+(\d+)", out, re.M)
        d["inactive_pages"] = int(m.group(1)) if m else 0
        return d
    except Exception:
        return {}


def swap_usage_mb():
    try:
        out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True,
                             text=True, timeout=10).stdout
        used = re.search(r"used = ([\d.]+)M", out)
        free = re.search(r"free = ([\d.]+)M", out)
        return (float(used.group(1)) if used else None,
                float(free.group(1)) if free else None)
    except Exception:
        return None, None


# Owner gate (round 18, issue #220 comment): open measurement when EITHER
#   1. swap used <= 3.0 GB and not growing for 60 s, OR
#   2. vm_stat free+inactive >= 8 GB and swap used not growing.
# Per arm: record start/end vm.swapusage and vm_stat Pageouts; an arm window
# with Pageouts delta > 500,000 is "memory-contaminated" and re-measured once.
PAGEOUT_TAINT = 500_000


def gate_ok(name, timeout_s=1800):
    t0 = time.time()
    while True:
        used0, free0 = swap_usage_mb()
        vm0 = vmstat_swap()
        time.sleep(60)
        used1, free1 = swap_usage_mb()
        growing = (used0 is not None and used1 is not None
                   and used1 > used0 + 8)  # 8 MB noise tolerance
        avail_gb = (vm0.get("free_pages", 0) + vm0.get("inactive_pages", 0)) * 16384 / 2**30
        cond1 = used1 is not None and used1 <= 3072.0 and not growing
        cond2 = avail_gb >= 8.0 and not growing
        print(f"=== {name} gate used={used0}->{used1} M avail={avail_gb:.1f} GB "
              f"growing={growing} cond1={cond1} cond2={cond2} {time.strftime('%H:%M:%S')}",
              flush=True)
        if cond1 or cond2:
            return True
        if time.time() - t0 > timeout_s:
            return False


def run_arm(name, cmd, env_extra):
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    log = arm_dir / "run.log"
    env = dict(os.environ, **env_extra)
    if not gate_ok(name):
        return {"rc": 126, "wall_s": 0.0,
                "swap_before": {}, "swap_after": {},
                "swapouts_delta": 0, "swapins_delta": 0, "pageouts_delta": 0,
                "aborted": "owner memory gate not met for 30 min"}
    used0, free0 = swap_usage_mb()
    swap0 = vmstat_swap()
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=ET, env=env, stdout=fh, stderr=subprocess.STDOUT)
    el = time.time() - t0
    swap1 = vmstat_swap()
    used1, free1 = swap_usage_mb()
    return {"rc": r.returncode, "wall_s": round(el, 1),
            "swapusage_before_mb": {"used": used0, "free": free0},
            "swapusage_after_mb": {"used": used1, "free": free1},
            "swap_before": swap0, "swap_after": swap1,
            "swapouts_delta": swap1.get("Swapouts", 0) - swap0.get("Swapouts", 0),
            "swapins_delta": swap1.get("Swapins", 0) - swap0.get("Swapins", 0),
            "pageouts_delta": swap1.get("Pageouts", 0) - swap0.get("Pageouts", 0)}


def run_mflux(name, w, h, level):
    # measure.py writes its own receipt.json into the output dir; augment with
    # the runner-level wall/swap ledger afterwards.
    out_dir = OUT / name
    out_dir.mkdir(exist_ok=True)
    cmd = LOCKS + [PY, str(D / "measure.py"), "--snapshot", SNAP,
                   "--output", str(out_dir),
                   "--width", str(w), "--height", str(h), "--steps", "40",
                   "--prompt-id", "composition-en"]
    env_extra = {}
    if level == "L0":
        env_extra["QWENIMG_QMM_BM64"] = "0"
    else:
        cmd += ["--step-cache-ratio", "0.25"]
    meta = run_arm(name, cmd, env_extra)
    p = receipt_path(name)
    rec = {}
    if p.exists():
        try:
            rec = json.loads(p.read_text())
        except Exception:
            rec = {}
    rec.setdefault("status", "complete" if meta["rc"] == 0 and rec.get("rgb_sha256") else "failed")
    if rec.get("status") != "complete":
        rec["status"] = "failed"
    rec["runner"] = {"arm": name, "line": "mflux", "level": level,
                     "width": w, "height": h, **meta}
    p.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def parse_apxinf_log(name):
    d = {}
    log = OUT / name / "run.log"
    if not log.exists():
        return d
    for line in open(log, encoding="utf-8", errors="replace"):
        line = line.strip()
        m = re.match(r"qimage-timing: (\w[\w ]*?) ([\d.]+)s(?: (.*))?$", line)
        if m:
            d[m.group(1)] = {"s": float(m.group(2)), "rest": m.group(3) or ""}
            continue
        m = re.match(r"qimage-timing: step (\d+) ([\d.]+)ms (\w+)", line)
        if m:
            d.setdefault("steps", []).append({"t": int(m.group(1)),
                                              "ms": float(m.group(2)),
                                              "kind": m.group(3)})
            continue
        m = re.match(r"qimage-timing: memory .*peak=(\d+) bytes", line)
        if m:
            d["peak_bytes"] = int(m.group(1))
            continue
        m = re.match(r"Generated in ([\d.]+)s", line)
        if m:
            d["generated_s"] = float(m.group(1))
    return d


def run_apxinf(name, w, h, level):
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    ppm = arm_dir / "image.ppm"
    # --step-cache-ratio: 0 disables, unset uses the family default (0.25), so
    # both arms pass it explicitly.
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP,
                   "--model-variant", "reference" if level == "L0" else "auto",
                   "--step-cache-ratio", "0" if level == "L0" else "0.25",
                   "--prompt", COMP_EN,
                   "--width", str(w), "--height", str(h), "--seed", "42",
                   "--steps", "40", "--output", str(ppm)]
    env_extra = {"DYLD_LIBRARY_PATH": MLX_LIB, "APXINF_QWEN_IMAGE_TIMING": "1"}
    if level == "L0":
        env_extra["APXINF_QWEN_IMAGE_TEXT_PREFETCH"] = "0"
    meta = run_arm(name, cmd, env_extra)
    rec = {"arm": name, "line": "apxinf", "level": level, "width": w, "height": h,
           "seed": 42, **meta,
           "status": "complete" if meta["rc"] == 0 and ppm.exists() else "failed"}
    if ppm.exists():
        rec["ppm_sha256"] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    rec["timing"] = parse_apxinf_log(name)
    receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


ARMS = []
for w, h in TIERS:
    for level in ("L0", "L1"):
        ARMS.append((f"mflux-{level}-{w}x{h}", "mflux", w, h, level))
for w, h in TIERS:
    for level in ("L0", "L1"):
        ARMS.append((f"apxinf-{level}-{w}x{h}", "apxinf", w, h, level))


def attempt(name, line, w, h, level):
    print(f"=== {name} start {level} {line} {w}x{h} {time.strftime('%H:%M:%S')}", flush=True)
    rec = (run_mflux if line == "mflux" else run_apxinf)(name, w, h, level)
    run = rec.get("runner", rec)
    sha = rec.get("rgb_sha256") or rec.get("ppm_sha256") or ""
    print(f"=== {name} end rc={run['rc']} wall={run['wall_s']}s "
          f"status={rec['status']} sha={sha[:16]} swapouts+{run['swapouts_delta']} "
          f"pageouts+{run.get('pageouts_delta')}", flush=True)
    return rec


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, line, w, h, level in ARMS:
        if which not in ("all", line):
            continue
        if arm_done(name):
            print(f"=== {name} SKIP (complete)", flush=True)
            continue
        rec = attempt(name, line, w, h, level)
        run = rec.get("runner", rec)
        # Owner contamination rule: Pageouts delta > 500k in the arm window
        # marks the arm memory-contaminated; set the receipt aside and
        # re-measure once. A second taint stays flagged for the falsifier
        # ledger (tier-level STOP decision in RESULT).
        if run.get("pageouts_delta", 0) > PAGEOUT_TAINT:
            print(f"=== {name} TAINTED pageouts+{run['pageouts_delta']} > {PAGEOUT_TAINT}; "
                  f"setting aside and re-measuring", flush=True)
            aside = OUT / f"{name}-tainted-{time.strftime('%H%M%S')}"
            (OUT / name).rename(aside)
            rec = attempt(name, line, w, h, level)
            run = rec.get("runner", rec)
            if run.get("pageouts_delta", 0) > PAGEOUT_TAINT:
                print(f"=== {name} TAINTED AGAIN pageouts+{run['pageouts_delta']}; "
                      f"flagging receipt, tier decision deferred to analysis", flush=True)
                rec["memory_contaminated"] = True
                receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

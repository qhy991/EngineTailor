#!/usr/bin/env python3
"""#228 round 21: current-tip profile + text-encode reuse ingredients.

Arms (fresh process each, dual Metal locks, APXINF_QWEN_IMAGE_TIMING=1,
default env = current default path with prefetch gate admit):

  phase profile — full 40-step generations:
      profile-long-512x512    long-zh T~2034 @ 512x512   (seed 44)
      profile-comp-512x512    comp-en T~69   @ 512x512   (seed 42)  [per-step T-split]
      profile-comp-1024x576   comp-en T~69   @ 1024x576  (seed 42)
  phase ladder  — encode cost model vs token length, 512x512, full 40 steps
      (the model admits exactly 40 steps; encode segments are what we need):
      lad-t512 / lad-t1024 / lad-t1536  (long-zh char-truncated)

Contamination rule (round-18 owner rule): swapouts d>5,000 or pageouts
d>500,000 -> quarantine the arm dir (-tainted) and rerun once.

Resumable: an arm whose receipt says complete is skipped.
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/remaining-space-profile-82dcefab5066"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
# Current tip = qhy991/apxinf-metal origin/main e8be1a78 (squash-merged PR #47);
# this worktree's HEAD e4ce01bc has the identical git tree (verified).
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/prefetch-small-window-a2eda78e07f3/target/release/apxinf",
)
PY = "/tmp/qwenane313/bin/python"
OUT = Path("/tmp/r21"); OUT.mkdir(exist_ok=True)

LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

PROMPTS = {
    "long": (44, LONG_ZH),
    "comp": (42, COMP_EN),
    "t512": (44, LONG_ZH[:660]),
    "t1024": (44, LONG_ZH[:1320]),
    "t1536": (44, LONG_ZH[:1975]),
}

def arm(name, prompt, w, h, steps, extra_env=None):
    return (name, prompt, w, h, steps, extra_env or {})

ARMS = {
    "profile": [arm("profile-long-512x512", "long", 512, 512, 40),
                arm("profile-comp-512x512", "comp", 512, 512, 40),
                arm("profile-comp-1024x576", "comp", 1024, 576, 40)],
    # NB: the model admits exactly 40 steps ("Qwen-Image supports exactly 40
    # denoising steps") -- short-step encode-only arms are not possible, so
    # ladder arms pay the full denoise (~2.5 min each at 512x512).
    "ladder": [arm("lad-t512", "t512", 512, 512, 40),
               arm("lad-t1024", "t1024", 512, 512, 40),
               arm("lad-t1536", "t1536", 512, 512, 40)],
    # clean measurement of the default path's degraded state (memory gate
    # forced closed): the first-run long arm that observed it was quarantined
    # for probe overlap.
    "longoff": [arm("profile-long-512x512-pfoff", "long", 512, 512, 40,
                    {"APXINF_QWEN_IMAGE_TEXT_PREFETCH": "0"})],
}

LOCKS = [PY, "-m", "orchestrate.lock_run",
         "--lock", "/tmp/enginetailor-metal.lock",
         "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
         "--"]

SWAPOUT_LIMIT = 5_000
PAGEOUT_LIMIT = 500_000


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


def vmstat_counters():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        return {k: int(v) for k, v in
                re.findall(r"^(Swapouts|Swapins|Pageouts):\s+(\d+)", out, re.M)}
    except Exception:
        return {}


def swapusage_used_mb():
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"used = ([\d.]+)M", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def parse_log(name):
    d = {"text_layers": []}
    log = OUT / name / "run.log"
    if not log.exists():
        return d
    for line in open(log, encoding="utf-8", errors="replace"):
        line = line.strip()
        m = re.match(r"qimage-timing: text_layer (\d+) load=([\d.]+)s compute=([\d.]+)s", line)
        if m:
            d["text_layers"].append({"i": int(m.group(1)), "load": float(m.group(2)),
                                     "compute": float(m.group(3))})
            continue
        m = re.match(r"qimage-timing: text_layers embed=([\d.]+)s load=([\d.]+)s compute=([\d.]+)s(?: join=([\d.]+)s)?", line)
        if m:
            d["text_embed_s"], d["text_load_s"], d["text_compute_s"] = (float(m.group(i)) for i in (1, 2, 3))
            if m.group(4):
                d["text_join_s"] = float(m.group(4))
            continue
        m = re.match(r"qimage-timing: text_prefetch enabled=(\d+) window=(\d+)(?: purge=(\d+))?(.*)$", line)
        if m:
            d["prefetch_enabled"], d["prefetch_window"] = int(m.group(1)), int(m.group(2))
            d["prefetch_rest"] = (m.group(4) or "").strip()
            continue
        if "text prefetch disabled by the memory gate" in line:
            d["prefetch_gate_degraded"] = True
            continue
        m = re.match(r"qimage-timing: (\w[\w ]*?) ([\d.]+)s(?: (.*))?$", line)
        if m:
            d[m.group(1)] = {"s": float(m.group(2)), "rest": m.group(3) or ""}
            continue
        m = re.match(r"qimage-timing: step (\d+) ([\d.]+)ms (\w+)", line)
        if m:
            d.setdefault("steps", []).append({"t": int(m.group(1)), "ms": float(m.group(2)), "kind": m.group(3)})
            continue
        m = re.match(r"qimage-timing: memory .*peak=(\d+) bytes", line)
        if m:
            d["peak_bytes"] = int(m.group(1))
            continue
        m = re.match(r"Generated in ([\d.]+)s", line)
        if m:
            d["generated_s"] = float(m.group(1))
    return d


def run_arm(name, prompt_id, w, h, steps, extra_env=None):
    seed, prompt = PROMPTS[prompt_id]
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    log = arm_dir / "run.log"
    ppm = arm_dir / "image.ppm"
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1")
    # default path: no lever env at all (tier cap + memory gate decide)
    for k in list(env):
        if k.startswith("APXINF_QWEN_IMAGE_TEXT_PREFETCH") or k.startswith("APXINF_QWEN_IMAGE_PREFETCH"):
            env.pop(k)
    env.update(extra_env or {})
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP,
                   "--model-variant", "auto", "--step-cache-ratio", "0.25",
                   "--prompt", prompt, "--width", str(w), "--height", str(h),
                   "--seed", str(seed), "--steps", str(steps), "--output", str(ppm)]
    vm0, swap0 = vmstat_counters(), swapusage_used_mb()
    t0 = time.time()
    max_rss_kb = 0
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ET, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                pids = subprocess.run(["pgrep", "-f", "release/apxinf generate-image"],
                                      capture_output=True, text=True, timeout=5).stdout.split()
                for pid in pids:
                    out = subprocess.run(["ps", "-o", "rss=", "-p", pid],
                                         capture_output=True, text=True, timeout=5).stdout.strip()
                    if out:
                        max_rss_kb = max(max_rss_kb, int(out.splitlines()[-1]))
            except Exception:
                pass
            time.sleep(1.0)
        r = proc
    el = time.time() - t0
    vm1, swap1 = vmstat_counters(), swapusage_used_mb()
    stats = parse_log(name)
    rec = {"arm": name, "prompt": prompt_id, "width": w, "height": h, "seed": seed,
           "steps": steps, "prompt_chars": len(prompt), "extra_env": extra_env or {},
           "rc": r.returncode, "wall_s": round(el, 1),
           "vmstat_before": vm0, "vmstat_after": vm1,
           "swapouts_delta": vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0),
           "pageouts_delta": vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0),
           "swapusage_used_mb_before": swap0, "swapusage_used_mb_after": swap1,
           "max_rss_bytes_polled": max_rss_kb * 1024,
           "log": stats}
    if ppm.exists():
        rec["ppm_sha256"] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    ok = r.returncode == 0 and ppm.exists()
    rec["status"] = "complete" if ok else "failed"
    receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def quarantine(name):
    src = OUT / name
    dst = OUT / f"{name}-tainted"
    n = 1
    while dst.with_name(f"{dst.name}-{n}").exists():
        n += 1
    target = dst if not dst.exists() else dst.with_name(f"{dst.name}-{n}")
    shutil.move(str(src), str(target))
    return target


if __name__ == "__main__":
    phases = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ARMS)
    for phase in phases:
        for (name, prompt_id, w, h, steps, extra_env) in ARMS[phase]:
            if arm_done(name):
                print(f"=== {name} SKIP (complete)", flush=True)
                continue
            attempt = 0
            while True:
                attempt += 1
                print(f"=== {name} start {prompt_id} {w}x{h} steps={steps} env={extra_env} try={attempt} {time.strftime('%H:%M:%S')}", flush=True)
                rec = run_arm(name, prompt_id, w, h, steps, extra_env)
                so, po = rec["swapouts_delta"], rec["pageouts_delta"]
                print(f"=== {name} end rc={rec['rc']} wall={rec['wall_s']}s "
                      f"sha={rec.get('ppm_sha256', '')[:16]} swapouts+{so} pageouts+{po}", flush=True)
                contaminated = so > SWAPOUT_LIMIT or po > PAGEOUT_LIMIT
                if contaminated and attempt == 1:
                    print(f"=== {name} contaminated: quarantine and rerun once", flush=True)
                    quarantine(name)
                    continue
                if contaminated:
                    rec["status"] = "failed"
                    rec["fail_reason"] = "contaminated"
                    receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
                break
    print("DONE", flush=True)

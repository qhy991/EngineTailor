#!/usr/bin/env python3
"""#231 round 22: text-encode output cache — cold vs warm paired arms.

Binary: dedicated worktree build at apxinf-metal tip e8be1a78 + the round-22
cache (branch agent/text-encode-cache-67df2928c357).

Arms (fresh process each, dual Metal locks, APXINF_QWEN_IMAGE_TIMING=1,
default prefetch env — the gate decides per arm):

  long-zh @512²  (T_raw=2048, seed 44, frozen anchor e157be6032a63cbf)
    cache-long-cold-a  fresh cache dir  -> miss (encode + store)
    cache-long-warm-a  same dir         -> hit  (cross-process hit)
    cache-long-cold-b  second fresh dir -> miss
    cache-long-warm-b  same dir as -b   -> hit
  comp-en @1024×576 (T=69, seed 42, frozen anchor fb7234ffd4615eb7)
    cache-comp-cold    fresh cache dir  -> miss
    cache-comp-warm    same dir         -> hit

Rollback arm (bit-exactness of the disabled path):
  rollback-long-512x512  APXINF_QWEN_IMAGE_TEXT_CACHE=0, default dir unused

Contamination rule (round-18 owner rule): swapouts Δ>5,000 or pageouts
Δ>500,000 in an arm window -> quarantine the arm dir (-tainted) and rerun once.

Hit-rate note: constructed suite is 2 cold misses + 4 warm hits per
long session; the session-level expectation comes from round 21's suite
(hit_rate.json), not from these arms.
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/text-encode-cache-67df2928c357"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/text-encode-cache-67df2928c357/target/release/apxinf",
)
PY = "/tmp/qwenane313/bin/python"
OUT = Path(os.environ.get("R22_OUT", "/tmp/r22")); OUT.mkdir(exist_ok=True)

LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

# (name, prompt_id, prompt, w, h, seed, cache_mode)
# cache_mode: "fresh" = new empty cache dir; "reuse:<arm>" = the cold arm's dir;
# "off" = APXINF_QWEN_IMAGE_TEXT_CACHE=0.
ARMS = [
    ("cache-long-cold-a", "long", LONG_ZH, 512, 512, 44, "fresh"),
    ("cache-long-warm-a", "long", LONG_ZH, 512, 512, 44, "reuse:cache-long-cold-a"),
    ("cache-long-cold-b", "long", LONG_ZH, 512, 512, 44, "fresh"),
    ("cache-long-warm-b", "long", LONG_ZH, 512, 512, 44, "reuse:cache-long-cold-b"),
    ("cache-comp-cold", "comp", COMP_EN, 1024, 576, 42, "fresh"),
    ("cache-comp-warm", "comp", COMP_EN, 1024, 576, 42, "reuse:cache-comp-cold"),
    ("rollback-long-512x512", "long", LONG_ZH, 512, 512, 44, "off"),
]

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
        m = re.match(r"qimage-timing: text_encode_cache hit=(\d) key=(\w+)(?: bytes=(\d+) load=([\d.]+)s)?", line)
        if m:
            d["cache"] = {"hit": int(m.group(1)), "key": m.group(2),
                          "bytes": int(m.group(3)) if m.group(3) else None,
                          "load_s": float(m.group(4)) if m.group(4) else None}
            continue
        m = re.match(r"qimage-timing: text_encode_cache store key=(\w+) bytes=(\d+)", line)
        if m:
            d["cache_store"] = {"key": m.group(1), "bytes": int(m.group(2))}
            continue
        m = re.match(r"qimage-timing: text_encode_cache disabled", line)
        if m:
            d["cache_disabled"] = True
            continue
        m = re.match(r"qimage-timing: text_layer (\d+) load=([\d.]+)s compute=([\d.]+)s", line)
        if m:
            d["text_layers"].append({"i": int(m.group(1)), "load": float(m.group(2)),
                                     "compute": float(m.group(3))})
            continue
        m = re.match(r"qimage-timing: text_layers embed=([\d.]+)s load=([\d.]+)s compute=([\d.]+)s join=([\d.]+)s", line)
        if m:
            (d["text_embed_s"], d["text_load_s"], d["text_compute_s"], d["text_join_s"]) = \
                (float(m.group(i)) for i in (1, 2, 3, 4))
            continue
        m = re.match(r"qimage-timing: text_prefetch enabled=(\d+) window=(\d+)", line)
        if m:
            d["prefetch_enabled"], d["prefetch_window"] = int(m.group(1)), int(m.group(2))
            continue
        if "text prefetch disabled by the memory gate" in line:
            d["prefetch_gate_degraded"] = True
            continue
        m = re.match(r"qimage-timing: step (\d+) ([\d.]+)ms (\w+)", line)
        if m:
            d.setdefault("steps", []).append({"t": int(m.group(1)), "ms": float(m.group(2)),
                                              "kind": m.group(3)})
            continue
        m = re.match(r"qimage-timing: memory .*peak=(\d+) bytes", line)
        if m:
            d["peak_bytes"] = int(m.group(1))
            continue
        m = re.match(r"qimage-timing: (\w[\w ]*?) ([\d.]+)s(?: (.*))?$", line)
        if m:
            d[m.group(1)] = {"s": float(m.group(2)), "rest": m.group(3) or ""}
            continue
        m = re.match(r"Generated in ([\d.]+)s", line)
        if m:
            d["generated_s"] = float(m.group(1))
    return d


def run_arm(name, prompt_id, prompt, w, h, seed, cache_mode, cache_dirs):
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    log = arm_dir / "run.log"
    ppm = arm_dir / "image.ppm"
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1")
    for k in list(env):
        if k.startswith("APXINF_QWEN_IMAGE_TEXT_PREFETCH") or k.startswith("APXINF_QWEN_IMAGE_PREFETCH"):
            env.pop(k)
    if cache_mode == "off":
        env["APXINF_QWEN_IMAGE_TEXT_CACHE"] = "0"
        env["APXINF_QWEN_IMAGE_TEXT_CACHE_DIR"] = str(arm_dir / "unused-cache")
    else:
        if cache_mode == "fresh":
            cache_dir = arm_dir / "tencache"
            shutil.rmtree(cache_dir, ignore_errors=True)
            cache_dir.mkdir(parents=True)
        else:
            cache_dir = cache_dirs[cache_mode.split(":", 1)[1]]
        cache_dirs[name] = cache_dir
        env["APXINF_QWEN_IMAGE_TEXT_CACHE_DIR"] = str(cache_dir)
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP,
                   "--model-variant", "auto", "--step-cache-ratio", "0.25",
                   "--prompt", prompt, "--width", str(w), "--height", str(h),
                   "--seed", str(seed), "--steps", "40", "--output", str(ppm)]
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
           "cache_mode": cache_mode,
           "cache_dir": env.get("APXINF_QWEN_IMAGE_TEXT_CACHE_DIR"),
           "bin": BIN, "bin_mtime": os.path.getmtime(BIN),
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
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    cache_dirs = {}
    for (name, prompt_id, prompt, w, h, seed, cache_mode) in ARMS:
        if only and name not in only:
            continue
        if arm_done(name):
            print(f"=== {name} SKIP (complete)", flush=True)
            continue
        attempt = 0
        while True:
            attempt += 1
            print(f"=== {name} start {prompt_id} {w}x{h} cache={cache_mode} try={attempt} {time.strftime('%H:%M:%S')}", flush=True)
            rec = run_arm(name, prompt_id, prompt, w, h, seed, cache_mode, cache_dirs)
            so, po = rec["swapouts_delta"], rec["pageouts_delta"]
            cache = rec["log"].get("cache") or rec["log"].get("cache_store") or {}
            print(f"=== {name} end rc={rec['rc']} wall={rec['wall_s']}s "
                  f"sha={rec.get('ppm_sha256', '')[:16]} cache={cache} "
                  f"swapouts+{so} pageouts+{po}", flush=True)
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

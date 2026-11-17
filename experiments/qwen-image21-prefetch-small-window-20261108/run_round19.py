#!/usr/bin/env python3
"""#222 round 19: text-encoder prefetch small window + memory gate.

Arms (fresh process each, dual Metal locks, APXINF_QWEN_IMAGE_TIMING=1):

  phase canary    — comp@512² B(forced off) then A(forced on): smoke + logs.
  phase aa        — comp@512² forced-off twice: same-binary repeat bit-exact.
  phase abba      — long@512², A=forced on B=forced off, order A B B A:
                    the round-17 main-gain pair (encode ~-3 s / e2e ~-2%).
  phase tiers     — comp paired B(forced off)/A(default env) at
                    512²/1024×576/1328². A runs on the *default* path so the
                    raised tier cap and the memory gate admit are measured,
                    not just the forced lever. 1328² is the swap focus.
  phase gatecheck — comp@512² with MIN_FREE_MB=999999 (must degrade with the
                    gate log and match the B hash) and comp@512² WINDOW=2
                    forced on (window knob smoke; must match the A hash).

Contamination rule (round-18 owner rule): swapouts Δ>5,000 or pageouts
Δ>500,000 in an arm window → quarantine the arm dir (-tainted) and rerun
once. An A arm whose log shows the prefetch disabled (gate degrade or
unexpected default) is invalid and reruns once as well.

Resumable: an arm whose receipt says complete is skipped.
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/prefetch-small-window-a2eda78e07f3"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/prefetch-small-window-a2eda78e07f3/target/release/apxinf",
)
PY = "/tmp/qwenane313/bin/python"
OUT = Path("/tmp/r19"); OUT.mkdir(exist_ok=True)

LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

PROMPTS = {
    "long": (44, LONG_ZH),
    "comp": (42, COMP_EN),
}

# env_mode: "off" forces APXINF_QWEN_IMAGE_TEXT_PREFETCH=0, "on" forces 1,
# "default" leaves the lever unset (tier cap + memory gate decide).
def tier(prompt, w, h, env_mode, tag="", extra_env=None):
    name = f"tier-{prompt}-{w}x{h}-{'A' if env_mode != 'off' else 'B'}{tag}"
    return (name, prompt, w, h, env_mode, extra_env or {})

ARMS = {
    "canary":   [tier("comp", 512, 512, "off", "-canary"),
                 tier("comp", 512, 512, "on", "-canary")],
    "aa":       [tier("comp", 512, 512, "off", "-aa1"),
                 tier("comp", 512, 512, "off", "-aa2")],
    "abba":     [tier("long", 512, 512, "on", "-a1"), tier("long", 512, 512, "off", "-b1"),
                 tier("long", 512, 512, "off", "-b2"), tier("long", 512, 512, "on", "-a2")],
    "tiers":    [tier("comp", 512, 512, "off"), tier("comp", 512, 512, "default"),
                 tier("comp", 1024, 576, "off"), tier("comp", 1024, 576, "default"),
                 tier("comp", 1328, 1328, "off"), tier("comp", 1328, 1328, "default")],
    "gatecheck": [tier("comp", 512, 512, "default", "-gate",
                       {"APXINF_QWEN_IMAGE_PREFETCH_MIN_AVAIL_MB": "999999"}),
                  tier("comp", 512, 512, "on", "-win2",
                       {"APXINF_QWEN_IMAGE_PREFETCH_WINDOW": "2"})],
}

# Blocking (default sorted) mode: the competing lines use it, and its kernel
# FIFO grants beat LOCK_NB polling. Same sorted order on both sides.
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
        m = re.match(r"qimage-timing: text_layers embed=([\d.]+)s load=([\d.]+)s compute=([\d.]+)s", line)
        if m:
            d["text_embed_s"], d["text_load_s"], d["text_compute_s"] = (float(m.group(i)) for i in (1, 2, 3))
            continue
        m = re.match(r"qimage-timing: text_prefetch enabled=(\d+) window=(\d+)", line)
        if m:
            d["prefetch_enabled"], d["prefetch_window"] = int(m.group(1)), int(m.group(2))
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
            d.setdefault("steps", []).append(float(m.group(2)))
            continue
        m = re.match(r"qimage-timing: memory .*peak=(\d+) bytes", line)
        if m:
            d["peak_bytes"] = int(m.group(1))
            continue
        m = re.match(r"Generated in ([\d.]+)s", line)
        if m:
            d["generated_s"] = float(m.group(1))
    return d


def run_arm(name, prompt_id, w, h, env_mode, extra_env):
    seed, prompt = PROMPTS[prompt_id]
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    log = arm_dir / "run.log"
    ppm = arm_dir / "image.ppm"
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1")
    env.pop("APXINF_QWEN_IMAGE_TEXT_PREFETCH", None)
    env.pop("APXINF_QWEN_IMAGE_PREFETCH_WINDOW", None)
    env.pop("APXINF_QWEN_IMAGE_PREFETCH_MIN_AVAIL_MB", None)
    env.pop("APXINF_QWEN_IMAGE_PREFETCH_MAX_SWAP_MB", None)
    if env_mode == "off":
        env["APXINF_QWEN_IMAGE_TEXT_PREFETCH"] = "0"
    elif env_mode == "on":
        env["APXINF_QWEN_IMAGE_TEXT_PREFETCH"] = "1"
    env.update(extra_env)
    expect_on = env_mode != "off" and "APXINF_QWEN_IMAGE_PREFETCH_MIN_AVAIL_MB" not in extra_env
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP,
                   "--model-variant", "auto", "--step-cache-ratio", "0.25",
                   "--prompt", prompt, "--width", str(w), "--height", str(h),
                   "--seed", str(seed), "--steps", "40", "--output", str(ppm)]
    vm0, swap0 = vmstat_counters(), swapusage_used_mb()
    t0 = time.time()
    max_rss_kb = 0
    # Never hash a stale image from a prior attempt: if this run fails before
    # writing a new image.ppm, the receipt must not carry the old file's hash.
    ppm.unlink(missing_ok=True)
    with open(log, "w") as fh:
        # NB: no `/usr/bin/time -l` wrapper — SIP strips DYLD_LIBRARY_PATH
        # through Apple platform binaries and the MLX dylib then fails to
        # load. Peak RSS comes from 1 Hz ps polling of the child instead.
        proc = subprocess.Popen(cmd, cwd=ET, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                # lock_run spawns apxinf as a grandchild; find it by name.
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
           "env_mode": env_mode, "extra_env": extra_env, "expect_on": expect_on,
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
    on_mismatch = ok and stats.get("prefetch_enabled") is not None and \
        bool(stats.get("prefetch_enabled")) != expect_on
    rec["prefetch_state_as_expected"] = not on_mismatch
    rec["status"] = "complete" if ok and not on_mismatch else "failed"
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
        for (name, prompt_id, w, h, env_mode, extra_env) in ARMS[phase]:
            if arm_done(name):
                print(f"=== {name} SKIP (complete)", flush=True)
                continue
            attempt = 0
            while True:
                attempt += 1
                print(f"=== {name} start env={env_mode} {prompt_id} {w}x{h} try={attempt} {time.strftime('%H:%M:%S')}", flush=True)
                rec = run_arm(name, prompt_id, w, h, env_mode, extra_env)
                so, po = rec["swapouts_delta"], rec["pageouts_delta"]
                print(f"=== {name} end rc={rec['rc']} wall={rec['wall_s']}s "
                      f"sha={rec.get('ppm_sha256', '')[:16]} swapouts+{so} pageouts+{po} "
                      f"prefetch={rec['log'].get('prefetch_enabled')}", flush=True)
                contaminated = so > SWAPOUT_LIMIT or po > PAGEOUT_LIMIT
                state_bad = not rec["prefetch_state_as_expected"]
                if (contaminated or state_bad) and attempt == 1:
                    why = "contaminated" if contaminated else "prefetch-state-mismatch"
                    print(f"=== {name} {why}: quarantine and rerun once", flush=True)
                    quarantine(name)
                    continue
                if contaminated or state_bad:
                    rec["status"] = "failed"
                    rec["fail_reason"] = "contaminated" if contaminated else "prefetch-state-mismatch"
                    receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
                break
    print("DONE", flush=True)

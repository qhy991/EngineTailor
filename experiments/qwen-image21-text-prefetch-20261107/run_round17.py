#!/usr/bin/env python3
"""#217 round 17: text-encoder weight disk-I/O prefetch overlap.

Arms (fresh process each, dual Metal locks, APXINF_QWEN_IMAGE_TIMING=1):

  phase quantify  — task 1 serial-segment breakdown: short/medium/long @512²,
                    prefetch=0 (rollback env), per-layer load/compute recorder.
  phase aa        — A/A: same three arms again prefetch=0; PPM SHA-256 vs
                    quantify arms and the round-14 frozen hashes.
  phase abba      — long @512², A=prefetch-on B=prefetch-off, order A B B A.
  phase tiers     — composition-en paired A/B at 512²/1024²/1328².

Resumable: an arm whose receipt says complete is skipped.
"""
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/text-encoder-io-overlap-f6373d2c7c92"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
BIN = os.environ.get(
    "APXINF_BIN",
    "/Users/haiyan-mini/src/apxinf-metal/text-encoder-io-overlap-f6373d2c7c92/target/release/apxinf",
)
PY = "/tmp/qwenane313/bin/python"
OUT = Path("/tmp/r17"); OUT.mkdir(exist_ok=True)

LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

PROMPTS = {
    "short":  (42, COMP_EN),
    "medium": (44, LONG_ZH[:1200]),
    "long":   (44, LONG_ZH),
    "comp":   (42, COMP_EN),
}

# (name, prompt, width, height, prefetch: 0|1)
def tier(prompt, w, h, prefetch, tag=""):
    return (f"tier-{prompt}-{w}x{h}-{'A' if prefetch else 'B'}{tag}", prompt, w, h, prefetch)

ARMS = {
    "canary":   [("canary-comp-512x512-B", "comp", 512, 512, 0),
                 ("canary-comp-512x512-A", "comp", 512, 512, 1)],
    "quantify": [tier(p, 512, 512, 0) for p in ["short", "medium", "long"]],
    "aa":       [tier(p, 512, 512, 0, "-aa") for p in ["short", "medium", "long"]],
    "abba":     [tier("long", 512, 512, 1, "-a1"), tier("long", 512, 512, 0, "-b1"),
                 tier("long", 512, 512, 0, "-b2"), tier("long", 512, 512, 1, "-a2")],
    "tiers":    [tier("comp", 512, 512, 1), tier("comp", 512, 512, 0),
                 tier("comp", 1024, 576, 1), tier("comp", 1024, 576, 0),
                 tier("comp", 1328, 1328, 1), tier("comp", 1328, 1328, 0)],
}

# Blocking (default sorted) mode: the competing dlite/op-cost lines use it,
# and its kernel FIFO grants beat LOCK_NB polling — ordered mode starves
# against any blocked waiter. Same sorted order on both sides, no deadlock.
LOCKS = [PY, "-m", "orchestrate.lock_run",
         "--lock", "/tmp/enginetailor-metal.lock",
         "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
         "--"]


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
        swap = {k: int(v) for k, v in
                re.findall(r"^(Swapouts|Swapins):\s+(\d+)", out, re.M)}
        return swap
    except Exception:
        return {}


def run_arm(name, prompt_id, w, h, prefetch):
    seed, prompt = PROMPTS[prompt_id]
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=True)
    log = arm_dir / "run.log"
    ppm = arm_dir / "image.ppm"
    env = dict(os.environ,
               DYLD_LIBRARY_PATH="/tmp/qwenane313/lib/python3.13/site-packages/mlx/lib",
               APXINF_QWEN_IMAGE_TIMING="1",
               APXINF_QWEN_IMAGE_TEXT_PREFETCH=str(prefetch))
    cmd = LOCKS + [BIN, "generate-image", "--model", SNAP, "--model-variant", "auto",
                   "--step-cache-ratio", "0.25", "--prompt", prompt,
                   "--width", str(w), "--height", str(h), "--seed", str(seed),
                   "--steps", "40", "--output", str(ppm)]
    swap0 = vmstat_swap()
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=ET, env=env, stdout=fh, stderr=subprocess.STDOUT)
    el = time.time() - t0
    swap1 = vmstat_swap()
    rec = {"arm": name, "prompt": prompt_id, "width": w, "height": h, "seed": seed,
           "prefetch": prefetch, "rc": r.returncode, "wall_s": round(el, 1),
           "swap_before": swap0, "swap_after": swap1,
           "swapouts_delta": swap1.get("Swapouts", 0) - swap0.get("Swapouts", 0),
           "status": "complete" if r.returncode == 0 and ppm.exists() else "failed"}
    if ppm.exists():
        rec["ppm_sha256"] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    receipt_path(name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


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


if __name__ == "__main__":
    phases = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ARMS)
    for phase in phases:
        for (name, prompt_id, w, h, prefetch) in ARMS[phase]:
            if arm_done(name):
                print(f"=== {name} SKIP (complete)", flush=True)
                continue
            print(f"=== {name} start prefetch={prefetch} {prompt_id} {w}x{h} {time.strftime('%H:%M:%S')}", flush=True)
            rec = run_arm(name, prompt_id, w, h, prefetch)
            print(f"=== {name} end rc={rec['rc']} wall={rec['wall_s']}s sha={rec.get('ppm_sha256', '')[:16]} swapouts+{rec['swapouts_delta']}", flush=True)
    print("DONE", flush=True)

#!/usr/bin/env python3
"""#259 round 30: cross-request DiT text-K/V cache (B+) — cold/warm paired arms.

Candidate binary: apxinf-metal agent/text-kv-cache-902acd870cf5 (port of
e7b83496 onto 93dfa232 + KV-lookup-before-encode reorder). Anchor binary:
base-r25 worktree build @ 8c9c3724 (runtime-identical to origin/main for
metal_qwen_image; verified empty diff).

Arms (fresh process each, dual Metal locks via orchestrate.lock_run,
APXINF_QWEN_IMAGE_TIMING=1, DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib, shipped
defaults otherwise: ANE on, step-cache 0.25, 40 steps):

  long-zh @512x512 seed 44:
    warmup-long   (unmeasured setup) KV=0, encode dir E fresh -> populates E
    cold-a        KV on, kv dir KA fresh (encode HIT, KV miss+store)
    warm-a        KV on, kv dir KA      (KV HIT, encode skipped)
    warm-b        KV on, kv dir KA      (KV HIT again; ABBA reversed rerun)
    cold-b        KV on, kv dir KB fresh (encode HIT, KV miss+store)
    rollback-r    KV=0, encode dir E (warm) -> legacy path on candidate binary
    base-a        anchor binary (no KV feature), encode dir E -> unmodified tip
  comp-en @512x512 seed 42:
    comp-cold     KV on, kv dir KC fresh (encode MISS + KV miss+store)
    comp-warm     KV on, kv dir KC      (KV HIT)

Parity: every long PPM must be byte-identical to cold-a (max|dp| = 0 <=
0.035), comp PPMs byte-identical to each other. Memory: per-arm peak from
the qimage-timing memory line; swapouts/pageouts deltas per arm window
(round-18 contamination rule: swapouts d>5000 or pageouts d>500000 ->
quarantine arm dir and rerun once). Red line: swap used >8192 MB before an
arm -> abort (owner rule: no measurement over 8 GB swap).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/pick-next-direction-902acd870cf5"
CAND = "/Users/haiyan-mini/src/apxinf-metal/text-kv-cache-902acd870cf5/target/release/apxinf"
BASE = "/Users/haiyan-mini/Agent4Kernel/apxinf-wt/base-r25/target/release/apxinf"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
OUT = Path(os.environ.get("R30_OUT", "/tmp/r30")); OUT.mkdir(parents=True, exist_ok=True)

LONG_ZH = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

LOCK = ["python3", "-m", "orchestrate.lock_run",
        "--lock", "/tmp/enginetailor-metal.lock",
        "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
        "--"]
SWAP_REDLINE_MB = 8192
SWAPOUT_LIMIT = 5_000
PAGEOUT_LIMIT = 500_000

# (name, binary, prompt, seed, kv_switch, kv_dir, encode_dir_warm)
ARMS = [
    ("warmup-long", CAND, "long", 44, "0", "KW", False),
    ("cold-a",      CAND, "long", 44, "1", "KA", True),
    ("warm-a",      CAND, "long", 44, "1", "KA", True),
    ("warm-b",      CAND, "long", 44, "1", "KA", True),
    ("cold-b",      CAND, "long", 44, "1", "KB", True),
    ("rollback-r",  CAND, "long", 44, "0", "KA", True),
    ("base-a",      BASE, "long", 44, "0", "KA", True),
    ("comp-cold",   CAND, "comp", 42, "1", "KC", True),
    ("comp-warm",   CAND, "comp", 42, "1", "KC", True),
]


def vmstat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    return {k: int(v) for k, v in re.findall(r"^(Swapouts|Swapins|Pageouts):\s+(\d+)", out, re.M)}


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else None


def parse_log(log):
    d = {}
    def secs(key, pat):
        m = re.findall(pat, log)
        d[key] = [float(x) for x in m]
    secs("text_encode", r"qimage-timing: text_encode ([\d.]+)s")
    secs("text_cache", r"qimage-timing: text_cache ([\d.]+)s")
    secs("step_prepare", r"qimage-timing: step_prepare ([\d.]+)s")
    secs("denoise_loop", r"qimage-timing: denoise_loop ([\d.]+)s")
    secs("vae", r"qimage-timing: vae_decode ([\d.]+)s")
    secs("generated", r"Generated in ([\d.]+)s")
    d["steps_ms"] = [float(x) for x in re.findall(r"qimage-timing: step \d+ ([\d.]+)ms", log)]
    d["kv_hits"] = re.findall(r"text_kv_cache hit=(\d)", log)
    d["kv_load_s"] = [float(x) for x in re.findall(r"text_kv_cache hit=1 .*? load=([\d.]+)s", log)]
    d["kv_store_s"] = [float(x) for x in re.findall(r"text_kv_cache store .*? took=([\d.]+)s", log)]
    d["encode_hits"] = re.findall(r"text_encode_cache hit=(\d)", log)
    m = re.search(r"qimage-timing: memory active=(\d+) cache=(\d+) peak=(\d+) bytes", log)
    d["memory"] = {"active": int(m.group(1)), "cache": int(m.group(2)), "peak": int(m.group(3))} if m else None
    m = re.search(r"ane_block wait=([\d.]+)s convert=([\d.]+)s predict=([\d.]+)s\s+calls=(\d+) copies=(\d+)", log)
    d["ane_block"] = ({"wait": float(m.group(1)), "convert": float(m.group(2)),
                       "predict": float(m.group(3)), "calls": int(m.group(4)),
                       "copies": int(m.group(5))} if m else None)
    d["ane_admitted"] = "admitted by the memory gate" in log
    d["ane_disabled"] = "disabled by the memory gate" in log
    d["text_cache_calls"] = re.findall(r"text_cache_calls=(\d+)", log)
    d["steps_skip"] = len(re.findall(r"qimage-timing: step \d+ [\d.]+ms skip", log))
    d["steps_compute"] = len(re.findall(r"qimage-timing: step \d+ [\d.]+ms compute", log))
    # Generate-window thrash check (round-25b void criterion = rising step
    # walls): first-half vs second-half mean of the compute steps' walls.
    walls = [float(x) for x in re.findall(r"qimage-timing: step \d+ ([\d.]+)ms compute", log) if float(x) > 100]
    if len(walls) >= 4:
        h = len(walls) // 2
        d["step_first_half_ms"] = sum(walls[:h]) / h
        d["step_second_half_ms"] = sum(walls[h:]) / (len(walls) - h)
        d["step_drift_ratio"] = d["step_second_half_ms"] / d["step_first_half_ms"]
    return d


def run_arm(name, binary, prompt_kind, seed, kv_switch, kv_dir, measured=True):
    arm = OUT / name
    if (arm / "receipt.json").exists():
        try:
            if json.loads((arm / "receipt.json").read_text()).get("status") == "complete":
                print(f"=== {name}: already complete, skip")
                return True
        except Exception:
            pass
    shutil.rmtree(arm, ignore_errors=True)
    arm.mkdir(parents=True)
    enc_dir = OUT / "cache-encode"
    kvd = OUT / f"cache-kv-{kv_dir}"
    if kv_dir == "KA" and name == "cold-a":
        shutil.rmtree(kvd, ignore_errors=True)  # fresh KV dir for this pair
    if kv_dir == "KB" and name == "cold-b":
        shutil.rmtree(kvd, ignore_errors=True)
    if kv_dir == "KC" and name == "comp-cold":
        shutil.rmtree(kvd, ignore_errors=True)
    if name == "warmup-long":
        shutil.rmtree(enc_dir, ignore_errors=True)  # fresh encode dir
        shutil.rmtree(OUT / "cache-kv-KW", ignore_errors=True)
        kvd = OUT / "cache-kv-KW"

    su = swap_used_mb()
    if su is not None and su > SWAP_REDLINE_MB:
        print(f"REDLINE: swap used {su:.0f} MB > {SWAP_REDLINE_MB} before {name}; aborting", flush=True)
        return False
    before = vmstat()
    t0 = time.time()
    prompt = LONG_ZH if prompt_kind == "long" else COMP_EN
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = os.path.expanduser("~/mlx-sdk/lib")
    env["APXINF_QWEN_IMAGE_TIMING"] = "1"
    env["APXINF_QWEN_IMAGE_TEXT_CACHE_DIR"] = str(enc_dir)
    env["APXINF_QWEN_IMAGE_TEXT_KV_CACHE_DIR"] = str(kvd)
    env["APXINF_QWEN_IMAGE_TEXT_KV_CACHE"] = kv_switch
    # subprocess env= replaces the child's environment wholesale, which is the
    # shell-inline-prefix behavior round 25b documented (/usr/bin/env strips
    # DYLD_* on this macOS when going through `env VAR=... cmd`).
    cmd = LOCK + [binary, "generate-image", "--model", SNAP, "--model-variant", "auto",
                  "--step-cache-ratio", "0.25", "--prompt", prompt,
                  "--width", "512", "--height", "512", "--seed", str(seed),
                  "--steps", "40", "--output", str(arm / "image.ppm")]
    print(f"=== {name} swap={su:.0f}MB swapouts={before.get('Swapouts')} {time.strftime('%H:%M:%S')}", flush=True)
    with open(arm / "run.log", "w") as f:
        rc = subprocess.run(cmd, cwd=ET, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    after = vmstat()
    deltas = {k: after.get(k, 0) - before.get(k, 0) for k in ("Swapouts", "Swapins", "Pageouts")}
    log = (arm / "run.log").read_text()
    parsed = parse_log(log)
    # Ambient-churn policy (round-30 amendment, recorded in PLAN.md §4): on
    # this host every arm moves 0.6-1.5 GB of idle pages during load+generate
    # (OS 27.0.1 churn), so the round-18 >5000-swapout auto-rerun fired on
    # EVERY arm without changing the reading (cold-a: 45,816 -> rerun 38,872)
    # and destroyed the second copy. Keep the arm, flag the deltas, and let
    # the analysis judge contamination from the generate window itself
    # (step-wall drift ratio; round-25b's void criterion is a rising trend).
    contaminated = deltas["Swapouts"] > SWAPOUT_LIMIT or deltas["Pageouts"] > PAGEOUT_LIMIT
    receipt = {"arm": name, "binary": binary, "kv_switch": kv_switch, "kv_dir": kv_dir,
               "prompt": prompt_kind, "seed": seed, "rc": rc, "wall_s": wall,
               "swap_used_mb_before": su, "vm_deltas": deltas, "parsed": parsed,
               "churn_flagged": contaminated,
               "status": "complete" if rc == 0 and parsed["generated"] else "failed"}
    (arm / "receipt.json").write_text(json.dumps(receipt, indent=1))
    gen = parsed["generated"][-1] if parsed["generated"] else -1
    drift = parsed.get("step_drift_ratio")
    print(f"    rc={rc} generated={gen}s wall={wall:.0f}s dSwapouts={deltas['Swapouts']} "
          f"drift={drift if drift else '?'} churn={contaminated} "
          f"peak={parsed['memory']['peak'] if parsed['memory'] else '?'} kv={parsed['kv_hits']}", flush=True)
    return rc == 0


def main():
    only = sys.argv[1:] or None
    for (name, binary, kind, seed, kv, kvd, _w) in ARMS:
        if only and name not in only:
            continue
        r = run_arm(name, binary, kind, seed, kv, kvd)
        if r is False:
            print(f"ARM FAILED: {name}", flush=True)
            sys.exit(1)
        time.sleep(20 if name == "warmup-long" else 45)
    print("ALLDONE")


if __name__ == "__main__":
    main()

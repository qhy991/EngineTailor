#!/usr/bin/env python3
"""#265 round 32: the returning-user (first-request-HIT) session form.

Candidate binary: apxinf-metal agent/qwen-image-loop-driver-4a2af87e1d8f
@ 027665dc (= clean origin/main 27335c4c, which already carries the round-30
text-K/V cache, + the round-31 qwen_image_loop driver cherry-picked; zero
engine change). One process loads the model once and serves a scripted
4-request ALL-HIT sequence back to back:

  r1 long-zh @512x512 seed 44   KV HIT (A) / encode hit + recompute (B)
  r2 long-zh @512x512 seed 45   KV HIT (A) / encode hit + recompute (B)
  r3 comp-en @512x512 seed 42   KV HIT (A) / encode hit + recompute (B)
  r4 comp-en @512x512 seed 43   KV HIT (A) / encode hit + recompute (B)

The returning-user form: every request hits in the A arms from the very
first request of the session, so the session peak is the HIT-request peak
(round 30 measured 5.70 GiB vs 6.24 GiB miss) — the form in which the
KEEP's peak benefit finally shows at session level. B arms are the exact
legacy path (APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0) with pre-warmed encode
dirs: a returning user in the rollback world (the round-22 encode cache
exists in both worlds). The only paired variable is the KV cache layer.

Pre-warm: one unmeasured generator run W (KV on, fresh dirs KW/EW, spec
[long44, comp42] = miss+store each) populates both cache layers; the
populated dirs are then APFS-cloned per arm (content-keyed entries +
checkpoint pins, so clones hit). A1 reads its clone right after W (warmer
page cache); A2 reads its clone after two intervening B arms that each
move ~6 GiB through memory (near-real returning-user cold read).

Arms (each = one fresh process running the whole sequence; dual Metal
locks via orchestrate.lock_run; APXINF_QWEN_IMAGE_TIMING=1;
DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib; shipped defaults otherwise: ANE on,
step-cache 0.25, 40 steps), ABBA reversed:

  A1   KV on  (kv clone KA1, encode clone EA1)
  B1   KV off (encode clone EB1)   rollback arm
  B2   KV off (encode clone EB2)   reversed rerun
  A2   KV on  (kv clone KA2, encode clone EA2)

Parity: per-request PPM byte identity across arms (16/16); r1/r3
additionally against the round-30 anchors (long seed44 e3dd4e2b..., comp
seed42 a57d67bf...), r2/r4 against the round-31 ledger md5. max|dp| = 0
<= 0.035 expected (bit-level class; round-25b mapping of the owner 42/42
rule).

Memory: per-request MLX allocator peak from the qimage-timing memory line
(running process peak); arm peak = max over the sequence. F2 double gate:
A peak > B peak + 0.15 GiB -> FAIL; B - A < 0.30 GiB -> the session-peak
benefit does not manifest in this form -> STOP (expected ~0.54 GiB).
Red line: swap used >8192 MB before an arm -> abort (owner rule).
Round-30 ambient-churn amendment kept: every arm moves idle pages on this
host (macOS 27.0.1), so the >5000-swapout auto-rerun is replaced by
flagging + step-wall drift evidence (round-25b void criterion is a rising
trend).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/pick-next-bounded-4a2af87e1d8f"
BIN = "/Users/haiyan-mini/Agent4Kernel/apxinf-wt/loop-driver-4a2af87e1d8f/target/release/examples/qwen_image_loop"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
OUT = Path(os.environ.get("R32_OUT", "/tmp/r32")); OUT.mkdir(parents=True, exist_ok=True)

PROMPT_LONG = Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt"
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

SPEC = {
    "requests": [
        {"name": "r1-long-s44", "prompt_file": str(PROMPT_LONG), "width": 512, "height": 512,
         "seed": 44, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r2-long-s45", "prompt_file": str(PROMPT_LONG), "width": 512, "height": 512,
         "seed": 45, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r3-comp-s42", "prompt": COMP_EN, "width": 512, "height": 512,
         "seed": 42, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r4-comp-s43", "prompt": COMP_EN, "width": 512, "height": 512,
         "seed": 43, "steps": 40, "step_cache_ratio": 0.25},
    ]
}
PREWARM_SPEC = {"requests": [SPEC["requests"][0], SPEC["requests"][2]]}

LOCK = ["python3", "-m", "orchestrate.lock_run",
        "--lock", "/tmp/enginetailor-metal.lock",
        "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
        "--"]
SWAP_REDLINE_MB = 8192
SWAPOUT_LIMIT = 5_000
PAGEOUT_LIMIT = 500_000
SETTLE_S = 45

# (name, kv_switch, kv_dir, encode_dir) — dirs are clones of the pre-warm
# output, made before A1 starts so every measured arm only reads them.
ARMS = [
    ("A1", "1", "KA1", "EA1"),
    ("B1", "0", None, "EB1"),
    ("B2", "0", None, "EB2"),
    ("A2", "1", "KA2", "EA2"),
]

R30_ANCHORS = {  # request -> (md5, label); pre-warm output must match these
    "r1-long-s44": ("e3dd4e2b01185b21979bd37f56807cf6", "round-30 fresh-form long seed44"),
    "r3-comp-s42": ("a57d67bfeabcb0292401518f01b28179", "round-30 fresh-form comp seed42"),
}


def md5(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def vmstat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    return {k: int(v) for k, v in re.findall(r"^(Swapouts|Swapins|Pageouts):\s+(\d+)", out, re.M)}


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else None


def parse_log(log):
    """Split the interleaved qimage-timing/qimage-loop stream into per-request
    records. The engine's qimage-timing lines for a request precede the
    driver's `qimage-loop: <name> generated in <s>s` end marker, so timing
    lines accumulate into a pending record that flushes on the marker."""
    requests = {}
    order = []
    pending = None

    def flush(name, generated_s):
        nonlocal pending
        rec = pending or {}
        rec["generated_s"] = generated_s
        walls = [w for w in rec.get("step_walls_compute_ms", []) if w > 100]
        if len(walls) >= 4:
            h = len(walls) // 2
            first = sum(walls[:h]) / h
            second = sum(walls[h:]) / (len(walls) - h)
            rec["step_drift_ratio"] = second / first if first else None
        requests[name] = rec
        order.append(name)
        pending = None

    for line in log.splitlines():
        m = re.match(r"qimage-loop: loaded in ([\d.]+)s requests=(\d+)", line)
        if m:
            requests["@load"] = {"s": float(m.group(1))}
            continue
        m = re.match(r"qimage-loop: sequence of (\d+) requests in ([\d.]+)s", line)
        if m:
            requests["@sequence"] = {"s": float(m.group(2))}
            continue
        m = re.match(r"qimage-loop: (\S+) generated in ([\d.]+)s", line)
        if m:
            flush(m.group(1), float(m.group(2)))
            continue
        if pending is None:
            pending = {}
        m = re.match(r"qimage-timing: text_encode ([\d.]+)s raw_tokens=(\d+) kv_hit=(\w+)", line)
        if m:
            pending["text_encode"] = float(m.group(1))
            pending["raw_tokens"] = int(m.group(2))
            pending["kv_hit"] = m.group(3) == "true"
            continue
        m = re.match(r"qimage-timing: text_encode_cache hit=(\d) .* load=([\d.]+)s", line)
        if m:
            pending["encode_cache_hit"] = m.group(1) == "1"
            pending["encode_cache_load_s"] = float(m.group(2))
            continue
        m = re.match(r"qimage-timing: text_kv_cache hit=(\d) .* load=([\d.]+)s", line)
        if m:
            pending["kv_load_s"] = float(m.group(2))
            continue
        m = re.match(r"qimage-timing: text_kv_cache store .* took=([\d.]+)s", line)
        if m:
            pending["kv_store_s"] = float(m.group(1))
            continue
        m = re.match(r"qimage-timing: text_cache ([\d.]+)s text_len=(\d+) calls=(\d+)", line)
        if m:
            pending["text_cache"] = float(m.group(1))
            pending["text_len"] = int(m.group(2))
            pending["text_cache_calls"] = int(m.group(3))
            continue
        m = re.match(r"qimage-timing: step_prepare ([\d.]+)s", line)
        if m:
            pending["step_prepare"] = float(m.group(1))
            continue
        m = re.match(r"qimage-timing: denoise_loop ([\d.]+)s text_cache_calls=(\d+)", line)
        if m:
            pending["denoise_loop"] = float(m.group(1))
            continue
        m = re.match(r"qimage-timing: vae_decode ([\d.]+)s", line)
        if m:
            pending["vae"] = float(m.group(1))
            continue
        m = re.match(r"qimage-timing: memory active=(\d+) cache=(\d+) peak=(\d+) bytes", line)
        if m:
            pending["memory"] = {k: int(v) for k, v in
                                 zip(("active", "cache", "peak"), m.groups())}
            continue
        m = re.match(r"qimage-timing: step \d+ ([\d.]+)ms (compute|skip)", line)
        if m:
            pending.setdefault("step_walls_ms", []).append(float(m.group(1)))
            if m.group(2) == "compute":
                pending.setdefault("step_walls_compute_ms", []).append(float(m.group(1)))
            continue
        m = re.match(r"qimage-timing: ane_block wait=([\d.]+)s convert=([\d.]+)s "
                     r"predict=([\d.]+)s calls=(\d+) copies=(\d+)", line)
        if m:
            pending["ane_block"] = {"wait": float(m.group(1)), "convert": float(m.group(2)),
                                    "predict": float(m.group(3)), "calls": int(m.group(4)),
                                    "copies": int(m.group(5))}
            continue
        m = re.search(r"ANE MLP split (admitted|disabled) by the memory gate", line)
        if m:
            pending["ane_gate"] = m.group(1)
    return requests, order


def run_arm(name, kv_switch, kv_dir, enc_dir, spec, expect):
    arm = OUT / name
    arm.mkdir(parents=True, exist_ok=True)
    kvd = OUT / f"cache-kv-{kv_dir}" if kv_dir else None
    encd = OUT / f"cache-encode-{enc_dir}"
    spec_path = arm / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    su = swap_used_mb()
    if su is not None and su > SWAP_REDLINE_MB:
        print(f"REDLINE: swap used {su:.0f} MB > {SWAP_REDLINE_MB} before {name}; aborting", flush=True)
        return False
    before = vmstat()
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = os.path.expanduser("~/mlx-sdk/lib")
    env["APXINF_QWEN_IMAGE_TIMING"] = "1"
    env["APXINF_QWEN_IMAGE_TEXT_CACHE_DIR"] = str(encd)
    env["APXINF_QWEN_IMAGE_TEXT_KV_CACHE"] = kv_switch
    if kvd:
        env["APXINF_QWEN_IMAGE_TEXT_KV_CACHE_DIR"] = str(kvd)
    cmd = LOCK + [BIN, "--model", SNAP, "--model-variant", "auto",
                  "--spec", str(spec_path), "--output-dir", str(arm)]
    print(f"=== {name} kv={kv_switch} swap={su:.0f}MB swapouts={before.get('Swapouts')} "
          f"{time.strftime('%H:%M:%S')}", flush=True)
    t0 = time.time()
    with open(arm / "run.log", "w") as f:
        rc = subprocess.run(cmd, cwd=ET, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    after = vmstat()
    deltas = {k: after.get(k, 0) - before.get(k, 0) for k in ("Swapouts", "Swapins", "Pageouts")}
    log = (arm / "run.log").read_text()
    requests, order = parse_log(log)
    ane_gate = None
    m = re.search(r"ANE MLP split (admitted|disabled) by the memory gate", log)
    if m:
        ane_gate = m.group(1)
    peaks = [r["memory"]["peak"] for k, r in requests.items()
             if not k.startswith("@") and "memory" in r]
    contaminated = deltas["Swapouts"] > SWAPOUT_LIMIT or deltas["Pageouts"] > PAGEOUT_LIMIT
    receipt = {"arm": name, "binary": BIN, "kv_switch": kv_switch,
               "kv_dir": kv_dir, "encode_dir": enc_dir, "rc": rc,
               "wall_s": wall, "swap_used_mb_before": su, "vm_deltas": deltas,
               "requests": requests, "request_order": order,
               "ane_gate": ane_gate,
               "peak_bytes_max": max(peaks) if peaks else None,
               "churn_flagged": contaminated,
               "status": "complete" if rc == 0 and len(order) == expect else "failed"}
    (arm / "receipt.json").write_text(json.dumps(receipt, indent=1))
    seq = requests.get("@sequence", {}).get("s", -1)
    peak_gib = (max(peaks) / 2**30) if peaks else -1
    print(f"    rc={rc} seq={seq:.1f}s wall={wall:.0f}s peak={peak_gib:.2f}GiB "
          f"dSwapouts={deltas['Swapouts']} churn={contaminated}", flush=True)
    return rc == 0 and len(order) == expect


def clone(src, dst):
    """APFS copy-on-write clone (fallback plain copy)."""
    if dst.exists():
        shutil.rmtree(dst)
    rc = subprocess.run(["cp", "-Rc", str(src), str(dst)],
                        capture_output=True, text=True).returncode
    if rc != 0:
        shutil.copytree(src, dst)


def main():
    only = sys.argv[1:] or None
    if not Path(BIN).exists():
        print(f"missing binary {BIN}", flush=True)
        sys.exit(1)

    # 1. Pre-warm (unmeasured generator run): KV on, fresh dirs, one miss
    #    per prompt, populating both cache layers. Its PPMs must match the
    #    round-30 anchors — a mismatch here voids the window before any
    #    measured arm starts.
    if only is None or "W" in only:
        ok = run_arm("W", "1", "KW", "EW", PREWARM_SPEC, len(PREWARM_SPEC["requests"]))
        if not ok:
            print("PREWARM FAILED", flush=True)
            sys.exit(1)
        wrec = json.loads((OUT / "W" / "receipt.json").read_text())
        for req, rec in wrec["requests"].items():
            if req.startswith("@"):
                continue
            if rec.get("kv_hit") or rec.get("encode_cache_hit"):
                print(f"PREWARM NOT A MISS for {req} (stale cache dirs? clean {OUT})",
                      flush=True)
                sys.exit(1)
            if "kv_store_s" not in rec:
                print(f"PREWARM MISSING KV STORE for {req}", flush=True)
                sys.exit(1)
        for req, (want, label) in R30_ANCHORS.items():
            got = md5(OUT / "W" / f"{req}.ppm")
            if got != want:
                print(f"ANCHOR MISMATCH {req}: {got} != {want} ({label})", flush=True)
                sys.exit(1)
        print("    prewarm anchors MATCH (r1-long-s44, r3-comp-s42)", flush=True)
        time.sleep(SETTLE_S)

    # 2. Distribute clones: each measured arm gets its own copy of the
    #    pre-warmed dirs (A: KV + encode; B: encode only).
    for name, kv, kvd, encd in ARMS:
        if only and name not in only:
            continue
        if kvd:
            clone(OUT / "cache-kv-KW", OUT / f"cache-kv-{kvd}")
        clone(OUT / "cache-encode-EW", OUT / f"cache-encode-{encd}")
    print("    clones distributed (APFS)", flush=True)

    # 3. Measured arms, ABBA, serial, 45 s settle between arms.
    for (name, kv, kvd, encd) in ARMS:
        if only and name not in only:
            continue
        ok = run_arm(name, kv, kvd, encd, SPEC, len(SPEC["requests"]))
        if not ok:
            print(f"ARM FAILED: {name}", flush=True)
            sys.exit(1)
        time.sleep(SETTLE_S)
    print("ALL ARMS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

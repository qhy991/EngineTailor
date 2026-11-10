#!/usr/bin/env python3
"""#282 round 35: text-K/V cache KEEP coverage at the 1024x1024 tier.

Round-32 uncovered-list item #1: the round-30 KEEP (cross-request DiT
text-K/V cache, on by default) has only ever been measured at 512x512.
The cached K/V bytes depend on the prompt only, so hit == recompute is
bit-level by construction — but the 1024^2 tier's DiT execution (4096
image tokens, 4x queries consuming the same K/V) has never been
pair-validated against the cache layer, and the per-hit saving / session
peak behaviour at this tier is unmeasured.

Candidate binary: identical to round 32 — apxinf-metal
agent/qwen-image-loop-driver-4a2af87e1d8f @ 027665dc (= clean main
27335c4c, which carries the round-30 text-K/V cache, + the round-31
qwen_image_loop driver; zero engine change this round).

Form: round-32 returning-user all-HIT session moved to 1024x1024 —
one process serves a 2-request sequence back to back:

  r1 long-zh @1024x1024 seed 44   KV HIT (A) / encode hit + recompute (B)
  r2 comp-en @1024x1024 seed 42   KV HIT (A) / encode hit + recompute (B)

A arms: KV on, pre-warmed KV dir (APFS clone per arm). B arms: exact
legacy path (APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0) with pre-warmed encode
dir. The only paired variable is the KV cache layer.

Pre-warm: one unmeasured generator run W (KV on, fresh dirs KW/EW, spec
[long44, comp42] = miss+store each) populates both cache layers; the
populated dirs are then APFS-cloned per arm. W's comp PPM is checked
against the round-18 L1 1024^2 frozen anchor (sha256 prefix
5b86812c46ab… — the only retained form) before any measured arm starts;
a mismatch voids the window for investigation. long has no cross-round
anchor at 1024^2 — the B arms are the live legacy anchors and cross-arm
byte parity is the hard gate.

Arms (each = one fresh process running the whole sequence; dual Metal
locks via orchestrate.lock_run; APXINF_QWEN_IMAGE_TIMING=1;
DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib; shipped defaults otherwise: ANE on,
step-cache 0.25, 40 steps), ABBA reversed:

  A1   KV on  (kv clone KA1, encode clone EA1)
  B1   KV off (encode clone EB1)   rollback arm
  B2   KV off (encode clone EB2)   reversed rerun
  A2   KV on  (kv clone KA2, encode clone EA2)

Parity: per-request PPM byte identity across arms (8/8), md5 recorded;
max|dp| = 0 <= 0.035 expected (bit-level class; round-25b mapping of the
owner 42/42 rule).

Falsifiers (pre-registered in the #282 registration comment):
  F1 parity 8/8 else FAIL.
  F2 peak: A session peak > B + 0.15 GiB -> FAIL; B-A < 0.15 GiB -> the
     session peak is set by the denoise phase at this tier and the peak
     benefit does not manifest -> reported, not a mechanism failure.
  F3 value: KV load > 1.5 s -> STOP; long-hit paired e2e >= 1% -> value
     re-confirmed at this tier; if < 1% but phase attribution
     (text_cache 9.x -> 0.0, kv_hit=true) shows the same absolute saving
     -> "absolute saving holds, relative diluted below 1% at this tier"
     (the 1% gate was calibrated at 512^2; this rule is pre-registered).
  F4 red line: swap used > 8192 MB before an arm -> abort; rising
     step-wall drift trend (round-25b void criterion) -> void window;
     churn ledgered under the round-30 amendment (owner ruling pending).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/pick-bounded-direction-e2e6990b49da"
BIN = "/Users/haiyan-mini/Agent4Kernel/apxinf-wt/loop-driver-4a2af87e1d8f/target/release/examples/qwen_image_loop"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
OUT = Path(os.environ.get("R35_OUT", "/tmp/r35")); OUT.mkdir(parents=True, exist_ok=True)

PROMPT_LONG = Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt"
COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")

SPEC = {
    "requests": [
        {"name": "r1-long-s44", "prompt_file": str(PROMPT_LONG), "width": 1024, "height": 1024,
         "seed": 44, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r2-comp-s42", "prompt": COMP_EN, "width": 1024, "height": 1024,
         "seed": 42, "steps": 40, "step_cache_ratio": 0.25},
    ]
}
PREWARM_SPEC = {"requests": SPEC["requests"]}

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

# Round-18 L1 1024x1024 frozen anchor (apxinf line, comp-en seed 42,
# steps 40, step-cache 0.25): PPM sha256 prefix — the only retained form
# in runs/qwen-image21-round18-baseline-attribution-20261107.
R18_COMP_ANCHOR_SHA256_PREFIX = "5b86812c46ab"


def md5(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    #    per prompt, populating both cache layers. W's comp PPM must match
    #    the round-18 L1 1024^2 anchor (sha256 prefix) — a mismatch voids
    #    the window before any measured arm starts.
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
        got = sha256(OUT / "W" / "r2-comp-s42.ppm")
        if not got.startswith(R18_COMP_ANCHOR_SHA256_PREFIX):
            print(f"ANCHOR MISMATCH r2-comp-s42: sha256 {got[:16]}… does not start with "
                  f"round-18 prefix {R18_COMP_ANCHOR_SHA256_PREFIX}… — voiding window "
                  f"for investigation before any measured arm", flush=True)
            sys.exit(1)
        print(f"    prewarm anchor MATCH r2-comp-s42 vs round-18 L1 1024^2 "
              f"(sha256 {got[:16]}…, prefix rule)", flush=True)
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

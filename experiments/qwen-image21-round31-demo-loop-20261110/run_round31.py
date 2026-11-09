#!/usr/bin/env python3
"""#261 round 31: round-30 text-K/V cache benefit on the resident demo path.

Candidate binary: apxinf-metal agent/qwen-image-demo-loop-2b0d281d180d
(= round-30 candidate eef5e4ad + the qwen_image_loop example driver; zero
engine change). One process loads the model once and serves the same scripted
5-request demo sequence back to back:

  r1 long-zh @512x512 seed 44   first render: encode MISS + KV miss + store
  r2 long-zh @512x512 seed 45   reroll: KV HIT (A) / encode hit + recompute (B)
  r3 long-zh @512x512 seed 46   reroll again
  r4 comp-en @512x512 seed 42   new short prompt: MISS + store
  r5 comp-en @512x512 seed 43   reroll: HIT (A) / encode hit + recompute (B)

Arms (each = one fresh process running the whole sequence; dual Metal locks
via orchestrate.lock_run; APXINF_QWEN_IMAGE_TIMING=1;
DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib; shipped defaults otherwise: ANE on,
step-cache 0.25, 40 steps), ABBA reversed, fresh cache dirs per arm:

  A1   KV on  (kv dir KA1, encode dir EA1)
  B1   KV off (encode dir EB1)   rollback arm, APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0
  B2   KV off (encode dir EB2)   reversed rerun
  A2   KV on  (kv dir KA2, encode dir EA2)

Parity: per-request PPM byte identity across arms; r1/r4 additionally against
the round-30 fresh-form anchors (long seed44 e3dd4e2b..., comp seed42
a57d67bf..., verified on disk before the run). max|dp| = 0 <= 0.035 expected
(bit-level class; round-25b mapping of the owner 42/42 rule).

Memory: per-request MLX allocator peak from the qimage-timing memory line
(running process peak); arm peak = max over the sequence. Red line: swap used
>8192 MB before an arm -> abort (owner rule). Round-30 ambient-churn
amendment kept: every arm moves idle pages on this host (macOS 27.0.1), so
the >5000-swapout auto-rerun is replaced by flagging + step-wall drift
evidence (round-25b void criterion is a rising trend).
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

ET = "/Users/haiyan-mini/src/EngineTailor/post-keep-direction-2b0d281d180d"
BIN = "/Users/haiyan-mini/src/apxinf-metal/text-kv-cache-902acd870cf5/target/release/examples/qwen_image_loop"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
OUT = Path(os.environ.get("R31_OUT", "/tmp/r31")); OUT.mkdir(parents=True, exist_ok=True)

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
        {"name": "r3-long-s46", "prompt_file": str(PROMPT_LONG), "width": 512, "height": 512,
         "seed": 46, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r4-comp-s42", "prompt": COMP_EN, "width": 512, "height": 512,
         "seed": 42, "steps": 40, "step_cache_ratio": 0.25},
        {"name": "r5-comp-s43", "prompt": COMP_EN, "width": 512, "height": 512,
         "seed": 43, "steps": 40, "step_cache_ratio": 0.25},
    ]
}

LOCK = ["python3", "-m", "orchestrate.lock_run",
        "--lock", "/tmp/enginetailor-metal.lock",
        "--lock", os.path.expanduser("~/.cache/enginetailor/metal-measure.lock"),
        "--"]
SWAP_REDLINE_MB = 8192
SWAPOUT_LIMIT = 5_000
PAGEOUT_LIMIT = 500_000
SETTLE_S = 45

# (name, kv_switch, kv_dir, encode_dir)
ARMS = [
    ("A1", "1", "KA1", "EA1"),
    ("B1", "0", None, "EB1"),
    ("B2", "0", None, "EB2"),
    ("A2", "1", "KA2", "EA2"),
]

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


def run_arm(name, kv_switch, kv_dir, enc_dir):
    arm = OUT / name
    arm.mkdir(parents=True, exist_ok=True)
    kvd = OUT / f"cache-kv-{kv_dir}" if kv_dir else None
    encd = OUT / f"cache-encode-{enc_dir}"
    spec_path = arm / "spec.json"
    spec_path.write_text(json.dumps(SPEC, indent=1))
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
               "status": "complete" if rc == 0 and len(order) == len(SPEC["requests"]) else "failed"}
    (arm / "receipt.json").write_text(json.dumps(receipt, indent=1))
    seq = requests.get("@sequence", {}).get("s", -1)
    peak_gib = (max(peaks) / 2**30) if peaks else -1
    print(f"    rc={rc} seq={seq:.1f}s wall={wall:.0f}s peak={peak_gib:.2f}GiB "
          f"dSwapouts={deltas['Swapouts']} churn={contaminated}", flush=True)
    return rc == 0 and len(order) == len(SPEC["requests"])


def main():
    only = sys.argv[1:] or None
    if not Path(BIN).exists():
        print(f"missing binary {BIN}", flush=True)
        sys.exit(1)
    for (name, kv, kvd, encd) in ARMS:
        if only and name not in only:
            continue
        ok = run_arm(name, kv, kvd, encd)
        if not ok:
            print(f"ARM FAILED: {name}", flush=True)
            sys.exit(1)
        time.sleep(SETTLE_S)
    print("ALL ARMS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

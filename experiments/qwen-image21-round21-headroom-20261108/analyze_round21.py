#!/usr/bin/env python3
"""Round 21 analysis: segment tables from receipts in /tmp/r21 (or a given dir)."""
import json, statistics, sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/r21")

def load(name):
    return json.loads((OUT / name / "receipt.json").read_text())

def segs(r):
    L = r["log"]
    steps = L.get("steps", [])
    comp = [s["ms"] for s in steps if s["kind"] == "compute"]
    d = {
        "generated": L.get("generated_s"),
        "text_encode": L.get("text_encode", {}).get("s"),
        "text_cache": L.get("text_cache", {}).get("s"),
        "step_prepare": L.get("step_prepare", {}).get("s"),
        "denoise_loop": L.get("denoise_loop", {}).get("s"),
        "vae_decode": L.get("vae_decode", {}).get("s"),
        "embed": L.get("text_embed_s"), "load": L.get("text_load_s"),
        "compute": L.get("text_compute_s"),
        "prefetch": L.get("prefetch_enabled"),
        "n_compute": len(comp),
        "per_step_mean": statistics.mean(comp) / 1e3 if comp else None,
        "per_step_median": statistics.median(comp) / 1e3 if comp else None,
        "peak_gb": L.get("peak_bytes", 0) / 2**30,
        "raw_tokens": (L.get("text_encode", {}).get("rest") or "").replace("raw_tokens=", ""),
        "text_len": (L.get("text_cache", {}).get("rest") or "").split()[0].replace("text_len=", ""),
    }
    return d

names = sys.argv[2:] if len(sys.argv) > 2 else [
    "profile-long-512x512", "profile-comp-512x512", "profile-comp-1024x576",
    "lad-t512", "lad-t1024", "lad-t1536",
]
print(f"{'arm':24} {'gen':>7} {'encode':>7} {'tcache':>7} {'prepare':>7} {'denoise':>8} "
      f"{'vae':>6} {'pstep':>6} {'enc%':>5} {'tc%':>5} {'prep%':>5} {'den%':>5} {'pf':>2} {'peak':>5}")
for n in names:
    p = OUT / n / "receipt.json"
    if not p.exists():
        print(f"{n:24} (missing)")
        continue
    r = load(n)
    s = segs(r)
    g = s["generated"] or r["wall_s"]
    pct = lambda x: 100.0 * (x or 0) / g
    print(f"{n:24} {g:7.2f} {s['text_encode'] or 0:7.2f} {s['text_cache'] or 0:7.2f} "
          f"{s['step_prepare'] or 0:7.2f} {s['denoise_loop'] or 0:8.2f} {s['vae_decode'] or 0:6.2f} "
          f"{(s['per_step_mean'] or 0):6.2f} {pct(s['text_encode']):4.1f}% {pct(s['text_cache']):4.1f}% "
          f"{pct(s['step_prepare']):4.1f}% {pct(s['denoise_loop']):4.1f}% {str(s['prefetch']):>2} {s['peak_gb']:5.2f}")
    if n.startswith("lad") or n.startswith("profile"):
        print(f"{'':24} tokens raw={s['raw_tokens']:>5} text_len={s['text_len']:>5} "
              f"embed={s['embed']} load={s['load']} compute={s['compute']} steps_n={s['n_compute']} "
              f"swapouts+{r['swapouts_delta']} pageouts+{r['pageouts_delta']}")

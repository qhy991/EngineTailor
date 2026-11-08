#!/usr/bin/env python3
"""Summarize round-22 receipts into RESULT.md tables."""
import json
from pathlib import Path

OUT = Path("/tmp/r22")
ARMS = ["cache-long-cold-a", "cache-long-warm-a", "cache-long-cold-b",
        "cache-long-warm-b", "cache-comp-cold", "cache-comp-warm",
        "rollback-long-512x512"]
ANCHORS = {"long": "e157be6032a63cbf", "comp": "fb7234ffd4615eb7"}


def load(name):
    p = OUT / name / "receipt.json"
    return json.loads(p.read_text()) if p.exists() else None


def row(name, r):
    l = r["log"]
    cache = l.get("cache") or {}
    store = l.get("cache_store") or {}
    hit = cache.get("hit")
    te = l.get("text_encode", {}).get("s")
    gen = l.get("generated_s")
    anchor = ANCHORS.get(r["prompt"], "")
    sha = r.get("ppm_sha256", "")
    ok = "OK" if sha.startswith(anchor) else ("MISSING" if not sha else "MISMATCH!")
    peak_gib = (l.get("peak_bytes") or 0) / 2**30
    rss_gib = (r.get("max_rss_bytes_polled") or 0) / 2**30
    print(f"| {name} | {hit if hit is not None else ('off' if l.get('cache_disabled') else '?')} "
          f"| {store.get('bytes', '') or cache.get('bytes') or ''} | {cache.get('load_s', '')} "
          f"| {te} | {gen} | {r['wall_s']} | {peak_gib:.2f} | {rss_gib:.2f} "
          f"| +{r['swapouts_delta']} | +{r['pageouts_delta']} | {ok} |")


print("| 臂 | hit | cache bytes | load s | text_encode s | Generated s | wall s | peak GiB | RSS GiB | swapouts | pageouts | PPM 锚 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
recs = {}
for name in ARMS:
    r = load(name)
    recs[name] = r
    if r:
        row(name, r)
    else:
        print(f"| {name} | — | | | | | | | | | | pending |")

def gens(names):
    return [recs[n]["log"]["generated_s"] for n in names if recs.get(n) and recs[n]["log"].get("generated_s")]


def encs(names):
    return [recs[n]["log"]["text_encode"]["s"] for n in names if recs.get(n) and recs[n]["log"].get("text_encode")]


cold_names = ["cache-long-cold-a", "cache-long-cold-b"]
warm_names = ["cache-long-warm-a", "cache-long-warm-b"]
long_cold, long_warm = gens(cold_names), gens(warm_names)
if long_cold and long_warm:
    c, w = sum(long_cold) / len(long_cold), sum(long_warm) / len(long_warm)
    print(f"\nlong paired mean: cold {c:.2f} s -> warm {w:.2f} s  delta {c - w:.2f} s ({(c - w) / c * 100:.2f}%)")
    ce_list, we_list = encs(cold_names), encs(warm_names)
    if ce_list and we_list:
        ce, we = sum(ce_list) / len(ce_list), sum(we_list) / len(we_list)
        print(f"long encode mean: cold {ce:.3f} s -> warm {we:.3f} s  delta {ce - we:.3f} s ({(ce - we) / ce * 100:.1f}%)")

cc, cw = recs.get("cache-comp-cold"), recs.get("cache-comp-warm")
if cc and cw:
    c, w = cc["log"]["generated_s"], cw["log"]["generated_s"]
    print(f"comp paired: cold {c:.2f} s -> warm {w:.2f} s  delta {c - w:.2f} s ({(c - w) / c * 100:.2f}%)")
    ce, we = cc["log"]["text_encode"]["s"], cw["log"]["text_encode"]["s"]
    print(f"comp encode: cold {ce:.3f} s -> warm {we:.3f} s  delta {ce - we:.3f} s")

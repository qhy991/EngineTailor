#!/usr/bin/env python3
"""Round 21 candidate savings arithmetic.

Uses the measured ladder (encode parts at 5 token lengths, prefetch-on),
the current-tip profile arms (encode in both default-path states), the
hit-rate suite, and the measured masked-SDPA overhead to price candidates
B (full-output cache) and A (prefix KV cache) per request.
"""
import json
from pathlib import Path

OUT = Path("/tmp/r21")

def receipt(name):
    return json.loads((OUT / name / "receipt.json").read_text())

def enc(name):
    L = receipt(name)["log"]
    return {"raw": int(L["text_encode"]["rest"].split("=")[1]),
            "encode": L["text_encode"]["s"],
            "embed": L.get("text_embed_s"), "load": L.get("text_load_s"),
            "compute": L.get("text_compute_s"),
            "gen": L.get("generated_s"), "pf": L.get("prefetch_enabled")}

# measured ladder (prefetch-on): encode = embed + load_exposed + compute
lad = {n: enc(n) for n in ("lad-t512", "lad-t1024", "lad-t1536")}

def encode_model(raw_tokens, state):
    """encode(T) from measured parts: embed ~0.68 s fixed (table page-in),
    compute from ladder interpolation (fixed ~0.6 s + ~4.3 ms/token +
    small quadratic), load exposure = max(load_floor - compute, ~0.6).
    state='on' (prefetch admitted) or 'off' (gate degraded)."""
    if state == "on":
        # ladder T points
        pts = sorted((v["raw"], v) for v in lad.values())
        compute = None
        if raw_tokens <= pts[0][0]:
            # extrapolate flat-ish from shortest (0.91 s at raw=69 measured on comp)
            compute = 0.6 + (raw_tokens / pts[0][0]) * (pts[0][1]["compute"] - 0.6)
        else:
            for (a, va), (b, vb) in zip(pts, pts[1:]):
                if a <= raw_tokens <= b:
                    f = (raw_tokens - a) / (b - a)
                    compute = va["compute"] + f * (vb["compute"] - va["compute"])
            if compute is None:
                f = (raw_tokens - pts[-1][0]) / (2048 - pts[-1][0])
                compute = pts[-1][1]["compute"] + f * (9.46 - pts[-1][1]["compute"])
        embed = 0.68
        load_floor = 5.4
        load_exp = max(load_floor - compute, 0.6)  # prefetch overlap
        return embed + compute + load_exp, compute, load_exp
    else:
        compute = None
        pts = sorted((v["raw"], v) for v in lad.values())
        for (a, va), (b, vb) in zip(pts, pts[1:]):
            if a <= raw_tokens <= b:
                f = (raw_tokens - a) / (b - a)
                compute = va["compute"] + f * (vb["compute"] - va["compute"])
        if compute is None:
            compute = 9.68 if raw_tokens >= 2048 else None
        if compute is None:
            compute = 0.6 + raw_tokens * 0.0043
        return 0.61 + compute + 5.41, compute, 5.41  # serial, no overlap

# masked-SDPA overhead per suffix run (36 layers), from the clean probe
# (fill after rerun): ms/layer table keyed by suffix fraction example points
MASKED_OVERHEAD = {  # p -> (masked_split_ms_per_layer, causal_s_only_ms_per_layer)
    303: (None, None), 699: (None, None), 1490: (None, None), 1900: (None, None),
}

hit = json.loads((OUT / "hit_rate.json").read_text())["rows"]
print("=== Candidate B: exact-repeat savings ===")
for arm, state, name in [("long@512²", "off", "profile-long-512x512"),
                         ("comp@512²", "on", "profile-comp-512x512"),
                         ("comp@1024×576", "on", "profile-comp-1024x576")]:
    e = enc(name)
    hit_cost = 0.03
    save = e["encode"] - hit_cost
    print(f"{arm:12} encode {e['encode']:.2f}s (pf={e['pf']}) -> B-hit saves {save:.2f}s "
          f"= {100*save/e['gen']:.2f}% of Generated {e['gen']}s; encode −{100*(1-hit_cost/e['encode']):.0f}%")

print("\n=== Candidate A: prefix-KV savings per edit transition (CLI one-shot) ===")
LONG_RAW = 2048
for row in hit:
    if row["req"] == "v0" or row["prefix_frac"] == 1.0:
        continue
    s = LONG_RAW - int(row["best_prefix"])
    for state in ("on", "off"):
        full, full_c, full_l = encode_model(LONG_RAW, state)
        suf, suf_c, suf_l = encode_model(s, state)
        # + kv cache read ~0.13 s + masked-SDPA delta (placeholder till probe)
        save = full - suf - 0.13
        print(f"{row['req']} prefix={row['prefix_frac']*100:.1f}% suffix_raw={s:5d} "
              f"state={state:3}: full {full:5.2f} -> suffix {suf:5.2f} "
              f"save {save:5.2f}s ({100*save/full:5.1f}% of encode)")
print("\n=== ladder table ===")
for n, v in lad.items():
    print(n, v)

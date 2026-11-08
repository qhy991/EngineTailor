#!/usr/bin/env python3
"""Round 15 (#210): 3-tier fresh-process before/after analysis.

Reads receipts from runs/r15-combined-3tier/<arm>/receipt.json and prints
a per-tier comparison (before = stock path, after = BM64 + step-cache 0.25).
"""
import json
import statistics as st
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "r15-combined-3tier"

ARMS = [
    ("512x512", "512\u00b2"),
    ("1024x1024", "1024\u00b2"),
    ("1328x1328", "1328\u00b2"),
]

FIELDS = [
    ("process_seconds", "process s"),
    ("generate_seconds", "generate s"),
    ("text_cache_seconds", "text_cache s"),
    ("prompt_encode_seconds", "prompt_encode s"),
    ("vae_seconds", "vae_decode s"),
    ("to_image_seconds", "to_image s"),
    ("load_seconds", "load s"),
    ("import_seconds", "import s"),
]


def load(arm: str):
    p = RUNS / arm / "receipt.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def per_step_median(receipt):
    """Median over COMPUTE steps only: drop step 0 (JIT/first-step) and
    step-cache reused steps (they skip the transformer forward)."""
    rows = receipt.get("per_step") or []
    reused = set((receipt.get("step_cache") or {}).get("reused_steps") or [])
    vals = [
        r.get("eval_ms")
        for r in rows
        if r.get("eval_ms") is not None and r.get("t") != 0 and r.get("t") not in reused
    ]
    return st.median(vals) if vals else None, len(vals)


def fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v)


print(f"{'tier':<8}{'metric':<18}{'before':>12}{'after':>12}{'delta':>12}{'delta%':>10}")
print("-" * 70)
summary = {}
for arm, label in ARMS:
    b, a = load(f"before-{arm}"), load(f"after-{arm}")
    summary[arm] = (b, a)
    if not b or not a:
        print(f"{label:<8}  MISSING (before={bool(b)} after={bool(a)})")
        continue
    for key, name in FIELDS:
        bv, av = b.get(key), a.get(key)
        if bv is None or av is None:
            continue
        d = av - bv
        dp = (d / bv * 100) if bv else float("nan")
        print(f"{label:<8}{name:<18}{fmt(bv):>12}{fmt(av):>12}{fmt(d):>12}{dp:>9.2f}%")
    mb, nb = per_step_median(b)
    ma, na = per_step_median(a)
    if mb and ma:
        d = ma - mb
        dp = d / mb * 100
        print(f"{label:<8}{'per-step median ms':<18}{fmt(mb):>12}{fmt(ma):>12}{fmt(d):>12}{dp:>9.2f}%")
    # resource + hygiene block
    print(f"{label:<8}{'mlx_peak GB':<18}{fmt(b['mlx_peak_bytes']/2**30):>12}{fmt(a['mlx_peak_bytes']/2**30):>12}")
    print(f"{label:<8}{'swap_before MB':<18}{fmt(b['swap_mb_before']):>12}{fmt(a['swap_mb_before']):>12}")
    print(f"{label:<8}{'swap_after MB':<18}{fmt(b['swap_mb_after']):>12}{fmt(a['swap_mb_after']):>12}")
    print(f"{label:<8}{'rgb_sha (short)':<18}{b['rgb_sha256'][:10]:>12}{a['rgb_sha256'][:10]:>12}")
    qb, qa = b.get("qmm_bm64") or {}, a.get("qmm_bm64") or {}
    print(f"{label:<8}{'qmm installed':<18}{str(qb.get('installed')):>12}{str(qa.get('installed')):>12}")
    print(f"{label:<8}{'qmm tiles':<18}{str(qb.get('tiles')):>12}{str(qa.get('tiles')):>12}")
    sb, sa = b.get("step_cache") or {}, a.get("step_cache") or {}
    print(f"{label:<8}{'sc skip/hit':<18}{(str(sb.get('selected_steps'))+'/'+str(sb.get('reuse_hits'))):>12}{(str(sa.get('selected_steps'))+'/'+str(sa.get('reuse_hits'))):>12}")
    print("-" * 70)

# JSON dump for archival
out = {}
for arm, (b, a) in summary.items():
    out[arm] = {"before": b, "after": a}
(RUNS / "analysis_round15.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {RUNS / 'analysis_round15.json'}")

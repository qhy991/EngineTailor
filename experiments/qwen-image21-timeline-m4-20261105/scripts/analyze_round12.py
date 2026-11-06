#!/usr/bin/env python3
"""Aggregate #200 round-12 receipts into the token-axis and phase tables.

Reads every ``receipt.json`` under ``runs/round12/`` and prints:

* token axis: text_len / encoder_tokens vs mean per-step (eval + host) time,
  text_cache seconds, and generate seconds;
* diagnostic phase split: attention / MLP / other ms per computed step;
* lever: token-cap before/after on the long-zh and A007 cases.

Pure analysis, no device work.  Usage::

    /tmp/qwenane313/bin/python analyze_round12.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE / "runs" / "round12"


def load(path: Path) -> dict | None:
    p = path / "receipt.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def mean_computed_step(d: dict) -> tuple[float, int, list[dict]]:
    """Mean (host + eval) ms over steps that actually ran the transformer."""
    rows = d.get("per_step", []) or []
    sc = d.get("step_cache") or {}
    reused = set(sc.get("reused_steps") or [])
    keep = []
    for r in rows:
        t = int(r.get("t", -1))
        if t < 0 or t in reused:
            continue
        host = float(r.get("host_ms") or 0.0)
        ev = float(r.get("eval_ms") or 0.0)
        keep.append({"t": t, "host_ms": host, "eval_ms": ev,
                     "total_ms": host + ev})
    if not keep:
        return 0.0, 0, []
    return sum(x["total_ms"] for x in keep) / len(keep), len(keep), keep


def main() -> int:
    arms = {}
    for d in sorted(ROOT.glob("*")):
        if not d.is_dir():
            continue
        r = load(d)
        if r is None:
            continue
        arms[d.name] = r

    print("=" * 78)
    print("TOKEN AXIS (trace-OFF, step-cache off, 1024x1024)")
    print("=" * 78)
    print(f"{'arm':28s} {'text_len':>8s} {'enc_tok':>8s} "
          f"{'mean_step_ms':>12s} {'n':>3s} {'text_cache_s':>12s} "
          f"{'generate_s':>10s} {'peak_GB':>8s} {'swap_d':>7s}")
    for name, d in arms.items():
        if not name.startswith("mech-"):
            continue
        mean, n, _ = mean_computed_step(d)
        tt = d.get("text_tokens") or {}
        print(f"{name:28s} {str(d.get('text_len')):>8s} "
              f"{str(tt.get('encoder_tokens')):>8s} {mean:12.1f} {n:3d} "
              f"{float(d.get('text_cache_seconds') or 0):12.2f} "
              f"{float(d.get('generate_seconds') or 0):10.2f} "
              f"{int(d.get('mlx_peak_bytes') or 0)/1e9:8.2f} "
              f"{float(d.get('swap_mb_after') or 0)-float(d.get('swap_mb_before') or 0):7.1f}")

    print()
    print("=" * 78)
    print("FORCED-EVAL PHASE SPLIT (diag arms, per computed denoise step)")
    print("=" * 78)
    for name, d in sorted(arms.items()):
        if not name.startswith("diag-"):
            continue
        cs = d.get("candidate_stats") or {}
        per = cs.get("per_step") or []
        if not per:
            print(f"{name}: no per-step phase data")
            continue
        # Drop step 0 (JIT / first-step trace).
        steady = [x for x in per if int(x.get("step", -1)) > 0] or per
        attn = sum(x.get("attn_ms", 0.0) for x in steady) / len(steady)
        mlp = sum(x.get("mlp_ms", 0.0) for x in steady) / len(steady)
        other = sum(x.get("other_ms", 0.0) for x in steady) / len(steady)
        total = attn + mlp + other
        tok = steady[0].get("text_kv_tokens")
        img = steady[0].get("image_tokens")
        print(f"{name}: text_kv={tok} image_tok={img} "
              f"attn={attn:.1f}ms ({attn/total*100:.1f}%) "
              f"mlp={mlp:.1f}ms ({mlp/total*100:.1f}%) "
              f"other={other:.1f}ms ({other/total*100:.1f}%) "
              f"total={total:.1f}ms  [n={len(steady)}]")

    print()
    print("=" * 78)
    print("TOKEN-CAP LEVER")
    print("=" * 78)
    for name, d in sorted(arms.items()):
        if "cap" not in name:
            continue
        tt = d.get("text_tokens") or {}
        mean, n, _ = mean_computed_step(d)
        cs = d.get("candidate_stats") or {}
        print(f"{name}: text_len={d.get('text_len')} enc_tok={tt.get('encoder_tokens')} "
              f"cap={cs.get('candidate_max_length')} orig={cs.get('original_max_length')} "
              f"mean_step_ms={mean:.1f} n={n} text_cache_s={d.get('text_cache_seconds')} "
              f"generate_s={d.get('generate_seconds')} rgb={str(d.get('rgb_sha256'))[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

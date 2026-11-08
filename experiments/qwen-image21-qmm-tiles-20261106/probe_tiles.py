#!/usr/bin/env python3
"""Op-level A/A + tile sweep for #188 round 6 (qmm tile micro-tune).

Run this under both Metal locks (one foreground measurement)::

    python3 -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /tmp/qwenane313/bin/python probe_tiles.py --out probe.json

Protocol (DISPATCH-TEMPLATE -- one measurement, paired/control):

* **Shapes**: the six real image-token projections of the target transformer,
  M in {1024, 2304} (512x512 and 1024x576 latent tokens) x the three distinct
  (K, N) families: attn q/k/v/out (4096->4096), mlp gate/up (4096->12288),
  mlp down (12288->4096).  Weights are freshly affine-quantized (group 64,
  bits 4), scales/biases cast to bf16 exactly as the mflux compute-precision
  path does; input is bf16.
* **A/A control**: the custom kernel with the *stock* tiles (BM,BK,BN) =
  (32,32,32) must be bit-exact against ``mx.quantized_matmul`` (same dtype,
  same output bytes).  This proves the wrapper, inlining and dispatch are
  faithful before any tile is credited.
* **Sweep**: for every tile in the legal space (BK in {32,64} from the
  qmm_t_impl static asserts; BN <= 32 from QuantizedBlockLoader; BM in
  {32,64,128} that divides M), measure the retiled kernel with stock calls
  bracketing it to cancel thermal drift, and re-check bit-exactness.
* **Falsifier F1**: a tile is only a candidate if it is bit-exact on every
  shape *and* faster than the drift-corrected stock on every shape.  Otherwise
  the direction STOPs at op level and no end-to-end time is spent.

Timing note: ``mx.eval`` waits for the kernel, so each sample is a full
kernel execution plus dispatch overhead.  Stock and candidate are measured in
the same process back-to-back; stock-before/stock-after bracket each candidate
median to absorb clock drift.  Trace is not involved; this is a locked,
foreground, trace-OFF probe.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402

# Probe and e2e must drive the same implementation; the round-7 runtime
# backend lives in the repository package, not beside the recorder.
from enginetailor.backends import mlx_affine_qmm as qmm  # noqa: E402

SHAPES = (
    # label, M, K, N  (M = image latent tokens at 512x512 / 1024x576)
    ("attn.qkv_out", 1024, 4096, 4096),
    ("mlp.gate_up", 1024, 4096, 12288),
    ("mlp.down", 1024, 12288, 4096),
    ("attn.qkv_out", 2304, 4096, 4096),
    ("mlp.gate_up", 2304, 4096, 12288),
    ("mlp.down", 2304, 12288, 4096),
)
TILES = tuple((bm, bk, bn)
              for bm in (32, 64, 128)
              for bk in (32, 64)
              for bn in (16, 32)
              if (bm + bn) * (bk + 8) * 2 <= 30 * 1024)


def _ms(fn, iters: int) -> tuple[float, list[float]]:
    """Median wall ms of ``mx.eval(fn())`` over ``iters`` samples."""
    rows = []
    for _ in range(iters):
        started = time.perf_counter()
        mx.eval(fn())
        rows.append((time.perf_counter() - started) * 1e3)
    ordered = sorted(rows)
    return ordered[len(ordered) // 2], rows


def _first_call(fn):
    """One call split into build wall and eval wall (eval may JIT-compile)."""
    started = time.perf_counter()
    out = fn()
    build_ms = (time.perf_counter() - started) * 1e3
    started = time.perf_counter()
    mx.eval(out)
    eval_ms = (time.perf_counter() - started) * 1e3
    return build_ms, eval_ms, out


def _valid_tiles(m: int, k: int, n: int) -> list[tuple[int, int, int]]:
    return [t for t in TILES if m % t[0] == 0 and k % t[1] == 0 and n % t[2] == 0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "probe.json")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--bracket-iters", type=int, default=3)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    dtype = mx.bfloat16
    rows: list[dict] = []
    batched_rows: list[dict] = []
    all_exact = True
    for label, m, k, n in SHAPES:
        print(f"\n=== {label} M={m} K={k} N={n}", flush=True)
        dense = mx.random.normal((n, k)).astype(dtype)
        w, scales, biases = mx.quantize(dense, group_size=64, bits=4)
        scales = scales.astype(dtype)
        biases = biases.astype(dtype)
        x = mx.random.normal((m, k)).astype(dtype)
        mx.eval(w, scales, biases, x)

        def stock():
            return mx.quantized_matmul(x, w, scales=scales, biases=biases,
                                       transpose=True, group_size=64,
                                       bits=4, mode="affine")

        _ms(stock, 2)
        stock_before, _ = _ms(stock, args.bracket_iters)
        _, _, reference = _first_call(stock)

        valid = _valid_tiles(m, k, n)
        # Stock-equivalent custom tile first: the A/A control.
        valid.sort(key=lambda t: (t != (32, 32, 32), t))
        control_ms = None
        for tiles in valid:
            fn = (lambda tiles=tiles: qmm.retiled_matmul(x, w, scales, biases, tiles))
            build_ms, first_eval_ms, out = _first_call(fn)
            exact = bool(mx.array_equal(out, reference).item())
            maxdiff = float(mx.max(mx.abs(out.astype(mx.float32)
                                           - reference.astype(mx.float32))).item())
            all_exact = all_exact and exact
            steady, _ = _ms(fn, args.iters)
            stock_after, _ = _ms(stock, args.bracket_iters)
            stock_ref = (stock_before + stock_after) / 2.0
            if tiles == (32, 32, 32):
                control_ms = steady
            vs_stock = (steady - stock_ref) / stock_ref * 100.0
            vs_control = None if control_ms is None else (steady - control_ms) / control_ms * 100.0
            row = {
                "shape": label, "M": m, "K": k, "N": n,
                "tiles": {"BM": tiles[0], "BK": tiles[1], "BN": tiles[2]},
                "exact": exact, "max_abs_diff": maxdiff,
                "stock_before_ms": round(stock_before, 4),
                "stock_after_ms": round(stock_after, 4),
                "stock_ref_ms": round(stock_ref, 4),
                "first_build_ms": round(build_ms, 4),
                "first_eval_ms": round(first_eval_ms, 4),
                "steady_ms": round(steady, 4),
                "control_ms": None if control_ms is None else round(control_ms, 4),
                "vs_stock_pct": round(vs_stock, 4),
                "vs_control_pct": None if vs_control is None else round(vs_control, 4),
                "threadgroup_bytes": (tiles[0] + tiles[2]) * (tiles[1] + 8) * 2,
            }
            rows.append(row)
            print(f"  BM={tiles[0]:3} BK={tiles[1]:2} BN={tiles[2]:2}  "
                  f"steady={steady:8.3f} ms  vs_stock={vs_stock:+6.2f}%  "
                  f"vs_ctrl={'  n/a' if vs_control is None else f'{vs_control:+6.2f}%'}  "
                  f"exact={exact}  first_eval={first_eval_ms:7.2f} ms", flush=True)
            stock_before = stock_after  # carry the bracket forward

        # Batched A/A: the real model feeds (1, tokens, hidden).  The
        # candidate must match mx.quantized_matmul with that shape too,
        # because end-to-end eligibility goes through the same path.
        batched = x.reshape(1, m, k)
        ref_b = mx.quantized_matmul(batched, w, scales=scales, biases=biases,
                                    transpose=True, group_size=64,
                                    bits=4, mode="affine")
        mx.eval(ref_b)
        for tiles in ((32, 32, 32), (64, 32, 32)):
            out_b = qmm.retiled_matmul(batched, w, scales, biases, tiles)
            mx.eval(out_b)
            batched_rows.append({
                "shape": label, "M": m, "K": k, "N": n,
                "x_shape": [1, m, k],
                "tiles": {"BM": tiles[0], "BK": tiles[1], "BN": tiles[2]},
                "exact": bool(mx.array_equal(out_b, ref_b).item()),
                "max_abs_diff": float(mx.max(mx.abs(out_b.astype(mx.float32)
                                                     - ref_b.astype(mx.float32))).item()),
            })
            print(f"  [batched (1,{m},{k})] BM={tiles[0]:3} BK={tiles[1]:2} "
                  f"BN={tiles[2]:2}  exact={batched_rows[-1]['exact']}", flush=True)

    # ---- rank: must be exact everywhere and faster everywhere --------------
    by_tile: dict[tuple[int, int, int], list[dict]] = {}
    for row in rows:
        by_tile.setdefault((row["tiles"]["BM"], row["tiles"]["BK"], row["tiles"]["BN"]),
                           []).append(row)
    ranking = []
    for tiles, tile_rows in by_tile.items():
        complete = len(tile_rows) == len(SHAPES)
        exact = complete and all(r["exact"] for r in tile_rows)
        faster = complete and all(r["vs_stock_pct"] < 0 for r in tile_rows)
        # time-weighted mean delta (weight each shape by its stock ms)
        total_stock = sum(r["stock_ref_ms"] for r in tile_rows)
        weighted = (sum(r["steady_ms"] - r["stock_ref_ms"] for r in tile_rows)
                    / total_stock * 100.0) if total_stock else None
        ranking.append({
            "tiles": {"BM": tiles[0], "BK": tiles[1], "BN": tiles[2]},
            "mode": f"qmm-bm{tiles[0]}-bk{tiles[1]}-bn{tiles[2]}",
            "shapes": len(tile_rows), "complete": complete,
            "exact_all": exact, "faster_all": faster,
            "time_weighted_delta_pct": None if weighted is None else round(weighted, 4),
            "worst_shape_pct": round(max(r["vs_stock_pct"] for r in tile_rows), 4),
        })
    ranking.sort(key=lambda r: (not r["faster_all"], not r["exact_all"],
                                r["time_weighted_delta_pct"] if r["time_weighted_delta_pct"] is not None else 9e9))
    winner = ranking[0] if ranking else None
    control_pass = bool(next((r["exact"] for r in rows
                              if r["tiles"] == {"BM": 32, "BK": 32, "BN": 32}), False))
    batched_exact = bool(batched_rows) and all(r["exact"] for r in batched_rows)
    falsifier_f1 = not (all_exact and batched_exact and winner is not None
                        and winner["faster_all"] and winner["exact_all"])

    document = {
        "schema_version": 1,
        "kind": "qwen-image21.qmm-tile-probe",
        "mlx": mx.__version__,
        "shapes": [{"label": s[0], "M": s[1], "K": s[2], "N": s[3]} for s in SHAPES],
        "tile_space": [list(t) for t in TILES],
        "iters": args.iters, "bracket_iters": args.bracket_iters,
        "control_aa_bit_exact": control_pass,
        "batched_aa_bit_exact": batched_exact,
        "all_bit_exact": all_exact,
        "winner": winner,
        "ranking": ranking,
        "rows": rows,
        "batched_rows": batched_rows,
        "falsifier_f1_triggered": falsifier_f1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n")

    print("\n=== ranking (time-weighted, drift-corrected vs stock) ===", flush=True)
    for r in ranking:
        mark = " <-- F1-safe winner" if r is winner else ""
        print(f"  {r['mode']:22} {r['time_weighted_delta_pct']:+7.3f}%  "
              f"worst={r['worst_shape_pct']:+6.2f}%  exact={r['exact_all']}  "
              f"faster_all={r['faster_all']}{mark}", flush=True)
    print(f"\ncontrol (BM32/BK32/BN32) bit-exact: {control_pass}")
    print(f"batched (1,M,K) bit-exact: {batched_exact}")
    print(f"all tiles bit-exact: {all_exact}")
    print(f"F1 triggered: {falsifier_f1}")
    print(f"wrote {args.out}", flush=True)
    return 1 if falsifier_f1 else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Op-level A/A + timing probe for #214 round 16 (qmm BM64 ragged-M).

Run this under both Metal locks (one foreground measurement)::

    python3 -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /tmp/qwenane313/bin/python probe_ragged.py --out probe_ragged.json

Protocol (mirrors round 6's probe_tiles.py; probe and e2e drive the same
``enginetailor.backends.mlx_affine_qmm`` dispatch):

* **Shapes**: the three real image-token projection families at 1328^2
  (M = 27,556 = 166^2, M % 64 = 36) -- attn q/k/v/out (4096->4096),
  mlp gate/up (4096->12288), mlp down (12288->4096) -- plus a remainder
  scan (tails 4 and 60) and a divisible control (M = 27,648 = 64*432).
* **A/A (falsifier F1)**: with the backend installed (BM64 default tiles,
  ragged on), the patched ``mx.quantized_matmul`` must be bit-exact against
  the stock op captured before install, for both (M, K) and (1, M, K) x.
* **Rollback arm**: with ``ragged=False`` the same calls must hit the
  ``M_not_divisible_by_BM`` fallback reason and return stock results.
* **Timing**: ragged vs stock medians, stock bracketing each candidate to
  absorb clock drift (informational; the e2e paired AB/BA is the authority).

Exit code 0 iff every A/A row is bit-exact.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402

from enginetailor.backends import mlx_affine_qmm as qmm  # noqa: E402

SHAPES = (
    # label, M, K, N
    ("attn.qkv_out", 27556, 4096, 4096),    # 1328^2 image tokens, tail 36
    ("mlp.gate_up", 27556, 4096, 12288),
    ("mlp.down", 27556, 12288, 4096),
    ("attn.tail4", 1028, 4096, 4096),
    ("attn.tail60", 2108, 4096, 4096),
    ("attn.divisible", 27648, 4096, 4096),  # control: M % 64 == 0
)


def _ms(fn, iters: int) -> float:
    rows = []
    for _ in range(iters):
        started = time.perf_counter()
        mx.eval(fn())
        rows.append((time.perf_counter() - started) * 1e3)
    ordered = sorted(rows)
    return ordered[len(ordered) // 2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "probe_ragged.json")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--bracket-iters", type=int, default=2)
    parser.add_argument("--min-tail", type=int, default=0,
                        help="min_tail for the ragged-on arm (0 = no threshold; "
                             "the e2e default is 32)")
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    dtype = mx.bfloat16
    rows: list[dict] = []
    all_exact = True

    # The true stock op, captured before any install.  After install,
    # ``mx.quantized_matmul`` is the patched dispatch, so references and
    # drift brackets must go through ``stock_op`` directly.
    stock_op = mx.quantized_matmul

    def call_stock(xin):
        return stock_op(xin, w, scales=scales, biases=biases, transpose=True,
                        group_size=64, bits=4, mode="affine")

    for label, m, k, n in SHAPES:
        print(f"\n=== {label} M={m} K={k} N={n} (M % 64 = {m % 64})", flush=True)
        dense = mx.random.normal((n, k)).astype(dtype)
        w, scales, biases = mx.quantize(dense, group_size=64, bits=4)
        scales = scales.astype(dtype)
        biases = biases.astype(dtype)
        x = mx.random.normal((m, k)).astype(dtype)
        mx.eval(w, scales, biases, x)

        def stock():
            return call_stock(x)

        def stock_batched():
            return call_stock(x.reshape(1, m, k))

        # Stock references and bracket timing BEFORE any install.
        _ms(stock, 2)
        stock_before = _ms(stock, args.bracket_iters)
        reference = stock()
        ref_b = stock_batched()
        mx.eval(reference, ref_b)

        # ---- arm 1: ragged on (min_tail per --min-tail) -------------------
        counts_before = dict(qmm.stats())
        qmm.install(qmm.DEFAULT_TILES, ragged=True, min_tail=args.min_tail)
        out = mx.quantized_matmul(x, w, scales=scales, biases=biases,
                                  transpose=True, group_size=64,
                                  bits=4, mode="affine")
        out_b = mx.quantized_matmul(x.reshape(1, m, k), w, scales=scales,
                                    biases=biases, transpose=True,
                                    group_size=64, bits=4, mode="affine")
        mx.eval(out, out_b)
        exact = bool(mx.array_equal(out, reference).item())
        exact_b = bool(mx.array_equal(out_b, ref_b).item())
        maxdiff = float(mx.max(mx.abs(out.astype(mx.float32)
                                      - reference.astype(mx.float32))).item())
        steady = _ms(lambda: mx.quantized_matmul(
            x, w, scales=scales, biases=biases, transpose=True,
            group_size=64, bits=4, mode="affine"), args.iters)
        stock_after = _ms(stock, args.bracket_iters)
        stock_ref = (stock_before + stock_after) / 2.0
        stats_on = qmm.stats()

        # ---- arm 2: ragged off -> stock fallback --------------------------
        qmm.uninstall()
        qmm.install(qmm.DEFAULT_TILES, ragged=False)
        out_off = mx.quantized_matmul(x, w, scales=scales, biases=biases,
                                      transpose=True, group_size=64,
                                      bits=4, mode="affine")
        mx.eval(out_off)
        exact_off = bool(mx.array_equal(out_off, reference).item())
        stats_off = qmm.stats()
        qmm.uninstall()

        all_exact = all_exact and exact and exact_b and exact_off
        rows.append({
            "shape": label, "M": m, "K": k, "N": n, "m_mod_64": m % 64,
            "ragged_on": {
                "exact": exact, "batched_exact": exact_b,
                "max_abs_diff": maxdiff,
                "steady_ms": round(steady, 4),
                "vs_stock_pct": round((steady - stock_ref) / stock_ref * 100.0, 4),
                "tiled_calls": stats_on["tiled_calls"] - counts_before["tiled_calls"],
                "ragged_calls": (stats_on["ragged_calls"]
                                 - counts_before["ragged_calls"]),
                "ragged_m_values": stats_on["ragged_m_values"],
            },
            "ragged_off": {
                "exact": exact_off,
                "tiled_calls": (stats_off["tiled_calls"]
                                - counts_before["tiled_calls"]),
                "fallback_reasons": stats_off["fallback_reasons"],
            },
            "stock_ref_ms": round(stock_ref, 4),
            "stock_before_ms": round(stock_before, 4),
            "stock_after_ms": round(stock_after, 4),
        })
        print(f"  ragged ON : exact={exact} batched_exact={exact_b} "
              f"steady={steady:9.3f} ms "
              f"vs_stock={rows[-1]['ragged_on']['vs_stock_pct']:+6.2f}% "
              f"ragged_calls={rows[-1]['ragged_on']['ragged_calls']}", flush=True)
        print(f"  ragged OFF: exact={exact_off} "
              f"fallback={stats_off['fallback_reasons']}", flush=True)

    result = {
        "probe": "qmm-bm64-ragged-m",
        "issue": "https://github.com/qhy991/EngineTailor/issues/214",
        "tiles": list(qmm.DEFAULT_TILES),
        "min_tail": args.min_tail,
        "mlx": mx.__version__,
        "all_bit_exact": all_exact,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out}")
    print(f"ALL_BIT_EXACT={all_exact}")
    return 0 if all_exact else 1


if __name__ == "__main__":
    sys.exit(main())

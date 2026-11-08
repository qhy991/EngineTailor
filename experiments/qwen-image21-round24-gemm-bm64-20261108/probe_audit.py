#!/usr/bin/env python3
"""Round-24 qmm attainment audit (#237, current tip real shapes, M4).

Three-path micro-benchmark at the shapes the current apxinf-metal tip
(origin/main ccaf1a23) actually runs in the DiT:

* image-token tiers: M = 1024 (512^2), 2304 (1024x576), 4096 (1024^2),
  6889 (1328^2, stock-qmm tier: not fused, M % 64 = 41)
* text-prefix tier (once per request, stock-qmm path): M = 2034
* families: attn q/k/v/out (K=4096, N=4096), mlp gate_up interleaved
  (K=4096, N=24576), mlp down (K=12288, N=4096); affine Q4, group 64.

Arms per shape:
  qmm4        mx.quantized_matmul affine 4-bit (stock / MPP-fallback tier path)
  qmm4_bm64   round-7 retile BM=64 (python-lane default-on; secondary)
  qmm8        mx.quantized_matmul affine 8-bit (dequant-share discriminator)
  dequant4    mx.dequantize 4-bit -> bf16 (materialization cost)
  dequant8    mx.dequantize 8-bit -> bf16
  mmpre       x @ w_bf16.T, weight pre-materialized, 4 cycled copies (DRAM-real)
  dqmm        one graph: x @ dequantize(w4).T (step-realistic pipeline)
  mpp         MppBf16GemmNt port (matmul2d), bit-checked vs qmm4/mmpre
Floors (attainable peak per family): mmpre and qmm4 at floor-M rows
(16384 for attn, 8192 for gate_up/down; memory-bounded choices).

Outputs JSON; analysis (TFLOPS, attainment vs floor, dequant share,
per-step bottom-up floor vs measured e2e) happens in analyze_audit.py.

Run under both Metal locks (one foreground measurement):

    /tmp/qwenane313/bin/python -m orchestrate.lock_run \
      --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /tmp/qwenane313/bin/python probe_audit.py --out probe.json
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

from enginetailor.backends import mlx_affine_qmm as qmm  # noqa: E402

COPIES = 4  # cycled weights so L2 cannot hold the working set
ITERS = 5
FLOP = lambda m, k, n: 2.0 * m * k * n  # noqa: E731

TIERS = (1024, 2304, 4096, 6889, 2034)
FAMILIES = (
    ("attn.qkv_out", 4096, 4096),
    ("mlp.gate_up", 4096, 24576),
    ("mlp.down", 12288, 4096),
)
FLOOR_M = {"attn.qkv_out": 16384, "mlp.gate_up": 8192, "mlp.down": 8192}

MPP_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

# Same body as crates/apxinf-mlx/native/mpp_bf16_gemm_nt.metal (a [1,M,K]
# row-contiguous bf16, w [N,K] row-contiguous bf16, out [1,M,N] bf16).
MPP_SOURCE = r"""
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 64;
  const int M = int(a_shape[1]);
  const int m_base = int(threadgroup_position_in_grid.y) * BM;
  const int n_base = int(threadgroup_position_in_grid.x) * BN;
  const uint tid = thread_position_in_threadgroup.x;
  alignas(16) threadgroup float ctile[BM * BN];

  metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
      ta((device bfloat*)a, metal::dextents<int32_t, 2>(K, M));
  metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
      tw((device bfloat*)w, metal::dextents<int32_t, 2>(K, N));
  auto ma = ta.slice(0, m_base);
  auto mb = tw.slice(0, n_base);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM, BN, BK, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto accum = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ma)>,
      metal::remove_addrspace_t<decltype(mb)>, float>();
  #pragma unroll
  for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
    accum[i] = 0.0f;
  }

  for (int kk = 0; kk < K; kk += BK) {
    auto left = ta.slice(kk, m_base);
    auto right = tw.slice(kk, n_base);
    op.run(left, right, accum);
  }
  metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
      tcf(ctile, metal::dextents<int32_t, 2>(BN, BM));
  accum.store(tcf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < BM * BN; i += 128) {
    out[(m_base + i / BN) * N + n_base + i % BN] = bfloat(ctile[i]);
  }
"""


def make_mpp():
    return mx.fast.metal_kernel(
        name="r24_mpp_bf16_gemm_nt",
        input_names=["a", "w"],
        output_names=["out"],
        source=MPP_SOURCE,
        header=MPP_HEADER,
    )


def mpp_call(kernel, x2d, w, m, k, n):
    a = x2d.reshape(1, m, k)
    return kernel(
        inputs=[a, w],
        template=[("K", k), ("N", n)],
        grid=(128 * (n // 64), m // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _ms(fn, iters=ITERS):
    rows = []
    for _ in range(iters):
        started = time.perf_counter()
        mx.eval(fn())
        rows.append((time.perf_counter() - started) * 1e3)
    return statistics.median(rows), rows


def _bytes(a) -> bytes:
    return a.tobytes() if hasattr(a, "tobytes") else bytes(a)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "probe.json")
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--skip-mpp", action="store_true")
    args = parser.parse_args()
    iters = args.iters

    mx.set_default_device(mx.gpu)
    dtype = mx.bfloat16
    rows: list[dict] = []
    mpp = None
    mpp_ok = False
    if not args.skip_mpp:
        try:
            mpp = make_mpp()
            mpp_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"mpp kernel construction failed: {e}", flush=True)

    for label, k, n in FAMILIES:
        for m in TIERS + (("floor", FLOOR_M[label]),):
            is_floor = isinstance(m, tuple)
            mval = m[1] if is_floor else m
            tag = f"{label}/M={mval}" + ("/floor" if is_floor else "")
            print(f"\n=== {tag} K={k} N={n}", flush=True)

            packs4, packs8 = [], []
            for c in range(COPIES):
                dense_c = mx.random.normal((n, k)).astype(dtype)
                w4, s4, b4 = mx.quantize(dense_c, group_size=64, bits=4)
                w8, s8, b8 = mx.quantize(dense_c, group_size=64, bits=8)
                packs4.append((w4, s4.astype(dtype), b4.astype(dtype)))
                packs8.append((w8, s8.astype(dtype), b8.astype(dtype)))
                mx.eval(packs4[-1], packs8[-1])
            x = mx.random.normal((mval, k)).astype(dtype)
            mx.eval(x)

            wbf = [mx.dequantize(p[0], p[1], p[2], group_size=64, bits=4)
                   for p in packs4]
            mx.eval(*wbf)

            # --- per-arm callables (index cycles the weight copies) ----------
            idx = {"i": 0}

            def nxt():
                idx["i"] = (idx["i"] + 1) % COPIES
                return idx["i"]

            def arm_qmm4():
                i = nxt()
                return mx.quantized_matmul(x, packs4[i][0], scales=packs4[i][1],
                                           biases=packs4[i][2], transpose=True,
                                           group_size=64, bits=4, mode="affine")

            def arm_qmm4_bm64():
                i = nxt()
                return qmm.retiled_matmul(x, packs4[i][0], packs4[i][1],
                                          packs4[i][2], (64, 32, 32))

            def arm_qmm8():
                i = nxt()
                return mx.quantized_matmul(x, packs8[i][0], scales=packs8[i][1],
                                           biases=packs8[i][2], transpose=True,
                                           group_size=64, bits=8, mode="affine")

            def arm_dequant4():
                i = nxt()
                return mx.dequantize(packs4[i][0], packs4[i][1], packs4[i][2],
                                     group_size=64, bits=4)

            def arm_dequant8():
                i = nxt()
                return mx.dequantize(packs8[i][0], packs8[i][1], packs8[i][2],
                                     group_size=64, bits=8)

            def arm_mmpre():
                i = nxt()
                return x @ wbf[i].T

            def arm_dqmm():
                i = nxt()
                w = mx.dequantize(packs4[i][0], packs4[i][1], packs4[i][2],
                                  group_size=64, bits=4)
                return x @ w.T

            arms = {
                "qmm4": arm_qmm4,
                "qmm4_bm64": arm_qmm4_bm64,
                "qmm8": arm_qmm8,
                "dequant4": arm_dequant4,
                "dequant8": arm_dequant8,
                "mmpre": arm_mmpre,
                "dqmm": arm_dqmm,
            }
            if mpp_ok and mval % 64 == 0:
                def arm_mpp():
                    i = nxt()
                    return mpp_call(mpp, x, wbf[i], mval, k, n)
                arms["mpp"] = arm_mpp

            # --- warm-up + one-shot correctness ------------------------------
            for name, fn in arms.items():
                mx.eval(fn())
            # All comparisons must use the SAME weight copy (idx 0): the
            # cycling index is for timing realism, not correctness.
            ref_qmm = mx.quantized_matmul(x, packs4[0][0], scales=packs4[0][1],
                                          biases=packs4[0][2], transpose=True,
                                          group_size=64, bits=4, mode="affine")
            mx.eval(ref_qmm)
            checks = {}
            if "mpp" in arms:
                out = mpp_call(mpp, x, wbf[0], mval, k, n)
                mx.eval(out)
                checks["mpp_vs_qmm4_bitexact"] = bool(
                    mx.array_equal(out, ref_qmm.reshape(1, mval, n)).item())
                ref_mm = x @ wbf[0].T
                mx.eval(ref_mm)
                checks["mpp_vs_mmpre_bitexact"] = bool(
                    mx.array_equal(out, ref_mm.reshape(1, mval, n)).item())
                checks["mmpre_vs_qmm4_bitexact"] = bool(
                    mx.array_equal(ref_mm, ref_qmm).item())
            wdq = mx.dequantize(packs4[0][0], packs4[0][1], packs4[0][2],
                                group_size=64, bits=4)
            out_dq = x @ wdq.T
            mx.eval(out_dq)
            checks["dqmm_vs_qmm4_bitexact"] = bool(
                mx.array_equal(out_dq, ref_qmm).item())

            # --- timing: round-robin so drift hits all arms equally ----------
            med = {}
            for _ in range(iters):
                for name, fn in arms.items():
                    started = time.perf_counter()
                    mx.eval(fn())
                    med.setdefault(name, []).append(
                        (time.perf_counter() - started) * 1e3)
            for name, samples in med.items():
                rows.append({
                    "family": label, "M": mval, "K": k, "N": n,
                    "floor": is_floor, "arm": name,
                    "median_ms": round(statistics.median(samples), 4),
                    "min_ms": round(min(samples), 4),
                    "iters": len(samples),
                    "flops": FLOP(mval, k, n),
                })
                print(f"  {name:10} {statistics.median(samples):9.3f} ms "
                      f"(min {min(samples):9.3f})", flush=True)
            rows[-1]["checks"] = checks if checks else None
            # attach checks to every row of this shape for downstream ease
            for r in rows:
                if r["family"] == label and r["M"] == mval and r["K"] == k \
                        and r["N"] == n:
                    r["checks"] = checks if checks else None
            print(f"  checks: {checks}", flush=True)

    document = {
        "schema_version": 1,
        "kind": "qwen-image21.round24-qmm-attainment-audit",
        "mlx": getattr(mx, "__version__", "unknown"),
        "copies": COPIES,
        "iters": iters,
        "tiers": list(TIERS),
        "families": [{"label": f[0], "K": f[1], "N": f[2]} for f in FAMILIES],
        "floor_m": FLOOR_M,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n")
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

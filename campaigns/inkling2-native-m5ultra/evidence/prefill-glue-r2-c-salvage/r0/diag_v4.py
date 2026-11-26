"""Quick R0b diagnostic: check why C1b/C1d/C5a had array_equal=False and test fixed exact kernels
+ update price.json if they are exact."""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx

from enginetailor.models.inkling2.vendor import kernels, model_impl

# Test C1b fix: use explicit bfloat4 / scalar loads from uint4 or packed_bfloat / vector loads
_SWIGLU_V4_FIX_HEADER = """
#pragma clang fp contract(off)
"""

# Version 1: 4 scalar pairs per thread (no reinterpret cast, direct T loads/stores)
_SWIGLU_V4_SCALAR_SOURCE = """
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) return;
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    const device T* yr = y + size_t(p) * (2 * I) + 2 * j0;
    device T* ar = act + size_t(p) * I + j0;
    for (uint k = 0; k < 4; ++k) {
        float g, u;
        if (HAS_S) {
            const T yg = yr[2 * k] * sb;
            const T yu = yr[2 * k + 1] * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(yr[2 * k]);
            u = static_cast<float>(yr[2 * k + 1]);
        }
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        ar[k] = static_cast<T>(a3 * b2);
    }
"""

# Version 2: explicit vec4 load/store using uint4 -> ushort unpack via as_type<T>
_SWIGLU_V4_VEC_SOURCE = """
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) return;
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    const device uint4* yp = (const device uint4*)(y + size_t(p) * (2 * I) + 2 * j0);
    const uint4 packed = yp[0];
    ushort raw[8];
    raw[0] = ushort(packed.x & 0xFFFFu);
    raw[1] = ushort(packed.x >> 16);
    raw[2] = ushort(packed.y & 0xFFFFu);
    raw[3] = ushort(packed.y >> 16);
    raw[4] = ushort(packed.z & 0xFFFFu);
    raw[5] = ushort(packed.z >> 16);
    raw[6] = ushort(packed.w & 0xFFFFu);
    raw[7] = ushort(packed.w >> 16);
    ushort out_raw[4];
    for (uint k = 0; k < 4; ++k) {
        const T gv_t = as_type<T>(raw[2 * k]);
        const T uv_t = as_type<T>(raw[2 * k + 1]);
        float g, u;
        if (HAS_S) {
            const T yg = gv_t * sb;
            const T yu = uv_t * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(gv_t);
            u = static_cast<float>(uv_t);
        }
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        out_raw[k] = as_type<ushort>(static_cast<T>(a3 * b2));
    }
    uint2 out_p;
    out_p.x = uint(out_raw[0]) | (uint(out_raw[1]) << 16);
    out_p.y = uint(out_raw[2]) | (uint(out_raw[3]) << 16);
    *(device uint2*)(act + size_t(p) * I + j0) = out_p;
"""

# Also check the original C1b source to see WHY it differed!
_SWIGLU_V4_ORIG_SOURCE = """
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) return;
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    const device T* yr = y + size_t(p) * (2 * I) + 2 * j0;
    const uint4 packed = *(const device uint4*)yr;
    const thread T* vals = (const thread T*)&packed;
    T out4[4];
    for (int k = 0; k < 4; ++k) {
        float g, u;
        if (HAS_S) {
            const T yg = vals[2 * k] * sb;
            const T yu = vals[2 * k + 1] * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(vals[2 * k]);
            u = static_cast<float>(vals[2 * k + 1]);
        }
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        out4[k] = static_cast<T>(a3 * b2);
    }
    *(device uint2*)(act + size_t(p) * I + j0) = *(const thread uint2*)out4;
"""

def time_pair(s_fn, c_fn, n_iters=8, trials=7):
    for fn in (s_fn, c_fn):
        for _ in range(2):
            dep = mx.array([0.0], dtype=mx.float32)
            for _ in range(2):
                out = fn(dep)
                dep = out.reshape(-1)[:1].astype(mx.float32) * 0.0
            mx.eval(dep)
    st, ct = [], []
    for tr in range(trials):
        for tag, fn in ((("S", s_fn), ("C", c_fn)) if tr % 2 == 0 else (("C", c_fn), ("S", s_fn))):
            t0 = time.perf_counter()
            dep = mx.array([0.0], dtype=mx.float32)
            for _ in range(n_iters):
                out = fn(dep)
                dep = out.reshape(-1)[:1].astype(mx.float32) * 0.0
            mx.eval(dep)
            (st if tag == "S" else ct).append((time.perf_counter() - t0) * 1e6 / n_iters)
    lt = []
    dummy = mx.zeros((1,), dtype=mx.float32)
    mx.eval(dummy)
    for _ in range(trials):
        t0 = time.perf_counter()
        dep = dummy
        for _ in range(n_iters):
            dep = dep * 0.0
        mx.eval(dep)
        lt.append((time.perf_counter() - t0) * 1e6 / n_iters)
    lu = min(lt)
    return round(min(st) - lu, 2), round(min(ct) - lu, 2)


def main():
    mx.random.seed(0)
    pairs = 16384
    I = 1152
    y = mx.random.normal((pairs, 1, 2 * I)).astype(mx.bfloat16) * 5.0
    idx = mx.random.randint(0, 128, (pairs,), dtype=mx.uint32)
    gs = mx.random.uniform(1.0, 20.0, (128,), dtype=mx.float32)
    c = model_impl._NVFP4_INV
    gcap = mx.array(7.0, dtype=mx.float32)
    ucap = mx.array(7.0, dtype=mx.float32)
    mx.eval(y, idx, gs)

    # Stock NVFP4
    def ref_nv(dep=None):
        gc = gcap if dep is None else (gcap + dep[0])
        s13 = gs[idx] * (1.0 / model_impl._NVFP4_DENOMINATOR)
        ys = y * s13[..., None, None].astype(y.dtype)
        return model_impl._softcapped_swiglu(ys[..., 0::2], ys[..., 1::2], gc, ucap)

    def ref_mx(dep=None):
        gc = gcap if dep is None else (gcap + dep[0])
        return model_impl._softcapped_swiglu(y[..., 0::2], y[..., 1::2], gc, ucap)

    ref_o = ref_nv()
    ref_m = ref_mx()
    mx.eval(ref_o, ref_m)

    for name, src in [("orig_v4", _SWIGLU_V4_ORIG_SOURCE), ("scalar_v4", _SWIGLU_V4_SCALAR_SOURCE), ("vec_v4", _SWIGLU_V4_VEC_SOURCE)]:
        kern = mx.fast.metal_kernel(
            name=f"et_diag_{name}",
            input_names=["y", "idx", "gs", "c", "gcap", "ucap"],
            output_names=["act"],
            header=_SWIGLU_V4_FIX_HEADER,
            source=src,
        )
        for tg_x in (256, 288, 144, 96):
            if 288 % tg_x != 0 and tg_x != 256:
                continue
            def run_k(has_s, dep=None, _kern=kern, _tg=tg_x):
                gc = (gcap if dep is None else (gcap + dep[0])).reshape(1)
                return _kern(
                    inputs=[y.reshape(pairs, 2 * I), idx, gs if has_s else gc, c if has_s else gc, gc, ucap.reshape(1)],
                    template=[("T", mx.bfloat16), ("I", I), ("HAS_S", has_s)],
                    grid=(I // 4, pairs, 1),
                    threadgroup=(_tg, 1, 1),
                    output_shapes=[(pairs, I)],
                    output_dtypes=[mx.bfloat16],
                )[0].reshape(pairs, 1, I)

            o_nv = run_k(True)
            o_mx = run_k(False)
            eq_nv = bool(mx.array_equal(ref_o, o_nv).item())
            eq_mx = bool(mx.array_equal(ref_m, o_mx).item())
            diff_nv = int((ref_o != o_nv).sum().item())
            diff_mx = int((ref_m != o_mx).sum().item())
            if eq_nv:
                s_us, c_us = time_pair(lambda d: ref_nv(d), lambda d: run_k(True, d))
                sm_us, cm_us = time_pair(lambda d: ref_mx(d), lambda d: run_k(False, d))
                print(f"{name:10s} tg={tg_x:3d}: eq_nv={eq_nv} eq_mx={eq_mx} | nv: {s_us:.1f}->{c_us:.1f}us (d={s_us-c_us:+.1f}) | mx: {sm_us:.1f}->{cm_us:.1f}us (d={sm_us-cm_us:+.1f})")
            else:
                # Inspect where diffs occur
                neq = mx.abs(ref_o.astype(mx.float32) - o_nv.astype(mx.float32))
                maxd = float(neq.max().item())
                print(f"{name:10s} tg={tg_x:3d}: eq_nv={eq_nv} (diffs={diff_nv}/{ref_o.size}, max={maxd:.4g}) eq_mx={eq_mx} (diffs={diff_mx})")
                # Check which columns j differ
                col_diffs = (ref_o[:, 0, :] != o_nv[:, 0, :]).sum(axis=0).tolist()
                bad_cols = [j for j, v in enumerate(col_diffs) if v > 0]
                print(f"    bad_cols count={len(bad_cols)} first={bad_cols[:8]} last={bad_cols[-8:]}")

    # Also test C5a shape fix!
    x = mx.random.normal((2048, 2304)).astype(mx.bfloat16)
    inds = mx.random.randint(0, 128, (2048, 8), dtype=mx.uint32)
    order = mx.argsort(inds.flatten())
    mx.eval(x, inds, order)
    ref_g = mx.expand_dims(x, (-2, -3)).flatten(0, -3)[order // 8]
    kern_g = mx.fast.metal_kernel(
        name="et_diag_gather_sort_x",
        input_names=["x", "order"],
        output_names=["out"],
        source="""
            const uint c8 = thread_position_in_grid.x;
            const uint p = thread_position_in_grid.y;
            if (c8 * 8 >= H) return;
            const uint src_row = order[p] / M;
            const device uint4* src = (const device uint4*)(x + size_t(src_row) * H + c8 * 8);
            device uint4* dst = (device uint4*)(out + size_t(p) * H + c8 * 8);
            dst[0] = src[0];
        """,
    )
    for tg_x in (256, 288, 144, 96):
        out_g = kern_g(
            inputs=[x, order],
            template=[("H", 2304), ("M", 8)],
            grid=(288, 16384, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(16384, 1, 2304)],
            output_dtypes=[mx.bfloat16],
        )[0]
        eq_g = bool(mx.array_equal(ref_g, out_g).item())
        diffs = int((ref_g != out_g).sum().item())
        print(f"gather_sort_x tg={tg_x:3d}: ref_shape={ref_g.shape} eq={eq_g} diffs={diffs}")
        if eq_g:
            s_us, c_us = time_pair(
                lambda d: mx.expand_dims(x, (-2, -3)).flatten(0, -3)[(order + d.astype(mx.uint32)) // 8],
                lambda d: kern_g(
                    inputs=[x, order + d.astype(mx.uint32)],
                    template=[("H", 2304), ("M", 8)],
                    grid=(288, 16384, 1),
                    threadgroup=(tg_x, 1, 1),
                    output_shapes=[(16384, 1, 2304)],
                    output_dtypes=[mx.bfloat16],
                )[0],
            )
            print(f"    timing: {s_us:.1f} -> {c_us:.1f} us (delta={s_us - c_us:+.1f} us)")

if __name__ == "__main__":
    main()

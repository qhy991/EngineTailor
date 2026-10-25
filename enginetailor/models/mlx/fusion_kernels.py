"""Single-pass BF16 seams with the public runner's arithmetic order.

VERDICT: experimental M4 parity candidate. Raw-bit checks, complete session
tokens, and the registered performance/quality gates determine admission.
Unsupported geometry uses the runner's compiled parity implementation.
"""

from functools import lru_cache


@lru_cache(maxsize=None)
def _norm_kernel(width, threads, eps):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name=f"parity_rmsnorm_{width}_{threads}",
        input_names=["x", "weight"],
        output_names=["out"],
        header="#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
        source=f"""
            uint lid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint group = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.y;
            threadgroup float partials[32];
            float values[{width // threads}];
            float total = 0.0f;
            for (uint block = 0; block < {width // (threads * 4)}u; ++block) {{
                for (uint j = 0; j < 4u; ++j) {{
                    uint column = lid * 4u + block * {threads * 4}u + j;
                    float value = float(x[row * {width}u + column]);
                    values[block * 4u + j] = value;
                    float square = value * value;
                    total = square + total;
                }}
            }}
            total = simd_sum(total);
            if (lane == 0u) partials[group] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {{
                float value = lane < {threads // 32}u ? partials[lane] : 0.0f;
                value = simd_sum(value);
                if (lane == 0u) {{
                    float mean = value * {1.0 / width:.12g}f;
                    partials[0] = metal::precise::rsqrt(mean + {eps:.12g}f);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inverse = partials[0];
            for (uint block = 0; block < {width // (threads * 4)}u; ++block) {{
                for (uint j = 0; j < 4u; ++j) {{
                    uint column = lid * 4u + block * {threads * 4}u + j;
                    float normalized = values[block * 4u + j] * inverse;
                    float weighted = normalized * float(weight[column]);
                    out[row * {width}u + column] = T(weighted);
                }}
            }}
        """,
    )


def parity_rmsnorm(self, x):
    """VERDICT: candidate for BF16 width 128/1024; parity fallback otherwise."""
    import mlx.core as mx
    from .runner import _compiled_weight_rmsnorm

    width = x.shape[-1]
    if x.dtype != mx.bfloat16 or width not in (128, 1024):
        return _compiled_weight_rmsnorm(self, x)
    rows = x.size // width
    # MLX chooses all-reduce only when every axis is reduced. Singleton
    # leading axes still select its 128-lane width-1024 row reduction.
    threads = 32 if width == 128 else (256 if x.ndim == 1 else 128)
    return _norm_kernel(width, threads, float(self.eps))(
        inputs=[x, self.weight], template=[("T", x.dtype)],
        grid=(threads, rows, 1), threadgroup=(threads, 1, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype],
    )[0]


@lru_cache(maxsize=1)
def _rope_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="parity_table_rope_128",
        input_names=["x", "cos", "sin", "offset"],
        output_names=["out"],
        ensure_row_contiguous=False,
        header="#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
        source="""
            uint i = thread_position_in_grid.x;
            uint row = i / 64u;
            uint column = i % 64u;
            uint length = x_shape[2];
            if (row >= uint(x_shape[0] * x_shape[1]) * length) return;
            uint loc = elem_to_loc(row * 128u, x_shape, x_strides, x_ndim);
            uint table = (uint(offset[0]) + row % length) * 128u + column;
            T a = x[loc + column * x_strides[3]];
            T b = x[loc + (column + 64u) * x_strides[3]];
            T ac = T(float(a) * float(cos[table]));
            T bs = T(float(T(-b)) * float(sin[table]));
            T bc = T(float(b) * float(cos[table + 64u]));
            T as = T(float(a) * float(sin[table + 64u]));
            out[row * 128u + column] = T(float(ac) + float(bs));
            out[row * 128u + column + 64u] = T(float(bc) + float(as));
        """,
    )


def parity_rope(self, x, offset=0):
    """VERDICT: candidate for B1 NeoX BF16/128; compiled parity fallback otherwise."""
    import mlx.core as mx
    from .runner import _cached_table_rope, _compiled_table_rope

    if (x.dtype != mx.bfloat16 or x.ndim != 4 or x.shape[0] != 1
            or x.shape[-1] != 128 or int(self.dims) != 128):
        return _compiled_table_rope(self, x, offset)
    end = offset + x.shape[-2]
    tables = getattr(self, "_enginetailor_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        _cached_table_rope(self, x, offset)
        tables = self._enginetailor_rope_tables
    return _rope_kernel()(
        inputs=[x, tables[2], tables[3], mx.array([offset], mx.int32)],
        template=[("T", x.dtype)], grid=(x.size // 2, 1, 1),
        threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype],
    )[0]

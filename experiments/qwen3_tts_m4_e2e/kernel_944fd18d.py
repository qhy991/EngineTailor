import mlx.core as mx


_FUSED_ACTIVATION_HEADER = r"""
    struct QwenTTSActivateMultiply {
      bfloat16_t operator()(float gate_acc, float up_acc) thread {
        const bfloat16_t gate = static_cast<bfloat16_t>(gate_acc);
        const bfloat16_t up = static_cast<bfloat16_t>(up_acc);
        const float f = static_cast<float>(gate);
        const float exponent = metal::precise::exp(-f);
        const float silu_f = f / (1.0f + exponent);
        const bfloat16_t silu = static_cast<bfloat16_t>(silu_f);
        return static_cast<bfloat16_t>(silu * up);
      }
    };
"""


_FUSED_PROJECTION_M1_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint group = threadgroup_position_in_grid.x;
    const int row_base = int(group) * 16 + int(simd_group) * 4;

    float gate_acc[4] = {0.0f};
    float up_acc[4] = {0.0f};

    for (int block = 0; block < 8; ++block) {
        const int k_base = block * 128 + int(lane) * 4;
        float xv[4];
        MLX_MTL_PRAGMA_UNROLL
        for (int item = 0; item < 4; ++item) {
            xv[item] = static_cast<float>(x[k_base + item]);
        }

        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            const int weight_base = (row_base + row_item) * 1024 + k_base;
            MLX_MTL_PRAGMA_UNROLL
            for (int item = 0; item < 4; ++item) {
                gate_acc[row_item] +=
                    static_cast<float>(w_gate[weight_base + item]) * xv[item];
                up_acc[row_item] +=
                    static_cast<float>(w_up[weight_base + item]) * xv[item];
            }
        }
    }

    MLX_MTL_PRAGMA_UNROLL
    for (int row_item = 0; row_item < 4; ++row_item) {
        MLX_MTL_PRAGMA_UNROLL
        for (ushort offset = 16; offset >= 1; offset >>= 1) {
            gate_acc[row_item] +=
                metal::simd_shuffle_down(gate_acc[row_item], offset);
            up_acc[row_item] +=
                metal::simd_shuffle_down(up_acc[row_item], offset);
        }
    }

    if (lane == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            const int row = row_base + row_item;
            activation[row] = QwenTTSActivateMultiply()(
                gate_acc[row_item], up_acc[row_item]);
        }
    }
"""


_FUSED_PROJECTION_M1_PACKED_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint group = threadgroup_position_in_grid.x;
    const int row_quad = int(group) * 4 + int(simd_group);
    const int row_base = row_quad * 4;

    const device vec<bfloat16_t, 4>* packed4 =
        (const device vec<bfloat16_t, 4>*)packed_gate_up;

    vec<float, 4> gate_acc = vec<float, 4>(0.0f);
    vec<float, 4> up_acc = vec<float, 4>(0.0f);

    for (int block = 0; block < 8; ++block) {
        const int k_base = block * 128 + int(lane) * 4;
        MLX_MTL_PRAGMA_UNROLL
        for (int item = 0; item < 4; ++item) {
            const int k = k_base + item;
            const int packed_index = (row_quad * 1024 + k) * 2;
            const float xv = static_cast<float>(x[k]);
            gate_acc += vec<float, 4>(packed4[packed_index]) * xv;
            up_acc += vec<float, 4>(packed4[packed_index + 1]) * xv;
        }
    }

    MLX_MTL_PRAGMA_UNROLL
    for (ushort offset = 16; offset >= 1; offset >>= 1) {
        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            gate_acc[row_item] +=
                metal::simd_shuffle_down(gate_acc[row_item], offset);
            up_acc[row_item] +=
                metal::simd_shuffle_down(up_acc[row_item], offset);
        }
    }

    if (lane == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            activation[row_base + row_item] = QwenTTSActivateMultiply()(
                gate_acc[row_item], up_acc[row_item]);
        }
    }
"""


_DOWN_PROJECTION_M1_PACKED_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint group = threadgroup_position_in_grid.x;
    const int row_quad = int(group) * 4 + int(simd_group);
    const int row_base = row_quad * 4;

    const device vec<bfloat16_t, 4>* packed4 =
        (const device vec<bfloat16_t, 4>*)packed_down;

    vec<float, 4> down_acc = vec<float, 4>(0.0f);

    for (int block = 0; block < 24; ++block) {
        const int k_base = block * 128 + int(lane) * 4;
        MLX_MTL_PRAGMA_UNROLL
        for (int item = 0; item < 4; ++item) {
            const int k = k_base + item;
            const float xv = static_cast<float>(activation[k]);
            down_acc += vec<float, 4>(packed4[row_quad * 3072 + k]) * xv;
        }
    }

    MLX_MTL_PRAGMA_UNROLL
    for (ushort offset = 16; offset >= 1; offset >>= 1) {
        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            down_acc[row_item] +=
                metal::simd_shuffle_down(down_acc[row_item], offset);
        }
    }

    if (lane == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int row_item = 0; row_item < 4; ++row_item) {
            output[row_base + row_item] =
                static_cast<bfloat16_t>(down_acc[row_item]);
        }
    }
"""


_FUSED_PROJECTION_M2_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint group = threadgroup_position_in_grid.y;
    const int row = int(group) * 4 + int(simd_group);

    const device vec<bfloat16_t, 4>* gate4 =
        (const device vec<bfloat16_t, 4>*)(w_gate + row * 1024);
    const device vec<bfloat16_t, 4>* up4 =
        (const device vec<bfloat16_t, 4>*)(w_up + row * 1024);
    const device vec<bfloat16_t, 4>* x4 =
        (const device vec<bfloat16_t, 4>*)x;

    vec<float, 4> gate_weights[8];
    vec<float, 4> up_weights[8];
    MLX_MTL_PRAGMA_UNROLL
    for (int item = 0; item < 8; ++item) {
        const int index = item * 32 + int(lane);
        gate_weights[item] = vec<float, 4>(gate4[index]);
        up_weights[item] = vec<float, 4>(up4[index]);
    }

    float gate_acc[2] = {0.0f};
    float up_acc[2] = {0.0f};
    MLX_MTL_PRAGMA_UNROLL
    for (int vector = 0; vector < 2; ++vector) {
        float gate_local = 0.0f;
        float up_local = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int item = 0; item < 8; ++item) {
            const int index = vector * 256 + item * 32 + int(lane);
            const vec<float, 4> xv = vec<float, 4>(x4[index]);
            gate_local += metal::dot(gate_weights[item], xv);
            up_local += metal::dot(up_weights[item], xv);
        }
        gate_acc[vector] += gate_local;
        up_acc[vector] += up_local;
    }

    MLX_MTL_PRAGMA_UNROLL
    for (int vector = 0; vector < 2; ++vector) {
        MLX_MTL_PRAGMA_UNROLL
        for (ushort offset = 16; offset >= 1; offset >>= 1) {
            gate_acc[vector] +=
                metal::simd_shuffle_down(gate_acc[vector], offset);
            up_acc[vector] +=
                metal::simd_shuffle_down(up_acc[vector], offset);
        }
    }

    if (lane == 0) {
        activation[row] = QwenTTSActivateMultiply()(
            gate_acc[0], up_acc[0]);
        activation[3072 + row] = QwenTTSActivateMultiply()(
            gate_acc[1], up_acc[1]);
    }
"""


_fused_projection_m1 = mx.fast.metal_kernel(
    name="qwen_tts_fused_projection_swiglu_m1_v2",
    input_names=["w_gate", "w_up", "x"],
    output_names=["activation"],
    header=_FUSED_ACTIVATION_HEADER,
    source=_FUSED_PROJECTION_M1_SOURCE,
)


_fused_projection_m1_packed = mx.fast.metal_kernel(
    name="qwen_tts_fused_projection_swiglu_m1_v6_row4_packed",
    input_names=["packed_gate_up", "x"],
    output_names=["activation"],
    header=_FUSED_ACTIVATION_HEADER,
    source=_FUSED_PROJECTION_M1_PACKED_SOURCE,
)


_down_projection_m1_packed = mx.fast.metal_kernel(
    name="qwen_tts_down_projection_m1_v1_row4_packed",
    input_names=["packed_down", "activation"],
    output_names=["output"],
    source=_DOWN_PROJECTION_M1_PACKED_SOURCE,
)


_fused_projection_m2 = mx.fast.metal_kernel(
    name="qwen_tts_fused_projection_swiglu_m2_v2",
    input_names=["w_gate", "w_up", "x"],
    output_names=["activation"],
    header=_FUSED_ACTIVATION_HEADER,
    source=_FUSED_PROJECTION_M2_SOURCE,
)


def _fused_projection_swiglu(x, w_gate, w_up):
    output_shape = x.shape[:-1] + (3072,)
    if x.shape[1] == 1:
        kernel = _fused_projection_m1
        grid = (6144, 1, 4)
        threadgroup = (32, 1, 4)
    else:
        kernel = _fused_projection_m2
        grid = (32, 3072, 1)
        threadgroup = (32, 4, 1)
    return kernel(
        inputs=[w_gate, w_up, x],
        output_shapes=[output_shape],
        output_dtypes=[x.dtype],
        grid=grid,
        threadgroup=threadgroup,
    )[0]


def run(x, w_gate, w_up, w_down):
    activation = _fused_projection_swiglu(x, w_gate, w_up)
    return activation @ w_down.T


def _run_prepared_m1(x, packed_gate_up, packed_down):
    activation = _fused_projection_m1_packed(
        inputs=[packed_gate_up, x],
        output_shapes=[x.shape[:-1] + (3072,)],
        output_dtypes=[x.dtype],
        grid=(6144, 1, 4),
        threadgroup=(32, 1, 4),
    )[0]
    return _down_projection_m1_packed(
        inputs=[packed_down, activation],
        output_shapes=[x.shape[:-1] + (1024,)],
        output_dtypes=[x.dtype],
        grid=(2048, 1, 4),
        threadgroup=(32, 1, 4),
    )[0]


_compiled_run_prepared_m1 = mx.compile(
    _run_prepared_m1,
    shapeless=False,
)


def prepare_benchmark(*inputs):
    x, w_gate, w_up, w_down = inputs
    if x.shape[1] != 1:
        return run, inputs, {}

    gate_row4 = w_gate.reshape(768, 4, 1024).transpose(0, 2, 1)
    up_row4 = w_up.reshape(768, 4, 1024).transpose(0, 2, 1)
    packed_gate_up = mx.concatenate([gate_row4, up_row4], axis=-1)
    down_row4 = w_down.reshape(256, 4, 3072).transpose(0, 2, 1)
    packed_down = mx.contiguous(down_row4)
    mx.eval(packed_gate_up, packed_down)
    return _compiled_run_prepared_m1, (x, packed_gate_up, packed_down), {}

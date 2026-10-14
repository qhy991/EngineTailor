"""Experimental block-local decoded projections for Qwen Image 2.1."""

from contextlib import contextmanager
import sys

import mlx.core as mx
from mlx import nn

from mflux.models.qwen21.model.qwen21_transformer.qwen21_fused_kernels import fused_qk_norm_rope
from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21


_WIDE_MPP_SHAPES = ((4096, 4096), (12288, 4096), (4096, 12288))
_mpp_kernels = {}


def _wide_mpp_projection(x, weight):
    n, k = weight.shape
    if not (
        (n, k) in _WIDE_MPP_SHAPES
        and x.shape == (1, 2304, k)
        and x.dtype == weight.dtype == mx.bfloat16
    ):
        return x @ weight.T

    kernel = _mpp_kernels.get((n, k))
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=f"qwen_fc25_mpp_n{n}_k{k}",
            input_names=["a", "w"],
            output_names=["y"],
            header="""
                #include <metal_tensor>
                #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            """,
            source=f"""
                const uint row0 = threadgroup_position_in_grid.y * 128;
                const uint col0 = threadgroup_position_in_grid.x * 64;
                // MPP operand layouts accept only unqualified element types;
                // a and w are read-only run() sources in the same device space.
                auto at = metal::tensor(
                    const_cast<device bfloat*>(a) + row0 * {k},
                    metal::extents<int, {k}, 128>{{}},
                    metal::array<int, 2>{{1, {k}}});
                auto bt = metal::tensor(
                    const_cast<device bfloat*>(w) + col0 * {k},
                    metal::extents<int, {k}, 64>{{}},
                    metal::array<int, 2>{{1, {k}}});
                constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
                    128, 64, {k}, false, true, false,
                    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
                mpp::tensor_ops::matmul2d<descriptor,
                    metal::execution_simdgroups<8>> op;
                auto acc = op.get_destination_cooperative_tensor<
                    decltype(at), decltype(bt), float>();
                #pragma unroll
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
                    if (acc.is_valid_element(i)) {{
                        acc[i] = 0.0f;
                    }}
                }}
                op.run(at, bt, acc);
                #pragma unroll
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
                    if (acc.is_valid_element(i)) {{
                        auto coord = acc.get_multidimensional_index(i);
                        y[(row0 + coord[1]) * {n} + col0 + coord[0]] =
                            bfloat(acc[i]);
                    }}
                }}
            """,
            ensure_row_contiguous=True,
        )
        _mpp_kernels[(n, k)] = kernel
        print(
            f"fc25 MPP projection selected: M2304 N{n} K{k}, tile 128x64, "
            "8 SIMD-groups, BF16 inputs, FP32 destination, BF16 store, "
            "relaxed_precision=false",
            file=sys.stderr,
            flush=True,
        )
    return kernel(
        inputs=[x, weight],
        output_shapes=[(1, 2304, n)],
        output_dtypes=[mx.bfloat16],
        grid=(256 * (n // 64), 18, 1),
        threadgroup=(256, 1, 1),
    )[0]


def _can_decode(layer):
    return type(layer) is nn.QuantizedLinear and layer.mode == "affine" and "bias" not in layer


def _decode_weight(layer):
    return mx.dequantize(
        layer.weight, layer.scales, layer.biases,
        group_size=layer.group_size, bits=layer.bits, mode=layer.mode,
    )


def _dense_image_attention(attn, hidden_states, key_text, value_text, rope_cos, rope_sin, weights):
    dtype = hidden_states.dtype
    hidden_states = attn.compute_precision.to_compute(hidden_states)
    query = _wide_mpp_projection(hidden_states, weights[0])
    key = _wide_mpp_projection(hidden_states, weights[1])
    value = _wide_mpp_projection(hidden_states, weights[2])
    shape = (*hidden_states.shape[:-1], attn.num_heads, attn.head_dim)
    fused = None
    if attn.use_fused_prologue and attn.norm_q.eps == attn.norm_k.eps == 1e-6:
        fused = fused_qk_norm_rope(
            query, key, attn.norm_q.weight, attn.norm_k.weight,
            rope_cos, rope_sin, attn.num_heads, attn.head_dim,
        )
    if fused is not None:
        query, key = fused
    else:
        query = attn.norm_q(mx.reshape(query, shape))
        key = attn.norm_k(mx.reshape(key, shape))
        query = mx.transpose(attn._apply_rope(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = mx.transpose(attn._apply_rope(key, rope_cos, rope_sin), (0, 2, 1, 3))
    value = mx.transpose(mx.reshape(value, shape), (0, 2, 1, 3))
    key = mx.concatenate([key_text, key], axis=2)
    value = mx.concatenate([value_text, value], axis=2)
    output = mx.fast.scaled_dot_product_attention(query, key, value, scale=attn.head_dim**-0.5)
    output = mx.transpose(output, (0, 2, 1, 3))
    output = mx.reshape(output, (*output.shape[:-2], attn.num_heads * attn.head_dim))
    output = _wide_mpp_projection(output, weights[3])
    return attn.compute_precision.to_stream(output, dtype)


def _compile_output_block(block, dense_attention=False):
    def forward(hidden_states, key_text, value_text, mod1, mod2, rope_cos, rope_sin,
                gate_weight, proj_weight, output_weight, attention_weights):
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)
        attn_input = block.img_norm1(hidden_states) * (1 + scale1)
        if dense_attention:
            attn_output = _dense_image_attention(
                block.attn, attn_input, key_text, value_text, rope_cos, rope_sin, attention_weights
            )
        else:
            attn_output = block.attn.image_attention(attn_input, key_text, value_text, rope_cos, rope_sin)
        hidden_states = hidden_states + nn.tanh(gate1) * attn_output
        mlp_input = block.img_norm2(hidden_states) * (1 + scale2)
        mlp = block.img_mlp
        dtype = mlp_input.dtype
        mlp_input = mlp.compute_precision.to_compute(mlp_input)
        if gate_weight is not None:
            gate = _wide_mpp_projection(mlp_input, gate_weight)
            proj = _wide_mpp_projection(mlp_input, proj_weight)
        elif mlp._gate_proj_weight is None:
            gate, proj = mlp.gate_layer(mlp_input), mlp.proj(mlp_input)
        else:
            gate, proj = mx.split(mlp_input @ mlp._gate_proj_weight.T, 2, axis=-1)
        output = _wide_mpp_projection(nn.silu(gate) * proj, output_weight)
        output = mlp.compute_precision.to_stream(output, dtype)
        return hidden_states + nn.tanh(gate2) * output

    return mx.compile(forward)


class StreamingOutputTransformer(Qwen21Transformer):
    def __call__(self, t, config, hidden_states, encoder_hidden_states, encoder_hidden_states_mask=None):
        if hidden_states.shape[1] in (1024, 2304) and self._image_step_fn is None:
            self._image_step_fn = self._stream_image_forward
        return super().__call__(t, config, hidden_states, encoder_hidden_states, encoder_hidden_states_mask)

    def _stream_image_forward(self, hidden_states, timestep, text_kvs, rope_cos, rope_sin):
        num_image_tokens = hidden_states.shape[1]
        if num_image_tokens not in (1024, 2304):
            return super()._image_forward(hidden_states, timestep, text_kvs, rope_cos, rope_sin)
        if not self._output_blocks:
            for block in self.transformer_blocks:
                out = block.img_mlp.out
                eligible = _can_decode(out)
                attn = block.attn
                dense_attention = num_image_tokens == 2304 and all(
                    _can_decode(layer) for layer in (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])
                )
                self._output_blocks.append(_compile_output_block(block, dense_attention) if eligible else None)

        timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
        temb = self.time_text_embed(timestep_rows)
        modulation = self.modulation(temb)
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        mod1 = mx.broadcast_to(mod1[0][None, None, :], (1, num_image_tokens, mod1.shape[-1]))
        mod2 = mx.broadcast_to(mod2[0][None, None, :], (1, num_image_tokens, mod2.shape[-1]))
        hidden_states = self.img_in(hidden_states)

        for block, forward, (key_text, value_text) in zip(self.transformer_blocks, self._output_blocks, text_kvs):
            if forward is None:
                hidden_states = block.image_forward(hidden_states, key_text, value_text, mod1, mod2, rope_cos, rope_sin)
                mx.eval(hidden_states)
                continue
            mlp = block.img_mlp
            if _can_decode(mlp.gate_layer) and _can_decode(mlp.proj):
                gate_weight, proj_weight = _decode_weight(mlp.gate_layer), _decode_weight(mlp.proj)
            else:
                gate_weight, proj_weight = None, None
            weight = _decode_weight(mlp.out)
            attn = block.attn
            attention_layers = (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])
            if num_image_tokens == 2304 and all(_can_decode(layer) for layer in attention_layers):
                attention_weights = tuple(_decode_weight(layer) for layer in attention_layers)
            else:
                attention_weights = None
            hidden_states = forward(
                hidden_states, key_text, value_text, mod1, mod2, rope_cos, rope_sin,
                gate_weight, proj_weight, weight, attention_weights,
            )
            mx.eval(hidden_states)
            del gate_weight, proj_weight, weight, attention_weights

        scale = self.norm_out.linear(nn.silu(temb))
        scale = mx.broadcast_to(scale[0][None, None, :], (1, num_image_tokens, scale.shape[-1]))
        return self.proj_out(self.norm_out(hidden_states, scale))

    @contextmanager
    def inference_projections(self):
        with super().inference_projections():
            self._output_blocks = []
            try:
                yield
            finally:
                self._output_blocks = []


def create_model(snapshot):
    model = QwenImage21(model_path=str(snapshot))
    model.transformer.__class__ = StreamingOutputTransformer
    model.transformer._output_blocks = []
    return model

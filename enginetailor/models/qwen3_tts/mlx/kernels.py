"""Reference cast boundaries for measured CustomVoice numerical seams.

The saved first predictor MLP inputs show native MLX SiLU differs at2284/6144
gated outputs; FP32 SiLU followed by the BF16 cast is exact on that input.
This is a parity hypothesis, not a qualified numerical or performance result.
"""
from pathlib import Path

from .weights import digest

ROOT = Path(__file__).resolve().parents[4]
KERNEL_944 = ROOT / "experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py"
KERNEL_944_SHA256 = "944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892"
QK_NORM_ROPE_STOCK = Path(__file__).with_name("qk_norm_rope_stock.metal")


def reference_silu(x):
    import mlx.core as mx
    work = x.astype(mx.float32)
    return (work / (1 + mx.exp(-work))).astype(x.dtype)


def reference_swiglu(gate, up):
    return reference_silu(gate) * up


def apply_reference_seams(model, *, msl_predictor=False):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    from mlx_audio.tts.models.qwen3_tts.talker import TalkerMLP, CodePredictorMLP
    from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import DecoderMLP, DecoderRMSNorm

    class ReferenceMLP(nn.Module):
        def __init__(self, original, activation=reference_swiglu):
            super().__init__()
            self.gate_proj = original.gate_proj
            self.up_proj = original.up_proj
            self.down_proj = original.down_proj
            self.swiglu = activation

        def __call__(self, x):
            return self.down_proj(self.swiglu(self.gate_proj(x), self.up_proj(x)))

    class ReferenceCodecNorm(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.weight = original.weight
            self.eps = original.eps

        def __call__(self, x):
            work = x.astype(mx.float32)
            normalized = work * mx.rsqrt(mx.mean(work * work, axis=-1, keepdims=True) + self.eps)
            return normalized.astype(x.dtype) * self.weight

    class ReferenceBiasedProjection(nn.Module):
        """Preserve FP32 accumulation and bias before the one BF16 cast.

        On captured predictor inputs, native MLX M1 addmm behaves like a BF16
        product followed by bias. Original MPS and MLX M2 outputs closely match
        FP32 product plus bias followed by one BF16 cast. Use one arithmetic
        rule for every shape. Stored weights remain original BF16;
        FP32 operands are an explicit derived execution representation.
        """
        def __init__(self, original):
            super().__init__()
            self.weight = original.weight
            self.bias = original.bias

        def __call__(self, x):
            return mx.addmm(self.bias.astype(mx.float32), x.astype(mx.float32),
                            self.weight.astype(mx.float32).T).astype(x.dtype)

    class ReferenceResidualVQ(nn.Module):
        """Keep the reference's codebook dtype and sequential add rounding.

        The original MPS scalar-zero seed preserves BF16 lookup dtype. An
        untyped full-shaped MLX zero instead promotes RVQ and the observed
        downstream codec outputs to FP32. Preserve every ordered addition.
        """
        def __init__(self, original):
            super().__init__()
            self.layers = original.layers

        def decode(self, codes):
            if not 0 < codes.shape[0] <= len(self.layers):
                raise ValueError("Residual VQ requires a nonempty prefix of its codebooks")
            first = self.layers[0].decode(codes[0])
            quantized = mx.zeros_like(first) + first
            for index in range(1, codes.shape[0]):
                quantized = quantized + self.layers[index].decode(codes[index])
            return quantized

    class ReferenceFirstCodecConv(nn.Module):
        """Retain convolution and bias through the measured FP32 boundary.

        This replaces only the inner first codec convolution. The existing
        outer causal padding remains its owner. Stored parameters stay BF16;
        FP32 operands are derived here, without an assumption of hoisting.
        """
        def __init__(self, original):
            super().__init__()
            geometry = (original.stride, original.padding, original.dilation, original.groups)
            if (original.weight.shape != (1024, 3, 512) or original.bias.shape != (1024,)
                    or geometry != (1, 0, 1, 1)
                    or original.weight.dtype != mx.bfloat16 or original.bias.dtype != mx.bfloat16):
                raise ValueError("First codec convolution differs from the fixed BF16 target")
            self.weight = original.weight
            self.bias = original.bias
            self.stride, self.padding, self.dilation, self.groups = geometry

        def __call__(self, x):
            if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != 512 or x.dtype != mx.bfloat16:
                raise ValueError("First codec convolution requires BF16 B1 NLC input")
            work = mx.conv1d(x.astype(mx.float32), self.weight.astype(mx.float32),
                             self.stride, self.padding, self.dilation, self.groups)
            return (work + self.bias.astype(mx.float32)).astype(x.dtype)

    replacements = []
    msl = build_msl_swiglu() if msl_predictor else None
    for name, module in model.named_modules():
        if isinstance(module, (TalkerMLP, CodePredictorMLP, DecoderMLP)):
            activation = msl if msl is not None and name.startswith("talker.code_predictor.") else reference_swiglu
            replacements.append((name, ReferenceMLP(module, activation)))
        elif isinstance(module, DecoderRMSNorm):
            replacements.append((name, ReferenceCodecNorm(module)))
    model.update_modules(tree_unflatten(replacements))
    projection = model.talker.code_predictor.small_to_mtp_projection
    if projection is not None:
        model.talker.code_predictor.small_to_mtp_projection = ReferenceBiasedProjection(projection)
        replacements.append(("talker.code_predictor.small_to_mtp_projection", None))
    quantizer = model.speech_tokenizer.decoder.quantizer
    for name in ("rvq_first", "rvq_rest"):
        part = getattr(quantizer, name)
        part.vq = ReferenceResidualVQ(part.vq)
        replacements.append((f"speech_tokenizer.decoder.quantizer.{name}.vq", None))
    pre_conv = model.speech_tokenizer.decoder.pre_conv
    pre_conv.conv = ReferenceFirstCodecConv(pre_conv.conv)
    replacements.append(("speech_tokenizer.decoder.pre_conv.conv", None))
    model.talker.text_projection.act_fn = reference_silu
    return [name for name, _ in replacements] + ["talker.text_projection.act_fn"]


def build_msl_swiglu():
    """One MSL pass preserving the measured FP32-SiLU/BF16 multiply seam.

    Selected only for predictor MLPs. The source-bound M1/M2 consumer profile
    compares local MLX compilation first; this kernel is still unqualified.
    """
    import mlx.core as mx
    kernel = mx.fast.metal_kernel(
        name="tts_predictor_bf16_swiglu", input_names=["gate", "up"], output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i < N) {
                float x = float(gate[i]);
                T activated = T(x / (1.0f + metal::exp(-x)));
                out[i] = T(float(activated) * float(up[i]));
            }
        """, compile_options={"math_mode": "safe"})

    def swiglu(gate, up):
        if gate.shape != up.shape or gate.dtype != mx.bfloat16 or up.dtype != mx.bfloat16:
            raise ValueError("MSL predictor SwiGLU requires matching BF16 tensors")
        return kernel(inputs=[gate, up], template=[("T", mx.bfloat16), ("N", gate.size)],
            grid=(gate.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[gate.shape],
            output_dtypes=[mx.bfloat16])[0]
    return swiglu


def install_944(model):
    """The M4 Predictor MLP frontier 944fd18d at the five Predictor MLPs: M=1 prepared row4 kernel, M=2 run()."""
    import importlib.util
    from collections import Counter
    from types import SimpleNamespace
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    if digest(KERNEL_944) != KERNEL_944_SHA256:
        raise RuntimeError("kernel_944fd18d.py differs from 944fd18d")
    spec = importlib.util.spec_from_file_location("final_predictor_mlp", KERNEL_944)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    modules = dict(model.named_modules())
    names = [n for n in modules if n.startswith("talker.code_predictor.") and n.endswith(".mlp")]
    if len(names) != 5:
        raise RuntimeError(f"Expected five Predictor MLPs, found {names}")

    class FinalMLP(nn.Module):           # final_trial.py FinalMLP: M=1 prepared row4 kernel, M=2 run(), else reference
        def __init__(self, reference):
            super().__init__()
            self.reference = reference
            weights = (reference.gate_proj.weight, reference.up_proj.weight, reference.down_proj.weight)
            probe = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
            m1, prepared, keywords = kernel.prepare_benchmark(probe, *weights)
            if keywords or prepared[0] is not probe:
                raise ValueError("Unexpected prepared-call ABI")
            self._state = SimpleNamespace(m1=m1, m1_args=prepared[1:], weights=weights, calls=Counter())

        def __call__(self, x):
            s = self._state
            if x.dtype == mx.bfloat16 and x.shape == (1, 1, 1024):
                s.calls["M1"] += 1
                return s.m1(x, *s.m1_args)
            if x.dtype == mx.bfloat16 and x.shape == (1, 2, 1024):
                s.calls["M2"] += 1
                return kernel.run(x, *s.weights)
            s.calls[f"fallback{tuple(x.shape)}"] += 1
            return self.reference(x)
    model.update_modules(tree_unflatten([(n, FinalMLP(modules[n])) for n in names]))
    return {"kernel": str(KERNEL_944.relative_to(ROOT)), "sha256": KERNEL_944_SHA256, "sites": names}


def build_qk_norm_rope_stock(epsilon):
    """One-launch BF16 q/k RMSNorm + RoPE for a T 1 Predictor row at the stock path's five BF16 roundings."""
    import struct
    import mlx.core as mx
    bits = struct.unpack("<I", struct.pack("<f", epsilon))[0]
    literal = f"{struct.unpack('<f', struct.pack('<I', bits))[0]:.9e}f"
    kernel = mx.fast.metal_kernel(
        name=f"tts_predictor_qk_norm_rope_stock_{bits:08x}",
        input_names=["q_input", "k_input", "q_weight", "k_weight", "cos_row", "sin_row"],
        output_names=["q_output", "k_output"],
        source=QK_NORM_ROPE_STOCK.read_text().replace("EPSILON", literal))

    def fused(q, k, q_weight, k_weight, cos, sin):
        if (q.shape != (1, 1, 16, 128) or k.shape != (1, 1, 8, 128) or q.dtype != mx.bfloat16 or k.dtype != mx.bfloat16
                or cos.size != 128 or sin.size != 128 or cos.dtype != mx.bfloat16 or sin.dtype != mx.bfloat16):
            raise ValueError("Q/K norm-RoPE requires BF16 B1/T1/H16+8/D128 rows")
        return kernel(inputs=[q, k, q_weight, k_weight, cos.reshape(-1), sin.reshape(-1)], template=[("T", mx.bfloat16)],
                      grid=(24 * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, 16, 1, 128), (1, 8, 1, 128)],
                      output_dtypes=[mx.bfloat16, mx.bfloat16])
    return fused


def install_predictor_qk_norm_rope(model):
    """Fused stock-rounding q/k norm-RoPE at the five Predictor attentions for T 1; other lengths stay native.

    The kernel (Graft 2026-10-21) reduces and rounds where mlx-audio's q_norm/k_norm and apply_rotary_pos_emb do,
    so it replaces four launches per attention without changing the arithmetic it stands in for.
    """
    from collections import Counter
    from types import SimpleNamespace
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    from mlx_audio.tts.models.qwen3_tts.talker import CodePredictorAttention, apply_rotary_pos_emb
    names = [n for n, m in model.named_modules() if isinstance(m, CodePredictorAttention)]
    if len(names) != 5:
        raise RuntimeError(f"Expected five Predictor attentions, found {names}")
    epsilon = model.talker.code_predictor.config.rms_norm_eps
    fused = build_qk_norm_rope_stock(epsilon)

    class StockRoundingAttention(nn.Module):
        def __init__(self, original):
            super().__init__()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                setattr(self, name, getattr(original, name))
            self.num_heads, self.num_kv_heads = original.num_heads, original.num_kv_heads
            self.head_dim, self.scale = original.head_dim, original.scale
            norm_weights = (original.q_norm.weight.astype(mx.float32), original.k_norm.weight.astype(mx.float32))
            mx.eval(*norm_weights)
            self._state = SimpleNamespace(norm_weights=norm_weights, calls=Counter())

        def __call__(self, x, position_embeddings, mask=None, cache=None):
            batch, seq_len, _ = x.shape
            q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
            k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if seq_len == 1:
                self._state.calls["fused"] += 1
                q, k = fused(q, k, *self._state.norm_weights, *position_embeddings)
            else:
                self._state.calls["native"] += 1
                q = self.q_norm(q).transpose(0, 2, 1, 3)
                k = self.k_norm(k).transpose(0, 2, 1, 3)
                q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
            output = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(output.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1))

    model.update_modules(tree_unflatten([(n, StockRoundingAttention(m)) for n, m in model.named_modules() if n in names]))
    return {"kernel": str(QK_NORM_ROPE_STOCK.relative_to(ROOT)), "sha256": digest(QK_NORM_ROPE_STOCK),
            "epsilon": epsilon, "sites": names}


def build_compiled_predictor(model, settings, *, teacher=False):
    """Compile all15 codebook steps; scratch KV is local to one codec frame.

    The Talker, request KV and host EOS decision remain outside this boundary.
    Random state is an explicit captured input/output for sampled generation.
    """
    import mlx.core as mx

    def predict(hidden, first_token, forced_codes):
        cache = model.talker.code_predictor.make_cache()
        code_tokens = [first_token]
        rows = []
        for group in range(15):
            inputs = (mx.concatenate([hidden, model.talker.get_input_embeddings()(first_token)], axis=1)
                      if group == 0 else model.talker.code_predictor.codec_embedding[group - 1](code_tokens[-1]))
            logits, cache, _ = model.talker.code_predictor(inputs, cache=cache, generation_step=group)
            rows.append(logits[:, -1:, :].astype(mx.float32))
            if teacher:
                next_code = forced_codes[group + 1].reshape(1, 1)
            else:
                next_code = model._sample_token(logits.astype(mx.float32),
                    temperature=settings["subtalker_temperature"],
                    top_k=settings["subtalker_top_k"], top_p=settings["subtalker_top_p"])
            code_tokens.append(next_code)
        embeddings = [model.talker.get_input_embeddings()(first_token)]
        embeddings.extend(model.talker.code_predictor.codec_embedding[i](code)
                          for i, code in enumerate(code_tokens[1:]))
        return (mx.concatenate(code_tokens, axis=1),
                mx.concatenate(embeddings, axis=1).sum(axis=1, keepdims=True),
                mx.concatenate(rows, axis=1))

    return mx.compile(predict, inputs=mx.random.state, outputs=mx.random.state)


class CompiledTalker:
    """Experimental stateful block/Talker graph, with native prefill/growth.

    Request KV remains owned by the existing cache list. The compiled boundary
    receives full capacity arrays and an array-valued offset. It returns every
    updated buffer; the Python owner publishes state only after the call.
    """
    def __init__(self, model, scope):
        import mlx.core as mx
        from mlx_audio.tts.models.qwen3_tts.talker import apply_multimodal_rotary_pos_emb
        if scope not in {'block', 'talker'}:
            raise ValueError('Unknown Talker compile scope')
        self.model = model
        self.scope = scope
        self.trace_counts = {}
        self.native_calls = 0
        self.compiled_calls = 0

        def block(layer, x, cos, sin, keys, values, offset):
            attn = layer.self_attn
            normalized = layer.input_layernorm(x)
            q = attn.q_norm(attn.q_proj(normalized).reshape(1, 1, attn.num_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            k = attn.k_norm(attn.k_proj(normalized).reshape(1, 1, attn.num_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            v = attn.v_proj(normalized).reshape(1, 1, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin)
            keys = mx.slice_update(keys, k, offset.reshape(1), axes=[2])
            values = mx.slice_update(values, v, offset.reshape(1), axes=[2])
            valid = (mx.arange(keys.shape[2]) <= offset)[None, None, None, :]
            attended = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale, mask=valid)
            attended = attended.transpose(0, 2, 1, 3).reshape(1, 1, -1)
            x = x + attn.o_proj(attended)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            return x, keys, values

        self.block_functions = []
        for index, layer in enumerate(model.talker.model.layers):
            def make(current, idx):
                def call(x, cos, sin, keys, values, offset):
                    self.trace_counts[str(idx)] = self.trace_counts.get(str(idx), 0) + 1
                    return block(current, x, cos, sin, keys, values, offset)
                return mx.compile(call)
            self.block_functions.append(make(layer, index))

        def step(x, state, offset):
            self.trace_counts['talker_step'] = self.trace_counts.get('talker_step', 0) + 1
            positions = mx.broadcast_to(offset.reshape(1, 1, 1), (3, 1, 1))
            cos, sin = model.talker.model.rotary_emb(x, positions)
            updated = []
            for layer, (keys, values) in zip(model.talker.model.layers, state):
                x, keys, values = block(layer, x, cos, sin, keys, values, offset)
                updated.append((keys, values))
            hidden = model.talker.model.norm(x)
            return model.talker.codec_head(hidden), hidden, updated
        self.step = mx.compile(step)

    def __call__(self, embeds, cache):
        import mlx.core as mx
        if len(cache) != len(self.model.talker.model.layers):
            raise ValueError('Exactly one cache per Talker layer is required')
        offset = cache[0].offset
        if embeds.shape[:2] != (1, 1) or cache[0].keys is None or offset >= cache[0].keys.shape[2]:
            self.native_calls += 1
            return self.model.talker(embeds, cache=cache)
        if any(c.offset != offset or c.keys.shape[2] <= offset for c in cache):
            raise ValueError('Talker cache state is inconsistent across layers')
        offset_array = mx.array(offset, dtype=mx.int32)
        if self.scope == 'block':
            positions = mx.broadcast_to(offset_array.reshape(1, 1, 1), (3, 1, 1))
            cos, sin = self.model.talker.model.rotary_emb(embeds, positions)
            hidden = embeds
            state = []
            for fn, c in zip(self.block_functions, cache):
                hidden, keys, values = fn(hidden, cos, sin, c.keys, c.values, offset_array)
                state.append((keys, values))
            hidden = self.model.talker.model.norm(hidden)
            logits = self.model.talker.codec_head(hidden)
        else:
            logits, hidden, state = self.step(embeds, [(c.keys, c.values) for c in cache], offset_array)
        for c, (keys, values) in zip(cache, state):
            c.keys, c.values, c.offset = keys, values, offset + 1
        self.compiled_calls += 1
        return logits, hidden


class CompiledFrame:
    """Whole hot codec-frame graph: Talker, sampling,15 predictor steps, KV.

    Native prefill/cache growth stays explicit. EOS is returned to the host;
    speculative predictor work on the final EOS frame is timed and discarded.
    """
    def __init__(self, model, settings, *, teacher=False):
        import mlx.core as mx
        from enginetailor.models.qwen3_tts.mlx.kernels import build_compiled_predictor
        self.model = model
        self.talker = CompiledTalker(model, 'talker')
        predictor = build_compiled_predictor(model, settings, teacher=teacher)
        self.trace_count = 0
        self.compiled_calls = 0
        self.seen = None
        cfg = model.config.talker_config

        def step(embeds, pad, state, offset, seen, allow_eos, forced):
            self.trace_count += 1
            logits, hidden, updated = self.talker.step(embeds, state, offset)
            if teacher:
                token = forced[0].reshape(1, 1)
            else:
                scores = logits[:, -1, :].astype(mx.float32)
                penalized = mx.where(scores < 0, scores * settings['repetition_penalty'], scores / settings['repetition_penalty'])
                scores = mx.where(seen[None, :], penalized, scores)
                positions = mx.arange(cfg.vocab_size)
                invalid = ((positions >= cfg.vocab_size - 1024) & (positions != cfg.codec_eos_token_id)) | ((positions == cfg.codec_eos_token_id) & ~allow_eos)
                scores = mx.where(invalid[None, :], -mx.inf, scores)
                token = model._sample_token(scores[:, None, :], temperature=settings['temperature'], top_k=settings['top_k'], top_p=settings['top_p'])
            is_eos = token[0, 0] == cfg.codec_eos_token_id
            safe_forced = mx.where(is_eos, mx.zeros_like(forced), forced)
            codes, codec_embed, predictor_rows = predictor(hidden[:, -1:, :], token, safe_forced)
            seen = mx.put_along_axis(seen, token.reshape(1), mx.array(True), axis=0)
            return codes, pad + codec_embed, logits[:, -1, :].astype(mx.float32), predictor_rows, updated, seen, is_eos
        self.step = mx.compile(step, inputs=mx.random.state, outputs=mx.random.state)

    def reset_request(self):
        import mlx.core as mx
        self.seen = mx.zeros((self.model.config.talker_config.vocab_size,), dtype=mx.bool_)

    def observe_native(self, token):
        import mlx.core as mx
        self.seen = mx.put_along_axis(self.seen, token.reshape(1), mx.array(True), axis=0)

    def ready(self, embeds, cache):
        if len(cache) != len(self.model.talker.model.layers):
            raise ValueError('Exactly one cache per Talker layer is required')
        return embeds.shape[:2] == (1, 1) and all(c.keys is not None and c.offset < c.keys.shape[2] for c in cache)

    def __call__(self, embeds, pad, cache, step_index, forced):
        import mlx.core as mx
        offset = cache[0].offset
        if any(c.offset != offset for c in cache):
            raise ValueError('Talker layer offsets disagree')
        codes, embeds, logits, predictor_rows, state, seen, is_eos = self.step(
            embeds, pad, [(c.keys, c.values) for c in cache], mx.array(offset, dtype=mx.int32),
            self.seen, mx.array(step_index >= 2), forced)
        for c, (keys, values) in zip(cache, state):
            c.keys, c.values, c.offset = keys, values, offset + 1
        self.seen = seen
        self.compiled_calls += 1
        return codes, embeds, logits, predictor_rows, is_eos

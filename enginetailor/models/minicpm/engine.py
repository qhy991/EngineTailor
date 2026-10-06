"""MiniCPM5-2B selected MLX execution, session state and generation boundary.

Bring-up reuses upstream Llama with explicit Transformers BF16 cast boundaries.
Optimization workers own the candidate selection; the original remains public.
"""
from __future__ import annotations

import gc
from pathlib import Path


def _reference_order_norm(self, x):
    """Transformers Llama: cast normalized values before the weight multiply."""
    import mlx.core as mx
    f = x.astype(mx.float32)
    variance = mx.mean(mx.square(f), axis=-1, keepdims=True)
    normalized = f * mx.rsqrt(variance + self.eps)
    return self.weight * normalized.astype(x.dtype)


def _reference_order_rope(self, x, offset=0):
    """Transformers NeoX rotation with separately rounded BF16 products/add."""
    import mlx.core as mx
    dims = int(self.dims)
    positions = mx.arange(offset, offset + x.shape[-2], dtype=mx.float32)
    inv_freq = 1.0 / (float(self.base) **
                      (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    frequencies = positions[:, None] * inv_freq[None, :]
    angles = mx.concatenate((frequencies, frequencies), axis=-1)
    cos = mx.cos(angles).astype(x.dtype)[None, None, :, :]
    sin = mx.sin(angles).astype(x.dtype)[None, None, :, :]
    rotated = mx.concatenate((-x[..., dims // 2:], x[..., :dims // 2]), axis=-1)
    return x * cos + rotated * sin


def _private_call(instance, function):
    # Instance-owned subclasses avoid changing upstream behavior in other engines.
    instance.__class__ = type("MiniCPM" + type(instance).__name__,
                              (type(instance),), {"__call__": function})


def _install_reference_boundaries(model):
    _private_call(model.model.norm, _reference_order_norm)
    for layer in model.layers:
        _private_call(layer.input_layernorm, _reference_order_norm)
        _private_call(layer.post_attention_layernorm, _reference_order_norm)
        _private_call(layer.self_attn.rope, _reference_order_rope)


class Session:
    def __init__(self, engine):
        from mlx_lm.models.cache import make_prompt_cache
        self.engine = engine
        self.cache = make_prompt_cache(engine.model)
        self.offset = 0

    def prefill_top1(self, prompt_ids):
        if self.offset or not prompt_ids:
            raise ValueError("prefill requires a fresh session and a nonempty prompt")
        return self._step(prompt_ids)

    def decode_top1(self, token):
        if not self.offset:
            raise ValueError("decode requires prefill")
        return self._step([int(token)])

    def _step(self, tokens):
        mx = self.engine.mx
        logits = self.engine.model(mx.array([tokens], dtype=mx.int32), cache=self.cache)
        top = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(top, [item.state for item in self.cache])
        self.offset += len(tokens)
        return int(top.item())


class Engine:
    """VERDICT: candidate selects explicit-state decode with packed residual/norm.

    One BF16 native output keeps both rounded residual and normalized consumers.
    The original public selection and fresh last-row prefill head remain; source
    admission needs the registered exact-commit quality and both timing sets.

    Public explicitly selects the unchanged original, including after cleanup.
    Fresh B1 prefill retains every decoder position and all42 native KV pairs.
    Final quality and paired timing disposition is bound to this commit in RESULT.
    """

    def __init__(self, snapshot_path: str | Path, variant: str = "candidate"):
        if variant not in {"public", "candidate"}:
            raise ValueError("expected public or candidate selection")
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from mlx.utils import tree_flatten
        self.mx = mx
        self.variant = variant
        self.model, config = load_model(Path(snapshot_path), lazy=False)
        if (config.get("model_type"), config.get("hidden_size"),
                config.get("num_hidden_layers"), config.get("vocab_size")) != (
                    "llama", 2048, 42, 130560):
            raise ValueError("expected MiniCPM5-2B geometry")
        self.weight_dtypes = {str(v.dtype).split(".")[-1]
                              for _, v in tree_flatten(self.model.parameters())}
        if self.weight_dtypes != {"bfloat16"}:
            raise ValueError(f"BF16 weights required: {self.weight_dtypes}")
        _install_reference_boundaries(self.model)
        mx.eval(self.model.parameters())
        mx.synchronize()
        self.local_seams = None
        if variant == "candidate":
            from .candidate import LocalSeams
            self.local_seams = LocalSeams(self)
        # VERDICT: public retains the original cast ordering as rollback;
        # candidate keeps full-step decode and bounds the fresh prefill head.

    def new_session(self):
        return Session(self)

    def synchronize(self):
        self.mx.synchronize()

    def close(self):
        if self.local_seams is not None:
            self.local_seams.close()
            self.local_seams = None
        self.model = None
        gc.collect()
        self.mx.synchronize()
        self.mx.clear_cache()

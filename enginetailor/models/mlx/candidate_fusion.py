"""MLX fusion candidate with oracle-ordered seams and token-only lookahead.

VERDICT: pending the M4 context task's registered bench and quality gates.
The single-pass seams match all 1,014 captured real seam calls bit for bit.
The token-only generator is reused from the prior measured scheduling trial;
its former mx.fast seams failed semantic review and are replaced here.
ENGINETAILOR_FUSION_PARITY_KERNELS=0 selects compiled parity seams for the
task's reference screen. Both paths preserve the same oracle arithmetic.
ENGINETAILOR_FUSION_QK=0 restores the dispatch-base separate Q/K seams.
The joint TG32 Q/K path is an unqualified experiment until the context-tier
paired benchmark, gate and semantic review admit this exact source.
"""

from __future__ import annotations

import os
from typing import Any, Callable

CANDIDATE_VARIANT = "fusion"


def _prefill_logits(session, prompt_ids):
    """VERDICT: 4096-token schedule pending the registered screen against C."""
    ids = [int(token) for token in prompt_ids]
    pos = 0
    while len(ids) - pos > 1:
        count = min(4096, len(ids) - pos - 1)
        session._call(ids[pos : pos + count])
        session.mx.eval(session._cache_state())
        session.mx.clear_cache()
        pos += count
    return session._call(ids[pos:])


def generate_tokens(runner, prompt_ids, max_tokens):
    """Yield greedy tokens with request-owned KV and one token of lookahead.

    VERDICT: M4 screening TPOT 15.904/19.813/34.959 ->
    14.730/18.797/33.700 ms at 1K/4K/16K, with all 128 tokens exact in
    18 paired requests. The registered benchmark, gate and semantic review
    in RESULT.md determine acceptance; screening alone does not qualify it.
    Prefill uses 4096-token cache-only chunks. Decode evaluates token dependencies
    only; evaluating separate KV views can prevent backing-buffer donation.
    Request KV pre-sizing is unqualified until the composed r3 screen and gate.
    Allocation stays inside TTFT; upstream updates still expose only written rows.
    """
    if max_tokens <= 0:
        return
    mx = runner.mx
    session = runner.new_session()
    args = runner.model.args
    for cache in session.cache:
        capacity = ((len(prompt_ids) + max_tokens + cache.step - 1) // cache.step) * cache.step
        shape = (1, args.num_key_value_heads, capacity, args.head_dim)
        cache.keys = mx.zeros(shape, dtype=mx.bfloat16)
        cache.values = mx.zeros(shape, dtype=mx.bfloat16)
        cache.offset = 0
    token = mx.argmax(_prefill_logits(session, prompt_ids), axis=-1)
    mx.async_eval(token)
    yield int(token.item())
    if max_tokens == 1:
        return

    for index in range(1, max_tokens):
        logits = runner.model(token.reshape(1, 1), cache=session.cache)
        following = mx.argmax(logits[0, -1, :], axis=-1)
        mx.async_eval(following)
        session.tokens_seen += 1
        if index > 1:
            yield int(token.item())
        token = following
    yield int(token.item())


def _norm_instances(model: Any) -> list[Any]:
    """The exact RMSNorm instances the accepted-public base patches.

    Mirrors ``MlxRunner._install_builtin_variant`` so this candidate overrides
    the same instances (final norm + per-layer input/post/q/k norms) rather than
    a different set.
    """

    norms = [model.model.norm]
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the accepted-public base patches."""

    return [layer.self_attn.rope for layer in model.layers]


def _attention_dispatch(original):
    """VERDICT: exact Q/K fusion pending the registered context-tier screen.

    Unsupported calls retain the installed parity seams and original cache path.
    """
    import mlx.core as mx
    from mlx_lm.models.qwen3 import scaled_dot_product_attention
    from .fusion_kernels import parity_qk_norm_rope

    def call(self, x, mask=None, cache=None):
        if (x.dtype != mx.bfloat16 or x.shape[0] != 1
                or not 1 <= x.shape[1] <= 4096 or cache is None
                or self.n_heads != 16 or self.n_kv_heads != 8
                or self.q_norm.weight.shape != (128,)
                or self.k_norm.weight.shape != (128,)
                or self.q_norm.eps != self.k_norm.eps or self.rope.dims != 128):
            return original(self, x, mask, cache)
        length = x.shape[1]
        queries = self.q_proj(x).reshape(1, length, 16, 128)
        keys = self.k_proj(x).reshape(1, length, 8, 128)
        values = self.v_proj(x).reshape(1, length, 8, 128).transpose(0, 2, 1, 3)
        queries, keys = parity_qk_norm_rope(self, queries, keys, cache.offset)
        keys, values = cache.update_and_fetch(keys, values)
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask,
        )
        return self.o_proj(output.transpose(0, 2, 1, 3).reshape(1, length, -1))

    return call


def install(runner) -> Callable[[], None]:
    """Install per-instance parity seams; the runner owns class restoration."""
    from .fusion_kernels import parity_rmsnorm, parity_rope
    from .runner import _compiled_weight_rmsnorm, _compiled_table_rope

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("fusion candidate requires a Qwen3 model with layers")
    norms = _norm_instances(model)
    ropes = _rope_instances(model)
    kernels = os.environ.get("ENGINETAILOR_FUSION_PARITY_KERNELS", "1") != "0"
    norm_call = parity_rmsnorm if kernels else _compiled_weight_rmsnorm
    rope_call = parity_rope if kernels else _compiled_table_rope
    for norm in norms:
        runner.install_private_call(norm, norm_call, "fusion_norm")
    for rope in ropes:
        runner.install_private_call(rope, rope_call, "fusion_rope")
    if kernels and os.environ.get("ENGINETAILOR_FUSION_QK", "1") != "0":
        for layer in model.layers:
            attention = layer.self_attn
            runner.install_private_call(
                attention, _attention_dispatch(type(attention).__call__), "fusion_qk",
            )

    def cleanup() -> None:
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            for name in ("_enginetailor_norm_weight_fp32", "_enginetailor_compiled_norm"):
                if hasattr(norm, name):
                    delattr(norm, name)

    return cleanup

"""MLX ``fusion``: fused ``mx.fast`` norm/RoPE seams with the compiled
explicit-state decoder-block install OFF by default (no pipelined generator).

VERDICT (seams + blocks-off; the configuration this lane lands; see RESULT.md)
----------------------------------------------------------------------------
Four candidates stopped on the unchanged 1K TTFT guard.  The seams-only lane
measured the carrier: the inherited compiled decoder-block *install* adds a
stochastic ~+200 ms to candidate 1K prefill visits; the ``mx.fast`` seams are
1K-TTFT-neutral (op probe: 44.28 ms faster per 1K prefill) and the
``generate_tokens`` lookahead a further measured TTFT cost.  This lane keeps
only the two fast-path levers that pay:

* The two oracle-alignment seams (FP32-weight RMSNorm, explicit BF16 RoPE) are
  replaced by ``mx.fast.rms_norm`` and ``mx.fast.rope``, with the decode
  position passed in as a graph input.
* The compiled decoder-block install defaults to **OFF**
  (``ENGINETAILOR_FUSION_BLOCKS=0`` semantics); the eager accepted block is the
  default path.  ``ENGINETAILOR_FUSION_BLOCKS=1`` opts back in for debugging.
* The one-token ``generate_tokens`` lookahead stays **removed**, so the bench
  times the trusted session loop.

Numerics: both fused primitives compute the same written formula with a
different cast placement than the frozen oracle (the oracle multiplied the
RMSNorm weight in FP32 and rounded cos/sin to BF16).  They are *not*
bit-identical to the oracle seams -- that is the deliberate trade this lane
makes, and the registered real-question gate is the accept authority.  The
(now opt-in) fused decoder block keeps the M4 audited boundary: it takes
current hidden/full KV/index arrays and returns hidden plus full updated KV,
only for B1/L1/BF16/native-KVCache/None-mask calls with capacity; every other
shape, mask, cache state or dtype uses the captured accepted block.

RESULT.md and runs/m1pro-seams-blocksoff bind the final committed-source gate,
the registered paired bench and the raw samples.
"""

from __future__ import annotations

import os
from typing import Any, Callable

CANDIDATE_VARIANT = "fusion"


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


def _fast_rmsnorm(self, x):
    """``mx.fast.rms_norm`` with the instance's BF16 weight and eps.

    VERDICT: selected by the registered gate (RESULT.md).  One fused kernel
    replaces the oracle's FP32-cast/reduce/rsqrt/FP32-weight-multiply chain; the
    weight is multiplied after the normalized activation is rounded to BF16,
    which is the stock MLX cast order and *not* bit-equal to the oracle seam.
    """

    import mlx.core as mx

    return mx.fast.rms_norm(x, self.weight, float(self.eps))


def _fast_rope(self, x, offset=0):
    """``mx.fast.rope`` with the instance's dims/base/scale at ``offset``.

    VERDICT: selected by the registered gate (RESULT.md).  The kernel builds
    cos/sin in FP32 and applies the rotation in FP32 accumulation, where the
    oracle seam rounded cos/sin to BF16 first; offsets and frequency layout are
    identical (non-traditional NeoX rotation on the last ``dims`` elements).
    """

    import mlx.core as mx

    dims = int(self.dims)
    rotated = mx.fast.rope(
        x[..., :dims],
        dims,
        traditional=False,
        base=float(self.base),
        scale=float(self.scale),
        offset=int(offset),
    )
    if x.shape[-1] == dims:
        return rotated

    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _decoder_block_body(heads, kv_heads, dims, norm_eps, attn_scale,
                        rope_base, rope_scale):
    """Compile a pure decoder block with complete explicit array state.

    VERDICT: ENABLE, inherited M4 block boundary (2.095172% median paired
    synchronized gain there) plus the M1 Pro ``mx.fast`` norm/RoPE seams.  The
    decode position arrives as an ``int32`` graph input, so both the KV slice
    update and the RoPE kernel stay inside one trace per model.
    """
    import mlx.core as mx
    from mlx_lm.models.activations import swiglu

    input_eps, q_eps, k_eps, post_eps = norm_eps

    def body(x, keys, values, index, ni, nq, nk, np,
             wq, wk, wv, wo, wg, wu, wd):
        n = mx.fast.rms_norm(x, ni, input_eps)
        q = mx.fast.rms_norm((n @ wq.T).reshape(1, 1, heads, dims), nq, q_eps)
        k = mx.fast.rms_norm((n @ wk.T).reshape(1, 1, kv_heads, dims), nk, k_eps)
        q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        v = (n @ wv.T).reshape(1, 1, kv_heads, dims).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, dims, traditional=False, base=rope_base,
                         scale=rope_scale, offset=index)
        k = mx.fast.rope(k, dims, traditional=False, base=rope_base,
                         scale=rope_scale, offset=index)
        keys = mx.slice_update(keys, k, index, axes=(2,))
        values = mx.slice_update(values, v, index, axes=(2,))
        mask = (mx.arange(keys.shape[2]) <= index[0]).reshape(1, 1, 1, -1)
        y = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn_scale,
                                                mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(1, 1, -1) @ wo.T
        h = x + y
        n = mx.fast.rms_norm(h, np, post_eps)
        return h + swiglu(n @ wg.T, n @ wu.T) @ wd.T, keys, values

    return mx.compile(body)


def _decoder_block_call(compiled, fallback, hidden, kv_heads, dims):
    """Publish returned KV state on the request's native cache instance.

    VERDICT: ENABLE for B1/L1/BF16/None-mask; all allocation, growth, prefill,
    absent/alternate caches and masks use the accepted fallback.  The callable
    retains no request cache, index or moving table row.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    def call(self, x, mask=None, cache=None):
        if (x.shape != (1, 1, hidden) or x.dtype != mx.bfloat16
                or mask is not None or type(cache) is not KVCache
                or cache.keys is None or cache.values is None):
            return fallback(self, x, mask, cache)
        offset = cache.offset
        capacity = cache.keys.shape[2]
        if (not 0 <= offset < capacity
                or cache.keys.shape != (1, kv_heads, capacity, dims)
                or cache.values.shape != cache.keys.shape
                or cache.keys.dtype != x.dtype or cache.values.dtype != x.dtype):
            return fallback(self, x, mask, cache)
        a = self.self_attn
        y, keys, values = compiled(
            x, cache.keys, cache.values, mx.array([offset], mx.int32),
            self.input_layernorm.weight,
            a.q_norm.weight,
            a.k_norm.weight,
            self.post_attention_layernorm.weight,
            a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, a.o_proj.weight,
            self.mlp.gate_proj.weight, self.mlp.up_proj.weight,
            self.mlp.down_proj.weight,
        )
        cache.keys, cache.values = keys, values
        cache.offset = offset + 1
        return y

    return call


def install(runner) -> Callable[[], None]:
    """Install the fused norm/RoPE seams and, only when opted in, decoder blocks.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass that the runner restores on close (no global class patch --
    ``global_class_patch_allowed`` is False).  Decoder blocks share pure
    compiled bodies for identical constants and pass their own arrays/weights
    explicitly.  Returns a cleanup that drops the per-instance memo caches; the
    class restores are owned by the runner's restore stack.
    """

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("fusion candidate requires a Qwen3 model with layers")

    ropes = _rope_instances(model)
    norms = _norm_instances(model)

    for rope in ropes:
        runner.install_private_call(rope, _fast_rope, "fusion_rope")
    for norm in norms:
        runner.install_private_call(norm, _fast_rmsnorm, "fusion_norm")

    bodies = {}
    # VERDICT: the compiled decoder-block install is OFF by default (2026-10-24;
    # see RESULT.md).  It is the measured 1K TTFT carrier on the M1 Pro (the
    # seams-only candidate failed the registered TTFT guard only with it
    # installed; blocks-off was +5.04 % faster at 1K with TPOT admitted).  The
    # env override is kept for debugging only.
    blocks_enabled = os.environ.get("ENGINETAILOR_FUSION_BLOCKS", "0") != "0"
    for layer in model.layers:
        a = layer.self_attn
        block_norms = (layer.input_layernorm, a.q_norm, a.k_norm,
                       layer.post_attention_layernorm)
        constants = (a.n_heads, a.n_kv_heads, int(a.rope.dims),
                     tuple(float(n.eps) for n in block_norms), float(a.scale),
                     float(a.rope.base), float(a.rope.scale))
        if constants not in bodies:
            bodies[constants] = _decoder_block_body(*constants)
        if not blocks_enabled:
            continue
        call = _decoder_block_call(bodies[constants], type(layer).__call__,
                                   layer.hidden_size, a.n_kv_heads, int(a.rope.dims))
        runner.install_private_call(layer, call, "fusion_decoder_block")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the inherited seam
        # memo caches so any reused component instance rebuilds them cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")

    return cleanup

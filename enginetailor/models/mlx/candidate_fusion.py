"""External MLX ``fusion`` candidate: compile the memoized parity seams.

Reuse the runner's order-preserving RMSNorm and RoPE compiled bodies on the
same per-instance seams as dispatch-base fusion. The FP32 norm weight memo and
bucketed RoPE table owner remain unchanged; the moving offset is sliced outside
the compiled rotation. Gate/up and QKV projections retain their existing calls.

Hypothesis: compiling the explicit parity arithmetic reduces graph building
and command submission on synchronized BF16 B1/P512/O128 M4 decode, giving
positive gain in every alternating paired block and >=1% median paired gain.
The unchanged bilingual gate and original-output review decide correctness.

VERDICT (ENABLE: stable synchronized decode gain on M4)
------------------------------------------------------
Five alternating AB/BA blocks give positive gains of 6.110%, 3.051%, 4.325%,
3.679% and 3.239%: median paired gain 3.679%, above the 1% engineering anchor
and below the optional 5% WIN bar. Median arm medians are 17.805467 -> 17.058541
ms/token. The registered bilingual gate preserves 220/222 (99.10%), Chinese
108/109 and English 112/113 in every arm; the corrupted control is convicted
at 0/222. Peak gate memory is 1,694,527,572 -> 1,798,520,916 bytes.
Selection stays in the explicitly requested ``fusion`` slot because this
synchronized latency consumer benefits without changing parity arithmetic.
The cached calls in dispatch base 2187626 are its rollback. This is not an
asynchronous product-path claim. Integration also requires the source-bound
original-output review in runs/m4-compile-parity-seams/; RESULT.md binds the
final qualification and review. This reuses the existing compiled bodies and
install-time bit-identity assertion, with no projection or quantization change.
"""

from __future__ import annotations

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


def install(runner) -> Callable[[], None]:
    """Install the compiled RoPE/RMSNorm seams on ``runner``'s own instances.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass that the runner restores on close (no global class patch --
    ``global_class_patch_allowed`` is False).  The reused calls fully replace the
    base oracle ``__call__`` with the order-preserving compiled form. Returns a
    cleanup that drops the per-instance memo caches; the class restores are owned
    by the runner's restore stack.
    """

    from enginetailor.models.mlx.runner import (
        _assert_order_preserving,
        _compiled_table_rope,
        _compiled_weight_rmsnorm,
    )

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("fusion candidate requires a Qwen3 model with layers")

    ropes = _rope_instances(model)
    norms = _norm_instances(model)
    _assert_order_preserving(norms, ropes)

    for rope in ropes:
        runner.install_private_call(rope, _compiled_table_rope, "fusion_rope")
    for norm in norms:
        runner.install_private_call(norm, _compiled_weight_rmsnorm, "fusion_norm")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches so any reused component instance rebuilds them cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_compiled_norm"):
                delattr(norm, "_enginetailor_compiled_norm")
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")

    return cleanup

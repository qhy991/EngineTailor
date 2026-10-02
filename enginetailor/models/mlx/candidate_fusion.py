"""External MLX performance candidate: the ``fusion`` host-dispatch lane.

``CANDIDATE_VARIANT = "fusion"``.  Registered in
:data:`enginetailor.models.mlx.runner.EXTERNAL_MLX_CANDIDATE_MODULES`; absent on ``main`` by
design.  This module installs a bit-exact, per-token primitive-count reduction
on top of the accepted-public oracle-ordered RMSNorm+RoPE base, into the *same
model instance* that the public ``mlx_lm.generate.generate_step`` product path
drives.  Both A/B arms run through that one public ``generate_step``; arm A is
the accepted ``public`` variant (oracle norm/rope, recomputed per call) and arm
B is this candidate (the same seams, memoized).

Hypothesis under test
---------------------
The accepted-public parity seams replaced MLX's fused ``mx.fast.rope`` /
``mx.fast.rms_norm`` with explicit op chains to match the frozen oracle's cast
and rotate ordering (``recipes/cross-backend-norm-rope-cast-parity.md``).  That
is correct, but the explicit NeoX RoPE re-derives the position-only
``arange/inv_freq/outer-product/concat/cos/sin`` on all 56 rope calls per model
call (7,168 rebuilds per 128-token request), and the explicit RMSNorm re-casts
its frozen weight to FP32 on all 113 norm calls per model call -- pure
host-dispatch overhead when the decode step is dispatch-bound.

On the *synchronized* ``MlxRunner`` path this composition already won -6.310% at
an identical gate (``recipes/parity-seam-table-memoization.md``; the built-in
``cached-norm-rope`` variant, which cannot be measured on the product benchmark
because the stock bench installs no variant).  The 79.8% host/control share that
made it win was measured only on that synchronized path.  The open question this
candidate answers is whether the primitive-count reduction *transfers to the
product path*, where ``generate_step`` pipelines host dispatch under
``mx.async_eval`` -- or whether async_eval overlaps the freed dispatch, hiding
it (``PRODUCT_HOST_DISPATCH_HIDDEN``).  A clean sub-5% result is the substantive
finding, not a failure.

VERDICT (STOP: host_contention -- kept for re-scoring)
------------------------------------------------------
The mechanism is correct and installed: ``enginetailor.models.mlx.gate --candidate-variant
fusion`` PASSed with counts *identical* to accepted-public (teacher-forced
126/128, sequential B4 63/64, split-prefill 2/2, Paris) and the negative control
was convicted (0/128, 0/64) -- bit-exact at the gate.  On the synchronized
adapter path the reduction moved decode -5.40% (18.488 vs 19.544 ms/token,
back-to-back gate timing today).  A stable *unquiesced* product-A/B dry-run
showed ~4.7% (median paired-block B/A 0.9530; blocks 0.9482-0.9548), i.e. the
reduction transfers only *partially* to ``generate_step`` because its
``mx.async_eval`` one-token lookahead overlaps ~0.7pp of the freed host
dispatch.  But the authoritative quiescent sidecar admitted 0/30 calibration
windows (foreign-CPU + swap pressure from co-resident owner apps; not on this
worker to kill), so NO ``MEASURED_PRODUCT_AB`` exists and no WIN/HIDDEN verdict
can be claimed.  Kept default-OFF (external candidate, absent on ``main``).
REOPEN by re-running the exact ``fusion`` sidecar on a quiescent host: the
dry-run signal predicts ``PRODUCT_HOST_DISPATCH_HIDDEN`` (~4.7% < 5%), but only a
quiescent window can decide WIN(>=5%) vs HIDDEN(<5%).

Numerics
--------
The installed calls are the trusted runner's own verified, bit-exact
``_cached_table_rope`` and ``_cached_weight_rmsnorm`` -- reused, never
reimplemented -- so this lane introduces no new numerics of its own.  Row ``p``
of the cached RoPE table is the same FP32 ``p * scale * inv_freq`` the per-call
form computes for ``arange(offset, offset+L)``, so ``[offset:offset+L]``
reproduces it value-for-value; the FP32 weight cast is hoisted once per norm.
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
    """Install the memoized RoPE/RMSNorm seams on ``runner``'s own instances.

    Uses ``runner.install_private_call`` so each patch is a per-instance dynamic
    subclass that the runner restores on close (no global class patch --
    ``global_class_patch_allowed`` is False).  The reused calls fully replace the
    base oracle ``__call__`` with the bit-identical memoized form.  Returns a
    cleanup that drops the per-instance memo caches; the class restores are owned
    by the runner's restore stack.
    """

    from enginetailor.models.mlx.runner import _cached_table_rope, _cached_weight_rmsnorm

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("fusion candidate requires a Qwen3 model with layers")

    ropes = _rope_instances(model)
    norms = _norm_instances(model)

    for rope in ropes:
        runner.install_private_call(rope, _cached_table_rope, "fusion_rope")
    for norm in norms:
        runner.install_private_call(norm, _cached_weight_rmsnorm, "fusion_norm")

    def cleanup() -> None:
        # The runner restores the private subclasses; drop the per-instance memo
        # caches so any reused component instance rebuilds them cleanly.
        for rope in ropes:
            if hasattr(rope, "_enginetailor_rope_tables"):
                delattr(rope, "_enginetailor_rope_tables")
        for norm in norms:
            if hasattr(norm, "_enginetailor_norm_weight_fp32"):
                delattr(norm, "_enginetailor_norm_weight_fp32")

    return cleanup


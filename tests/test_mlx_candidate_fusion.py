"""Focused tests for the ``fusion`` external MLX candidate lane.

Three tiers: a weight-free structural test of the install/cleanup contract that
always runs, an MLX-guarded contract test of the ``mx.fast`` norm/RoPE seams
(they are deliberately *not* bit-equal to the oracle seams -- the registered
gate is the accept authority), and the seams-only split contract: this variant
must NOT export ``generate_tokens``, so the bench times the trusted session loop
instead of the lookahead generator, and must leave the compiled decoder-block
install OFF by default (it is the measured 1K TTFT carrier; the env override is
a debugging switch only).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_fusion as fusion
from enginetailor.models.mlx.runner import EXTERNAL_MLX_CANDIDATE_MODULES


def _fake_model(n_layers: int = 2):
    """A structural stand-in with the mlx-lm Qwen3 component graph."""

    layers = []
    for i in range(n_layers):
        attn = SimpleNamespace(
            n_heads=16,
            n_kv_heads=8,
            scale=128 ** -0.5,
            q_norm=SimpleNamespace(_tag=f"q_norm{i}", eps=1e-6),
            k_norm=SimpleNamespace(_tag=f"k_norm{i}", eps=1e-6),
            rope=SimpleNamespace(_tag=f"rope{i}", dims=128, base=1_000_000.0, scale=1.0),
        )
        layers.append(
            SimpleNamespace(
                hidden_size=1024,
                input_layernorm=SimpleNamespace(_tag=f"in{i}", eps=1e-6),
                post_attention_layernorm=SimpleNamespace(_tag=f"post{i}", eps=1e-6),
                self_attn=attn,
            )
        )
    return SimpleNamespace(model=SimpleNamespace(norm=SimpleNamespace(_tag="final")), layers=layers)


class _RecordingRunner:
    """Records ``install_private_call`` without mutating any class."""

    def __init__(self, model):
        self.model = model
        self.calls: list[tuple] = []

    def install_private_call(self, instance, call, label):
        self.calls.append((instance, call, label))


def test_candidate_variant_matches_registry():
    assert fusion.CANDIDATE_VARIANT == "fusion"
    assert EXTERNAL_MLX_CANDIDATE_MODULES[fusion.CANDIDATE_VARIANT] == (
        "enginetailor.models.mlx.candidate_fusion"
    )


def test_install_patches_exact_instance_set_and_returns_cleanup(monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_FUSION_BLOCKS", raising=False)
    n_layers = 2
    model = _fake_model(n_layers)
    runner = _RecordingRunner(model)

    cleanup = fusion.install(runner)
    assert callable(cleanup)

    ropes = fusion._rope_instances(model)
    norms = fusion._norm_instances(model)
    # final norm + input/post/q/k per layer.
    assert len(norms) == 1 + 4 * n_layers
    assert len(ropes) == n_layers

    rope_calls = [c for c in runner.calls if c[2] == "fusion_rope"]
    norm_calls = [c for c in runner.calls if c[2] == "fusion_norm"]

    assert {id(c[0]) for c in rope_calls} == {id(r) for r in ropes}
    assert {id(c[0]) for c in norm_calls} == {id(n) for n in norms}
    assert all(c[1] is fusion._fast_rope for c in rope_calls)
    assert all(c[1] is fusion._fast_rmsnorm for c in norm_calls)
    # The compiled decoder-block install is OFF by default: it is the measured
    # 1K TTFT carrier on the M1 Pro, so no layer gets a private block call.
    blocks = [c for c in runner.calls if c[2] == "fusion_decoder_block"]
    assert blocks == []


def test_install_compiles_decoder_blocks_only_when_opted_in(monkeypatch):
    """The env override survives for debugging; the default does not use it."""

    n_layers = 2
    monkeypatch.setenv("ENGINETAILOR_FUSION_BLOCKS", "1")
    runner = _RecordingRunner(_fake_model(n_layers))
    fusion.install(runner)
    blocks = [c for c in runner.calls if c[2] == "fusion_decoder_block"]
    assert len(blocks) == n_layers

    monkeypatch.setenv("ENGINETAILOR_FUSION_BLOCKS", "0")
    runner = _RecordingRunner(_fake_model(n_layers))
    fusion.install(runner)
    assert [c for c in runner.calls if c[2] == "fusion_decoder_block"] == []


def test_cleanup_drops_only_the_memo_caches():
    model = _fake_model(1)
    runner = _RecordingRunner(model)
    cleanup = fusion.install(runner)

    rope = fusion._rope_instances(model)[0]
    norm = fusion._norm_instances(model)[0]
    rope._enginetailor_rope_tables = ("sentinel",)
    norm._enginetailor_norm_weight_fp32 = "sentinel"
    norm._enginetailor_compiled_norm = ("sentinel",)
    rope.keep = 1
    norm.keep = 1

    cleanup()

    assert not hasattr(rope, "_enginetailor_rope_tables")
    assert not hasattr(norm, "_enginetailor_norm_weight_fp32")
    assert not hasattr(norm, "_enginetailor_compiled_norm")
    # cleanup restores nothing else; unrelated attributes survive.
    assert rope.keep == 1 and norm.keep == 1
    # idempotent: a second cleanup on already-clean instances does not raise.
    cleanup()


def test_install_rejects_a_model_without_layers():
    runner = _RecordingRunner(SimpleNamespace(layers=[]))
    with pytest.raises(ValueError):
        fusion.install(runner)


def test_fast_seams_delegate_to_the_fused_primitives():
    """The seams call exactly the fused primitives with the instance constants."""

    mx = pytest.importorskip("mlx.core")

    dims = 128
    rope = SimpleNamespace(dims=dims, base=1_000_000.0, scale=1.0)
    x = ((mx.arange(2 * 5 * dims, dtype=mx.float32) % 17) / 17.0 - 0.5)
    x = x.reshape(1, 2, 5, dims).astype(mx.bfloat16)
    got = fusion._fast_rope(rope, x, 7)
    want = mx.fast.rope(x, dims, traditional=False, base=1_000_000.0, scale=1.0, offset=7)
    mx.eval(got, want)
    assert mx.array_equal(
        mx.view(got, mx.uint16), mx.view(want, mx.uint16)
    ), "the seam must be the fused RoPE kernel, not an approximation of it"

    weight = ((mx.arange(dims, dtype=mx.float32) % 5) / 5.0 + 0.5).astype(mx.bfloat16)
    norm = SimpleNamespace(weight=weight, eps=1e-6)
    y = x[:, :, :1, :]
    got = fusion._fast_rmsnorm(norm, y)
    want = mx.fast.rms_norm(y, weight, 1e-6)
    mx.eval(got, want)
    assert mx.array_equal(mx.view(got, mx.uint16), mx.view(want, mx.uint16))


def test_fast_seams_are_not_the_oracle_seams():
    """Documents the deliberate cast change: the fused primitives differ from
    the oracle seams by at most one BF16 ulp, never silently equal."""

    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.runner import _oracle_ordered_rmsnorm

    dims = 128
    weight = ((mx.arange(dims, dtype=mx.float32) % 5) / 5.0 + 0.5).astype(mx.bfloat16)
    oracle = SimpleNamespace(weight=weight, eps=1e-6)
    x = ((mx.arange(dims, dtype=mx.float32) % 13) / 13.0 - 0.5)
    x = x.reshape(1, 1, dims).astype(mx.bfloat16)

    want = _oracle_ordered_rmsnorm(oracle, x)
    got = fusion._fast_rmsnorm(oracle, x)
    mx.eval(want, got)
    diff = mx.abs(got.astype(mx.float32) - want.astype(mx.float32))
    assert float(mx.max(diff).item()) <= 2 ** -7, "cast change must stay within one BF16 ulp at 1.0"


def test_the_seams_only_variant_exports_no_generate_tokens():
    """The lookahead generator is the measured 1K TTFT cost and must be gone.

    ``bench_context`` selects its engine generator with
    ``getattr(module, 'generate_tokens', None)``; absent, it times the trusted
    session loop.  Re-adding the attribute silently reinstates the TTFT cost.
    """

    assert getattr(fusion, "generate_tokens", None) is None
    assert not hasattr(fusion, "generate_tokens")

"""Fusion install, exact seam arithmetic, and token retirement contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_fusion as fusion
from enginetailor.models.mlx.runner import EXTERNAL_MLX_CANDIDATE_MODULES


class _FakeAttention(SimpleNamespace):
    def __call__(self, x, mask=None, cache=None):
        return (x, mask, cache)


def _fake_model(n_layers: int = 2):
    """A structural stand-in with the mlx-lm Qwen3 component graph."""

    layers = []
    for i in range(n_layers):
        attn = _FakeAttention(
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


@pytest.mark.device
def test_install_patches_exact_instance_set_and_returns_cleanup(monkeypatch):
    pytest.importorskip("mlx.core")
    monkeypatch.delenv("ENGINETAILOR_FUSION_PARITY_KERNELS", raising=False)
    monkeypatch.delenv("ENGINETAILOR_FUSION_QK", raising=False)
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
    from enginetailor.models.mlx.fusion_kernels import parity_rope, parity_rmsnorm
    assert all(c[1] is parity_rope for c in rope_calls)
    assert all(c[1] is parity_rmsnorm for c in norm_calls)
    blocks = [c for c in runner.calls if c[2] == "fusion_decoder_block"]
    assert blocks == []
    assert [c[0] for c in runner.calls if c[2] == "fusion_qk"] == [
        layer.self_attn for layer in model.layers
    ]


def test_qk_rollback_keeps_base_seams(monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_FUSION_QK", "0")
    runner = _RecordingRunner(_fake_model(2))
    fusion.install(runner)
    assert len(runner.calls) == 11
    assert all(label != "fusion_qk" for _, _, label in runner.calls)


@pytest.mark.parametrize("length,offset", [(1, 1023), (1, 4096), (1, 16384),
                                          (511, 512), (1023, 0), (4095, 0), (4096, 8192)])
@pytest.mark.device
def test_joint_qk_matches_separate_parity_bits(length, offset):
    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.fusion_kernels import (
        parity_qk_norm_rope, parity_rmsnorm, parity_rope,
    )
    mx.random.seed(11)
    attn = _fake_model(1).layers[0].self_attn
    attn.q_norm.weight = mx.random.normal((128,)).astype(mx.bfloat16)
    attn.k_norm.weight = mx.random.normal((128,)).astype(mx.bfloat16)
    q = mx.random.normal((1, length, 16, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, length, 8, 128)).astype(mx.bfloat16)
    actual = parity_qk_norm_rope(attn, q, k, offset)
    expected = [parity_rope(attn.rope, parity_rmsnorm(norm, x).transpose(0, 2, 1, 3), offset)
                for norm, x in ((attn.q_norm, q), (attn.k_norm, k))]
    for a, b in zip(actual, expected):
        assert mx.array_equal(mx.view(a, mx.uint16), mx.view(b, mx.uint16)).item()


@pytest.mark.parametrize("shape,dtype,cache", [((2, 1, 1024), "bfloat16", True),
                                              ((1, 1, 1024), "float32", True),
                                              ((1, 1, 1024), "bfloat16", False)])
@pytest.mark.device
def test_attention_falls_back_on_ineligible_state(shape, dtype, cache):
    mx = pytest.importorskip("mlx.core")
    attention = _fake_model(1).layers[0].self_attn
    call = fusion._attention_dispatch(_FakeAttention.__call__)
    x = mx.zeros(shape, dtype=getattr(mx, dtype))
    state = object() if cache else None
    mask = object()
    actual = call(attention, x, mask, state)
    assert actual[0] is x and actual[1] is mask and actual[2] is state


def test_compiled_parity_rollback_installs_same_instance_set(monkeypatch):
    from enginetailor.models.mlx.runner import _compiled_table_rope, _compiled_weight_rmsnorm

    monkeypatch.setenv("ENGINETAILOR_FUSION_PARITY_KERNELS", "0")
    runner = _RecordingRunner(_fake_model(2))
    fusion.install(runner)
    assert len(runner.calls) == 11
    assert {call for _, call, _ in runner.calls} == {
        _compiled_table_rope, _compiled_weight_rmsnorm,
    }


@pytest.mark.device
def test_cleanup_drops_only_the_memo_caches():
    pytest.importorskip("mlx.core")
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


@pytest.mark.parametrize("width", [128, 1024])
@pytest.mark.parametrize("rows", [1, 2, 16, 511, 512, 1023, 2047, 2048, 4095, 4096])
@pytest.mark.device
def test_norm_matches_oracle_bits_for_single_and_multiple_rows(width, rows):
    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.fusion_kernels import parity_rmsnorm
    from enginetailor.models.mlx.runner import _oracle_ordered_rmsnorm

    mx.random.seed(42)
    x = mx.random.normal((1, rows, width)).astype(mx.bfloat16)
    weight = (mx.random.normal((width,)) * 0.2 + 1).astype(mx.bfloat16)
    norm = SimpleNamespace(weight=weight, eps=1e-6)
    actual = parity_rmsnorm(norm, x)
    expected = _oracle_ordered_rmsnorm(norm, x)
    assert mx.array_equal(mx.view(actual, mx.uint16), mx.view(expected, mx.uint16)).item()


@pytest.mark.parametrize("length,offset", [(1, 1024), (1, 4096), (1, 16384), (511, 512), (512, 0), (1023, 0), (2048, 0), (2047, 2048), (4095, 0), (4096, 8192)])
@pytest.mark.device
def test_rope_preserves_bits_and_transposed_layout(length, offset):
    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.fusion_kernels import parity_rope
    from enginetailor.models.mlx.runner import _oracle_ordered_rope

    mx.random.seed(19)
    x = mx.random.normal((1, length, 8, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rope = SimpleNamespace(dims=128, base=1_000_000.0, scale=1.0)
    actual = parity_rope(rope, x, offset)
    expected = _oracle_ordered_rope(rope, x, offset)
    assert mx.array_equal(mx.view(actual, mx.uint16), mx.view(expected, mx.uint16)).item()


@pytest.mark.device
def test_unsupported_geometry_uses_parity_fallback():
    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.fusion_kernels import parity_rmsnorm, parity_rope
    from enginetailor.models.mlx.runner import _oracle_ordered_rmsnorm, _oracle_ordered_rope

    x = (mx.arange(96, dtype=mx.float32) / 97).reshape(1, 1, 1, 96).astype(mx.bfloat16)
    norm = SimpleNamespace(weight=mx.ones((96,), dtype=mx.bfloat16), eps=1e-6)
    assert mx.array_equal(parity_rmsnorm(norm, x), _oracle_ordered_rmsnorm(norm, x)).item()
    rope = SimpleNamespace(dims=64, base=1_000_000.0, scale=1.0)
    assert mx.array_equal(parity_rope(rope, x, 7), _oracle_ordered_rope(rope, x, 7)).item()


@pytest.mark.parametrize("limit", [-1, 0, 1, 2, 5])
def test_generator_submission_and_retirement_order(limit, monkeypatch):
    events = []

    class Token:
        def __init__(self, value):
            self.value = value

        def reshape(self, *shape):
            assert shape == (1, 1)
            return self

        def __getitem__(self, key):
            return self

        def item(self):
            events.append(("read", self.value))
            return self.value

    caches = [SimpleNamespace(step=256, keys=None, values=None, offset=0) for _ in range(2)]
    session = SimpleNamespace(cache=caches, tokens_seen=3)

    def prefill(ids):
        assert ids == [4, 2, 9]
        events.append(("prefill", 0))
        return Token(0)

    def model(token, *, cache):
        assert cache is session.cache
        events.append(("decode", token.value + 1))
        return Token(token.value + 1)

    model.args = SimpleNamespace(num_key_value_heads=8, head_dim=128)
    monkeypatch.setattr(fusion, "_prefill_logits", lambda selected, ids: prefill(ids))
    runner = SimpleNamespace(
        mx=SimpleNamespace(
            argmax=lambda logits, axis: logits,
            async_eval=lambda token: events.append(("submit", token.value)),
            bfloat16="bf16",
            zeros=lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
        ),
        model=model,
        new_session=lambda: session,
    )
    stream = fusion.generate_tokens(runner, [4, 2, 9], limit)
    if limit > 0:
        assert next(stream) == 0
        assert events == [("prefill", 0), ("submit", 0), ("read", 0)]
        assert list(stream) == list(range(1, limit))
    else:
        assert list(stream) == []
        assert events == []
    assert [value for event, value in events if event == "decode"] == list(range(1, limit))
    assert [value for event, value in events if event == "read"] == list(range(max(limit, 0)))
    for token in range(1, limit - 1):
        assert events.index(("submit", token + 1)) < events.index(("read", token))
    assert session.tokens_seen == 3 + max(limit - 1, 0)
    for cache in caches:
        assert cache.offset == 0
        if limit > 0:
            assert cache.keys.shape == cache.values.shape == (1, 8, 256, 128)
            assert cache.keys.dtype == cache.values.dtype == "bf16"
            assert cache.keys is not cache.values
        else:
            assert cache.keys is cache.values is None


@pytest.mark.parametrize("prompt_len,limit,capacity", [(1024, 128, 1280), (4096, 128, 4352), (16384, 128, 16640), (128, 128, 256)])
def test_generator_presizes_only_fresh_request_cache(prompt_len, limit, capacity, monkeypatch):
    sessions = []

    def new_session():
        cache = SimpleNamespace(step=256, keys=None, values=None, offset=0)
        session = SimpleNamespace(cache=[cache])
        sessions.append(session)
        return session

    class Token:
        def item(self):
            return 7

    def prefill(session, ids):
        cache = session.cache[0]
        assert len(ids) == prompt_len
        assert cache.offset == 0
        assert cache.keys.shape == cache.values.shape == (1, 8, capacity, 128)
        return Token()

    monkeypatch.setattr(fusion, "_prefill_logits", prefill)
    runner = SimpleNamespace(new_session=new_session,
        model=SimpleNamespace(args=SimpleNamespace(num_key_value_heads=8, head_dim=128)), mx=SimpleNamespace(
        bfloat16="bf16", zeros=lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
        argmax=lambda logits, axis: logits, async_eval=lambda token: None,
    ))
    for _ in range(2):
        stream = fusion.generate_tokens(runner, [0] * prompt_len, limit)
        assert next(stream) == 7
        stream.close()
    assert sessions[0].cache[0].keys is not sessions[1].cache[0].keys


@pytest.mark.parametrize("length", [1, 1024, 4096, 4097, 4098, 16384])
def test_prefill_preserves_prefix_order_and_only_materializes_cache(length):
    calls = []
    events = []
    cache = object()

    def call(ids):
        calls.append(list(ids))
        return ("logits", ids[-1])

    session = SimpleNamespace(
        _call=call,
        _cache_state=lambda: cache,
        mx=SimpleNamespace(
            eval=lambda state: events.append(("eval", state)),
            clear_cache=lambda: events.append(("clear", None)),
        ),
    )
    assert fusion._prefill_logits(session, range(length)) == ("logits", length - 1)
    assert [token for chunk in calls for token in chunk] == list(range(length))
    assert calls[-1] == [length - 1]
    assert all(1 <= len(chunk) <= 4096 for chunk in calls[:-1])
    assert events == [("eval", cache), ("clear", None)] * (len(calls) - 1)


@pytest.mark.device
def test_generator_matches_tiny_qwen3_session_with_fresh_cache():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from enginetailor.models.mlx.runtime import MlxSession

    mx.random.seed(7)
    model = Model(ModelArgs(
        model_type="qwen3", hidden_size=32, num_hidden_layers=1,
        intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, rms_norm_eps=1e-6, vocab_size=32,
        max_position_embeddings=1024, rope_theta=1_000_000.0,
        tie_word_embeddings=True,
    ))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    runner = SimpleNamespace(mx=mx, model=model, _make_prompt_cache=make_prompt_cache)
    runner.new_session = lambda: MlxSession(runner)

    for prompt in ([1], [4, 2, 9], [i % 32 for i in range(515)]):
        session = runner.new_session()
        token = session.prefill_top1(prompt)
        expected = [token]
        for _ in range(7):
            token = session.decode_top1(token)
            expected.append(token)
        for _ in range(2):
            assert list(fusion.generate_tokens(runner, prompt, 8)) == expected
        assert list(fusion.generate_tokens(runner, prompt, 1)) == expected[:1]
    mx.synchronize()

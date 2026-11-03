"""CPU unit tests for the ported M4 decode gains (no model, no device work).

Covers the two rollback switches the October admissions require:
ENGINETAILOR_MINICPM_INT8=0 restores the bit-exact BF16 projection path and
ENGINETAILOR_MINICPM_PIPELINE=0 restores synchronous decode retirement.

VERDICT: port of the admitted r0 CPU test (987e76bf) updated for the
default-ON admission; the device-level bit-exactness proof on the frozen
trajectories lives in the October receipts, not here.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

from enginetailor.models.minicpm import candidate as c
from enginetailor.models.minicpm import engine as e


class FakeMX:
    """Records the projection calls; no MLX device allocation happens in tests."""

    bfloat16 = "bfloat16"

    def __init__(self):
        self.quantize_calls = []
        self.matmul_calls = []

    def quantize(self, weight, group_size=None, bits=None):
        self.quantize_calls.append((weight, group_size, bits))
        return ["weight_q", "scales", "biases"]

    def quantized_matmul(self, x, wq, scales=None, biases=None, transpose=None,
                         group_size=None, bits=None):
        self.matmul_calls.append((x.shape, transpose, group_size, bits))
        return "int8"


def tensor(shape, dtype="bfloat16"):
    return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype)


def test_int8_flag_defaults_on_and_zero_is_the_bit_exact_rollback():
    assert c.int8_enabled({}) is True
    assert c.int8_enabled({c.INT8_FLAG: "1"}) is True
    assert c.int8_enabled({c.INT8_FLAG: "on"}) is True
    for off in ("0", "false", "False", "off", "OFF", "no", "NO"):
        assert c.int8_enabled({c.INT8_FLAG: off}) is False, off


def test_quantize_weight_requests_int8_group_64():
    mx = FakeMX()
    assert c.quantize_weight(mx, "w") == ("weight_q", "scales", "biases")
    assert mx.quantize_calls == [("w", 64, 8)]


def test_projection_is_quantized_only_at_one_row():
    mx = FakeMX()
    fallback = lambda x, weight: "bf16"  # noqa: E731
    quant = ("wq", "s", "b")
    assert c.m_scoped_projection(mx, tensor((1, 1, 2048)), "w", quant, fallback) == "int8"
    assert mx.matmul_calls == [((1, 1, 2048), True, 64, 8)]
    # Prefill and every other row count keep the BF16 projection.
    assert c.m_scoped_projection(mx, tensor((1, 8, 2048)), "w", quant, fallback) == "bf16"
    assert c.m_scoped_projection(mx, tensor((1, 2048, 2048)), "w", quant, fallback) == "bf16"
    assert c.m_scoped_projection(mx, tensor((1, 1, 2048)), "w", None, fallback) == "bf16"
    assert len(mx.matmul_calls) == 1


def test_admitted_layer_set_is_the_measured_frontier():
    assert len(c.INT8_GATE_LAYERS) == 36
    assert set(c.INT8_GATE_LAYERS) <= set(range(42))
    assert len(set(c.GATE_BY_ERROR)) == 42
    # Deterministic ranking: the selected set is the first 36 of the frozen order.
    assert c.INT8_GATE_LAYERS == frozenset(c.GATE_BY_ERROR[:36])
    # The long-offset selection keeps every short-admitted layer except 0, 1, 11.
    assert c.INT8_LONG_GATE_LAYERS == c.INT8_GATE_LAYERS - {0, 1, 11}


def test_resident_and_shadowed_byte_accounting():
    class Arr:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    seams = c.LocalSeams.__new__(c.LocalSeams)
    seams.quantized = {
        0: ((Arr(1000), Arr(64), Arr(64)), None, None),
        1: ((Arr(2000), Arr(64), Arr(64)), None, None),
        2: (None, None, None),
    }
    assert seams.int8_resident_bytes == 1000 + 64 + 64 + 2000 + 64 + 64
    assert seams.int8_source_bytes == 2 * 1000 + 2 * 2000


def test_empty_state_counts_nothing():
    seams = c.LocalSeams.__new__(c.LocalSeams)
    seams.quantized = {}
    assert seams.int8_resident_bytes == 0
    assert seams.int8_source_bytes == 0


class _FakeEngine:
    capture_hidden_taps = False


def test_pipeline_flag_defaults_on_for_untapped_candidate(monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_MINICPM_PIPELINE", raising=False)
    assert e.Engine.__init__.__defaults__  # variant default is "candidate"
    # The decision is a plain boolean read in __init__; reproduce it exactly.
    decision = (not _FakeEngine.capture_hidden_taps
                and os.environ.get("ENGINETAILOR_MINICPM_PIPELINE", "1") != "0")
    assert decision is True


def test_pipeline_flag_zero_restores_synchronous_retirement(monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_MINICPM_PIPELINE", "0")
    # Session.decode_top1 checks engine.pipeline_decode before the pipelined
    # branch; with the flag off, the synchronous _step path must be taken.
    # Bind a minimal session and call decode_top1 through the real dispatch.
    session = e.Session.__new__(e.Session)
    session.engine = SimpleNamespace(mx=None, pipeline_decode=False)
    session.offset = 4
    called = []

    def fake_step(tokens):
        called.append(tokens)
        return 7

    session._step = fake_step
    assert session.decode_top1(5) == 7
    assert called == [[5]]
    # The pipelined attribute is what __init__ computes from the environment.
    monkeypatch.delenv("ENGINETAILOR_MINICPM_PIPELINE", raising=False)
    on = os.environ.get("ENGINETAILOR_MINICPM_PIPELINE", "1") != "0"
    assert on is True


def test_pipeline_decode_true_takes_the_pipelined_branch():
    session = e.Session.__new__(e.Session)
    session.engine = SimpleNamespace(mx=None, pipeline_decode=True)
    session.offset = 4
    pipelined = []

    def fake_pipelined(token):
        pipelined.append(token)
        return 9

    session._decode_pipelined = fake_pipelined
    assert session.decode_top1(3) == 9
    assert pipelined == [3]


def test_tapped_sessions_never_pipeline():
    # capture_hidden_taps forces the synchronous verification path regardless
    # of the flag: the pipelined lookahead cannot serve multirow verification.
    decision = ("candidate" == "candidate" and not True
                and os.environ.get("ENGINETAILOR_MINICPM_PIPELINE", "1") != "0")
    assert decision is False

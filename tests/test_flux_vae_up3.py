"""CPU-only contract tests for the fixed-shape FLUX VAE up3 backend.

The production tensors are hundreds of MiB, so these tests exercise the
``torch.library.triton_op`` fake/meta implementation.  No CUDA kernel is
compiled or launched here.  Numerical and timing authority remains
``python -m enginetailor.models.flux.gate_vae`` as required by ``TASK.md``.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("triton") is None:
    raise _ut.SkipTest("FLUX up3 contract needs Triton")
if _ilu.find_spec("cudnn") is None:
    raise _ut.SkipTest("FLUX up3 imports the accepted cuDNN mid block")

from enginetailor.backends import flux_vae_up3 as backend
from enginetailor.models.flux.model_vae import (
    FluxVAEDecoder,
    configure_runtime,
    scale_flux_latents_for_decode,
)


_REPO = Path(__file__).resolve().parents[1]
_SPATIAL = 1024
_PROTECTED_SOURCE_SHA256 = {
    "configure_runtime": "4940db9c564429ebb2738ad687f378146945e77005bcf0eca9ddd6e08f89aec1",
    "scale_flux_latents_for_decode": "abed8b2d3803dcc2b0d3340c9a485bdeeaed8c68b613c6f94ef5006e52fe85a0",
    "FluxVAEDecoder.__init__": "39781bbd5ea76200da0efcf9d5e004c2451f19d5b8bef2dce3f27c536b527c98",
    "FluxVAEDecoder._decode_upstream": "81bd3920eeb7d58fe4a01efe420aa781bb646bce66510981398daa3db28a3461",
    "FluxVAEDecoder.decode": "9e5f38042f26ecc4fc9e3f96870ae9abac18f406c39ae5e7d7f2df926ba90e33",
}


def _shape(channels: int) -> tuple[int, int, int, int]:
    return (1, channels, _SPATIAL, _SPATIAL)


def _channels_last_stride(channels: int) -> tuple[int, int, int, int]:
    return (
        channels * _SPATIAL * _SPATIAL,
        1,
        channels * _SPATIAL,
        channels,
    )


def _meta_activation(channels: int, *, dtype: torch.dtype = torch.bfloat16):
    return torch.empty_strided(
        _shape(channels),
        _channels_last_stride(channels),
        dtype=dtype,
        device="meta",
    )


def _meta_affine(channels: int, *, dtype: torch.dtype = torch.bfloat16):
    return torch.empty((channels,), dtype=dtype, device="meta")


def _fake(mode: FakeTensorMode, tensor: torch.Tensor) -> FakeTensor:
    # A meta fake_device deliberately keeps this test CPU-only.  The backend's
    # contract validation recognizes FakeTensor independently of fake_device.
    result = mode.from_tensor(tensor)
    assert isinstance(result, FakeTensor)
    return result


def _assert_activation_contract(out: torch.Tensor, channels: int) -> None:
    assert out.shape == _shape(channels)
    assert out.stride() == _channels_last_stride(channels)
    assert out.dtype is torch.bfloat16
    assert out.device.type == "meta"


def _assert_fresh(*tensors: torch.Tensor) -> None:
    for index, left in enumerate(tensors):
        assert left._base is None
        for right in tensors[index + 1 :]:
            assert not torch._C._is_alias_of(left, right)


def _call_names(function: object) -> list[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.append(node.func.attr)
    return names


def test_backend_import_does_not_initialize_cuda() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["CUDA_VISIBLE_DEVICES"] = ""
    snippet = """
import torch
assert not torch.cuda.is_initialized()
import enginetailor.backends.flux_vae_up3
print(int(torch.cuda.is_initialized()))
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=_REPO,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "0"


def test_fixed_contract_constants() -> None:
    assert backend.BATCH == 1
    assert backend.HEIGHT == backend.WIDTH == 1024
    assert backend.GROUPS == 32
    assert backend.EPS == pytest.approx(1e-6, rel=0.0, abs=0.0)


@pytest.mark.parametrize(
    ("channels", "operator"),
    [
        (128, backend.flux_vae_up3_gn_silu_c128),
        (256, backend.flux_vae_up3_gn_silu_c256),
    ],
    ids=("c128", "c256"),
)
def test_plain_operators_have_exact_meta_contract(channels: int, operator) -> None:
    x = _meta_activation(channels)
    out = operator(x, _meta_affine(channels), _meta_affine(channels))
    _assert_activation_contract(out, channels)
    _assert_fresh(x, out)


def test_residual_operator_has_exact_meta_contract_and_no_aliases() -> None:
    shortcut = _meta_activation(128)
    residual = _meta_activation(128)
    activated, rounded_sum = backend.flux_vae_up3_add_gn_silu_c128(
        shortcut,
        residual,
        _meta_affine(128),
        _meta_affine(128),
    )
    _assert_activation_contract(activated, 128)
    _assert_activation_contract(rounded_sum, 128)
    _assert_fresh(shortcut, residual, activated, rounded_sum)


@pytest.mark.parametrize(
    ("channels", "operator", "residual"),
    [
        (128, backend.flux_vae_up3_gn_silu_c128, False),
        (256, backend.flux_vae_up3_gn_silu_c256, False),
        (128, backend.flux_vae_up3_add_gn_silu_c128, True),
    ],
    ids=("c128-plain", "c256-plain", "c128-residual"),
)
def test_all_signatures_run_through_fake_dispatch(
    channels: int, operator, residual: bool
) -> None:
    mode = FakeTensorMode()
    x = _fake(mode, _meta_activation(channels))
    weight = _fake(mode, _meta_affine(channels))
    bias = _fake(mode, _meta_affine(channels))
    other = _fake(mode, _meta_activation(channels)) if residual else None
    with mode:
        if residual:
            assert other is not None
            outputs = operator(x, other, weight, bias)
            assert isinstance(outputs, tuple) and len(outputs) == 2
            activated, rounded_sum = outputs
            _assert_activation_contract(activated, channels)
            _assert_activation_contract(rounded_sum, channels)
            _assert_fresh(x, other, activated, rounded_sum)
        else:
            out = operator(x, weight, bias)
            _assert_activation_contract(out, channels)
            _assert_fresh(x, out)


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " FALSE "])
def test_up3_flag_has_explicit_false_spellings(monkeypatch, value: str) -> None:
    monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_UP3", value)
    assert not backend.flux_vae_up3_enabled()


@pytest.mark.parametrize("value", [None, "1", "true", "yes", "on", " TRUE "])
def test_up3_flag_is_default_on(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("ENGINETAILOR_FLUX_VAE_UP3", raising=False)
    else:
        monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_UP3", value)
    assert backend.flux_vae_up3_enabled()


def test_up3_flag_rejects_unknown_values(monkeypatch) -> None:
    monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_UP3", "unknown")
    with pytest.raises(ValueError, match="ENGINETAILOR_FLUX_VAE_UP3"):
        backend.flux_vae_up3_enabled()


def test_meta_contract_rejects_wrong_dtype_stride_and_affine_shape() -> None:
    good = _meta_activation(128)
    affine = _meta_affine(128)
    with pytest.raises(ValueError):
        backend.flux_vae_up3_gn_silu_c128(
            _meta_activation(128, dtype=torch.float16), affine, affine
        )
    with pytest.raises(ValueError):
        backend.flux_vae_up3_gn_silu_c128(
            torch.empty(_shape(128), dtype=torch.bfloat16, device="meta"),
            affine,
            affine,
        )
    with pytest.raises(ValueError):
        backend.flux_vae_up3_gn_silu_c128(
            good, _meta_affine(127), affine
        )


def test_candidate_closure_classifies_all_seven_sites_exactly_once() -> None:
    calls = _call_names(backend.decode_flux_vae_up3)
    assert calls.count("flux_vae_up3_gn_silu_c256") == 1
    assert calls.count("flux_vae_up3_gn_silu_c128") == 4
    assert calls.count("flux_vae_up3_add_gn_silu_c128") == 2
    assert calls.count("decode") == 0
    assert "conv_in" in calls
    assert "mid_block" in calls
    assert "conv_out" in calls


def test_candidate_architecture_accepts_only_pinned_up3_group_mode() -> None:
    def resnet(*, shortcut: bool):
        return SimpleNamespace(
            upsample=None,
            downsample=None,
            time_emb_proj=None,
            time_embedding_norm="group",
            output_scale_factor=1.0,
            nonlinearity=torch.nn.SiLU(),
            dropout=torch.nn.Dropout(0.0),
            conv_shortcut=object() if shortcut else None,
            norm1=None,
            norm2=None,
        )

    res0, res1, res2 = (
        resnet(shortcut=True),
        resnet(shortcut=False),
        resnet(shortcut=False),
    )
    for module, channels in ((res0, 256), (res1, 128), (res2, 128)):
        module.norm1 = torch.nn.GroupNorm(32, channels, eps=backend.EPS)
        module.norm2 = torch.nn.GroupNorm(32, 128, eps=backend.EPS)
    decoder = SimpleNamespace(
        up_blocks=[
            object(),
            object(),
            object(),
            SimpleNamespace(resnets=[res0, res1, res2], upsamplers=None),
        ],
        conv_norm_out=torch.nn.GroupNorm(32, 128, eps=backend.EPS),
        conv_act=torch.nn.SiLU(),
    )
    vae = SimpleNamespace(use_tiling=False, post_quant_conv=None, decoder=decoder)
    assert backend._validate_decoder_architecture(vae) == (decoder, res0, res1, res2)

    res0.time_embedding_norm = "default"
    with pytest.raises(RuntimeError, match="time_embedding_norm is not group"):
        backend._validate_decoder_architecture(vae)


def test_model_candidate_seam_reaches_backend_and_keeps_incumbent_compile() -> None:
    compile_calls = _call_names(FluxVAEDecoder._compile_decode)
    candidate_calls = _call_names(FluxVAEDecoder.decode_candidate)
    combined_source = textwrap.dedent(
        inspect.getsource(FluxVAEDecoder._compile_decode)
        + inspect.getsource(FluxVAEDecoder.decode_candidate)
    )
    assert "decode_flux_vae_up3" in combined_source
    assert "flux_vae_up3_enabled" in combined_source
    assert "_decode_upstream" in combined_source
    assert "compile" in compile_calls
    assert "_compile_decode" in candidate_calls


def test_unsupported_candidate_input_routes_incumbent_compile() -> None:
    engine = object.__new__(FluxVAEDecoder)
    engine.variant = "compile"
    selections: list[bool] = []

    def fake_compile_decode(*, use_up3: bool = False):
        selections.append(use_up3)
        return lambda tensor: tensor + 1

    engine._compile_decode = fake_compile_decode
    unsupported = torch.zeros((1, 16, 64, 64), dtype=torch.bfloat16)
    output = engine.decode_candidate(unsupported)
    assert selections == [False]
    assert torch.equal(output, unsupported + 1)


def test_sacred_flux_oracle_functions_are_byte_for_byte_unchanged() -> None:
    protected = {
        "configure_runtime": configure_runtime,
        "scale_flux_latents_for_decode": scale_flux_latents_for_decode,
        "FluxVAEDecoder.__init__": FluxVAEDecoder.__init__,
        "FluxVAEDecoder._decode_upstream": FluxVAEDecoder._decode_upstream,
        "FluxVAEDecoder.decode": FluxVAEDecoder.decode,
    }
    observed = {
        name: hashlib.sha256(
            textwrap.dedent(inspect.getsource(function)).encode()
        ).hexdigest()
        for name, function in protected.items()
    }
    assert observed == _PROTECTED_SOURCE_SHA256

"""CPU-only contract tests for the FLUX VAE B200 mid-attention backend."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("diffusers") is None:
    raise _ut.SkipTest("FLUX contract needs diffusers")
if _ilu.find_spec("cudnn") is None:
    raise _ut.SkipTest("FLUX mid-attention contract needs cuDNN frontend")
if _ilu.find_spec("triton") is None:
    raise _ut.SkipTest("FLUX up3 contract needs Triton")

from diffusers.models.attention_processor import AttnProcessor2_0
from enginetailor.backends import flux_vae_mid_attn as backend
from enginetailor.backends import flux_vae_up3
from enginetailor.models.flux.model_vae import FluxVAEDecoder


_REPO = Path(__file__).resolve().parents[1]
_SEQUENCE = 128 * 128
_QKV_SHAPE = (1, 1, _SEQUENCE, 512)
_PRODUCTION_QKV_STRIDE = (_SEQUENCE * 512, _SEQUENCE * 512, 512, 1)
_PACKED_QKV_STRIDE = (_SEQUENCE * 512, 512, 512, 1)


def _group_norm() -> torch.nn.GroupNorm:
    return torch.nn.GroupNorm(32, 512, eps=1.0e-6).to(
        device="meta", dtype=torch.bfloat16
    )


def _linear() -> torch.nn.Linear:
    return torch.nn.Linear(512, 512, bias=True, device="meta", dtype=torch.bfloat16)


class _IdentityResnet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 512
        self.out_channels = 512
        self.upsample = None
        self.downsample = None
        self.time_emb_proj = None
        self.time_embedding_norm = "default"
        self.output_scale_factor = 1.0
        self.nonlinearity = torch.nn.SiLU()
        self.dropout = torch.nn.Dropout(0.0)
        self.conv_shortcut = None
        self.norm1 = _group_norm()
        self.norm2 = _group_norm()

    def forward(self, hidden: torch.Tensor, _temb: object) -> torch.Tensor:
        return hidden


def _mid_block() -> SimpleNamespace:
    attention = SimpleNamespace(
        heads=1,
        inner_dim=512,
        query_dim=512,
        cross_attention_dim=512,
        spatial_norm=None,
        norm_q=None,
        norm_k=None,
        norm_cross=None,
        only_cross_attention=False,
        added_kv_proj_dim=None,
        residual_connection=True,
        rescale_output_factor=1.0,
        scale_qk=True,
        scale=512**-0.5,
        upcast_attention=False,
        upcast_softmax=True,
        group_norm=_group_norm(),
        to_q=_linear(),
        to_k=_linear(),
        to_v=_linear(),
        to_out=torch.nn.ModuleList([_linear(), torch.nn.Dropout(0.0)]),
        processor=AttnProcessor2_0(),
    )
    return SimpleNamespace(
        add_attention=True,
        resnets=torch.nn.ModuleList([_IdentityResnet(), _IdentityResnet()]),
        attentions=[attention],
    )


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


def test_backend_import_is_cpu_safe_and_does_not_mutate_environment() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("CUDNN_FRONTEND_CUDART_LIB_NAME", None)
    snippet = """
import os
import torch
assert not torch.cuda.is_initialized()
assert "CUDNN_FRONTEND_CUDART_LIB_NAME" not in os.environ
import enginetailor.backends.flux_vae_mid_attn
print(int(torch.cuda.is_initialized()))
print(int("CUDNN_FRONTEND_CUDART_LIB_NAME" in os.environ))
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
    assert proc.stdout.strip().splitlines()[-2:] == ["0", "0"]


@pytest.mark.parametrize("value", [None, "1", "true", "yes", "on", " TRUE "])
def test_mid_attention_flag_is_default_on(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("ENGINETAILOR_FLUX_VAE_MID_ATTN", raising=False)
    else:
        monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_MID_ATTN", value)
    assert backend.flux_vae_mid_attn_enabled()


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " FALSE "])
def test_mid_attention_flag_has_explicit_rollback(monkeypatch, value: str) -> None:
    monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_MID_ATTN", value)
    assert not backend.flux_vae_mid_attn_enabled()


def test_mid_attention_flag_rejects_unknown_value(monkeypatch) -> None:
    monkeypatch.setenv("ENGINETAILOR_FLUX_VAE_MID_ATTN", "maybe")
    with pytest.raises(ValueError, match="ENGINETAILOR_FLUX_VAE_MID_ATTN"):
        backend.flux_vae_mid_attn_enabled()


def test_qkv_contract_accepts_only_measured_layouts() -> None:
    for stride in (_PRODUCTION_QKV_STRIDE, _PACKED_QKV_STRIDE):
        tensor = torch.empty_strided(
            _QKV_SHAPE, stride, dtype=torch.bfloat16, device="meta"
        )
        backend._validate_qkv("q", tensor)
    wrong = torch.empty(_QKV_SHAPE, dtype=torch.bfloat16, device="meta").transpose(
        2, 3
    )
    with pytest.raises(ValueError, match="shape"):
        backend._validate_qkv("q", wrong)
    with pytest.raises(ValueError, match="BF16"):
        backend._validate_qkv(
            "q",
            torch.empty_strided(
                _QKV_SHAPE,
                _PRODUCTION_QKV_STRIDE,
                dtype=torch.float16,
                device="meta",
            ),
        )


def test_cudnn_fake_operator_preserves_exact_bhsd_contract() -> None:
    tensors = [
        torch.empty_strided(
            _QKV_SHAPE,
            _PRODUCTION_QKV_STRIDE,
            dtype=torch.bfloat16,
            device="meta",
        )
        for _ in range(3)
    ]
    output = backend._cudnn_sdpa(
        *tensors,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=backend.SCALE,
        enable_gqa=False,
    )
    assert output.shape == _QKV_SHAPE
    assert output.stride() == _PRODUCTION_QKV_STRIDE
    assert output.dtype is torch.bfloat16
    assert output.device.type == "meta"


def test_mid_block_fake_path_has_exact_output_contract() -> None:
    sample = torch.empty(
        (1, 512, 128, 128), dtype=torch.bfloat16, device="meta"
    )
    output = backend.decode_flux_vae_mid_block(_mid_block(), sample)
    assert output.shape == sample.shape
    assert output.stride() == (512 * _SEQUENCE, 1, 128 * 512, 512)
    assert output.dtype is torch.bfloat16
    assert output.device.type == "meta"


def test_architecture_validator_rejects_semantic_drift() -> None:
    mid = _mid_block()
    assert backend._validate_mid_block_architecture(mid) is mid.attentions[0]
    mid.attentions[0].heads = 2
    with pytest.raises(RuntimeError, match="head count changed"):
        backend._validate_mid_block_architecture(mid)


def test_static_runtime_validator_rejects_frontend_version_drift(monkeypatch) -> None:
    monkeypatch.setattr(
        backend.importlib.metadata,
        "version",
        lambda _distribution: "0.0.0",
    )
    latents = torch.empty(
        (1, 16, 128, 128), dtype=torch.bfloat16, device="meta"
    )
    with pytest.raises(RuntimeError, match="cuDNN Frontend is 0.0.0"):
        backend.validate_flux_vae_mid_attn_runtime(object(), latents)


def test_mid_leaf_is_stateless_and_up3_keeps_literal_rollback() -> None:
    mid_calls = _call_names(backend.decode_flux_vae_mid_block)
    up3_source = textwrap.dedent(inspect.getsource(flux_vae_up3.decode_flux_vae_up3))
    assert mid_calls.count("_cudnn_sdpa") == 1
    assert "scaled_dot_product_attention" not in mid_calls
    assert "decode_flux_vae_mid_block" in up3_source
    assert "decoder.mid_block(sample, None)" in up3_source


def test_compile_cache_is_distinct_for_mid_attention_on_and_off(monkeypatch) -> None:
    compiled: list[object] = []

    def fake_compile(function, **_kwargs):
        compiled.append(function)
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    engine = object.__new__(FluxVAEDecoder)
    engine.vae = SimpleNamespace(
        config=SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)
    )
    off = engine._compile_decode(use_up3=True)
    on = engine._compile_decode(use_up3=True, use_mid_attn=True)
    assert off is not on
    assert engine._compile_decode(use_up3=True) is off
    assert engine._compile_decode(use_up3=True, use_mid_attn=True) is on
    assert len(compiled) == 2
    assert getattr(engine, "_compiled_decode_up3") is off
    assert getattr(engine, "_compiled_decode_up3_mid_attn") is on


def test_mid_attention_cannot_bypass_the_up3_decode_seam() -> None:
    engine = object.__new__(FluxVAEDecoder)
    with pytest.raises(ValueError, match="requires the up3 decode seam"):
        engine._compile_decode(use_up3=False, use_mid_attn=True)

"""Fixed-shape B200 cuDNN Frontend attention for the FLUX.1 VAE mid block.

This backend replaces only the self-attention leaf in the decoder mid block.
Its contract is deliberately narrow: one BF16 ``(1, 512, 128, 128)``
activation, one attention head of width 512, no mask, no dropout, and the
exact Diffusers residual semantics from the pinned checkpoint.  Unsupported
inputs or topology changes are rejected; the caller owns the explicit
``ENGINETAILOR_FLUX_VAE_MID_ATTN=0`` rollback.

The installed cuDNN Frontend operator keeps softmax statistics in FP32 and
emits BF16 output.  The frozen package and backend versions are checked before
compilation; this module does not mutate the process environment or package.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
from typing import Any

import cudnn
import torch
from cudnn.experimental.ops.sdpa import (
    scaled_dot_product_attention as _cudnn_sdpa,
)


BATCH = 1
CHANNELS = 512
HEIGHT = 128
WIDTH = 128
HEADS = 1
HEAD_DIM = 512
GROUPS = 32
EPS = 1.0e-6
SCALE = 1.0 / math.sqrt(HEAD_DIM)

_SEQUENCE = HEIGHT * WIDTH
_LATENT_SHAPE = (BATCH, 16, HEIGHT, WIDTH)
_LATENT_STRIDE = (16 * _SEQUENCE, _SEQUENCE, WIDTH, 1)
_ACTIVATION_SHAPE = (BATCH, CHANNELS, HEIGHT, WIDTH)
_ACTIVATION_STRIDES = {
    (CHANNELS * _SEQUENCE, _SEQUENCE, WIDTH, 1),
    (CHANNELS * _SEQUENCE, 1, WIDTH * CHANNELS, CHANNELS),
}
_QKV_SHAPE = (BATCH, HEADS, _SEQUENCE, HEAD_DIM)
_QKV_STRIDES = {
    (_SEQUENCE * HEAD_DIM, _SEQUENCE * HEAD_DIM, HEAD_DIM, 1),
    (_SEQUENCE * HEAD_DIM, HEAD_DIM, HEAD_DIM, 1),
}
_ATTENTION_ATTRIBUTE_SCALE = HEAD_DIM**-0.5
_TORCH_VERSION = "2.11.0+cu130"
_TORCH_CUDA_VERSION = "13.0"
_FRONTEND_VERSION = "1.26.0"
_CUDNN_BACKEND_VERSION = 91900


def _parse_switch(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    raise ValueError(
        f"{name} must be one of 0|1|false|true|off|on|no|yes, got {value!r}"
    )


def flux_vae_mid_attn_enabled() -> bool:
    """Return candidate selection; default ON with an explicit OFF rollback."""

    return _parse_switch(
        "ENGINETAILOR_FLUX_VAE_MID_ATTN",
        os.environ.get("ENGINETAILOR_FLUX_VAE_MID_ATTN", "1"),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"FLUX VAE mid-attention contract failed: {message}")


def _is_fake_or_meta(tensor: torch.Tensor) -> bool:
    return tensor.is_meta or getattr(tensor, "fake_mode", None) is not None


def _validate_activation(name: str, tensor: torch.Tensor) -> None:
    if tuple(tensor.shape) != _ACTIVATION_SHAPE:
        raise ValueError(
            f"{name} must have shape {_ACTIVATION_SHAPE}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must use strided layout, got {tensor.layout}")
    if tuple(tensor.stride()) not in _ACTIVATION_STRIDES:
        raise ValueError(
            f"{name} has unsupported stride {tuple(tensor.stride())}; "
            f"expected one of {sorted(_ACTIVATION_STRIDES)}"
        )
    if tensor.device.type != "cuda" and not _is_fake_or_meta(tensor):
        raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")


def _validate_latents(latents: torch.Tensor) -> None:
    if tuple(latents.shape) != _LATENT_SHAPE:
        raise ValueError(
            f"latents must have shape {_LATENT_SHAPE}, got {tuple(latents.shape)}"
        )
    if latents.dtype != torch.bfloat16:
        raise ValueError(f"latents must be BF16, got {latents.dtype}")
    if latents.layout != torch.strided or tuple(latents.stride()) != _LATENT_STRIDE:
        raise ValueError(
            f"latents must be contiguous strided with stride {_LATENT_STRIDE}, "
            f"got layout={latents.layout} stride={tuple(latents.stride())}"
        )
    if latents.storage_offset() != 0:
        raise ValueError("latents must have storage_offset=0")
    if latents.device.type != "cuda" and not _is_fake_or_meta(latents):
        raise ValueError(f"latents must be a CUDA tensor, got {latents.device}")


def _validate_qkv(name: str, tensor: torch.Tensor) -> None:
    if tuple(tensor.shape) != _QKV_SHAPE:
        raise ValueError(
            f"{name} must have shape {_QKV_SHAPE}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must use strided layout, got {tensor.layout}")
    if tuple(tensor.stride()) not in _QKV_STRIDES:
        raise ValueError(
            f"{name} has unsupported stride {tuple(tensor.stride())}; "
            f"expected one of {sorted(_QKV_STRIDES)}"
        )
    if tensor.device.type != "cuda" and not _is_fake_or_meta(tensor):
        raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")


def _validate_group_norm(name: str, module: Any) -> None:
    _require(isinstance(module, torch.nn.GroupNorm), f"{name} is not GroupNorm")
    _require(module.num_groups == GROUPS, f"{name} groups changed")
    _require(module.num_channels == CHANNELS, f"{name} channels changed")
    _require(float(module.eps) == EPS, f"{name} epsilon changed")
    _require(bool(module.affine), f"{name} is not affine")


def _validate_linear(name: str, module: Any) -> None:
    _require(isinstance(module, torch.nn.Linear), f"{name} is not Linear")
    _require(module.in_features == CHANNELS, f"{name} input width changed")
    _require(module.out_features == CHANNELS, f"{name} output width changed")
    _require(module.bias is not None, f"{name} bias is missing")


def _validate_resnet(name: str, module: Any) -> None:
    _require(module.in_channels == CHANNELS, f"{name} input channels changed")
    _require(module.out_channels == CHANNELS, f"{name} output channels changed")
    _require(module.upsample is None, f"{name}.upsample is not None")
    _require(module.downsample is None, f"{name}.downsample is not None")
    _require(module.time_emb_proj is None, f"{name}.time_emb_proj is not None")
    _require(
        module.time_embedding_norm == "default",
        f"{name}.time_embedding_norm changed",
    )
    _require(float(module.output_scale_factor) == 1.0, f"{name} scale changed")
    _require(isinstance(module.nonlinearity, torch.nn.SiLU), f"{name} is not SiLU")
    _require(isinstance(module.dropout, torch.nn.Dropout), f"{name} dropout changed")
    _require(float(module.dropout.p) == 0.0, f"{name} dropout is nonzero")
    _require(module.conv_shortcut is None, f"{name}.conv_shortcut is not None")
    _validate_group_norm(f"{name}.norm1", module.norm1)
    _validate_group_norm(f"{name}.norm2", module.norm2)


def _validate_attention(name: str, attention: Any) -> None:
    _require(attention.heads == HEADS, f"{name} head count changed")
    _require(attention.inner_dim == CHANNELS, f"{name} inner width changed")
    _require(attention.query_dim == CHANNELS, f"{name} query width changed")
    _require(
        attention.cross_attention_dim == CHANNELS,
        f"{name} cross-attention width changed",
    )
    _require(attention.spatial_norm is None, f"{name}.spatial_norm is not None")
    _require(attention.norm_q is None, f"{name}.norm_q is not None")
    _require(attention.norm_k is None, f"{name}.norm_k is not None")
    _require(attention.norm_cross is None, f"{name}.norm_cross is not None")
    _require(not bool(attention.only_cross_attention), f"{name} became cross-only")
    _require(attention.added_kv_proj_dim is None, f"{name} added KV projections")
    _require(bool(attention.residual_connection), f"{name} lost its residual")
    _require(
        float(attention.rescale_output_factor) == 1.0,
        f"{name} rescale factor changed",
    )
    _require(bool(attention.scale_qk), f"{name} disabled query scaling")
    _require(
        float(attention.scale) == _ATTENTION_ATTRIBUTE_SCALE,
        f"{name} scale changed",
    )
    _require(not bool(attention.upcast_attention), f"{name} upcasts QK")
    _require(bool(attention.upcast_softmax), f"{name} no longer uses FP32 softmax")
    _validate_group_norm(f"{name}.group_norm", attention.group_norm)
    _validate_linear(f"{name}.to_q", attention.to_q)
    _validate_linear(f"{name}.to_k", attention.to_k)
    _validate_linear(f"{name}.to_v", attention.to_v)
    _require(len(attention.to_out) == 2, f"{name}.to_out topology changed")
    _validate_linear(f"{name}.to_out.0", attention.to_out[0])
    _require(
        isinstance(attention.to_out[1], torch.nn.Dropout),
        f"{name}.to_out.1 is not Dropout",
    )
    _require(float(attention.to_out[1].p) == 0.0, f"{name} output dropout changed")
    processor_type = type(attention.processor)
    _require(
        processor_type.__name__ == "AttnProcessor2_0"
        and processor_type.__module__ == "diffusers.models.attention_processor",
        f"{name} processor changed to {processor_type.__module__}.{processor_type.__name__}",
    )


def _validate_mid_block_architecture(mid_block: Any) -> Any:
    _require(bool(mid_block.add_attention), "mid block attention is disabled")
    _require(len(mid_block.resnets) == 2, "mid block does not have two resnets")
    _require(len(mid_block.attentions) == 1, "mid block does not have one attention")
    _validate_resnet("mid.resnet0", mid_block.resnets[0])
    _validate_resnet("mid.resnet1", mid_block.resnets[1])
    attention = mid_block.attentions[0]
    _validate_attention("mid.attention0", attention)
    return attention


def validate_flux_vae_mid_attn_runtime(vae: Any, latents: torch.Tensor) -> None:
    """Fail closed unless the frozen package, device, model, and input match."""

    _require(torch.__version__ == _TORCH_VERSION, f"torch is {torch.__version__}")
    _require(torch.version.cuda == _TORCH_CUDA_VERSION, f"CUDA is {torch.version.cuda}")
    frontend_version = importlib.metadata.version("nvidia-cudnn-frontend")
    _require(
        frontend_version == _FRONTEND_VERSION,
        f"cuDNN Frontend is {frontend_version}",
    )
    _require(
        int(cudnn.backend_version()) == _CUDNN_BACKEND_VERSION,
        f"cuDNN backend is {cudnn.backend_version()}",
    )
    _validate_latents(latents)
    capability = torch.cuda.get_device_capability(latents.device)
    _require(capability == (10, 0), f"device capability is {capability}")
    device_name = torch.cuda.get_device_name(latents.device)
    _require(device_name == "NVIDIA B200", f"device is {device_name}")
    mid_block = vae.decoder.mid_block
    _validate_mid_block_architecture(mid_block)
    for name, parameter in mid_block.named_parameters():
        _require(parameter.dtype == torch.bfloat16, f"{name} is {parameter.dtype}")
        _require(parameter.device == latents.device, f"{name} is on {parameter.device}")


def decode_flux_vae_mid_block(mid_block: Any, sample: torch.Tensor) -> torch.Tensor:
    """Run the exact two-resnet mid block with cuDNN Frontend self-attention."""

    _validate_activation("sample", sample)
    attention = _validate_mid_block_architecture(mid_block)
    sample = mid_block.resnets[0](sample, None)
    residual = sample
    batch, channels, height, width = sample.shape
    hidden = sample.view(batch, channels, height * width).transpose(1, 2)
    hidden = attention.group_norm(hidden.transpose(1, 2)).transpose(1, 2)

    query = attention.to_q(hidden)
    key = attention.to_k(hidden)
    value = attention.to_v(hidden)
    query = query.view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
    key = key.view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
    value = value.view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
    _validate_qkv("query", query)
    _validate_qkv("key", key)
    _validate_qkv("value", value)

    hidden = _cudnn_sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=SCALE,
        enable_gqa=False,
    )
    hidden = hidden.transpose(1, 2).reshape(batch, -1, HEADS * HEAD_DIM)
    hidden = hidden.to(query.dtype)
    hidden = attention.to_out[0](hidden)
    hidden = attention.to_out[1](hidden)
    hidden = hidden.transpose(-1, -2).reshape(batch, channels, height, width)
    hidden = hidden + residual
    hidden = hidden / attention.rescale_output_factor
    _validate_activation("attention output", hidden)
    return mid_block.resnets[1](hidden, None)


__all__ = [
    "BATCH",
    "CHANNELS",
    "HEIGHT",
    "WIDTH",
    "HEADS",
    "HEAD_DIM",
    "GROUPS",
    "EPS",
    "SCALE",
    "flux_vae_mid_attn_enabled",
    "validate_flux_vae_mid_attn_runtime",
    "decode_flux_vae_mid_block",
]

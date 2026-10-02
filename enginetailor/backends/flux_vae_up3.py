"""Fixed-shape FLUX VAE up3 GroupNorm/SiLU Triton candidate.

The public operators in this module intentionally have a very narrow contract:
BF16 ``(1, C, 1024, 1024)`` tensors in channels-last storage, 32 groups, and
BF16 affine parameters.  Each operator is three launches: a coalesced,
tile-local FP32 Welford pass, a global Welford merge for the 32 groups, and an
FP32 affine/exact-SiLU pass.  The residual form also writes the explicitly
BF16-rounded sum during the first pass and returns it as a fresh tensor.

There is no generic fallback here.  Unsupported inputs are rejected so the
candidate cannot look correct by silently executing an incumbent operation.
The caller owns the explicit ``ENGINETAILOR_FLUX_VAE_UP3=0`` rollback.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice

from enginetailor.backends.flux_vae_mid_attn import decode_flux_vae_mid_block


BATCH = 1
HEIGHT = 1024
WIDTH = 1024
GROUPS = 32
EPS = 1.0e-6

_SPATIAL = HEIGHT * WIDTH
_CHANNEL_TILE = 32
_BLOCK_PIXELS = 128
_PARTIALS = _SPATIAL // _BLOCK_PIXELS
_APPLY_BLOCK = 4096


def _parse_switch(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    raise ValueError(
        f"{name} must be one of 0|1|false|true|off|on|no|yes, got {value!r}"
    )


def flux_vae_up3_enabled() -> bool:
    """Return the candidate selection; default ON with an explicit OFF rollback."""

    return _parse_switch(
        "ENGINETAILOR_FLUX_VAE_UP3", os.environ.get("ENGINETAILOR_FLUX_VAE_UP3", "1")
    )


def _is_fake_or_meta(tensor: torch.Tensor) -> bool:
    # FakeTensor deliberately reports its simulated device, while a meta tensor
    # reports ``meta``.  Both must execute the registered fake implementation.
    return tensor.is_meta or getattr(tensor, "fake_mode", None) is not None


def _validate_activation(name: str, tensor: torch.Tensor, channels: int) -> None:
    expected_shape = (BATCH, channels, HEIGHT, WIDTH)
    expected_stride = (
        channels * _SPATIAL,
        1,
        WIDTH * channels,
        channels,
    )
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must use strided layout, got {tensor.layout}")
    if tuple(tensor.stride()) != expected_stride:
        raise ValueError(
            f"{name} must have channels-last stride {expected_stride}, "
            f"got {tuple(tensor.stride())}"
        )
    if tensor.storage_offset() != 0:
        raise ValueError(f"{name} must have storage_offset=0")
    if tensor.device.type != "cuda" and not _is_fake_or_meta(tensor):
        raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")


def _validate_affine(
    name: str,
    tensor: torch.Tensor,
    channels: int,
    activation: torch.Tensor,
) -> None:
    if tuple(tensor.shape) != (channels,):
        raise ValueError(
            f"{name} must have shape ({channels},), got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.layout != torch.strided or tuple(tensor.stride()) != (1,):
        raise ValueError(
            f"{name} must be a contiguous strided vector, got "
            f"layout={tensor.layout} stride={tuple(tensor.stride())}"
        )
    if tensor.storage_offset() != 0:
        raise ValueError(f"{name} must have storage_offset=0")
    if tensor.device != activation.device:
        raise ValueError(
            f"{name} must be on {activation.device}, got {tensor.device}"
        )
    if tensor.device.type != "cuda" and not _is_fake_or_meta(tensor):
        raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")


def _validate_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    channels: int,
) -> None:
    _validate_activation("x", x, channels)
    _validate_affine("weight", weight, channels, x)
    _validate_affine("bias", bias, channels, x)


@triton.jit
def _welford_combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    delta = mean_2 - mean_1
    weight = weight_1 + weight_2
    weight_2_fraction = tl.where(weight == 0.0, 0.0, weight_2 / weight)
    mean = mean_1 + delta * weight_2_fraction
    m2 = m2_1 + m2_2 + delta * delta * weight_1 * weight_2_fraction
    return mean, m2, weight


@triton.jit
def _plain_partial_welford_kernel(
    x_ptr,
    partial_ptr,
    CHANNELS: tl.constexpr,
    CHANNELS_PER_GROUP: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_PIXELS: tl.constexpr,
    PARTIALS: tl.constexpr,
):
    pixel_tile = tl.program_id(0)
    channel_tile = tl.program_id(1)

    pixels = pixel_tile * BLOCK_PIXELS + tl.arange(0, BLOCK_PIXELS)[:, None]
    channels = channel_tile * CHANNEL_TILE + tl.arange(0, CHANNEL_TILE)[None, :]
    offsets = pixels * CHANNELS + channels
    values = tl.load(x_ptr + offsets).to(tl.float32)
    values = tl.reshape(
        values,
        (BLOCK_PIXELS, GROUPS_PER_TILE, CHANNELS_PER_GROUP),
        can_reorder=False,
    )

    zeros = tl.zeros_like(values)
    ones = tl.full(values.shape, 1.0, tl.float32)
    mean, m2, weight = tl.reduce(
        (values, zeros, ones), axis=2, combine_fn=_welford_combine
    )
    mean, m2, _ = tl.reduce(
        (mean, m2, weight), axis=0, combine_fn=_welford_combine
    )

    local_groups = tl.arange(0, GROUPS_PER_TILE)
    groups = channel_tile * GROUPS_PER_TILE + local_groups
    partial_offsets = groups * PARTIALS + pixel_tile
    tl.store(partial_ptr + partial_offsets, mean)
    tl.store(partial_ptr + NUM_GROUPS * PARTIALS + partial_offsets, m2)


@triton.jit
def _residual_partial_welford_kernel(
    shortcut_ptr,
    residual_ptr,
    rounded_ptr,
    partial_ptr,
    CHANNELS: tl.constexpr,
    CHANNELS_PER_GROUP: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    CHANNEL_TILE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_PIXELS: tl.constexpr,
    PARTIALS: tl.constexpr,
):
    pixel_tile = tl.program_id(0)
    channel_tile = tl.program_id(1)

    pixels = pixel_tile * BLOCK_PIXELS + tl.arange(0, BLOCK_PIXELS)[:, None]
    channels = channel_tile * CHANNEL_TILE + tl.arange(0, CHANNEL_TILE)[None, :]
    offsets = pixels * CHANNELS + channels
    shortcut = tl.load(shortcut_ptr + offsets).to(tl.float32)
    residual = tl.load(residual_ptr + offsets).to(tl.float32)
    rounded = (shortcut + residual).to(tl.bfloat16)
    tl.store(rounded_ptr + offsets, rounded)

    values = tl.reshape(
        rounded.to(tl.float32),
        (BLOCK_PIXELS, GROUPS_PER_TILE, CHANNELS_PER_GROUP),
        can_reorder=False,
    )
    zeros = tl.zeros_like(values)
    ones = tl.full(values.shape, 1.0, tl.float32)
    mean, m2, weight = tl.reduce(
        (values, zeros, ones), axis=2, combine_fn=_welford_combine
    )
    mean, m2, _ = tl.reduce(
        (mean, m2, weight), axis=0, combine_fn=_welford_combine
    )

    local_groups = tl.arange(0, GROUPS_PER_TILE)
    groups = channel_tile * GROUPS_PER_TILE + local_groups
    partial_offsets = groups * PARTIALS + pixel_tile
    tl.store(partial_ptr + partial_offsets, mean)
    tl.store(partial_ptr + NUM_GROUPS * PARTIALS + partial_offsets, m2)


@triton.jit
def _merge_welford_kernel(
    partial_ptr,
    stats_ptr,
    PARTIALS: tl.constexpr,
    PARTIAL_WEIGHT: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    EPSILON: tl.constexpr,
):
    group = tl.program_id(0)
    partials = tl.arange(0, PARTIALS)
    offsets = group * PARTIALS + partials
    means = tl.load(partial_ptr + offsets)
    m2s = tl.load(partial_ptr + NUM_GROUPS * PARTIALS + offsets)
    weights = tl.full((PARTIALS,), PARTIAL_WEIGHT, tl.float32)
    mean, m2, weight = tl.reduce(
        (means, m2s, weights), axis=0, combine_fn=_welford_combine
    )
    variance = tl.maximum(m2 / weight, 0.0)
    rstd = libdevice.rsqrt(variance + EPSILON)
    tl.store(stats_ptr + group, mean)
    tl.store(stats_ptr + NUM_GROUPS + group, rstd)


@triton.jit
def _affine_silu_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    stats_ptr,
    output_ptr,
    CHANNELS: tl.constexpr,
    CHANNELS_PER_GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOTAL_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < TOTAL_ELEMENTS
    channels = offsets % CHANNELS
    groups = channels // CHANNELS_PER_GROUP

    values = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    means = tl.load(stats_ptr + groups, mask=mask)
    rstd = tl.load(stats_ptr + NUM_GROUPS + groups, mask=mask)
    weight = tl.load(weight_ptr + channels, mask=mask).to(tl.float32)
    bias = tl.load(bias_ptr + channels, mask=mask).to(tl.float32)

    normalized = (values - means) * rstd
    z = normalized * weight + bias
    activated = z / (1.0 + libdevice.exp(-z))
    tl.store(output_ptr + offsets, activated.to(tl.bfloat16), mask=mask)


def _empty_activation_like(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(
        x.shape,
        x.stride(),
        dtype=x.dtype,
        device=x.device,
    )


def _launch_plain(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    channels: int,
) -> torch.Tensor:
    channels_per_group = channels // GROUPS
    groups_per_tile = _CHANNEL_TILE // channels_per_group
    partial = torch.empty(
        (2, GROUPS, _PARTIALS), dtype=torch.float32, device=x.device
    )
    stats = torch.empty((2, GROUPS), dtype=torch.float32, device=x.device)
    output = _empty_activation_like(x)

    wrap_triton(_plain_partial_welford_kernel)[
        (_PARTIALS, channels // _CHANNEL_TILE)
    ](
        x,
        partial,
        CHANNELS=channels,
        CHANNELS_PER_GROUP=channels_per_group,
        GROUPS_PER_TILE=groups_per_tile,
        CHANNEL_TILE=_CHANNEL_TILE,
        NUM_GROUPS=GROUPS,
        BLOCK_PIXELS=_BLOCK_PIXELS,
        PARTIALS=_PARTIALS,
        num_warps=8,
    )
    wrap_triton(_merge_welford_kernel)[(GROUPS,)](
        partial,
        stats,
        PARTIALS=_PARTIALS,
        PARTIAL_WEIGHT=_BLOCK_PIXELS * channels_per_group,
        NUM_GROUPS=GROUPS,
        EPSILON=EPS,
        num_warps=8,
    )
    wrap_triton(_affine_silu_kernel)[
        (triton.cdiv(channels * _SPATIAL, _APPLY_BLOCK),)
    ](
        x,
        weight,
        bias,
        stats,
        output,
        CHANNELS=channels,
        CHANNELS_PER_GROUP=channels_per_group,
        NUM_GROUPS=GROUPS,
        TOTAL_ELEMENTS=channels * _SPATIAL,
        BLOCK=_APPLY_BLOCK,
        num_warps=8,
    )
    return output


def _launch_residual(
    shortcut: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    channels = 128
    channels_per_group = channels // GROUPS
    groups_per_tile = _CHANNEL_TILE // channels_per_group
    partial = torch.empty(
        (2, GROUPS, _PARTIALS), dtype=torch.float32, device=shortcut.device
    )
    stats = torch.empty((2, GROUPS), dtype=torch.float32, device=shortcut.device)
    rounded = _empty_activation_like(shortcut)
    activated = _empty_activation_like(shortcut)

    wrap_triton(_residual_partial_welford_kernel)[
        (_PARTIALS, channels // _CHANNEL_TILE)
    ](
        shortcut,
        residual,
        rounded,
        partial,
        CHANNELS=channels,
        CHANNELS_PER_GROUP=channels_per_group,
        GROUPS_PER_TILE=groups_per_tile,
        CHANNEL_TILE=_CHANNEL_TILE,
        NUM_GROUPS=GROUPS,
        BLOCK_PIXELS=_BLOCK_PIXELS,
        PARTIALS=_PARTIALS,
        num_warps=8,
    )
    wrap_triton(_merge_welford_kernel)[(GROUPS,)](
        partial,
        stats,
        PARTIALS=_PARTIALS,
        PARTIAL_WEIGHT=_BLOCK_PIXELS * channels_per_group,
        NUM_GROUPS=GROUPS,
        EPSILON=EPS,
        num_warps=8,
    )
    wrap_triton(_affine_silu_kernel)[
        (triton.cdiv(channels * _SPATIAL, _APPLY_BLOCK),)
    ](
        rounded,
        weight,
        bias,
        stats,
        activated,
        CHANNELS=channels,
        CHANNELS_PER_GROUP=channels_per_group,
        NUM_GROUPS=GROUPS,
        TOTAL_ELEMENTS=channels * _SPATIAL,
        BLOCK=_APPLY_BLOCK,
        num_warps=8,
    )
    return activated, rounded


@triton_op("enginetailor::flux_vae_up3_gn_silu_c128", mutates_args={})
def flux_vae_up3_gn_silu_c128(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Fixed C128 GN32 + exact SiLU, returning a fresh channels-last tensor."""

    _validate_inputs(x, weight, bias, 128)
    return _launch_plain(x, weight, bias, 128)


@triton_op("enginetailor::flux_vae_up3_gn_silu_c256", mutates_args={})
def flux_vae_up3_gn_silu_c256(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Fixed C256 GN32 + exact SiLU, returning a fresh channels-last tensor."""

    _validate_inputs(x, weight, bias, 256)
    return _launch_plain(x, weight, bias, 256)


@triton_op("enginetailor::flux_vae_up3_add_gn_silu_c128", mutates_args={})
def flux_vae_up3_add_gn_silu_c128(
    shortcut: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16-rounded residual add followed by C128 GN32 and exact SiLU.

    Returns ``(activated, rounded_sum)``.  Both outputs are fresh and therefore
    cannot alias either input or one another.
    """

    _validate_activation("shortcut", shortcut, 128)
    _validate_activation("residual", residual, 128)
    if residual.device != shortcut.device:
        raise ValueError(
            f"residual must be on {shortcut.device}, got {residual.device}"
        )
    _validate_affine("weight", weight, 128, shortcut)
    _validate_affine("bias", bias, 128, shortcut)
    return _launch_residual(shortcut, residual, weight, bias)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"unsupported FLUX VAE up3 architecture: {message}")


def _validate_group_norm(name: str, module: Any, channels: int) -> None:
    _require(isinstance(module, torch.nn.GroupNorm), f"{name} is not GroupNorm")
    _require(module.num_groups == GROUPS, f"{name}.num_groups != {GROUPS}")
    _require(module.num_channels == channels, f"{name}.num_channels != {channels}")
    _require(float(module.eps) == EPS, f"{name}.eps != {EPS}")
    _require(module.affine, f"{name} has no affine parameters")
    _require(module.weight is not None, f"{name}.weight is missing")
    _require(module.bias is not None, f"{name}.bias is missing")


def _validate_resnet(name: str, module: Any, *, shortcut: bool) -> None:
    _require(module.upsample is None, f"{name}.upsample is not None")
    _require(module.downsample is None, f"{name}.downsample is not None")
    _require(module.time_emb_proj is None, f"{name}.time_emb_proj is not None")
    _require(
        module.time_embedding_norm == "group",
        f"{name}.time_embedding_norm is not group",
    )
    _require(float(module.output_scale_factor) == 1.0, f"{name} scale is not 1")
    _require(isinstance(module.nonlinearity, torch.nn.SiLU), f"{name} is not SiLU")
    _require(isinstance(module.dropout, torch.nn.Dropout), f"{name} dropout changed")
    _require(float(module.dropout.p) == 0.0, f"{name} dropout is nonzero")
    _require(
        (module.conv_shortcut is not None) == shortcut,
        f"{name}.conv_shortcut does not match the pinned topology",
    )


def _validate_decoder_architecture(vae: Any) -> tuple[Any, Any, Any, Any]:
    _require(not bool(vae.use_tiling), "tiled decode is enabled")
    _require(vae.post_quant_conv is None, "post_quant_conv is not None")
    decoder = vae.decoder
    _require(len(decoder.up_blocks) == 4, "decoder does not have four up blocks")
    up3 = decoder.up_blocks[3]
    _require(len(up3.resnets) == 3, "up3 does not have three resnets")
    _require(up3.upsamplers is None, "up3 unexpectedly has an upsampler")
    res0, res1, res2 = up3.resnets
    _validate_resnet("up3.resnet0", res0, shortcut=True)
    _validate_resnet("up3.resnet1", res1, shortcut=False)
    _validate_resnet("up3.resnet2", res2, shortcut=False)
    _validate_group_norm("up3.resnet0.norm1", res0.norm1, 256)
    _validate_group_norm("up3.resnet0.norm2", res0.norm2, 128)
    _validate_group_norm("up3.resnet1.norm1", res1.norm1, 128)
    _validate_group_norm("up3.resnet1.norm2", res1.norm2, 128)
    _validate_group_norm("up3.resnet2.norm1", res2.norm1, 128)
    _validate_group_norm("up3.resnet2.norm2", res2.norm2, 128)
    _validate_group_norm("decoder.conv_norm_out", decoder.conv_norm_out, 128)
    _require(isinstance(decoder.conv_act, torch.nn.SiLU), "decoder.conv_act changed")
    return decoder, res0, res1, res2


def decode_flux_vae_up3(
    vae: Any,
    scaled_latents: torch.Tensor,
    *,
    use_mid_attn: bool = False,
) -> torch.Tensor:
    """Run the fixed decoder with the selected mid-attention and up3 overlays."""

    expected_latent_shape = (BATCH, 16, 128, 128)
    if tuple(scaled_latents.shape) != expected_latent_shape:
        raise ValueError(
            f"scaled_latents must have shape {expected_latent_shape}, "
            f"got {tuple(scaled_latents.shape)}"
        )
    if scaled_latents.dtype != torch.bfloat16:
        raise ValueError(
            f"scaled_latents must be BF16, got {scaled_latents.dtype}"
        )
    if scaled_latents.device.type != "cuda" and not _is_fake_or_meta(scaled_latents):
        raise ValueError(
            f"scaled_latents must be a CUDA tensor, got {scaled_latents.device}"
        )

    decoder, res0, res1, res2 = _validate_decoder_architecture(vae)

    sample = decoder.conv_in(scaled_latents)
    if use_mid_attn:
        sample = decode_flux_vae_mid_block(decoder.mid_block, sample)
    else:
        sample = decoder.mid_block(sample, None)
    sample = decoder.up_blocks[0](sample, None)
    sample = decoder.up_blocks[1](sample, None)
    sample = decoder.up_blocks[2](sample, None)

    # up3.resnet0: C256 plain, C128 plain, then the first residual-inclusive
    # chain feeds resnet1.norm1 while retaining its rounded shortcut.
    # These layout requests make the custom-op contract explicit to FakeTensor
    # tracing.  Inductor can satisfy them at the producing convolutions instead
    # of discovering an incompatible NCHW fake stride at the operator boundary.
    res0_input = sample.contiguous(memory_format=torch.channels_last)
    hidden = flux_vae_up3_gn_silu_c256(
        res0_input, res0.norm1.weight, res0.norm1.bias
    )
    hidden = res0.conv1(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    hidden = flux_vae_up3_gn_silu_c128(hidden, res0.norm2.weight, res0.norm2.bias)
    hidden = res0.dropout(hidden)
    hidden = res0.conv2(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    shortcut = res0.conv_shortcut(res0_input).contiguous(
        memory_format=torch.channels_last
    )
    hidden, rounded0 = flux_vae_up3_add_gn_silu_c128(
        shortcut, hidden, res1.norm1.weight, res1.norm1.bias
    )

    # up3.resnet1: keep its output residual add explicit.  That physical chain
    # is outside the declared overlay and its BF16 result feeds resnet2.norm1.
    hidden = res1.conv1(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    hidden = flux_vae_up3_gn_silu_c128(hidden, res1.norm2.weight, res1.norm2.bias)
    hidden = res1.dropout(hidden)
    hidden = res1.conv2(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    sample = (rounded0 + hidden) / res1.output_scale_factor

    # up3.resnet2 plus decoder post-norm: the second residual-inclusive form
    # materializes the BF16 sum before decoder GroupNorm and exact SiLU.
    hidden = flux_vae_up3_gn_silu_c128(sample, res2.norm1.weight, res2.norm1.bias)
    hidden = res2.conv1(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    hidden = flux_vae_up3_gn_silu_c128(hidden, res2.norm2.weight, res2.norm2.bias)
    hidden = res2.dropout(hidden)
    hidden = res2.conv2(hidden)
    hidden = hidden.contiguous(memory_format=torch.channels_last)
    activated, _rounded2 = flux_vae_up3_add_gn_silu_c128(
        sample,
        hidden,
        decoder.conv_norm_out.weight,
        decoder.conv_norm_out.bias,
    )
    return decoder.conv_out(activated)


__all__ = [
    "BATCH",
    "HEIGHT",
    "WIDTH",
    "GROUPS",
    "EPS",
    "flux_vae_up3_enabled",
    "flux_vae_up3_gn_silu_c128",
    "flux_vae_up3_gn_silu_c256",
    "flux_vae_up3_add_gn_silu_c128",
    "decode_flux_vae_up3",
]

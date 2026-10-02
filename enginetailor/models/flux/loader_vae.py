"""Revision/content-pinned FLUX.1 VAE loader for the B200 target.

This module intentionally has no eager imports from Torch, Diffusers,
Safetensors, or Hugging Face.  :mod:`enginetailor.smoke` imports every package module
on a CPU-only host, so the heavyweight stack is reached only by
:func:`load_flux_vae` and :func:`make_seeded_latents`.

The local checkpoint is the ``vae/`` closure mirrored from
``AI-ModelScope/FLUX.1-dev``.  ModelScope names the downloaded snapshot
``master`` rather than exposing an immutable Hub commit, so both semantic files
are content-addressed below; a moving mirror branch cannot silently change the
target.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


_SOURCE_ID = "AI-ModelScope/FLUX.1-dev"
_SOURCE_REVISION = "master (content-addressed by the two SHA256 pins)"
_DIFFUSERS_VERSION = "0.39.0"
_CONFIG_SHA256 = "ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5"
_WEIGHTS_SHA256 = "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"
_CONFIG_SIZE = 820
_WEIGHTS_SIZE = 167_666_902
_STATE_TENSORS = 244
_PARAMETERS = 83_819_683
_EXPECTED_CONFIG = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "force_upcast": True,
    "in_channels": 3,
    "latent_channels": 16,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 1024,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "up_block_types": [
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
    ],
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


@dataclass(frozen=True)
class FluxVAEProvenance:
    """Exact model, environment, and architecture facts checked at load."""

    checkpoint_dir: str
    source_id: str
    source_revision: str
    config_sha256: str
    weights_sha256: str
    config_size: int
    weights_size: int
    diffusers_version: str
    checkpoint_diffusers_version: str
    torch_version: str
    torch_cuda_version: str
    device_name: str
    compute_capability: str
    precision: str
    state_tensors: int
    parameters: int
    latent_channels: int
    scaling_factor: float
    shift_factor: float
    up_blocks: int
    resnets_per_up_block: tuple[int, ...]
    upsample_stages: int
    mid_attention_blocks: int
    norm_num_groups: int
    activation: str

    @property
    def manifest(self) -> Mapping[str, Any]:
        return asdict(self)


def _fail(message: str) -> None:
    raise RuntimeError(f"FLUX.1 VAE target verification failed: {message}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        _fail(f"cannot hash {path}: {exc}")
    return digest.hexdigest()


def _checkpoint_dir() -> Path:
    raw = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip()
    if not raw:
        _fail("ENGINETAILOR_MODEL_DIR is unset")
    root = Path(raw).expanduser().resolve()
    # TASK pins ENGINETAILOR_MODEL_DIR to the parent containing the ModelScope/HF
    # ``vae/`` layout.  Accept a direct vae directory as a convenience without
    # accepting a different architecture or file set.
    checkpoint = root / "vae" if (root / "vae").is_dir() else root
    if not checkpoint.is_dir():
        _fail(f"checkpoint directory does not exist: {checkpoint}")
    return checkpoint


def _verified_files(checkpoint: Path) -> tuple[Path, Path, dict[str, Any]]:
    config_path = checkpoint / "config.json"
    weights_path = checkpoint / "diffusion_pytorch_model.safetensors"
    alternate_weights = sorted(
        path.name
        for path in checkpoint.iterdir()
        if path.is_file()
        and path.name.startswith("diffusion_pytorch_model")
        and path.name != weights_path.name
    )
    if alternate_weights:
        _fail(
            "checkpoint contains alternate weight artifacts that could take "
            f"precedence over the pinned single file: {alternate_weights}"
        )
    for path, expected_size, expected_hash in (
        (config_path, _CONFIG_SIZE, _CONFIG_SHA256),
        (weights_path, _WEIGHTS_SIZE, _WEIGHTS_SHA256),
    ):
        if not path.is_file():
            _fail(f"missing checkpoint file: {path}")
        size = path.stat().st_size
        if size != expected_size:
            _fail(f"{path.name} has {size} bytes, expected {expected_size}")
        observed_hash = _sha256_file(path)
        if observed_hash != expected_hash:
            _fail(
                f"{path.name} SHA256 is {observed_hash}, expected {expected_hash}"
            )
    try:
        config = json.loads(config_path.read_text(errors="strict"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(f"cannot parse {config_path}: {exc}")
    for key, expected in _EXPECTED_CONFIG.items():
        observed = config.get(key)
        if observed != expected:
            _fail(f"config {key}={observed!r}, expected {expected!r}")
    return config_path, weights_path, config


def _verify_runtime(torch: Any, device: str) -> tuple[str, str]:
    if importlib.metadata.version("diffusers") != _DIFFUSERS_VERSION:
        _fail(
            "diffusers version is "
            f"{importlib.metadata.version('diffusers')}, expected {_DIFFUSERS_VERSION}"
        )
    if not torch.cuda.is_available():
        _fail("CUDA is unavailable")
    resolved = torch.device(device)
    if resolved.type != "cuda":
        _fail(f"device must be CUDA, got {resolved}")
    capability = tuple(torch.cuda.get_device_capability(resolved))
    name = torch.cuda.get_device_name(resolved)
    if capability != (10, 0) or "B200" not in name:
        _fail(f"device is {name} sm_{capability[0]}{capability[1]}, expected B200 sm_100")
    cuda_version = str(torch.version.cuda or "")
    if not cuda_version.startswith("13."):
        _fail(f"Torch CUDA runtime is {cuda_version!r}, expected CUDA 13")
    return name, f"sm_{capability[0]}{capability[1]}"


def load_flux_vae(device: str = "cuda") -> tuple[Any, FluxVAEProvenance]:
    """Load and fail-closed validate the exact BF16 FLUX.1 VAE checkpoint."""

    # Lazy by contract: the CPU smoke gate must not import the heavyweight
    # model stack merely by importing this module.
    import torch
    from diffusers import AutoencoderKL

    checkpoint = _checkpoint_dir()
    _, _, checkpoint_config = _verified_files(checkpoint)
    device_name, capability = _verify_runtime(torch, device)

    vae, loading_info = AutoencoderKL.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        output_loading_info=True,
    )
    load_problems = {
        key: value
        for key, value in loading_info.items()
        if value
    }
    if load_problems:
        _fail(f"Diffusers reported checkpoint load problems: {load_problems}")
    # torch_dtype already materialized the complete state as BF16. Passing a
    # dtype again to Diffusers' overridden .to() produces a force_upcast
    # warning even though the model's keep-in-fp32 list is empty.
    vae = vae.to(device=torch.device(device)).eval().requires_grad_(False)
    vae.disable_slicing()
    vae.disable_tiling()

    state = vae.state_dict()
    parameter_count = sum(parameter.numel() for parameter in vae.parameters())
    if len(state) != _STATE_TENSORS or parameter_count != _PARAMETERS:
        _fail(
            f"loaded state has {len(state)} tensors/{parameter_count} parameters, "
            f"expected {_STATE_TENSORS}/{_PARAMETERS}"
        )
    wrong_dtype = [name for name, tensor in state.items() if tensor.dtype != torch.bfloat16]
    wrong_device = [name for name, tensor in state.items() if tensor.device.type != "cuda"]
    if wrong_dtype:
        _fail(f"non-BF16 state tensors: {wrong_dtype[:4]}")
    if wrong_device:
        _fail(f"non-CUDA state tensors: {wrong_device[:4]}")

    decoder = vae.decoder
    resnets_per_block = tuple(len(block.resnets) for block in decoder.up_blocks)
    upsample_stages = sum(bool(block.upsamplers) for block in decoder.up_blocks)
    mid_attentions = len(getattr(decoder.mid_block, "attentions", ()))
    architecture = (len(decoder.up_blocks), resnets_per_block, upsample_stages, mid_attentions)
    expected_architecture = (4, (3, 3, 3, 3), 3, 1)
    if architecture != expected_architecture:
        _fail(f"decoder architecture is {architecture}, expected {expected_architecture}")

    provenance = FluxVAEProvenance(
        checkpoint_dir=str(checkpoint),
        source_id=_SOURCE_ID,
        source_revision=_SOURCE_REVISION,
        config_sha256=_CONFIG_SHA256,
        weights_sha256=_WEIGHTS_SHA256,
        config_size=_CONFIG_SIZE,
        weights_size=_WEIGHTS_SIZE,
        diffusers_version=_DIFFUSERS_VERSION,
        checkpoint_diffusers_version=str(checkpoint_config["_diffusers_version"]),
        torch_version=str(torch.__version__),
        torch_cuda_version=str(torch.version.cuda),
        device_name=device_name,
        compute_capability=capability,
        precision="bf16",
        state_tensors=len(state),
        parameters=parameter_count,
        latent_channels=int(vae.config.latent_channels),
        scaling_factor=float(vae.config.scaling_factor),
        shift_factor=float(vae.config.shift_factor),
        up_blocks=len(decoder.up_blocks),
        resnets_per_up_block=resnets_per_block,
        upsample_stages=upsample_stages,
        mid_attention_blocks=mid_attentions,
        norm_num_groups=int(vae.config.norm_num_groups),
        activation=str(vae.config.act_fn),
    )
    return vae, provenance


def make_seeded_latents(
    *,
    resolution: int = 1024,
    seed: int = 0,
    device: str = "cuda",
) -> Any:
    """Make the fixed unpacked BCHW transformer-space latent input.

    Random values are generated as FP32 on CPU and then rounded to BF16.  This
    makes seed 0 independent of CUDA RNG implementation changes while keeping
    host-to-device transfer outside every timed decode.
    """

    import torch

    if resolution != 1024:
        raise ValueError(f"FLUX VAE task pins resolution=1024, got {resolution}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    latent = torch.randn(
        (1, 16, resolution // 8, resolution // 8),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return latent.to(device=torch.device(device), dtype=torch.bfloat16)

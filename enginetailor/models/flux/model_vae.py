"""Frozen FLUX.1 VAE eager oracle and candidate dispatch seam.

The upstream Diffusers :class:`AutoencoderKL` is reused unchanged.  EngineTailor owns
only the Flux pipeline's transformer-latent scaling and the public ``decode``
call.  Those functions form the sacred eager oracle registered in
``orchestrate/guard.py``; experiments live behind :meth:`decode_candidate`.
"""

from __future__ import annotations

from typing import Any


from .runtime import FluxVAERuntime, VARIANTS, _VARIANT_NOTES


def configure_runtime() -> None:
    """Pin the BF16 eager runtime shared by oracle, candidate, and reference."""

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def scale_flux_latents_for_decode(
    latents: Any,
    scaling_factor: float,
    shift_factor: float,
) -> Any:
    """Apply the official Flux pipeline transform to unpacked BCHW latents."""

    return latents / float(scaling_factor) + float(shift_factor)


class FluxVAEDecoder:
    """One-load wrapper around the untouched upstream FLUX.1 AutoencoderKL."""

    def __init__(self, vae: Any):
        self.vae = vae
        self.variant = "compile"
        self._compiled_decode = None
        configure_runtime()

    def _decode_upstream(self, latents: Any) -> Any:
        scaled = scale_flux_latents_for_decode(
            latents,
            self.vae.config.scaling_factor,
            self.vae.config.shift_factor,
        )
        return self.vae.decode(scaled, return_dict=False)[0]

    def decode(self, latents: Any) -> Any:
        """Run the sacred upstream eager oracle at Flux pipeline semantics."""

        import torch

        configure_runtime()
        with torch.inference_mode():
            return self._decode_upstream(latents)

    # Candidate methods operate on this instance so legacy compile-cache hooks
    # and monkeypatches retain their original ownership and behavior.
    enable_candidate = FluxVAERuntime.enable_candidate
    disable_candidate = FluxVAERuntime.disable_candidate
    _candidate_decode_upstream = FluxVAERuntime._candidate_decode_upstream
    _compile_decode = FluxVAERuntime._compile_decode
    decode_candidate = FluxVAERuntime.decode_candidate

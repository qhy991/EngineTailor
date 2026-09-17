"""Frozen FLUX.1 VAE eager oracle and candidate dispatch seam.

The upstream Diffusers :class:`AutoencoderKL` is reused unchanged.  OMoE owns
only the Flux pipeline's transformer-latent scaling and the public ``decode``
call.  Those functions form the sacred eager oracle registered in
``orchestrate/guard.py``; experiments live behind :meth:`decode_candidate`.
"""

from __future__ import annotations

from typing import Any


VARIANTS = ("eager", "compile")

_VARIANT_NOTES = {
    "eager": """VERDICT: ENABLE baseline/candidate seam (not an optimization).

    Calls the same untouched Diffusers AutoencoderKL public decode API as the
    frozen oracle, through a separately dispatched method.  This is the
    required rollback and Stage-1 seam; TASK allows zero optimization
    candidates before ENABLE is complete.
    """,
    "compile": """VERDICT: WIN (see RESULT.md).

    Fixed-shape torch.compile/Inductor lowering of the complete public
    AutoencoderKL decode seam.  The B200 eager profile attributes roughly
    two-thirds of GPU busy time to the three-kernel GroupNorm expansion;
    Inductor replaces/fuses that norm, SiLU, and residual glue while retaining
    upstream convolution and attention primitives.  Default candidate for the
    pinned B=1, C=16, 128x128 BF16 latent only; eager is the rollback.
    """,
}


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

    def enable_candidate(self, variant: str = "compile") -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown FLUX VAE variant {variant!r}; choices={VARIANTS}")
        self.variant = variant

    def disable_candidate(self) -> None:
        self.variant = "eager"

    def _compile_decode(
        self,
        *,
        use_up3: bool = False,
        use_mid_attn: bool = False,
    ) -> Any:
        """Lazily compile the fixed-shape candidate outside the eager oracle."""

        import torch

        if use_mid_attn and not use_up3:
            raise ValueError("FLUX VAE mid-attention requires the up3 decode seam")
        if use_up3:
            from omoe.backends.flux_vae_up3 import decode_flux_vae_up3

            cache_name = (
                "_compiled_decode_up3_mid_attn"
                if use_mid_attn
                else "_compiled_decode_up3"
            )
            compiled_up3 = getattr(self, cache_name, None)
            if compiled_up3 is None:

                def _decode_up3(latents: Any) -> Any:
                    scaled = scale_flux_latents_for_decode(
                        latents,
                        self.vae.config.scaling_factor,
                        self.vae.config.shift_factor,
                    )
                    return decode_flux_vae_up3(
                        self.vae,
                        scaled,
                        use_mid_attn=use_mid_attn,
                    )

                compiled_up3 = torch.compile(
                    _decode_up3,
                    fullgraph=True,
                    dynamic=False,
                    mode="default",
                )
                setattr(self, cache_name, compiled_up3)
            return compiled_up3

        if self._compiled_decode is None:
            self._compiled_decode = torch.compile(
                self._decode_upstream,
                fullgraph=True,
                dynamic=False,
                mode="default",
            )
        return self._compiled_decode

    def decode_candidate(
        self,
        latents: Any,
        *,
        variant: str | None = None,
        negative_control: bool = False,
    ) -> Any:
        """Run the separately dispatched candidate from identical inputs.

        The control rotates the 16 latent channels before the same public
        decode.  It preserves shape/dtype/finite output while representing a
        clear semantic corruption that the continuous agreement gate must
        convict.
        """

        import torch

        selected = self.variant if variant is None else variant
        if selected not in VARIANTS:
            raise ValueError(f"unknown FLUX VAE variant {selected!r}; choices={VARIANTS}")
        candidate_latents = (
            torch.roll(latents, shifts=1, dims=1) if negative_control else latents
        )
        configure_runtime()
        if selected == "eager":
            with torch.inference_mode():
                return self._decode_upstream(candidate_latents)

        expected_shape = (1, 16, 128, 128)
        supported_up3 = (
            tuple(candidate_latents.shape) == expected_shape
            and candidate_latents.dtype == torch.bfloat16
            and candidate_latents.device.type == "cuda"
        )
        use_up3 = False
        use_mid_attn = False
        if supported_up3:
            from omoe.backends.flux_vae_up3 import flux_vae_up3_enabled

            use_up3 = flux_vae_up3_enabled()
            if use_up3:
                from omoe.backends.flux_vae_mid_attn import (
                    flux_vae_mid_attn_enabled,
                    validate_flux_vae_mid_attn_runtime,
                )

                use_mid_attn = flux_vae_mid_attn_enabled()
                if use_mid_attn:
                    validate_flux_vae_mid_attn_runtime(self.vae, candidate_latents)

        # Inductor may need to save ordinary tensors while tracing even though
        # gradients are disabled.  An inference-mode caller can hand us an
        # inference tensor, so clone only in that exceptional case; the pinned
        # benchmark input is already ordinary and pays no copy in the metric.
        with torch.inference_mode(False), torch.no_grad():
            if candidate_latents.is_inference():
                candidate_latents = candidate_latents.clone()
            if use_mid_attn:
                return self._compile_decode(
                    use_up3=use_up3,
                    use_mid_attn=True,
                )(candidate_latents)
            return self._compile_decode(use_up3=use_up3)(candidate_latents)

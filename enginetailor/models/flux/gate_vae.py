"""Continuous-output acceptance gate for the FLUX.1 VAE decoder.

Faithful acceptance authority::

    python -m enginetailor.models.flux.gate_vae

Gate-sensitivity control::

    python -m enginetailor.models.flux.gate_vae --negative-control

Exactly one final marker matches ``^(GATE|CONTROL) (PASS|FAIL)``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
from typing import Any


REL_L2_BAR = 8e-3
COSINE_BAR = 0.999
EXPECTED_SHAPE = (1, 3, 1024, 1024)


def _agreement(actual: Any, expected: Any) -> tuple[float, float]:
    import torch
    import torch.nn.functional as functional

    actual_float = actual.detach().float().reshape(-1)
    expected_float = expected.detach().float().reshape(-1)
    denominator = torch.linalg.vector_norm(expected_float).clamp_min(1e-12)
    rel_l2 = torch.linalg.vector_norm(actual_float - expected_float) / denominator
    cosine = functional.cosine_similarity(actual_float, expected_float, dim=0)
    return float(rel_l2.item()), float(cosine.item())


def _faithful(rel_l2: float, cosine: float) -> bool:
    return rel_l2 <= REL_L2_BAR and cosine >= COSINE_BAR


def _state_fingerprint(vae: Any) -> tuple[tuple[tuple[Any, ...], ...], str]:
    """Fingerprint every parameter/buffer's storage metadata and contents."""

    import torch

    digest = hashlib.sha256()
    entries = []
    for kind, tensors in (
        ("parameter", vae.named_parameters()),
        ("buffer", vae.named_buffers()),
    ):
        for name, tensor in tensors:
            metadata = (
                kind,
                name,
                tuple(tensor.shape),
                str(tensor.dtype),
                int(tensor.data_ptr()),
                int(tensor._version),
            )
            entries.append(metadata)
            digest.update(repr(metadata[:-2]).encode())
            digest.update(
                tensor.detach()
                .contiguous()
                .view(-1)
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
    return tuple(entries), digest.hexdigest()


def _run(negative_control: bool) -> tuple[bool, list[tuple[bool, str]]]:
    import torch

    from enginetailor.models.flux.loader_vae import load_flux_vae, make_seeded_latents
    from enginetailor.models.flux.model_vae import FluxVAEDecoder, configure_runtime

    configure_runtime()
    vae, provenance = load_flux_vae(device="cuda")
    engine = FluxVAEDecoder(vae)
    latents = make_seeded_latents(resolution=1024, seed=0, device="cuda")
    pristine_latents = latents.clone()
    before = _state_fingerprint(vae)

    oracle = engine.decode(latents)

    # This is deliberately a second Diffusers object with separate parameter
    # storage.  The reference duplicates the official Flux scaling formula
    # instead of calling the EngineTailor helper, so it independently checks the only
    # semantic code EngineTailor owns.
    reference_vae, reference_provenance = load_flux_vae(device="cuda")
    reference_first_ptr = next(reference_vae.parameters()).data_ptr()
    oracle_first_ptr = next(vae.parameters()).data_ptr()
    with torch.inference_mode():
        reference_latents = (
            latents / float(reference_vae.config.scaling_factor)
            + float(reference_vae.config.shift_factor)
        )
        reference = reference_vae.decode(reference_latents, return_dict=False)[0]
    independent_storage = reference_first_ptr != oracle_first_ptr
    del reference_vae
    gc.collect()
    torch.cuda.empty_cache()

    candidate = engine.decode_candidate(
        latents,
        variant="compile",
        negative_control=negative_control,
    )
    after = _state_fingerprint(vae)

    reference_rel, reference_cos = _agreement(oracle, reference)
    candidate_rel, candidate_cos = _agreement(candidate, oracle)
    candidate_is_faithful = _faithful(candidate_rel, candidate_cos)

    architecture_ok = (
        provenance.latent_channels == 16
        and provenance.scaling_factor == 0.3611
        and provenance.shift_factor == 0.1159
        and provenance.up_blocks == 4
        and provenance.resnets_per_up_block == (3, 3, 3, 3)
        and provenance.upsample_stages == 3
        and provenance.mid_attention_blocks == 1
        and provenance.norm_num_groups == 32
        and provenance.activation == "silu"
    )
    output_ok = (
        tuple(oracle.shape) == EXPECTED_SHAPE
        and oracle.dtype == torch.bfloat16
        and bool(torch.isfinite(oracle).all().item())
    )
    candidate_output_ok = (
        tuple(candidate.shape) == EXPECTED_SHAPE
        and candidate.dtype == torch.bfloat16
        and bool(torch.isfinite(candidate).all().item())
    )
    reference_ok = _faithful(reference_rel, reference_cos)
    input_untouched = bool(torch.equal(latents, pristine_latents))
    weights_untouched = before == after
    reference_pin_same = provenance.manifest == reference_provenance.manifest

    agreement_description = (
        (
            "control convicted by faithful bar: "
            f"rel-L2={candidate_rel:.6e} (must be <= {REL_L2_BAR:.1e}), "
            f"cosine={candidate_cos:.9f} (must be >= {COSINE_BAR:.3f})"
        )
        if negative_control
        else (
            "candidate agreement: "
            f"rel-L2={candidate_rel:.6e} <= {REL_L2_BAR:.1e}, "
            f"cosine={candidate_cos:.9f} >= {COSINE_BAR:.3f}"
        )
    )
    checks = [
        (
            architecture_ok,
            "checkpoint architecture: C=16, scale=0.3611, shift=0.1159, "
            "4 up blocks x 3 resnets, 3 upsample stages, mid attention, GN32/SiLU",
        ),
        (
            output_ok,
            f"oracle output shape={tuple(oracle.shape)}, dtype={oracle.dtype}, finite",
        ),
        (
            reference_ok and independent_storage and reference_pin_same,
            "independent Diffusers reload: "
            f"rel-L2={reference_rel:.6e}, cosine={reference_cos:.9f}, "
            f"separate_storage={independent_storage}",
        ),
        (
            candidate_output_ok,
            f"candidate output shape={tuple(candidate.shape)}, dtype={candidate.dtype}, finite",
        ),
        (
            (not candidate_is_faithful) if negative_control else candidate_is_faithful,
            agreement_description,
        ),
        (
            input_untouched and weights_untouched,
            f"input untouched={input_untouched}; all {len(before[0])} parameter/"
            f"buffer tensors and contents untouched={weights_untouched}",
        ),
    ]
    return all(ok for ok, _ in checks), checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    control = bool(args.negative_control)

    print("=" * 72)
    print("enginetailor :: FLUX.1 VAE continuous-output gate")
    print("mode:", "negative control" if control else "faithful candidate")
    print("=" * 72)
    try:
        passed, checks = _run(control)
        for index, (ok, description) in enumerate(checks, 1):
            print(f"  [{index}] {'PASS' if ok else 'FAIL'}  {description}")
    except Exception as exc:  # noqa: BLE001 - gate must fail with one marker
        passed = False
        print(f"  [!] FAIL  {type(exc).__name__}: {str(exc).splitlines()[0][:240]}")

    marker = "CONTROL" if control else "GATE"
    print(f"{marker} {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

"""FLUX.1 VAE decode benchmark and ENABLE profile ledger.

Primary contract::

    python -m enginetailor.models.flux.bench_vae --res 1024 --repeats 5

The primary ``vae_decode_ms`` is CUDA-event time, median of the per-repeat
samples after warmup.  Input generation, checkpoint load, and output checks are
outside the measured region.  ``--profile`` adds disjoint decoder-stage events
and a CUDA-activity kernel ledger; it is diagnostic and never acceptance.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from typing import Any, Callable


def build_engine(device: str = "cuda") -> tuple[Any, Any, Any]:
    from enginetailor.models.flux.loader_vae import load_flux_vae, make_seeded_latents
    from enginetailor.models.flux.model_vae import FluxVAEDecoder

    vae, provenance = load_flux_vae(device=device)
    engine = FluxVAEDecoder(vae)
    latents = make_seeded_latents(resolution=1024, seed=0, device=device)
    return engine, latents, provenance


def select_arm(engine: Any, path: str, variant: str = "compile") -> Callable[[Any], Any]:
    if path == "oracle":
        return engine.decode
    engine.enable_candidate(variant)
    return engine.decode_candidate


def _measure(
    decode: Callable[[Any], Any],
    latents: Any,
    warmup: int,
    repeats: int,
) -> tuple[list[float], Any]:
    import torch

    for _ in range(warmup):
        output = decode(latents)
    torch.cuda.synchronize()

    samples: list[float] = []
    torch.cuda.nvtx.range_push("flux_vae_measure")
    try:
        for repeat in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.nvtx.range_push(f"flux_vae_decode_repeat_{repeat}")
            try:
                start.record()
                output = decode(latents)
                end.record()
                end.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
            samples.append(float(start.elapsed_time(end)))
    finally:
        torch.cuda.nvtx.range_pop()
    return samples, output


def _stage_profile(engine: Any, decode: Callable[[Any], Any], latents: Any) -> dict[str, float]:
    import torch

    decoder = engine.vae.decoder
    modules: list[tuple[str, Any]] = [
        ("conv_in", decoder.conv_in),
        ("mid_block", decoder.mid_block),
        *[(f"up_block_{index}", block) for index, block in enumerate(decoder.up_blocks)],
        ("conv_norm_out", decoder.conv_norm_out),
        ("conv_act", decoder.conv_act),
        ("conv_out", decoder.conv_out),
    ]
    if engine.vae.post_quant_conv is not None:
        modules.insert(0, ("post_quant_conv", engine.vae.post_quant_conv))

    starts: dict[str, list[Any]] = defaultdict(list)
    pairs: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    handles = []

    def pre_hook(name: str) -> Callable[..., None]:
        def hook(_module: Any, _inputs: Any) -> None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            starts[name].append(event)

        return hook

    def post_hook(name: str) -> Callable[..., None]:
        def hook(_module: Any, _inputs: Any, _output: Any) -> None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            pairs[name].append((starts[name].pop(), end))

        return hook

    for name, module in modules:
        handles.append(module.register_forward_pre_hook(pre_hook(name)))
        handles.append(module.register_forward_hook(post_hook(name)))
    try:
        decode(latents)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return {
        name: sum(float(start.elapsed_time(end)) for start, end in pairs[name])
        for name, _ in modules
    }


def _kernel_bucket(name: str) -> str:
    low = name.lower()
    if low.startswith("triton_") and "native_group_norm" in low:
        return "compiled_fused_norm_glue"
    if any(
        token in low
        for token in ("rowwisemoments", "groupnormkernel", "computefusedparams")
    ):
        return "group_norm"
    if "upsample" in low:
        return "upsample"
    if "silu" in low:
        return "silu"
    if any(token in low for token in ("fmha", "attention", "flash")):
        return "attention"
    if any(
        token in low
        for token in ("conv", "nchwtonhwc", "nhwctonchw", "implicit_gemm_fprop")
    ):
        return "convolution"
    if any(token in low for token in ("copy", "memcpy", "tensortransform", "memset")):
        return "copy"
    if "cudafunctor_add" in low:
        return "residual_add"
    if any(token in low for token in ("gemm", "nvjet")):
        return "linear"
    return "other"


def _kernel_profile(decode: Callable[[Any], Any], latents: Any) -> dict[str, Any]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        decode(latents)
        end.record()
        end.synchronize()
        profiled_wall_ms = (time.perf_counter() - wall_start) * 1e3
    profiled_event_ms = float(start.elapsed_time(end))

    device_events = [
        event
        for event in prof.key_averages()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and event.self_device_time_total > 0
    ]
    buckets: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"gpu_ms": 0.0, "launches": 0}
    )
    for event in device_events:
        bucket = buckets[_kernel_bucket(event.key)]
        bucket["gpu_ms"] += float(event.self_device_time_total) / 1e3
        bucket["launches"] += int(event.count)
    busy_ms = sum(float(event.self_device_time_total) for event in device_events) / 1e3
    launches = sum(int(event.count) for event in device_events)
    top_kernels = [
        {
            "name": event.key[:180],
            "gpu_ms": float(event.self_device_time_total) / 1e3,
            "launches": int(event.count),
        }
        for event in sorted(
            device_events,
            key=lambda item: -item.self_device_time_total,
        )[:15]
    ]
    return {
        "profiled_wall_ms": profiled_wall_ms,
        "profiled_cuda_event_ms": profiled_event_ms,
        "gpu_busy_ms": busy_ms,
        "profiled_wall_minus_gpu_busy_ms": profiled_wall_ms - busy_ms,
        "profiled_event_minus_gpu_busy_ms": profiled_event_ms - busy_ms,
        "launches": launches,
        "buckets": dict(sorted(buckets.items(), key=lambda item: -float(item[1]["gpu_ms"]))),
        "top_kernels": top_kernels,
        "warning": (
            "CUDA activity tracing inserts host launch gaps; use the nsys NVTX "
            "range for production busy/idle, not the profiler-derived gaps here"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", type=int, choices=(1024,), default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--path", choices=("oracle", "candidate"), default="oracle")
    parser.add_argument("--variant", choices=("eager", "compile"), default="compile")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats must be positive and --warmup non-negative")

    import torch

    engine, latents, provenance = build_engine(device="cuda")
    decode = select_arm(engine, args.path, args.variant)
    samples, output = _measure(decode, latents, args.warmup, args.repeats)
    output_ok = (
        tuple(output.shape) == (1, 3, args.res, args.res)
        and output.dtype == torch.bfloat16
        and bool(torch.isfinite(output).all().item())
    )
    if not output_ok:
        raise RuntimeError(
            f"invalid output shape={tuple(output.shape)} dtype={output.dtype} "
            f"finite={bool(torch.isfinite(output).all().item())}"
        )

    median_ms = statistics.median(samples)
    noise_span_ms = max(samples) - min(samples)
    noise_budget_ms = max(1.0, 0.02 * median_ms)
    result: dict[str, Any] = {
        "metric": "vae_decode_ms",
        "resolution": args.res,
        "batch": 1,
        "latent_shape": list(latents.shape),
        "precision": "bf16",
        "seed": 0,
        "path": args.path,
        "variant": "oracle" if args.path == "oracle" else args.variant,
        "timing": "cuda_event",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "samples_ms": samples,
        "vae_decode_ms": median_ms,
        "noise_span_ms": noise_span_ms,
        "noise_budget_ms": noise_budget_ms,
        "noise_ok": noise_span_ms <= noise_budget_ms,
        "output_shape": list(output.shape),
        "provenance": provenance.manifest,
    }
    if args.profile:
        if args.path == "candidate" and args.variant == "compile":
            result["stage_profile_note"] = (
                "module hooks are intentionally skipped for the fullgraph compile arm"
            )
        else:
            result["stage_profile_ms"] = _stage_profile(engine, decode, latents)
        result["kernel_profile"] = _kernel_profile(decode, latents)

    print("=" * 72)
    print("enginetailor :: FLUX.1 VAE decode benchmark")
    print(
        f"path={args.path} variant={result['variant']} "
        f"latent={tuple(latents.shape)} -> output={tuple(output.shape)} bf16"
    )
    for index, sample in enumerate(samples, 1):
        print(f"  repeat {index}/{args.repeats}: {sample:.6f} ms")
    print(
        f"vae_decode_ms@{args.res}: {result['vae_decode_ms']:.6f} ms "
        f"(median of {args.repeats})"
    )
    print(
        f"noise span={noise_span_ms:.6f} ms <= budget={noise_budget_ms:.6f} ms: "
        f"{'PASS' if result['noise_ok'] else 'FAIL'}"
    )
    if args.profile:
        if "stage_profile_ms" in result:
            print("stage profile (CUDA events):")
            for name, milliseconds in result["stage_profile_ms"].items():
                print(f"  {name:<18} {milliseconds:9.3f} ms")
        else:
            print(f"stage profile: {result['stage_profile_note']}")
        kernel = result["kernel_profile"]
        print(
            "kernel ledger: "
            f"GPU busy={kernel['gpu_busy_ms']:.3f} ms, "
            f"profiled wall={kernel['profiled_wall_ms']:.3f} ms, "
            f"launches={kernel['launches']}"
        )
        for name, entry in kernel["buckets"].items():
            print(
                f"  {name:<18} {entry['gpu_ms']:9.3f} ms  "
                f"{entry['launches']:4d} launches"
            )
        print(f"  note: {kernel['warning']}")
    print("RESULT_JSON " + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

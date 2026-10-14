# Execution review before hardware feasibility

Recorded 2026-10-10 UTC. This is source inspection, not a performance result.
The selected runtime is mflux commit `f0bf9cf0506a2ae15115af1c72e3dc0093e41597`.
Source paths below are relative to its `src/mflux/` directory.

## Selected path and state lifetime

| Boundary | Selected implementation and ownership | Measurement consequence |
|---|---|---|
| Process and weight setup | `models/qwen21/cli/qwen21_generate.py` calls `QwenImage21`; `qwen21_initializer.py` loads and validates each component, retaining lazy parameters. The older export has explicit key normalization. | Include loading and first materialization in cold process time. Successful import does not prove checkpoint compatibility. |
| Prompt encoding | `qwen21_text_encoder/qwen21_prompt_encoder.py` applies the fixed template, evaluates the BF16 encoder through the selected path, and retains prompt embeddings and mask. | The encoder weights are not 4-bit. Peak memory here can dominate a small image. Encoding is outside the CLI denoising timer. |
| Handoff | `MemorySaver.call_before_loop` drops encoder references for a single seed, then clears the allocator cache. Lazy output dependencies can outlive Python module references. | Measure actual live allocations/RSS; deleting a module does not prove buffers have already been released. |
| Denoising | `variants/txt2img/qwen_image_21.py` calls the scheduler and transformer for all 40 steps, with `mx.eval(latents)` each iteration. `StepCache` is inactive without an explicit ratio. | A full image includes first-step preparation and all steps. Fewer steps or reused approximate noise changes the experiment. |
| Text-prefix cache | `qwen21_transformer.py` caches per-layer text K/V for unpadded prompts, bounded to two embedding identities. Geometry and identity are checked; padded prompts use the joint path. | Already selected upstream. Prompt length, padding, geometry and cache reset must be represented by any later gate. |
| Graph compilation | `_image_forward` and the joint `_forward` are wrapped in `mx.compile`; traces retrace by shape. `inference_projections` clears compiled callables and prompt cache on exit. | Whole-transformer compilation already exists. Compilation is not proof of one kernel or launch replay. Charge recompilation at the actual process/request boundary. |
| Projection preparation | `_pack_linears` accepts exact unquantized `nn.Linear` instances. It rejects quantized layers and wrappers. | The existence of packed QKV/gate code does not establish that it applies to this 4-bit target. Inspect actual selections before claiming headroom. |
| Local fusion | The upstream attention path has Q/K norm+RoPE Metal fusion with a fallback. | Preserve the current selection as baseline. No new-fusion credit without a measured change. |
| VAE handoff/decode | Low-RAM single-seed mode releases the transformer after the denoising loop. `VAEUtil.decode` uses the selected tiling policy. | Include eviction, tiling and image materialization in end-to-end time; the denoising timer excludes VAE. |

Prefill/decode terminology applies to the text encoder only where its actual
operations warrant it. The complete target has loading, prompt encoding,
denoising and image decoding stages. No language-model throughput metric is an
acceptance metric for this image workload.

## Initial design choices

Use one fresh process per feasibility image. This matches upstream low-RAM
component eviction and makes the full load cost visible. A persistent resident
engine might avoid loading/compilation, but its memory occupancy and handling of
different prompts are unverified on 16 GiB. It is a separate workload proposal,
not an interchangeable timing arm.

After feasibility, separate speed, engine fidelity and task quality. Record
complete process latency and phase diagnostics; compare numerical trajectories
and full images against immutable originals. An unchanged weak image can be
faithful while still receiving a low task-quality score.

Consulted recipe `flux-vae-host-cudagraph-sm100`: transfer the requirement to
charge state/output lifetime and verify real execution boundaries. Its CUDA
implementation, B200 timings and historical minimum-gain rule do not transfer
to this Metal target. No recipe transfer is claimed before measurement.

## Work that remains before source dispatch

- Actual local images and resource measurements, followed by a stable workload
  choice and a single fixed 12-hour clock.
- A reviewed diffusion gate. The current registry has no Qwen-Image-2.1 gate.
  The existing language top-1 gates cannot certify this model.
- Frozen original images/noise/settings, reference repeatability, negative
  controls and a prospective numerical/semantic decision rule.
- A canonical broad ecosystem snapshot and reviewed intake bound to the final
  workload, then a baseline profile and prospective experiment costs.

No source experiment or target qualification is established by this review.

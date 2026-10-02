# FLUX.1 VAE decode

This package separates the fixed reference from candidate execution. It decodes
unpacked BCHW transformer latents; it does not implement the Flux transformer,
a denoising schedule, image postprocessing, or a model download service.

| File | Responsibility |
|---|---|
| `runtime.py` | Candidate input preparation, eager/compile selection, lazy compile caches and decode |
| `model_vae.py` | Frozen eager oracle and compatibility entry for existing benchmark/gate callers |
| `gate_vae.py` | Existing continuous-output correctness authority |
| `bench_vae.py` | Existing benchmark workload and timing |

A caller with an already loaded Diffusers AutoencoderKL can use the runtime
without importing the oracle:

```python
from enginetailor.models.flux.runtime import FluxVAERuntime

runtime = FluxVAERuntime(vae)
image = runtime.decode_candidate(unpacked_latents)
```

The runtime preserves the Flux scaling and shift before public VAE decode.
`compile` remains the default; `eager` is the rollback. The up3 backend is
considered only for `(1, 16, 128, 128)` CUDA BF16 inputs, subject to its existing
environment switch. Mid-attention additionally requires up3 and its existing
runtime validation. Other shapes use the incumbent public-decode compile path.

Each instance owns separate compile caches for ordinary decode, up3, and up3
with mid-attention. Recreate it after changing model weights/configuration.
Ordinary input tensors are reused; inference tensors are cloned outside
inference mode for Inductor tracing. The negative control still rotates input
latent channels before the same candidate dispatch.

`FluxVAEDecoder.decode` remains the protected eager oracle. Its candidate API
binds the same runtime methods on the existing instance, preserving private
compile-cache names and patchable `_compile_decode` hooks. Reference runtime
setup/scaling and candidate setup/scaling remain separate so the runtime does
not depend on the oracle. CPU contracts cover this boundary and input/cache
behavior. This extraction does not establish GPU correctness or performance
on new hardware; full-model qualification has not been rerun.

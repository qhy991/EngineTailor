# EngineTailor — one model, one engine

**AI agents that build and optimize inference engines for a fixed model,
hardware and workload.** Agents profile bottlenecks, reuse or specialize
kernels, and retain independently verified improvements.

The Python package and command entry are `enginetailor`; configuration uses
`ENGINETAILOR_*`. [Naming](docs/NAMING.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Model source map](enginetailor/models/README.md) · [Documentation](docs/README.md)

## Start from the minimal substrate

The generated `base` branch contains one complete worked Llama path, its
reference oracle, the optimization method and reusable recipes. On a Mac or
CPU workstation, follow [the substrate guide](docs/SUBSTRATE.md) to install the
small pinned environment, then run:

```bash
python -m enginetailor smoke
python -m enginetailor substrate
```

The substrate check executes a small complete model with synthetic weights:
loading, prefill, cache updates, decoding and correctness comparison. It does
not download a checkpoint or qualify real-model performance.

## Add a model, hardware and workload

For the first real-model experiment on a 16 GiB M4 with local Qwen3-0.6B
weights, run `bash scripts/experiment_mac.sh`; add `--ablations` for the fixed
BF16 comparison. See [the Mac experiment guide](docs/reproduction/MAC-EXPERIMENT.md)
for its offline weight selection, checks, timing scope and result files.

Pin the exact target tuple, establish its reference and workload-specific gate,
then use the governed campaign lifecycle. Keep the target's selected forward,
state ownership and generation schedule readable together. Shared tools manage
verification, evidence and publication.

```bash
python -m enginetailor campaign init --help
python -m enginetailor campaign start <campaign-name>
python -m enginetailor campaign status --name <campaign-name>
```

See [the target lifecycle](docs/TARGET-LIFECYCLE.md),
[adaptation and startup](docs/USER-GUIDE.md) and [agent rules](AGENTS.md).

## Existing model paths

`main` also contains Llama, Qwen3, Qwen3.5, Pi05, WallOSS, Oasis and Flux VAE
paths, plus MLX, llama.cpp, SGLang and OMDepth integrations. Their dependencies,
support limits and gates are listed in the [source map](enginetailor/models/README.md).
A family directory does not establish qualification for a new target.

With the appropriate CUDA environment and local Qwen3-4B weights:

```bash
export ENGINETAILOR_MODEL_DIR=/absolute/path/to/Qwen3-4B
python -m enginetailor.models.qwen3.run "What is the capital of France? /no_think"
python -m enginetailor.models.qwen3.gate
```

On managed GPU hosts, run CUDA work through the required
[`gpu-run` lease](AGENTS.md#shared-gpu-leases).

## Evidence

New experiment evidence belongs in `runs/`; transferable mechanisms belong
in [recipes](recipes/INDEX.md). Previous research records and measurement boards
are preserved separately under the [archive policy](docs/ARCHIVE.md).

## License

[MIT](LICENSE) © 2026 Haiyan Qin. Derived code retains its upstream licenses;
see [NOTICE](NOTICE).

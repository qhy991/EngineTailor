# EngineTailor — one model, one engine

**AI agents that build and optimize inference engines for a fixed model,
hardware and workload.** Agents profile bottlenecks, reuse or specialize
kernels, and retain independently verified improvements. The Python package
is `omoe`.

[Get started](docs/USER-GUIDE.md#getting-started) ·
[Models](omoe/models/README.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Documentation](docs/README.md)

[![Parallel agent tasks and serial protected acceptance](docs/paper-figures/optimization-workflow.png)](docs/paper-figures/optimization-workflow.png)

*Agents propose changes; trusted checks decide what persists. Every outcome
feeds the next experiment.*

## Quick start

To start from the minimal complete substrate on a Mac or CPU workstation,
read [the substrate guide](docs/SUBSTRATE.md). It retains one Llama example,
the protected optimization method and reusable experience. `python -m
omoe.substrate` runs the complete CPU path without downloading weights.

Follow the [installation guide](docs/USER-GUIDE.md#getting-started) for your
hardware, then check the installation:

```bash
python -m omoe.smoke
```

With the Qwen3-4B CUDA environment and local weights ready:

```bash
export ANE_MODEL_DIR=/path/to/models/Qwen3-4B
python -m omoe.models.qwen3.run "What is the capital of France? /no_think"
python -m omoe.models.qwen3.gate
```

On managed GPU hosts, run CUDA commands through the required
[`gpu-run` lease](AGENTS.md#shared-gpu-leases).
[Other model commands →](omoe/models/README.md)

For a small Apple-silicon method rehearsal, use the
[one-command Qwen3-0.6B campaign](docs/reproduction/README.md). It launches the
Manager, Worker and independent Supervisor from a pinned target configuration.

## Models and workloads

Native paths cover **Llama, Qwen3, Qwen3.5 dense/MoE, Pi05, WallOSS,
Oasis and Flux VAE**. Integrations include **MLX, llama.cpp, SGLang TP2
and OMDepth**; Kimi SiTU provides an operator gate.
[Per-model scope and dependencies →](omoe/models/README.md)

## Results

[![Recorded optimization trajectories across eight target workloads](docs/paper-figures/optimization-trajectories.png)](docs/paper-figures/optimization-trajectories.png)

*Historical paper results. Each panel uses its own reference; heights are not
comparable across targets. Red branches retain failed or stopped candidates.*

[Result tables](docs/USER-GUIDE.md#experimental-results) ·
[Reproduce](docs/USER-GUIDE.md#reproducibility) ·
[Figure provenance](docs/paper-figures/README.md)

## Development

Read [AGENTS.md](AGENTS.md) to run bounded optimization tasks.
[The target lifecycle](docs/TARGET-LIFECYCLE.md) covers verification and
publication; [recipes](recipes/INDEX.md) capture reusable lessons, and
[runs](runs/README.md) preserve experiment evidence.

## License

[MIT](LICENSE) © 2026 Haiyan Qin. Derived code retains its upstream licenses;
see [NOTICE](NOTICE).

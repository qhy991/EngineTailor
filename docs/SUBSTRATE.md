# Minimal complete EngineTailor substrate

The Python namespace and source directory are `enginetailor`. Configuration
uses `ENGINETAILOR_*`. See [canonical naming](NAMING.md).

`base` is the generated starting workspace: one complete Llama example,
protected verification, bounded experiments, and reusable experience. The
multi-model implementation repository remains on `main`. Previous research
records are preserved separately under the [archive policy](ARCHIVE.md).

The shared `scripts/optimize.sh --config <experiment.json>` entry and launch
contracts are included in `base`. Concrete model/hardware launch adapters,
target presets and original-answer corpora stay on `main`. A new target first
needs its runnable original and trusted judges through the bring-up lifecycle;
the portable launcher does not make unsupported hardware work by changing a
configuration label. See `docs/reproduction/PORTABLE-EXPERIMENTS.md` on `main`
for configuration and NVIDIA broker setup.

## Run on a Mac or CPU workstation

Use Python 3.11 or newer and Git. In the full `main` repository, first install
the portable dependencies and generate the starting workspace:

```bash
python3 -m venv ../enginetailor-substrate-venv
source ../enginetailor-substrate-venv/bin/activate
python -m pip install -r environments/requirements-substrate.txt
ENGINETAILOR_PYTHON="$(command -v python)" bash scripts/make_base.sh --tests
git worktree add --detach ../enginetailor-base base
cd ../enginetailor-base
```

If you already have the generated `base` checkout, install its
`requirements.txt` in a virtual environment instead. Run these commands
**inside that generated checkout**, with the environment active:

```bash
python -m enginetailor.smoke
python -m enginetailor.substrate --output /tmp/enginetailor-substrate.json
python -m pytest tests
```

The default workload runs two real Llama layers with seeded **synthetic**
BF16 weights on CPU. It needs no checkpoint download, CUDA, Metal, model
service, Agent subscription, or C++ extension. It exercises checkpoint-shaped
weights → preparation → prefill → KV append → decode → greedy generation,
compares every step's logits to the existing frozen Llama reference, checks
split prefill and independent requests, convicts corrupted predictions, and
reports five warmed CPU wall-time samples. `SUBSTRATE CHECK PASS` is a
structural rehearsal result, **not** full-model `GATE PASS`, an M4 engine
qualification, or a speedup claim.

The existing op portfolio also includes optional `torch.compile` experiments.
Full smoke exercises those when installed; it can require a working host C++
toolchain. On the inspected M4/macOS 27 host, the stock linker could not parse
the new SDK's `arm64e.x1` stubs. Selecting the installed compatible SDK for the
process made the unchanged smoke pass:

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk python -m enginetailor.smoke
```

This is a host-specific workaround, not a globally required SDK or permission
to hide compiler failures. The complete Llama example itself never compiles.

You can exercise the same portable path with a **local Llama checkpoint**:

```bash
python -m enginetailor.substrate \
  --snapshot /absolute/local/llama-snapshot \
  --sha256-manifest /absolute/checkpoint-sha256.json \
  --prompt-ids 1,2,3,4 --steps 16 --output /tmp/llama-cpu-check.json
```

The manifest maps each checkpoint/config/tokenizer filename to its SHA256.
The command validates bytes, never downloads, uses BF16 CPU weights and numeric
token IDs, and explicitly retains its rehearsal scope. A large checkpoint can
exceed laptop memory. The original real-model Llama gates remain available for
their declared CUDA target; they do not silently become Mac gates.

## What is complete, and why each part remains

| Part | Existing source and responsibility |
|---|---|
| Selected forward | `enginetailor/models/llama/b300_bf16_b1/forward.py`: ordered attention and MLP; the portable example selects eager reference norm at construction |
| Weights and state | `weights.py`, `engine.py`, `enginetailor/checkpoint.py`, `kv_cache.py`, `sequence.py`: packing, checkpoint identity, cache length and request lifetime |
| Permanent reference | `enginetailor/models/llama/model.py`, `gate.py`, `gate_hf.py`: frozen oracle, independent HF cross-check, original target acceptance |
| Search and measurement | `enginetailor/harness.py`, `ops/registry.py`, `smoke.py`, `substrate.py`: reusable op experiments, import checks, complete CPU execution and phase timing |
| Governance | `orchestrate/`: contracts, intake, Manager/Worker/Supervisor lifecycle, guard, independent verify, archive, integrate and publish |
| Memory | `EXPERIENCE.md`, `recipes/`: retrieval evidence; neither is imported by a forward |
| Selection contracts | `engine_plan.py`, Llama `plan.py`, `quantization/`: existing plan and task-contract dependencies, not a new runtime superclass |

The historical directory name `b300_bf16_b1` is retained to preserve imports.
Its pure Torch binding is reused for the portable example. This does not
publish the B300 kernel binding, graph policy, or precision as a Mac target.
The three retained backend modules are actual dependencies of Llama's existing
compatibility path; upstream CUDA libraries remain optional. The `gdn` op is
part of the existing shared smoke registry, not a second model engine.

Unrelated model families, native CUDA sources, service/deployment platform,
external-provider overlays, active campaigns and historical measurement tools
are excluded. Model runtime closure is distinct from method workspace size:
the latter deliberately includes the reusable recipe library and control tests.
The multi-target guard/acceptance registries are trusted tools; their absent
family entries do not cause those runtimes to be installed or imported.

## Review and generate the base safely

From a committed infrastructure branch, review the actual projection without
moving `base` or `main`:

```bash
ENGINETAILOR_PYTHON=/absolute/venv/bin/python \
  bash scripts/make_base.sh --check --tests --source-ref HEAD
```

After the infrastructure change is reviewed and landed on `main`:

```bash
ENGINETAILOR_PYTHON=/absolute/venv/bin/python bash scripts/make_base.sh
git worktree add ../enginetailor-base base
```

Generation checks the exact reviewed path inventory and runs smoke plus the
complete CPU example **inside the projected checkout before committing base**.
It fails on newly unclassified paths. `base` retains its forward history and
receipt; existing campaigns keep their old immutable substrate commits.
The receipt also binds the two presentation copies: this guide becomes base's
`README.md`, and the portable dependencies become base's `requirements.txt`.
No runtime, reference or judge source is generated or rewritten.

## From substrate to one real target

1. Fix model revision, actual hardware, precision, workload, metric and budget.
2. Bring up the selected model through an isolated campaign/task, independently
   cross-check its reference, and register its trusted gate and exact source
   closure. The Llama example is a starting implementation, not required ancestry
   for every future model. Reuse upstream models/kernels when appropriate.
3. Record a target-local baseline and measured headroom. Retrieve recipes and
   re-test their mechanisms; a different device inherits no previous verdict.
4. Dispatch bounded workers. Independently run guard → smoke → target gate,
   negative control and paired timing. Archive every terminal outcome.
5. Qualify the exact final campaign tip, then promote and publish its closure.

Read `docs/TARGET-LIFECYCLE.md` for the lifecycle. The authoritative
agent rules remain `AGENTS.md`. Campaign launches still require `tmux`, an
authenticated Codex CLI, and the target's hardware/lease environment; the CPU
example does not pretend to launch an autonomous optimization campaign.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/enginetailor-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/enginetailor-banner-light.svg" />
    <img alt="EngineTailor" src="./assets/enginetailor-banner-light.svg" width="340" />
  </picture>
</p>

<p align="center"><em>One model, one engine</em></p>

[English](README.md) · [简体中文](README.zh-CN.md)

**AI agents that build and optimize inference engines for a fixed model,
hardware and workload.** Agents profile bottlenecks, reuse or specialize
kernels, and retain independently verified improvements.

The Python package and command entry are `enginetailor`; configuration uses
`ENGINETAILOR_*`. [Naming](docs/NAMING.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Model source map](enginetailor/models/README.md) · [Documentation](docs/README.md)

## Choose how to use it

| Your goal | Start here |
|---|---|
| Optimize a prepared target | Follow the quick start below from `main` |
| Run a qualified engine | Use its `target/<target-id>` branch and included README |
| Add a model or hardware target | Read the [adaptation guide](docs/reproduction/PORTABLE-EXPERIMENTS.md) and [model support map](enginetailor/models/README.md) |
| Explore without downloading weights | Follow the [minimal substrate tutorial](docs/SUBSTRATE.md) |

## Prepare before launching

Clone `main` and run the commands below from the repository root:

```bash
git clone --branch main https://github.com/qhy991/EngineTailor.git
cd EngineTailor
```

This example targets **Qwen3-0.6B BF16 on Apple M4 with 16 GiB memory**, with
batch 1, a 512-token input and 128-token output performance workload.
Other targets need a matching configuration.

You need:

- A clean, committed `main` checkout; Git, tmux and Python 3.10 or later.
- An authenticated Codex CLI supporting your selected agent model.
- `uv` for the pinned environment, or a prepared environment selected through `ENGINETAILOR_PYTHON`.
- Complete local `Qwen/Qwen3-0.6B` weights, tokenizer and configuration at revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.

The launcher prepares pinned dependencies and freezes original answers for
correctness comparisons. It does not download weights; you do not need to
write reference answers yourself. See [Mac setup](docs/reproduction/MAC-OPTIMIZATION.md).

## Prepare the workload and test method

**The preset below already includes its tests. For your own task, prepare these three inputs first.**
`--config` selects the complete experiment; the manager chooses bounded optimization directions within it.

| Input | What to define | Prepared example |
|---|---|---|
| Experiment configuration | Model, hardware, precision, batch, input/output range, context and cache policy; references to the files below | [optimization-v2.json](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| Real-question suite | Representative complete inputs, unique IDs, review criteria, generation/stopping rules and fixed multimodal assets where applicable | [optimization-qa.json](targets/qwen3-06b-m4-bf16/optimization-qa.json) |
| Objective and test protocol | Primary metric, exact commands, timing boundaries, warmups/repeats/pairing, quality checks, stability rule and budget | [OBJECTIVE.md](targets/qwen3-06b-m4-bf16/OBJECTIVE.md) |

This excerpt from the preset defines its timing shape; the complete configuration also binds model, environment and resources:

```json
{
  "workload": {
    "batch": 1,
    "prompt_tokens": 512,
    "steps": 128,
    "max_context": 2048
  }
}
```

The primary metric is synchronized decode time per token, excluding prefill,
with two warmups and five repeats. Correctness uses 16 real bilingual questions,
generating at most 160 tokens until checkpoint EOS or the budget. The suite's
generation bound and the performance shape's output length serve different purposes.
For time to first token, full-request latency or throughput, select a target with
the corresponding measurement support and specify cache reuse, queueing and
aggregation across cases.

You provide requirements and questions, **not original model answers**. Before source
optimization, the launcher runs the original engine and freezes complete outputs.
The manager compiles each task, workers compare complete answers, and the supervisor
independently verifies results. Numerical checks, semantic review and performance
measurement each retain their own acceptance rules.

The current adapter and numerical judge pin the shape, question suite and its hash.
**Custom lengths, questions, sampling or metrics require trusted test adaptation before launch; editing JSON alone is insufficient.**
Preserve old experiment files, use a new experiment name, and review and commit the
prepared files before preflight. See [workload and test preparation](docs/reproduction/PREPARE-WORKLOAD.md)
for the concrete steps and protocol checklist.

## Start an optimization run

These commands use the prepared Qwen3/M4 preset. After preparing the inputs and
environment above, replace the snapshot path with yours and run preflight:

```bash
bash scripts/optimize.sh --help
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --check --snapshot /absolute/path/to/Qwen3-0.6B-snapshot
```

Then launch an eight-hour run with at most twelve tasks:

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --name my-qwen3-m4-run \
  --snapshot /absolute/path/to/Qwen3-0.6B-snapshot \
  --agent codex --model gpt-6.1-sol --effort xhigh \
  --max-hours 8 --max-tasks 12
```

**`--model` selects the Codex agent; `--config` fixes the inference model.**
Preflight may prepare dependencies but does not launch optimization.
The launch command returns once the manager is active; work continues in tmux.
Repeat the same command to resume saved settings. A new budget or configuration
needs a new run name; resuming does not reset the deadline.

Agents profile bottlenecks, try bounded changes and compare complete answers
with frozen originals. Improvements need independent quality and performance
checks. Final qualification and delivery preserve the runnable version and its
evidence; a budget stop can leave search incomplete.

## Follow progress and use the result

Inspect saved progress without preparing the environment again:

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --name my-qwen3-m4-run --status
```

Watch the manager:

```bash
tmux attach -t enginetailor-mgr-my-qwen3-m4-run
```

Detach with **Ctrl+b, then d**; work continues. Plans and original answers are
in `campaigns/<name>/`; archived task reports, measurements and answer comparisons
are in `runs/<slug>/`.

To run a delivered engine, obtain its `target/<target-id>` checkout and follow
that checkout's README for dependencies, pinned weights and qualification notes.
From the prepared target checkout:

```bash
python run.py check --snapshot /absolute/path/to/pinned/weights
python run.py infer --snapshot /absolute/path/to/pinned/weights --prompt 'Which school does Harry Potter attend?'
python run.py bench --snapshot /absolute/path/to/pinned/weights
python run.py status
```

Inference needs no agent or tmux session. `status` reports qualification for
the exact commit. See the [qualified Qwen3 M4 delivery](campaigns/m4-standalone-confirmation/DELIVERY.md)
for a concrete target. The optimization launcher does not push to GitHub.

## Other models and hardware

| Target | Guide |
|---|---|
| Qwen3 on Apple M4 | [Mac optimization](docs/reproduction/MAC-OPTIMIZATION.md) |
| Qwen3 on NVIDIA | [Portable configuration](docs/reproduction/PORTABLE-EXPERIMENTS.md), [B300 preset](docs/reproduction/QWEN3-B300.md) |
| Other models and workloads | [Actual support and source paths](enginetailor/models/README.md), [installation and adaptation](docs/USER-GUIDE.md) |

A configuration label alone does not add model support. New targets need a
working reference and correctness checks before optimization. Broker-managed
NVIDIA hosts use the required [`gpu-run` leases](AGENTS.md#shared-gpu-leases).

## Learn more

- [Framework comparison tables](docs/FRAMEWORK-COMPARISON.md): MiniCPM5, Qwen3, Llama 3.1, Qwen3.5 and GLM-5.2 against SGLang, llama.cpp and other peers, with dates, precision, answer quality and historical-source limits. Includes new Qwen3-0.6B measurements on M4.
- [MiniCPM5 DSpark on Apple M4](docs/experiments/MINICPM5-M4-DSPARK.md): twelve real tasks, seven performance directions, one independently verified 67.85% source latency improvement, and the limits of the delivered version.
- [MiniCPM5 / Apple M4 experiment](docs/experiments/MINICPM5-M4.md): complete case study, explored directions, result figure and reproduction evidence.
- [Architecture](docs/ARCHITECTURE.md) and [philosophy](docs/PHILOSOPHY.md): how the system is organized.
- [Documentation map](docs/README.md), [optimization recipes](recipes/INDEX.md) and [experiment archives](runs/README.md).

## Acknowledgments

Thanks to [Humanize (hmz)](https://github.com/humanfia/humanize) and its
contributors for the agent flow framework used by EngineTailor's optional
Humanize executor, including Ralph loop execution.

[MIT](LICENSE) © 2026 Haiyan Qin. Derived code retains upstream licenses; see [NOTICE](NOTICE).

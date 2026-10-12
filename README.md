# EngineTailor — one model, one engine

**AI agents that build and optimize inference engines for a fixed model,
hardware and workload.** Agents profile bottlenecks, reuse or specialize
kernels, and retain independently verified improvements.

The Python package and command entry are `enginetailor`; configuration uses
`ENGINETAILOR_*`. [Naming](docs/NAMING.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Model source map](enginetailor/models/README.md) · [Documentation](docs/README.md)

## Choose a branch

| Need | Branch |
|---|---|
| Run an already qualified engine | `target/<model-hardware-workload>` |
| Develop the method or inspect experiment evidence | `main` |
| Start a new target from the generated substrate | `base` |

Only these are long-lived public branch roles. `campaign/*`, `task/*` and
`codex/*` are temporary working branches, removed after their work and exact
evidence have been preserved. Retired `model/*` and release-preparation branches
are archived externally; they are not deployment choices.

For previous research branches, use the [offline migration catalog](migrations/research-branches-20261004/README.md).
It covers 24 source candidates with reproducible conversion and static checks;
hardware qualification remains required before deployment or optimization admission.

## Qwen Image 2.1 on Apple M4: experimental snapshot

The [fc25 archive](runs/qwen-image21-fc25-snapshot/README.md) preserves exact
candidate source, pinned dependencies, frozen reference images and raw
measurements for both image sizes. It is an explicit experimental selection;
formal target qualification and stable-gain admission remain unverified.

Measured on Apple M4 / 16 GiB with Python 3.14.3 and MLX 0.32.3, using the
same English prompt, seed 42, 40 steps, linear scheduler, guidance 1 and
the original mixed q4/BF16 precision with `low_ram=true`:

| Size | Stock median | fc25 median | Paired time reduction |
|---|---:|---:|---:|
| 512×512 | 211.431 s | 208.325 s | 1.469% |
| 1024×576 | 476.903 s | 446.672 s | 6.339% |

Each value uses two draws per implementation in stock/fc25/fc25/stock order.
Times include model loading, compilation, full generation, saving and process
exit. All eight decoded images match the frozen stock references exactly.
Two pairs only provide exploratory evidence, with exact sign-flip p=0.25.
They do not establish qualified deployment or a hardware performance ceiling.

After following the archive's [installation and weight-download instructions](runs/qwen-image21-fc25-snapshot/README.md#install-and-check),
run either size from the repository root:

```bash
.venv-qwen-image21/bin/python runs/qwen-image21-fc25-snapshot/run.py bench \
  --snapshot ./qwen-image21-weights --size 512x512 \
  --implementation fc25 --output ./results/fc25-512-run1

.venv-qwen-image21/bin/python runs/qwen-image21-fc25-snapshot/run.py bench \
  --snapshot ./qwen-image21-weights --size 1024x576 \
  --implementation fc25 --output ./results/fc25-wide-run1
```

Use `--implementation stock` with a new output path for the original upstream
selection. The archive also provides a CPU preflight and a bounded paired
comparison command. Weights are not included.

## Campaigns and tasks: where branches start

A **campaign** optimizes one fixed model revision, hardware, precision and
workload. A **task** tries one bounded optimization inside that campaign.

**Each task does not restart from `base`.** A new target campaign pins a reviewed
`base` commit; its tasks branch from the campaign's current accepted commit.
Verified improvements accumulate, while rejected candidates leave that tip
unchanged. An existing trusted target can instead start from an exact `main`
commit; the Qwen3 Mac preset uses this existing-target route. The MiniCPM5
campaign instead starts from `base` and records its reviewed model bring-up.

```mermaid
flowchart TD
    A[Prepare target and environment] --> B[Pin campaign starting commit]
    B --> C[Freeze original answers to real questions]
    C --> D[Profile bottlenecks and retrieve reusable solutions]
    D --> E[Manager writes a bounded TASK]
    E --> F[Worker branches from current campaign tip]
    F --> G[Optimize, compare answers and measure performance]
    G --> H[Supervisor independently verifies and archives]
    H -->|Accepted| I[Update campaign tip]
    H -->|Rejected| J[Keep tip and record lesson]
    I --> D
    J --> D
    D -->|Stop conditions met| K[Terminal report and eligible final qualification]
```

Only the qualified final target implementation is promoted to `main`. `base`
is a one-way generated projection of reusable infrastructure; nobody develops
on it or merges it back into `main`. Experiment-specific questions, standard
answers and measurements stay with their experiment. Budget exhaustion is
recorded as incomplete, not proof that optimization is finished.

## Prepare before launching

| Prepare | Required content | Recorded in |
|---|---|---|
| Model and weights | Exact revision, precision, tokenizer/processor and complete local checkpoint | Target configuration and checkpoint hashes |
| Hardware and environment | Actual device, memory, device count, drivers/runtime and pinned packages | Target configuration, dependency lock and environment probe |
| Workload | Input/output regime, context, batch/concurrency, generation/stopping rules and multimodal assets where applicable | Objective and TASK contract |
| Real questions | Meaningful Chinese/English inputs representative of the workload, with fixed templates and assets | Experiment-specific suite selected before optimization |
| Original execution and judges | Working loading, forward, state/cache and generation; independently checked reference, registered gate, negative control, benchmark and profiler | Target implementation and trusted verification tools |
| Objective and budget | Primary metric, SLA/guardrails, prospective gain rule, wall time, task count and worker concurrency | `OBJECTIVE.md`, campaign configuration and TASK |
| Reuse evidence | Reviewed upstream candidates, exact versions, applicable recipes and measured headroom before source trials | Ecosystem intake and profiling evidence |
| Agent and tools | Git, tmux, authenticated Codex supporting the chosen model/effort, and accelerator leases where required | Launcher options and runtime receipt |

You supply inputs and target requirements. The launcher/manager records machine
probes and source identities, generates original answers, profiles bottlenecks
and prepares bounded tasks. **You do not hand-write standard model answers.**
Each campaign freezes its own original-output corpus before source optimization.
A new model/hardware target needs a working reference and trusted gate adaptation
first; a model-family folder or a changed JSON label does not establish support.

## One command on different hardware

The public entry is `scripts/optimize.sh --config <experiment.json>`. The same
launcher handles environment preparation, immutable source selection, intake,
experiment-owned original answers, and the tmux optimization loop. It does not
select a model or hardware backend by inspecting the host.

| Configuration | Runtime adapter | Resource policy | Validation status |
|---|---|---|---|
| [Mac example](targets/qwen3-06b-m4-bf16/optimization-v2.json) | `mlx_qwen3` | One worker and a Metal measurement lock | Local M4 preflight tested |
| [MiniCPM5 local-agent experiment](targets/minicpm5-2b-m4-bf16-agent-v1/experiment.json) | `mlx_minicpm` | One worker, Metal lock, 18-hour wall budget | New-model bring-up; [campaign instructions and evidence](campaigns/minicpm5-m4-agent-18h/README.md) |
| [NVIDIA template](docs/reproduction/qwen3-cuda.example.json) | `cuda_qwen3` | Existing `gpu-run` broker; admitted physical device | Launch contracts tested; fill host facts and qualify on NVIDIA |
| [Qwen3-4B B300 preset](targets/qwen3-4b-b300m3-b1-bf16-pp4k8k-tg128/experiment.json) | `cuda_qwen3` | One worker, bounded broker stages | Exact prepared target; see [launch, continuation and delivery](docs/reproduction/QWEN3-B300.md) |
| Another architecture/model | A reviewed module in `orchestrate/experiment_adapters/` | Explicit resource admission | Requires its reference, gate and semantic execution adaptation |

Runtime support remains explicit. A launch adapter is a preparation boundary,
not a universal engine class and not proof that an arbitrary model works.
See [the portable experiment guide](docs/reproduction/PORTABLE-EXPERIMENTS.md)
for the configuration contract, NVIDIA preparation, and extension requirements.

## Example: launch the prepared Mac target

Run from a clean, committed **`main` checkout**. The prepared preset is
**Qwen3-0.6B BF16, Apple M4 / 16 GiB, batch 1, prompt 512 / output 128,
context 2048**. Other targets require their own adaptation.

1. Have Git, tmux and an authenticated Codex CLI installed. The launcher prefers
   the desktop application's bundled CLI when present; `--codex-bin` selects an
   explicit executable. The selected agent model must work with that CLI.
2. Install `uv` to let the script prepare an isolated Python 3.14 environment,
   or set `ENGINETAILOR_PYTHON` to a prepared pinned environment's `bin/python`.
   Initial environment preparation may need network access; model weights stay
   offline and are never downloaded by the launcher.
3. Prepare local `Qwen/Qwen3-0.6B` weights at revision
   `c1899de289a04d12100db370d81485cdf75e47ca`, including config, tokenizer,
   generation config and weight files. Pass the directory with `--snapshot`.
4. Choose a new name for an independent run. Review the files below and commit
   any reviewed changes before starting. Keep running experiments' targets,
   questions, generation settings and original answers fixed.

| Prepared file | Purpose |
|---|---|
| [optimization-v2.json](targets/qwen3-06b-m4-bf16/optimization-v2.json) | Model, hardware, workload, adapter, Python, source, resource policy, suite, intake and budget |
| [OBJECTIVE.md](targets/qwen3-06b-m4-bf16/OBJECTIVE.md) | Scope, allowed source, acceptance rules and manager instructions |
| [optimization-qa.json](targets/qwen3-06b-m4-bf16/optimization-qa.json) | This preset's 16 real Chinese/English questions; not a universal suite |
| [requirements-mac.lock](environments/requirements-mac.lock) | Exact dependency versions |
| [ecosystem/intake.json](targets/qwen3-06b-m4-bf16/ecosystem/intake.json) | Reviewed upstream reuse candidates and evidence |

Start optimization with one command:

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --name my-qwen3-m4-run \
  --snapshot /absolute/path/to/Qwen3-0.6B-snapshot \
  --agent codex --model gpt-6.1-sol --effort xhigh \
  --max-hours 8 --max-tasks 12
```

**`--model` selects the Codex agent model, not the inference model.** The inference
model is pinned in the selected config; `--snapshot` must match it. This preset
uses one active worker to serialize measurements on the local GPU.

```bash
bash scripts/optimize.sh --help
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json \
  --check --snapshot /absolute/path/to/Qwen3-0.6B-snapshot
```

`--help` performs no setup. `--check` may prepare the environment and checks
hardware, packages and local weights; it does not create a campaign, generate
answers or launch tmux. It does not prove model-service access or full-model
correctness; those are exercised during launch and baseline validation.

On launch the script pins source, registers intake, freezes original answers
once, and starts loop, manager and supervisor sessions. It returns after a
tracked manager Goal records actual model activity. Optimization continues in
tmux. Re-run the same command to resume with saved settings; use a new name for
a different agent model or budget. Changing the inference target requires a
new reviewed target configuration and adaptation.

Existing schema-1 campaigns keep their original configuration and launcher so
their source receipts and frozen answers remain valid. Start new runs through
the portable entry. If the host needs `SDKROOT` or a vendor-specific environment,
prepare it explicitly; the portable launcher does not choose a macOS SDK or
install a CUDA stack by guessing from the machine.

Fixed measurements are separate: `bash scripts/experiment_mac.sh` runs the
measurement protocol, `--ablations` adds prepared BF16 comparisons, and `--qa`
inspects answers. See [the optimization runbook](docs/reproduction/MAC-OPTIMIZATION.md)
and [measurement guide](docs/reproduction/MAC-EXPERIMENT.md).

## What happens in each optimization task

1. The manager selects a measured bottleneck, consults recipes and upstream
   implementations, and writes `TASK.md`: source base, allowed files, gate,
   metric, acceptance rule and time/candidate budget.
2. A worker receives a `task/<slug>` branch, worktree and tmux session. It runs
   smoke and baseline checks, changes only permitted source, and measures
   alternating baseline/candidate pairs under the accelerator lock or lease.
3. The worker compares complete candidate answers with the frozen originals and
   records semantic verdicts and reasons. Equivalent wording and unchanged
   original factual mistakes are acceptable. Regression, uncertainty or an
   incomplete review blocks acceptance. Numerical checks also use real inputs;
   synthetic shapes remain useful for timing and operator diagnostics.
4. The supervisor checks source boundaries, smoke and review provenance, then
   independently reruns the registered gate and negative control. A numerical
   PASS alone does not replace semantic review.
5. Eligible improvements enter `campaign/<name>`; every terminal result is
   archived, including rejects. The manager updates its plan and continues.

**The semantic baseline stays fixed for the campaign. Performance comparisons
use each task's immutable dispatch base.** This prevents accumulated answer
drift while measuring incremental improvements fairly.

## Follow progress and find results

```bash
tmux attach -t enginetailor-mgr-my-qwen3-m4-run
# Detach without stopping work: Ctrl+b, then d.

# Use the selected pinned Python environment:
python -m enginetailor campaign status --name my-qwen3-m4-run --manager-json
```

| Location / session | Contents |
|---|---|
| `campaigns/<name>/PLAN.md` and `campaign_state.json` | Plan, phase, active tasks and terminal status |
| `campaigns/<name>/original-output/` | This experiment's original answers and provenance |
| `campaigns/<name>/launch.json` and `agent-runtime.jsonl` | Agent settings, budget and exact CLI path/version |
| Worker `RESULT.md` and `runs/<slug>/` | Report, answer comparisons and measurements; final archive lands on `main` |
| `enginetailor-mgr-<name>` | Manager agent: plan and dispatch |
| `enginetailor-<slug>` | Worker agent: one bounded optimization |
| `enginetailor-sup-<name>` | Independent verification and integration |
| `enginetailor-loop-<name>` | Keeps manager and supervisor sessions alive |

A provisional speedup is not an accepted result: check verification and
integration status. Final target publication needs exact-tip qualification;
deployment also needs the exported target's hardware requalification. The
launcher does not push to GitHub.

## Bring a different model, hardware or workload

Prepare a schema-2 experiment config and the checklist above using the
[portable experiment guide](docs/reproduction/PORTABLE-EXPERIMENTS.md), [adaptation guide](docs/USER-GUIDE.md),
[model source map](enginetailor/models/README.md) and
[ecosystem intake workflow](docs/ECOSYSTEM-INTAKE.md).

When that target's original path and judges are ready, use the same entry:

```bash
ENGINETAILOR_PYTHON=/absolute/path/to/prepared-env/bin/python \
bash scripts/optimize.sh --config targets/my-target/experiment.json \
  --snapshot /absolute/path/to/pinned-snapshot \
  --name my-target-run --model gpt-6.1-sol --effort xhigh
```

For an entirely new engine with no runnable original yet, first use the
bring-up lifecycle below from `base`; establish the reference and trusted gates
before freezing answers and starting source optimization. The launcher cannot
manufacture a trusted judge simply from a new model or hardware name.

After the trusted substrate, target objective, runtime/gate adaptation and
reviewed intake are ready, initialize once from `main` with the prepared target
environment:

```bash
bash scripts/make_base.sh
python -m enginetailor campaign init \
  --name my-new-target \
  --target-id my-model-hardware-workload \
  --objective targets/my-target/OBJECTIVE.md \
  --substrate-ref base \
  --optimization-intake targets/my-target/ecosystem/intake.json
```

Then one script starts its manager/supervisor loop:

```bash
ENGINETAILOR_VENV=/absolute/path/to/prepared-venv \
ENGINETAILOR_MODEL_DIR=/absolute/path/to/local-checkpoint \
ENGINETAILOR_CODEX_BIN=/absolute/path/to/supported/codex \
ENGINETAILOR_MANAGER_MODEL=gpt-6.1-sol \
ENGINETAILOR_MANAGER_EFFORT=xhigh \
ENGINETAILOR_CAMPAIGN_WORKER_MODEL=gpt-6.1-sol \
ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=xhigh \
bash orchestrate/campaign/loop_start.sh my-new-target
```

The generic loop does not provision dependencies or automatically invent model
adapters and trusted gates. The objective must instruct the manager to freeze
original answers before source edits and require review in every task. Follow
[AGENTS.md](AGENTS.md#real-question-correctness-protocol-every-optimization-experiment)
and [the target lifecycle](docs/TARGET-LIFECYCLE.md). On broker-managed GPU hosts,
configure and use the required [`gpu-run` leases](AGENTS.md#shared-gpu-leases).

## Use a completed target

Each qualified `target/<target-id>` branch is an independently usable source
snapshot with a generated README, dependency lock and `run.py`. After following
its environment and local-weight preparation:

For the qualified Qwen3-0.6B BF16 Apple M4 target, clone only its delivery:

```bash
git clone --single-branch --depth 1 \
  --branch target/qwen3-06b-m4-bf16-p512-o128 \
  https://github.com/qhy991/EngineTailor.git qwen3-m4
cd qwen3-m4
```

Follow this checkout's README to install pinned dependencies and supply weights.
It contains the selected engine and its verification tools, without campaign
managers, experiment archives or other targets. Then run:

```bash
python run.py check --snapshot /absolute/path/to/pinned/weights
python run.py infer --snapshot /absolute/path/to/pinned/weights --prompt '哈利·波特在哪所学校上学？'
python run.py bench --snapshot /absolute/path/to/pinned/weights
python run.py status
```

The current M4 delivery contains 28 files totaling 130,439 Git blob bytes,
including its generated documentation and manifest (weights and third-party
dependencies are separate). It retains the selected compiled decoder block.
The [delivery record](campaigns/m4-standalone-confirmation/DELIVERY.md) binds
the exact hardware-qualified commit, complete-answer checks and packaging study.

The entry selects the accepted implementation automatically. Its exact-commit
hardware qualification lives in a Git note and a hashed evidence receipt on
main; fetch qualification notes as described by the target README. Missing
notes report `unverified_here`. Agents create and qualify these deliverables
using the mandatory [target delivery contract](docs/TARGET-DELIVERY.md).

## Use a local model with Claude Code (experimental)

You can use an existing Claude Code installation as the agent client. On an
Apple Silicon Mac, [the local example](scripts/serve_mlx_anthropic.py) loads
**Qwen3-0.6B BF16** once through EngineTailor's existing `public` MLX runner and
exposes an Anthropic Messages API at `http://127.0.0.1:18134`. Claude Code
executes file and command tools, then returns their results to the local model.
The server itself never executes tools.

This example runs from the full **`main` checkout**. It is a bounded integration
demo, separate from the qualified M4 `target/*` delivery above. It does not
select that target's optimized implementation or certify another model,
hardware, context length, or agent workload.

**1. Prepare the environment and weights.** Reuse a prepared MLX environment,
or create one with Python 3.12 on macOS arm64:

```bash
git clone --branch main https://github.com/qhy991/EngineTailor.git
cd EngineTailor
python3.12 -m venv .venv-claude
source .venv-claude/bin/activate
python -m pip install 'mlx==0.31.2' 'mlx-lm==0.31.3' 'transformers==5.17.0'
```

Use an existing complete BF16 snapshot at revision
`c1899de289a04d12100db370d81485cdf75e47ca`. If you need the weights, download
that exact revision; the command prints its local snapshot path:

```bash
hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca
```

Keep the Hugging Face cache layout, including the revision-named directory.
The server validates the local snapshot and never downloads weights at startup.

**2. Start the local model service.** In the repository terminal, pass the
snapshot path printed above. Use the same local token in both terminals:

```bash
export ANTHROPIC_AUTH_TOKEN='local-demo-token'
python scripts/serve_mlx_anthropic.py \
  --snapshot /absolute/path/to/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --max-context 4096
```

Wait for `Listening on http://127.0.0.1:18134`. Check readiness with
`curl http://127.0.0.1:18134/health`. The model stays loaded, each request gets a
fresh KV cache, and one request runs at a time. The server holds the existing
Metal lock at `~/.cache/enginetailor/metal-measure.lock`; an active owner blocks
startup. Use the existing `ENGINETAILOR_ACCELERATOR_LOCK` setting if your
prepared environment uses another lock. Press **Ctrl+C** to release the model
and lock. Complete request logging is opt-in with `--records-dir`.

**3. Connect your existing Claude Code.** In another terminal, create a small
file, then ask the local model to read it through Claude Code's real `Read`
tool:

```bash
mkdir -p /tmp/enginetailor-claude-demo
cd /tmp/enginetailor-claude-demo
python3 -c 'import secrets; from pathlib import Path; Path("nonce.txt").write_text("ET_LOCAL_" + secrets.token_hex(6) + "\n")'

ANTHROPIC_BASE_URL=http://127.0.0.1:18134 \
ANTHROPIC_AUTH_TOKEN=local-demo-token \
ANTHROPIC_API_KEY='' \
ANTHROPIC_DEFAULT_HAIKU_MODEL=enginetailor-qwen3-06b-local \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=256 \
MAX_THINKING_TOKENS=0 \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude -p 'Use Read on /tmp/enginetailor-claude-demo/nonce.txt, then return its actual contents.' \
  --model enginetailor-qwen3-06b-local \
  --tools Read --allowedTools Read --permission-mode dontAsk \
  --safe-mode --setting-sources '' --no-session-persistence
```

These settings apply to this invocation. The demo disables customizations and
restricts the available tools to keep the prompt small. To try interactive
file editing, omit `-p` and its prompt, use `--tools Read,Edit,Bash`, and omit
`--allowedTools Read --permission-mode dontAsk`; Claude Code then uses its
normal permission prompts.

**Observed support and limits.** Local tests used Claude Code **2.1.226**,
Apple M2 **16 GB**, MLX **0.31.2**, MLX-LM **0.31.3**, and Transformers **5.17.0**.
Actual `Read` and tool-result roundtrips worked. An explicitly guided
`Read → Edit → Bash` repair changed a small function and passed an independent
test. Natural-language repair, arithmetic, exact-output formatting, and path
selection also failed in other probes. Qwen3-0.6B is an integration example;
these observations do not establish reliable coding-agent quality.

The default full tool set used **17,477 input tokens** in the tested client.
It exceeded the demo's 4096-token limit. The tested Claude Code version assumes
200K for this custom model ID; that display does not describe the backend.
The server enforces its actual limit and rejects overflow. A separate
20K-context diagnostic ran but still failed the file task. Start with the necessary tools; increasing
`--max-context` alone does not make a workload qualified. The adapter supports
text and client-side tool blocks, greedy non-thinking generation, `auto`/`none`
tool selection, and at most 512 output tokens. Unsupported content, enabled
thinking, custom stops, and other tool-selection modes fail explicitly.
Client caching and effort annotations do not change greedy decoding.
It implements `/v1/messages`, streaming events, token counting,
`/v1/models`, and `/health`.

Claude Code requires the [Anthropic Messages protocol](https://code.claude.com/docs/en/llm-gateway-protocol),
so the existing OpenAI-compatible CUDA server is a different client interface.
Anthropic [does not support non-Claude models through gateways](https://code.claude.com/docs/en/llm-gateway).
This example's compatibility is maintained and tested by EngineTailor.

## Explore the minimal substrate without weights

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

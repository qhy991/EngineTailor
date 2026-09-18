# omoe — One Model One Engine

**omoe** is an **agent-native LLM inference substrate**: instead of one
general-purpose engine for every model, it builds the *best possible engine for
one specific `(model, hardware, workload)` target* — reusing community kernels
where they win, writing custom code only where measurement proves headroom, and
accepting every change against a trusted correctness oracle.

What makes it different is *who does the optimizing*: the substrate is designed
so **AI agents optimize it autonomously**. A single command launches an
**optimization campaign** — a long-lived manager agent plans and dispatches
bounded worker agents into isolated git worktrees, and a deterministic
supervisor independently verifies, integrates eligible source into one target
campaign lane, and archives every result on `main`, with the human out of the
routine loop.

> **North star → [PHILOSOPHY.md](PHILOSOPHY.md)** · code map →
> [ARCHITECTURE.md](ARCHITECTURE.md) · operating rules → [AGENTS.md](AGENTS.md)
> · research protocol → [EXPERIMENT.md](EXPERIMENT.md) · guided technical story
> → [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)

## Agent entry point

If you are an Agent entering this repository, read [AGENTS.md](AGENTS.md)
before changing files and identify your role. An **orchestrator** receives a
target and owns the campaign; a **worker** receives one compiled task in an
isolated worktree; a **reviewer** inspects evidence without changing refs. Do
not begin target optimization by editing the current `main` checkout.

Every new target uses this source-control lifecycle:

```text
main (canonical source + evidence + reusable knowledge)
  |
  | scripts/make_base.sh: one-way, manifest-locked projection
  v
base@immutable
  |
  v
campaign/<name>  (one fixed model + hardware + workload)
  |
  +--> task/<slug> --> independent verify --> eligible source back to campaign
  |                                      `--> every outcome archived on main
  |
  `--> final read-only qualification --> bounded target delta to main
                                           + refreshed base
                                           + orphan target/<target-id>
```

Branch ownership is deliberate:

| Ref | What belongs there | Lifetime |
|---|---|---|
| `main` | Trusted shared infrastructure, every task's provenance, curated recipes, and each target's final qualified implementation | Permanent |
| `base` | The exact reviewed minimal starting inventory in `base-manifest.paths`, after `base-manifest.exclude` | Generated; never edit or merge back |
| `campaign/<name>` | Verified intermediate source for one immutable target tuple | Until qualification and audit finish |
| `task/<slug>` | One bounded experiment and its handoff artifacts | Disposable after exact archive checks |
| `target/<target-id>` | Parentless, manifest-bound deployable runtime closure for one target | Stable publication ref |

This distinction prevents repository growth from following the number of
experiments. Every task result is retained as evidence, but routine rejected
source is not kept live. The maintained runtime portfolio contains only the
winner, a required rollback, and measured conditional alternatives; a
transferable mechanism belongs in `recipes/`. A new path cannot silently enter
`base`: projection fails until an owner explicitly classifies it in the two
base manifests.

Before the first dispatch, normalize the exact target tuple and perform the
runtime-neutral online ecosystem intake. Search for applicable runtimes,
kernel libraries, schedulers, compiler paths, and model-specific projects;
pin and review candidates, then register the intake. This is mandatory for
SGLang, native CUDA, MLX/Metal, vLLM, and future runtimes alike. Offline and
no-match outcomes are valid when explicitly recorded. See
[docs/ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) and the
[campaign launch guide](#launching-a-campaign-step-by-step).

## Highlights

- **Autonomous optimization campaigns** — LLM manager + deterministic
  supervisor + budgeted worker agents; independent verification, target-lane
  integration, and main provenance; the human writes one objective file and
  reads the summary ([guide below](#campaign-mode--autonomous-optimization)).
- **Bounded target isolation** — every target starts from a manifest-locked
  minimal `base`, experiments on its own campaign/task branches, and publishes
  a strict orphan `target/<target-id>` runtime closure.
- **Correctness is read, not judged** — every change must pass a one-command
  end-to-end gate: teacher-forced top-1 agreement **≥98%** against a sacred
  reference oracle, a semantic probe, batched/prefix regressions, and
  median-of-5 timing. Faster-but-wrong is a failed task by construction.
- **Measured wins across 6 models × 6 hardware platforms** — from B200
  datacenter GPUs to Jetson robots to Apple silicon; anchored against SGLang,
  vLLM, Ollama, and stock MLX on the same box, same day
  ([results](#experimental-results)).
- **A complete evidence chain** — 300+ archived task runs (`runs/`), 180+
  recorded outcomes (`EXPERIENCE.md`), 60+ transferable optimization recipes
  (`recipes/`), and per-target scoreboards (`docs/`), all reproducible from
  pinned environments.

### Results at a glance

Each cell is its own comparison (own hardware, own baseline, own protocol) —
these numbers deliberately do **not** form one cross-hardware leaderboard.
Details, dates, and evidence links in [Experimental results](#experimental-results).

| Target (model / hardware) | Workload | vs. baseline | Result |
|---|---|---|---|
| Qwen3-4B / 1×B200 | B=1 decode (TG@4k/8k) | SGLang 0.5.15 | **2.67 / 2.80 ms/tok vs 3.53 / 3.65 — 23–24% faster** |
| Qwen3-4B / 1×B200 | B=1 prefill PP@4k/8k, BF16 & FP8 | SGLang 0.5.15 | **4–7% faster** (both precisions) |
| Qwen3-4B / 1×B200 | batched FP8 prefill B16×512 | SGLang 0.5.15 | **~15% faster** (33.7 vs 39.5 ms) |
| Qwen3-4B / 1×B200 | OpenAI HTTP serving, c16 | VibeSys | **+11.6% tok/s**, better TTFT/TPOT |
| Llama-3.1-8B / 1×B200 | B=1 decode + prefill | SGLang 0.5.15 | decode parity (±0.4%), **prefill 2.8–6.3% faster** |
| Llama-3.1-8B / 1×B200 | HTTP serving c16 | SGLang 0.5.15 | +83% self-ladder; still 0.83× SGLang (open gap, root-caused) |
| Qwen3.5-2B / RTX 5070 Laptop 8GB | B=1 decode @4k | Ollama F16 / SGLang fp8 | **beats Ollama (71.6+ vs ~67–69 tok/s); parity with SGLang fp8 (1.003×)** |
| Qwen3-0.6B / Apple M1 Pro (MLX) | B=1 local decode | Ollama q8_0 / stock mlx-lm | **15.7 → 11.1 ms/tok (90 tok/s), beats Ollama q8_0** |
| π₀.₅ VLA / Jetson AGX Orin | robot action chunk, B=1 | PhyAI (independent engine) | **866 → 313 ms (2.77×); beats PhyAI (334 ms)** |
| Wall-OSS-0.5 VLA / 1×B200 | action chunk, B=1 | own Phase-0 anchor | **685 → 80 ms (8.5×, −88%)** |
| Wall-OSS-0.5 VLA / Jetson Thor | action chunk, B=1 | own Phase-0 anchor | **610 → 292 ms (−52%)** |

---

## Table of contents

- [Agent entry point](#agent-entry-point)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Running the engine](#running-the-engine)
- [The optimization workflow](#the-optimization-workflow)
  - [Single-task mode](#single-task-mode-manual-orchestration)
  - [Campaign mode — autonomous optimization](#campaign-mode--autonomous-optimization)
- [Experimental results](#experimental-results)
- [Reproducibility](#reproducibility)
- [Repository map](#repository-map)
- [Documentation index](#documentation-index)
- [Roadmap](#roadmap)

---

## How it works

### The problem: production engines resist optimization — especially by agents

Production engines are optimized for the machine, not for the person (or agent)
trying to change them. Measured on SGLang:

| Friction | Reality in SGLang |
|---|---|
| **Scale** | `srt/` is ~590k lines; `server_args.py` alone is 8,599; ~30 attention backends |
| **Coupling** | swapping *one* attention kernel touches ~6 files across registry, runners, and flags |
| **Feedback loop** | any real number needs a GPU cluster, real weights, subprocess launches — minutes per try |
| **Verify** | correctness is end-to-end and implicit; a subtly-wrong kernel yields *wrong tokens, not a crash* |
| **Isolate** | kernels can't be lifted out of `ForwardBatch`/memory-pool entanglement |

An agent hits these walls harder than a human: it has bounded context, no
standing intuition for "what right looks like," and it optimizes by search — so
it needs legible units, a readable correctness signal, and second-scale
feedback. omoe inverts each friction (full argument + the war stories in
[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)).

### The primitive: the `Op` contract

The unit of optimization is a self-contained **`Op`** (`omoe/harness.py`):

- **reference** — the obviously-correct, slow implementation. The *oracle*.
- **variants** — `{name: fn}` alternatives. The live portfolio is bounded to an
  accepted implementation, a required rollback, and measured conditional
  alternatives, each with a VERDICT docstring. Routine rejects survive as an
  archived diff/result and, when transferable, a recipe—not as maintained code.
- **make_inputs** — seeded, reproducible input generator.
- **check / bench** — verify against the reference / measure speed.

Optimizing attention means: open `omoe/ops/attention.py`, add a variant, run
`python -m omoe.models.qwen3.demo`. Green + speedup > 1.00× answers both questions every
kernel change must answer — in seconds, on one GPU, with no cluster.

### The branch-scoped split

Trusted infrastructure and target implementation have different owners and
lifetimes. `main` is canonical, while the generated `base` is the minimal
substrate from which a target campaign starts. Experimental source lives only
on `task/*`; independently verified WIN/ENABLE source accumulates on that
target's `campaign/*` lane. Only a final qualification at the exact campaign
tip permits its bounded delta to enter `main`, followed by publication of the
strict `target/*` runtime closure.

The oracle, harness, and acceptance gate are protected infrastructure and are
never optimization surfaces. The gate (`python -m omoe.models.qwen3.gate`) is one command,
one model load: teacher-forced top-1 ≥98% vs. the reference trajectory, a
semantic probe ("Paris"), batched + prefix-cache regressions, and the target
metric as a median of 5. The op-level harness is a fast *filter* for triaging
candidates; the end-to-end gate is the only *acceptance authority*. No
unverified runtime source touches `main` or a target publication.

### The loop every optimization runs

```
normalize model + hardware + workload         # one immutable target identity
→ broad online ecosystem retrieval + review  # generic, not SGLang-specific
→ consult memory (recipes/, EXPERIENCE.md)    # don't re-run known losers
→ smoke (CPU, seconds)                        # structural floor
→ measure baseline + profile                  # name the bottleneck first
→ focused retrieval when profile shapes matter
→ reuse first (FlashInfer / sgl-kernel / Triton / torch backends)
→ custom code only where measured headroom remains
→ op-level report() as fast filter
→ python -m omoe.models.qwen3.gate  →  GATE PASS           # the only acceptance authority
→ RESULT.md with before→after numbers         # wins AND rejects, with numbers
```

---

## Getting started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python ≥ 3.10, git, tmux | tmux is required for agent dispatch (workers run in tmux sessions) |
| A supported accelerator | NVIDIA CUDA GPU (B200/B300/RTX/Jetson paths) or Apple silicon (MLX path) |
| Model weights | downloaded locally, e.g. `hf download Qwen/Qwen3-4B` (~8 GB) |
| For agent workers | [Codex CLI](https://github.com/openai/codex) (`codex`, Goal-mode) and/or [Claude Code](https://claude.com/claude-code) (`claude`) installed and authenticated |
| For external anchors | a second env with SGLang/vLLM (installed by `scripts/install_anchors.sh`) |

Core Python dependencies are deliberately minimal: `torch`, `safetensors`,
`tokenizers` (no `transformers` in the model path). See `requirements.txt` and
the per-target environment files.

### Install

**CUDA datacenter box (B200 / B300):**

```bash
# auto-detects B200/B300; put conda/pip caches on a large mount with --prefix
scripts/install_substrate.sh --target b200 --prefix /path/to/big/mount
# or manually: conda env create -f environment-b200.yml   (env name: ane)
conda activate ane        # torch + triton + flashinfer + deepgemm + sgl-kernel
```

**External-anchor env** (SGLang / vLLM live in a *separate* env so the
substrate stack stays clean):

```bash
scripts/install_anchors.sh            # auto-picks targets/b200.env or b300.env
conda activate ane-anchors            # sglang==0.5.15 (requirements-anchors.txt)
```

**Apple silicon (MLX path):** create a venv with `mlx` + `mlx-lm` (pinned
versions and the full runbook: [docs/MLX-METAL.md](docs/MLX-METAL.md)).
**Jetson (Orin / Thor):** [docs/ENV-orin-pi05.md](docs/ENV-orin-pi05.md).
**RTX 5070 / sm_120:** [docs/ENV-rtx5070-flashinfer-gdn.md](docs/ENV-rtx5070-flashinfer-gdn.md).

**Pin the vendor environment once per box** (Phase 0 of any optimization work —
workers are forbidden from `pip install`, so the env must be probed and frozen
up front):

```bash
python scripts/probe_vendor_env.py --require --out runs/<name>/vendor-env.md
```

### Get weights and point omoe at them

```bash
hf download Qwen/Qwen3-4B
export ANE_MODEL_DIR=/path/to/models/Qwen3-4B   # every tool honors this
```

### Sanity checks (in order, cheapest first)

```bash
python -m omoe.smoke      # CPU-only structural floor: imports + op shapes, ~seconds
python -m omoe.models.qwen3.demo       # op harness: auto cuda, else cpu (no model needed)
python -m omoe.models.qwen3.tour       # ★ the whole story, one command (loads the model once)
python -m omoe.models.qwen3.gate       # THE acceptance gate: all judges, one model load
```

If `omoe.models.qwen3.gate` prints **GATE PASS**, your box reproduces the trusted baseline
and you are ready to optimize.

---

## Running the engine

```bash
python -m omoe.models.qwen3.run "What is the capital of France? /no_think"
# assistant> The capital of France is Paris.

python -m omoe.models.qwen3.run "..." 200 graph     # optimized CUDA-graph path (~50 tok/s)
python -m omoe.models.qwen3.run "..." 200 eager     # de-optimized reference (~3 tok/s)

python -m omoe.models.qwen3.profile                        # where is the time?
python -m omoe.models.qwen3.bench_pp_tg --depths 4096,8192 # llama-bench-style PP/TG matrix
python -m omoe.models.qwen3.bench_serving_metrics          # TTFT / TPOT / gen TPS on a fixed prompt
python webui/server.py                        # optimization-curve browser at :8765
```

Model-specific gates exist per target (`omoe.models.qwen3.gate`, `omoe.models.qwen35.gate`,
`omoe.models.llama.gate`, `omoe.models.pi05.gate`, `omoe.models.walloss.gate`, `omoe.models.mlx.gate`).
After any latency change on an anchored target, record it next to the
production engines:

```bash
scripts/bench_progress.sh                 # omoe configs + SGLang + vLLM
scripts/bench_progress.sh --omoe-only     # fast loop after a kernel tweak
```

Results append to [docs/PROGRESS.md](docs/PROGRESS.md) +
[docs/progress.jsonl](docs/progress.jsonl); per-target tip boards live in
[docs/](docs/README.md). A qualified target can be exported as a minimal,
hash-inventoried single-model runtime with an OpenAI-compatible server — see
[docs/ENGINE-EXPORT.md](docs/ENGINE-EXPORT.md).

---

## The optimization workflow

omoe has **two tiers of automation** sharing one worker mechanism. Campaign
mode is the required entry for new target development; single-task mode remains
for bounded diagnostics and legacy/manual operation.

```
 TIER 1 — single task                     TIER 2 — campaign (autonomous)
 human writes tasks/<slug>.md             human writes OBJECTIVE.md + budget
 human dispatches: spawn.sh               manager agent authors + dispatches tasks
 worker agent optimizes autonomously      worker agents optimize autonomously
 human verifies:  verify.sh               supervisor verifies + integrates lane
 human records / archives                 supervisor records + archives on main
 stops after one task                     runs until objective met or budget spent
```

Both tiers rest on the same guarantees: workers act only in isolated worktrees,
the protected oracle/gate inherited from the pinned substrate judges every
claim, and independent verification re-runs **guard → smoke → gate** with its
own eyes before source integration (the guard runs *first* because a branch
that edited the judges makes every number meaningless — an edited oracle
passes its own gate self-consistently).

### Single-task mode (manual orchestration)

**1. Write the task contract.** Copy [`tasks/TEMPLATE.md`](tasks/TEMPLATE.md).
The YAML front matter is a machine-readable, versioned contract — the target
triple, exact benchmark command, metric + direction, repeats, the acceptance
gate command, and three pre-registered discipline fields:

- `win_bar` — what counts as a WIN (≥5% e2e, or an explicit anchor/SLA). No
  open-ended "improve".
- `budget_limit` — wall-clock / candidate cap. Bar missed within budget →
  worker records STOP and finishes; it does not self-extend.
- `headroom_citation` — the *measured* recoverable share this task attacks,
  from a calibrated profile. No measurement → no dispatch.

**2. Validate before spending GPU time:**

```bash
python -m orchestrate.task_contract tasks/<slug>.md --strict
```

**3. Dispatch a worker agent** (creates worktree `../ane-<slug>` on branch
`task/<slug>`, compiles the contract to `.task-contract.json`, launches the
agent in tmux session `ane-<slug>`):

```bash
orchestrate/spawn.sh <slug> tasks/<slug>.md
# knobs: ANE_WORKER=codex|claude  ANE_MODEL=...  ANE_EFFORT=...
#        ANE_MODEL_DIR=...  ANE_VENV=... | ANE_CONDA_ENV=...
#        CUDA_VISIBLE_DEVICES=...  ANE_GPU_LOCK=/tmp/lock
```

The worker runs the whole loop autonomously — memory → evidence → hypothesis →
try → judge — and finishes by committing its branch, writing `RESULT.md`
(wins *and* rejects, with numbers), and printing `TASK-DONE <slug>`.

**4. Watch, verify, record, and archive** — the orchestrator's half:

```bash
orchestrate/watch.sh <slug>      # RESULT.md + live tmux pane
orchestrate/verify.sh <slug>     # contract → guard → smoke → gate (final authority)
orchestrate/archive.sh <slug>    # copy TASK/RESULT/diff into runs/<slug>/ on main
```

Every outcome gets one line in `EXPERIENCE.md`; generalizable lessons become
`recipes/*.md`; leftover levers go to `BACKLOG.md` with their measured ceiling.
Details: [AGENTS.md](AGENTS.md), [docs/TASK-CONTRACT.md](docs/TASK-CONTRACT.md).

Direct task-to-`main` source merge is compatibility-only for legacy one-shot
work. New target development must use campaign mode: qualifying source first
integrates into `campaign/<name>`, and only the final qualified target delta is
promoted to `main`. Single tasks do **not** self-continue; after one task ends,
a human decides what's next. Removing that per-task human loop is exactly what
campaign mode is for.

### Campaign mode — autonomous optimization

#### Motivation

One dispatched task is self-driving, but *a target is never one task*. Reaching
"beats SGLang on this cell" takes dozens of tasks: profile, attack the top
bottleneck, verify, merge, re-profile, pick the next lever, park dead ends,
re-plan when stuck. Doing that by hand makes the human the scheduler — every
verify, merge decision, bookkeeping entry, and "what next?" passes through
them, serially, with full context reload each time.

Campaign mode adds the missing **outer loop**: a long-lived planner that turns
one human-written objective into a stream of bounded, budgeted tasks, plus a
deterministic control plane that verifies and integrates results with no LLM in
the trust path. The human states *what winning means* and *how much to spend*,
then reads the summary.

#### Architecture

The Git lifecycle is independent of the process topology below:

```text
main --project--> base@commit --> campaign/<name> --> task/<slug>
                                      ^                 |
                                      `--- verified ----'

campaign tip --final qualification--> main target delta
                                      + target/<target-id> publication
```

```
Human (owner)
  └─ OBJECTIVE.md  +  optimization-floor checklist  +  budget
        │   cli init  →  loop_start.sh
        ▼
Campaign loop daemon (tmux: ane-loop-<name>)          durable, restart-safe
  keeps the two roles below alive until the campaign reaches a terminal state
        │
        ├───────────────────────────────┬─────────────────────────────────────┐
        ▼                               ▼                                     │
  MANAGER — plans (LLM)           SUPERVISOR — verifies (no LLM)              │
  tmux: ane-mgr-<name>            tmux: ane-sup-<name>, deterministic         │
  · writes PLAN.md                · polls for TASK-DONE                       │
  · authors tasks/<slug>.md       · rejects malformed handoffs early          │
  · registers directions          · compacts RESULT.md → events/*.json        │
  · dispatch / dispatch-many      · independent verify.sh:                    │
  · reads compact events only       guard → smoke → gate (+ negative control) │
  · replans after repeated STOPs  · lane-integrate / archive / escalate       │
        │                         · post-merge smoke, revert on failure       │
        ▼                         · one-line notify → manager                 │
  orchestrate/spawn.sh  ────────────────────────────────────────────────────► │
        │                                                                     │
        ▼                                                                     │
  WORKERS (1..N in parallel, GPU-leased)                                      │
  tmux: ane-<slug> · git worktree ../ane-<slug> · branch task/<slug>          │
  reuse → measure → optimize → gate → RESULT.md → TASK-DONE  ─────────────────┘
```

Separation of powers is the design center:

| Role | Decides | Never does |
|---|---|---|
| **Human (owner)** | objective, budget, rare escalations, opening/closing target cells | routine verify/merge/next-task choices |
| **Manager** (LLM) | *what to try next*: plans, authors task contracts, dispatches, replans | verification, merging, touching worker transcripts |
| **Supervisor** (deterministic scripts) | *what is true*: independent verify, merge policy, archives, GPU leases | planning, dispatching, editing anything a worker wrote |
| **Worker** (LLM, budgeted) | *how* to hit one task's metric within its contract | self-extending, dispatching follow-ups, editing the oracle/judges |

The manager is fed **compact events only** — one line per terminal task
(verdict, gate result, before→after metric) — never worker transcripts. That
keeps its planning context small over a campaign of dozens of tasks, while the
full evidence stays on disk for audit.

#### Launching a campaign, step by step

```bash
cd Agents-Native-Engine

# 0) after reviewed main changes, refresh the generated minimal substrate.
# Any unclassified path fails closed; update the manifests deliberately.
bash scripts/make_base.sh

# 1) one-time per box: pin + probe the vendor environment (Phase 0)
python scripts/probe_vendor_env.py --require --out runs/<name>/vendor-env.md

# 2) write the objective; pin one exact model/hardware/workload tuple
cp campaigns/templates/OBJECTIVE.example.md campaigns/templates/OBJECTIVE.<name>.md
$EDITOR campaigns/templates/OBJECTIVE.<name>.md

# 3) initialize from one immutable base commit
python -m orchestrate.campaign.cli init \
  --name <name> \
  --target-id <stable-model-hardware-workload-id> \
  --objective campaigns/templates/OBJECTIVE.<name>.md \
  --floor docs/OPTIMIZATION-FLOOR-checklist.md \
  --substrate-ref base \
  --max-tasks 20 --max-wall-hours 48 --max-parallel-workers 2

# 4) before dispatch, create and review the generic ecosystem snapshot/intake
# described in docs/ECOSYSTEM-INTAKE.md, then bind its exact digest
python -m orchestrate.campaign.cli register-intake \
  --name <name> \
  --path targets/<target-id>/ecosystem/intake.json \
  --sha256 <intake-sha256>

# 5) choose the agent backends, then start the ONE durable control loop
export ANE_MANAGER=codex          ANE_MANAGER_MODEL=<model>  ANE_MANAGER_EFFORT=<effort>
export ANE_CAMPAIGN_WORKER=codex  ANE_CAMPAIGN_WORKER_MODEL=<model>
export ANE_MODEL_DIR=/path/to/weights
bash orchestrate/campaign/loop_start.sh <name>

# 6) observe — read-only status anytime, or attach to the manager
python -m orchestrate.campaign.cli status --name <name>
tmux attach -t ane-mgr-<name>          # the one human ↔ campaign channel
python -m orchestrate.campaign.cli notify --name <name> --message '...'   # nudge it
```

From here the campaign is self-driving: the manager reads the objective, the
registered ecosystem intake, the floor checklist, and the repo's memory
(`recipes/`, `EXPERIENCE.md`, `BACKLOG.md`), registers search directions,
authors task contracts, and dispatches workers (parallel fan-out via
`dispatch-many`). Dispatch fails closed until the generic intake is registered.
The supervisor verifies each result independently, integrates eligible source
into the campaign lane, and archives every outcome on `main`; the loop daemon
restarts either role if it dies. **Do not** keep a second long-lived agent that
also dispatches or merges — one campaign, one manager.

On a single-accelerator machine (e.g. a Mac), export a shared measurement lock
so workers implement in parallel but *measure* serially:
`ANE_ACCELERATOR_LOCK=/tmp/ane-metal.lock` (the supervisor honors it for its
own gates), or set `max_parallel_workers: 1`.

#### Defining the objective

`OBJECTIVE.md` is the only free-form input a human writes. The annotated
template ([campaigns/templates/OBJECTIVE.example.md](campaigns/templates/OBJECTIVE.example.md))
asks for exactly what the manager needs:

| Section | What it pins |
|---|---|
| **Target** | model + weights path, hardware, env, external anchor engine |
| **Goal** | one sentence, e.g. *"close the B=1 BF16 PP@4k/8k gap vs SGLang without regressing TG or gate"* |
| **Success metrics** | measurable bars: primary metric + guardrails (e.g. *omoe ≤ SGLang × 1.01 same-session; TG not worse than tip −1%; gate ≥98%*) |
| **Budget** | the knob table below |
| **Merge surface** | what may auto-merge (WIN / ENABLE policy), vendor-patching rights |
| **Out of scope** | e.g. editing judges, re-litigating CLOSED recipes, quality claims without the eval pack |
| **Escalate when** | the short list of situations worth a human's attention |

#### Budgets and constraints

Campaign-level knobs live in `campaign_state.json` (set at `init`, mechanically
enforced — dispatch refuses beyond caps, timeouts fail tasks, exhaustion stops
the campaign):

| Knob | Default | Effect |
|---|---|---|
| `max_parallel_workers` | 2 | concurrent workers; dispatch refuses beyond this |
| `max_tasks` | 20 | hard cap on dispatches for the campaign |
| `max_wall_hours` | 48 | campaign wall-clock; exhaustion → `stopped_incomplete`, never silent |
| `min_e2e_gain` | 0.05 | the WIN bar the manager plans against (5% e2e) |
| `max_consecutive_stops` | 3 | N consecutive STOP/FAIL → `replan_required`: the manager must write an evidence-backed replan, not blindly dispatch a 4th |
| `worker_timeout_hours` | 8 | worker with no `RESULT.md` past this → task failed |
| `auto_merge` | true | `--no-auto-merge` holds green tasks in `verified` before explicit campaign-lane integration |

Per-task discipline is enforced again at dispatch (fail-closed preflight): a
task is dispatchable only with a declared `win_bar` (≥5% or explicit
anchor/SLA), a filled `budget_limit`, a *measured* `headroom_citation`, a
registered search `direction_id`, an OPEN target cell, and an ELIGIBLE backlog
item. GPU use is leased per worker via `flock` (+ `CUDA_VISIBLE_DEVICES`
export), so parallel workers never collide on a device.

#### What the supervisor integrates automatically

`merge.py` runs only after independent verification is **all green**
(guard → smoke → gate → negative control), then applies a deterministic policy
to the worker's structured verdict:

| Worker RESULT | Action |
|---|---|
| **WIN** — default-on, numeric bar re-computed, no guardrail regression | archive on `main` → source-squash to `campaign/<name>` → destination smoke |
| **ENABLE** — gate-safe scaffolding, no tip regression, durable next step | integrate into the campaign lane even at Δ≈0 ms (fusion seams, vendor hooks, kill-switched paths) |
| **STOP** — bar missed within budget | archive evidence; tip defaults unchanged |
| **FAIL** / verify red / guard violation | no merge; archive; guard violations auto-reject regardless of numbers |
| WIN claimed but evidence incomplete | downgraded to STOP; archived, not merged |
| WIN with a guardrail regression | **escalate** to the human |

Integration mechanics keep both the campaign lane and `main` trustworthy under
parallel workers: a global merge lock, SHA-pinned task/contract snapshots from
dispatch time (a worker cannot swap its own contract), destination smoke with
an exact revert, and the branch archive captured before refs move so diffs
cannot collapse. Worker source does not flow directly into lifecycle-v1
`main`; only archive/provenance does.

#### Termination and escalation

A campaign ends itself in a legible state: `complete` /
`complete_with_skips` (a **coverage gate**: every registered direction and
memory item assessed — closing the frontier is refused while anything is
unassessed), `replan_required`, `stopped_incomplete` (budget exhausted), or
`escalated`. The human is interrupted only for: merge conflicts, post-merge
smoke reverts, guard-violation storms, or GPU lock deadlock. Everything else —
including a routine campaign stop — is automatic.

A completed campaign is not automatically deployable. Its current tip must be
measured by one read-only final qualification task at that exact commit. Only a
green, archived qualification permits `promote-target` to apply the bounded
post-base delta to `main`; `publish-target` then creates the manifest-bound,
parentless `target/<target-id>` closure. Hardware qualification must be rerun
from that exact published commit before deployment.

Two things deliberately stay human: **which target/cell to pursue** (opening or
closing a cell in `CAMPAIGNS.md` is an owner decision, made once, not
re-litigated per session) and changes to **protected infrastructure** (the
oracle/gate/harness), which require owner review by policy.

#### Why campaign mode beats manually running tasks

| | Manual single tasks | Campaign mode |
|---|---|---|
| Continuity | stops after every task; human restarts | runs until objective met / budget spent / frontier closed |
| Verification & integration | human runs `verify.sh`, decides | deterministic supervisor; independent re-verification, campaign-lane integration, revert-on-fail |
| Next-lever choice | human re-derives context each time | manager plans from compact events + repo memory (`recipes/`, `EXPERIENCE.md`) |
| Budget discipline | informal | machine-enforced caps, timeouts, stop rules, replan triggers |
| Parallelism | human juggles GPUs and sessions | GPU leasing + atomic parallel fan-out (`dispatch-many`) |
| Bookkeeping | human writes EXPERIENCE/BACKLOG/archives | supervisor archives + records provenance on every terminal path |
| Context hygiene | one chat accumulates everything | worker noise isolated per worktree; manager sees one line per result |
| Failure semantics | ad-hoc | typed terminal states; escalation only on 4 named conditions |

The empirical difference shows in the ledger: multi-week targets (Qwen3-4B/B200,
Llama-3.1-8B/B200, π₀.₅/Orin, Wall-OSS/B200+Thor, Qwen3-0.6B/M1 Pro) each ran as
campaigns of 10–30+ dispatched tasks with the human touching only objectives,
escalations, and cell open/close decisions — see
[CAMPAIGNS.md](CAMPAIGNS.md) and the 36 campaign directories under
[campaigns/](campaigns/).

---

## Experimental results

**Methodology in one paragraph.** Every number below comes from an archived run
(`runs/<slug>/`) with a pinned environment; anchors (SGLang / vLLM / Ollama /
stock MLX) are measured on the *same box, same day*, unloaded between engines;
correctness is the teacher-forced top-1 ≥98% gate (typically 126–128/128) plus
semantic probe and regression checks, with a negative control that must convict;
timing is median-of-5 after warmup. Comparisons follow dual-board hygiene:
optimization A/B on our own ladder (Board A) is never conflated with
precision-matched absolute peer comparison (Board B). Full contract:
[docs/BENCHMARK-METHODOLOGY.md](docs/BENCHMARK-METHODOLOGY.md),
[docs/METRIC-CONTRACT.md](docs/METRIC-CONTRACT.md). Do **not** read the cells
below as one cross-hardware leaderboard; each cell is its own claim.
Paper-grade packs with all footnotes live with the paper, not in this repository.

### Qwen3-4B on 1×B200 (datacenter, sm_100)

Frozen camera-ready board 2026-07-26 (tip `e829bc8`): omoe and both SGLang
precisions measured in one session on one GPU, five samples per cell, all
samples archived (`runs/qwen3-4b-b200-camera-ready-20260726/`). SGLang 0.5.15.

| Metric | omoe | SGLang | Δ |
|---|---:|---:|---|
| TG@4k BF16 (ms/tok) | **2.669** | 3.533 | **−24.4%** |
| TG@8k BF16 (ms/tok) | **2.804** | 3.645 | **−23.1%** |
| PP@4k BF16 (ms) | **27.89** | 29.73 | **−6.2%** |
| PP@8k BF16 (ms) | **61.41** | 64.68 | **−5.1%** |
| PP@4k FP8 (ms) | **23.02** | 24.66 | **−6.6%** |
| PP@8k FP8 (ms) | **52.33** | 54.55 | **−4.1%** |
| B16×512 FP8 batched prefill (ms) | **~33.7** | ~39.5–39.9 | **~−15%** |
| HTTP c16 (vs VibeSys, 2026-07-23) | **1796.4 tok/s**, TTFT 181 ms | 1609.2 tok/s, TTFT 192 ms | **+11.6%** |

What moved the needle (each row = one campaign task, archived under `runs/`):

| Lever (optimized component) | Board | Measured effect |
|---|---|---|
| Selective FP8 DeepGEMM on `down`-proj only (B28) | B=1 FP8 prefill | 26.19→23.67 / 58.08→52.95 ms — flips FP8 PP from behind to ahead of SGLang; widening to more roles *fails the gate* (the "role razor") |
| QK-norm+RoPE+KV-store fusion, default-ON on BF16 (B32s) | B=1 BF16 prefill | 29.2/64.8 → 27.5/62.1 ms |
| DeepGEMM FP8 batched prefill | B16×512 | 38.94→33.68 ms (−13.5%) |
| Pad-to-bucket admission (S1b) | HTTP c16 | +11.5–11.9% paired — raises batched-prefill share ~20%→~56% |
| qk-fuse + SwiGLU + combined KV (vllm-decode-gap) | B=16 distinct decode | 3.14→2.71 ms/step — closes the vLLM-class batched decode gap |
| SwiGLU fused into GEMM epilogue | BF16 batched | ~−7% |

**Open, honestly:** BF16 batched prefill is ~parity (cell OPEN); HTTP c16
against *SGLang* (a stronger serving anchor than VibeSys) is 2882 vs 5579 tok/s
(2026-07-28) — profiled to eager-prefill wall share (52.5%) and G=1 admission
(70.8%), i.e. a scheduler/paged-KV architecture gap, not a kernel gap. That is
the current campaign frontier.

### Llama-3.1-8B-Instruct on 1×B200 (BF16, SGLang 0.5.15, 2026-07-25)

| Metric | omoe | SGLang | Δ |
|---|---:|---:|---|
| TG@4k (ms/tok) | 4.4018 | 4.3853 | +0.4% (parity) |
| TG@8k (ms/tok) | 4.5062 | 4.4899 | +0.4% (parity) |
| PP@4k (ms) | **43.97** | 45.25 | **−2.8%** |
| PP@8k (ms) | **94.47** | 100.85 | **−6.3%** |
| HTTP c16 (tok/s) | 2798 → 3465 (later ladder) | 4131 / 4171 | 0.68× → **0.83×** (open) |

The serving ladder is the interesting systems result — +83% from three verified
levers, each a paired A/B:

| Lever | Same-session effect | Mechanism |
|---|---:|---|
| Optimized-prefill reuse on admit (G=1) | +5.3% | reuse the fast prefill path in the scheduler |
| Device-feedback retirement overlap | **+51.3%** | inter-graph idle gap 3.726→0.306 ms/step |
| Batched q+k RoPE fusion | +12.1% | 320→32 RoPE launches per step |
| Context-bucketed decode attention | +9.2% | attend live context, not max_len |

**Key observation:** B=1 parity/ahead while serving remains 0.83× SGLang
localizes the remaining gap in continuous-batching architecture (paged KV,
chunked-prefill overlap) rather than kernels — the same residual named on the
Qwen serving cell, from an independent model.

### Qwen3.5-2B on RTX 5070 Laptop 8 GB (edge, sm_120, WSL2)

Camera-ready unload board 2026-07-25 (tip `f323316`), gate 127/128; anchors
Ollama F16 and SGLang 0.5.15 fp8/bf16:

| Metric (tok/s, higher better) | omoe | Anchor | Δ |
|---|---:|---:|---|
| decode gen@4k — tip (fp8 lm_head) | **82.2** | SGLang fp8 81.98 | **1.003× (parity)** |
| decode gen@4k — bf16 | **74.9** | SGLang bf16 61.57 | **1.22×** |
| decode gen@4k / @8k — ladder | 32.8 → **≥71.6** / 28.8 → **≥68.6** | Ollama F16 ~67–69 / ~65–66 | **exceeds Ollama** |
| PP@4k — tip bf16 | **8131** | SGLang bf16 7864 | 1.03× |
| PP@4k — tip bf16 vs SGLang **fp8** | 8131 | 13141 | **0.62× (open gap)** |

Mechanism ladder: CUDA-graph + split-K + in-graph argmax (decode ladder vs
Ollama); fp8 `lm_head` + dot repair (~+11% decode); opt-in razor-scoped fp8
`gate_up` layer mask (+13.6% PP); Triton fused act-quant (op 39.7×, e2e +3%);
role-widened fp8 (+19–32% opt-in, still 0.68× SGLang fp8). **Key observation:**
kernel-diff attribution shows the remaining prefill gap is GEMM bitwidth/MFU on
sm_120 (no shipped DeepGEMM/`sgl_kernel` for this part), not graph topology —
an honest hardware-support boundary, documented rather than papered over.

### Qwen3-0.6B on Apple M1 Pro (MLX / Metal 4, 16 GB unified)

Baseline is stock `mlx-lm` 0.31.3; external anchor Ollama q8_0; gate 127/128 +
B4 64/64 with convicting negative control. Campaign-driven (ASSISTED mode):

| Stage | post-first ms/token | Note |
|---|---:|---|
| Stock `mlx-lm` baseline | 15.710 | calibrated product metric, median-of-5 |
| compile-seams default (WIN) | 15.181 → 13.148 | same-session A/B; cached-norm-rope-gate-up compiled seams |
| W8-scoped + native w8 `lm_head` (shipping default) | **11.117 (89.95 tok/s)** | **beats the Ollama q8_0 anchor on both timing conventions** |

Plus a Metal-kernel campaign line: a fused Q/K-norm→RoPE Metal kernel cut
decode dispatches 1046→626 for a further **−13.5%** product win (merged
default-ON, 2026-07-29); a follow-up targets the post-QK residual/RMSNorm seam
(626→399 dispatches projected). **Key observation:** on Apple silicon the
binding constraint is *command-buffer dispatch count*, not FLOPs — the same
launch-bound diagnosis as CUDA decode, reached by the same profiling loop on a
completely different stack.

### π₀.₅ (Pi05) VLA on Jetson AGX Orin (robotics edge, sm_87)

B=1 cold action chunk (3 cameras, 10 flow steps, BF16, M=968), CUDA-event
protocol, frozen environment manifest. External anchor: **PhyAI**, an
independent Pi05 engine (FlashInfer + whole-step CUDA graph):

| Metric | Value |
|---|---|
| Phase-0 → tip | **866.2 → 313.27 ms (2.77×)**, gate-safe ladder, oracle untouched |
| vs PhyAI, same protocol, 5 timed runs | omoe **313.27 ms** (IQR 6.29) vs PhyAI **333.88 ms** (IQR 1.43) — **20.6 ms ahead** |

Levers: Triton bf16 `down_proj`, staged `torch.compile`, whole-step CUDA
graphs, fused AdaRMSNorm+RoPE, residual-FMA + KV-cat fusion — each behind a
kill-switch env var, each landed through the campaign gate. **Key observation:**
the omoe loop transfers beyond LLMs — a vision-language-action model with flow
matching, on an embedded board, beat a purpose-built independent engine using
the same substrate discipline.

### Wall-OSS-0.5 VLA on 1×B200 and Jetson Thor (SM110)

| Platform | Trajectory | Δ |
|---|---|---|
| B200 (B=1, 2×448² cameras, 10 Euler steps) | **684.9 → 80.2 ms** across the R-ladder | **8.54× (−88.3%)** |
| Thor SM110 (16-task autonomous campaign) | **610.3 → 292.5 ms** (checkpoint-native BF16, fixed-index capture + native GQA) | **−52.1%** |

B200 ladder highlights: fixed-index suffix graph replay (−71.7%), 9 suffix
replays folded into one flat action graph (−31.3%), sibling vision/action
graphs (−32.4%), certified prepared inputs deleting inter-graph host syncs
(−5.9%). **Key observations:** the negative result is as instructive as the
wins — combining everything into one 19,839-node whole-call graph *regressed*
2.3% (two graphs beat one; graph count is not the objective function), and on
Thor the campaign measured the complete legal SM110 FP8 portfolio and correctly
accepted *none* of it, ending at an evidence-backed budget stop instead of a
false saturation claim.

### Cross-cell reading (positioning, not a leaderboard)

| Dimension | RTX 5070 (edge LLM) | B200 Qwen3-4B | B200 Llama-3.1-8B | Orin / Thor (VLA) | M1 Pro (MLX) |
|---|---|---|---|---|---|
| Primary anchor | Ollama + SGLang | SGLang + VibeSys | SGLang | PhyAI / own phase-0 | Ollama q8_0 + stock MLX |
| Decode / e2e | ≥ anchors | **ahead 23–24%** | parity | **2.77× / 8.5× / −52%** | **ahead of q8_0** |
| Prefill | mixed (fp8 gap named) | **ahead both precisions** | ahead 3–6% | — | — |
| Serving | n/a | +11.6% VibeSys; SGLang gap open | 0.83×, open | — | — |
| Role in the story | consumer-HW specialist | flagship datacenter cell | serving-architecture evidence | beyond-LLM transfer | beyond-CUDA transfer |

---

## Reproducibility

The repo is built so a claim is never just a number in a README:

- **Protocol** — the research design is pre-registered in
  [EXPERIMENT.md](EXPERIMENT.md) (claims, stopping rules, ablation arms);
  cell-level status and dated closure arguments live in
  [CAMPAIGNS.md](CAMPAIGNS.md).
- **Evidence chain** — every dispatched task is archived under
  [`runs/<slug>/`](runs/INDEX.md) (task, result, diff, measurement evidence);
  every outcome is one dated line in [EXPERIENCE.md](EXPERIENCE.md); every
  transferable mechanism is a recipe in [recipes/](recipes/INDEX.md) keyed by
  (op × bottleneck × hardware).
- **Environments** — per-target env files (`environment-*.yml`,
  `requirements*.txt`, `targets/*.env`), a vendor probe
  (`scripts/probe_vendor_env.py`), and frozen paper manifests
  (the paper's environment index, distributed with the paper).
- **Anchors** — external engines are installed in a separate env by
  `scripts/install_anchors.sh` and re-measured on the same box/day by
  `scripts/bench_progress.sh`; the append-only ledger is
  [docs/progress.jsonl](docs/progress.jsonl).
- **To reproduce a headline cell**: install (above) → `export ANE_MODEL_DIR`
  → `python -m omoe.models.qwen3.gate` (must PASS) → run the cell's benchmark from its tip
  scoreboard in [docs/](docs/README.md), which pins the exact command, tip SHA,
  and kill-switch env vars for every claimed number.

## Repository map

```
omoe/            the engine substrate: ops/ (Op contracts), model+loader+kv_cache,
                 graph_decode, scheduler, prefix_cache, gate*/bench*/profile* judges
orchestrate/     task contract compiler, spawn/watch/verify/archive, guard,
                 engine exporter, and campaign/ (manager+supervisor outer loop)
tasks/           dispatchable task contracts (TEMPLATE.md = the schema)
campaigns/       campaign state: OBJECTIVE templates, PLAN, events, per-campaign tasks
recipes/         transferable optimization lessons (op × bottleneck × hardware)
runs/            archived evidence for every dispatched task (append-only)
EXPERIENCE.md    dated one-line ledger of every outcome (win AND loss)
BACKLOG.md       measured-but-unexploited levers with ceilings; CAMPAIGNS.md cell status
docs/            scoreboards, contracts, methodology, environment notes
targets/         target identities, ecosystem intakes, publication specs, per-box pins
vendor/          reviewed/pinned dependency source used by target implementations
webui/           optimization-curve browser;  skills/  profiling playbooks for agents
```

## Documentation index

| Read this for | File |
|---|---|
| Design philosophy (why one model, one engine) | [PHILOSOPHY.md](PHILOSOPHY.md) |
| Architecture and growth rules | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Agent operating rules (worker + orchestrator) | [AGENTS.md](AGENTS.md) |
| Target branch lifecycle and retention rules | [docs/TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md) |
| Generic online ecosystem discovery and admission | [docs/ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) |
| Campaign internals (control plane, merge policy, GPU leasing) | [orchestrate/campaign/README.md](orchestrate/campaign/README.md) |
| Task contract schema | [docs/TASK-CONTRACT.md](docs/TASK-CONTRACT.md) + [tasks/TEMPLATE.md](tasks/TEMPLATE.md) |
| Recipe format and read-only review browser | [recipes/SCHEMA.md](recipes/SCHEMA.md) |
| Benchmark + metric methodology | [docs/BENCHMARK-METHODOLOGY.md](docs/BENCHMARK-METHODOLOGY.md), [docs/METRIC-CONTRACT.md](docs/METRIC-CONTRACT.md) |
| The guided technical walkthrough (ops → engine, with war stories) | [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) |
| Current OMoE status, experiment retention, and beginner reading guide | [docs/OMOE-STATUS.md](docs/OMOE-STATUS.md) |
| Current per-target scoreboards | [docs/README.md](docs/README.md) |
| Paper-grade result packs | distributed with the paper |
| Exporting a deployment engine | [docs/ENGINE-EXPORT.md](docs/ENGINE-EXPORT.md) |

## Roadmap

- **Open inference-engine platform** — the durable north star is an Engine
  Foundry + stable Runtime Host + immutable Engine Capsules + service/artifact
  control plane. Public infrastructure is maintained once; target Agents emit
  only verified target-specific plans, implementations, assets, receipts, and
  Capsules. Track the contract and milestone evidence in
  [docs/OMOE-ENGINE-PLATFORM.md](docs/OMOE-ENGINE-PLATFORM.md).
- **Close the serving-architecture gap** — the one residual both B200 cells
  name: paged/scattered KV admission, chunked-prefill overlap, admission
  batching (Qwen serve cell and Llama serve cell are OPEN with profiled
  headroom).
- **Lower the campaign entry ramp** — a free-form-description → task-contract
  intake compiler, single-task auto-supervision (one task wrapped as a
  one-task campaign), and automatic Phase-0 bring-up (probe → baseline →
  calibrated profile) for brand-new `(model, hardware, workload)` triples.
- **Training-free quantization as a first-class task class** — the v3
  quantization task contract and module landed; campaigns to exercise it are
  next.
- **More cells** — additional models × hardware (the substrate is the constant;
  each new target is a new worktree), and hardening the engine exporter for
  deployment consumers.
- **Publication** — the systematic packs distributed with the paper
  are being assembled into a research paper on agent-native engine
  optimization.

## License

MIT © 2026 Haiyan Qin — see [LICENSE](LICENSE).

Parts of this repository are derived from third-party projects and keep their
original licenses: two CUDA kernels under `omoe/kernels/` are derived from
**SGLang** (Apache-2.0), one from **DeepGEMM** (MIT) and it includes
**CUTLASS/CuTe** headers (BSD-3-Clause), and the π₀.₅ backbone under
`omoe/models/pi05/` is derived from **LeRobot / openpi** (Apache-2.0). Each
such file carries an SPDX header naming its upstream source and the change
made; [NOTICE](NOTICE) lists them all, and the Apache-2.0 text is in
[licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

The operators under `native/` are original work: each ships its `src/`,
`include/`, `build.sh` and a `provenance.txt` recording the exact `nvcc`
invocation, and each states that upstream projects were consulted for
algorithm semantics only (see [docs/library-source-fusion.md](docs/library-source-fusion.md)).

Third-party product names are used nominatively to identify the systems
measured against; no affiliation or endorsement is implied.

---

*omoe grew out of one question: why can't AI agents optimize production
inference engines — and what would an engine built to be optimized by one look
like? The answer so far: legible units, a correctness oracle an agent can read,
second-scale feedback, and a campaign loop that turns those properties into
autonomous, verified, budgeted optimization. The engine is not the product;
the method is.*

---

## About this release

This is the open-source release accompanying **EngineTailor** (DAI 2026). It is a
curated projection of the working repository, not its full history: it was
assembled as a single commit so that none of the development tree's bulk or its
authors' local paths travel with it.

**What is here.** Every model lane the paper evaluates and every lane the
substrate supports — Qwen3-4B/B200, Llama-3.1-8B/B200, Qwen3.5-2B/RTX 5070,
Pi0.5/Jetson Orin, and the MLX, Oasis, Flux-VAE and WALLOSS lanes — together
with the full agent control plane (`orchestrate/`), the operator portfolios
(`omoe/ops/`, `omoe/backends/`), the transferable-mechanism library
(`recipes/`), the acceptance harness and its tests, and the run record that
backs each reported number.

**What is not here, and why.**

- **Raw experiment evidence.** Each run ships its `RESULT.md` — the conclusion,
  its metric provenance and its verdict — and the runs the paper cites also ship
  `evidence/environment.json`. Profiler traces, Nsight databases, tensor dumps
  and archive tarballs are not distributed: they are hundreds of megabytes and,
  as `runs/README.md` states, "a run remains useful even when its large object
  is unavailable." A `RESULT.md` may therefore cite a sibling file that this
  release does not contain.
- **Prebuilt CUDA artifacts.** `native/*/prebuilt/**.so` are omitted. Each
  operator ships its `src/`, `include/`, `build.sh` and a `provenance.txt`
  recording the exact `nvcc` invocation and toolchain that produced the original
  binary, so the artifact is reproducible rather than merely present.
- **The paper's own source and figures.** They are distributed with the paper.
- **One model lane.** The GLM-5.2/8×B300 work is still in flight and is not part
  of this release. One retrospective (`runs/glm52-b300-local-retrospective-20260809/`)
  is kept because a shipped recipe cites it as evidence.

**Reproduction.** `requirements-lock.txt`, `environment-b*.yml` and
`targets/*.env` describe the installation targets;
the paper's own environment index binds each reported number to the
environment that produced it; the runs it names ship here as `RESULT.md`.

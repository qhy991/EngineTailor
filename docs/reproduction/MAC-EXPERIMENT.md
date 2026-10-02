# One-command local Mac experiment

This first target uses existing Qwen3-0.6B BF16 weights on Apple M4 with 16 GiB
unified memory. It measures existing implementations; it does not launch a
source-changing agent campaign or promote runtime source.

For ongoing agent-driven source optimization in tmux, use
[`bash scripts/optimize_mac.sh --model gpt-6.1-sol --effort xhigh`](MAC-OPTIMIZATION.md).

From a clean, committed `main` checkout:

```bash
bash scripts/experiment_mac.sh
```

The wrapper uses `uv` to prepare an isolated Python 3.14 environment from the
full dependency lock, or accepts an already prepared `ENGINETAILOR_PYTHON`.
It **never downloads model weights**. It checks the pinned revision under
`~/Downloads/huggingface/hub` and `~/.cache/huggingface/hub`; `HF_HUB_CACHE` and
`ENGINETAILOR_MODEL_DIR` are also supported. To specify the existing snapshot:

```bash
bash scripts/experiment_mac.sh --snapshot /absolute/path/to/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
```

This path must preserve the HF repository/revision directory identity expected
by the existing trusted snapshot reader. A directory containing only config or
tokenizer files fails preflight. Every consumed model file is content-hashed.

## Fixed workload and checks

The reviewed inputs are in
[`experiment.json`](../../targets/qwen3-06b-m4-bf16/experiment.json).

| Shape | Input tokens | Output tokens | Batch |
|---|---:|---:|---:|
| Existing standard gate | 512 | 128 | 1 |
| Short chat | 128 | 128 | 1 |
| Long input | 1024 | 128 | 1 |
| Long output | 128 | 256 | 1 |

These are deterministic engineering-text shape fixtures in non-thinking mode,
not a representative application-quality dataset. Changing the model, precision,
hardware or workload creates a new qualification scope.

Each shape first runs the existing corrupt-logit negative control, then the
unchanged `enginetailor.models.mlx.gate`: independent PyTorch/MPS reference,
teacher-forced top-1 >=98%, four sequential request checks, split-prefill
equivalence, Paris probe, two warmups and five timed samples. PyTorch and MLX
model instances load sequentially. This checks independent requests, not a
concurrent batch scheduler or cloned-prefix reuse.

The primary metric is median synchronized **decode ms/token**; the first token
comes from prefill and is outside the decode timer. This does not claim TTFT,
serving throughput, or full-request latency. Cold initialization is in the logs.

## Real questions and semantic review

```bash
bash scripts/experiment_mac.sh --qa
```

This separate one-command check asks eight fixed Chinese Harry Potter questions
from `targets/qwen3-06b-m4-bf16/harry-potter-qa.json`. The suite pins questions,
source links and review rubrics before generation: four factual questions, one
false premise, two questions about a supplied short summary, and one question
whose answer is absent from the summary. The summaries are original test text,
not excerpts from the books. All inference is offline.

It runs the unchanged PyTorch/MPS reference, unmodified upstream MLX
`public-baseline`, MLX `public` with oracle-ordered seams, and the BF16
`cached-norm-rope-gate-up-compiled` variant in separate, sequential processes.
Each question starts a fresh cache. All paths use the same non-thinking chat
template, greedy selection and checkpoint EOS IDs, with a 160-token output cap.
No synthetic text pads the questions; generation stops at EOS. A length stop
is visible as truncation. These short natural prompts have their own scope and
do not inherit numerical qualification from the fixed-shape performance suite.

The fresh `tmp/qa/<timestamp>/` directory includes `ANSWERS.md`, `summary.json`,
the exact suite and hash, full raw token IDs/text, stop reasons, teacher-forced
diagnostics for each question, commands, logs, weights hash and environment.
Exit zero means all answers were collected, **not** that they are semantically
correct. The generated report leaves semantic review pending. A reviewer must
evaluate every answer against the rubric, accept equivalent wording, and flag
wrong added facts; record those judgments in a separate review without changing
raw evidence. Character checks identify replacement/control characters only;
they cannot detect hallucination or prove readable prose.

Numerical agreement checks engine fidelity. Factual/grounded review checks
answer quality. Both are needed: 99% token agreement is not 99% factual accuracy.
Matching wrong answers across implementations suggest a shared model/prompt
limitation, but do not alone rule out a shared implementation issue. Semantic
success never overrides a failed numerical gate. Eight questions are a smoke
suite, not a general benchmark or a speedup/qualification claim.

## Ablations and evidence

```bash
bash scripts/experiment_mac.sh --ablations
```

The fixed BF16 ladder is `public`, `cached-norm-rope`,
`cached-norm-rope-gate-up`, and `cached-norm-rope-gate-up-compiled`.
The first cache step changes both norm-weight and RoPE-table caching; later
steps add gate/up fusion and compilation separately. `public` uses the existing
oracle-ordered norm/RoPE seams and is not unmodified upstream MLX. The default
quantized runtime is deliberately not selected by this BF16 experiment.

Every arm keeps identical weights, inputs and checks. A failed baseline skips
that shape's ablations; other shapes are checked independently. Any failure
makes the overall run exit nonzero. A failing ablation remains a recorded failure and receives no accepted
speedup. Measurements run sequentially; a difference between medians is not a
paired, noise-calibrated optimization claim.

Every invocation creates a fresh `tmp/experiments/<UTC timestamp>/` containing
`RESULT.md`, `summary.json`, snapshot SHA256 inventory, exact child commands,
stage checks and raw timing logs. `--output` chooses another new directory;
existing result directories are refused. The source commit, full package list,
OS, chip, memory and SDK selection are recorded. A per-user file lock prevents
two instances of this launcher from measuring simultaneously; other applications
can still load the GPU. Close competing workloads for comparisons.

For this Mac, the wrapper selects an installed macOS 15.4 SDK when `SDKROOT` is
unset, because its linker cannot read the newer SDK's stubs. An explicit
`SDKROOT` wins. The setting is recorded rather than hidden.

After measurements, archive the result under `runs/`. A source-changing follow-up
still needs measured headroom, a fixed acceptance rule and budget, ecosystem
intake, a registered task, independent verification and the governed
`python -m enginetailor campaign start <name>` lifecycle. This bounded experiment
does not substitute for that campaign or certify a deployable target export.

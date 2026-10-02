# One-command local Mac experiment

This first target uses existing Qwen3-0.6B BF16 weights on Apple M4 with 16 GiB
unified memory. It measures existing implementations; it does not launch a
source-changing agent campaign or promote runtime source.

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

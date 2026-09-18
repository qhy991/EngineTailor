---
task_slug: qwen3-06b-m1pro-mlx-audit
model: Qwen/Qwen3-0.6B
hardware: Apple M1 Pro 14-core GPU, 16 GiB unified memory, Metal 4
workload: independent MLX reuse/profile audit for B=1 local deployment
primary_metric: builtin_mlx_lm_decode_tokens_per_second
metric_direction: higher
benchmark_command: "flock /tmp/ane-m1pro-metal.lock python -m mlx_lm generate --model Qwen/Qwen3-0.6B --prompt '/no_think Summarize how unified memory affects local LLM inference.' --max-tokens 128 --temp 0 --seed 0"
benchmark_repeats: 5
guardrail_command: "python -m omoe.smoke"
noise_budget: audit only; no performance claim
metric_level: L1
cell: 11
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: M0
backlog_status: ELIGIBLE
win_bar: independent environment and profiling audit SLA
headroom_citation: target-path coverage is 0%; BACKLOG M0
budget_limit: <=2h wall; no implementation candidates
gate_module: omoe.gate_mlx
gate_command: "python -m omoe.smoke"
precision: bf16
fp8_baseline_attr:
---

# TASK: Independent MLX/Metal deployment and profiling audit

This is the second half of M0 and is deliberately independent from the worker
building `omoe.gate_mlx`. Do not implement or edit the MLX runner, gate,
benchmark, model, harness, guard, or any protected judge. Produce an
evidence-backed audit that the manager can compare against the implementation
worker's choices.

## Fixed scope

- Model: `Qwen/Qwen3-0.6B`, official BF16, exact revision recorded.
- Hardware: Apple M1 Pro, 14 GPU cores, 16 GiB unified memory.
- Environment:
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`
  (PyTorch 2.12.1/MPS, MLX, mlx-lm 0.31.3).
- Workload of interest: B=1, `/no_think`, prompt=512, output=128,
  max-context=2048, greedy.
- Budget: <=2 hours. No code optimization and no WIN verdict.
- All model-bearing commands acquire `/tmp/ane-m1pro-metal.lock`.

## Questions to answer

1. Does stock mlx-lm 0.31.3 load and generate with the official BF16 repo
   without conversion or duplicate weights? Record the cache paths, revision,
   disk footprint, peak memory if measurable, and package/hardware manifest.
2. Which public mlx-lm/MLX APIs expose logits, KV cache, compilation,
   synchronization, and profiling needed by the trusted implementation worker?
   Cite installed source paths and exact symbols; do not modify site-packages.
3. Run five serialized stock generations after warm-up and report raw prefill
   and decode throughput. This is an orientation number, not the campaign
   acceptance baseline.
4. Design the Metal profiling ladder: wall/lazy-sync gap, compile warm-up,
   op-role attribution, Metal capture when available, and unified-memory
   pressure. State what replaces `nsys`/`ncu` and what cannot be measured on
   this machine.
5. Classify existing CUDA EXPERIENCE/recipes into:
   - portable mechanism worth re-testing;
   - Metal-specific re-measurement required;
   - CUDA implementation evidence that must be excluded.
6. Propose 2–4 candidate families, but mark every one BLOCKED until the M0
   trusted gate/profile supplies a measured >=5% e2e ceiling.

## Commands

Start with:

```bash
source $HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/activate
python -m omoe.smoke
python -m mlx_lm generate --help
```

Then run the exact front-matter benchmark five times under the shared lock.
Use `mx.eval`/synchronization-aware measurements when probing APIs. Keep the
download bounded; do not create quantized model copies.

## Deliverables and finish

Write:

- `docs/MLX-METAL-AUDIT.md` with the evidence and source/API citations;
- `RESULT.md` with verdict `STOP` (measurement-only bootstrap), environment,
  five raw timing results, memory/disk findings, and blocked candidate menu.

Commit both files. The final line of RESULT and the final terminal message:

`TASK-DONE qwen3-06b-m1pro-mlx-audit`

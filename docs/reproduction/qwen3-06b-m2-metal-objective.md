# Objective — Qwen3-0.6B on Apple M2 Metal

## Fixed target

- Model: official `Qwen/Qwen3-0.6B` BF16 checkpoint at the revision in
  `docs/reproduction/qwen3-06b-m2-metal.json`.
- Hardware: one Apple M2, 10-core GPU, 16 GiB unified memory, Metal 3.
- Workload: batch-one greedy `/no_think` chat, 512 prompt tokens, 128 generated
  tokens, maximum context 2048.
- Product metric: post-first milliseconds per token from the stock
  `mlx_lm.generate_step` request boundary, median of five after two warmups.
- Quality authority: `python -m omoe.models.mlx.gate --candidate-variant=public`
  with teacher-forced top-1
  agreement at least 98%, Paris probe, split-prefill and sequential batch checks,
  plus a convicted negative control. The unchanged PyTorch/MPS model is oracle.

## Goal and method

Reproduce the governed Manager → Worker → independent verifier → archive loop
on this local target. Begin from the unmodified `public` MLX candidate; the
M1-derived default optimization is not admitted on M2 by its name alone. First
record a fresh baseline and profile. If the gate is red, repair or
evidence-close the baseline before seeking a speedup. Try a
measured, reuse-first optimization only where the profile shows recoverable
headroom. A default-on WIN requires the full gate and a same-session paired
product-path gain of at least 5%; smaller gains require the registered ENABLE
rule and a measured stability anchor. Stop at the budget in the target JSON or
when the measured frontier closes. Do not claim that this M2 run reproduces the
paper's M1 Pro performance numbers.
If the baseline exposes a consumer for an existing recipe, test the applicable
recipes first and re-profile after accepted changes. Then create autonomous
directions for residual bottlenecks and repeat the verified task cycle while
the budget permits. A recipe with no M2 consumer or measurable ceiling needs
an evidence-backed disposition, not a speculative task.

## Commands and boundaries

- Structural smoke: `python -m omoe.smoke`.
- Gate and negative control, respectively. The gate module's model/revision/
  workload defaults are checked against the target JSON by the launcher; the
  trusted gate registry admits only this exact `public` selector on M2:

  ```bash
  python -m omoe.models.mlx.gate --candidate-variant=public
  python -m omoe.models.mlx.gate --candidate-variant=public --negative-control
  ```

- Stock product baseline:

  ```bash
  python -m omoe.models.mlx.bench_stock --model Qwen/Qwen3-0.6B \
    --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --prompt-tokens 512 --steps 128 --max-context 2048 --warmup 2 --repeats 5
  ```
- Use the single Metal lock in the target JSON for every model-bearing gate,
  benchmark and profile; the launcher exports `ANE_ACCELERATOR_LOCK` and pins
  the campaign to accelerator index 0.
- Do not install or upgrade packages inside a Worker. The launcher checks the
  prepared `ANE_VENV` before dispatch. The Manager owns generic ecosystem
  retrieval and registers the reviewed intake before the first Worker task.

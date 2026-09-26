# Successor objective — Qwen3-0.6B on Apple M2 Metal

## Predecessor and fixed target

Continue the exact Qwen3-0.6B / Apple M2 / BF16 / B=1 / 512 prompt / 128
output / 2048 context target in
[the previous campaign](qwen3-06b-m2-metal-local-check.md). The predecessor
source was `7f42ab591b51f1826f8ad6c859602b754d0ba306`, its read-only run
was archived at `adbd285963d252bcbbe5cd947d6096fb6a86a43a`, and its
terminal state was `complete_with_skips`. Preserve those records. This is a
new campaign with the same stable target id, not a mutation of that terminal
campaign. Recheck the environment, source and accepted path after the new
campaign starts.

The unchanged `public` MLX candidate passed the prior M2 teacher-forced gate
at 127/128, batch 63/64, split prefill 2/2 and Paris PASS. It is the
accepted **M2** comparison arm. The M1-derived global default
`metal-qk-norm-rope` failed the M2 gate at 123/128 and is not an M2 baseline.
The product metric is post-first milliseconds per token from the public
`mlx_lm.generate_step` request boundary. Model revision, hardware, workload,
dependency lock and Metal lock are fixed by the linked JSON.

## Search and acceptance

Start with the existing `compile-seams` parity-seam recipe candidate, which
has a [bounded M2 screen](qwen3-06b-m2-metal-successor-screen.md). The screen
is a direction prior, not an independently accepted WIN. Dispatch a task
with the exact candidate gate, derived negative control, and product-path
paired A/B against `public`. Independently verify the task before accepting
any source or target selection. A default-on WIN requires gate PASS, control
conviction, and a same-session paired gain of at least 5% on the product
metric without a guardrail regression. For a sub-5% ENABLE, prospectively
register a stable paired positive-gain and noise rule before the task.

Then re-profile the accepted campaign tip and reassess the remaining relevant
recipes. The predecessor's `NO_QUALIFYING_CONSUMER` covered one perturbative
generation-stream boundary diagnostic, not the whole decode path. It cannot
close this successor's optimization frontier. A profile with unresolved GPU,
compile or host-control time must name the missing measurement and a bounded
next probe; if the environment or budget prevents that probe, report the
frontier as incomplete. After the applicable recipe wave, create falsifiable
autonomous directions from current measured residuals. Continue until a
properly evidenced frontier closes or the four-task/eight-hour budget ends.

## Exact commands for the first candidate

The Worker must use the single Metal lock named in the JSON for every model
load, gate and timing command. The campaign launcher exports
`ANE_ACCELERATOR_LOCK`; the task command should prefix model-bearing runs
with `flock "$ANE_ACCELERATOR_LOCK"`.

```bash
python -m omoe.models.mlx.gate --candidate-variant=compile-seams
python -m omoe.models.mlx.gate --candidate-variant=compile-seams --negative-control
python -m omoe.models.mlx.bench_product_ab \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --accepted-variant public --candidate-variant compile-seams \
  --output runs/<slug>/product-ab.json
```

The performance artifact has twelve retained measurements per arm in six
alternating ABBA/BAAB blocks. Keep the candidate default-off until the
target-specific selected route and independent qualification are complete.
Do not change the oracle, gate semantics, workload, global M1 default, or
the protected product timing boundary to make a candidate pass.

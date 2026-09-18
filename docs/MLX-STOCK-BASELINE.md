# Stock `mlx-lm` product-path baseline

This benchmark is the reuse-first deployment baseline for Qwen3-0.6B on the
Apple M1 Pro. It measures the unmodified `mlx-lm` 0.31.3 generation path, not
the custom teacher-forced adapter used by `omoe.models.mlx.gate`.

## Fixed workload

- model: `Qwen/Qwen3-0.6B`, official BF16 snapshot;
- revision: `c1899de289a04d12100db370d81485cdf75e47ca`;
- hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory;
- request: B=1, exact 512-token `/no_think` prompt, greedy generation;
- output: exactly 128 tokens;
- sampling: the public `generate_step` default `argmax`;
- warm-up/repeats: two full same-shape warm-ups, then five samples.

An empty Metal lock is necessary but not sufficient: CPU contention, swap
churn, background storage scans, and another Metal submitter can invalidate a
timing set even when `flock` succeeds. Run the product benchmark through the
protected quiescence sidecar:

```bash
source $HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/activate
export ANE_MODEL_DIR=Qwen/Qwen3-0.6B
export TMPDIR=/tmp/ane-mlx

python scripts/quiescent_metal_measure.py \
  --lock /tmp/ane-m1pro-metal.lock \
  --deadline-seconds 5400 \
  --calibration-windows 3 --calibration-window-seconds 180 \
  --precheck-seconds 60 --confirm-seconds 180 --postcheck-seconds 60 \
  --sidecar-output runs/profile/qwen3-06b-m1pro-mlx/quiescence.json \
  --benchmark-output runs/profile/qwen3-06b-m1pro-mlx/stock-product-baseline.json \
  -- \
  python -m omoe.models.mlx.bench_stock \
    --model Qwen/Qwen3-0.6B \
    --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --prompt-tokens 512 --steps 128 --max-context 2048 \
    --warmup 2 --repeats 5 \
    --output runs/profile/qwen3-06b-m1pro-mlx/stock-product-baseline.json
```

The command always prints one `BENCHMARK_JSON` record and optionally writes the
same record to `--output`. The schema is
`omoe.mlx_lm_stock_generate_benchmark.v2`.

The sidecar passes the command after `--` as an argv vector and launches it
with `shell=False`. It cannot stop, pause, renice, or otherwise alter another
process. Before launching anything it requires three natural 180-second
calibration windows, a 60-second unlocked precheck, and a 180-second
confirmation while holding `/tmp/ane-m1pro-metal.lock`. It samples the host
throughout the request set and for a final locked 60-second postcheck.
The `--benchmark-output` path must be fresh and exactly match the child
command's single `--output` path; an existing artifact is rejected rather than
overwritten or mistaken for this run. The completed record must also identify
the exact stock-v2 schema, status, generation stream, loop contract, two
warm-ups, and all five raw samples before stability is evaluated.

Only `MEASURED_EXACT_BASELINE` makes the benchmark JSON authoritative.
`NO_QUIESCENT_WINDOW` means the child was never started.
`INVALIDATED_HOST_CONTAMINATION` means a single completed child run observed
swap/pageout, a warning, a foreign accelerator process, a stuck drawio export,
or excessive non-benchmark CPU competition; it is not automatically retried.
`UNSTABLE_EXACT_BASELINE` means all host checks passed but the five raw
post-first samples missed one of the preregistered limits: CV at most 3%,
MAD/median at most 2%, and max/min at most 1.08. No status permits sample
deletion or outlier trimming.

The quiescence artifact records every raw host sample, the natural-window
calibration and derived limits, exact child argv/PID/exit code, and the final
stability classification. A measurement task using this script is
`change_class: measurement`, has an empty `source_change_paths`, and uses
`integration_policy: archive_only`. The script itself is whole-file protected
infrastructure and cannot be changed by an ordinary performance worker.

## Quiescent accepted-default/candidate A/B

After the stock denominator and an independent role ceiling have qualified a
candidate lane, measure that candidate with the same sidecar rather than a raw
outer `flock`. Arm A is the checked-in `DEFAULT_MLX_VARIANT`; arm B is exactly
one pre-registered external lane. Both arms retain the same public generation
endpoint. The sidecar owns the Metal lock:

```bash
python scripts/quiescent_metal_measure.py \
  --measurement-kind product-ab \
  --lock /tmp/ane-m1pro-metal.lock \
  --deadline-seconds 5400 \
  --calibration-windows 3 --calibration-window-seconds 180 \
  --precheck-seconds 60 --confirm-seconds 180 --postcheck-seconds 60 \
  --sidecar-output runs/profile/<slug>/quiescence-product-ab.json \
  --benchmark-output runs/profile/<slug>/product-ab.json \
  -- \
  python -m omoe.models.mlx.bench_product_ab \
    --candidate-variant <registered-external-variant> \
    --model Qwen/Qwen3-0.6B \
    --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --prompt-tokens 512 --steps 128 --max-context 2048 \
    --output runs/profile/<slug>/product-ab.json
```

The A/B child performs two warm-up requests per arm, followed by six balanced
alternating `ABBA`/`BAAB` four-request blocks (`3×ABBA + 3×BAAB`). It retains
all 24 formal requests—12 per arm. In `product-ab` mode the sidecar accepts
only `omoe.mlx_lm_product_ab_benchmark.v2 / MEASURED_PRODUCT_AB_EXACT`, revalidates
the two model instances, package/model/callable/stream identities, external
module source hash, schedule, raw-sample copies, token denominators, and paired
ratio/delta algebra, then recomputes one B/A post-first ratio per block from
the raw sequence. Stability is evaluated on those six recomputed ratios, not
on a candidate-declared headline and not by mixing the arms' absolute
latencies.

`MEASURED_PRODUCT_AB` means the performance-only paired set passed host,
provenance, algebra, and stability checks. `UNSTABLE_PRODUCT_AB` means the six
paired ratios missed the preregistered stability limits. Neither status says
the candidate won or was correct: the task still needs a stable improvement
of at least 5% and an independent unchanged `omoe.models.mlx.gate` PASS. A candidate
Worker must not edit the sidecar, product benchmark, runner registry, gate, or
oracle.

## What is actually timed

The entrypoint is the public
`mlx_lm.generate.generate_step(prompt, model, ...)` generator. The harness does
not install an MLX variant, replace a Qwen class, create a local model
implementation, or mutate `site-packages`. Each sample lets `generate_step`
create a fresh prompt cache and keeps its public `mx.async_eval` one-token
lookahead.

MLX work is lazy, but adding `mx.synchronize()` to every token would change the
product pipeline being measured. Public `generate_step` schedules its work on
the module-local `mlx_lm.generate.generation_stream`, which can differ from the
default stream. The benchmark resolves the real `mlx_lm.generate` module and
uses these boundaries:

1. synchronize `mlx_lm.generate.generation_stream` immediately before the
   request timer starts;
2. consume the public generator without adding `mx.eval` or `mx.synchronize`
   inside the token loop;
3. exhaust the generator, then synchronize that same generation stream before
   stopping the timer.

The last barrier deliberately drains the public generator's queued lookahead.
This prevents work from escaping one request and contaminating the next. It also
means the reported post-first interval includes this final drain. The JSON
records that contract explicitly.

Each raw sample contains:

- time to first token, including prefill;
- post-first milliseconds/token over the remaining 127 output tokens;
- full 512-input/128-output end-to-end wall time;
- the exact emitted-token count, which must be 128.

The headline product metric is the median of the five raw post-first
milliseconds/token samples. TTFT and full end-to-end latency remain first-class
reported metrics rather than being inferred from mlx-lm's console formatting.

## Separation from the correctness gate

The two MLX commands answer different questions:

| Command | Path | Authority |
|---|---|---|
| `python -m omoe.models.mlx.bench_stock` | unmodified public `mlx-lm.generate_step` | deployment/product baseline |
| `python -m omoe.models.mlx.bench_product_ab` | checked-in MLX default versus one source-attested external candidate through the same public generator | paired performance evidence only |
| `python -m omoe.models.mlx.gate` | custom teacher-forced correctness adapter | top-1 agreement, Paris, batch, and prefix acceptance |
| `python -m omoe.models.mlx.bench` | the same custom adapter as the gate | adapter timing diagnostic only |
| `python -m omoe.models.mlx.profile` | barriered custom-adapter phases | adapter attribution diagnostic only |

The stock product benchmark does not produce a correctness verdict and never
replaces `omoe.models.mlx.gate`. Conversely, the gate's custom runner is not the
deployed product path, so its latency and phase shares are not the stock
baseline.

In particular, `omoe.models.mlx.profile`'s graph-build, scheduling, scalar-control, and
sync-wait shares describe that instrumented custom runner. They are not measured
stock `mlx-lm` shares and must not be cited as recoverable stock headroom. The
separate `omoe.models.mlx.profile_stock` v2 consumes an exact stock-v2 denominator and
uses the same generation stream, but its Python delegate wrappers are
perturbative. It records dispatch topology and unavailable/null Metal timing;
it deliberately emits `NO_QUALIFYING_CONSUMER` rather than converting wrapper
residence or the final wait into recoverable headroom.

## Machine-readable provenance

Every product record pins:

- model repository, requested/resolved revision, resolved snapshot path,
  deterministic content-manifest SHA-256, byte size, validated safetensors
  BF16 summary, and loaded MLX parameter dtype summary;
- Python, MLX, mlx-lm, tokenizer, Transformers, and Hugging Face versions;
- MLX device information;
- the public callable's module, qualified name, signature, source path, and
  source-file SHA-256;
- the exact generation-stream attribute and type, plus an invariant showing
  that callable and stream came from the real `mlx_lm.generate` module;
- the explicit `stock_unmodified=true` and
  `global_qwen_class_patch=false` invariants;
- prompt/output shape, sampler, prefill chunk size, fresh-cache policy,
  asynchronous behavior, and synchronization boundaries;
- all five raw samples and medians.

This provenance makes the stock reuse baseline independently auditable without
misrepresenting the custom correctness path as the application runtime.

`omoe.models.mlx.profile_stock` v2 accepts only exact benchmark-v2 records and remains
`DIAGNOSTIC_ONLY`; it is not a kernel timer or acceptance authority. Older
profile-v1 artifacts and default-stream residual labels must never be combined
with an exact-v2 denominator. Candidate eligibility still requires separately
calibrated Metal/MLX controls or a truthful causal product-path A/B with an
independent, non-overlapping ceiling.

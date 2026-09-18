---
slug: qwen3-06b-m1pro-mlx-stock-path-profile
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_post_first_ms_per_token
metric_before: 79.38632742532961
metric_after: 79.38632742532961
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_stage1: 126/128
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Durable stock-path profiling lands; exact-stream residual is 0.0076% of measured request wall and no consumer qualifies.
---

# Result

## Decision

`ENABLE`, default OFF, with `NO_QUALIFYING_CONSUMER`.

This task changed no product path and tried zero speed candidates. It adds a
repo-owned `omoe.profile_mlx_stock` entry point, focused weight-free tests, and
machine-readable stock evidence. The durable direction is exact stream-aware
stock-path attribution: the profiler preserves the installed public
`generate_step` callable and its asynchronous token loop, then measures the
generation stream only after the protected headline endpoint.

The v1 task contract was complete (`warnings: []`); no legacy ambiguity needed
resolution.

## Five-step decision protocol

### 1. MEMORY

Consulted:

- `sdpa-layout-dispatch` (WIN): the silent-fallback mechanism is relevant, but
  its CUDA layout numbers do not transfer to Metal. Dynamic tracing observed
  the public `mx.fast.scaled_dot_product_attention` route.
- `prefill-bucket-graph-capture` (WIN): its first-use-versus-replay separation
  held as a measurement rule. The measured first-use envelope is not called
  compiler time or steady-state headroom.
- `attention-decode-kernel-swap` (ANTI): default-skipped; this task had zero
  speed candidates and no independently measured Metal attention share.
- `attn-backend-gputime-under-graph` (ANTI): held as an instrumentation rule.
  Python wall was not relabeled GPU time.
- `residual-add-norm-fusion` (CONDITIONAL): default-skipped because launch
  count alone is not removable wall evidence.

Prior M1 Pro evidence in `EXPERIENCE.md` also held: the earlier noisy stock
audit and custom-adapter `omoe.profile_mlx` shares are ineligible, and the
judge-tailored fused-QKV composition was not reused.

### 2. EVIDENCE

The exact untouched benchmark ran once:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx_stock \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --warmup 2 --repeats 5 \
  --output evidence/stock-product-baseline.json
```

Raw stock samples:

| sample | TTFT ms | post-first ms/token | full request ms |
|---:|---:|---:|---:|
| 1 | 2097.425792 | 82.347669 | 12555.579750 |
| 2 | 1452.972125 | 88.440155 | 12684.871750 |
| 3 | 2079.945167 | 79.386327 | 12162.008750 |
| 4 | 1725.417625 | 76.752119 | 11472.936750 |
| 5 | 1481.540916 | 68.551464 | 10187.576875 |
| median | 1725.417625 | 79.386327 | 12162.008750 |

This does not reproduce the owner anchor of `11.887089 ms/token`,
`260.588875 ms` TTFT, and `1771.844542 ms` e2e. The post-first span is
`19.888690 ms/token`. Immediately after the run, several unrelated host
processes were each observed at roughly 88–111% CPU; `pmset -g therm` reported
no recorded thermal or performance warning. This is co-observed noise, not a
causal attribution and not recoverable headroom.

The public callable was pinned to:

- source:
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/lib/python3.11/site-packages/mlx_lm/generate.py`;
- SHA-256:
  `270778ad53eaca55a8533d82e6752660fe5d2605c4aa0879b48a50a91f69345f`;
- MLX `0.31.2`, mlx-lm `0.31.3`;
- model manifest:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
- tokenizer JSON:
  `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`;
- prompt IDs:
  `0a8dee7a98a0c43b4f918016838627c51c20347a8f536a8ff63258d269f3aa54`;
- loaded parameters: 310 `bfloat16` arrays; safetensors: 311 BF16 tensors.

The decisive API audit is that bare `mx.synchronize()` synchronizes only the
default stream, while installed `generate_step` runs on its distinct
thread-local `generation_stream`. Thus the protected benchmark's final-drain
claim is not established by its actual call. The benchmark was not edited.

### 3. HYPOTHESIS

1. Repeated exact-generation-stream waits after the untouched endpoint would
   expose escaped final-lookahead work, but its conservative full-request share
   would remain below 5%.
2. Reversible tracing would identify public Qwen/cache/attention/norm/sampling
   dispatch, while public machine-readable GPU-busy and compile-hit evidence
   would remain unavailable on this wheel and host.

Both claims were supported.

### 4. TRY

Exactly one bounded profiling approach ran under the Metal lock: clocks plus
reversible delegate wrappers in one three-request diagnostic set
(`first_same_shape`, `warm_repeat_1`, `warm_repeat_2`). No Metal capture,
alternate backend, graph, kernel, bitwidth, layout change, or speed candidate
ran.

The first profiler invocation failed during setup because Python resolved an
exported package function instead of the `mlx_lm.generate` submodule. It failed
before the first request, produced no diagnostic sample, and was fixed
surgically. The successful set was the only sampled diagnostic set.

Raw request boundaries:

| request | TTFT ms | headline post-first ms/token | default-stream end wait ms | generation-stream residual ms | headline endpoint ms | fully drained ms |
|---|---:|---:|---:|---:|---:|---:|
| first same shape | 920.507750 | 57.747076 | 0.414208 | 14.593667 | 8254.386375 | 8268.986333 |
| warm repeat 1 | 666.386750 | 50.905108 | 19.802541 | 8.612625 | 7131.335500 | 7139.993750 |
| warm repeat 2 | 906.329125 | 51.478242 | 32.157667 | 0.928666 | 7444.065875 | 7445.003042 |

Each exclusive request ledger reconciles to exactly 100%. Nested delegate
timings are retained separately and never normalized or added.

Dynamic stock dispatch per request:

- 1 fresh prompt cache, 28 `KVCache` instances;
- one 511-token causal prefill chunk followed by the final prompt token;
- cache allocation 512 tokens initially, growing to 768 at offset 513;
- 130 Qwen model calls;
- 3,640 attention calls, all observed through
  `mx.fast.scaled_dot_product_attention`;
- prefill shape Q `[1,16,511,128]`, K `[1,8,511,128]`, causal mask;
- decode shape Q `[1,16,1,128]`, BF16 cache, mask `None`;
- 14,690 MLX RMSNorm calls;
- 129 default `mx.argmax` calls and 129 `mx.async_eval` submissions.

No Python-level quantized-attention or alternate-Qwen fallback fired. The
selected internal Metal shader/pipeline remains opaque, so this is not a claim
that a lower-level fallback was absent.

### 5. JUDGE

The only exact zero-cost boundary candidate was the final unconsumed lookahead.
Its two warm residuals were `8.612625` and `0.928666 ms/request`; the
conservative repeat is `0.928666 ms/request`.

Eligibility math:

- pre-registered owner thresholds:
  `0.594354 ms/token` or `88.592 ms/request`;
- 5% of this run's untouched walls:
  `3.969316 ms/token` or `608.100438 ms/request`;
- conservative residual:
  `0.928666 ms/request`, or `0.007636%` of the matching untouched e2e wall.

It misses even the smaller pre-registered full-request threshold by about
95×, and misses the matching measured 5% threshold by about 655×. The
first-use envelope (`976.487937 ms/request`) exceeds 5%, but is a mixed
compile/pipeline/allocation/noise envelope, is absent from hot steady state,
and is not a zero-cost removable role. It is ineligible by contract.

Decision: `NO_QUALIFYING_CONSUMER`. Reopen only with a supported,
machine-readable Metal command-buffer/GPU timing interface or an uncontended
untouched stock run plus a repeated exact, non-overlapping zero-cost role at or
above 5%. This is a measurement reopening condition, not a recommendation for
a kernel or optimization.

## Reconciled share table

| role | scope | method / perturbation | absolute | matching untouched share | overlap / exclusivity | zero-cost ceiling | repeat / uncertainty | consumer |
|---|---|---|---:|---:|---|---:|---|---|
| untouched post-first total | post-first | stock median-5 / no | 79.386327 ms/token | 100% | denominator | 0 | five raw samples above | PARK |
| untouched TTFT total | TTFT | stock median-5 / no | 1725.417625 ms/request | 100% | denominator | 0 | five raw samples above | PARK |
| untouched e2e total | full request | stock median-5 / no | 12162.008750 ms/request | 100% | denominator | 0 | five raw samples above | PARK |
| inter-yield generator wall | post-first | `next(generator)` clocks / yes | 51.191675 ms/token | 64.484% | overlaps scalar wait, Metal work, and every dispatch role | 0 | warm 50.905108, 51.478242 | PARK |
| exact generation-stream residual | full request | exact stream wait after protected endpoint / yes | 0.928666 ms/request | 0.007636% | exclusive diagnostic boundary, outside headline; not added | 0.928666 | warm 8.612625, 0.928666; minimum used | PARK |
| default-stream endpoint wait | full request | bare `mx.synchronize()` / yes | 25.980104 ms/request | 0.213617% | exclusive before residual | 0 | warm 19.802541, 32.157667 | PARK |
| first-use envelope | full request | first minus warm median / yes | 976.487937 ms/request | 8.029% | first-use only, not hot | 0 | first 8268.986333; warm 7139.993750, 7445.003042 | PARK |
| Qwen model Python-call residence | full request | reversible wrapper / yes | 2499.972161 ms/request | 20.556% | nested with attention/norm/cache | 0 | warm 2566.476, 2433.469 | PARK |
| default argmax call residence | full request | reversible wrapper / yes | 10.564541 ms/request | 0.086865% | nested in generator advance | 0 | warm 2.103, 19.026 | PARK |
| async-eval call residence | full request | reversible wrapper / yes | 4005.961476 ms/request | 32.938% | includes queue backpressure/useful execution; nested | 0 | warm 3945.660, 4066.263 | PARK |
| cache construction residence | full request | reversible wrapper / yes | 0.245604 ms/request | 0.002019% | nested in TTFT; fresh cache is invariant | 0 | warm 0.124, 0.367 | PARK |
| Metal GPU-busy / command-buffer duration | post-first | API/tool probe / n/a | unavailable | unavailable | not summed | unavailable | MLX Python exposes no timestamps; `xcrun -f xctrace` rc 72 | SKIP |
| compile/cache hits or recompiles | full request | API/source probe / n/a | unavailable | unavailable | not summed | unavailable | no public counters; stock SwiGLU is `mx.compile(shapeless=True)` | SKIP |
| isolated `y.item` scalar wall | post-first | API/source probe / n/a | unavailable | unavailable | nested in inter-yield wall | unavailable | no completion event/callback | SKIP |

The host-visible top roles are `mx.async_eval` call residence
(`4005.961476 ms/request`) and top-level Qwen graph-construction/call residence
(`2499.972161 ms/request`), nested inside the generator wall. They are not
GPU-busy, are not additive, and have no demonstrated zero-cost removal, so they
do not nominate a consumer.

## Tool provenance and measured SKIPs

- `mx.async_eval` exposes no event or duration handle.
- `mx.synchronize(stream)` exposes exact-stream waiting, which the profiler
  uses only at request boundaries.
- MLX exposes allocator bytes but not GPU timing.
- MLX exposes `mx.compile` but no hit/miss/recompile or Metal pipeline counters.
- `mx.metal.start_capture/stop_capture` exists, but capture was not run because
  the owner selected one profiling approach and local analysis is unavailable.
- `/usr/bin/xctrace` is a shim; `xcrun -f xctrace` returns 72:
  `unable to find utility "xctrace"`.
- `xcrun -f metal` likewise returns 72.
- Full machine-readable details and errors are in
  `evidence/stock-product-profile.json`.

Artifact hashes:

- `evidence/stock-product-baseline.json`:
  `65c85e7dbddb1cda1960924909c449f49af0c3316ba0ebe0214ee22015e5795d`;
- `evidence/stock-product-profile.json`:
  `b1f60e66d6645f5344677f53b762ac12ccdf43b8e0581e22b40b89b9da23e3a5`.

## Validation

- pre-edit smoke: PASS;
- post-edit smoke (including new module import): PASS;
- focused tests:
  `python -m pytest -q tests/test_profile_mlx_stock.py tests/test_bench_mlx_stock.py`
  → `19 passed`;
- positive gate:
  - teacher-forced `126/128 = 98.438%` PASS;
  - sequential batch `63/64 = 98.438%` PASS;
  - split-prefill `2/2` PASS;
  - Paris PASS;
  - timing samples
    `[71.246300, 78.930841, 82.051552, 77.991209, 86.845543]`;
  - `GATE PASS`, median `78.930841 ms/token`;
- negative control:
  - teacher-forced `0/128` FAIL as intended;
  - batch `0/64` FAIL as intended;
  - `CONTROL PASS`;
- `git diff --check`: PASS.

No reference oracle, gate, prompt, workload builder, threshold, denominator,
negative control, existing stock benchmark, or site-package file changed.
There is no candidate variant and therefore no variant/VERDICT docstring to
add. No recipe was drafted because this measurement task tried no candidate;
the stream mismatch is preserved directly in runnable profiler evidence.

Cost: approximately 48 minutes wall, zero speed candidates, one profiling
approach, one stock baseline set, one successful diagnostic set, one positive
gate, and one negative control. The failed profiler setup consumed no request.

NO_QUALIFYING_CONSUMER

TASK-DONE qwen3-06b-m1pro-mlx-stock-path-profile

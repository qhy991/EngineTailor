---
slug: qwen3-06b-m1pro-mlx-stock-stream-reconcile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: median_exact_generation_stream_post_first_ms_per_token
metric_before: 79.38632742532961
metric_after: 10.670465220583559
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: The sole paired set closed all endpoint identities and passed the gate/control, but persistent recorded host contention keeps its median non-authoritative.
---

# Result: stock generation-stream reconciliation

## Outcome

`STOP`: the implementation, paired runtime set, positive gate, and negative
control are complete. All endpoint identities and correctness checks passed,
but three immediately pre-run host samples showed persistent material
contention. The fixed contract says a contended set is `UNRECONCILED` rather
than an authoritative denominator and forbids a second approach or rerun.

Consequently:

- paired benchmark sets used: `1 / 1`;
- positive gates used: `1 / 1`;
- negative controls used: `1 / 1`;
- fresh measured requests and identity equations: `10 / 10`;
- `evidence/stock-stream-reconciliation.json`: created and schema-validated;
- the observed exact median is recorded, but no performance or speedup claim is
  made from the contended set;
- no default measurement-contract change is eligible to leave this STOP
  branch.

The task began at `2026-07-23T20:58:36Z`; all three authorized runtime commands
completed by about `2026-07-23T22:28Z`, within the existing two-hour budget.

## MEMORY — prior experience and recipes

The task reused the M1P stock-path profile rather than inventing a third
profiler. Its decisive API evidence was that bare `mx.synchronize()` waits the
default stream while installed public `generate_step` submits through a
distinct thread-local `mlx_lm.generate.generation_stream`.

Consulted recipes:

| recipe | prior verdict | applicability here |
|---|---|---|
| `prefill-bucket-graph-capture` | WIN | Its measurement discipline held: compilation/warm-up must remain outside steady-state samples. Its CUDA graph technique did not apply to the stock MLX boundary task. |
| `attn-backend-gputime-under-graph` | ANTI | Held as a default skip: eager wall time cannot nominate a backend under a different production boundary. No attention candidate was tried. |
| `attention-decode-kernel-swap` | ANTI | Held as a default skip: the task allowed zero speed candidates and exposed no changed precondition. |
| `sdpa-layout-dispatch` | WIN | Consulted for reuse-first discipline, but no layout/backend change was legal in this measurement-only task. |
| `cross-backend-norm-rope-cast-parity` | WIN | Its unchanged-gate rule carried forward; no numerical/model-path change was made. |

No recipe was drafted: the runtime set revalidated the already archived M1P
stream mechanism but persistent host contention prevented an authoritative
transfer claim. The runnable contract is preserved in code and documentation.

## EVIDENCE — measured boundary before implementation

Historical comparison:

| record | post-first ms/token | TTFT ms | full request ms | status |
|---|---:|---:|---:|---|
| owner anchor at `73b997d` | 11.887089 | 260.588875 | 1771.844542 | historical, now suspected under-drained |
| M1P untouched legacy endpoint | 79.386327 | 1725.417625 | 12162.008750 | five raw repeats; endpoint audit failed |
| owner / M1P ratio | 6.678366x | 6.621225x | 6.864038x | unresolved historical drift |
| fresh paired legacy-attributed endpoint | 10.699255 | 215.590334 | 1608.547209 | measured diagnostic; host contended |
| fresh exact-attributed endpoint | 10.670465 | 222.459625 | 1578.185042 | exact boundary observed; host contended |
| M1P / fresh exact ratio | 7.439819x | 7.756093x | 7.706326x | drift collapsed after exact request isolation |

M1P untouched raw legacy samples:

| sample | TTFT ms | legacy post-first ms/token | legacy full request ms |
|---:|---:|---:|---:|
| 1 | 2097.425792 | 82.347669 | 12555.579750 |
| 2 | 1452.972125 | 88.440155 | 12684.871750 |
| 3 | 2079.945167 | 79.386327 | 12162.008750 |
| 4 | 1725.417625 | 76.752119 | 11472.936750 |
| 5 | 1481.540916 | 68.551464 | 10187.576875 |
| median | 1725.417625 | 79.386327 | 12162.008750 |

M1P's diagnostic exact-stream residuals were `14.593667 ms/request`
first-shape, then `8.612625` and `0.928666 ms/request` warm. The conservative
warm residual was only `0.007636%` of the matching untouched e2e wall, but the
three values were not a protected paired request ledger and could not
reconcile the 6.678x historical drift.

The largest M1P host-visible roles were nested `mx.async_eval` call residence
at `4005.961476 ms/request` and top-level Qwen call residence at
`2499.972161 ms/request`. They are not GPU-busy time, are not additive, and
have no demonstrated zero-cost removal. Metal command-buffer duration remained
unavailable. Because this target is Apple Metal rather than CUDA, the
CUDA-vendor probe, `nsys`, and `ncu` were correctly not run.

## HYPOTHESIS

Falsifiable claim:

> Resolving the installed `mlx_lm.generate` module explicitly and synchronizing
> its exact `generation_stream` immediately before and after each unchanged
> public-generator request will close request carryover. In paired mode, every
> request will satisfy
> `legacy endpoint wall + post-legacy exact residual = exact endpoint wall`
> within `1e-6 ms`, and five exact-attributed samples after exactly two warm-up
> requests will be stable enough to define the corrected median.

The mechanical parts of the claim were supported: all 10 identities had
`0.0 ms` error, measured pre-request exact drains had a `0.054250 ms` median
and `0.413542 ms` maximum, and the exact-arm median had `5.011%` CV and
`2.475%` median absolute deviation. The final authority claim remains rejected
because the pre-recorded host-integrity condition failed.

## TRY — one measurement-boundary implementation

The branch contains exactly one measurement-boundary implementation and zero
speed candidates:

- resolves the actual submodule with
  `importlib.import_module("mlx_lm.generate")`;
- makes exact generation-stream draining the corrected CLI mode;
- exact-drains outside the request timer before every request and after
  generator exhaustion;
- leaves the public `generate_step` loop unchanged, with no inserted
  evaluation, scalar read, callback, or synchronization;
- retains the historical bare-default-stream endpoint only in paired
  diagnostic mode, followed by mandatory exact cleanup;
- runs exactly two total warm-up requests, then five measured requests per
  endpoint-attribution arm;
- alternates AB/BA attribution labels while retaining the physical
  legacy-then-exact endpoint order required for same-request identities;
- records raw warm-up/measured ledgers, endpoint waits, order, warm state,
  127-token post-first denominators, identities, streams, and provenance;
- recomputes and validates all serialized counts, slots, phase sums,
  throughputs, per-arm ledgers, medians, and identity summaries;
- updates the stock profiler to use the exact endpoint as its headline and
  denominator;
- documents the corrected request boundary and diagnostic-only legacy
  endpoint.

There is no `Op.variants` dictionary in this stock benchmark/profiler surface,
and no speed candidate was legal, so no variant/VERDICT docstring applies.
`default_on: false` records that this unaccepted STOP branch must not alter the
integrated default despite its green mechanical and correctness checks.

## Fresh paired raw table

The contract-authorized command was run exactly once:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx_stock --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --warmup 2 --repeats 5 --drain-mode paired --output evidence/stock-stream-reconciliation.json
```

Warm-up requests:

| order | warm state | attributed arm | TTFT ms | legacy post-first ms/token | exact post-first ms/token | residual ms | pre-drain ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | cold first request | legacy | 555.341667 | 10.958551 | 11.039898 | 10.331167 | 0.358167 |
| 1 | warming after one request | exact | 258.070500 | 11.085067 | 11.159359 | 9.435125 | 0.166167 |

All five measured pairs:

| pair | order | attributed arm | TTFT ms | legacy post-first ms/token | legacy e2e ms | exact post-first ms/token | exact e2e ms | residual ms | identity error ms | pre-drain ms |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | legacy | 249.741792 | 10.699255 | 1608.547209 | 10.814608 | 1623.196959 | 14.649750 | 0.000000 | 0.033792 |
| 0 | 1 | exact | 223.035959 | 10.595793 | 1568.701667 | 10.670465 | 1578.185042 | 9.483375 | 0.000000 | 0.413542 |
| 1 | 0 | exact | 234.003041 | 10.410231 | 1556.102333 | 10.485190 | 1565.622125 | 9.519792 | 0.000000 | 0.053083 |
| 1 | 1 | legacy | 215.590334 | 12.929837 | 1857.679584 | 12.999243 | 1866.494167 | 8.814583 | 0.000000 | 0.041666 |
| 2 | 0 | legacy | 255.094250 | 10.416337 | 1577.969083 | 10.468364 | 1584.576500 | 6.607417 | 0.000000 | 0.065917 |
| 2 | 1 | exact | 218.017833 | 11.445137 | 1671.550250 | 11.519379 | 1680.979000 | 9.428750 | 0.000000 | 0.046083 |
| 3 | 0 | exact | 216.311792 | 10.336422 | 1529.037334 | 10.406355 | 1537.918875 | 8.881541 | 0.000000 | 0.055417 |
| 3 | 1 | legacy | 212.226459 | 10.385807 | 1531.223917 | 10.458988 | 1540.517959 | 9.294042 | 0.000000 | 0.042000 |
| 4 | 0 | legacy | 214.492500 | 11.371022 | 1658.612250 | 11.445332 | 1668.049666 | 9.437416 | 0.000000 | 0.059833 |
| 4 | 1 | exact | 222.459625 | 11.418467 | 1672.604917 | 11.487446 | 1681.365292 | 8.760375 | 0.000000 | 0.068583 |

Measured summaries:

| quantity | raw values | median | stability |
|---|---|---:|---|
| exact-attributed post-first ms/token | 10.670465, 10.485190, 11.519379, 10.406355, 11.487446 | 10.670465 | span 1.113024; CV 5.011%; MAD 2.475% |
| legacy-attributed post-first ms/token | 10.699255, 12.929837, 10.416337, 10.385807, 11.371022 | 10.699255 | span 2.544030; CV 9.548%; MAD 2.930% |
| residual ms/request, all requests | 14.649750, 9.483375, 9.519792, 8.814583, 6.607417, 9.428750, 8.881541, 9.294042, 9.437416, 8.760375 | 9.361396 | MAD 3.409% |
| exact-attributed e2e ms | 1578.185042, 1565.622125, 1680.979000, 1537.918875, 1681.365292 | 1578.185042 | CV 4.204%; MAD 2.551% |

Every request satisfied
`legacy e2e + residual = exact e2e` with maximum absolute error `0.0 ms`.
The exact median was `0.897652x` the owner anchor and `0.134412x` the M1P
legacy median. Fresh exact and legacy-attributed medians differed by only
`-0.269%`; the `9.361396 ms/request` residual corresponds to
`0.073712 ms` over each of the 127 post-first tokens. The old 6.678x drift was
therefore not an exact-drain cost: it collapsed when every request began and
ended with exact-stream isolation.

## Host integrity

The shared lock was free in every sample. No owner process was killed, paused,
or modified.

| UTC time | load / CPU state | dominant unrelated consumers | decision |
|---|---|---|---|
| 2026-07-23 22:20:56 | load `32.34 / 23.83 / 26.70` | AgentSignalLight `92.0%`; draw.io `84.3%`; WindowServer `41.5%`; StorageManagement `26.5%` | materially contended |
| about 22:21:31 | load `29.01 / 23.95 / 26.63`; CPU only `41.71%` idle; 136 MiB unused memory; 5.23 GiB compressed | draw.io `82.0%`; WindowServer `48.2%`; StorageManagement `38.7%` plus other active services | materially contended |
| about 22:22 | load `23.82 / 23.24 / 26.25` | AgentSignalLight `126.5%`; draw.io `98.1%`; WindowServer `46.1%` | materially contended |
| 2026-07-23 22:23:16 | 219 MiB unused memory; 6.40 GiB compressed | AgentSignalLight `89.2%`; draw.io `78.7%`; WindowServer `47.0%`; StorageManagement `34.6%` | persistent; STOP |

Additional integrity facts:

- `pmset -g therm`: no recorded thermal, performance, or CPU-power warning;
- power: AC, battery 100% and charged;
- lock: `/tmp/ane-m1pro-metal.lock`, device `16777230`, inode `321513703`,
  owner `anonymous`, no `lsof` owner;
- target: MacBookPro18,3, Apple M1 Pro, 16 GiB unified memory, 14-core GPU,
  Metal 4;
- `/opt/homebrew/bin/flock` available;
- no competing MLX benchmark was observed, but persistent CPU/memory pressure
  and active GUI GPU services made the host non-quiescent;
- `xcrun -f metal` and `xcrun -f xctrace` both returned 72 (unavailable).

The absence of a thermal warning does not override the directly observed
contention. The dominant processes had elapsed times of roughly 4 days and
1.5 days, so this was not a short compilation transient.

## Provenance

Pinned unchanged workload:

- model: `Qwen/Qwen3-0.6B`;
- revision: `c1899de289a04d12100db370d81485cdf75e47ca`;
- official BF16 model manifest SHA-256:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
- runtime parameters: 310 `bfloat16` arrays;
- safetensors: 311 BF16 tensors, 751632384 elements;
- tokenizer JSON SHA-256:
  `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`;
- prompt-ID SHA-256:
  `0a8dee7a98a0c43b4f918016838627c51c20347a8f536a8ff63258d269f3aa54`;
- public `mlx_lm.generate.generate_step` source SHA-256:
  `270778ad53eaca55a8533d82e6752660fe5d2605c4aa0879b48a50a91f69345f`;
- packages: Python `3.11.2`, MLX `0.31.2`, mlx-lm `0.31.3`, PyTorch
  `2.12.1`, Transformers `5.12.1`;
- branch base: `f08925fe57536ec2ad42529af9abfc87bb7ee8f9`;
- current benchmark source SHA-256:
  `a67fbe637fa67b9b4fdd07dbd59b49bb0ef4da6f5a33401ca9d4b8db3c78ee39`;
- current profiler source SHA-256:
  `3aaa3431e0335d6d4d087ac75a193ca991af43b9ebf66b16cac01c1b51b91e4a`;
- fresh reconciliation artifact SHA-256:
  `0181c14f18a5908448a8e0c74a8ce0c6ddb67e3a83ed15d5ecd92cd00d629b0b`;
- M1P baseline artifact SHA-256:
  `65c85e7dbddb1cda1960924909c449f49af0c3316ba0ebe0214ee22015e5795d`;
- M1P profile artifact SHA-256:
  `b1f60e66d6645f5344677f53b762ac12ccdf43b8e0581e22b40b89b9da23e3a5`.

## Validation

- `.task-contract.json` strict parse: PASS;
- pre-edit smoke: PASS;
- final smoke after implementation: PASS;
- one intermediate smoke caught a local syntax typo during validator
  hardening; it was corrected immediately, and all subsequent smoke runs
  passed;
- focused weight-free tests:
  `python -m pytest -q tests/test_bench_mlx_stock.py tests/test_profile_mlx_stock.py`
  → `32 passed`;
- `ruff check`: PASS;
- `ruff format --check`: PASS;
- `git diff --check`: PASS;
- two independent final read-only audits: no blocker before runtime;
- paired benchmark: one exact contracted set; artifact schema validation PASS,
  10/10 identities, maximum error `0.0 ms`;
- positive gate: teacher-forced `126/128 = 98.438%` PASS; sequential batch
  `63/64 = 98.438%` PASS; split-prefill `2/2` PASS; Paris PASS; timing samples
  `[21.090946, 23.646813, 24.749620, 19.532463, 22.317287]`;
  `GATE PASS`, median `22.317287 ms/token`;
- negative control: corrupted candidate `0/128` and `0/64` as intended;
  `CONTROL PASS`.

The diff changes only the stock benchmark, stock profiler, their focused tests,
MLX stock/Metal documentation, and this result. It does not change the
reference oracle, gate, prompt, workload builder, thresholds, denominators,
negative control, or site-packages.

## JUDGE

Decision: `STOP`, not `ENABLE` and never `WIN`. The implementation's mechanical
contract passed: exact-stream carryover closure, all identities, raw-ledger
validation, focused tests, positive gate, and negative control are green. The
observed exact samples are internally coherent, but the acceptance authority
also requires a quiescent protected host. Persistent unrelated CPU/memory
contention was recorded immediately before this sole set, so the measured
`10.670465 ms/token` cannot become the authoritative denominator or authorize
the default measurement-contract change.

Reopen only when an immediately pre-run integrity sample shows a quiescent
host: no competing MLX/Python/Metal workload, no persistent unrelated
multi-core consumers, substantially recovered CPU idle/memory headroom, clean
thermals, and the same free shared-lock identity. The single allowances in this
task are exhausted; any new run requires a new owner-authorized budget. This is
a measurement precondition, not a speed-candidate recommendation.

UNRECONCILED reason=host_contention
TASK-DONE qwen3-06b-m1pro-mlx-stock-stream-reconcile

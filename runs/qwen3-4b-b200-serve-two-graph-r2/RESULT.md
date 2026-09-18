---
slug: qwen3-4b-b200-serve-two-graph-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3078.558691
metric_after: 4654.811695
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;prefill-bucket-graph-capture=HELD;qk-norm-rope-fusion-under-graph=HELD;kv-write-fusion-combined-buffer=HELD
summary: The exact Qwen3-4B/B200 c16 two-graph scenario improved pooled VibeSys output throughput from 3078.559 to 4654.812 tok/s (+51.20%) with both opposite-order pairs above +50%, reproducible arms, 98.4% gate agreement, exact rollback, and no B=1 guardrail regression.
---

# RESULT — Qwen3-4B B200 fixed two-graph serving scenario

## Outcome

**WIN, default-ON for the exact qualified scenario.** Candidate 1 adds one
address-stable B=1/T=64 admit/prefill CUDA graph (Graph A) and reuses the
existing B=16/K=256 decode graph (Graph B). The valid opposite-order retry
measured:

| order | rollback median | candidate median | gain |
|---|---:|---:|---:|
| OFF → ON | 3101.704 tok/s | 4660.262 tok/s | **+50.25%** |
| ON → OFF | 3055.413 tok/s | 4635.005 tok/s | **+51.70%** |
| pooled 10 samples/arm | 3078.559 tok/s | 4654.812 tok/s | **+51.20%** |

Rollback medians reproduced within **1.49%** and candidate medians within
**0.54%**, both below 5%. Every retained request set had zero failed requests.
All correctness, health, path, smoke, guard, gate/control, and B=1 PP/TG
conditions are green. `ANE_SERVE_QWEN_TWO_GRAPH=0` remains the exact same-binary
rollback.

The task contract was complete (`task_contract_version=2`, no legacy warning or
unknown target/metric/repeat/budget/gate field). I used one mandatory
discriminator, one implementation candidate, and the single permitted whole
c16 A/B retry. Candidate 2 was not admissible because the fresh residual ceiling
was below 5%.

## Memory and evidence decision

I read `recipes/INDEX.md`, `EXPERIENCE.md`, the campaign/backlog records,
`docs/library-source-fusion.md`, and `.agents/skills/omoe-profiling/SKILL.md`
before coding. The registered headroom was the calibrated **52.5% singleton
eager-prefill wall share**, with 70.8% G=1 admit groups, about 140k eager
launches, and 3.23 s synchronization in the task citation. That made a
consumer-inclusive graph-replay discriminator more direct than NCU: the
question was whether eliminating host launch/synchronization around the full
admission consumer moved wall time, not whether one kernel had an optimization
opportunity.

No `nsys` or `ncu` run was needed after the discriminator answered that fork.
Persistent/CLC was `NOT_APPLICABLE`: this G=1 small-M path has no independent
safe problem queue and no evidence of two output-tile waves per SM. No custom
kernel or vendor deepening was attempted.

### No-product-edit discriminator

Prompt token lengths from the exact checker pool were
`[5, 11, 13, 5, 33, 62, 11, 12, 1, 9, 11, 8, 55]`
(min/median/max **1/11/62**). A T=64 envelope therefore covered the entire
fixed pool. It executes 832 fixed-envelope tokens for 236 real tokens
(71.63% padding); this deliberately pessimistic padding cost was included.

Graph A warmup/capture cost was **549.726/15.152 ms**, excluded from replay
timing. Graph B K256 measured **2.824 ms wall / 2.807 ms CUDA-event** and was
already present, so no new Graph B saving is claimed.

Each row below is the median of seven rotated-order measurements. “GPU” is the
CUDA-event duration. “accepted” is the already-optimized
`forward_prefill_batched` exploratory path; the true rollback is “current”
`prefill_slot -> model.forward`, which is what the c16 OFF arm uses.

| T | current wall/GPU ms | accepted wall/GPU ms | Graph A wall/GPU ms | Graph A store wall/GPU ms |
|---:|---:|---:|---:|---:|
| 1 | 36.608 / 36.388 | 10.569 / 10.205 | **3.422 / 3.395** | 2.247 / 2.205 |
| 5 | 35.134 / 34.896 | 10.557 / 10.336 | **3.466 / 3.425** | 2.081 / 2.040 |
| 8 | 38.515 / 38.224 | 10.669 / 10.450 | **3.437 / 3.400** | 2.121 / 2.089 |
| 9 | 36.581 / 36.379 | 9.833 / 9.629 | **3.431 / 3.394** | 2.087 / 2.050 |
| 11 | 41.877 / 41.576 | 12.662 / 12.342 | **3.445 / 3.403** | 2.683 / 2.642 |
| 12 | 34.865 / 34.625 | 10.289 / 10.072 | **3.416 / 3.382** | 2.133 / 2.099 |
| 13 | 37.119 / 36.878 | 10.313 / 10.092 | **3.428 / 3.394** | 2.009 / 1.971 |
| 33 | 35.964 / 35.710 | 10.808 / 10.556 | **3.427 / 3.388** | 2.042 / 2.001 |
| 55 | 35.597 / 35.181 | 9.911 / 9.677 | **3.401 / 3.368** | 2.094 / 2.055 |
| 62 | 37.065 / 36.857 | 10.080 / 9.838 | **3.360 / 3.320** | 2.059 / 2.028 |

Pool-weighted wall was **37.555 → 3.430 ms/admit**, saving 34.125 ms/admit.
The conservative calculation used the worst retained current-vs-Graph-A
envelope at every prompt length (**27.664 ms/admit**), the minimum retained
request rate (**22.381 req/s**), singleton rows 1244/2704 (**46.01%**), and an
additional 0.5 exposed-wall discount. It still projected **14.242% recovered
wall / +16.61% throughput**, above the 5% implementation bar. The point
projection was +58.90%.

### Falsifiable hypothesis

> One B=1/T=64 fixed-envelope graph that includes the full prefill body,
> real-last-logit selection, and masked direct-to-slot KV materialization will
> recover at least 5% exact-c16 served wall, while every shape/contract miss
> uses the prior path unchanged.

The isolated consumer and both e2e pairs confirmed the speed claim. The
teacher-forced gate and fallback/slot suite confirmed the semantics.

## Implementation and exact scope

Commit **`a2ef683`** adds:

- `omoe/backends/qwen_two_graph.py`: one captured Graph A over stable token,
  length, slot, temporary-KV, logits, and argmax storage. It appends zero
  padding, passes the real length into attention, gathers the real final logit,
  and masks KV writes so padding never becomes live.
- `omoe/serve_openai.py`: singleton admission dispatch before the unchanged
  fallback, health/counter reporting, and exact `0|1|auto` selector.
- `tests/test_qwen_two_graph.py`: selector, fallback, dispatch, EOS, and
  max-token tests.
- `scratch/check_qwen_two_graph.py`: reproducible discriminator and GPU
  shape/slot/teacher-forced validation.

Default `auto` activates only when all of these hold: Qwen3, BF16 CUDA,
capacity 16, max length 2048, and an existing K256 decode graph. Unsupported
mode/shape, capture error, OOM, replay error, T>64, wrong dtype/device, or
invalid slot fails closed to the previous singleton path. G>=2 admission is
untouched. Decode fallback graphs K512/K1024/K2048 remain present.

The health contract names exactly two fast-scenario keys:

1. Graph A: `{phase: admit_prefill, batch: 1, token_bucket: 64}`
2. Graph B: `{phase: decode, batch: 16, context_bucket: 256}`

It does not mislabel the general K512/K1024/K2048 fallbacks as new
fast-scenario graphs.

## Correctness and lifecycle validation

The product GPU suite covered T=1,2,11,62,63,64; slots 0,3,5,7,15; repeated slot
5; unrelated slots; selected-slot tails; repeated calls; G>=2 uniform and
padded batches; and T=65 fallback after a prior replay.

| check | result |
|---|---|
| teacher-forced candidate vs oracle | **508/516 = 98.45%** (bar 98%) |
| T=1 | 127/129 = 98.45% |
| T=2 | 126/129 = 97.67% |
| T=11 | 127/129 = 98.45% |
| T=62 | 128/129 = 99.22% |
| T=63/T=64 | correct length/first; selected tail and unrelated slots unchanged |
| T=65 after replay | Graph A miss, exact fallback returned `(65, 14085)` |
| repeated T=11/slot=5 | both returned `(11, 1052)` |
| G>=2 uniform | two `(11, 1052)` results through unchanged batched path |
| G>=2 padded | `(5, 12095)` and `(8, 5443)` through unchanged batched path |
| EOS/max_tokens=1 lifecycle | unit test confirms slot release |
| product counters | capture 1, replay 12, fallback/miss 1, failure 0, slot reuses 8 |

For semantic T=1/11/62 discriminator cases, the first token agreed, only real KV
positions were written, and selected tails plus unrelated slots remained
unchanged. Real KV values are not asserted bit-exact because fixed-envelope
batched math is a faithful numerical class; the teacher-forced oracle gate is
the authority.

The final default launch with the selector unset reported requested `auto`,
effective `1`, capture 1, replay 23, fallback 0, failure 0, and slot reuses 22.
Its pinned accuracy checker and serve-path probe both passed.

## Exact VibeSys c16 evidence

Command for every timed sample:

```bash
flock /tmp/ane-b200-serve-c16-host.lock \
  $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python \
  $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py \
  --url http://127.0.0.1:18176 --concurrency 16 --duration 20 \
  --max-tokens 128 --temperature 0 \
  --output-json /tmp/qwen3-qs7-r2-c16.json
```

Every arm started a fresh server, passed pinned accuracy and
`probe_serve_path --expect batched_graph_decode`, discarded the listed warmup,
retained exactly five literal JSONs, and shut down cleanly. All retained JSONs
have `num_failed=0`.

| sequence | mode | discarded warmup | five retained aggregate output tok/s | median |
|---|---|---:|---|---:|
| untouched baseline | OFF/default before edit | 1759.463888 | 2864.721513, 3022.176720, 2941.906204, 3109.792023, 3119.532391 | 3022.176720 |
| first pair 1 | OFF | 1829.339558 | 3197.683222, 3186.493625, 3180.764356, 3214.511808, 3108.141879 | 3186.493625 |
| first pair 1 | ON | 2959.235196 | 4379.689138, 4744.375196, 4689.669940, 4796.049288, 4748.019634 | 4744.375196 |
| first pair 2 | ON | 3120.138050 | 4381.179496, 4588.779886, 4681.227511, 4642.808281, 4539.093137 | 4588.779886 |
| first pair 2 | OFF | 1533.798245 | 2592.153597, 2775.604511, 2818.380231, 2894.034056, 2838.066554 | 2818.380231 |
| **retry pair 1** | **OFF** | 1709.906479 | 2695.201193, 3150.868295, 3101.704351, 3148.542329, 2898.665465 | **3101.704351** |
| **retry pair 1** | **ON** | 2959.584750 | 4164.687304, 4649.361535, 4677.832664, 4660.261854, 4721.107148 | **4660.261854** |
| **retry pair 2** | **ON** | 3137.067519 | 4432.144925, 4575.200599, 4670.641075, 4753.961093, 4635.004760 | **4635.004760** |
| **retry pair 2** | **OFF** | 1729.636171 | 2804.443721, 3055.413031, 3136.638984, 2927.467542, 3305.647857 | **3055.413031** |

The first full set was preserved but invalid: pair gains were +48.89% and
+62.82%, pooled gain +55.34%, and candidate reproducibility 3.28%, but OFF
medians differed by **11.55%**, above 5%. Per contract I reran the entire
opposite-order set once; no individual arm or sample was rerun.

The accepted retry has pair gains **+50.25%/+51.70%**, pooled **+51.20%**,
OFF reproducibility **1.49%**, and ON reproducibility **0.54%**. ON final health
reported:

| arm | Graph A capture/replay/fallback/failure | Graph keys |
|---|---|---|
| retry pair 1 ON | 1 / 2597 / 0 / 0 | A=T64/B1; B=K256/B16; fallbacks 512/1024/2048 |
| retry pair 2 ON | 1 / 2643 / 0 / 0 | A=T64/B1; B=K256/B16; fallbacks 512/1024/2048 |

Each of the four accepted-retry arms had accuracy PASS:
sentinel 100%, known answers 87.5%, determinism 100%, zero transport errors.
Each had serve-path PASS and common health attesting continuous batch capacity
16, batched graph decode, attention scaling, retire overlap, async SSE,
pad-bucketing, and batched prefill.

## B=1 PP/TG guardrail

Pinned command:

```bash
flock /tmp/ane-b200-serve-c16-host.lock python -m omoe.bench_pp_tg \
  --arch qwen3 --model $DATA/models/Qwen3-4B \
  --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 1 \
  --engine omoe --json --no-record \
  --jsonl /tmp/qwen3-qs7-r2-pp-tg.jsonl
```

This benchmark does not import or execute the serving dispatcher, so mode 0 and
mode 1 are statically the same B=1 code. I nevertheless ran two complete
process-level pairs in opposite order. PP process medians were noisy; both raw
pairs are retained rather than selecting one.

| metric | pair 1 OFF | pair 1 ON | pair 2 ON | pair 2 OFF | pooled OFF | pooled ON | abs Δ / allowed |
|---|---:|---:|---:|---:|---:|---:|---:|
| PP4k ms | 27.5323 | 27.6453 | 28.0736 | 27.7769 | 27.6546 | 27.8595 | **0.2049 / 0.3000 PASS** |
| PP8k ms | 60.1410 | 62.6715 | 61.5037 | 62.8569 | 61.4990 | 62.0876 | **0.5887 / 0.6150 PASS** |
| TG4k ms/step | 2.660895 | 2.660896 | 2.662804 | 2.660725 | 2.660810 | 2.661850 | **0.001040 / 0.3000 PASS** |
| TG8k ms/step | 2.806418 | 2.805645 | 2.799315 | 2.795388 | 2.800903 | 2.802480 | **0.001577 / 0.3000 PASS** |

The first pair’s PP8 difference was 2.530 ms and the reverse pair’s was
1.353 ms, despite identical unreachable code. Pooling the two complete orders
(not individual repeats) gives the table above and clears
`max(1%, 0.3 ms)` at both depths. The untouched pre-edit medians were PP4k
26.5659, PP8k 62.3762, TG4k 2.661744, TG8k 2.806169; the final candidate is
also consistent with those aside from the same PP4 process noise.

`--no-record` intentionally did not create the requested JSONL file in this
repository version; the command’s complete JSON stdout, including every
five-sample vector, is preserved in the evidence logs.

## Acceptance authority

| check | final result |
|---|---|
| `python -m omoe.smoke` before work and after every edit | **SMOKE PASS** |
| focused unit tests | **10/10 PASS** via built-in `unittest` |
| product GPU shape/slot suite | **PASS**, 508/516 = 98.45% |
| `python -m omoe.gate 128` | **GATE PASS**, 126/128 = 98.4% |
| distinct B16 | 507/512 = 99.0% |
| distinct B64 | 2040/2048 = 99.6% |
| batched prefill B16/T128 | 509/512 = 99.4% |
| Paris / batched decode / prefix cache | **PASS / PASS / PASS** |
| graph decode | 2.68 ms/token, median of 5 |
| `python -m omoe.gate 128 --negative-control` | **CONTROL PASS**; broken top-1 19/128 = 14.8%, B16 63/512, B64 294/2048, batched-prefill 62/512 |
| pinned VibeSys accuracy, every A/B arm | **PASS**, zero transport errors |
| serve-path probe, every A/B arm | **SERVE PATH PASS** |
| final unset-selector default server | health/accuracy/path **PASS** |
| `orchestrate/guard.py ... --warnings-as-errors` | **PASS**, judges and oracle untouched |

`pytest` is not installed in the pinned environment; per policy I did not
install it. The equivalent built-in `python -m unittest -v
tests.test_qwen_two_graph tests.test_serve_path_probe` ran all ten focused
tests successfully.

## Candidate 2 decision

**STOP after Candidate 1; Candidate 2 was not opened.** The entire remaining
Graph A replay is only 3.430 ms/admit. Even the impossible upper bound of
removing all of it at the conservative 10.296 singleton admits/s is about
3.53% served wall, below the mandatory fresh 5% ceiling. The measured
direct-to-slot store component is only 2.009–2.683 ms/admit, lower still.

Evidence that would reopen deepening: a changed workload with singleton
frequency high enough that the measured residual exceeds about 4.86 ms/admit
at 10.296 admits/s, or a new profile showing a producer-plus-consumer residual
above 5% served wall. Without that precondition, fusing temporary KV,
qk-norm/RoPE, or writing a custom megakernel would violate the candidate-entry
razor.

## Recipe outcomes

- `iterative-denoise-graph-replay` — **HELD**. Its transferable mechanism is
  fixed-address whole-step graph replay, not denoise-specific math. It led to
  one capture with persistent buffers and exact eager fallback.
- `prefill-bucket-graph-capture` — **HELD**. The T64 fixed envelope converted
  roughly 35–42 ms current singleton consumers into about 3.4 ms replay while
  preserving real-length semantics. It directly selected Candidate 1.
- `qk-norm-rope-fusion-under-graph` — **HELD**. Its warning that operator
  launch-count wins become marginal inside a graph prevented treating the
  already-reused fused qk-norm/RoPE body as a separate Candidate 2 without a
  fresh residual ceiling.
- `kv-write-fusion-combined-buffer` — **HELD**. The existing Graph B combined-KV
  decode mechanism was preserved and reused rather than rebuilt. For Graph A,
  the temporary K/V producer is separate, so the recipe’s adjacent `[k|v]`
  precondition does not hold; its consumer-inclusive rule led me to time the
  2.0–2.7 ms direct-to-slot store and reject deeper work below the 5% razor.

No new recipe was drafted: the run transfers and revalidates existing
graph-capture and consumer-inclusive KV lessons, rather than adding a new
mechanism.

## Environment, provenance, and cost

- Task base: `932c9f5ff1e829734a8b7904b3a93fbbc3c677fb`
- Worker commit: `a2ef683`
- GPU lease: physical GPU **1**, UUID
  `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`; inherited
  `CUDA_VISIBLE_DEVICES=1` was never overridden.
- Model: `$DATA/models/Qwen3-4B`
- Conda: `sglang`; Python 3.12.13; torch 2.11.0+cu130; CUDA 13.0;
  NVIDIA B200 sm_100.
- `TMPDIR=$HOME/ane-data/tmp`.
- Phase-0 vendor probe PASS: FlashInfer 0.6.12, DeepGEMM 0.1.4,
  Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15, FA4/CuTe importable.
- No package install/upgrade, stock-site-package edit, vendor edit, oracle
  edit, judge edit, model edit, scheduler rewrite, quantization change, or
  additional GPU was used.
- Wall time from task marker to final reporting was about 1 h 50 min, below the
  8 h budget. One discriminator and one candidate were used.
- One scratch harness import-path initialization issue was fixed before its
  first model load, with smoke run after the edit. An outer `tee` display sink
  lacked its directory on the first c16 arm, but the arm itself continued
  uninterrupted and produced its full warmup plus five retained JSONs; no
  benchmark sample was replaced. The first full c16 A/B set then consumed the
  one allowed whole-set retry solely because OFF reproducibility was 11.55%.

All runtime evidence, including literal benchmark JSONs, health, accuracy,
serve-path, gate/control, environment, and discriminator/product-validation
outputs, remains untracked under
`runs/qwen3-4b-b200-serve-two-graph-r2/` as required.

TASK-DONE qwen3-4b-b200-serve-two-graph-r2

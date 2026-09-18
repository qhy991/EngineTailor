---
slug: mlx-balanced-null-baseline
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: null_product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 1.0044933954475799
metric_direction: lower
sla_target:
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;weight-only-w8-scoped-by-m-metal=HELD
stop_reason: MEASUREMENT_COMPLETE
summary: "The six-block balanced true-null floor is established: independent B/A headlines 1.004493 and 0.998263 are each within +/-1% of 1.000 and differ by 0.006230, while the native gate holds 127/128, B4 64/64, split-prefill 2/2 and Paris and the control is convicted."
---

# RESULT — balanced MLX product A/B floor on the native default

## Verdict

`STOP / MEASUREMENT_COMPLETE`, with `gate: PASS`.

This is the expected archive-only Phase-0 floor record, not a rejected speed
candidate. Both independent true-null headlines satisfy the pre-registered
centering band and their separation satisfies the repeatability bound. No
source, test, recipe, oracle, gate, harness, default, package, or site-package
change was made. `win_bar_met` is therefore `false` as required for this
measurement-only task even though its measurement SLA passed.

## Contract and prerequisite

- Contract: `.task-contract.json` v2; `warnings: []`. There was no legacy
  ambiguity to resolve.
- Target: Qwen/Qwen3-0.6B revision
  `c1899de289a04d12100db370d81485cdf75e47ca`, Apple M1 Pro 14-core GPU,
  16 GiB unified memory, Metal 4, B=1 greedy no-think, prompt=512,
  output=128, max-context=2048.
- Lease: `.gpu-lease` is exactly `1`; every Python invocation exported
  `CUDA_VISIBLE_DEVICES=1`.
- The owner-reviewed landing is present at the task base
  `9f25f051b6790b52765689cac3aa08caa4ce10bb`.
- Producer `omoe/bench_mlx_product_ab.py` declares `BLOCKS=6`,
  `BLOCK_ORDERS=(ABBA, BAAB, ABBA, BAAB, ABBA, BAAB)`,
  `SAMPLES_PER_ARM=12`, `WARMUP_ORDER=ABBA`, and
  `WARMUP_PER_ARM=2`.
- Independent exact-record consumer `scripts/quiescent_metal_measure.py`
  requires the same six orders, 12 samples per arm, 24 raw formal samples,
  and two warmups per arm. Its exact validation passed for both retained JSON
  records.
- Focused producer/consumer tests:
  `python -m pytest -q tests/test_bench_mlx_product_ab.py
  tests/test_quiescent_metal_measure.py` → **44 passed**.

## Environment

Recorded before Metal measurement:

| item | value |
|---|---|
| Python | 3.11.2; `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/python` |
| MLX | 0.31.2 |
| mlx-lm | 0.31.3 |
| torch | 2.12.1 |
| platform | macOS 26.0, build 25A354, arm64 |
| Metal device | Apple M1 Pro, `applegpu_g13s`, 14 GPU cores, Metal 4 |
| device memory | 17,179,869,184 bytes |
| recommended working set | 12,713,115,648 bytes |
| model snapshot | `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca` |
| model manifest | 7 files; SHA256 `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840` |
| source task base | `9f25f051b6790b52765689cac3aa08caa4ce10bb` |
| `TMPDIR` | `/tmp/ane-qwen3-06b-m1pro-codex56-xhigh` |

No package was installed, removed, upgraded, or edited. The CUDA-only vendor
probe was not run because this is an MLX/Metal target.

## Five-step decision protocol

### 1. MEMORY

`recipes/INDEX.md`, both contract recipe files, and `EXPERIENCE.md` were
consulted before measurement.

- `compile-fusion-of-parity-mandated-seams` — **HELD**. The native default
  retains the order-preserving compiled RMSNorm/RoPE and fused gate/up seams.
  Its prior target evidence named a 26.0% dispatch term before the first
  compile pass and a measured 1.960 ms/token recovery from 677 removed
  primitives.
- `weight-only-w8-scoped-by-m-metal` — **HELD**. The native default retains
  M=1 scoped W8 projections and the tied lm_head table. Its prior target
  evidence named 1,265.5 MB/token of BF16 weight traffic, decode at 42.9% of
  the achievable bandwidth roofline, and the tied head as 145.86 MB/token
  (17.1% of the lane's then-remaining weight traffic).
- `EXPERIENCE.md` and `runs/mlx-w8-scoped-native/RESULT.md` recorded the old
  true-null headlines 1.026332 and 0.977405, a 0.048927 separation caused by
  the old position-unbalanced schedule. That is the exact instrument failure
  this owner-reviewed six-block task re-measures.

The recipes define the shipping default and were not used to rank a next
candidate.

### 2. EVIDENCE

The required `skills/omoe-profiling/SKILL.md` was read in full. Its instruction
is to choose the evidence altitude that answers the claimed question. This
task claims no kernel speedup and its contract permits zero candidates and only
the registered gate/default/null measurements, so an additional
`omoe.profile`, `nsys`, or `ncu` run would not answer the instrument-floor
question and would violate the frozen budget. The relevant measured bottleneck
shares are the inherited default evidence above; the new evidence is L2
same-process product A/B plus the full model gate.

The producer closes all relevant product provenance in each record:

- arm A native variant:
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`;
- arm B retained external packaging: `w8-lmhead`;
- distinct runners and models, one shared MLX runtime;
- identical public `mlx_lm.generate.generate_step` callable and generation
  stream objects;
- arm A runner source SHA256
  `c6639c237f6858a0a9ea725df644ec29905ad43ffaa7455e185de85a42fc6142`;
- arm B candidate source SHA256
  `e90a893c2419dc0bf3330ce74dc337c413411eb436ed0d24ce9ff4d05d6f37e8`;
- identical model revision, manifest, tokenizer, packages, device, and workload.

Thus this is a true computation/provenance null between the native shipping
implementation and its retained external packaging.

### 3. HYPOTHESIS

Falsifiable claim: if the six alternating blocks remove the old position
imbalance, then two independent invocations comparing the computation-identical
native and external packagings will each produce an all-arm B/A median in
`[0.990, 1.010]`, and the two headlines will differ by at most `0.020`.

### 4. TRY

No candidate was created. The frozen command was run exactly twice, with only
the output path changed. Each invocation used two warmups per arm followed by
three `ABBA` and three `BAAB` blocks, preserved all 12 raw samples per arm, and
performed no admission wait, sidecar, outlier removal, overwrite, or retry.

### 5. JUDGE

The hypothesis held. Decision: **STOP / MEASUREMENT_COMPLETE**. There is no
MERGED-PARTIAL candidate and no next-candidate ranking in this floor task.
Reopen this floor only if the accepted native default, external packaging,
MLX/mlx-lm runtime, hardware, or balanced protocol changes, or if a future
registered measurement shows the null has left its centering/repeatability
bounds.

No new variant was tried, so no new `VERDICT` docstring was required. Both
existing arm implementations remain named and retained with their existing
verdict documentation.

## Correctness authority

### Bare native-default positive gate

Command: `flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx`

| stage | result |
|---|---:|
| teacher-forced main | **127/128 = 99.219%, PASS** |
| sequential B4 | **64/64 = 100.000%, PASS** |
| split-prefill | **2/2 full=incremental and 2/2 oracle matches, PASS** |
| Paris | `"The capital of France is **Paris**."`, PASS |
| timed samples, ms/token | `[11.218436, 11.308633, 11.061490, 11.121520, 11.199976]` |
| timed median | **11.199976 ms/token** |
| throughput | 89.286 token/s |
| peak MLX memory | 2,457,325,436 bytes |

Final authority line: `GATE PASS top1=127/128
median_ms_per_token=11.199976`.

### Negative control

Registered command under the same lock:
`python -m omoe.gate_mlx --negative-control --model Qwen/Qwen3-0.6B
--revision c1899de289a04d12100db370d81485cdf75e47ca
--prompt-tokens 512 --steps 128 --max-context 2048`.

- deliberately rolled teacher-forced logits: **0/128, convicted**;
- deliberately rolled sequential B4 logits: **0/64, convicted**;
- final line: `CONTROL PASS: deliberately rolled candidate logits were
  convicted by both teacher-forced stages`.

## Synchronized native-default baseline

Command under the Metal lock:
`python -m omoe.bench_mlx --model Qwen/Qwen3-0.6B
--revision c1899de289a04d12100db370d81485cdf75e47ca
--prompt-tokens 512 --steps 128 --max-context 2048 --warmup 2 --repeats 5`.

| sample | post-first ms/token |
|---:|---:|
| 1 | 11.121203409284206 |
| 2 | 12.685473756241342 |
| 3 | 11.671200787417561 |
| 4 | 11.251891401732033 |
| 5 | 11.199171921168638 |
| median | **11.251891401732033** |

- Decode throughput: **88.87394699224234 token/s**.
- Timed post-first tokens per sample: 127.
- Peak MLX memory: **2,457,325,268 bytes (2.289 GiB)**.
- The frozen `omoe.bench_mlx` record does not emit TTFT or request-e2e fields;
  no unauthorized rerun or harness edit was made. The same product path's
  native arm A in the required true-null records supplies the contextual
  product medians: run 1 TTFT **390.508292 ms**, request e2e
  **1461.625813 ms**; run 2 TTFT **544.730167 ms**, request e2e
  **1652.748333 ms**. These cross-session absolutes are context only and are
  not candidate denominators.

## Balanced true-null results

Population CV (`statistics.pstdev / mean`) is reported to match the repository
validator's convention. No sample was removed.

### Run 1

Artifact: `evidence/null-product-ab-run1.json`

- Created: `2026-07-28T08:18:22.775776+00:00`.
- SHA256:
  `c3ecad7d52fb9b98b630b83be49f5f944ae5f0ce58a827d24eeb8bba50abbaab`.
- Exact-record validator: **PASS**.
- Block ratios B/A, in formal order:
  `[0.9656364116694336, 1.0777662766088467, 0.9943885897027280,
  1.0093171351868980, 1.0060256373213818, 1.1063890984657012]`.
- Block-ratio median: **1.007671386254140**.
- Block-ratio population CV: **0.047821041651722 = 4.782104%**.
- All-arm A median: **8.508805775653762 ms/token**.
- All-arm B median: **8.547039204790426 ms/token**.
- Headline B/A: **1.004493395447580**.
- B−A: **+0.038233429136664 ms/token**.
- Arm A product medians: TTFT **390.508292010054 ms**, request e2e
  **1461.625812517013 ms**.
- Arm B product medians: TTFT **513.836500002071 ms**, request e2e
  **1640.396229515318 ms**.

Host snapshot associated with run 1 (pre-measurement, UTC
`2026-07-28T08:10:12Z`):

```text
16:10 up 4 days, 7:32, 1 user, load averages: 19.39 23.65 22.72
vm_stat page_size=16384
free=4580 active=205709 inactive=197331 speculative=7725 throttled=0
wired=186620 purgeable=19 file_backed=146882 anonymous=263883
compressor_pages=3447266 compressor_occupied=407057
pageins=144438942 pageouts=2079999 swapins=24730885 swapouts=29048356
```

Artifact provenance also records macOS 26.0 arm64, Apple M1 Pro
`applegpu_g13s`, MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, and model manifest
`042737e1...d840`.

### Run 2

Artifact: `evidence/null-product-ab-run2.json`

- Created: `2026-07-28T08:19:39.943220+00:00`.
- SHA256:
  `bc7eaedb2dccc1ae2e2042d19a795ff9f341182744edd025ed73cd19848958d8`.
- Exact-record validator: **PASS**.
- Block ratios B/A, in formal order:
  `[0.9972472338185110, 0.9459583462477812, 0.9097340857919757,
  1.0629249749237974, 1.0938285487635853, 1.0858570244465768]`.
- Block-ratio median: **1.030086104371154**.
- Block-ratio population CV: **0.069240723491892 = 6.924072%**.
- All-arm A median: **8.589582350224212 ms/token**.
- All-arm B median: **8.574664043436766 ms/token**.
- Headline B/A: **0.998263209294797**.
- B−A: **−0.014918306787447 ms/token**.
- Arm A product medians: TTFT **544.730167021044 ms**, request e2e
  **1652.748333493946 ms**.
- Arm B product medians: TTFT **735.719521006104 ms**, request e2e
  **1858.140770986211 ms**.

Host snapshot associated with run 2 (post-measurement, UTC
`2026-07-28T08:21:08Z`):

```text
16:21 up 4 days, 7:43, 1 user, load averages: 20.11 23.84 23.21
vm_stat page_size=16384
free=3811 active=279412 inactive=273161 speculative=5346 throttled=0
wired=189454 purgeable=748 file_backed=183818 anonymous=374101
compressor_pages=3306367 compressor_occupied=257774
pageins=146621938 pageouts=2088358 swapins=25219899 swapouts=29635328
```

Artifact provenance records the same host/device, package, snapshot, public
generation, runner-source, and candidate-source identities as run 1.

### Pre-registered SLA

| condition | measured | result |
|---|---:|---|
| run 1 headline in `[0.990, 1.010]` | 1.004493395448 | **PASS** |
| run 2 headline in `[0.990, 1.010]` | 0.998263209295 | **PASS** |
| absolute headline separation ≤ 0.020 | 0.006230186153 | **PASS** |

The large per-block CVs are reported rather than hidden. They are not a
pre-registered rejection criterion for this repaired six-block contract; the
registered all-arm headlines and cross-invocation separation pass despite the
host load.

## Smoke, source guard, and delivery boundary

- Pre-measurement `python -m omoe.smoke`: **SMOKE PASS**.
- Post-measurement `python -m omoe.smoke`: **SMOKE PASS**.
- One initial post-smoke process was externally interrupted after five seconds,
  left no running process or result, and is not used as evidence; the completed
  post-smoke above is the authoritative post check.
- Task base:
  `9f25f051b6790b52765689cac3aa08caa4ce10bb`.
- Worker commit: `c124b3e` (`chore(task): complete balanced null
  measurement`), an intentionally empty commit required by the handoff checker.
- `git diff --name-status <task-base>..<worker-commit> --`: empty.
- Tracked and staged working-tree diffs: empty.
- `RESULT.md` and `evidence/` are ignored runtime artifacts and remain
  uncommitted. No `runs/**` artifact was created.

TASK-DONE mlx-balanced-null-baseline

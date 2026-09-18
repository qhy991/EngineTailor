---
slug: llama31-b200-serve-final-scoreboard
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "TG performance red: 4.910837/5.067751 ms per token versus limits 4.445773/4.551309"
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1526.5859414904126
metric_after: 1526.5859414904126
metric_direction: higher
sla_target: 4154.643353697107
metric_level: L3
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: "Fresh omoe is 36.38% of fresh SGLang; PARK-GAP-UNQUALIFIED, with a noise-valid but performance-red TG guard."
---

# RESULT — final Llama c16 serving scoreboard

Task `llama31-b200-serve-final-scoreboard` (LS3, cell 10), 2026-07-23.

**Disposition: `PARK-GAP-UNQUALIFIED`.** The valid same-session board is
**omoe 1526.586 tok/s versus SGLang 4196.609 tok/s**. Omoe reaches 36.38% of
the anchor and is 2670.024 tok/s (63.62%) short. The registered parity SLA was
4154.643 tok/s, so it was not met.

This is a measurement-only `STOP`: product defaults are unchanged, zero
optimization candidates were authorized or attempted, and there is no variant
or merge. The gap is real, but this Phase-6 scoreboard does not identify an
executable seam. LS2 retained no valid current post-LS1 attribution. This is
**not** a saturation, roofline, or measured-ceiling claim.

## 1. Contract, memory, and hypothesis

`.task-contract.json` was read first. It is a complete v1 contract with
`warnings: []`; no target, command, metric direction, repeat count, budget, or
gate field required legacy inference. The local `TASK.md` SHA256 matches the
contract (`95dc509ab72c6b9ba7b088536e8c828473fccf392ef1fdc8212889817d310839`).
The contract's archival `source` path is absent in this worktree, but the
compiled local contract and matching task hash remove any execution ambiguity.

The contract overrode the generic optimization loop for this task:

- exact BF16 Llama-3.1-8B-Instruct target on one exclusive B200;
- exact VibeSys c16, 20-second, 128-token, temperature-0 client;
- one discarded warmup and five retained runs per server;
- higher aggregate output throughput is better;
- fixed Llama gate plus calibrated negative control;
- exactly **zero** optimization candidates;
- no `profile`, `profile_ops`, nsys, NCU, FP8, kernel/backend/scheduler change,
  serialized ledger, alternate lever, or product edit.

Following `.agents/skills/omoe-profiling/SKILL.md`, I stayed at the authorized
L3 wall-comparison altitude. The task explicitly forbade the profiling tools
that would be needed to make a headroom or ceiling claim.

The only falsifiable hypothesis was:

> Fresh current-tip omoe throughput is at least 0.99 times fresh same-session
> SGLang throughput, with all correctness, accuracy, exclusivity, and TG
> guards green.

It was falsified: `1526.585941 / 4196.609448 = 0.3637665`.

### Recipes consulted

| recipe id | prior rule | result on this task |
|---|---|---|
| `prefill-bucket-graph-capture` | WIN only with repeated buckets and an exposed wall-vs-busy gap | Not reopened: LS3 forbids profiling/candidates and does not establish the second precondition. |
| `gemm-swiglu-epilogue-fusion` | WIN at eligible large-M prefill shapes | Existing merged path was measured as-is; no implementation work was authorized. |
| `sdpa-layout-dispatch` | Reuse the accepted layout/backend path | Held: current tip was measured without rebuilding attention. |
| `attention-decode-kernel-swap` | ANTI unless attention is critical and graph-compatible | Default-skip held; no backend A/B was legal. |
| `attn-backend-gputime-under-graph` | Do not infer a win from eager wall time | Held; no profiled/eager result is used as the primary metric. |
| `residual-add-norm-fusion` | CONDITIONAL and often sub-linear under graph | Default-skip held; no post-LS1 share was measured. |
| `kv-write-fusion-combined-buffer` | Needs sufficient measured KV-write share | LS0's sub-bar evidence remains historical; not requalified. |
| `rmsnorm-fused-kernel-substitution` | Reuse FlashInfer on the accepted path | Already present (`norm_backend=flashinfer`); no substitution attempted. |
| `projection-weight-fusion` | Consumer/layout dependent | Existing tip was measured; no layout decision was reopened. |

No new generalizable mechanism was tested, so no recipe draft is appropriate.

## 2. Environment and provenance

The task ran on logical GPU 0, physical UUID
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, NVIDIA B200 sm_100, 183359 MiB,
driver 610.43.02. `CUDA_VISIBLE_DEVICES=0`; every required preflight and
post-shutdown snapshot was empty on that physical UUID.

| item | value |
|---|---|
| source commit | `5ec62635fbbc4da331c300361ad41d6d0ba9f17e` |
| branch | `task/llama31-b200-serve-final-scoreboard` |
| task start | `2026-07-23T20:51:30Z` |
| T+90 command cutoff | `2026-07-23T22:21:30Z` |
| Python / Torch / CUDA | 3.12.13 / 2.11.0+cu130 / 13.0 |
| conda environment | `sglang` |
| FlashInfer / DeepGEMM / Triton | 0.6.12 / 0.1.4 / 3.6.0 |
| sgl-kernel / SGLang / FA4 | 0.4.4 / 0.5.15 / present |
| weights | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| VibeSys commit | `ff2ec7437c8876b4be0453b9a87a4d4792502f56` |
| benchmark SHA256 | `4a620ebc3d2af1458015954447fb8cff5c082b2a39613f11f5842aedba5e0fb7` |
| checker SHA256 | `b36b0c12805175dfa096730bf7bb19a69b262b41ed1390eb8c5672a757bf7793` |

The package/path manifest is
`runs/llama31-b200-serve-final-scoreboard/structural/vendor-env.md`. I followed
[`docs/library-source-fusion.md`](docs/library-source-fusion.md) and
[`scripts/probe_vendor_env.py`](scripts/probe_vendor_env.py): all required
imports were present; there was no install, upgrade, vendor deepening,
editable-pin change, or stock `site-packages` edit.

## 3. Structural and correctness floor

| check | result |
|---|---|
| `python -m omoe.smoke` | **SMOKE PASS** initially, after the task-local collection helper, and after final report assembly |
| `python -m omoe.gate_llama 128` | **GATE PASS**: B=1 127/128 = 99.2%; B=4 64/64 = 100%; prefix reuse PASS; Paris PASS |
| gate timing diagnostic | eager decode 4.81 ms/token, median of 5 (4.81–4.82) |
| `python -m omoe.gate_llama --negative-control` | **CONTROL PASS**: broken B=1 rejected at 114/128 = 89.1%; broken B=4 rejected at 59/64 = 92.2% |
| oracle / judges / harness | unchanged |
| product/default code | unchanged |

No server timing began until the positive gate and negative control were green.

## 4. Server validity, accuracy, and exclusivity

The exact server commands were:

```bash
python -m omoe.serve_openai --arch llama --host 127.0.0.1 \
  --port 18133 --capacity 16 --max-len 2048

python -m sglang.launch_server --model-path "$ANE_MODEL_DIR" \
  --host 127.0.0.1 --port 18133 --dtype bfloat16 \
  --mem-fraction-static 0.8 --trust-remote-code --disable-radix-cache
```

Omoe initial and final `/health` both asserted `status=ok`, `arch=llama`,
`mode=cbatch`, capacity 16, batched prefill ON, pad-bucket ON
(`pad_max_ratio=2.0`), and Llama G=1 optimized prefill ON. Final counters were
796 admission groups / 327 batched and 1398 rows / 929 batched.

SGLang 0.5.15 passed `/health_generate`; `/health`, `/model_info`, and
`/server_info` were retained. It ran BF16, `mem_fraction_static=0.8`, radix
cache disabled, and the default `trtllm_mha` attention backend. Its shutdown
log records request drain, zero remaining requests, and `Gracefully exiting`;
SGLang's process-tree cleanup then ended the launcher with status 137. No
orphan, open port, or GPU process remained.

The fixed accuracy command passed on both servers:

| server | sentinel | known-answer | determinism | transport errors | result |
|---|---:|---:|---:|---:|---|
| omoe | 6/6 | 8/8 | 4/4 | 0 | PASS |
| SGLang | 6/6 | 8/8 | 4/4 | 0 | PASS |

Physical-UUID process evidence:

| stage | only leased-GPU compute PID | ownership | before / after |
|---|---|---|---|
| omoe arm | `2983628` (`python`) | server PID | idle / idle |
| SGLang arm | `2992021` (`sglang::scheduler`) | descendant of launcher `2991465` | idle / idle |
| TG guard | `3006385` (`python`) | declared benchmark PID | idle / idle |

No foreign compute process appeared on the leased UUID. Other physical GPUs
were not used as evidence.

## 5. Exact VibeSys board

The literal client command, unchanged for the discarded warmup and every
retained run, was:

```bash
$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python \
  $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py \
  --url http://127.0.0.1:18133 --concurrency 16 --duration 20 \
  --max-tokens 128 --temperature 0 \
  --output-json /tmp/llama31-ls3-scoreboard.json
```

Each fixed-path JSON was copied immediately to a unique artifact. Every JSON
was schema-checked for the exact config, positive finite metrics, completed
equals requested, and zero failed requests. Medians below are computed
independently for every column across the five retained samples.

### Discarded exact-protocol warmups

| server | output tok/s | complete | failed | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | e2e p99 ms | accuracy / transport | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| omoe | 967.791 | 160 | 0 | 7.561 | 443.981 / 2098.972 | 10.922 / 22.846 | 3370.884 | PASS / 0 | exclusive |
| SGLang | 4108.616 | 643 | 0 | 32.099 | 40.129 / 352.564 | 3.504 / 3.628 | 807.597 | PASS / 0 | exclusive |

Neither warmup enters a median.

### Omoe retained samples

| run | output tok/s | complete | failed | req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p99 | accuracy / transport | GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1474.734 | 240 | 0 | 11.521 | 94.009 | 738.544 | 9.403 | 14.295 | 1883.332 | PASS / 0 | exclusive |
| 2 | 1493.041 | 240 | 0 | 11.664 | 99.557 | 467.657 | 9.503 | 12.708 | 1675.511 | PASS / 0 | exclusive |
| 3 | 1529.645 | 240 | 0 | 11.950 | 99.457 | 350.275 | 9.643 | 10.522 | 1564.719 | PASS / 0 | exclusive |
| 4 | 1526.586 | 240 | 0 | 11.926 | 101.664 | 457.306 | 9.545 | 12.557 | 1673.930 | PASS / 0 | exclusive |
| 5 | 1573.833 | 256 | 0 | 12.296 | 98.468 | 464.558 | 9.295 | 10.263 | 1628.115 | PASS / 0 | exclusive |
| **median** | **1526.586** | **240** | **0** | **11.926** | **99.457** | **464.558** | **9.503** | **12.557** | **1673.930** | **PASS / 0** | **exclusive** |

### SGLang retained samples

| run | output tok/s | complete | failed | req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p99 | accuracy / transport | GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 4212.040 | 672 | 0 | 32.907 | 40.328 | 57.674 | 3.463 | 3.589 | 495.403 | PASS / 0 | exclusive |
| 2 | 4202.100 | 672 | 0 | 32.829 | 41.108 | 363.132 | 3.480 | 3.586 | 499.737 | PASS / 0 | exclusive |
| 3 | 4196.609 | 656 | 0 | 32.786 | 41.078 | 55.466 | 3.480 | 3.597 | 498.005 | PASS / 0 | exclusive |
| 4 | 4143.170 | 656 | 0 | 32.369 | 37.380 | 358.799 | 3.492 | 3.623 | 498.758 | PASS / 0 | exclusive |
| 5 | 4191.201 | 656 | 0 | 32.744 | 41.430 | 57.386 | 3.482 | 3.589 | 503.957 | PASS / 0 | exclusive |
| **median** | **4196.609** | **656** | **0** | **32.786** | **41.078** | **57.674** | **3.480** | **3.589** | **498.758** | **PASS / 0** | **exclusive** |

### Scoreboard synthesis

| comparison | value |
|---|---:|
| fresh omoe / fresh SGLang | **0.3637665 (36.38%)** |
| gap | **2670.024 tok/s** |
| omoe shortfall vs SGLang | **63.62%** |
| parity SLA (`0.99 × SGLang`) | **4154.643 tok/s** |
| omoe vs LS1 accepted 1504.106 | **+22.480 tok/s (+1.49%)** |
| SGLang vs LS0 4140.463 | **+56.146 tok/s (+1.36%)** |

Large anchor drift would have been reported without rerunning. Both historical
anchors instead reproduced within about 1.5%, so the fresh 2.75x throughput
ratio is not explained by stale-anchor drift.

## 6. TG regression guard

After both scoreboard arms were safely on disk and shut down, I ran the exact
declared command once:

```bash
python -m omoe.bench_llama --pp= --tg 4096,8192 --decode 128 \
  --path fast --repeats 5 --noise-pct 1 --noise-ms 0.3 \
  --require-noise --json-out /tmp/llama31-ls3-tg.json
```

| context | five samples (ms/token) | median | observed / allowed span | noise | accepted-tip ×1.01 limit | performance |
|---:|---|---:|---:|---|---:|---|
| 4096 | 4.938621, 4.925382, 4.902854, 4.907084, 4.910837 | **4.910837** | 0.035767 / 0.300000 | PASS | 4.445773 | **RED (+11.57% vs accepted tip)** |
| 8192 | 5.067751, 5.104023, 5.069645, 5.054639, 5.049274 | **5.067751** | 0.054748 / 0.300000 | PASS | 4.551309 | **RED (+12.46% vs accepted tip)** |

`all_noise_ok=true` and the command exited zero, so no TG-only retry was
permitted or needed. The noise-valid medians nevertheless exceed the campaign's
accepted-tip ×1.01 limits. This performance-red TG guard independently forbids
`PARITY`; it does not erase the valid c16 board and is recorded as a
regression. No B=1 optimization work was reopened.

## 7. Disposition and reopen condition

`PARITY` requires omoe at least 0.99 times SGLang plus green correctness,
accuracy, exclusivity, and TG guards. Throughput is only 0.3638 times SGLang
and TG performance is red, so the exact disposition is:

**`PARK-GAP-UNQUALIFIED`.**

The serving gap is real, but Phase-6 board evidence is not attribution.
Interrupted LS2 output and pre-LS1 role shares are invalid dispatch contracts.
There is no `NEXT`, `WIN`, or `ENABLE` outcome. A future owner may reopen only
with a newly authorized measured-attribution budget that qualifies a current
post-LS1 executable seam; the present run must not be cited as saturation or
roofline evidence.

## 8. Cost, changes, and artifacts

| budget item | used | contract |
|---|---:|---:|
| wall through machine synthesis | **1h12m34s** (`20:51:30Z`–`22:04:04Z`) | <=2h |
| valid server arms | **2** | exactly one omoe + one SGLang |
| complete invalid-arm retries | **0** | <=1 |
| retained client samples | **10** | 5 per arm |
| discarded warmups | **2** | 1 per arm |
| TG attempts / noise retries | **1 / 0** | <=1 retry |
| optimization candidates | **0** | exactly 0 |
| profile / nsys / NCU captures | **0 / 0 / 0** | forbidden |
| product, oracle, gate, benchmark, vendor edits | **0** | forbidden |
| positive gates / negative controls | **1 / 1** | both PASS |

Primary artifacts:

- `structural/`: GPU/package manifests, smoke logs, gate and control;
- `omoe/`: launch manifest, initial/final health, accuracy, discarded warmup,
  five raw JSONs/logs, live process monitor, and shutdown/idle evidence;
- `sglang/`: version, readiness/model/server info, accuracy, discarded warmup,
  five raw JSONs/logs, process tree/monitor, and shutdown/idle evidence;
- `tg/`: exact raw TG JSON/log and process evidence;
- `scoreboard/summary.json`: independent component medians and comparison;
- `scoreboard/row.md`: copy-ready campaign row.

The task-local collection helper is retained only as measurement provenance.
No product variant exists because the contract authorized none.

**Judge: STOP / PARK-GAP-UNQUALIFIED.** Defaults unchanged.

TASK-DONE llama31-b200-serve-final-scoreboard

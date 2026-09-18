---
slug: llama31-b200-serve-cbatch-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
guardrail_status: "B=1 TG unresolved: 4.855/4.953 ms vs accepted tip 4.402/4.506 (>x1.01)"
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1464.0387535416348
metric_after: 1464.0387535416348
metric_direction: higher
sla_target: 4099.0580613304555
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Measurement-only STOP; the G=1 admission fallback owns 13.91% of the engine ledger, so the one NEXT is to reuse the existing optimized forward_prefill path there; the B=1 TG guard remains unresolved.
---

# RESULT — attribute the Llama-3.1-8B c16 serving gap on B200

Task `llama31-b200-serve-cbatch-attribution` (LS0, cell 10), 2026-07-23.
**Verdict: STOP — the measurement cycle is complete and product code is
unchanged.** This is not a rejection of the measured consumer. The fixed
candidate budget was zero, so no optimization variant was created and there is
no default-path change to merge.

The fresh sequential same-GPU comparison is **omoe 1464.039 tok/s versus SGLang
4140.463 tok/s**. Omoe reaches only 35.36% of the anchor, a 2676.424 tok/s
(64.64%) shortfall. Capacity padding is saturated (98.88% of decode steps at
B=16). The largest actionable measured product bucket is the G=1 admission
fallback: 2846.461 ms, or 13.91% of the serialized engine ledger. It currently
uses the sacred eager oracle even though the accepted optimized
`forward_prefill` path already exists.

## 1. Contract and memory

`.task-contract.json` was read first and is a complete v1 contract with
`warnings: []`; no legacy benchmark field required inference. It fixed:

- model `meta-llama/Llama-3.1-8B-Instruct`, bf16, one B200;
- exact VibeSys c16/20-second/128-token/temperature-0 command;
- one discarded warmup then median of five, higher-is-better;
- acceptance `python -m omoe.gate_llama 128`;
- at most two steady-state timelines and **zero optimization candidates**.

Two repository paths named by the task were absent:
`campaigns/llama31-8b-b200-serve-cbatch/OBJECTIVE.md` and the contract's
`source` task path. I read the available
`campaigns/templates/OBJECTIVE.llama31-8b-b200-serve-cbatch.md` only as
background. It is stale (`cell 9`, `48h`) relative to the machine contract
(`cell 10`, `<=3h`), so the contract governed. This did not create a benchmark,
gate, repeat, metric, or budget ambiguity.

The relevant prior EXPERIENCE/results established these default skips:
length-priority scheduling and per-admit multi-GB allocations regressed;
indexed KV scatter moved Qwen c16 only +0.5%; capacity-bucket graphs previously
saw 98.8% B=16 occupancy. Llama repeats the last precondition almost exactly.

Recipes consulted:

| recipe | prior verdict | held on this target |
|---|---|---|
| `prefill-bucket-graph-capture` | WIN with repeated buckets **and** exposed wall-vs-GPU gap | Repeated prompt buckets exist. Focused CUDA-event elapsed tracks wall within 0.05 ms, which rules out host-only setup but does not isolate in-stream kernel gaps. Graph capture alone is not nominated; the follow-up may reuse the existing fixed-bucket graph only after measuring that remaining precondition. |
| `residual-add-norm-fusion` | CONDITIONAL under a CUDA graph | RMSNorm is 0.169 ms/step and has only a 1.49% ideal headline ceiling. Default-skip holds. |
| `attention-decode-kernel-swap` | ANTI until batch/context makes attention critical | B=16 flips criticality to 0.836 ms/step (15.68% of GPU busy), but the recipe's graph-capturability risk remains and no backend A/B was authorized. The exactly-one nomination goes to the larger existing-path G1 reuse bucket. |
| `kv-write-fusion-combined-buffer` | WIN when separate K/V writes own enough wall | Decode KV writes are 0.362 ms/step (3.23% ideal headline ceiling); admission mirror is about 1.1% at a per-row upper extrapolation. Precondition is false. |
| `attn-backend-gputime-under-graph` | ANTI to eager-wall claims; compare GPU time under the real graph | Held. The report uses node GPU time, not eager launch-count claims. |
| `rmsnorm-fused-kernel-substitution` | reuse FlashInfer on engine path | Already landed (`norm_backend=flashinfer`); residual share is too small. |
| `projection-weight-fusion` | CONDITIONAL at decode-M | QKV and gate/up are already fused GEMMs; no reinvention in this measurement task. |

QK-norm/RoPE fusion is not applicable because Llama has no Q/K norm.

## 2. Environment and manifests

All server runs were sequential on physical GPU 1,
`sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`, with
`CUDA_VISIBLE_DEVICES=1`. The leased GPU was idle before work. The saved
process snapshots show only the expected omoe or SGLang process on that UUID;
a later foreign process was on a different GPU UUID.

Common environment:

```bash
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sglang
export CUDA_VISIBLE_DEVICES=1
```

| item | manifest |
|---|---|
| GPU/runtime | NVIDIA B200, sm_100, CUDA 13.0 |
| Python/Torch | Python 3.12.13, torch 2.11.0+cu130 |
| omoe | `python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18133 --capacity 16 --max-len 2048` |
| omoe health | `mode=cbatch`, capacity 16, batched prefill on, pad bucket on, max ratio 2.0 |
| SGLang | 0.5.15; `python -m sglang.launch_server --model-path "$ANE_MODEL_DIR" --host 127.0.0.1 --port 18133 --dtype bfloat16 --mem-fraction-static 0.8 --trust-remote-code --disable-radix-cache` |
| SGLang backend | startup log selected its default `trtllm_mha`; radix cache disabled |
| client | `$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py --url http://127.0.0.1:18133 --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 --output-json /tmp/llama31-cbatch-attribution.json` |

The pinned vendor probe passed. Torch, FlashInfer 0.6.12, DeepGEMM 0.1.4,
Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15, and `flash_attn.cute` are present;
the exact paths are in
`runs/llama31-b200-serve-cbatch-attribution/vendor-env.md`. I followed
[`docs/library-source-fusion.md`](docs/library-source-fusion.md) and
[`scripts/probe_vendor_env.py`](scripts/probe_vendor_env.py): no install,
upgrade, vendor deepening, or stock-site-package edit occurred.

## 3. Correctness and guardrails

| check | result |
|---|---|
| `python -m omoe.smoke` | PASS before measurement and after every task-local helper edit |
| repository guard | PASS: judges and oracle untouched by this branch |
| fixed Llama gate | **GATE PASS**: B=1 teacher-forced 127/128 = 99.2%; B=4 64/64 = 100%; prefix reuse PASS; Paris PASS; eager decode 4.71 ms/tok median-of-5 |
| negative control | **CONTROL PASS**: broken B=1 rejected at 114/128 = 89.1%; broken B=4 rejected at 59/64 = 92.2% |
| Llama cbatch scratch check | direct task command exposed a pre-existing script-path packaging issue (`ModuleNotFoundError: omoe`); exact retry with `PYTHONPATH=$PWD` PASS, prefill 4/4 and decode 4/4 |
| omoe VibeSys accuracy | PASS: sentinel 6/6, known answers 7/8, determinism 4/4, transport errors 0 |
| SGLang VibeSys accuracy | PASS: sentinel 6/6, known answers 8/8, determinism 4/4, transport errors 0 |

The exact B=1 guard command was attempted twice. Both executions were marked
invalid by `--require-noise` because the out-of-scope PP samples exceeded the
1% span. The task-relevant TG samples were tight on both attempts:

| attempt | PP@4k median / span | PP@8k median / span | TG@4k median / span | TG@8k median / span | command verdict |
|---|---:|---:|---:|---:|---|
| 1 | 48.330 / 4.877 ms | 100.729 / 6.076 ms | 4.8556 / 0.0252 ms | 4.9944 / 0.1664 ms | invalid: PP noise |
| 2 | 47.927 / 2.246 ms | 101.820 / 8.644 ms | 4.8554 / 0.0799 ms | 4.9535 / 0.0904 ms | invalid: PP noise |

TG medians agree across attempts within 0.004% at 4k and 0.82% at 8k, and each
TG row individually passes its span bound. That repeatability does **not**
satisfy the contract's accepted-tip guard. The archived tip is
4.401755/4.506246 ms/token
(`runs/llama31-b200-postgraph-profile/RESULT.md`), so x1.01 permits at most
4.445773/4.551309.
Attempt 2 is **+10.31%/+9.92%** and therefore red. No clean all-metric or
accepted-tip guard PASS is claimed.

Product code is byte-for-byte unchanged from the task base, so this run did not
introduce a source regression; nevertheless, the B=1 performance guard is
unresolved and is recorded in the dedicated front-matter `guardrail_status`
rather than hidden behind that fact. An external shared-box condition may be
responsible, but the measurements do not prove a cause. Raw logs/JSON preserve
the failure.

## 4. Fixed sequential A/B

Each system used one discarded warmup followed by five exact client repeats.
Warmups were omoe 867.495 tok/s (144 complete, 0 failed) and SGLang 4047.458
tok/s (641 complete, 0 failed); neither enters the median.

All measured repeats:

| system | run | output tok/s | complete | failed | req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| omoe | 1 | 1306.396 | 208 | 0 | 10.206 | 175.678 | 619.200 | 9.907 | 13.784 | 1851.462 |
| omoe | 2 | 1441.979 | 240 | 0 | 11.265 | 147.297 | 452.103 | 9.819 | 12.239 | 1645.955 |
| omoe | 3 | 1520.841 | 240 | 0 | 11.882 | 162.814 | 447.104 | 9.077 | 11.010 | 1557.584 |
| omoe | 4 | 1464.039 | 240 | 0 | 11.438 | 180.113 | 527.968 | 9.383 | 11.687 | 1613.988 |
| omoe | 5 | 1479.579 | 240 | 0 | 11.559 | 154.346 | 601.001 | 9.384 | 12.932 | 1715.908 |
| **omoe median** | | **1464.039** | **240** | **0** | **11.438** | **162.814** | **527.968** | **9.384** | **12.239** | **1645.955** |
| SGLang | 1 | 4166.301 | 656 | 0 | 32.549 | 42.211 | 54.183 | 3.496 | 3.600 | 497.378 |
| SGLang | 2 | 4102.155 | 652 | 0 | 32.048 | 39.431 | 339.145 | 3.544 | 3.669 | 524.231 |
| SGLang | 3 | 4156.173 | 656 | 0 | 32.470 | 42.634 | 55.175 | 3.496 | 3.601 | 500.624 |
| SGLang | 4 | 4088.551 | 641 | 0 | 31.942 | 42.800 | 328.551 | 3.501 | 3.628 | 777.455 |
| SGLang | 5 | 4140.463 | 656 | 0 | 32.347 | 44.297 | 52.035 | 3.493 | 3.606 | 497.093 |
| **SGLang median** | | **4140.463** | **656** | **0** | **32.347** | **42.634** | **55.175** | **3.496** | **3.606** | **500.624** |

Median comparison:

| anchor metric | omoe | SGLang | omoe / anchor |
|---|---:|---:|---:|
| aggregate output tok/s | 1464.039 | 4140.463 | 35.36% |
| completed / failed | 240 / 0 | 656 / 0 | — |
| request throughput | 11.438 req/s | 32.347 req/s | 35.36% |
| TTFT p50 / p99 | 162.814 / 527.968 ms | 42.634 / 55.175 ms | 3.82x / 9.57x |
| TPOT p50 / p99 | 9.384 / 12.239 ms | 3.496 / 3.606 ms | 2.68x / 3.39x |
| e2e p99 | 1645.955 ms | 500.624 ms | 3.29x |

The absolute gap is 2676.424 tok/s and the omoe shortfall is 64.64%. The
contract's 0.99 parity SLA is 4099.058 tok/s, leaving 2635.019 tok/s to parity.

## 5. Attribution table 1 — occupancy

Following
[`.agents/skills/omoe-profiling/SKILL.md`](.agents/skills/omoe-profiling/SKILL.md)
and
[`.agents/skills/nsys-omoe/SKILL.md`](.agents/skills/nsys-omoe/SKILL.md), I
classified the live wall first, then used nsys graph/node views and a focused
same-shape scratch probe. The Qwen-specific `omoe.profile`/`profile_ops` modules
were not used as Llama evidence.

The no-nsys live counter run completed 224/224 requests with zero failures.
Its throughput (1356.472 tok/s) is not used as the headline; the extra
instrumentation is used only for classification.

| measure | value | conservative zero-cost headline ceiling |
|---|---:|---:|
| active histogram over 1788 decode steps | B1:8, B2:1, B3:1, B13:1, B14:1, B15:8, **B16:1768** | — |
| active mean | 15.9105 / 16 | — |
| fraction at B=16 | **98.881%** | — |
| inactive-row fraction | 0.559% | — |
| perfect capacity fill | 16 / 15.9105 | **+0.562% throughput** |

**Conclusion:** capacity buckets cannot clear the 5% bar; the prior 98.8%
Qwen precondition transfers.

## 6. Attribution table 2 — decode timeline

The graph-granularity trace contains 128 contiguous replay ranges (126 at B=16;
the last two drain to B=11/B=1). The node trace contains 16/16 B=16 steps at
contexts 33–80 (mean active position 49.8). Both were warmed for 32 consecutive
full-batch steps before capture.

| measure | graph trace (normal graph granularity) | node trace (role attribution) |
|---|---:|---:|
| steps | 128 | 16 |
| replay wall p50 / p99 | 9.130 / 15.064 ms | 11.172 / 14.636 ms |
| GPU union p50 / p99 | 5.401 / 5.409 ms | 5.294 / 5.300 ms |
| summed GPU activity mean | 5.401 ms | 5.342 ms |
| external idle/host gap p50 / p99 | **3.734 / 9.661 ms** | 5.877 / 9.342 ms |
| streams observed | 1 | 2 (graph-node tracing) |
| graph launches | 1 / step | 1 / step |
| compute nodes | graph opaque | **783 / step** |
| memcpy activities | about 1 D2H + 2 H2D + 3 D2D / step | exactly 1 D2H + 2 H2D + 3 D2D / step |
| memcpy GPU time | 0.0098 ms/step mean | 0.0110 ms/step mean |

The step-contained CUDA API correlation is crucial. In the normal graph trace,
H2D API residence is only 0.024 ms/step and D2D API residence 0.048 ms/step,
whereas D2H API residence is 4.805 ms/step. The D2H call waits for the required
5.401 ms graph result before the CPU scheduler can inspect tokens; its duration
therefore overlaps GPU execution and is not removable copy overhead. The code
does construct two fresh device tensors and calls `self.next_ids.tolist()` each
step, but this trace does **not** isolate >=0.55 ms recoverable by pinned staging.

Combining unprofiled live replay p50 (9.025 ms) with graph GPU p50 (5.401 ms)
leaves a **3.624 ms/step total host-setup/synchronization envelope**. If it were
all removable, the measured 78.139% decode share would imply a +45.73%
zero-cost headline ceiling. That number is retained only as an unallocated
upper bound: the scheduler must observe each graph result, and this capture
does not justify a replay-marshalling candidate.

## 7. Attribution table 3 — decode roles

The 783-node graph topology validated as
`12 setup + 32 layers * 24 nodes + final norm/lm_head/argmax`. Symbol checks
confirmed the QKV/O/gate-up/down GEMMs, FlashInfer RMSNorm, RoPE, K/V
`index_put`, cuDNN SDPA, lm-head GEMM, and argmax roles.

| role | nodes/step | ms/step | GPU-busy share | ideal headline ceiling |
|---|---:|---:|---:|---:|
| gate/up GEMM | 32 | 1.247 | 23.39% | +12.10% |
| attention + mask | 36 | 0.836 | 15.68% | +7.80% |
| down GEMM + reduction | 64 | 0.744 | 13.95% | +6.88% |
| RoPE | 326 | 0.743 | 13.93% | +6.87% |
| O GEMM | 32 | 0.383 | 7.19% | +3.43% |
| KV write | 64 | 0.362 | 6.79% | +3.23% |
| QKV GEMM | 32 | 0.346 | 6.50% | +3.09% |
| pointwise tail | 130 | 0.302 | 5.67% | +2.69% |
| lm-head + sampling | 2 | 0.199 | 3.74% | +1.76% |
| RMSNorm | 65 | 0.169 | 3.18% | +1.49% |

The ideal headline column removes one role at zero cost, scales it through the
9.025 ms replay and 78.139% decode ledger share, and is therefore non-additive.
Top kernels were:

- gate/up: `nvjet_sm100_tst_256x16_64x6_4x1_v_bz_TNT`,
  1.247 ms/step;
- attention: cuDNN SM100 flash SDPA, 0.826 ms/step;
- down: NVJet split-K main 0.652 ms/step plus reduction;
- KV write: PyTorch `index_put`, 0.362 ms/step.

No NCU run was justified: no single decode kernel is the selected blocker, and
the actionable G1 consumer is a whole-path reuse question first. NCU-spraying
ten graph roles would violate the profiling decision rule and the
measurement-only task.

## 8. Attribution table 4 — admission and TTFT

| live counter | measured value |
|---|---:|
| jobs / groups | 224 / 129 |
| group histogram | G1:74, G2:32, G3:13, G4:7, G5:1, G7:2 |
| batched groups / rows | 55/129 = 42.64%; 150/224 = 66.96% |
| prompt tokens | mean 18.65, p50 12, p99 63 |
| real / padded tokens | 4177 / 407 |
| pad ratio / waste | 1.0974 / 8.879% |
| tokenization p50 / p99 | 0.078 / 0.310 ms |
| prompt-tensor host p50 / p99 | 0.173 / 3.001 ms |
| queue wait p50 / p99 | **109.151 / 692.267 ms** |
| server first-token p50 / p99 | **137.963 / 708.671 ms** |
| prefill-group wall p50 / p99 | 25.735 / 417.094 ms |
| prefill / total admit wall sums | 4458.284 / 4472.410 ms |
| scheduler overhead sum | 14.126 ms |

The measured serialized ledger is 15,986.053 ms decode replay plus 4472.410
ms admit: decode 78.139%, admission 21.861%. Admission's impossible
zero-cost ceiling is +27.98% throughput. Within admission:

| admission bucket | wall sum | ledger-time share | ideal headline ceiling |
|---|---:|---:|---:|
| G=1 single fallback (74 groups) | 2846.461 ms | 13.91% | +16.16% |
| padded/batched (55 groups, 150 rows) | 1611.823 ms | 7.88% | +8.55% |
| scheduler overhead | 14.126 ms | 0.07% | +0.07% |

Focused CUDA-event probes at observed prompt shapes (event elapsed spans the
device stream and is not a kernel-union busy measurement):

| shape/path | wall | CUDA-event total | model event | KV mirror event | wall - event |
|---|---:|---:|---:|---:|---:|
| G1, T34 `prefill_slot` | 23.474 ms | 23.419 ms | 22.349 ms | 0.930 ms (64 copies) | 0.053 ms |
| padded G2, T6/12 | 17.687 ms | 17.618 ms | 15.170 ms | 2.019 ms (128 copies) | 0.050 ms |
| uniform G2, T12 | 17.721 ms | 17.677 ms | 15.566 ms | 1.737 ms (128 copies) | 0.049 ms |

Admission is device-stream dominated at these probes: CPU-only setup outside
the event span is about 0.05 ms. The event measurement does not quantify
in-stream launch gaps, so it cannot qualify bucket graph capture by itself.
Extrapolating the largest measured mirror cost per row (2.019/2 ms) across all
224 rows gives a deliberately generous 226.2 ms, only 1.11% of the ledger and
a **+1.12%** ideal throughput ceiling. That reaffirms the indexed-KV-scatter
default skip.

The G1 fallback is the actionable bucket: all 74 calls use
`BatchedGraphDecoder.prefill_slot`, which invokes sacred `m.forward`, while
the already-accepted engine candidate `m.forward_prefill` exists and is used by
`GraphDecoder.prefill`. Reusing that path can attack the measured 22.349 ms
model-event component at T34 without changing the oracle.

## 9. Attribution table 5 — anchor gap

| bucket | measured omoe consumer | zero-cost ceiling | implication |
|---|---:|---:|---|
| capacity padding | 0.559% inactive rows | +0.562% | saturated; do not reopen capacity graphs |
| decode host/synchronization envelope | 3.624 ms of 9.025 ms replay | +45.73% if wholly removable | unallocated ceiling; D2H mostly waits on required graph result |
| all admission | 4472.410 ms of 20,458.464 ms ledger | +27.98% | composite, not one removable lever |
| G1 admission fallback | 2846.461 ms | **+16.16%** | actionable existing-path reuse; selected |
| largest single GPU role (gate/up) | 1.247 ms/step | +12.10% | exposed, but not selected under the exactly-one rule |
| KV mirror upper extrapolation | <=226.2 ms | +1.12% | below bar |
| full fresh anchor gap | 2676.424 tok/s | omoe is 64.64% short | no one ceiling reaches 0.99 parity |

The ceilings are deliberately zero-cost upper bounds and are not additive.
They rank where a candidate can plausibly move the headline; they are not
speedup claims.

## 10. Hypothesis, one NEXT, and judge

The attribution compared two falsifiable implementation hypotheses:

1. **Replay-staging hypothesis:** if the 3.624 ms replay envelope contains at
   least 0.55 ms of isolated H2D/D2H setup, pinned persistent buffers are next.
   It is not supported: H2D+D2D API residence is only about 0.073 ms/step and
   the long D2H call mostly waits for the required graph result.
2. **G1 optimized-prefill reuse hypothesis:** if the single-admit fallback owns
   >=5% headline ceiling and an accepted engine path already replaces its
   oracle execution, route G1 through that path next. It holds: 2846.461 ms is
   13.91% of the ledger (+16.16% ideal), and `m.forward_prefill` already exists.

**NEXT — route the G=1 continuous-admit fallback through the existing optimized
`m.forward_prefill` path.** Keep `m.forward` untouched as the oracle. Reuse the
accepted candidate's fused QKV/norm/RoPE/MLP/lm-head behavior, mirror its KV
into the selected serving slot, and retain an explicit fallback. Only consider
the existing fixed-length prefill graph after a focused nsys A/B proves
in-stream launch headroom for repeated buckets.

Falsifiable bar for reopening this STOP:

- save at least 13.60 ms on the average G1 group (about 1.007 s over 74 groups),
  the wall reduction required for a 5% headline win under this exact run;
- then show the exact VibeSys median >=1537.241 tok/s (+5%), fixed Llama
  **GATE PASS**, negative control conviction, and a clean B=1 TG guard at or
  below 4.445773/4.551309 ms/token (accepted tip x1.01).

If optimized-prefill reuse cannot save 13.60 ms per G1 group and move the real
server by 5%, the measured hypothesis is rejected and this STOP should not
auto-respawn it.

**Judge: STOP.** The task required attribution and allowed zero candidates.
The next consumer is measured and actionable, but no product/kernel source was
modified, no variant was created, and the headline metric is intentionally
baseline -> baseline.

## 11. Artifacts and budget

Primary machine-readable synthesis:
`runs/llama31-b200-serve-cbatch-attribution/attribution.json`.

- Baseline, correctness, health, raw VibeSys, and process snapshots:
  `runs/llama31-b200-serve-cbatch-attribution/baseline/`
- Step-contained replay CUDA API attribution:
  `runs/llama31-b200-serve-cbatch-attribution/replay_api_breakdown.json`
- Focused admission probe:
  `runs/llama31-b200-serve-cbatch-attribution/admission_shapes.json`
- Task-local measurement helpers:
  `instrumented_server.py`, `analyze_attribution.py`,
  `profile_admission_shapes.py` under the task run directory
- Graph trace:
  `runs/nsys/llama31-b200-serve-cbatch-attribution/graph.nsys-rep`,
  `graph.sqlite`, exported CUDA/NVTX/OSRT stats
- Node trace:
  `runs/nsys/llama31-b200-serve-cbatch-attribution/node.nsys-rep`,
  `node.sqlite`, exported CUDA/NVTX/OSRT stats
- Vendor manifest:
  `runs/llama31-b200-serve-cbatch-attribution/vendor-env.md`

Budget accounting from `.task-started`:

| item | used | contract |
|---|---:|---:|
| wall | 1h14m at final report audit (13:43:32Z–14:57:45Z) | <=3 hours |
| steady-state timeline captures | **2** (graph + node) | <=2 |
| invalid timeline retries | 0 | <=1 |
| optimization candidates | **0** | 0 |
| product/oracle/gate/harness edits | **0** | forbidden |

Capture clients slowed materially under nsys (roughly 714–751 tok/s), so no
capture-client throughput is used as a performance claim. Only the fixed
unprofiled five-repeat A/B supplies the headline.

`TASK-DONE llama31-b200-serve-cbatch-attribution`

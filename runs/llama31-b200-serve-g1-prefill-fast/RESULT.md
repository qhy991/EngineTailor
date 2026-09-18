---
slug: llama31-b200-serve-g1-prefill-fast
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 1429.139918825365
metric_after: 1504.1057443671161
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: "Llama-only G=1 admission reuse cuts the measured path by 16.770 ms and raises exact paired c16 throughput by 5.25% pooled with all correctness and TG guards green."
---

# RESULT — consume optimized Llama G=1 serving prefill

Task `llama31-b200-serve-g1-prefill-fast` (LS1, cell 10), 2026-07-23.
**Verdict: WIN.** The single authorized candidate routes only Llama HTTP
continuous-batch G=1 admission through the already accepted
`model.forward_prefill` path. It is default-ON for `--arch llama`, with an
exact same-binary rollback at `ANE_SERVE_LLAMA_G1_PREFILL=0`.

The registered mechanism and e2e bars both pass:

| authority | rollback/current tip | candidate | result |
|---|---:|---:|---:|
| weighted G=1 CUDA-event span | 33.099560 ms | 16.329891 ms | **-16.769669 ms/admit**; bar -13.60 ms |
| VibeSys c16 pair 1, A then B | 1420.020979 tok/s | 1496.242142 tok/s | **+5.3676%** |
| VibeSys c16 pair 2, B then A | 1438.258859 tok/s | 1535.444151 tok/s | **+6.7571%** |
| pooled ten-run median | 1429.139919 tok/s | 1504.105744 tok/s | **+5.2455%** |

This is a target-specific consumer win, not an SGLang-parity claim. The task did
not remeasure SGLang, so `sla_target` is intentionally blank and
`strategic_merge` is false.

## 1. Contract, memory, and decision

`.task-contract.json` was read first. It is an unambiguous v1 contract with
`warnings: []`; no benchmark, target, repeat, direction, gate, budget, or metric
was inferred from legacy prose. A final compilation check passed:

```text
task contract: PASS (v1)
model='meta-llama/Llama-3.1-8B-Instruct'
metric='vibesys_c16_aggregate_output_tokens_per_second'
direction=higher
```

The repository ledgers are stale relative to the dispatched machine contract:
`BACKLOG.md` still lists only LS0, and the campaign PLAN still calls LS0
RUNNING while describing LS1/LS2 as conditional. `CAMPAIGNS.md` does correctly
keep cell 10 OPEN. This is a ledger-refresh issue, not a contract ambiguity;
the compiled task contract is the dispatch authority and names LS1
`ELIGIBLE`, cell 10 `OPEN`, with exactly one candidate.

The task fixed:

- Llama-3.1-8B-Instruct bf16 on one NVIDIA B200 sm_100;
- OpenAI HTTP continuous batch capacity 16;
- VibeSys concurrency 16, duration 20, max tokens 128, temperature 0;
- one discarded warmup and median of five exact client runs per arm;
- opposite-order A/B pairs, higher throughput is better;
- acceptance `python -m omoe.gate_llama 128`;
- one candidate and at most one complete invalid server-pair retry.

The exact client was:

```bash
$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/.venv/bin/python \
  $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace/benchmark/benchmark.py \
  --url http://127.0.0.1:18133 --concurrency 16 --duration 20 \
  --max-tokens 128 --temperature 0 \
  --output-json /tmp/llama31-ls1-cbatch.json
```

### Recipes and prior evidence

| recipe | applicability on this target |
|---|---|
| `gemm-swiglu-epilogue-fusion` | The long-M WIN does **not** transfer: every observed G=1 prompt is T=2..63, below its T>=2048 precondition. It did expose a reusable shape-guard lesson: reject short T before constructing packed state. The recipe transfer line was updated with the measured allocation. |
| `prefill-bucket-graph-capture` | Default-skip held. The task forbade a bucket-graph pivot, and LS0 had not established its required repeatable-bucket plus in-stream wall-vs-busy gap for this consumer. |
| `sdpa-layout-dispatch` | Held as prior path evidence: the accepted `forward_prefill` already carries the correct fused prefill layout/dispatch. Reuse it; do not rebuild attention. |

`EXPERIENCE.md` and LS0 also made scheduling reorder, indexed KV scatter,
capacity graphs, per-admit multi-GiB allocation, and decode-role pivots
default-skips. None was reopened.

Following `.agents/skills/omoe-profiling/SKILL.md`, the bottleneck was named
before coding. LS0 measured G=1 fallback at **2846.461 ms over 74 groups**
(38.47 ms/group), **13.91%** of the serialized ledger and a **+16.16%**
zero-cost headline ceiling. Its focused T=34 breakdown was 23.474 ms wall:
22.349 ms model plus 0.930 ms KV mirror. For context, LS0's largest decode
kernel roles were gate/up 1.247 ms/step, cuDNN attention 0.836 ms/step, and
down 0.744 ms/step; this task was expressly forbidden from pivoting to them.

No new nsys/ncu run was warranted: LS0 already supplied live wall, nsys
timeline, and kernel-role evidence, while this task tested an exact existing
whole-path reuse seam and allowed no kernel alternative. The task-local
mechanism probe therefore timed the same model plus KV-mirror span in both
arms with CUDA events and wall time.

### Falsifiable hypothesis

For the exact LS0 G=1 length histogram, replacing only
`model.forward` with existing `model.forward_prefill` inside the Llama HTTP
singleton admission consumer will save at least 13.60 ms per weighted admit,
and that saving will produce at least +5% throughput in both opposite-order
c16 pairs and pooled, without changing selected-slot KV semantics, the
teacher-forced gate, Qwen, G>=2 admission, or B=1 TG by more than 1%.

That claim passed. Per the registered decision protocol the candidate is
**KEPT / WIN / default-ON**; there was no second candidate or pivot.

## 2. Implementation and rollback

Exact changed files:

| file | change |
|---|---|
| `omoe/graph_decode.py` | Adds keyword-only `use_forward_prefill=False` to `BatchedGraphDecoder.prefill_slot`; the chosen model entrypoint changes, while temporary KV cache, selected-slot mirror, and `logits[-1].argmax()` remain identical. |
| `omoe/serve_openai.py` | Enables that keyword only for Llama continuous-batch singleton admission; default ON only for `arch == "llama"`; exposes the flag only in Llama startup/health; rollback env zero is a real reference call. |
| `omoe/backends/dg_swiglu.py` | Moves the exact T<2048 fallback before lazy `llama_state()` construction, preventing an inapplicable ~7 GiB state build. Long-T behavior is unchanged. |
| `scratch/check_llama_g1_prefill.py` | Focused real-slot, route, KV, continuation, fused-RoPE, and short-T safety check. |
| `scratch/profile_llama_g1_prefill.py` | Exact LS0 histogram mechanism A/B, alternating order, same model+mirror event span. |
| `recipes/gemm-swiglu-epilogue-fusion.md` | Adds the transferable “applicability before packed state” shape-guard evidence. |

The sacred `model_llama.py`, reference `forward`, gate, harness, benchmark, and
accuracy checker were not edited. The repository guard passes:

```text
guard: PASS — judges and oracle untouched by this branch.
```

Rollback semantics were directly instrumented:

| switch arm | `model.forward` calls | `model.forward_prefill` calls |
|---|---:|---:|
| `ANE_SERVE_LLAMA_G1_PREFILL=0` | 1 | 0 |
| candidate/default | 0 | 1 |

Generic `prefill_slot` consumers retain `use_forward_prefill=False`.
`Engine` additionally hard-guards the candidate with `arch == "llama"`.
Qwen's route, health payload, and startup presentation remain unchanged.

The kept variant has the required one-block docstring:

> `VERDICT (KEPT; WIN/default-ON, serve-scoped ...)`: weighted event
> 33.100 -> 16.330 ms; exact pairs +5.37%/+6.76%, pooled
> 1429.140 -> 1504.106 tok/s; focused continuation 129/129; generic consumers
> retain reference `forward`; rollback passes false.

## 3. Environment and server manifest

All accepted measurements used physical GPU 0:
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, NVIDIA B200, sm_100,
183359 MiB, driver 610.43.02. Process snapshots for every accepted arm show
only its server/probe PID on that UUID.

| item | value |
|---|---|
| Python / Torch / CUDA | 3.12.13 / 2.11.0+cu130 / 13.0 |
| conda env | `sglang` |
| weights | `$HOME/ane-data/models/Llama-3.1-8B-Instruct` |
| server | `python -u -m omoe.serve_openai --arch llama --host 127.0.0.1 --port 18133 --capacity 16 --max-len 2048` |
| health | `mode=cbatch`, capacity 16, batched prefill on, pad bucket on, pad ratio 2.0 |
| arm switch | explicit `ANE_SERVE_LLAMA_G1_PREFILL=0` or `1` |

The arm manifests report base HEAD `a38d1dd` because the exact same
uncommitted candidate implementation was restarted with the switch flipped;
the candidate/rollback distinction in the measured arms is the runtime env
only. The default-ON flip and presentation/docstring-only cleanups followed
after both performance bars passed; they do not alter either explicit arm's
compute path.

This was Phase 4, not Phase 0. It reused the green Llama Phase-0 probe at
`runs/llama31-8b-b200/vendor-env.md`: FlashInfer 0.6.12, DeepGEMM 0.1.4,
Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15, and `flash_attn.cute` are
present in the pinned env. Per `docs/library-source-fusion.md` and
`scripts/probe_vendor_env.py`, there was no pip install/upgrade, vendor
deepening, editable-pin change, or stock `site-packages` edit.

## 4. Untouched current-tip baseline

Before product edits:

- leased GPU was exclusive;
- `python -m omoe.smoke` passed;
- Llama gate passed 127/128 = 99.2%, B=4 64/64;
- negative control convicted 114/128 and 59/64;
- `PYTHONPATH=$PWD python scratch/check_llama_cbatch.py` passed prefill 4/4
  and decode 4/4.

The valid same-session baseline TG was:

| depth | five samples, ms/token | median | span / allowed |
|---|---|---:|---:|
| 4096 | 5.012549, 5.011576, 4.979970, 4.954211, 4.943514 | **4.979970** | 0.069034 / 0.300 |
| 8192 | 5.170029, 5.164495, 5.083622, 5.107254, 5.105463 | **5.107254** | 0.086407 / 0.300 |

The untouched rollback server warmup was discarded at 909.720 tok/s
(144 complete, zero failed). Its five raw exact runs were:

```text
[1435.179934, 1411.588419, 1432.434204, 1451.266980, 1466.331090]
median = 1435.179934 tok/s
```

Accuracy passed: sentinel 6/6, known answers 7/8, determinism 4/4, transport
errors zero. Final health counted 760 groups / 322 batched and 1350 rows / 912
batched. This pre-edit series is provenance; the complete same-binary
opposite-order A/B below is the acceptance authority.

## 5. Required short-prompt safety

The latent allocation was reproduced before the guard:

| original T=34 op-level first call | cold | warm |
|---|---:|---:|
| wall | 186.619 ms | 0.684 ms |
| CUDA event | 186.531 ms | 0.640 ms |
| allocated delta | **7,526,690,816 bytes** | — |
| reserved delta | **7,518,289,920 bytes** | — |
| lazy state | absent -> present, 32 interleaved weights | present |

Despite that state build, the original short fallback was exactly equal to the
direct two-kernel expression (`torch.equal=True`, max absolute difference 0).
After moving the T<2048 return ahead of state construction, the focused test
proved the same exact fallback (`max_abs=0`) and that `llama_state` remained
absent.

For disclosure, the first **full prefill** candidate invocation at T=34 paid
one-time JIT/cache setup: 1571.960 ms wall / 1571.859 ms event, but allocated
only 8,537,600 bytes (20,971,520 reserved) and did not create the Llama
DeepGEMM state. The first rollback full prefill was 582.295 / 582.236 ms.
These order-dependent cold numbers are safety evidence, not the steady-state
speedup claim. Every server arm was restarted and warmed before its measured
runs.

## 6. Focused semantic coverage

`scratch/check_llama_g1_prefill.py` ran with shipped fused Llama RoPE enabled
and available. It passed:

- rollback selects only `forward`; candidate selects only `forward_prefill`;
- slot 0 T=2, reused nonzero slot 5 T=6/T=34, and high slot 15 T=63;
- returned length/first token, every real K/V row, untouched selected-slot
  tail, and one unrelated slot are exact in every case;
- short-T state remains absent;
- one reference teacher-forced trajectory: rollback **129/129**, candidate
  **129/129**, including first token plus 128 continuation comparisons.

The existing cbatch check also passed prefill 4/4 and decode 4/4.

Because the implementation adds a default-false generic keyword, the shared
Qwen gate was run on `$DATA/models/Qwen3-4B`:
**GATE PASS**, top-1 126/128 = 98.4%, distinct B16 507/512, distinct B64
2040/2048, batched prefill 509/512, Paris/prefix PASS, graph decode
2.73 ms/token. Qwen never enables the Llama flag.

## 7. Mechanism A/B

The probe used the exact LS0 G=1 histogram:
`{2:19, 6:5, 9:1, 10:4, 11:2, 12:7, 14:7, 34:12, 56:7, 63:10}`,
74 groups total. Each shape had two warmups, then five alternating-order
measurements per arm. Both event and wall spans include the same model call,
temporary cache, and selected-slot KV mirror.

| T | count | rollback wall | candidate wall | wall saved | rollback event | candidate event | event saved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 19 | 33.863 | 16.552 | 17.311 | 33.813 | 16.505 | 17.308 |
| 6 | 5 | 33.361 | 15.917 | 17.444 | 33.320 | 15.868 | 17.452 |
| 9 | 1 | 32.834 | 16.074 | 16.760 | 32.773 | 16.033 | 16.740 |
| 10 | 4 | 32.658 | 17.013 | 15.646 | 32.611 | 16.971 | 15.640 |
| 11 | 2 | 32.717 | 16.007 | 16.710 | 32.673 | 15.963 | 16.711 |
| 12 | 7 | 32.545 | 16.148 | 16.397 | 32.502 | 16.104 | 16.398 |
| 14 | 7 | 32.791 | 16.107 | 16.684 | 32.742 | 16.065 | 16.677 |
| 34 | 12 | 32.965 | 16.466 | 16.499 | 32.921 | 16.420 | 16.500 |
| 56 | 7 | 32.942 | 16.204 | 16.737 | 32.899 | 16.163 | 16.736 |
| 63 | 10 | 33.016 | 16.475 | 16.541 | 32.972 | 16.427 | 16.545 |
| **weighted** | **74** | **33.145792** | **16.375119** | **16.770673** | **33.099560** | **16.329891** | **16.769669** |

The mechanism bar is based on time, not synthetic-token identity. The
synthetic `arange(100, 100+T)` timing prompts produced deterministic arm
argmax flips at three shapes:

- T=9: rollback 220, candidate 78191;
- T=11: rollback 765, candidate 78191;
- T=12: rollback 220, candidate 40417.

The other seven shapes agreed. These flips are explicitly retained in
`mechanism/g1-prefill-ab.json`; they are not hidden or treated as bit-exact
evidence. Under the repository law, correctness is read from the
teacher-forced gate and real serving checks: the authoritative Llama gate is
127/128 = 99.2%, focused continuation is 129/129 for each arm on the same
trajectory, cbatch regression is 4/4, and all four server accuracy arms pass.

## 8. Exact opposite-order server A/B

One initially attempted A/B was invalidated in full, as allowed. Its rollback
raw values were
`[1274.100478, 1396.564819, 1401.871822, 1414.856648, 1500.046817]`
(median 1401.871822), and its candidate values were
`[1309.150540, 1533.688015, 1557.209157, 1545.397012, 1557.712968]`
(median 1545.397012). During candidate B, PID 1982932 from
`$HOME/llm_flops-<user>-agent/.../python` appeared on the assigned GPU.
The whole attempt was rejected; no individual repeat was reused. It is
preserved under `server-ab-invalid1-foreign/`.

The one permitted complete retry then ran cleanly as A-B followed by B-A.
Each arm restarted the server, checked the switch in `/health`, passed
accuracy, discarded one exact warmup, and saved five exact client JSONs.

Warmups, excluded from medians:

| arm | warmup tok/s | completed / failed |
|---|---:|---:|
| pair1 A rollback | 894.389 | 144 / 0 |
| pair1 B candidate | 1077.197 | 176 / 0 |
| pair2 B candidate | 987.256 | 160 / 0 |
| pair2 A rollback | 902.824 | 144 / 0 |

All retained raw throughput:

| pair/order | arm | five aggregate output tok/s | median |
|---|---|---|---:|
| pair 1: A then B | A rollback | 1371.311208, 1420.020979, 1387.720853, 1472.533449, 1460.524438 | **1420.020979** |
| pair 1: A then B | B candidate | 1480.149285, 1504.846292, 1519.470759, 1491.039045, 1496.242142 | **1496.242142** |
| pair 2: B then A | B candidate | 1487.438785, 1596.423442, 1535.444151, 1503.365197, 1566.031135 | **1535.444151** |
| pair 2: B then A | A rollback | 1304.143163, 1354.948234, 1438.258859, 1501.097480, 1489.678708 | **1438.258859** |

Acceptance math:

| check | value | bar | verdict |
|---|---:|---:|---|
| pair 1 B/A | 1.053676 (+5.3676%) | >=1.05 | PASS |
| pair 2 B/A | 1.067571 (+6.7571%) | >=1.05 | PASS |
| pooled A median | 1429.139919 | — | — |
| pooled B median | 1504.105744 | — | — |
| pooled B/A | 1.052455 (+5.2455%) | >=1.05 | PASS |
| A median reproduction max/min | 1.012843 (+1.2843%) | <=1.05 | PASS |
| B median reproduction max/min | 1.026200 (+2.6200%) | <=1.05 | PASS |

Every retained benchmark JSON reports zero failed requests. Every arm has zero
accuracy transport errors and zero foreign-process rows.

| arm | accuracy | sentinel | known | deterministic | switch health |
|---|---|---:|---:|---:|---|
| pair1 A rollback | PASS | 6/6 | 7/8 | 4/4 | false |
| pair1 B candidate | PASS | 6/6 | 8/8 | 4/4 | true |
| pair2 B candidate | PASS | 6/6 | 8/8 | 4/4 | true |
| pair2 A rollback | PASS | 6/6 | 7/8 | 4/4 | false |

Final health counters:

| arm | groups / batched | rows / batched |
|---|---:|---:|
| pair1 A rollback | 739 / 310 | 1318 / 889 |
| pair1 B candidate | 796 / 319 | 1399 / 922 |
| pair2 B candidate | 821 / 324 | 1435 / 938 |
| pair2 A rollback | 750 / 310 | 1318 / 878 |

## 9. Final correctness and regression guards

The final computational candidate passed every check below. After the
default/presentation/docstring-only cleanups, smoke and the Llama gate/control
were rerun on the literal latest source tree:

| check | result |
|---|---|
| `python -m omoe.smoke` | PASS after every edit; imports, CPU op harness, and recipe schema green |
| repository guard | PASS; judges and oracle untouched |
| `python -m omoe.gate_llama 128` | **GATE PASS**: 127/128 = 99.2%; B=4 64/64; prefix reuse identical; Paris PASS; eager decode 4.79 ms/token |
| `python -m omoe.gate_llama --negative-control` | **CONTROL PASS**: broken B=1 rejected 114/128; broken B=4 rejected 59/64 |
| `scratch/check_llama_cbatch.py` | PASS: prefill 4/4, decode 4/4 |
| focused G=1 check | PASS: route/KV/slots/fused-RoPE/short-state; both continuations 129/129 |
| shared Qwen gate | GATE PASS: 126/128 and all batched/prefix/Paris stages green |

The fixed Llama gate before -> after transition is explicitly:
top-1 **127/128 -> 127/128**, B=4 **64/64 -> 64/64**, and eager decode
**4.82 -> 4.79 ms/token**.

Final TG used the exact declared command:

```bash
python -m omoe.bench_llama --pp= --tg 4096,8192 --decode 128 \
  --path fast --repeats 5 --noise-pct 1 --noise-ms 0.3 \
  --require-noise --json-out /tmp/llama31-ls1-tg.json
```

| depth | pre-edit samples | pre median | final samples | final median | final span | final / pre |
|---:|---|---:|---|---:|---:|---:|
| 4096 | 5.012549, 5.011576, 4.979970, 4.954211, 4.943514 | 4.979970 | 4.992266, 4.918797, 4.939358, 4.910587, 4.935798 | **4.935798** | 0.081679 | **0.991130** |
| 8192 | 5.170029, 5.164495, 5.083622, 5.107254, 5.105463 | 5.107254 | 5.084817, 5.146712, 5.085669, 5.076982, 5.105158 | **5.085669** | 0.069730 | **0.995774** |

Both final spans are <=0.300 ms, `all_noise_ok=true`, and both ratios are
below the <=1.01 regression bar. The final process monitor contains only the
benchmark PID on the assigned UUID.

Three preceding final attempts were correctly rejected by `--require-noise`
for isolated >0.3 ms spans and are retained as
`tg-attempt{1,2,3}-invalid-noise.*`; their medians were not selected or
combined. The historical accepted TG diagnostic, approximately
4.402/4.506 ms/token, remains lower than both same-session arms. Its increase
is explicitly unresolved and is neither attributed to nor claimed fixed by
LS1.

## 10. Cost, artifacts, and final judgment

Cost through final evidence and report draft:

- wall: 2026-07-23T15:14:04Z to 16:35:13Z, **1h21m09s**;
- optimization candidates: **1 of 1**;
- complete invalid server-pair retries: **1 of 1**;
- positive gates: **3 Llama** (baseline, initial final, literal-latest-tree
  final) plus **1 Qwen shared-seam gate**;
- calibrated negative controls: **3**, all convicting.

Primary raw artifacts are under
`runs/llama31-b200-serve-g1-prefill-fast/`:

- `baseline/`: untouched smoke, gate/control, cbatch, valid TG, short-T
  allocation probe, and current-tip server;
- `focused-check.json` and `final/focused-check.json`;
- `mechanism/g1-prefill-ab.json`: every raw per-shape measurement;
- `server-ab/summary.json` plus per-arm accuracy, health, manifest, warmup,
  five client JSONs, server log, and process monitor;
- `server-ab-invalid1-foreign/`: the rejected whole attempt;
- `final/`: latest-tree gates, Qwen gate, cbatch/focused checks, valid TG and
  invalid attempts, and all post-edit smoke logs.

The smoke transcripts were mechanically normalized only to remove the
deterministic trailing spaces emitted in recipe-table rows; no evidence value
or verdict was rewritten.

**JUDGE: WIN.** The one permitted reuse candidate clears the mechanism bar,
both opposite-order e2e bars, pooled bar, reproduction limits, accuracy,
teacher-forced gate, negative control, focused semantics, Qwen shared seam,
and same-session TG guards. Default ON is limited to Llama serving; rollback
is exact. `regressions: none`.

TASK-DONE llama31-b200-serve-g1-prefill-fast

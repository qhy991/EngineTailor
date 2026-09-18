---
slug: llama31-b200-serve-post-ls18-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 3464.8072448507814
metric_after: 3464.8072448507814
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: attention-decode-kernel-swap=DID_NOT_HOLD;decode-attention-context-bucket-graph=HELD;kv-write-fusion-combined-buffer=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;residual-add-norm-fusion=HELD;sse-delivery-async-native-gil-decontention=HELD
summary: Fresh post-LS18 board and mechanism attribution completed with product unchanged; omoe measured 3464.81 tok/s at 0.83065x SGLang.
---

# LS19 post-LS18 current-tip board and mechanism attribution

## Outcome

STOP is the successful terminal verdict for this measurement-only task. The
fresh current-tip board, three-regime wall/GPU ledger, role attribution, one
valid warmed c16 Nsight Systems capture, and all five permitted mechanism
ceilings are complete. No optimization candidate was implemented, no product
or vendor source was edited, and no default changed.

Exactly one boundary clears the preregistered 5% ceiling bar:
**fuse the residual combined-KV scatter into its producer**, writing directly
to `dec.kv_buf` with the current separate scatter as an exact fallback. Its
zero-cost accounting ceiling is 5.3491% of observed served wall / 5.6514%
ideal c16 uplift. This is a ceiling, not a performance claim: the destination
stores remain work inside the fused producer and a follow-on task must measure
the realized saving.

LS20 remains **BLOCKED**. Its largest exact G>=2 prefill leaf is
`{arch=llama, phase=serve_prefill, dtype=bf16, B=12, T_bucket=12,
live_ctx_bucket=256}` at only 2.0637% of served wall / 2.1072% ideal uplift.

## Five-step protocol

1. **Memory:** read the campaign objective/plan, LS18R accepted result,
   post-FP8 board, original c16 attribution method, paged-attention STOP,
   metric/floor contracts, all six recipes, and both profiling skills.
2. **Evidence:** ran guard, smoke, faithful gate, negative control, B=1 TG,
   a fresh same-session omoe/SGLang board, warmed live instrumentation,
   representative actual-shape profiler replays, one valid nsys capture, and
   the existing SSE seam microbenchmark.
3. **Hypothesis:** after LS18R, remaining parity headroom could reside in
   exact-length attention, residual KV movement, prefill/decode overlap,
   scheduler/process isolation, or an exact G>=2 prefill leaf.
4. **Try:** measurement only, as contracted. Each permitted mechanism was
   bounded against the same 19,126.031 ms served ledger. No consumer or
   product variant was written.
5. **Judge:** only residual combined-KV scatter clears 5%; the other four
   mechanisms are below the bar. The product is unchanged, so the headline
   before and after metric is the same current-tip omoe median.

## Immutable-path guardrails

| Check | Result | Evidence |
|---|---:|---|
| task contract | PASS | `python -m orchestrate.task_contract TASK.md --strict` |
| oracle/judge guard | PASS | `evidence/baseline/guard_pre.log`; final guard recorded below |
| smoke | PASS | `evidence/baseline/smoke_pre.log` and post-helper smoke logs |
| faithful gate | PASS | top-1 127/128 = 99.2%; B=4 64/64 = 100%; prefix-KV PASS; Paris PASS |
| gate timing diagnostic | PASS | eager decode 4.81 ms/token, median of 5 |
| negative control | PASS | convicted: B=1 114/128 = 89.1%; B=4 59/64 = 92.2% |
| TG B=1, K=4096 | PASS | 4.9127167 ms vs accepted 4.9122536 ms ×1.01 |
| TG B=1, K=8192 | PASS | 5.0592710 ms vs accepted 5.0817439 ms ×1.01 |
| omoe VibeSys accuracy | PASS | sentinel 1.0, known-answer 0.875, determinism 1.0 |
| omoe serve path | PASS | model-backed `batched_graph_decode`; eager decode stayed off |
| SGLang VibeSys accuracy | PASS | sentinel 1.0, known-answer 1.0, determinism 1.0 |
| request failures | PASS | zero across all retained board runs |
| product/source immutability | PASS | no tracked product, vendor, oracle, gate, harness, or benchmark diff |

The first TG attempt satisfied its declared noise bound but was red against
the accepted tip. The single permitted whole TG retry passed at both contexts;
both attempt JSONs remain in `evidence/baseline/`. The faithful gate was run
under the host-wide lock. All serving/model-load controllers owned that lock
for their complete lifecycle.

The stock omoe defaults used by the board attested:
`nongemm_master=true`, combined-KV and fused-add-norm enabled,
`effective_decode_rope_path=ls18r_inplace_qkv`, FP8 decode enabled through
DeepGEMM, and async SSE enabled. The rejected SwiGLU flag remained false.

## Fresh same-session c16 board

One controller ran fresh omoe and then fresh SGLang 0.5.15 sequentially on
the same leased B200. Each engine passed accuracy, discarded exactly three
warmups, retained five literal VibeSys JSONs, shut down cleanly, and returned
the GPU idle. No capture-slowed run enters this table.

All time columns are milliseconds.

| engine | run | output tok/s | req/s | done | failed | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| omoe | 0 | 3499.6162 | 27.3408 | 560 | 0 | 71.0739 | 154.3016 | 3.9523 | 4.6359 | 650.9580 |
| omoe | 1 | 3412.8616 | 26.6630 | 545 | 0 | 70.4499 | 155.1252 | 3.9737 | 4.6803 | 640.5495 |
| omoe | 2 | 3464.8072 | 27.0688 | 544 | 0 | 70.6561 | 172.8753 | 3.9890 | 4.8238 | 689.0089 |
| omoe | 3 | 3512.9506 | 27.4449 | 560 | 0 | 66.0994 | 146.0190 | 3.9790 | 4.6647 | 646.4507 |
| omoe | 4 | 3460.9897 | 27.0390 | 544 | 0 | 69.5435 | 145.1444 | 4.0283 | 4.7217 | 639.5502 |
| **omoe median** | | **3464.8072** | **27.0688** | **545** | **0** | **70.4499** | **154.3016** | **3.9790** | **4.6803** | **646.4507** |
| SGLang | 0 | 4183.9395 | 32.6870 | 656 | 0 | 40.6236 | 63.5532 | 3.4874 | 3.5953 | 506.6985 |
| SGLang | 1 | 4146.6474 | 32.3957 | 656 | 0 | 40.9917 | 242.0088 | 3.4945 | 4.2395 | 578.1975 |
| SGLang | 2 | 4171.2003 | 32.5875 | 656 | 0 | 41.1925 | 60.1250 | 3.4906 | 3.5985 | 501.1119 |
| SGLang | 3 | 4150.5394 | 32.4261 | 656 | 0 | 42.6098 | 56.8821 | 3.4938 | 3.5978 | 499.7115 |
| SGLang | 4 | 4178.1774 | 32.6420 | 656 | 0 | 40.8852 | 60.7183 | 3.4876 | 3.5845 | 500.9645 |
| **SGLang median** | | **4171.2003** | **32.5875** | **656** | **0** | **40.9917** | **60.7183** | **3.4906** | **3.5978** | **501.1119** |

- omoe retained span: 2.8887%; SGLang retained span: 0.8940%.
- omoe/SGLang: **0.83064994x**.
- 0.99x SGLang target: **4129.4883 tok/s**.
- Remaining gap: **664.6810 tok/s**, or **19.1838%** uplift from omoe.
- The earlier whole-board attempt is invalid and excluded because omoe's
  retained span was 6.0505% (>5%); SGLang's was 2.1069%. The one permitted
  whole-board retry is the valid board above.

Raw inputs and the computed summary are under `evidence/board/`; the invalid
attempt is preserved under `evidence/board_attempt1_invalid/`.

## Served wall and three-regime GPU classification

The valid live classification run used the exact c16 workload after three
discarded warmups. Its 3164.20 tok/s is intentionally **not** a throughput
claim: instrumentation changes timing. The joined non-overlapping served
window is 19,126.031196 ms and the ledger closes exactly with 0 ms roundoff.

The `omoe.profile` method uses honest host wall outside the profiler and GPU
activity union/summed activity inside. CUDA-event envelope is not called
summed GPU busy. Prefill GPU union is scaled from observed exact leaves; the
external/host gap is served wall minus that union. Decode uses a separate
representative actual-shape replay because multiplying its profiler timing
into the instrumented live window would mix clocks and can exceed live wall.

| regime | calls/steps | served wall ms | served share | GPU classification | external/host gap | non-additive zero-cost ideal |
|---|---:|---:|---:|---|---:|---:|
| steady decode replay/API | 3840 | 13360.7778 | 69.8565% | representative A16/K256: 3.578203 ms GPU-union and 3.689621 ms summed activity per step; 439 activities, 1 graph launch | 0.024648 ms per representative step | not a removable mechanism as a whole |
| G=1 synchronized prefill | 171 | 2365.1579 | 12.3662% | 774.0123 ms estimated GPU union; 786.3423 ms summed activity | 1591.1456 ms | 14.1112% |
| G>=2 synchronized padded prefill | 94 | 2054.7974 | 10.7435% | 574.3241 ms estimated GPU union; 579.7139 ms summed activity | 1480.4733 ms | 12.0366% |

Top-level non-model residuals complete the same ledger:

| bucket | wall ms | served share | zero-cost ideal |
|---|---:|---:|---:|
| admission/scheduler residual | 269.3097 | 1.4081% | 1.4282% |
| commit detokenization | 74.3155 | 0.3886% | 0.3901% |
| async-delivery enqueue | 55.8628 | 0.2921% | 0.2929% |
| commit other / required retirement wait | 162.8915 | 0.8517% | 0.8590% |
| engine-loop/cadence residual | 782.9185 | 4.0935% | 4.2682% |

The classification-only run observed decode active counts
`A1=45, A2=18, A5=1, A11=1, A15=71, A16=3704`; all 3840 decode steps used
`live_ctx_bucket=256`. Actual live context was min 2, p50 119, p90 174,
p99 189, max 190. Prefill group counts were
`G1=171, G2=42, G3=23, G4=17, G5=5, G6=1, G7=1, G8=2, G9=1, G12=1,
G13=1`.

### Exact prefill leaves

`GPU union` is the isolated profiler estimate mapped to that observed leaf.
The two `>100 ms` rows contain first-use/cold host outliers; they are retained
for conservative wall accounting, but neither authorizes an optimization.

| B | T bucket | ctx bucket | calls | rows | wall ms | wall share | GPU union ms | external/host ms | ideal uplift | >100 ms outlier |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2 | 256 | 35 | 35 | 452.09974 | 2.363792% | 155.43698 | 296.66276 | 2.421020% | no |
| 1 | 34 | 256 | 30 | 30 | 397.36411 | 2.077609% | 138.33013 | 259.03398 | 2.121689% | no |
| 12 | 12 | 256 | 1 | 12 | 394.70813 | 2.063722% | 9.164514 | 385.54362 | 2.107209% | yes |
| 9 | 12 | 256 | 1 | 9 | 338.15393 | 1.768030% | 8.155690 | 329.99824 | 1.799852% | yes |
| 1 | 12 | 256 | 20 | 20 | 300.40116 | 1.570640% | 88.918193 | 211.48296 | 1.595703% | no |
| 1 | 56 | 256 | 16 | 16 | 236.57586 | 1.236931% | 75.233414 | 161.34244 | 1.252423% | no |
| 1 | 6 | 256 | 17 | 17 | 230.69252 | 1.206170% | 76.274426 | 154.41809 | 1.220896% | no |
| 1 | 63 | 256 | 17 | 17 | 230.65966 | 1.205999% | 80.200854 | 150.45880 | 1.220720% | no |
| 2 | 12 | 256 | 14 | 28 | 192.48119 | 1.006383% | 76.675765 | 115.80542 | 1.016614% | no |
| 1 | 11 | 256 | 10 | 10 | 164.62774 | 0.860752% | 44.216851 | 120.41089 | 0.868226% | no |
| 1 | 14 | 256 | 13 | 13 | 160.32247 | 0.838242% | 57.852831 | 102.46963 | 0.845328% | no |
| 3 | 12 | 256 | 11 | 33 | 155.09369 | 0.810904% | 64.867097 | 90.226591 | 0.817533% | no |
| 4 | 12 | 256 | 10 | 40 | 152.13812 | 0.795451% | 61.512563 | 90.625552 | 0.801829% | no |
| 2 | 63 | 256 | 9 | 18 | 124.29969 | 0.649898% | 56.534919 | 67.764772 | 0.654149% | no |
| 1 | 10 | 256 | 8 | 8 | 115.51117 | 0.603947% | 35.399441 | 80.111732 | 0.607617% | no |
| 1 | 9 | 256 | 5 | 5 | 76.903493 | 0.402088% | 22.149148 | 54.754345 | 0.403711% | no |
| 4 | 14 | 256 | 5 | 20 | 71.905151 | 0.375954% | 31.244668 | 40.660483 | 0.377373% | no |
| 3 | 14 | 256 | 5 | 15 | 70.851899 | 0.370447% | 29.716265 | 41.135634 | 0.371825% | no |
| 2 | 56 | 256 | 5 | 10 | 68.261548 | 0.356904% | 31.214192 | 37.047356 | 0.358182% | no |
| 2 | 2 | 256 | 4 | 8 | 56.508550 | 0.295454% | 21.578127 | 34.930423 | 0.296329% | no |
| 5 | 14 | 256 | 3 | 15 | 47.380274 | 0.247727% | 20.223747 | 27.156527 | 0.248342% | no |
| 2 | 14 | 256 | 3 | 6 | 41.721451 | 0.218140% | 16.674844 | 25.046607 | 0.218617% | no |
| 8 | 12 | 256 | 2 | 16 | 34.868003 | 0.182307% | 15.605815 | 19.262188 | 0.182639% | no |
| 5 | 12 | 256 | 2 | 10 | 31.238142 | 0.163328% | 13.205936 | 18.032206 | 0.163595% | no |
| 3 | 9 | 256 | 2 | 6 | 28.525948 | 0.149147% | 11.612827 | 16.913121 | 0.149370% | no |
| 2 | 10 | 256 | 2 | 4 | 27.658250 | 0.144611% | 10.915994 | 16.742256 | 0.144820% | no |
| 2 | 9 | 256 | 2 | 4 | 27.229067 | 0.142367% | 10.894017 | 16.335050 | 0.142570% | no |
| 13 | 12 | 256 | 1 | 13 | 20.969210 | 0.109637% | 9.617885 | 11.351325 | 0.109757% | no |
| 7 | 12 | 256 | 1 | 7 | 17.116379 | 0.089493% | 7.470595 | 9.645784 | 0.089573% | no |
| 6 | 12 | 256 | 1 | 6 | 16.293314 | 0.085189% | 6.976635 | 9.316679 | 0.085262% | no |
| 4 | 10 | 256 | 1 | 4 | 15.149107 | 0.079207% | 6.187404 | 8.961703 | 0.079270% | no |
| 3 | 56 | 256 | 1 | 3 | 14.544470 | 0.076045% | 7.081771 | 7.462699 | 0.076103% | no |
| 3 | 11 | 256 | 1 | 3 | 14.242343 | 0.074466% | 5.852911 | 8.389432 | 0.074521% | no |
| 3 | 10 | 256 | 1 | 3 | 14.179587 | 0.074138% | 5.826953 | 8.352634 | 0.074193% | no |
| 3 | 6 | 256 | 1 | 3 | 13.982150 | 0.073105% | 5.695113 | 8.287037 | 0.073159% | no |
| 4 | 11 | 256 | 1 | 4 | 13.670691 | 0.071477% | 6.197080 | 7.473611 | 0.071528% | no |
| 3 | 63 | 256 | 1 | 3 | 13.613916 | 0.071180% | 6.922500 | 6.691416 | 0.071231% | no |
| 2 | 6 | 256 | 1 | 2 | 12.928753 | 0.067598% | 5.409936 | 7.518817 | 0.067643% | no |
| 2 | 34 | 256 | 1 | 2 | 12.775891 | 0.066798% | 5.832330 | 6.943561 | 0.066843% | no |
| 2 | 11 | 256 | 1 | 2 | 12.308564 | 0.064355% | 5.455960 | 6.852604 | 0.064396% | no |

## Decode role attribution

The representative shape is the dominant observed `A=16, K=256` Llama
decode. Honest graph wall median is 3.602851 ms, GPU activity union is
3.578203 ms, summed physical GPU activity is 3.689621 ms, and external gap is
0.024648 ms. Role correlation comes from a same-shape eager replay because the
served CUDA graph is opaque; role coverage is 99.5344%. The 3840-step
served-wall columns below multiply only the measured same-shape role activity,
not captured throughput. Every share/ideal value is a non-additive zero-cost
upper bound; it is not an assertion that the entire role is removable.

| role | GPU ms/step | served-wall accounting cap | non-additive ideal c16 | classification/source |
|---|---:|---:|---:|---|
| down GEMM | 0.894267 | 17.9545% | 21.8836% | 32 DeepGEMM FP8/FP4 kernels |
| gate/up GEMM | 0.798167 | 16.0251% | 19.0832% | 32 DeepGEMM FP8/FP4 kernels |
| QKV GEMM | 0.383003 | 7.6897% | 8.3303% | 32 nvjet kernels |
| O GEMM | 0.378171 | 7.5927% | 8.2165% | 32 nvjet kernels |
| residual combined-KV scatter | 0.266425 | 5.3491% | 5.6514% | 32 `aten::_index_put_impl_` kernels |
| SwiGLU pointwise | 0.240540 | 4.8294% | 5.0745% | SiLU + multiply tail |
| residual/add-norm | 0.228159 | 4.5808% | 4.8007% | accepted fused-add-RMSNorm path |
| attention core | 0.226430 | 4.5461% | 4.7626% | 32 cuDNN SDPA kernels |
| lm_head | 0.160863 | 3.2297% | 3.3375% | nvjet lm-head GEMM |
| RoPE + combined-KV prepare | 0.090595 | 1.8189% | 1.8526% | accepted LS18R in-place QKV/FlashInfer RoPE |
| context mask | 0.010945 | 0.2197% | 0.2202% | accepted K=256 bucket mask |
| RMSNorm | 0.002911 | 0.0584% | 0.0585% | FlashInfer RMSNorm |
| unassigned | 0.017217 | 0.3457% | 0.3469% | profiler remainder |

The actual key padding fraction at K=256 is 0.537177. Consequently,
exact-length attention may count only the padded tail of
`attention_core + context_mask`, not the full attention role.

## Prefill role attribution

Shares use the same 19,126.031 ms served denominator. Role sums are physical
GPU activity; union remains the regime authority because kernels/memcopies can
overlap. G=1 role coverage is 95.6825%; G>=2 coverage is 94.2869%.

| regime | role | summed GPU ms | served-wall cap | non-additive ideal |
|---|---|---:|---:|---:|
| G=1 | gate/up + SwiGLU combined | 252.6656 | 1.3211% | 1.3387% |
| G=1 | down GEMM | 142.6165 | 0.7457% | 0.7513% |
| G=1 | KV write/layout/mirror upper bound | 70.7778 | 0.3701% | 0.3714% |
| G=1 | QKV GEMM | 66.4048 | 0.3472% | 0.3484% |
| G=1 | O GEMM | 57.7980 | 0.3022% | 0.3031% |
| G=1 | RoPE | 50.4488 | 0.2638% | 0.2645% |
| G=1 | RMSNorm | 33.7721 | 0.1766% | 0.1769% |
| G=1 | attention core | 29.2077 | 0.1527% | 0.1529% |
| G=1 | lm_head | 27.0004 | 0.1412% | 0.1414% |
| G=1 | SwiGLU pointwise | 21.7005 | 0.1135% | 0.1136% |
| G>=2 | gate/up GEMM | 131.9779 | 0.6900% | 0.6948% |
| G>=2 | KV write/layout/mirror upper bound | 100.2549 | 0.5242% | 0.5269% |
| G>=2 | RoPE | 95.0316 | 0.4969% | 0.4994% |
| G>=2 | down GEMM | 83.2212 | 0.4351% | 0.4370% |
| G>=2 | QKV GEMM | 38.4955 | 0.2013% | 0.2017% |
| G>=2 | O GEMM | 31.8524 | 0.1665% | 0.1668% |
| G>=2 | RMSNorm | 18.3821 | 0.0961% | 0.0962% |
| G>=2 | attention core | 18.2253 | 0.0953% | 0.0954% |
| G>=2 | lm_head | 14.9190 | 0.0780% | 0.0781% |
| G>=2 | SwiGLU pointwise | 14.2347 | 0.0744% | 0.0745% |

## Nsight Systems system evidence

Exactly one valid capture was needed. It followed a discarded VibeSys warmup
and an additional 128-step full-batch warm streak. It contains one steady
range, 128 decode NVTX ranges, 128 graph traces, 128 graph-launch APIs, and
128 inside-capture metrics. Of these, 126/128 were A16; the A15 and A1
turnover steps are real workload behavior, not warmup contamination. All
steps used K=256. No CPU sampling and no NCU were used.

| question | measured answer |
|---|---|
| stable graph cadence | 124 A16/no-prefill cycles: graph p50 3.505434 ms, cadence p50 3.707946 ms |
| stable inter-graph gap | raw p50 0.201488 ms; true GPU-idle p50 0.193072 ms, mean 0.195191 ms |
| capture GPU activity | 486.446873 / 702.755093 ms union = 69.220%; lowered by real serialized turnover/prefill |
| prefill↔decode overlap | 8 prefill NVTX ranges, 40.140166 ms GPU activity, **0 ms** overlap with decode graphs |
| scheduler/host labels | prefill 186.632 ms; decode launch 25.364 ms; admit 2.873 ms; commit 0.626 ms; unlabeled 0.813 ms |
| required CUDA waits | stream-sync 398.725 ms with 98.807% graph overlap; event-sync 4.126 ms with 99.428%; device-sync 3.390 ms with 99.205% |
| memcpy | D2D 396 calls / 0.589600 ms / 820,000 B; D2H 136 / 0.522719 ms / 16,512 B; H2D 164 / 0.275136 ms / 17,504 B |
| direct GIL observation | none; deliberately excluded because sampling would perturb the cross-thread seam |

The long CUDA API residences are dependency-correlated with graph completion
and are **not** called removable. The existing SSE seam microbenchmark,
`n=1000`, five repeats, measured async delivery ON versus executor OFF:
10.33 versus 77.78 us/token when idle (7.5x) and 2878.87 versus
11783.13 us/token under synthetic GIL contention (4.1x). The live
async-delivery bucket, not the synthetic stress number, is authoritative for
c16 headroom: only 0.2921% of served wall.

Artifacts:

- `evidence/nsys/capture1/c16.nsys-rep`
- `evidence/nsys/capture1/c16.sqlite`
- `evidence/nsys/capture1/analysis.json`
- `evidence/nsys/capture1/{cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_gpu_proj_sum,osrt_sum}.csv`
- `evidence/profile/sse_microbench.log`

## Allowed mechanism re-score

All ceilings are conservative in attribution and non-additive. “Zero cost”
means the identified measured time disappears without replacing it; actual
implementations will realize less. Required waits and already removed LS18R
work are excluded.

| rank | mechanism | measured/removable cap | ideal c16 ceiling | guard-safe boundary and exact precondition | >=5% |
|---:|---|---:|---:|---|:---:|
| 1 | residual combined-KV scatter fused into producer | 1023.072 ms; 5.3491% wall | **5.6514%** | editable non-GEMM/graph backend; producer writes directly to `dec.kv_buf`, exact current scatter fallback; must eliminate the 32 measured post-LS18R `index_put` kernels without changing K/V layout | **yes** |
| 2 | prefill↔decode overlap | min(prefill GPU union, stable true-idle budget) = 749.534 ms; 3.9189% wall | 4.0788% | scheduler-owned secondary stream plus completion event before slot join; current capture observes zero overlap, but serialization alone is not removable | no |
| 3 | scheduler/process isolation | stable A16 true-idle cap = 749.534 ms; 3.9189% wall | 4.0788% | serving/process boundary only; required graph-correlated waits excluded; measured residual causal bucket must independently clear the floor | no |
| 4 | paged/exact-length KV attention | padded tail of attention+mask = 489.647 ms; 2.5601% wall | 2.6274% | graph-safe dynamic route must cover exact `max(idx)` and preserve K=256 fallback; current attention is not critical enough after padding discount | no |
| 5 | conditional LS20 exact G>=2 leaf | B12/T12/C256 = 394.708 ms; 2.0637% wall | 2.1072% | exact `{llama, serve_prefill, bf16, 12, 12, 256}` dispatch; preserve per-row `arange(T).repeat(B)` positions and eager fallback | no |

The single next direction is therefore
**residual combined-KV scatter fused into producer**. No second mechanism is
nominated. Fresh omoe has not reached 0.99x parity, but the board gap by
itself is not called saturation.

## Recipe classifications

- `attention-decode-kernel-swap=DID_NOT_HOLD`: the accepted short-K,
  context-bucket path is active, but padding-discounted exact/paged attention
  exposes only a 2.6274% ideal ceiling, below the recipe's reopen condition.
- `decode-attention-context-bucket-graph=HELD`: all 3840 observed decode
  steps used K=256 while live context stayed at or below 190. The graph bucket
  remains reachable and is already consumed by the default path.
- `kv-write-fusion-combined-buffer=HELD`: LS18R's combined buffer remains
  active and removed the old duplicate work. Measurement now isolates the
  remaining separate 0.266425 ms/step combined-KV scatter, so the recipe
  directly determines the sole qualifying source boundary.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: this Llama path
  uses LS18R/FlashInfer seams rather than the Qwen native-fragment gates
  addressed by that recipe.
- `residual-add-norm-fusion=HELD`: fused add-norm is reachable and default-on.
  Its remaining 0.228159 ms/step role is already the accepted fused path, so
  it does not authorize another separate mechanism here.
- `sse-delivery-async-native-gil-decontention=HELD`: async SSE is default-on
  and the seam microbenchmark still validates its mechanism. The post-merge
  live delivery residual is only 0.2921%, so its headroom is consumed.

## Environment, exclusivity, cost, and artifact boundary

- task base/current measured head:
  `e7a8ca34b14945fb9cefb1927792394acb98f47b`
- leased device: `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200 sm_100,
  UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`
- Python 3.12.13; PyTorch 2.11.0+cu130; CUDA 13.0
- FlashInfer 0.6.12; DeepGEMM 0.1.4; Triton 3.6.0;
  sgl-kernel 0.4.4; SGLang 0.5.15
- model:
  `$HOME/ane-data/models/Llama-3.1-8B-Instruct`
- board load average start: 40.74/41.24/42.08; end:
  41.35/41.45/42.02
- no package install/upgrade, stock site-package mutation, product edit,
  vendor edit, CPU sampling, or NCU capture
- one valid nsys capture; one invalid whole-board attempt and its one valid
  retry; invalid one-warmup live/profile inputs are quarantined and excluded
- approximately 80 minutes from worker start through evidence completion;
  about 46.1 MB of task-local helpers/raw evidence

All helpers and raw evidence remain untracked under
`runs/llama31-b200-serve-post-ls18-attribution/` for archive-only collection.
`RESULT.md` is likewise untracked as required. There are zero optimization
variants because the contract permitted zero candidates; no rejected or
merged product variant exists to register.

Primary joined evidence:

- `evidence/board/board_summary.json`
- `evidence/profile/live/live_metrics.json`
- `evidence/profile/shapes/profile_shapes.json`
- `evidence/analysis/attribution.json`
- `evidence/nsys/capture1/analysis.json`
- `evidence/baseline/{gate,gate_negative_control,tg_guardrail_attempt2}.log`

TASK-DONE llama31-b200-serve-post-ls18-attribution

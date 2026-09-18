---
slug: walloss05-b200-pointwise-portfolio-p3
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 61.85230612754822
metric_after: 52.589816972613335
metric_direction: lower
sla_target:
cell: walloss05-b200-ptx-sass-operator-optimization
metric_level: L2
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=HELD;residual-add-norm-fusion=HELD;qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;swiglu-activation-standalone-c-abi=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: p3-pointwise-norm-rope-solver-portfolio
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: A dependency-closed fixed-expert residual-add plus next-RMSNorm kernel deletes 4,176 graph children and saves 9.262489 ms (14.975172%) paired e2e while passing the faithful gate, negative control, and kill-switch gate.
direction_evidence: RESULT.md,runs/walloss05-b200-pointwise-portfolio-p3/paired-pointwise-ab.json,runs/walloss05-b200-pointwise-portfolio-p3/preintegration-source-projection.md,runs/walloss05-b200-pointwise-portfolio-p3/ncu-fused-residual-rmsnorm.ncu-rep,runs/walloss05-b200-pointwise-portfolio-p3/ncu-baseline-residual-rmsnorm.ncu-rep
direction_reopen_trigger:
summary: Default-on P3-C1 retains the BF16-rounded residual across FP32 RMSNorm, replacing six dependency-ordered kernels with one at every fixed expert seam and clearing the full P3 bar.
---

# P3 dependency-closed pointwise portfolio

## Outcome

**WIN.** P3-C1 fuses the fixed expert residual add with its immediately
consumed next RMSNorm. It writes the BF16-rounded running residual in place,
retains those rounded values across an FP32 reduction, applies the original
FP32 norm weight, and writes normalized BF16 output into the private delta
buffer. It covers both expert slices in step 0 and the action expert in all
nine postfix updates. `ANE_WALLOSS_POINTWISE_PORTFOLIO=0` retains the
unmodified accepted P2 execution.

Final-source same-process, separately captured, order-balanced medians:

```text
candidate off median   61.852306 ms
candidate on median    52.589817 ms
saving                  9.262489 ms
saving                 14.975172%
same-session 5% bar     3.092615 ms
fixed P2 razor          3.024585 ms
```

Both bars clear by more than 6 ms. The standalone configured candidate
benchmark also measured `52.459939 ms` median from
`[53.703479, 53.476518, 52.151979, 52.042824, 52.459939]`.

## Five-step decision record

### 1. Memory

I read `PHILOSOPHY.md`, `AGENTS.md`, `.task-contract.json`, `TASK.md`, the
campaign objective/plan and P1/P2 manager syntheses, the optimization-potential
document, P1/P2 raw results and causal artifacts, D4/D5 results, all six pinned
recipes, and the CUDA PTX/SASS plus NCU skill references. The immutable target
was:

```text
model       x-square-robot/wall-oss-0.5 @ b7dc23a82dbf70a65859c9fdd596703234597028
Wall-X      $HOME/walloss/wall-x-prepared-padding-r11 @ 334c872832e3a10332054b6044b8a7127194f68e
GPU         leased CUDA_VISIBLE_DEVICES=0, NVIDIA B200 sm_100
selector    fixed_index_flat_outer_vision_graph_prepared
accepted    native GQA=1, layout glue=1
candidate   ANE_WALLOSS_POINTWISE_PORTFOLIO
```

The initial smoke passed. Candidate-off faithful gate passed at rel-L2
`2.646992e-03`, cosine `0.999996543`; the negative control rejected the
skipped-update fault at rel-L2 `2.172822e-01`, cosine `0.978198886`.
Candidate-off synchronized median was `62.451210 ms` from
`[63.280902, 62.527342, 62.451210, 61.489565, 59.537252]`, making the fresh
pre-integration 5% bar `3.122560 ms`.

### 2. Evidence

The current-tip census measured two top-level graph launches, `14,624`
children / `53.255952 ms` child busy, and mapped 100% of the P3 bucket:

| family | calls | child busy |
|---|---:|---:|
| activation / multiply | 1,161 | 6.606087 ms |
| normalization | 1,144 | 3.786056 ms |
| residual / gating | 784 | 1.369579 ms |
| M-RoPE | 424 | 1.250474 ms |
| solver finalization | 92 | 0.450616 ms |
| combined | — | 13.462812 ms |

The split was vision `3.498481 ms`, step 0 `3.475274 ms`, steps 1--9 the
remaining action-transformer surface, and solver `0.450616 ms`.
`preintegration-source-projection.md` records source, exact kernel ids/names,
stage/layer reachability, shapes/strides/dtypes, producer/consumer, alias and
ownership constraints, traffic, and accepted-path subsumption.

Every postfix attention/MLP seam had the exact six-kernel sequence:

```text
BF16 add -> full-buffer fill -> BF16/FP32 conversion
         -> FP32 RMS reduction/scale -> FP32/BF16 conversion -> scatter copy
```

Across 648 postfix seams it cost `8.948730 ms` and approximately
`1,114,816 B/seam`. The candidate requires approximately `266,240 B/seam`.
An exact-shape, graph-captured pre-integration probe measured 648 fused calls
at `1.412192 ms` (`2.179309 us/call`), was bit-exact for the residual and
inactive tail, and had zero max-abs error at hidden 1024. Conservative
postfix-only projection was therefore `7.536538 ms`, above both razors before
any product-source optimization edit.

### 3. Hypotheses and bounded candidates

| candidate | decision | evidence / mechanism |
|---|---|---|
| P3-C1 residual + next RMSNorm | **KEPT / WIN** | dependency-closed 8.948730 ms postfix scope; removes full-width round trips; exact probe and final gate/paired e2e green |
| Q/K norm + M-RoPE | **NOT APPLICABLE** | the accepted fixed QKV action path contains M-RoPE but no separate Q/K normalization; reachable action RoPE is only 0.990704 ms |
| standalone activation / multiply | **NOT REOPENED** | D4 already projected only ~1.799 ms and source inspection found no graph-capturable GEMM epilogue seam; its adjacent residual is covered without overlap by C1 |
| solver / final action composition | **REJECTED PRE-INTEGRATION** | total solver surface is 0.450616 ms and it is not an adjacent consumer of C1 |

The six recipe outcomes are structured in front matter. In particular,
`residual-add-norm-fusion` held only after widening its unit from an isolated
add+norm launch collapse to the actual fixed expert scatter/add/convert/norm
roundtrip; `native-fragment-reachability-gates-fuse` correctly closed the
unreachable Q/K proposal.

### 4. Implementation and low-level evidence

The new candidate-only extension is built/loaded before capture. Replay
contains no host read, allocation, compilation, synchronization, or pointer
refresh. Source SHA-256 values and the exact benchmarked binary hash are in
`paired-pointwise-ab.json`; the binary is
`f2839d263f4ba3e047b00ad65a684210974e366914f33ebd61d02b486ab510df`.

Final ptxas / cubin resources:

```text
registers/thread       32
static shared          128 B (1,152 B including driver allocation)
stack/local            0 B
spill loads/stores     0 / 0
barriers               1
theoretical occupancy  100%
exact-shape waves/SM   0.01
```

Final static SASS classes:

```text
SHFL 15  BAR 2  MUFU 4  F2FP 16
LDG 20   STG 4  LDS 2   STS 2
LDL 0    STL 0
IMAD 61  IADD3 14  ISETP 16  BRA 23  MOV 24  PLOP3 4
```

Targeted exact-shape NCU reports:

| metric | six-kernel baseline | fused candidate |
|---|---:|---:|
| executed instructions | 178,592 | 19,968 |
| executed global loads | 4,352 | 1,280 |
| executed global stores | 2,976 | 256 |
| executed shared loads / stores | 224 / 224 | 96 / 96 |
| executed local loads / stores | 0 / 0 | 0 / 0 |

The candidate NCU launch is 32 blocks x 64 threads for the postfix shape,
32 registers/thread, 2.80% achieved occupancy, 24.52 GB/s reported memory
throughput, and zero local/shared spilling requests. Its low achieved
occupancy is the expected 0.01-wave tiny-grid regime, not register pressure.
NCU replay duration is intentionally not compared across the multi-pass
reports; the aggregate graph and paired endpoint are the timing authority.

### 5. Judge

Final-source correctness:

```text
candidate faithful gate  PASS  rel_l2=2.235043e-03
                               cosine=0.999997497
                               max_abs=5.852163e-03
negative control         PASS  broken_rel_l2=2.172822e-01
                               broken_cosine=0.978198886
kill-switch faithful     PASS  rel_l2=2.646992e-03
                               cosine=0.999996543
CPU smoke                PASS
```

Final-source paired order and raw samples:

```text
order = off,on,on,off,on,off,off,on,off,on
off   = [61.852306, 61.299195, 61.957007, 61.866306, 61.732691]
on    = [52.111152, 52.589817, 52.636990, 52.009424, 52.739658]
range off = [61.299195, 61.957007]
range on  = [52.009424, 52.739658]
```

The graph causal diff confirms real deletion:

| metric | off | on | delta |
|---|---:|---:|---:|
| top-level graph launches | 2 | 2 | 0 |
| graph children | 14,624 | 10,448 | -4,176 |
| graph-child busy | 53.247880 ms | 43.299654 ms | -9.948226 ms |
| all kernels | 14,664 | 10,488 | -4,176 |
| total GPU busy | 53.380104 ms | 43.430949 ms | -9.949155 ms |
| outside-graph kernels | 40 | 40 | 0 |
| outside-graph busy | 0.132224 ms | 0.131295 ms | -0.000929 ms |
| fused kernels | 0 | 792 / 2.327261 ms | +792 |

BF16 direct-copy count fell `4,879 -> 3,367` and fill count
`1,567 -> 847`; cat/gather counts stayed effectively fixed. Work was not
moved outside the graph.

## Recipe draft and remaining surface

`recipes/walloss-b200-pointwise-portfolio.md` records the general lesson:
under a graph, admit residual+norm fusion only when the complete expert
materialization roundtrip and alias contract are proven. The manager should
curate this draft and run `scripts/bench_progress.sh --omoe-only --note
walloss05-b200-pointwise-portfolio-p3` on the shared host after independent
verification.

The retained graph still has `10,448` children / `43.299654 ms` child busy.
Remaining P3 named work is no longer a registered autonomous direction here;
the largest obvious activation bucket lacks a legal producer epilogue seam,
and M-RoPE/solver are individually below the 5% floor. Any follow-on must be
re-measured against this new tip and dispatched by the persistent manager.

## Worker claim vs supervisor authority

Worker claim: `TESTED_WIN`, default-on, with final smoke/gate/control/rollback
and paired endpoint green. The deterministic supervisor still owns oracle
guard, fresh smoke/gate/control, merge policy, `bench_progress`, and the
independent before/after acceptance numbers. No worker measurement modifies
the oracle, gate, harness, benchmark, external Wall-X, or stock packages.

TASK-DONE walloss05-b200-pointwise-portfolio-p3

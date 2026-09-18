---
slug: walloss05-b200-layout-glue-delete-fuse-p2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 64.19056700542569
metric_after: 60.49170787446201
metric_direction: lower
sla_target:
cell: walloss05-b200-ptx-sass-operator-optimization
metric_level: L2
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;native-elementwise-256bit-vectorization=NOT_APPLICABLE;kvstore-scatter-standalone-c-abi=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: p2-fixed-index-kv-layout-glue
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Cold-certified postfix identity routing deletes 2,610 dependency-ordered layout-glue children and saves 3.698859 ms (5.762309%) paired e2e without changing surviving kernel SASS or correctness.
direction_evidence: RESULT.md,runs/walloss05-b200-layout-glue-delete-fuse-p2/paired-layout-glue-ab.json,runs/walloss05-b200-layout-glue-delete-fuse-p2/acceptance-summary.md,runs/walloss05-b200-layout-glue-delete-fuse-p2/source-boundaries-and-cards.md
direction_reopen_trigger:
summary: Default-on certified identity views replace repeated postfix fill/gather materializations, clearing the P2 e2e bar with gate/control PASS.
---

# P2 fixed-index layout-glue deletion

## Outcome

**WIN.** The accepted default-on specialization recognizes the cold-certified
postfix layout—expert 0 empty, expert 1 owning the complete 32-token interval—
and:

- returns aliases for the identity expert permute/unpermute;
- keeps the packed QKV projection alive and sends its Q/K/V split views to the
  existing consumers;
- preserves the generic two-expert materialization path behind
  `ANE_WALLOSS_LAYOUT_GLUE=0`.

Final-source same-process paired latency improved:

```text
candidate off median  64.190567 ms
candidate on median   60.491708 ms
saving                 3.698859 ms
saving                 5.762309%
registered bar         3.284921 ms
```

Both A/B outputs were bitwise equal. The candidate-specific end-to-end gate and
negative control passed, as did the frozen configured commands and the
candidate-off kill switch.

## Five-step decision record

### 1. Memory

Task and target:

```text
task base       8aceffc9
model           x-square-robot/wall-oss-0.5 @ b7dc23a82dbf70a65859c9fdd596703234597028
checkpoint      $HOME/walloss/models/wall-oss-0.5
Wall-X         $HOME/walloss/wall-x-prepared-padding-r11
Wall-X commit  334c872832e3a10332054b6044b8a7127194f68e
environment     $HOME/walloss/conda-envs/wallx
GPU lease       CUDA_VISIBLE_DEVICES=0, NVIDIA B200 sm_100
selector        fixed_index_flat_outer_vision_graph_prepared
```

I read the repository philosophy/agent rules, campaign objective/plan, archived
P1 result and its causal census/exact-name/child/NCU/SASS/provenance artifacts,
the D2/D4/D5 results, the optimization-potential document, all five registered
recipes, and the CUDA PTX/SASS optimization instructions. The task-referenced
`manager-evidence/p1-verified-synthesis.md` is absent from this checkout; the
archived P1 raw evidence and `RESULT.md` were used as the authoritative
replacement rather than inventing a synthesis.

P1 established a 65.698424 ms accepted baseline and a 3.284921 ms win bar.
Its action graph contained 16,163 children / 49.582480 ms. Layout/copy/glue
accounted for 10,948 children / 26.182374 ms; the leading BF16 direct-copy
kernel was only 0.03 waves/SM, 6.15% achieved occupancy, 1.603% peak memory
throughput, spill-free, and about 60.1% long-scoreboard stalled. That ruled out
isolated bandwidth or instruction tuning.

### 2. Evidence

Before product-source edits, a capture-time `TorchDispatchMode` probe observed
5,037 targeted operations and attributed every one of the nine postfix steps
to source. The pre-registered source table is
`runs/walloss05-b200-layout-glue-delete-fuse-p2/source-boundaries-and-cards.md`;
the raw capture is `source-reachability-capture.json`.

The dependency-closed candidate boundary was:

| source boundary | repeated children | P1 busy | conservative credit |
|---|---:|---:|---:|
| identity `_fixed_permute` / `_fixed_unpermute` | 1,305 long-index gathers | 2.257921 ms | 2.257921 ms |
| Q/K/V zero-buffer creation | 972 BF16 fills | 1.178128 ms | 1.178128 ms |
| Q/K/V slice writes | 972 BF16 copies | 2.754137 ms | 0 ms |
| total admitted deletion | 2,277 | 3.436049 ms | 3.436049 ms |

The direct-copy family received zero projection credit because the existing
downstream `.contiguous()` consumers replace those slice materializations.
The conservative 3.436049 ms deletion projection exceeded the full bar by only
0.151128 ms, so the paired e2e result—not family time—remained decisive.

K/V cats (648 / 2.378140 ms), o-projection fill/copies, and fixed Euler writes
were mapped but deferred: none formed a separately certified dependency-closed
boundary above the bar.

### 3. Hypothesis

The postfix action graph is paying generic two-expert routing costs even though
its admitted layout is an identity permutation. If the packed QKV producer
remains alive through its consumer views and aliasing is enabled only for that
cold-certified identity, the graph should delete fills/gathers without adding
a compensating cat, graph refresh, host read, new binary, or numerical change.

Pre-registered signals:

- at least 972 fill and 1,305 gather children disappear;
- surviving copy SASS, resources, and NCU bottleneck remain unchanged;
- cat count and outside-graph work do not grow;
- A/B outputs are bitwise equal;
- candidate-specific gate/control pass;
- paired synchronized e2e saves at least 3.284921 ms.

### 4. Try

One of the allowed three candidates was attempted; it cleared the bar, so no
second source candidate was integrated.

Implementation:

- `vendor/walloss_fixed_index/layout_glue.py` contains the kill switch and
  fail-closed immutable-metadata predicate;
- `_fixed_permute` and `_fixed_unpermute` return their input alias only for the
  certified identity;
- postfix `_fixed_attention_forward` directly consumes the active expert's
  packed QKV split views, while all other layouts retain the original generic
  zero/copy/gather implementation;
- prepared-input attestation pins both modified fixed-index sources plus the
  dispatched TASK/contract hashes;
- CPU tests cover the flag, identity aliases, mixed-layout fallback, and
  bitwise attention equivalence.

No package was installed or upgraded. No stock `site-packages`, external
Wall-X source, model checkpoint, oracle, gate, benchmark, or profile semantics
were modified.

### 5. Judge

#### Same-process paired A/B

Two arm-specific accepted vision/action/prepared graph sets were captured
around one model load. Each arm had two warmups; five samples per arm were
interleaved in the registered order:

```text
order = off,on,on,off,on,off,off,on,off,on

off_ms =
  64.840212, 66.496023, 64.190567, 63.609201, 64.024876
  median 64.190567, range 63.609201..66.496023

on_ms =
  59.810192, 61.310089, 62.350457, 59.692033, 60.491708
  median 60.491708, range 59.692033..62.350457

delta = -3.698859 ms / -5.762309%
```

The paired normalized actions and final actions were bitwise equal. The exact
configured candidate benchmark independently recorded 60.251035 ms median of
five; the paired measurement is the latency authority because it interleaves
hot off/on graphs in one process.

#### Graph-child census

| measurement | off | on | delta |
|---|---:|---:|---:|
| graph children | 17,234 | 14,624 | -2,610 |
| graph-child busy | 57.514198 ms | 53.304840 ms | -4.209358 ms |
| all kernels | 17,274 | 14,664 | -2,610 |
| outside-graph children | 40 | 40 | 0 |
| outside-graph busy | 0.130975 ms | 0.130941 ms | noise |
| BF16 fill | 2,539 / 3.216191 ms | 1,567 / 2.038779 ms | -972 / -1.177412 ms |
| long-index gather | 1,472 / 2.609434 ms | 158 / 0.336608 ms | -1,314 / -2.272826 ms |
| BF16 cat | 648 / 2.380796 ms | 648 / 2.379018 ms | unchanged |

The extra nine gather deletions beyond the 1,305 projection are attributable
to the outer postfix identity boundary captured once per update. The unchanged
cat and outside-graph counts show that work was not moved to another kernel or
out of the graph.

#### SASS, ptxas, and NCU

No CUDA source or binary was added. Exact runtime hashes include:

```text
fixed-index source  a6d918e953404a9d155374b00d5d01a11d91df008e6b0b24680a5f80a26e7609
layout-glue source  52719aea0da6ea2e8b6005377303ea2f910d9f739062d2d4fa59600c90622683
prepared executor   f060f13d933ed2287784d7552176fe0dd053df089983d0d09200bc0c08df2583
libtorch_cuda.so    20c7eb59edf0340103aa68e8ff025f5b83441eeb5d4a44d3eaed745f02ad350f
Wall-X CUDA ext     d1309f74e7d5be29477355ab3aac6b732551475db71f7a94c361bb56f9997e14
FlashAttention-2    b39ac66277a825120335991e0a9d2e18ffe12512b1db3a5f468781dc0ad1e338
```

Because the surviving PyTorch kernel binary is identical, final SASS and ptxas
resources are unchanged. P1's exact direct-copy slice remains 1,272
instructions: IMAD 417, LDCU 294, IADD3 114, ISETP 104, BRA 100, SHF 100,
LDG 4, STG 4; there are no new LDL/STL, movement, predicate, barrier, stack,
local-memory, or spill instructions. The prebuilt binary exposes no ptxas
build log, so NCU is the launch-resource authority.

Targeted NCU before/after on the exact surviving
`elementwise_kernel<128,4,...BFloat16>` specialization:

| metric | P1 before | P2 on |
|---|---:|---:|
| duration | 7.200 us | 6.816 us |
| grid / block | 64 / 128 | 64 / 128 |
| waves per SM | 0.027027 | 0.027027 |
| registers per thread | 20 | 20 |
| driver shared memory | 1,024 B | 1,024 B |
| achieved occupancy | 6.152% | 6.336% |
| SM throughput | 0.513% | 0.525% |
| memory throughput | 1.603% | 1.691% |
| DRAM read throughput | 0.161% | 0.170% |
| long-scoreboard cycles/issue | 19.745 | 19.303 |
| global LD/ST instructions | 1,024 / 1,024 | 1,024 / 1,024 |
| local LD/ST instructions | 0 / 0 | 0 / 0 |

The geometry, resources, instruction counts, and binary are identical; the
single-profile duration difference is noise. The NCU skill therefore directed
the implementation and conclusion toward source-level deletion, not kernel
body tuning. The self-contained report is
`profile/walloss05-b200-layout-glue-p2-on-direct-copy/REPORT.md`.

#### Correctness and safety

| check | result |
|---|---|
| final CPU smoke | SMOKE PASS |
| focused fixed-index/layout suite | 46 passed, 2 skipped |
| frozen configured gate | GATE PASS; rel-L2 `7.173054e-04`, cosine `0.999999762`; configured path `fused_rmsnorm` |
| frozen configured negative control | CONTROL PASS; broken rel-L2 `2.172822e-01` |
| candidate-specific layout-glue-on gate | GATE PASS; rel-L2 `2.646992e-03`, cosine `0.999996543`, max-abs `6.350160e-03` |
| candidate-specific negative control | CONTROL PASS; broken rel-L2 `2.172822e-01` |
| candidate-specific kill-switch gate | GATE PASS; same rel-L2/cosine as candidate-on |
| same-process off/on action tensors | bitwise equal |

The frozen guard command does not select this task's benchmark variant by
default, so the stricter candidate-specific gate/control were run in addition
to—not instead of—the exact frozen commands.

## Variant verdict

`is_single_expert_identity` retains the required one-block verdict:

```text
VERDICT — MERGED: the certified-identity view path saved paired e2e
64.867984 -> 60.992968 ms (5.973696%) with bitwise-equal A/B outputs and
the candidate-specific gate PASS.
```

That docstring records the first deciding paired run; the final-source repeat
above conservatively revalidated the WIN at 5.762309%.

## Recipe findings

| consulted recipe | outcome | concrete effect on this run |
|---|---|---|
| `kv-write-fusion-combined-buffer` | HELD | The winning move keeps the already-combined QKV producer alive and uses safe split views; the adjacent prefix/postfix K/V cat was not claimed without a matching ownership proof. |
| `native-elementwise-256bit-vectorization` | NOT_APPLICABLE | NCU reconfirmed the retained copy is tiny-grid/latency limited at ~1.6% memory throughput, not a large aligned bandwidth/request-bound movement. |
| `kvstore-scatter-standalone-c-abi` | NOT_APPLICABLE | This action-graph boundary is generic fill/gather layout glue, not a standalone reachable KV scatter; no native C ABI was justified. |
| `native-fragment-reachability-gates-fuse` | HELD | Capture-time source attribution—not flag state—proved the nine-step/36-layer postfix reachability before code was written and prevented work on unrelated fragments. |
| `fixed-contract-vla-megagraph-ladder` | HELD | The change deepens inside the already accepted fixed-address action graph and retains its two accepted graph launches instead of reopening whole-call capture. |

The general lesson is recorded as
`recipes/walloss-b200-layout-glue-tiny-grid.md`: certify identity during cold
admission, delete dependency-ordered layout round trips with producer views,
and use NCU to distinguish tiny-grid launch deletion from bandwidth tuning.

## Remaining measured surface

This worker did not self-dispatch follow-ons. The source table preserves two
manager-visible, unattempted surfaces: the 648 K/V cats / 2.378140 ms and the
o-projection/gated-residual fill/copy boundary. Each requires a new ownership
or fusion proof and a fresh full-bar projection before dispatch.

After independent verification/merge, the orchestrator should run the shared
progress hook required by the repository policy:

```text
scripts/bench_progress.sh --omoe-only --note walloss05-b200-layout-glue-delete-fuse-p2
```

It is intentionally left to the main-owning orchestrator because that command
updates `docs/progress.jsonl` and `docs/PROGRESS.md`, which are not worker-owned
paths and benchmark the repository-wide Qwen progress ladder rather than this
Wall-OSS task metric.

TASK-DONE walloss05-b200-layout-glue-delete-fuse-p2

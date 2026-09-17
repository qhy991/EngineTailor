---
slug: walloss05-b200-native-gqa-fa2-audit-p5
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 52.637793123722076
metric_after: 52.637793123722076
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-ptx-sass-operator-optimization
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-native-gqa-fixed-attention=HELD;attn-backend-gputime-under-graph=HELD;sdpa-layout-dispatch=HELD;attention-decode-kernel-swap=DID_NOT_HOLD
direction_id: p5-native-gqa-fa2-instruction-audit
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact real-tensor B200 evidence closes current P5 implementation admission: the strongest coherent split resource mechanism projects 1.871524 ms, perfect split deletion reaches only 2.330964 ms versus the fresh 2.631890 ms five-percent bar, and every available replacement backend is slower or unavailable.
direction_evidence: RESULT.md,runs/walloss05-b200-native-gqa-fa2-audit-p5/bench-fa2-current-tip.json
direction_reopen_trigger: Reopen only when a pinned importable graph-capturable native-GQA backend or vendorable FA source exposes split/combine control and a real full+postfix tensor graph benchmark projects more than 2.631890 ms savings while preserving BF16, both bottom-right causal masks, and the two-graph topology.
summary: Exact real-tensor NCU/SASS and graph-time evidence yields TESTED_STOP for the current native-GQA FA2 split/combine frontier.
---

# P5 native-GQA FA2 split/combine audit

## Outcome

**STOP, measurement-only.** No performance candidate was implemented and no
default path changed. The fresh accepted-tip benchmark is:

```text
samples_ms = 53.911443, 53.054164, 52.637793, 52.169049, 52.358211
median_ms  = 52.637793
5pct_bar   = 2.631890 ms
```

The accepted action attention bucket is `4.207250 ms` / `7.992831%`, requiring
a `62.556056%` reduction or `2.670659x` weighted speedup to clear the bar.
Fresh exact-shape NCU/SASS, graph replay, source reachability, and backend
measurements identify no independent mechanism that does so.

The only tracked change is the fail-closed prepared-input attestation update
from the prior task/contract hashes to this task's immutable hashes. It changes
no model, oracle, gate, benchmark, profiler, or candidate semantics.

## Five-step decision record

### 1. Memory

Task and target:

```text
task base            ac347b6e4b8b120c5bfe1c8144e5bfeae255c5ac
TASK.md sha256       e56af6571ab871a5b7e721bb1d16e7904b6c053886e03cd25460059e6670883e
contract sha256      8175d3416d29fab23948756b7fec69ba9e73f61d5b28c101bb078949223ee861
checkpoint revision  b7dc23a82dbf70a65859c9fdd596703234597028
Wall-X commit        334c872832e3a10332054b6044b8a7127194f68e
GPU lease            CUDA_VISIBLE_DEVICES=0, NVIDIA B200 sm_100, 148 SMs
runtime              Python 3.10.20, Torch 2.10.0+cu128, CUDA 12.8
NCU                  2026.1.1.0
FlashAttention       2.8.3
```

The exact FA2 binary hashes to
`b39ac66277a825120335991e0a9d2e18ffe12512b1db3a5f468781dc0ad1e338`.
The accepted switches remained native GQA, layout glue, and pointwise
portfolio on, with rejected M32 GEMM off.

Prior evidence admitted only a measured split/combine deletion, wrong
small-shape dispatch, or source-reachable backend above the fresh bar. Ordinary
instruction tuning was already closed.

Consulted recipes:

| recipe | outcome | concrete effect |
|---|---|---|
| `walloss-native-gqa-fixed-attention` | HELD | Required real accepted BTHD Q/K/V and both bottom-right causal masks; preserved Hq/Hkv `16/2` and graph capture. |
| `attn-backend-gputime-under-graph` | HELD | Required CUDA-event graph timing plus action-trace busy; NCU replay wall time and eager timing were excluded from projection. |
| `sdpa-layout-dispatch` | HELD | Forced Torch flash, efficient, cuDNN, and math backends instead of assuming default dispatch. |
| `attention-decode-kernel-swap` | DID_NOT_HOLD | This is a fixed full/postfix action graph, not dynamic decode; FA2 is capturable and attention is 7.99%, not its ~2% decode regime. |

### 2. Evidence

Final guardrails:

```text
python -m omoe.smoke                         PASS
python -m omoe.gate_walloss                  PASS
  rel_l2=2.235043e-03 cosine=0.999997497 max_abs=5.852163e-03
python -m omoe.gate_walloss --negative-control
                                                CONTROL PASS
  broken_rel_l2=2.172822e-01 broken_cosine=0.978198886
```

The initial gate stopped before model execution because the prepared-input
guard still pinned an earlier task and contract. Updating only those two hashes
made smoke/gate/control/benchmark green.

Fresh action-graph attention:

| dispatch | calls | busy ms | median us | launch |
|---|---:|---:|---:|---|
| full split | 36 | 0.534043 | 14.8475 | `10x3x16`, 1.6216 waves/SM |
| full combine L4/L2 | 36 | 0.351647 | 9.7280 | `2552`, 1.4369 waves/SM |
| postfix split | 324 | 1.796921 | 5.5680 | `1x5x16`, 0.2703 waves/SM |
| postfix combine L4/L3 | 324 | 1.524639 | 4.7360 | `128`, 0.0721 waves/SM |

All 720 attention launches are action-graph children. Full is
Q `(1,638,16,128)` with K/V `(1,638,2,128)`; postfix is
Q `(1,32,16,128)` with the same K/V length 638. Every one of 36 layers maps to
its exact qkv/o-projection weights. No residual attention kernel is present.

Captured representatives hash to:

```text
real_full.pt     363a26065ea5f2a0ff7c90a6729301a5e71f49bb306b51402f74a12f1a6ccf4b
real_postfix.pt  6d754fd0b15495ccf675021625ef13938a6827255fb364b1ad8c0cc2d14a734a
```

Both eager and graph replay are bit-identical to accepted outputs. Empty-graph
controls are `0.009216 ms` full and `0.008720 ms` postfix.

Exactly eight NCU reports were collected: one full plus one source report for
each distinct full/postfix split/combine dispatch, with exact family regex and
`-c 1`. There were no NCU retries. All were parsed with `ncu_report`; full
metrics, structured rules, PM instance arrays, `--page details`, per-PC SASS,
and source pages are preserved under `profile/walloss-native-gqa-fa2-p5/`.

The prebuilt binary exposes no lineinfo or PTX correlation, so source mappings
are unavailable. Per-PC SASS/stalls are preserved for 418 full-split, 124
postfix-split, 208 full-combine, and 93 postfix-combine sampled PCs.

Six-dimension summary:

- full/postfix split use 255 registers/thread and 82,944 B shared/block, limit
  two blocks/SM, achieve 11.097% / 6.223% occupancy, and have zero local spills;
- postfix split and combine are tiny-grid/tail launches with idle SMs;
- split uses tensor cores (35.215% full, 21.456% postfix); combine uses none;
- split aggregate stalls are wait/short-scoreboard; combine is long-scoreboard;
- PM arrays contain 204–395 instances but all kernels are sub-20-us, so PM is
  labeled low-confidence and used only directionally;
- memory throughput is 29.067% / 9.855% split and 14.725% / 1.847% combine,
  with zero local load/store instructions or sectors.

### 3. Hypothesis

The bounded hypothesis was that exact real-tensor evidence might expose one of:

1. a split/combine deletion above the fresh bar;
2. a wrong small-shape dispatch policy with a coherent rule-level saving;
3. an available source backend that preserves native GQA, BF16, both
   bottom-right causal masks, and the two captured graphs.

The census confirms meaningful attention headroom, but its absolute size makes
the bar binding. The NCU diagnosis finds resource and tiny-grid latency, not a
spilling or bandwidth-roof defect.

### 4. Try

No implementation was allowed or attempted. The measurement work was:

1. qualified smoke, faithful gate, negative control, and exact five-repeat
   benchmark;
2. refreshed the action graph and attributed every attention child;
3. captured accepted full/postfix tensors, masks, strides, weights, and outputs;
4. validated eager and CUDA Graph real-tensor replay;
5. collected the bounded eight-report NCU matrix;
6. parsed all reports through `ncu_report`, including PM and per-PC SASS;
7. audited FA2 source/binary seams and available library backends;
8. projected every NCU rule independently through exact calls and busy time.

Fresh graph-event backend medians:

| route | full ms | postfix ms | result |
|---|---:|---:|---|
| FA2 native GQA | 0.029616 | 0.014992 | accepted |
| Torch default | 0.205824 | 0.076976 | projected `26.426303 ms` regression |
| Torch math | 0.206368 | 0.074672 | projected `25.699393 ms` regression |
| Torch cuDNN | 0.105808 | 0.034768 | projected `9.150336 ms` regression |
| Torch flash | — | — | rejects mask/unequal GQA heads |
| Torch efficient | — | — | no available kernel |

The installed FA2 dense signature has no split-policy knob and the package has
no CUDA/C++ source or headers. `flash_attn.cute` source is installed but import
fails with `No module named 'cutlass'`; FlashInfer/CUTLASS/CuTe are absent. No
package was installed, upgraded, copied, or mutated.

### 5. Judge

| mechanism | projected saving | e2e | judgment |
|---|---:|---:|---|
| strongest single NCU rule | 1.680241 ms | 3.192081% | diagnostic-only; below bars |
| split resource relief across both shapes | 1.871524 ms | 3.555476% | strongest coherent mechanism; below bars |
| combine issue-slot relief | 1.566881 ms | 2.976723% | below bars |
| perfect combine deletion | 1.876286 ms | 3.564523% | below bars |
| perfect split deletion | 2.330964 ms | 4.428309% | below 5% bar |
| impossible all-attention deletion | 4.207250 ms | 7.992831% | not semantics-preserving |

The two postfix low-utilization percentages would numerically sum to
`3.171449 ms`, but that is explicitly invalid: low utilization is not an
independent mechanism, and overlapping NCU ceilings cannot admit work.

Therefore P5 is **TESTED_STOP / MEASURED_STOP**. Reopen only with a pinned,
importable, graph-capturable native-GQA backend or vendorable FA source that
exposes split/combine control and whose real full+postfix graph benchmark
projects more than `2.631890 ms` savings under the full semantic contract.

## Variant disposition

No runtime variant was added or removed. The existing accepted
`flash_attn_causal` native-GQA route remains default-on under the fixed selector;
the existing rollback remains unchanged. Because this task implemented no
candidate, there is no new `VERDICT` docstring.

The complete report is
`profile/walloss-native-gqa-fa2-p5/REPORT.md`; machine-readable evidence is
under its `analysis/`, `reports/`, and `harness/` subdirectories.

TASK-DONE walloss05-b200-native-gqa-fa2-audit-p5

---
slug: prefill-fp8-preset-consumer-r1
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 10643.4
metric_after: 11203.6
metric_direction: higher
sla_target: 13362.7
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-layer-mask-razor-recovery=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=HELD;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;prefill-fp8-onecopy-decode-reuse-drop-bf16=HELD
direction_id: close-sgl-fp8-pp-preset-consumer
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The no-override explicit-fp8 preset selects exact C13, gates 127/128, and improves paired PP@4k over explicit C7 by 5.26% and 5.54%; all three lower-half residual compositions fail at 125/128.
direction_evidence: RESULT.md,runs/prefill-fp8-preset-consumer-r1/gate_final_committed.log,runs/prefill-fp8-preset-consumer-r1/board_a_forward_1_c7.log,runs/prefill-fp8-preset-consumer-r1/board_a_forward_2_preset.log,runs/prefill-fp8-preset-consumer-r1/board_a_reverse_1_preset.log,runs/prefill-fp8-preset-consumer-r1/board_a_reverse_2_c7.log
direction_reopen_trigger:
summary: Explicit ANE_QWEN35_PREFILL_GEMM=fp8 now consumes exact C13 by default, passes at 127/128, and clears the paired C7 PP@4k bar in both orderings; the bounded residual is correctness-closed.
---

# RESULT — consume C13 into the explicit-fp8 preset

## Outcome

**WIN/default_on=true for the explicit-fp8 board.** With only:

```bash
ANE_QWEN35_PREFILL_GEMM=fp8 \
ANE_FP8_GEMM=rowwise
```

the model now selects the verified C13 composition:

```text
roles = mlp_gate_up,gdn_out,gdn_qkv,mlp_down
mlp_gate_up layers = 0-14,16-23
mlp_down layers = 12-23
```

The final committed preset gates **127/128 = 99.2%**, passes the Paris probe,
and improves PP@4k over explicit C7 in both paired orderings:

- **10643.4 -> 11203.6 prompt tok/s = +5.26%**
- **10766.8 -> 11363.4 prompt tok/s = +5.54%**

The global BF16 default remains BF16. Existing role and mask environment
variables remain authoritative. The documented rollback
`ANE_QWEN35_PREFILL_FP8_PRESET=legacy` restores the former explicit-fp8
single-role/all-layer policy (`mlp_gate_up`, all 24 layers); `auto` also keeps
that legacy policy.

Environment: conda `ane`, torch 2.13.0+cu130, RTX 5070 Laptop 8GB WSL2
`sm_120`, model snapshot `15852e8c16360a2fea060d615a32b45270f8a8fc`,
and only leased `CUDA_VISIBLE_DEVICES=0`. GPU commands used
`flock /tmp/ane-rtx5070-gpu.lock`.

## Five-step decision protocol

### 1. Memory

All four declared recipes and `EXPERIENCE.md` were consulted before editing:

- `prefill-fp8-role-layer-mask-razor-recovery` = **HELD**. Exact role-local
  masks recover the numerics razor; exact compositions still require gating.
- `prefill-fp8-role-widen-unblocked-by-triton-actquant` = **HELD**. The
  post-C6 rowwise FP8 path remains faster for `mlp_down` at M=4096.
- `fp8-b1-stage1-razor-rejects-faithful-fusion` = **HELD**. The B=1
  teacher-forced razor rejects small but faithful perturbations, so no failed
  residual mask was promoted.
- `prefill-fp8-onecopy-decode-reuse-drop-bf16` = **HELD**. It predicts
  residency work is PP-flat after low-memory prep; the task therefore did not
  reopen forbidden residency/decode work.

### 2. Evidence

The archived named-kernel attribution measured still-BF16 projection GEMMs at
**38.8% of omoe FP8-board GPU busy** before role widening. C7 then measured
`mlp.down` rowwise FP8 at **1.93-1.99x BF16** for M=4096, K=6144, N=2048.
The current-tip model-specific microbenchmark reconfirmed the mechanism:

| role/shape | BF16 | rowwise FP8 | speedup |
|---|---:|---:|---:|
| `mlp.down`, M4096 K6144 N2048 | 2.6340 ms | 1.5091 ms | **1.75x** |

C13 was independently verified on the same base at gate 127/128 and paired
PP@4k +5.35-5.86% over C7. This justified consuming the existing composition
instead of writing a new kernel.

### 3. Hypothesis

If explicit `ANE_QWEN35_PREFILL_GEMM=fp8` selects C13 only when no role/mask
override is present, then the no-override command will reproduce C13's
127/128 gate and at least +5% PP@4k over explicit C7 while leaving BF16 and
`auto` behavior unchanged.

The residual hypothesis was that one half of `mlp_down` layers 0-11 might
compose with C13 at >=98%; a wider mask would be retained only at >=5% over
C13 or Board B >=0.95x.

### 4. Try

The implementation changes only existing candidate selector helpers in
`omoe/model_qwen35.py`; `Qwen35.__init__`, module/class data bindings, the
eager oracle, gate, harness, and benchmark remain identical to the dispatch
base under the strict oracle guard.

Deterministic selector checks proved:

- no-override explicit FP8 = exact C13 roles and masks;
- explicit C7 and arbitrary existing role/mask overrides remain authoritative;
- `ANE_QWEN35_PREFILL_FP8_PRESET=legacy` restores the old policy;
- `auto` remains legacy and the global no-env backend remains BF16.

The three registered residual candidates were:

| exact `mlp_down` mask composed with C13 | gate | verdict |
|---|---:|---|
| `0-23` | 125/128 | REJECTED |
| `0-5,12-23` | 125/128 | REJECTED |
| `6-23` | 125/128 | REJECTED |

All variants remain runnable through
`ANE_QWEN35_PREFILL_FP8_MLP_DOWN_LAYERS`. The single `VERDICT` docstring in
the preset selector records the kept C13 preset and all three rejected masks.

### 5. Judge

The integrated C13 preset is a **WIN**: exact default composition, faithful
gate, and both paired C7 orderings clear +5%. The residual is **STOP** because
all three budgeted compositions fail the configured gate; no performance test
can rehabilitate a correctness-red candidate. Since the residual did not move,
the TASK does not require a new unloaded SGLang Board B. The independently
verified C13 Board B remains 11315.5/14066.0 = **0.804x**, below 0.95x.

## Paired Board A — explicit C7 versus preset

Exact contract benchmark:

```bash
python -m omoe.bench_ollama_std \
  --engine omoe --omoe-engine graph --depths 4096 \
  --n-gen 64 --repeats 3 --warmup 1
```

| order | board | raw PP@4k prompt tok/s | median | gen tok/s |
|---|---|---|---:|---:|
| forward 1 | explicit C7 | 9786.7 / 10643.4 / 10969.3 | **10643.4** | 82.5 |
| forward 2 | no-override preset | 10276.2 / 11203.6 / 11577.1 | **11203.6** | 80.6 |
| reverse 1 | no-override preset | 10530.7 / 11363.4 / 11945.9 | **11363.4** | 82.3 |
| reverse 2 | explicit C7 | 10333.1 / 10766.8 / 11263.2 | **10766.8** | 82.8 |

Ratios are **+5.26%** and **+5.54%**. Gen changes are **-2.3%** and
**-0.6%**, both within the 3% guardrail.

## Preset identity pair — explicit C13 versus no-override preset

The contract's explicit-C13 pair was run in both orders:

| order | explicit C13 | preset | preset versus explicit |
|---|---:|---:|---:|
| forward | 11743.2 | 10986.5 | -6.4% |
| reverse | 11115.8 | 11554.8 | +3.95% |

The direction flips with run order; two-order averages are 11429.5 explicit
versus 11270.7 preset (**-1.4%**). Both commands are deterministically the same
roles/masks, so this identity pair measures the known 8GB board variance rather
than a composition difference.

## Acceptance and delivery

- Pre-edit, post-edit, and final smoke: **SMOKE PASS**.
- Strict oracle guard with warnings as errors: **PASS**.
- Final committed faithful gate: **127/128 = 99.2% PASS**, Paris PASS,
  graph decode 12.19 ms/tok median-of-5.
- Final negative control: broken kernel **110/128 = 85.9% REJECTED**,
  `CONTROL PASS`.
- BF16-default gate: **127/128 PASS**, Paris PASS; selector check confirms
  backend `bf16` and no FP8 preparation.
- Task contract strict validation: **PASS (v2)**.
- Worker-owned commits: `c6d4908`, `b57126c`; final source diff is only
  `omoe/model_qwen35.py`.
- `RESULT.md` and all `runs/**` evidence remain uncommitted for supervisor
  archival.

No new transferable mechanism was discovered beyond the existing exact-mask
and non-monotonic-razor recipes, so no duplicate recipe was added.

TASK-DONE prefill-fp8-preset-consumer-r1

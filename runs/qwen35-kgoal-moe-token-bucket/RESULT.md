---
slug: qwen35-kgoal-moe-token-bucket
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 762.333656
metric_after: 762.333656
metric_direction: higher
sla_target: 785.203666
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: moe-masked-grouped-gemm-block-m-by-expected-m=DID_NOT_HOLD;register-budget-requires-occupancy-limiter-match=NOT_APPLICABLE
direction_id: qwen35-kgoal-moe-token-bucket
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: FlashInfer 0.6.14 maps fixed-32768 and launch-known B16/B32 ceilings to the same buckets, fallback tactic -1, and identical SM100 cubins, so the tuning ceiling cannot change this checkpoint's fused-MoE latency.
direction_evidence: RESULT.md,runs/qwen35-kgoal-moe-token-bucket/tactic-probe.json,runs/qwen35-122b-a10b-fp8-b200-native-bringup/gate.json
direction_reopen_trigger:
summary: The launch-known token ceiling is retained default-OFF because the installed FlashInfer package has no matching tuned tactic and emits identical kernels for every tested ceiling.
---

# RESULT — Qwen3.5 FlashInfer fused-MoE token bucket

## Verdict

`STOP / TESTED_STOP / MEASURED_STOP`. The proposed token-ceiling policy cannot
change the installed FlashInfer execution for this checkpoint. It remains
available only behind `ANE_QWEN35_MOE_TOKEN_BUCKET=1`, default OFF, with a
32768 fallback for every non-decode, flattened, or out-of-contract shape.

Reopen only when FlashInfer ships a B200 tactic entry for the exact
`(E=256, H=3072, I=1024, topk=8, block-FP8)` signature, or its autotuner starts
using the ceiling in the fallback heuristic. A new package must then re-run the
same bucket/tactic/cubin audit before latency measurement.

## Five-step decision protocol

### 1. Memory

- Lease and visible device were both exactly physical GPU2. The only visible
  CUDA device was NVIDIA B200 SM100 UUID
  `df8b1d78-b06c-39a2-54f0-66b9fabf3a99`; initial free/total memory was
  190,834,475,008 / 191,490,555,904 bytes. GPU3 was never queried or used.
- Pre-edit and post-edit `python -m omoe.smoke` both printed `SMOKE PASS`.
- Vendor probe froze torch 2.11.0+cu130 and FlashInfer 0.6.14 from the pinned
  venv. No package, dependency, or site-package was modified.
- Consulted `moe-masked-grouped-gemm-block-m-by-expected-m`: `DID_NOT_HOLD`.
  Its general lesson to test the launch-shape bucket held, but its winning
  DeepGEMM BM32 mechanism does not transfer because this public FlashInfer
  path selected the same fallback cubins for every ceiling.
- Consulted `register-budget-requires-occupancy-limiter-match`:
  `NOT_APPLICABLE`. No cubin changed, so there is no candidate register delta
  or occupancy boundary to evaluate.

### 2. Evidence

The frozen Phase-0 result measured the routed MoE grouped core at
649.886732 ms per 128 B16 decode steps, 18.286% overlap-resolved device
exposure. Within its raw 770.404841 ms exposure, GEMM1 was 396.404985 ms,
GEMM2 223.396374 ms, activation 55.636005 ms, finalize 55.403359 ms, and
routing 39.564118 ms. This named the exact role before source work.

Package/source freeze:

| Artifact | SHA-256 |
|---|---|
| FlashInfer fused-MoE source manifest | `ba2198098bf2928b5f7952b2bd71cd6ec49b67cfa2c442af0c4c538f3bf1783b` |
| `fused_moe/core.py` | `65ebcdff6a2b5bd99abe942eb6680486c9d59f8ba081bee6818709125136bc4c` |
| `fused_moe/utils.py` | `e4033dd050fdf2efed43c9f4fb39f8d84585c095efffa0dd73d5046a181b8afd` |
| `autotuner.py` | `adaaabe452bc3a4d2aca72551d17093a0096aae761db73bfd3e643042420f692` |
| B200 tuning table | `53147a6d2cb269c6dd3f4dfe8076a6a4a7c0e1b9d86d57aedaeea7ac3bfc6107` |
| loaded fused-MoE extension | `c25e79f50136eadd825da25b1cc38e7dfe7a8b61d930a8fe653a31c3ec9b7930` |

The installed API says `tune_max_num_tokens` is the upper bound for tuning
buckets. The current SGLang source at `2a51dee179cb3ebde8cf54185017eba65217203a`
passes `next_power_of_2(a_q.shape[0])`. The short history note in
`runs/qwen35-kgoal-moe-token-bucket/model-pr-history-notes.md` records why
Qwen routing semantics and the checkpoint's floating 128x128 FP8 scale layout
were held fixed.

### 3. Hypothesis

If 32768 caused B16/B32 decode to use an oversized tuning profile, replacing it
with a launch-known power-of-two ceiling would select a different tactic/cubin
and reduce the 18.286%-exposure MoE role enough to plausibly approach the 3%
end-to-end SLA. Expected signal: a different tactic ID or kernel symbol first;
only then lower paired CUDA-event GEMM/activation/finalize/routing time.

### 4. Try and oracle table

The exact target signature was probed with the public block-FP8 API. The fixed
32768 baseline, launch-known row ceiling, and one conservative 64 ceiling were
interleaved at each row. The autotuner's cache-key contract is explicitly
synthesis-invariant: it depends on shapes, dtypes, and scalar runner arguments,
not routing values. Therefore the exact-shape tactic result is also the result
for frozen real routing; after it fired the task's `tactics unchanged` stop
condition, no routing-dependent latency sweep was legal or informative.

| Batch | fixed 32768 bucket/tactic | row ceiling bucket/tactic | ceiling 64 bucket/tactic | emitted GEMM cubins | Oracle winner |
|---:|---:|---:|---:|---|---|
| 16 | 16 / -1 | 16 / -1 | 16 / -1 | identical | none |
| 32 | 32 / -1 | 32 / -1 | 32 / -1 | identical | none |

All families emitted the same first GEMM, activation, second GEMM, finalize,
and batch-specific routing symbols. GEMM1 cubin/SASS hashes are
`05b3fd9b...ae93` / `b3ff29aa...c75`; GEMM2 hashes are
`403ce981...aa99` / `f9b3038c...e473`. Both report 128 registers, 0 local
bytes, and 0 stack bytes. Since the cubins did not change, there is no new
spill/local-memory risk and no candidate PTX/SASS resource delta. Full names,
hashes, and the machine-readable oracle table are in `tactic-probe.json`.

The focused API tests prove that the helper returns the smallest power-of-two
ceiling without understating rows, dispatches only from launch-known
`[B,1,H]` B16/B32 shapes, remains default OFF, and preserves 32768 for unknown
or non-decode shapes. All five tests pass under the pinned venv.

### 5. Judge

The task says to stop when tactics are unchanged. That condition is exact here:
the proposed argument changes neither mapped runtime bucket, tactic, nor cubin.
Consequently no role saving can exist, the perfect oracle has zero dispatchable
margin, and a one-model-load paired E2E benchmark was intentionally not run.
The unchanged Phase-0 default remains 762.333656 aggregate tok/s, below the
785.203666 SLA, with neither a default-path change nor a performance claim.

## Acceptance authority

Exact command:

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

Terminal authority: **`GATE PASS`** (artifact SHA-256
`3495800b0b0e05299a2cfacb34638121b5b8ce683c063f25d7ca762193363206`).

- Global teacher-forced top-1: 393/400 = 98.25%.
- B1/B16/B32: 15/16, 125/128, and 253/256.
- Paris probe contains `Paris`; negative control convicted at 4/8.
- B16/B32 real post-32768 graphs passed token, eager/graph state,
  restore, reset, distinct-row, and capacity checks.
- B16/B32 capacity margins: 39,555,773,952 / 23,451,383,296 bytes.

## Delivered source

- `omoe/backends/qwen35_moe.py`: default-OFF launch-known policy and explicit
  STOP/reopen verdict; the reference/oracle and gate are untouched.
- `tests/test_qwen35_moe_tuning.py`: dependency-free focused API coverage.
- No recipe was drafted: this run reverified existing bucket-selection and
  register-budget lessons but produced no new generalizable mechanism.

TASK-DONE qwen35-kgoal-moe-token-bucket

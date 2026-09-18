---
slug: walloss05-b200-native-gqa-ptx-sass-census-p1
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 65.69842412136495
metric_after: 65.69842412136495
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-ptx-sass-operator-optimization
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-native-gqa-fixed-attention=HELD;attn-backend-gputime-under-graph=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: p1-native-gqa-census
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Measurement-only P1 completed on the current native-GQA path: 99.517954% of graph-child busy time is classified, the exact benchmark median is 65.698424 ms, and the follow-on decision table admits P2/P3/P6 while closing standalone P4/P5 instruction-tuning candidates below the five-percent bar.
direction_evidence: RESULT.md,runs/walloss05-b200-native-gqa-ptx-sass-census-p1/bench-native-gqa-baseline.json,runs/walloss05-b200-native-gqa-ptx-sass-census-p1/p1-native-gqa-causal-census.json,runs/walloss05-b200-native-gqa-ptx-sass-census-p1/ncu-direct-copy/key_metrics_direct_copy_bf16.json,runs/walloss05-b200-native-gqa-ptx-sass-census-p1/artifacts/sass_instruction_mix.json,runs/walloss05-b200-native-gqa-ptx-sass-census-p1/provenance.md
direction_reopen_trigger: This P1 measurement frontier is complete; reopen only for a fresh current-tip census after a default-path change or runtime/toolchain change.
summary: STOP because no optimization was implemented; this run produced the calibrated native-GQA PTX/SASS/NCU census and follow-on operator decision table.
---

# P1 native-GQA PTX/SASS/NCU census

## Outcome

**STOP, measurement-only.** I did not implement a performance candidate. The
only source diff is a fail-closed prepared-input attestation update so the exact
benchmark variant accepts this P1 `TASK.md` and `.task-contract.json`; no model,
oracle, gate, benchmark, profile semantics, product path, vendor package, or
checkpoint file was changed.

Exact benchmark after the attestation update:

```text
samples_ms = 67.252083, 66.834517, 65.415511, 63.464178, 65.698424
median_ms  = 65.698424
5pct_bar   = 3.284921 ms
```

Faithful safety checks:

| check | result | evidence |
|---|---:|---|
| vendor probe | nonzero, missing `flashinfer`, `deep_gemm`, `sgl_kernel` | `runs/.../vendor-env.md` |
| `python -m omoe.smoke` before edit | PASS | `runs/.../smoke.log` |
| `python -m omoe.smoke` after attestation edit | PASS | `runs/.../smoke-after-attestation.log` |
| `python -m omoe.gate_walloss` | PASS | rel-L2 `7.173054e-04`, cosine `0.999999762` |
| `python -m omoe.gate_walloss --negative-control` | CONTROL PASS | broken rel-L2 `2.172822e-01` |
| exact benchmark | PASS | `runs/.../bench-native-gqa-baseline.json` |

## Five-step decision record

### 1. Memory

Task/provenance:

```text
repo head        0e9593c392ee505bc62e7c33d4734fe098a2ef31
task base        0e9593c392ee505bc62e7c33d4734fe098a2ef31
TASK.md          70b55cf5ae6a69b298794d46e2840a82f927e2e6d44cb4f9c14fde3326a132c0
.task-contract   41e18771ad66807178b05b0a20d5aa07f1f58e926a50567f2fb94589345d221b
GPU lease        CUDA_VISIBLE_DEVICES=0, NVIDIA B200 sm_100
Wall-X patch     334c872832e3a10332054b6044b8a7127194f68e
checkpoint       $HOME/walloss/models/wall-oss-0.5
runtime          Python 3.10.20, Torch 2.10.0+cu128, Triton 3.6.0, CUDA 12.8
```

Binary and checkpoint hashes are recorded in
`runs/walloss05-b200-native-gqa-ptx-sass-census-p1/provenance.md`. Exact binary
artifacts include `libtorch_cuda.so`, `flash_attn_2_cuda`, `libcublasLt.so.12`,
and Wall-X `_cuda_ext_bin`.

Consulted recipes:

| recipe | outcome | effect |
|---|---|---|
| `walloss-native-gqa-fixed-attention` | HELD | Current path is the accepted native-GQA FA2 path; measurement keeps the bottom-right causal contract. |
| `attn-backend-gputime-under-graph` | HELD | This census uses graph-child GPU time, not eager wall claims. |
| `fixed-contract-vla-megagraph-ladder` | HELD | Current work is inside the already accepted graph boundary ladder; P1 does not reopen whole-call graph capture. |

Prior accepted/rejected anchors:

```text
D2 native GQA WIN: 80.834248 -> 66.441925 ms, native-GQA default-on.
D4 SwiGLU STOP: standalone native action SiLU*mul projected 1.799424 ms saving, below bar.
D5 M32 GEMM STOP: exact M32 roles 7.261614 ms; 1.20x saves only 1.210269 ms.
```

### 2. Evidence

Fresh current native-GQA topology:

| region | child kernels | summed busy ms |
|---|---:|---:|
| all kernels | 17,274 | 57.625189 |
| CUDA graph children | 17,234 | 57.493511 |
| vision graph | 1,071 | 7.911031 |
| action graph | 16,163 | 49.582480 |
| outside graph | 40 | 0.131678 |

Classification coverage is `99.517954%` of graph-child busy time. Remaining
unresolved work is `159` children / `0.277145 ms`; all exact names are preserved
in `p1-child-classification.jsonl` and `p1-kernel-names.json`.

Category census:

| category | kernels | busy ms | perfect deletion vs e2e |
|---|---:|---:|---:|
| layout/copy/glue | 10,948 | 26.182374 | 39.852% |
| GEMM | 1,770 | 12.967807 | 19.738% |
| activation/multiply | 1,161 | 6.586355 | 10.025% |
| attention | 752 | 4.709162 | 7.168% |
| normalization | 1,144 | 3.791087 | 5.770% |
| residual/gating | 784 | 1.369562 | 2.085% |
| RoPE | 424 | 1.173891 | 1.787% |
| solver finalization | 92 | 0.436128 | 0.664% |
| unresolved | 159 | 0.277145 | 0.422% |

Action-stage split:

```text
step0 prefix/KV + first update: 2,555 children / 12.194846 ms
steps 1..9 postfix updates:    13,608 children / 37.387634 ms
per postfix step:              4.145390, 4.166862, 4.143050, 4.168932, 4.143181,
                               4.167545, 4.142354, 4.168826, 4.141494 ms
solver finalization:           92 children / 0.436128 ms
```

Top action graph exact names:

| rank | count | busy ms | exact role |
|---:|---:|---:|---|
| 1 | 3,430 | 9.774616 | PyTorch BF16 `direct_copy_kernel_cuda` elementwise |
| 2 | 720 | 4.048313 | `nvjet_tst_8x64_64x16_4x1_v_bz_TNN` |
| 3 | 2,539 | 3.209936 | BF16 `FillFunctor` |
| 4 | 730 | 2.628221 | FP32 direct copy |
| 5 | 1,470 | 2.604772 | `vectorized_gather_kernel<16,long>` |
| 6 | 813 | 2.398081 | unrolled direct copy |
| 7 | 648 | 2.378140 | `CatArrayBatchedCopy<OpaqueType<2u>...>` |
| 8 | 360 | 2.331614 | FA2 native-GQA split-KV |
| 9 | 730 | 2.295454 | layer norm |
| 10 | 396 | 1.878550 | BF16 SiLU |
| 11 | 396 | 1.681151 | BF16 multiply |
| 12 | 360 | 1.678499 | `nvjet_tst_64x16_64x16_2x2_2cta_v_bz_TNT` |
| 13 | 36 | 1.571516 | full gate/up GEMM |
| 14 | 360 | 1.527161 | M32 QKV GEMM |
| 15 | 324 | 1.516559 | FA2 split-KV combine L4/L3 |

### 3. Hypothesis

The current floor is no longer dominated by a single attention or GEMM kernel.
The largest recoverable bucket is many small layout/copy/glue kernels, followed
by a pointwise portfolio and only then exact M32 GEMMs / native-GQA attention.

The targeted NCU report for the leading BF16 direct-copy family supports that:

```text
kernel duration           7.20 us
grid/block                64 blocks x 128 threads on 148 SMs = 0.03 waves/SM
registers/thread          20
achieved occupancy        6.15%
memory throughput         1.603% of peak
DRAM read throughput      0.160868% of peak, 88.064 KB read
global ld/st requests     1,024 / 1,024, 2 sectors per request
local/shared spills       0
dominant rule             grid too small; scheduler issues every 33.1 cycles
dominant stall            long scoreboard about 60.1% of issue cycles
```

This is not a bandwidth-tuning target. It is a kernel-count/tiny-grid/dependency
surface: P2 should delete, aggregate, or fuse layout-copy glue rather than tune
one direct-copy kernel in isolation.

### 4. Try

No optimization was tried. The work performed was the measurement census:

1. Validated smoke/gate/control/benchmark on the current native-GQA path.
2. Profiled the exact benchmark variant under CUDA graph replay and classified
   all graph children by exact name/category/subrole.
3. Captured NCU full-set evidence for the top repeated BF16 direct-copy family.
4. Saved PTX/SASS/list-text artifacts where the prebuilt binaries expose them.
5. Produced the P2-P7 admission table below.

PTX/SASS artifacts:

| artifact | route | status |
|---|---|---|
| PyTorch BF16 direct copy | `cuobjdump --list-text`, `--extract-text`, `nvdisasm --binary SM100` | exact raw-text SASS saved; PTX is header-only; NCU is resource authority |
| FA2 native-GQA split-KV | `cuobjdump --dump-sass --function ...` | SASS saved, 4,792 instructions, 768 HMMA, 408 LDSM |
| FA2 split-KV combine L4/L3 | `cuobjdump --dump-sass --function ...` | SASS saved, 2,272 instructions, IMAD/ISETP dominated |
| Wall-X BF16 MRope | `cuobjdump --dump-sass --function ...` | SASS saved, 448 instructions |
| cuBLASLt `nvjet_*` GEMMs | `cuobjdump --list-text` and `strings` | runtime `nvjet` strings saved; matching text symbols are opaque/not dumpable by name |

Instruction-mix summary:

| kernel slice | instructions | top base mnemonics |
|---|---:|---|
| PyTorch BF16 direct copy | 1,272 | IMAD 417, LDCU 294, IADD3 114, ISETP 104, BRA 100, SHF 100, LDG 4, STG 4 |
| FA2 split-KV | 4,792 | HMMA 768, IMAD 436, LDSM 408, LDS 368, ISETP 308, IADD3 255 |
| FA2 combine L4/L3 | 2,272 | IMAD 556, ISETP 250, IADD3 192, VIADD 106, LOP3 92 |
| Wall-X MRope BF16 | 448 | IMAD 112, IADD3 44, ISETP 36, LDG 18, FMUL 16, FFMA 16, STG 8 |

Prebuilt PyTorch/FA2/cuBLASLt/Wall-X binaries do not expose `ptxas -v` build
output in this worker. For the measured direct-copy kernel, NCU launch-resource
metrics substitute for ptxas resources: 20 registers/thread, 1.024 KB driver
shared memory per block, no local/shared spill requests.

### 5. Judge

This P1 task does not have a performance WIN path. It is accepted only as a
measurement STOP if the evidence is fresh, calibrated, source-preserving, and
decision-useful. That bar is met.

Follow-on direction table:

| phase | measured ceiling / bar math | source reachability | decision |
|---|---|---|---|
| P2 fixed-index/KV/layout glue | 26.182374 ms; perfect deletion 39.852%; only 12.546% reduction needed for 5% e2e | reachable through fixed-index/prepared-input layout path and PyTorch glue sites | **ELIGIBLE**. Highest priority. Delete/fuse/aggregate tiny copy/fill/gather/cat work. |
| P3 norm/rope/activation/residual/solver portfolio | 13.357023 ms; perfect deletion 20.331%; needs 24.593% reduction | partially reachable through Wall-X kernels and torch pointwise seams | **ELIGIBLE as portfolio only**. Isolated pointwise subroles are too small; combine dependency-closed groups. |
| P4 exact M32 BF16 GEMM | combined 7.253973 ms; 1.20x saves 1.208996 ms; weighted speedup needed for 5% is 1.8276x | current kernels are cuBLASLt `nvjet_*`; no pinned-env source backend observed | **STOP for ordinary one-role/1.20x tuning**. Reopen only with an exact graph-capturable source backend plausibly near 1.83x combined. |
| P5 native-GQA FA2 attention | action attention 4.197771 ms; needs 78.254% reduction for 5% e2e | installed FA2 binary present; `flash_attn.cute` and `flashinfer` unavailable | **CLOSE standalone instruction tuning**. Reopen only for split/combine deletion or a new source-reachable attention backend with enough ceiling. |
| P6 bounded persistent/action region | smallest postfix step 4.141494 ms; perfect deletion 6.304% | high-risk dependency-closed multi-role region, not a whole-call monolith | **ELIGIBLE but constrained**. Candidate must remove nearly an entire postfix step or combine enough roles to clear the bar. |
| P7 discovery | no new performance lever beyond P2/P3/P6; vendor probe found missing packages | manager-owned backlog registration only | **NO SELF-DISPATCH**. Register measured P2/P3/P6 items; do not respawn P4/P5 from this evidence. |

## Variant disposition

No new runtime variant was added. Existing variants remain unchanged. The only
committed source change is the prepared-input attestation hash update in
`vendor/walloss_prepared_inputs/executor.py`, matching the precedent from D4/D5
so the measurement-only P1 task can run the exact prepared benchmark contract.

## Evidence files

```text
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/vendor-env.md
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/smoke.log
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/smoke-after-attestation.log
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/gate.log
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/negative-control.log
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/bench-native-gqa-baseline.json
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/profile-native-gqa-p1.json
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/profile-native-gqa-p1-trace.json
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/p1-native-gqa-causal-census.json
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/p1-child-classification.jsonl
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/p1-kernel-names.json
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/ncu-direct-copy/
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/artifacts/
runs/walloss05-b200-native-gqa-ptx-sass-census-p1/provenance.md
```

TASK-DONE walloss05-b200-native-gqa-ptx-sass-census-p1

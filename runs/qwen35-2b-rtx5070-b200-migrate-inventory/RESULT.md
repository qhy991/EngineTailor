# RESULT — qwen35-2b-rtx5070-b200-migrate-inventory

**Date:** 2026-07-22  
**Tip:** `78e4b1f` (merge origin/main + migrate wave)  
**Verdict:** MEASUREMENT / PLAN — transfer matrix filled; several B200 WINs are **N/A-STOP** on sm_120; spawnable GO arms listed below.

## Tip health (`conda` env `ane`, flock)

| check | result |
|---|---|
| smoke | **PASS** |
| `gate_qwen35 128` | **PASS** 127/128 = 99.2%; graph decode **12.49 ms/tok** (~80 tok/s short) |

## Env matrix

| capability | `ane` (omoe tip) | `ane-anchors` |
|---|---|---|
| torch | 2.13.0+cu130 · sm_120 | 2.11.0+cu130 · sm_120 |
| flashinfer | **0.6.14 OK** | 0.6.12 OK |
| sglang / jit_kernel | **missing** | **0.5.15 OK** |
| deep_gemm import | missing | import OK |
| deep_gemm **run** `bf16_gemm_nt` | — | **FAIL: Unsupported architecture** |
| flash_attn / cute | missing | module present; **cute OK** |
| cutlass dsl | 4.5.3 | — |
| `dg_swiglu.available()` | False | True (import) but **shape+arch STOP** |
| vendored `sgl_fused_qknorm_rope_store.can_use(neox,{64,256},bf16)` | needs sglang | **True** (JIT compiles) |
| vendored `fused_add_rmsnorm_quant.can_use(bf16,2048)` | needs sglang | **True** |

**Ops note:** `conda activate` was broken in this shell (fell back to base 2.5.1); always use
`/home/anonymous/miniconda3/envs/{ane,ane-anchors}/bin/python`.

## Qwen3.5-2B shape facts (text_config)

- hidden=2048 · intermediate=6144 · **2×I=12288** (≠ DeepGEMM SwiGLU `SWIGLU_N=19456`)
- heads=8 · kv=2 · head_dim=**256** · **partial_rotary_factor=0.25 → rotary_dim=64**
- rope: `mrope_interleaved` + `mrope_section=[11,11,10]`
- layers=24 · **full_attention=6** · linear/GDN=18

## Transfer table (evidence)

| # | B200 mechanism | verdict on 5070/Qwen3.5 | evidence | next |
|---|---|---|---|---|
| 1 | SGL prelude rope_store/qknorm | **GO-with-env + HIGH RISK** | APIs in anchors; JIT fuse compiles for rd=64/256; **semantics**: partial RoPE + mrope ≠ B200 NeoX full-head | `migrate-sgl-prelude` spike: numeric selftest vs `apply_partial_rope` **before** e2e |
| 2 | FusedQKNormRopeStore | **GO-with-env + HIGH RISK** | `can_use` True; same rope semantic risk; only 6 full-attn layers | `migrate-qk-fuse` after prelude selftest |
| 3 | Merged-QKV | **WAIT** | needs stride-generic consumer (#1/#2) | after prelude GO |
| 4 | B28 selective-role fp8 **policy** | **GO** (policy only) | DeepGEMM **arch unsupported**; use `ANE_QWEN35_*_FP8_*` / `_scaled_mm` | `migrate-fp8-role-select` + `decode-body-bytes` |
| 5 | B27 norm→quant fold | **WAIT / likely low** | JIT `can_use` True but DeepGEMM UE8M0 contract dead on sm_120 | defer |
| 6 | DeepGEMM SwiGLU epilogue | **N/A-STOP** | arch unsupported + N=12288≠19456 | close `migrate-swiglu-epilogue` as STOP |
| 7 | DeepGEMM blockscale fp8 | **N/A-STOP** | same arch wall | do not spawn |
| 8 | FA4/Cute SDPA | **GO-with-env** | cute importable in anchors; missing in `ane` | `migrate-fa4-attn` only if wiring from anchors or install cute into `ane` |
| 9 | Board-B SGLang diff | **GO-with-env** | sglang in anchors | `sglang-decode-diff` |
| — | **NEW:** `sglang.jit_kernel.cutedsl_gdn` | **DISPATCH (local discovery)** | present in anchors; GDN is 18/24 layers | draft follow-on `migrate-cutedsl-gdn` |
| — | PDL/multistream/megakernel/bf16 GEMV | **STOP** | prior ANTI / explore-8 | do not reopen |

## Ranked DISPATCH (orchestrator)

1. **IMMEDIATE (ane):** `decode-body-bytes` — no SGL/DG needed; Board-B bytes bet.
2. **IMMEDIATE (ane):** `migrate-fp8-role-select` — role×mask with local fp8 backends; mark DeepGEMM N/A.
3. **NEXT (ane-anchors):** `sglang-decode-diff` — attribution.
4. **NEXT (ane-anchors):** `migrate-sgl-prelude` / `migrate-qk-fuse` — **must** start with partial-RoPE/mrope numeric spike; STOP early if SGL NeoX path cannot match `apply_partial_rope`.
5. **PARALLEL draft:** `migrate-cutedsl-gdn` (new) — probe CuteDSL GDN vs current FlashInfer GDN.
6. **CLOSE as STOP without more GPU:** `migrate-swiglu-epilogue` (arch+shape).
7. **DEFER:** norm-quant-fuse, merged-qkv, FA4 until env/wiring decided.

## Artifacts

- `runs/qwen35-2b-rtx5070-b200-migrate-inventory/smoke.log`
- `gate128.log`, `import_ane.txt`, `jit_probe_anchors.txt`, `deepgemm_sm120_and_nq.txt`, `cutedsl_gdn_probe.txt`, `fa4_ane.txt`

## Cost

~25–35 min wall (orchestrator; no Codex). GPU: smoke+gate+JIT probes under `flock /tmp/ane-rtx5070-gpu.lock`.

## Finish

`TASK-DONE qwen35-2b-rtx5070-b200-migrate-inventory`

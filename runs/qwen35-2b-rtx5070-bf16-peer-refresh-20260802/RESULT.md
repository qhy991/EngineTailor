---
slug: qwen35-2b-rtx5070-bf16-peer-refresh-20260802
verdict: STOP
stop_reason: MEASUREMENT_COMPLETE
gate: PASS
gate_stage1: 127/128
control: PASS
peer_row_update: false
metric_name: gen_tps_bf16
metric_omoe_4k_median: 68.4
metric_omoe_8k_median: 62.7
metric_sglang_4k_median: 57.42
metric_sglang_8k_median: 35.77
summary: P0 same-day BF16 peer refresh. omoe@4k still ahead of SGL BF16 (68.4 vs 57.42 ≈1.19×) but does not reproduce camera-ready 74.9/61.57. SGL@8k BA order cratered (~15 t/s vs AB ~58), so both depths do not share registered-quality protocol; stale peer delta removed; report omoe self-relative. P1 SKIP (bundle stays one bar).
---

# P0 — Qwen3.5-2B BF16 peer board refresh (RTX 5070 Laptop 8GB)

**UTC:** 2026-08-02T00:43 → 01:04  
**Commit:** `7b379030549264994a0b815c07a73268c9b7ea9a`  
**Model:** `Qwen/Qwen3.5-2B` @ `15852e8c16360a2fea060d615a32b45270f8a8fc`  
**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, driver 595.95, SM120  
**Envs:** omoe `ane` torch 2.13.0+cu130 · SGLang `ane-anchors` 0.5.15  
**Lock:** `flock /tmp/ane-rtx5070-gpu.lock` · never concurrent engines  
**P1:** **SKIP** — transplant bundle remains one paper bar; no component ablation

## Protocol

| item | value |
|---|---|
| arms | omoe-graph `ANE_QWEN35_DECODE_LM_HEAD=bf16` · SGLang `dtype=bfloat16` no quant `mem-fraction-static=0.85` |
| depths | 4096, 8192 |
| n_gen / batch | 128 / 1 |
| repeats | 1 discarded warmup + 5 retained (omoe warmup silent inside bench; SGL cold-start r0 discarded) |
| order | AB (omoe→SGL) then BA (SGL→omoe) |
| correctness | `omoe.gate_qwen35 128` **PASS 127/128**; `--negative-control` **CONTROL PASS** |

## Primary medians (retained samples)

| arm | depth | n | gen t/s med | ms/tok med | prompt t/s med | CV(gen) |
|---|---:|---:|---:|---:|---:|---:|
| omoe-bf16-graph | 4096 | 10 | **68.4** | 14.62 | 7865.6 | 0.044 |
| omoe-bf16-graph | 8192 | 10 | **62.7** | 15.95 | 7261.2 | 0.017 |
| sglang-bf16 | 4096 | 10 | **57.42** | 17.42 | 7431.3 | 0.047 |
| sglang-bf16 | 8192 | 10 | **35.77** | 27.95 | 1596.3 | **0.614** |

### Order split (gen t/s median)

| arm | depth | AB | BA |
|---|---:|---:|---:|
| omoe | 4096 | 71.7 | 65.7 |
| omoe | 8192 | 64.1 | 62.6 |
| sglang | 4096 | 58.32 | 54.78 |
| sglang | 8192 | **58.09** | **14.93** |

SGL@8k BA retained samples were all ~12–15 tok/s with prefill ~700–920 t/s (vs AB decode ~56–62 and prefill ~2.3–2.9k). Likely sustained laptop thermal/power after the AB block — not a valid registered-quality peer comparator at 8k under this same-day AB→BA session.

## Paper acceptance decision

Registered camera-ready peer claim was **gen@4k bf16 74.9 vs SGL 61.57 ≈ 1.22×**.

Acceptance rule: update peer row **only if** both depths share the registered protocol **and** the median claim reproduces.

| check | result |
|---|---|
| both depths share stable AB/BA protocol | **NO** — SGL@8k BA crater (CV 0.61) |
| median claim reproduces (74.9 / 61.57 / 1.22×) | **NO** — fresh 4k is 68.4 / 57.42 ≈ **1.19×** |
| **peer_row_update** | **false** |

**Action:** keep EngineTailor BF16 numbers **self-relative** (4k **68.4**, 8k **62.7** gen t/s). **Remove stale 1.22× peer delta** from the live tip scoreboard. Observational 4k still exceeds SGL BF16 in this session, but that delta is **not** accepted into the paper peer row.

## Correctness

- Gate: `evidence/gate_bf16.log` — top-1 **127/128 = 99.2%**; greedy Paris check PASS
- Negative control: `evidence/control_bf16.log` — CONTROL PASS (broken kernel convicted)
- Service-output: both arms produced RESULT_JSON / try lines without hard OOM exit (rc=0)

## Environment / telemetry notes

- Driver 595.95 · torch 2.13.0+cu130 · CUDA 13.0 · SGLang 0.5.15
- Per-sample `nvidia-smi` after each SGL cold start in `evidence/telemetry_sglang_*.json` (post-teardown mem typically 0.4–0.5 GiB; in-run SGL allocates KV+mamba for bf16)
- Clocks/temp sampled around 72–75 °C during BA 8k crater window
- Peak CUDA allocated/reserved not instrumented inside cold-start SGL `one_batch` path; see SGL logs for KV/mamba allocation sizes

## Artifacts

- `evidence/protocol.json`, `environment.json`
- `evidence/raw_samples.csv`, `raw_samples.json`, `summary.csv`, `summary_stats.json`
- `evidence/omoe_b{1,2}_{AB,BA}.log`, `evidence/sglang_*.log`
- `evidence/harness.log`, `run_p0_measure.py`
- Gate/control logs as above

## P1

**SKIPPED.** Paper keeps the B200→RTX transplant as one bundle bar; no component-level assignment required.

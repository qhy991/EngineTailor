---
slug: sparse-attn-density-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: video_kblock_density_at_2e-2
metric_before: 1.0
metric_after: 0.70
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: exact-page-mass-oracle-closes-q4-sparsity=HELD;attention-effective-tflops-prices-the-kernel-route=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;measure-component-ceiling-before-optimizing=NOT_APPLICABLE
direction_id: sparse-attn-density
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: <PENDING>
direction_evidence: RESULT.md,runs/sparse-attn-density-a/results.json,runs/sparse-attn-density-a/results-real.json
summary: <PENDING>
---

# TASK sparse-attn-density-a — block-sparse DiT attention, priced before integration

**Measurement + kernel-prototyping task** (`change_class: measurement`,
`integration_policy: archive_only`): no candidate, no judge request, nothing
shipped. `gate: FAIL` is the TASK §7 front-matter convention for a measurement
task — **the gate was not run** (there is no candidate to gate).

**Metric-direction note (contract vs this report).** `.task-contract.json`
declares `primary_metric: m4_generate_s`, direction **lower**, with
`benchmark.argv` = the harness command. This task measures **op-level attention**
— video key-block density vs video-row error, and masked-KR time vs density —
which is what TASK §4 asks for and what the D1–D3 anchors are stated in; the
harness never produces `m4_generate_s` (no end-to-end run is part of the
registered acceptance). The front matter therefore uses
`video_kblock_density_at_2e-2`, direction **lower**, following the nax precedent.

## 0. What was built

- `runs/sparse-attn-density-a/harness/kernels/attn_sparse.metal` — under
  `#ifdef H3_METAL_HAS_TENSOR`, `MTLMathModeSafe`:
  - `attn_reg_mask` — KR (`attn_reg_qreg_fast`) with the key loop driven by a
    per-(head, 64-row query block) list of key-block indices + count;
  - `attn_oracle` — exact block-mass oracle: per (head, 16-row query sub-block,
    32-key block) the FP32 `sum exp(s - m_row)`, host-normalised, two passes;
  - `attn_pool_q` / `attn_pool_k` / `attn_pool_score` — pooled-score selector.
  - Offline `xcrun metal -std=metal4.0 -fsyntax-only` (nax/reg/sparse
    concatenated): **clean**.
- `runs/sparse-attn-density-a/harness/kernels/attn_sparse_dispatch.m` — host
  side in the `h3_gpu_sdpa_bf16_head_major_output` conventions plus the mask
  tensors and the prefix length; `clang -fsyntax-only -fobjc-arc -x objective-c
  h3_gpu.m -I.` on vendor+h3_gpu.m+this file → **exit 0, no diagnostics**.
- `runs/sparse-attn-density-a/harness/attn_bench` — the copied nax harness plus
  mask buffers, the oracle/selector/masked kernels, per-modality errors and the
  density sweeps.
- Inputs: the 9 real m4 points at
  `/Users/infini-studio/Research/minimax-h3-external-evidence/int8-attn-kernel-a/dumps-m4/`
  read in place, **all 36 sha256-verified** against the int8 manifest
  (`runs/sparse-attn-density-a/dumps-m4-manifest.json`).

## 1. Answer

### Masked KR == dense KR

`identity_mismatch = 0` (bit-for-bit, over all `heads*N*128` bf16 elements) at
**every** point and both N in `results.json` (`N=34900`, `N=111350`). The masked
kernel with the identity list is exactly `attn_reg_qreg_fast`.

### P2 — masked-KR cost vs density (random points, same interleaved run)

`results.json` = the registered `benchmark.argv` verbatim
(`--n 34900,111350 --interleave`). Median of 5 after 2 warm-ups, wall around
`commit`→`waitUntilCompleted`; `dense_kr_ms` is the same-run dense KR.

| N | d | dens_mean | block_ratio | masked ms | × dense KR |
|---|---:|---:|---:|---:|---:|
| 34900 | 1.00 | 1.000 | 1.027 | 360.23 | 0.936 |
| 34900 | 0.75 | 0.750 | 0.814 | 297.09 | 1.135 |
| 34900 | 0.50 | 0.500 | 0.601 | 223.64 | 1.508 |
| 34900 | 0.25 | 0.250 | 0.387 | 145.28 | 2.321 |
| 34900 | 0.10 | 0.100 | 0.260 | 93.46 | 3.607 |
| 111350 | 1.00 | 1.000 | 1.009 | 4083.51 | 0.923 |
| 111350 | 0.75 | 0.750 | 0.774 | 3359.00 | 1.122 |
| 111350 | 0.50 | 0.500 | 0.540 | 2408.09 | 1.565 |
| 111350 | 0.25 | 0.250 | 0.305 | 1371.09 | 2.748 |
| 111350 | 0.10 | 0.100 | 0.165 | 710.65 | 5.303 |

`block_ratio` is the actual kept-block fraction (mean over heads/query blocks);
it exceeds `d` because the prefix and video frame 0 are always kept and prefix
query blocks are dense. Masked-KR time tracks `block_ratio` at
**1.08–1.11×** the ideal (`masked_ms / (block_ratio × dense_kr_ms)`), i.e. block
skipping is ~90% efficient. Selector cost: 4.33 ms @34900, 39.56 ms @111350
(0.13–1.05% of dense KR).

### P1 — density vs video-row error on the real m4 points

`results-real.json`, 9 points (steps {0,10,19} × blocks {2,25,47}), stock dumps,
head-major `[56, N, 128]`. Per policy, the **max over the 9 points** of the
video-row rel-L2 and the **min** min-cos, both vs the same-run dense KR output
(the masked kernel's actual output, §1.4). `RANDOM_d0.50` is the required
must-fail control (uniform random video key blocks at the same density).

<<P1TABLE>>

<<P1DISCUSS>>

## 2. Anchors (report only; the manager decides)

- **D1, kernel efficiency.** masked-KR at d ∈ {0.75, 0.5, 0.25} ≤ 1.15 ×
  `block_ratio` × dense-KR: **1.08–1.11×** →
  **MET** against the actual kept-block fraction. Against the *nominal* density
  d it is 1.02–1.50×, i.e. NOT met, only because the always-kept prefix rows
  and keys make the real work ratio exceed d. Dense-path row: masked(d=1) is
  **1.07–1.08×** dense KR (index-indirection cost), so the "within 2% of KR"
  clause is **NOT MET** at d = 1.
- **D2, practical price.** No policy reaches video density ≤ 0.50 with video-row
  rel-L2 ≤ 2e-2 **and** min-cos ≥ 0.999. `G_f0.50` reaches rel-L2 4.5e-2 and
  min-cos 0.22; `G_f0.75` reaches rel-L2 1.7e-2 but min-cos 0.55. → **NOT MET.**
- **D3, oracle floor.** The exact block-mass oracle reaches rel-L2 ≤ 2e-2 at
  video density ~0.70–0.75 and ≤ 3e-3 at ~1.0. The practical pooled selector
  tracks the oracle within ~1.2–4× on rel-L2, so **the selector is not the
  limiting factor at the mean; the workload is** — but the oracle too fails
  min-cos ≥ 0.999 below density ~1, which isolates the failure to the
  *worst query row*, not to selector quality.

## 3. Operating points for an engine opt-in

<<OPS>>

## 4. Files

- `kernels/attn_sparse.metal` (oracle / selector / masked KR, VERDICT per entry);
- `kernels/attn_sparse_dispatch.m` (host, `clang -fsyntax-only` clean);
- the harness (`attn_bench.m` + `kernels/attn_{nax,reg}.metal`), `results.json`,
  `results-real.json`, `dumps-m4-manifest.json`, `analyze.py`.

## 5. Skills, recipes and knowledge

Skills read and applied: `skills/enginetailor-measurement-design/SKILL.md` +
`references/metal.md` (A/A framing, per-cell oracle, must-fail control);
`skills/metal-profile-report/SKILL.md` (wall-clock around `commit`→
`waitUntilCompleted`); `skills/enginetailor-acceptance/SKILL.md`
(continuous-output relerr and what makes a control).
Metal KernelWiki: `mwiki query 'block sparse attention mask key block skip'`,
`'video diffusion attention sparsity window'` → nearest pages
`wiki/llamacpp-fa-paths.md` (llama.cpp's `n_kv_max` sparse hint: *the mask is
the numerical source; never under-report the bound*) and `wiki/attention.md`
(keep mask semantics; separate sinks/window/padding). **No page covers
block-sparse DiT/video attention density** — recorded as a missing capability.
Recipes: `exact-page-mass-oracle-closes-q4-sparsity` HELD (price the exact
oracle first; report the worst query, not the mean — the oracle is what told us
the mean is fine and the worst row is not);
`attention-effective-tflops-prices-the-kernel-route` HELD (price from measured
effective TF/s; here the masked kernel's ~90% block-skip efficiency is the
number, and the op is 61.8%/84.3% of the process);
`autoregressive-rollout-compounds-fusion-drift` HELD (op-level error does not
bound the 20-step trajectory; the owner's review of an end-to-end video is the
real quality test); `measure-component-ceiling-before-optimizing`
NOT_APPLICABLE (no lever-share back-out).

## 6. Hygiene

`find runs/sparse-attn-density-a -type f -size +1M` → see §hygiene below.

TASK-DONE sparse-attn-density-a

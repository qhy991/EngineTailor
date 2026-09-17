# RESULT — Qwen3-4B / B300 decode, quant GEMM **v2** (continue from the kept int8 kernel)

**Outcome: D1 floor BANKED + a real D3 kernel gain, but the 1.2× metric bar is NOT
hit → the shippable result is the non-regressing `auto` floor (2.54 ms/tok, 1.03×,
GATE PASS) plus a hardened roofline argument.**

`ANE_GEMM_BACKEND=auto` (per-role oracle-table dispatch: int8 on gate_up+lm_head,
bf16 elsewhere) is a verified-correct, guaranteed-non-regressing win over the bf16
baseline: **2.61 → 2.54 ms/tok @128 (1.03×), 2.48 @256**, top-1 **98.4%@128 /
99.2%@256**, all probes + regressions PASS, guard PASS, negative control convicts.
Two directions produced genuine *kernel* progress but could not move the e2e
median: **D3** (software-pipelining the int8 GEMV via `num_stages`) lifted the two
bandwidth-bound roles — gate_up 1.03→1.12×, lm_head 1.68→1.73× (5.37 TB/s = 84% of
cuBLAS's 6.4 TB/s) — and **D2** overturned v1's "Marlin not importable" claim
(Marlin int4/int8 DO import and win in `ane-anchors`) but everything that wins is
ABI-blocked in `ane` (torch 2.13). **D4** (custom int4) is a clean REJECT: at M=1
the roles are not bandwidth-bound enough for 4-bit's halved bytes to pay for the
unpack overhead — it loses to our own int8. Default stays **bf16**; `auto` is the
opt-in floor and `int8` (all-roles) remains kept-on-branch.

The physical lever (fewer weight bytes) is real, but at batch=1 cuBLAS bf16 GEMV
already runs at ~6.4/7.2 TB/s and only 2 of 5 GEMM roles (26% of decode) are
bandwidth-bound; the other three are latency/occupancy-bound, where halving bytes
saves ≈0. Quant's ideal ceiling here is ~1.3×, and it is reachable only on a share
of decode too small to clear the 1.2× bar on the median-of-5. This is measured.

---

## Environment manifest (from the gate)

```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA B300 SXM6 AC  268 GiB  sm_103
```
Reuse-probe env (D2 only): `ane-anchors` — torch 2.11.0+cu130, vllm 0.25.0,
torchao 0.17.0, sgl_kernel, flashinfer (same B300 sm_103).

---

## 0. Baseline (`main`, bf16 default) — re-measured, matches v1 exactly

| metric | value |
|---|---|
| graph decode ms/tok @128 | **2.61** (median of 5, min 2.61 / max 2.61) — 383.5 tok/s |
| gate top-1 @128 | **127/128 = 99.2%** (bar 98%) — GATE PASS |
| probe / batched / prefix | PASS / PASS / PASS |

**Baseline GEMM roofline (profile_ops decode, HBM 6000 GB/s nominal):**

| role | share | roofline(ms) | %peak | bound |
|---|--:|--:|--:|:--|
| mlp.gate_up | 21.8% | 0.598 | **93%** | memory (bandwidth-bound) |
| mlp.down | 16.7% | 0.299 | 61% | memory (partial) |
| attn.o_proj | 11.7% | 0.126 | **36%** | memory (latency/occupancy-bound) |
| attn.qkv_proj | 9.8% | 0.189 | 65% | memory (partial) |
| lm_head | 4.3% | 0.130 | **102%** | memory (bandwidth-bound) |

Only **gate_up (93%) and lm_head (102%)** are at the bandwidth wall — the crux of
the whole result. Artifacts: `runs/profile/qwen3-4b-b300/baseline-v2/`.

**Re-confirmed per-role M=1 oracle table (`gemm_selftest`, this box, int8 vs cuBLAS
bf16)** — unchanged from v1 within noise:

| role | N | K | int8 speedup | int8 TB/s |
|---|--:|--:|--:|--:|
| qkv | 6144 | 2560 | 0.70× | 1.6 |
| o_proj | 2560 | 4096 | 0.50× | 0.7 |
| gate_up | 19456 | 2560 | 0.99× (→1.12× after D3) | 3.29 (→3.60) |
| down | 2560 | 9728 | 0.42× | 0.8 |
| lm_head | 151936 | 2560 | 1.68× (→1.73× after D3) | 5.25 (→5.37) |

---

## 1. D1 — per-role dispatch, bf16 fallback (BANKED: the non-regressing floor)

`ANE_GEMM_BACKEND=auto` (`backends/gemm.py:INT8_AUTO_ROLES`, `model.py._prepare_int8_weights(roles)`):
dispatch int8 only on the roles where int8 does **not lose** at M=1 (gate_up,
lm_head), bf16 everywhere else. This is `max(bf16, int8)` per role, so it **cannot
regress** below the bf16 baseline. `ANE_GEMM_AUTO_ROLES=<csv>` overrides the subset
for A/B — the oracle table, not code, drives dispatch.

| config | ms/tok @128 | top-1 @128 | top-1 @256 | vs 2.61 |
|---|--:|--:|--:|--:|
| **auto (gate_up+lm_head)** | **2.54** | 126/128 = 98.4% | 254/256 = 99.2% | **1.03×** |
| auto (lm_head only) | 2.55 | 127/128 = 99.2% | — | 1.03× |
| bf16 default (control) | 2.61 | 127/128 = 99.2% | — | 1.00× |

**Quant correctness protocol (TASK §2) — ALL PASS on `auto`:**

| check | result |
|---|---|
| gate 128 top-1 | **126/128 = 98.4%** (2 flips; bar 98%) — GATE PASS |
| gate 256 top-1 | **254/256 = 99.2%** (2 flips — CLEANER than v1 all-roles 98.0%, since only 2 roles quantize) |
| Paris probe (gate) | PASS |
| 2nd-prompt probes | "capital of Japan" → **Tokyo** PASS · "2 plus 2" → **4** PASS |
| batched / prefix | PASS / PASS |
| negative control (auto) | **CONTROL PASS** — gate still convicts a broken kernel |
| guard | PASS — oracle `forward`/`linear`/`_cos_sin`/`_attn` AST-identical to main |

D1 is the floor D2/D3/D4 had to beat. None did meaningfully.

---

## 2. D2 — reuse re-probe at the exact M=1 decode-GEMM shapes (`ane-anchors`)

The v1 survey ran in `ane` (torchao/sgl/vllm absent). `ane-anchors` HAS them.
Micro-benchmarked each at the real Qwen3-4B M=1 decode shapes vs cuBLAS bf16.

**⚠ CORRECTION to v1's RESULT.md:** v1 stated "Marlin … not importable on this
exact box." That is FALSE in `ane-anchors`: **`vllm._custom_ops.marlin_gemm`,
`machete_mm`, `gptq_gemm`, `awq_gemm`, `allspark_w8a16_gemm` all import**, and
`torchao` 0.17 imports. Marlin is the batch-1-optimal weight-only GEMM and it wins:

| kernel (quant) | gate_up (spd / TB/s) | lm_head (spd / TB/s) | small-N roles | verdict |
|---|--:|--:|:--|:--|
| **Marlin int4 gs128** | **1.21× / 2.01** | **1.74× / 2.81** | qkv 0.63×, o 0.67×, down 0.72× | wins big roles |
| **Marlin int8 pc** | 1.05× / 3.44 | 1.37× / 4.43 | qkv 0.63×, o 0.66×, down 0.71× | wins big roles |
| torchao int8_wo | 0.11× | 0.12× | 0.16–0.35× | REJECT — tiled GEMM starves at M=1 |
| torchao int4_wo | — | — | — | needs `mslk>=1.0.0` (absent) |
| Machete int4/int8 | — | — | — | packing helper `bitwise_and` bf16/fp16 gap on this build |
| sgl int8_scaled_mm | — | — | — | W8A8 — needs int8 **activations** (out of scope) |

**Two decisive facts:**
1. **INTEGRATION BLOCKER:** every kernel that wins lives in `ane-anchors` (vllm/
   torchao built against **torch 2.11** ABI). NONE import in `ane` (torch 2.13):
   `import vllm/sgl_kernel/torchao` all `ModuleNotFoundError`. So no reuse win is
   deployable on the task box without a torch-2.13 rebuild of vllm/Marlin.
2. **Our custom int8 already beats reusable int8:** custom lm_head **1.73×** >
   Marlin int8 1.37×; custom gate_up 1.12× > Marlin int8 1.05×. Marlin int4
   (1.74×) only *ties* our int8 lm_head. So even a torch-2.13 Marlin would not
   beat what we already ship at M=1 (int8), and its int4 edge is on lm_head only
   (4% of decode). This is what guided D3/D4: the win, if any, is a better custom
   kernel — not a reuse import.

---

## 3. D3 — earned custom kernel: `num_stages` software pipelining (the real gain)

D2 showed no *deployable* reuse win, which earns the custom-kernel work. The v1
kernel already used `tl.dot` + split-K; the untried lever was **`num_stages`**
(software pipelining — overlap the int8 weight loads with the tensor-core `tl.dot`).
Swept BLOCK_N × BLOCK_K × num_warps × num_stages on the two bandwidth-bound roles,
confirmed stable over 3 repeats, wired the winners into `_CFG_BY_NK`:

| role | before (v1) | after (D3) | config (BN,BK,warps,SPLIT_K,stages) |
|---|--:|--:|:--|
| gate_up | 1.03× / 3.29 TB/s | **1.12× / 3.60 TB/s** | (64, 512, 4, 1, **2**) |
| lm_head | 1.68× / 5.25 TB/s | **1.73× / 5.37 TB/s** | (64, 128, 2, 1, **3**) |

**Rejected sub-variant (kept):** a true M=1 `tl.sum` GEMV (no MMA row-padding) —
LOSES to `tl.dot` on every role (lm_head 1.29× vs 1.72×). On this B300 the tensor
cores win even when 15/16 of the padded MMA rows are wasted; the int8 read
bandwidth, not the compute, is the limiter.

**E2E: unmoved at 2.54 ms/tok @128** (GATE PASS, top-1 98.4%). The tuned roles are
too small a share of decode (gate_up 22% + lm_head 4% = 26%) for a ~10% op-level
gain on them to shift the median-of-5. The kernel improvement is real and measured;
the metric ceiling is the roofline (§5), not the kernel.

---

## 4. D4 — int4 W4A16 on the bandwidth-bound big roles (REJECTED, kept)

Built a custom group-wise (gs=128) uint4b8 GEMV with split-half packing (byte j
holds column j and column j+K/2 → two contiguous `tl.dot`, no strided gather).
4× fewer weight bytes than bf16 — the biggest byte lever available.

| role | int4 speedup | int4 TB/s | rel_err |
|---|--:|--:|--:|
| gate_up | 0.47–0.83× | 0.7–1.4 | 0.117 |
| lm_head | 0.69–1.20× | 1.0–1.9 | 0.117 |

**REJECT (both axes):**
- **Speed:** int4 loses to our own int8 everywhere (lm_head 1.2× vs 1.73×). At M=1
  the roles are latency/occupancy-bound, not byte-bound, so the int4 unpack
  (mask/shift/−8 + per-group scale reload) adds ALU work to a kernel that is *not*
  waiting on bytes. 4-bit's byte win only cashes when the kernel saturates BW —
  large M, or a mature packed-tensor-core int4 kernel like Marlin (D2: 1.74× /
  2.81 TB/s, but ABI-blocked in `ane`). Our Triton int4 hits only 1.9 TB/s.
- **Accuracy risk:** rel_err ~0.117 (int4 dynamic range) vs int8's ~0.009 — at
  the @256 top-1 bar this would be a second reject (§2 forbids int4 that can't
  hold top-1 ≥98%@256). Not worth wiring; kept as a documented REJECTED variant
  (`w4a16_gemv`, `quantize_int4_group_splithalf`, in `gemm_selftest`).

---

## 5. Roofline update — is quant at the kernel-BW limit at M=1?

Measured on this B300 (CUDA-event, M=1):
- **Raw HBM read ceiling ~7.2 TB/s; cuBLAS bf16 GEMV ~6.4 TB/s** (89% of HBM) —
  unchanged from v1.
- **After D3, the int8 kernel is now at the BW wall on the roles quant helps:**
  lm_head **5.37 TB/s = 84% of cuBLAS's 6.4** (was 5.25/82%); gate_up 3.60 TB/s.
  There is little BW headroom left on these two roles — D3 closed most of it.
- **The ceiling is a *coverage* problem, not a *bandwidth* problem now.** profile_ops
  shows only gate_up (93%) + lm_head (102%) are bandwidth-bound; o_proj is at 36%
  (latency-bound — halving *bytes* of a latency-bound op saves ≈0), qkv/down
  partial. Summing byte-savings only where a role is actually bandwidth-bound gives
  an ideal ≈**1.99 ms/tok (~1.3×)** with a *flawless* kernel — NOT the TASK's cited
  1.6–2.0×, which assumed all 8.045 GB is bandwidth-bound at M=1. It is not.
- **Why the metric didn't move past the D1 floor:** the two roles quant can help
  are 26% of decode; even our now-near-optimal int8 on them (1.12× / 1.73×) yields
  ~1.03× e2e. The remaining 74% is latency/occupancy-bound GEMMs (o_proj/qkv/down),
  attention, norms, and launch overhead — none of which fewer weight bytes touch.

**Verdict:** quant on the big roles is now at the **kernel-BW limit** at M=1 (84%
of cuBLAS on lm_head). The lever is spent for batch=1; further gains need either a
larger M (batching — out of scope; would flip the small-N roles to bandwidth-bound
and cash their byte savings) or reducing the 74% that quant doesn't touch.

---

## 6. Winner / what shipped

**Metric: not hit** (bar 1.2×; best 1.03×). **Shipped on-branch (opt-in):**

- `ANE_GEMM_BACKEND=auto` — the D1 non-regressing floor + D3-tuned kernel:
  **2.54 ms/tok @128 (1.03×), 2.48 @256, top-1 98.4%/99.2%, GATE PASS**, guard
  PASS, negative control convicts. Files:
  - `mini_engine/backends/gemm.py` — `auto` role set (`INT8_AUTO_ROLES`), D3
    `num_stages` in `_CFG_BY_NK` + launcher, int4 REJECTED variant (`w4a16_gemv`,
    `quantize_int4_group_splithalf`), extended `gemm_selftest` (int8 + int4),
    updated VERDICT docstrings (D1/D2/D3/D4).
  - `mini_engine/backends/__init__.py` — `auto` added to `GEMM_BACKENDS`.
  - `mini_engine/model.py` — `_prepare_int8_weights(roles)` selective quant,
    `auto` dispatch + `ANE_GEMM_AUTO_ROLES` override. Oracle `forward`/`linear`/
    `_cos_sin`/`_attn` AST-identical to main (guard PASS).
- **Default remains bf16** = 2.61 ms/tok, top-1 99.2%, re-confirmed unchanged.
- `ANE_GEMM_BACKEND=int8` (all-5-roles) stays kept-on-branch for portfolio memory.

Nothing merges to `main` on the metric; `auto` is a verified, non-regressing,
opt-in floor for when a saturating M=1 kernel (torch-2.13 Marlin) or batching
arrives.

---

## 7. Cost (measured)

- **Wall-clock:** `.task-started` 2026-07-13T00:09:49Z → ~01:00Z ≈ **~50 min**.
- **Candidates tried:** D1 role-dispatch (2 subsets) · D2 reuse (torchao int8/int4,
  Marlin int4/int8, Machete int4/int8, sgl int8_scaled_mm — 7 kernels × 5 roles) ·
  D3 (num_stages sweep ~200 configs + a tl.sum GEMV reject) · D4 (custom int4, 3
  kernel designs: dot-strided, dot-splithalf, sum-splithalf).
- **Gate runs:** 7 — baseline 128, auto 128, auto-lmhead 128, auto 256 (×2:
  pre/post-D3), default-bf16 128 regression, auto negative-control. Plus baseline +
  auto profile_ops. All timings median-of-5 gate or CUDA-event op-level; no estimates.

---

## 8. For EXPERIENCE.md (one line)

`2026-07-13 | qwen3-4b/b300/quant-gemm-v2 | per-role int8 dispatch (auto) + num_stages
kernel tune + reuse re-probe (Marlin/torchao/Machete/sgl in ane-anchors) + custom int4
| KEPT-ON-BRANCH (auto floor) / REJECTED (metric, int4) | 2.61 -> 2.54 ms/tok @128
(1.03x), 2.48 @256 | cost: wall ~50m, cand ~15, gate 7 | top-1 98.4%@128 / 99.2%@256
GATE PASS, guard PASS, control convicts. D2 CORRECTS v1: Marlin int4/int8 DO import in
ane-anchors (int4 1.74x/2.81 TB/s lm_head) but ABI-blocked in ane (torch 2.13); our
custom int8 (1.73x) already beats Marlin int8 (1.37x). D3 num_stages lifted gate_up
1.03->1.12x, lm_head 1.68->1.73x (5.37/6.4 TB/s = 84% cuBLAS — at the BW wall now).
D4 int4 REJECT: M=1 not byte-bound, loses to own int8, rel_err 0.117. ROOFLINE: only
26% of decode (gate_up+lm_head) is bandwidth-bound; ideal quant ceiling ~1.3x, unreachable
past the 1.2x bar at batch=1. Default stays bf16; auto is opt-in non-regressing floor.`

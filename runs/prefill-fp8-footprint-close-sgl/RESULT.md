---
slug: prefill-fp8-footprint-close-sgl
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp4k_tps
metric_before: 1166.1
metric_after: 11252.8
metric_direction: higher
sla_target:
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater=DID_NOT_HOLD;prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=HELD
summary: GPU-quant+CPU-stage+empty_cache+repack defrags the prefill-fp8 weight-prep, clearing the 8GB VRAM-edge fragmentation crater PP@4k 1166->11253 t/s (9.65x same-session) at GATE 127/128 byte-identical; Board B vs same-day SGL fp8 15697 still 0.72x (additive residency unchanged).
---

# RESULT — Prefill fp8 footprint close vs SGLang (C11)

**Verdict: WIN (Board A path).** A footprint-reducing lever — defragmenting the
opt-in prefill-fp8 weight-prep — clears the 8GB VRAM-edge crater and lifts
same-session PP@4k **1166 → 11253 prompt_tps (9.65×, +865%)** on the C7/C8
three-role board with **GATE PASS 127/128 byte-identical** and gen +11%
(no regression). It is **not** role-widen (forbidden) and keeps the tip bf16
default byte-identical. Board B vs same-day SGLang fp8 (15697) is **0.72×** — the
SLA ×0.95 stays unmet because this removes the fragmentation *tail*, not the
5.3 GB additive bf16+fp8 *residency*.

Environment: tip `6ede051` (branch base), conda `ane`, torch 2.13.0+cu130,
RTX 5070 Laptop 8GB WSL2 sm_120, `CUDA_VISIBLE_DEVICES=0` (leased), a co-resident
~0.8–1.1 GB process on the card throughout.

## Decision protocol

**(1) MEMORY.** Cited `recipes/INDEX.md` + the 3 `recipe_ids`. The C8 recipe
named the residual as *additive bf16+fp8 residency* and shipped `empty_cache`
as a defensive reserved-headroom fix (ENABLE, "deterministic 5.2 GB"). On this
box `empty_cache` alone was **insufficient** (see below). C4/C7 recipes told me
to pin `ANE_FP8_GEMM=rowwise` (contract already does) and that further role
widen is a STOP — so I attacked footprint, not roles.

**(2) EVIDENCE.** Residency + peak-reserved probes (skills/omoe-profiling: this
is a deploy-footprint bottleneck, so `torch.cuda.memory_stats` is the right
instrument, not nsys/ncu):

- Contract fp8 board PP@4k **craters to 352–1166 prompt_tps** across 3 warmed
  repeats (not cold-start): `runs/.../boardA_lowmem_off.log`,
  `ollama_std_*.json`.
- Residency after load+prep+empty_cache: **reserved 6562 / allocated 4918 MiB**
  — a **1596 MiB reserved−allocated fragmentation tail** despite the C8
  `empty_cache` guard. Peak reserved during prefill **7048 MiB** ≈ the ~7068 MiB
  free after the co-resident process → the captured graph pages over PCIe.
  (`runs/.../residency_probe.py` output, `peak_probe.py`.)

**(3) HYPOTHESIS.** Falsifiable: *the crater is the empty_cache-irreducible
fragmentation tail; the persistent e4m3 tensors are stranded inside the ~4.8 GB
torch.cat/fp32 weight-prep transient segments, so empty_cache can't return them.
If I quantize on the GPU but stage each fp8 result off-GPU, then empty_cache with
no fp8 resident reclaims every transient segment, dropping peak reserved below
the edge and recovering PP — with byte-identical fp8 so the gate cannot move.*

**(4) TRY.** Implemented in `Qwen35._prepare_prefill_fp8_weights`
(`ANE_QWEN35_FP8_LOWMEM_PREP=1`, default on the fp8 board; non-frozen method,
guard-clean once committed). A rejected first attempt (CPU-side *quant*) proved
the razor: the CPU e4m3 cast rounds differently (12738/25M bytes on layer0
gate_up), flipping the gate **127 → 125 FAIL**. Keeping the quant on the GPU and
only staging the *result* keeps the bytes identical (fp8-hash `28c15b19`
unchanged) → 127/128.

**(5) JUDGE.** Board A cleared ≥5% by ~193× margin, gate PASS, negctrl REJECT →
**WIN, MERGED**. Board B SLA unmet and documented as the next-consumer footprint
gap (drop the bf16 backing for a fully-fp8 role — needs decode also fp8, a
separate razor-gated board).

## B — Footprint attribution (measured on tip, fp8 board)

Residency after load + fp8-prep + empty_cache (`residency_probe.py`, MiB):

| bucket | omoe MiB | SGL note | legal to free on opt-in board? |
|---|---:|---|---|
| bf16 embed/lm_head | 1940 | shared, fp8-native ~half | no (decode + prefill logits) |
| **bf16 mlp.gate_up** (fp8 role) | **1104** | fp8-only in SGL | **only if decode also fp8** |
| **bf16 gdn.qkv** (fp8 role) | **432** | fp8-only in SGL | **only if decode also fp8** |
| **bf16 gdn.out** (fp8 role) | **144** | fp8-only in SGL | **only if decode also fp8** |
| bf16 mlp.down | 576 | fp8 in SGL | no (bf16 role) |
| bf16 gdn.other (z/b/a/conv/norm) | 147 | fp8/bf16 | no |
| bf16 full_attn | 168 | fp8 in SGL | no (bf16 role) |
| fp8 gate_up + gdn_qkv + gdn_out | 841 | — | prefill-required |
| **param total** | **5401** | SGL fp8-native ~3160 | — |
| **frag tail (reserved−alloc, empty_cache)** | **~1596** | — | **YES → attacked here** |

Two attackable buckets: **(a)** the ~1596 MiB fragmentation tail (freed by this
lever, no numeric change); **(b)** the 1680 MiB bf16 backing of the fully-fp8
prefill roles (needs decode also fp8 — a separate board, deferred; it is the
named Board-B next consumer). This round attacks (a).

## C — Candidate: GPU-quant + CPU-stage + empty_cache + repack

`ANE_QWEN35_FP8_LOWMEM_PREP=1` (default). Quantize each masked role weight on the
GPU (exact e4m3), move the small result to CPU inside the loop; after the loop no
persistent fp8 is GPU-resident so `empty_cache` reclaims every transient segment;
re-upload the packed fp8. Reserved-after-prep **8502 → 4978 MiB** (frag tail 24
MiB); fp8-hash identical ON vs OFF (`runs/.../hash_lowmem`, both `28c15b19`).

### Board A — same-session A/B (median-of-3, warm, `bench_ollama_std`)

| board | PP@4k prompt_tps | gen@4k tok/s | reserved after prep |
|---|---:|---:|---:|
| C7/C8 board, LOWMEM **OFF** (baseline) | **1166.1** | 78.2 | 8502 (empty_cache→6562, frag 1596) |
| C7/C8 board, LOWMEM **ON** (lever) | **11252.8** | 87.2 | **4978 (frag 24)** |
| ratio | **9.65× (+865%)** | +11.5% | — |

Even against the C8 *best-case warmed* baseline (~10500 t/s), 11253 is **+7% ≥5%**
and deterministic (no crater). Gate `runs/.../gate_lowmem_on.log` **127/128 PASS**,
Paris PASS; negctrl `runs/.../negctrl_lowmem_on.log` **111/128 REJECT**.

### Board B — same-day SGLang fp8 (unload, `ane-anchors`, mem-fraction 0.5)

`measure_sglang.py --quantization fp8 --input-len 4096 --output-len 64 --batch 1`
(prefill CUDA graph auto-disabled by SGL; prefill eager, per C4). Warm prefill
median-of-3 = **15697 prompt_tps** (15770 / 14848 / 15697):
`runs/.../sgl_fp8_anchor.log`.

- omoe fp8 board (lever ON) **11253** / SGL fp8 **15697** = **0.72×**. SLA ×0.95
  (14912) **unmet**. SGL re-anchored *faster* today than the C8 12338 (recipe:
  "SGL drifts, re-anchor same-day"); the omoe number *rose* (crater→11253), the
  ratio fell only because SGL rose.
- Structural residual unchanged: omoe holds **5.3 GB** additive bf16+fp8; SGL one
  **~3.16 GB** fp8-native stack (~0.5 mem-fraction). This lever removes the
  fragmentation tail, not the residency asymmetry, so Board B stays footprint/
  bitwidth-bound.

## recipe_outcomes

- `prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater` = **DID_NOT_HOLD** —
  the crater *mechanism* (VRAM-edge, fp8 weight-prep transients) reproduced, but
  the recipe's *fix* (empty_cache → "deterministic 5.2 GB, ~10500 warmed") did
  **not** hold on this box: empty_cache left a 1596 MiB fragmentation tail
  (reserved 6562, not 5.2 GB) and PP still cratered (1166). Superseded by the
  new `...cpu-stage-defrag` recipe which reclaims that tail.
- `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` =
  **HELD** — pinning `ANE_FP8_GEMM=rowwise` was necessary (contract does it) and
  the Board-B residual attribution (SGL one fp8 CUTLASS GemmUniversal on all
  roles vs omoe's still-bf16 projections; SGL wins even running prefill eager)
  reconfirmed: SGL fp8 15697 vs omoe 11253.
- `prefill-fp8-role-widen-unblocked-by-triton-actquant` = **HELD** — the composed
  opt-in board `mlp_gate_up(0-14,16-23)+gdn_out+gdn_qkv` gates **127/128 = bf16**
  exactly as the recipe claims; it is the substrate this footprint lever runs on.
  Did not widen further (C8 STOP / forbidden).

## Variants kept

- `_prepare_prefill_fp8_weights` LOWMEM path (default-ON, `ANE_QWEN35_FP8_LOWMEM_PREP=0`
  kill) — VERDICT WIN in the method docstring. bf16 default never enters this
  method; fp8 bytes byte-identical to the GPU path.
- Rejected CPU-side-*quant* variant is NOT kept in source (it fails the gate);
  its razor is documented in the recipe `failure-modes` so the next worker
  doesn't repeat it.

## STOP / reopen

Board B ×0.95 is unmet and reopens only with a **one-copy** board: drop the 1680
MiB bf16 backing of the fully-fp8 prefill roles by making **decode** also fp8 on
`mlp_gate_up/gdn_out/gdn_qkv` (a separate razor-gated board — non-monotonic, must
re-gate the composed prefill+decode fp8 board), or host-offload the bf16 backing
between prefill capture and decode reload without a per-token PCIe tax. Not this
round (footprint attack (a) only).

TASK-DONE prefill-fp8-footprint-close-sgl

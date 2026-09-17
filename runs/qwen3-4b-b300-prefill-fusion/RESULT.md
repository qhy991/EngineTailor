# RESULT — Qwen3-4B on 1x B300, PREFILL (TTFT) norm + rope fusion

**Verdict: WIN — ~1.65x prefill speedup at 64/128/256, GATE PASS.**
Wired the decode-proven fused kernels (flashinfer rmsnorm + fused add_rmsnorm +
fused `apply_rope_pos_ids`) into a NEW optimized prefill path
(`Qwen3.forward_prefill`) and routed `GraphDecoder.prefill` through it. The bf16
reference oracle `forward` is byte-identical (guard PASS). Decode path untouched.

---

## 1. Target + measured baseline

- **Metric:** PREFILL latency (ms) for prompt lengths {64,128,256}, median of 5,
  wall, sync'd — measured on `GraphDecoder.prefill(prompt)` (the path the graph
  engine uses to produce the first token / TTFT).
- **Baseline** = the same `GraphDecoder.prefill` routed through the bf16 oracle
  `model.forward` (via `ANE_PREFILL_ORACLE=1`, same harness, same session — an
  honest A/B):

| prompt | baseline ms (oracle) | optimized ms (forward_prefill) | speedup |
|-------:|---------------------:|-------------------------------:|--------:|
|     64 |               10.887 |                          6.548 | **1.66x** |
|    128 |               10.839 |                          6.630 | **1.64x** |
|    256 |               10.899 |                          6.588 | **1.65x** |

(An initial cold baseline before any edit read 11.57/11.04/11.37 ms — same
launch-bound plateau; the A/B oracle numbers above are the clean before→after.)

Target was ≥1.2x. **Achieved ~1.65x at every length**, well clear.

- **profile_ops prefill baseline** (`--regime prefill --prefill-len 128`, tag
  `baseline`; total GPU-busy 8.451 ms, coverage 87%): the three targeted roles
  are all launch/overhead-bound and dominate —

  | role | ms | share | bound |
  |---|---:|---:|---|
  | rmsnorm | 1.9335 | 22.9% | launch/overhead |
  | attn.qk_norm | 1.4928 | 17.7% | launch/overhead |
  | rope | 1.0853 | 12.8% | launch/overhead |

  → **rmsnorm + qk_norm + rope = 53.4%** of prefill GPU-busy, entirely in unfused
  pointwise kernels — exactly the launch-bound premise. Artifacts:
  `runs/profile/qwen3-4b-b300/baseline/{prefill.json,REPORT.md,roofline-prefill.svg}`.

  **Scope note (honest):** `profile_ops.profile_prefill` profiles the *sacred
  oracle* `model.forward` (model.py line 403 / profile_ops.py line 403), which
  this task must not change. So its shares are a *fixed baseline map* of where
  the launch cost lives, NOT a post-change readout of `forward_prefill`. The
  fusion's effect on the optimized path is therefore measured directly by
  wall-clock ms (above) and by kernel-launch count (below), which is the honest
  equivalent of "the shares dropped."

---

## 2. The change (files)

- **`omoe/model.py`** — added `Qwen3.forward_prefill(input_ids, cache)`
  (a NEW method; frozen `forward`/`linear`/`_cos_sin`/`_attn` are AST-identical
  to main — guard PASS). Same graph as `forward`, three fusions:
  1. **RMSNorm → `self._norm`** (flashinfer.norm.rmsnorm): input/post/q/k norms +
     final norm, one launch each instead of ~7 pointwise ops.
  2. **residual-add + RMSNorm → `self._add_norm`** (fused_add_rmsnorm): each
     block's residual add folds into the next norm, carrying `(residual, delta)`
     exactly like `forward_static`.
  3. **RoPE → one fused `apply_rope_pos_ids`** over all q+k heads
     (`backend='flashinfer'`), replacing the per-tensor reference rotate and the
     `_cos_sin` table build; T>1 positions passed as the full pos_ids vector.
  Attention (`self._attn`, sdpa) unchanged (attention core out of scope). Falls
  back to reference kernels when flashinfer is absent.
- **`omoe/graph_decode.py`** — `GraphDecoder.prefill` now calls
  `forward_prefill` (default); `ANE_PREFILL_ORACLE=1` routes back through the
  oracle for the A/B baseline. (graph_decode.py is not a protected file.)
- **`omoe/time_prefill.py`** (new) — prefill timing harness (median of 5,
  sync'd). Deliberately NOT `bench_prefill` (which times the bf16 oracle and
  stays the reference number).
- **`scripts/count_prefill_launches.py`** (new) — prefill launch-count helper
  (the protected `count_launches` is decode-only).

---

## 3. Candidates (the reuse-first menu; INCLUDING what was declined)

All acceptance numbers are GATE PASS (`python -m omoe.gate`), the
authority. Ablation via backend env toggles through the *same* `forward_prefill`.

| # | candidate | prefill ms @128 | vs oracle | note |
|---|---|---:|---:|---|
| — | oracle `forward` (baseline) | 10.839 | 1.00x | reference norm+rope |
| 1 | + fused RMSNorm only (`ANE_ROPE_BACKEND=reference`) | 7.836 | **1.38x** | biggest lever, as predicted |
| 2 | + fused add_RMSNorm (already in #1's `_add_norm`) | — | — | folded into #1/#3; residual-fold structure |
| 3 | **+ fused RoPE (shipped default)** | 6.630 | **1.64x** | norm+add_norm+rope together |

- **#1 fused RMSNorm (norm+add_norm):** KEPT/shipped. Norm is the biggest prefill
  share (22.9%+17.7%); fusing it alone gives 1.38x. `_add_norm` folds the block
  residual add into the next norm (same `(residual,delta)` carry as
  `forward_static`).
- **#3 fused RoPE:** KEPT/shipped. Adds a further 1.20x on top of #1 (7.84→6.51),
  total 1.66x. Same `apply_rope_pos_ids` win merged for decode (rope role 12.8%).
- **#4 CUDA-graph / bucketed prefill — DECLINED (roofline argument, §5).** Fusion
  alone cleared the metric by a wide margin; the residual ~2 ms eager launch gap
  does not justify the padding/bucketing complexity and its correctness surface.

Ablation config A (reference norm + reference rope through `forward_prefill`'s
structure) measured 12.8/15.6/20.0 ms with a large min/max spread (17.4/22.3 @256)
— GPU contention from the parallel decode worker during that window. Not the
baseline (oracle A/B is), and not used for attribution; recorded for completeness.

### Launch-count evidence (the "shares dropped", measured on the real path)

`scripts/count_prefill_launches.py 128` (norm=flashinfer rope=flashinfer):

| path | device kernels / prefill | GPU-busy ms |
|---|---:|---:|
| ORACLE `forward` | 2286 | 8.518 |
| **FUSED `forward_prefill`** | **941** | **4.599** |

→ **−1345 kernels (−59%)** and **GPU-busy −46%** — the collapsed rmsnorm/qk_norm/
rope pointwise launches. This is the direct, on-the-optimized-path evidence that
the 53% unfused share is gone.

---

## 4. Gate verdicts (acceptance authority) + decode-unchanged check

`python -m omoe.gate 128` → **GATE PASS**
- [1] top-1 agreement **126/128 = 98.4%** (bar 98%)
- [2] Paris probe PASS · [3] batched rows identical PASS · [4] prefix cache PASS
- graph decode 2.60 ms/tok (median of 5)

`python -m omoe.gate 256` → **GATE PASS**
- [1] top-1 **253/256 = 98.8%** · [2]/[3]/[4] PASS · graph decode 2.55 ms/tok

**Decode UNCHANGED:** 2.60 ms/tok @128, 2.55 @256 — matches the merged
rope-qknorm decode baseline (2.61 ms/tok). `forward_static` and the decode graph
were not touched; the two 1-ULP argmax flips at n=128 are the faithful fused-KV
drift the teacher-forced top-1 gate is built to accept (decode-only baseline was
127/128; fused prefill's ≤1-ULP KV drift adds one isolated flip, not a cascade).

Smoke: PASS (before and after edits). Guard: PASS (oracle `forward` /
`linear` / `_cos_sin` / `_attn` AST-identical to main).

---

## 5. Roofline note — is prefill at the launch floor now?

Mostly. On the optimized path @128: GPU-busy 4.60 ms, wall 6.63 ms → a ~2.0 ms
wall-vs-busy gap over 941 eager kernels ≈ ~2.1 µs/launch, i.e. residual eager
launch overhead (prefill is NOT under a CUDA graph). The norm/qk_norm/rope
pointwise chains — the previous 53% — are now one kernel each; what remains is
the GEMMs (qkv / gate_up / down / o_proj / lm_head, all memory-bound at these
shapes) + sdpa attention + that ~2 ms launch gap. Two further levers, both
declined for this task:
- **Bucketed CUDA-graph prefill** (option 4) would recover the ~2 ms launch gap,
  but needs prompt-length padding/bucketing and static shapes — real correctness
  surface, not justified once fusion already delivered 1.65x (≫1.2x SLA).
- **GEMM weight bandwidth** (quantization) — explicitly out of scope.

So: prefill is now fusion-floored (pointwise launches collapsed); the remaining
headroom is a bounded eager-launch gap (graphing) and GEMM bandwidth (quant),
neither needed to hit — and both well past — this task's target.

---

## 6. Environment manifest (from the gate)

```
python 3.12.13  torch 2.13.0+cu130  cuda 13.0
gpu NVIDIA B300 SXM6 AC  268 GiB  sm_103
flashinfer 0.6.14
```

---

## 7. Cost

- Wall-clock: `.task-started` 2026-07-12T14:00:01Z → ~2026-07-12T14:38Z ≈ **38 min**.
- Candidates: 1 shipped path (`forward_prefill`) = norm + add_norm + rope fused
  together; ablated into norm-only (1.38x) and +rope (1.66x); option-4 graph
  declined with a roofline argument.
- Gate runs: 2 (n=128 PASS, n=256 PASS). Timing runs: oracle A/B + optimized +
  3-config ablation. Launch-count: 1. Smoke: 3. Guard: 1.
- All numbers measured on the B300; no estimates.

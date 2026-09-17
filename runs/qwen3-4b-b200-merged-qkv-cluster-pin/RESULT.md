# RESULT — qwen3-4b-b200-merged-qkv-cluster-pin

**Verdict: STOP — premise falsified. Merged QKV is already at the cuBLAS
throughput ceiling; there is no 2×2 cluster to "restore."** No runtime change to
`omoe/model.py` (merged-QKV default kept as-is). One doc-only recipe fix so smoke
passes. Reopen requires an *explicit* cuBLASLt/CUTLASS API that beats cuBLAS's
own 2×1 heuristic pick — no such path exists today (CUTLASS's full tactic space,
including 2×2 clusters, was measured and loses).

Branch `task/qwen3-4b-b200-merged-qkv-cluster-pin` (from tip `99c6b81`).
Box: 1×B200, `CUDA_VISIBLE_DEVICES=1`, `flock /tmp/ane-b200-gpu-1.lock`,
`conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.

---

## 1. Premise (from BACKLOG B13 / EXPERIENCE bf16-gemm-tail)

> Merging q(N=4096)+k+v → N=6144 makes cuBLAS drop from `nvjet 2×2` to
> `nvjet 2×1`, eating most of the merge win. Restore the 2×2 cluster (explicit
> cuBLASLt/CUTLASS tile) for ~1–2 ms at B16×512.

## 2. Evidence — the premise is inverted

Shape: batched prefill B16×T512 ⇒ **M=8192, K=2560, N=6144** (q 4096 + k/v 1024×2).
`linear(x,w) = x @ w.t()` = cuBLASLt heuristic.

### (a) cuBLAS kernel pick per N (torch.profiler, `self_device_time_total`)

| GEMM              | N    | cuBLAS kernel                                        | ms/call | TF/s |
|-------------------|------|------------------------------------------------------|---------|------|
| q only            | 4096 | `nvjet_sm100_tst_128x256_64x6_**2x1**_2cta_v_bz_TNT` | 0.1095  | 1569 |
| **merged QKV**    | 6144 | `nvjet_sm100_tst_128x256_64x6_**2x1**_2cta_v_bz_TNT` | 0.1640  | 1571 |
| k/v narrow        | 1024 | `nvjet_sm100_tst_128x256_64x6_**2x2**_2cta_h_bz_TNT` | 0.0305  | 1408 |

The merged N=6144 GEMM lands on the **same `2x1_v` tile as the q-only GEMM**, at
**identical per-flop throughput (~1570 TF/s)**. The `2x2_h` tile is cuBLAS's
**narrow-N** kernel (picked only for N=1024) — a *horizontal* cluster, **not** a
higher-throughput wide-N option we are missing. cuBLAS's heuristic knows both
tiles (it picked `2x2_h` for N=1024) and deliberately selects `2x1_v` for wide N
because it is faster there.

**The profile-aggregate shift the parent saw** (`2x2` total 18.5→16.0,
`2x1` total 4.2→6.5) is **accounting**: merging removes the narrow k/v GEMMs
(which ran on `2x2_h`) and folds them into the wide N=6144 GEMM (on `2x1_v`) at
the same throughput. It is not a cluster downgrade eating the merge win.

### (b) No available GEMM beats cuBLAS for this shape (fast filter)

`flashinfer.mm_bf16(x, w.t(), backend=…)`, M=8192, all bit-exact (maxerr 0.0):

| backend                     | ms/call | TF/s  | vs torch cuBLAS |
|-----------------------------|---------|-------|-----------------|
| **torch cuBLAS (baseline)** | 0.1625  | 1586  | 1.00×           |
| fi cudnn                    | 0.2552  | 1010  | 0.64×           |
| fi cutlass (default)        | 0.3752  | 687   | 0.43×           |
| fi cutlass (**autotuned**, 21 tactics incl. 2×2 clusters) | 0.2302 | 1113 | 0.71× |
| fi cublaslt                 | 0.3385  | 761   | 0.48×           |
| fi tgv                      | 2.9479  | 87    | 0.06×           |
| fi auto                     | 0.3197  | 806   | 0.51×           |

CUTLASS's **full autotuned tactic space — which includes explicit 2×2 cluster
tiles — peaks at 1113 TF/s, 29% below cuBLAS's 2×1 pick.** This is direct
evidence that a 2×2 cluster is *not* the missing win: the tactic exists, it was
measured, and it loses.

### (c) cuBLASLt workspace override does not change the pick (lever #1)

`CUBLASLT_WORKSPACE_SIZE=256KB` → still `2x1_v`, 1574 TF/s. No knob (workspace,
`preferred_blas_library`) reaches a different tile — cuBLAS already picks the
fastest one.

### (d) Splitting the narrow dims back regresses (lever #3)

Interleaved round-robin A/B, median of 200 (M=8192):

| path              | ms/call | TF/s   | ms/pf (36L) |
|-------------------|---------|--------|-------------|
| **merged N=6144** | 0.1714  | 1504   | 6.170       |
| split 3 GEMMs     | 0.1869  | 1379   | 6.728       |

Merged is **+0.558 ms/pf faster** than split-back (1.09×). Splitting k/v out to
their own `2x2_h` narrow tiles is **slower** — it confirms the parent's
merged<split finding and kills lever #3.

## 3. Judge

All four levers exhausted within budget (≤4 candidates):

1. cuBLASLt workspace/heuristic override → no change (still fast `2x1_v`). ✗
2. FlashInfer cudnn/cutlass/tgv/cublaslt (+ CUTLASS autotune, 2×2 in space) → all
   30–94% slower than cuBLAS. ✗
3. Split-back narrow dims → +0.56 ms/pf regression. ✗
4. (implied) — no CUTLASS/FI dense bf16 GEMM exposes a 2×2 tile that beats cuBLAS. ✗

**Ceiling of this lever is ~0 ms, not the 1–2 ms in B13.** The merged QKV GEMM is
already at the cuBLAS bf16 throughput ceiling this box reaches (~1570 TF/s = the
same as the q-only projection). WIN bar (B16×512 ≤49.0 ms **or** ≥1.0 ms faster)
is unreachable via cluster shape — there is no degraded cluster to fix.

**REOPEN only if:** upstream ships an explicit cuBLASLt algo/cluster override (or
a CUTLASS/FlashInfer SM100 dense bf16 GEMM) that is *measured* to beat cuBLAS's
`nvjet 2x1_v` for (M=8192, K=2560, N=6144). The 2×2 tactic is already in the
CUTLASS space today and loses — reopening needs a *new, faster* kernel, not a
different way to select an existing one.

## 4. Verification

- `python -m omoe.smoke` → **PASS** (after the recipe verdict-schema fix below).
- `python -m omoe.gate` (n=128) → **GATE PASS, all 8 stages.** Stage-1 127/128
  =99.2%; stage-2 B16 508/512=99.2%; stage-3 B64 2035/2048=99.4%; **stage-4
  batched-prefill-B16-T128 506/512=98.8%** (byte-identical to the tip board
  recorded for bf16-gemm-tail); stage-6 "Paris" probe PASS; stages 5/7/8 PASS.
  Runtime unchanged from tip, so the board is identical to tip's.
- No `omoe/model.py` / oracle / harness edits. `ANE_BP_MERGED_QKV=1` default and
  its `=0` kill switch are untouched.

## 5. Files

- `recipes/header-jit-source-fusion.md` — **doc-only**: `verdict: WIN (method)` →
  `verdict: WIN` (schema is `WIN|ANTI|CONDITIONAL`). Pre-existing smoke
  STRUCT-FAIL from commit `d9e7203`, unrelated to this task; fixed so smoke PASSes.
- `scratch/bench_qkv_cluster_pin.py` — new: cuBLAS vs FlashInfer-backend microbench
  + kernel-name profile for the merged shape.
- No runtime code changed.

## 6. Key lesson

A profile-**aggregate** shift between two named kernels (2×2 total down, 2×1 total
up) is not a per-op regression — merging N-dims moves work *between* kernel
families at the *same throughput*. Score cluster claims on **per-flop TF/s of the
specific GEMM**, and confirm a "missing" tile is actually faster by putting the
alternative in the CUTLASS autotune space and *measuring* it — here 2×2 was in the
space and lost to cuBLAS's 2×1 by 29%. cuBLAS's `2x1_v` is the wide-N tile and
`2x2_h` is the narrow-N tile; both are correct heuristic picks, not a mistake to
override.

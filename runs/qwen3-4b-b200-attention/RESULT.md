# RESULT — Qwen3-4B / B200 / decode attention (task/qwen3-4b-b200-attention)

## Verdict

**No reuse kernel yields a verified win on the decode metric — because attention
is not on the critical path.** Roofline + profile show decode attention is
~0.29 ms/tok of GPU time (~2% of the 13.63 ms/tok metric); the path is
GEMM/weight-memory-bound. The two natural reuse candidates (flashinfer
`single_decode`, length-aware sdpa) are recorded as **REJECTED** variants with
their measured reasons. The decode path stays on the current masked `sdpa`.
`model.py` is **unchanged**; changes are confined to `ops/attention.py`
(portfolio + a runnable decode self-test). **GATE PASS** on the branch.

## Target metric + baseline

- Metric: graph-path decode ms/token, batch=1 (the gate's stage-5 median-of-5).
- `main` baseline (this branch, pre/post edits — model path untouched):
  **13.63 ms/tok** (median of 5, min 13.61 / max 13.65), top-1 127/128 = 99.2%,
  GATE PASS. Re-run after edits: **13.61 ms/tok**, top-1 99.2%, GATE PASS
  (identical within noise — confirms `ops/attention.py` edits don't touch the
  decode path).

## Is attention even on the decode path? (profile — measured)

Per-token GPU **device**-kernel breakdown of one `forward_static` step
(idx≈89, max_len=166; leaf CUDA kernels, de-double-counted from aten wrappers):

| kernel group | ms/tok | share of device-busy |
|---|---|---|
| GEMMs (nvjet cuBLAS/cutlass) | ~2.27 | ~50% |
| **attention (cudnn flash sdpa)** | **0.29** | **~6% of device-busy / ~2% of the 13.63 ms/tok metric** |
| rmsnorm (flashinfer, merged) | 0.33 | ~7% |
| rope/elementwise/index_copy/cat/silu/add | ~1.6 | rest |

Attention is a single `cudnn_generated_fort_native_sdpa` kernel per layer,
0.29 ms/tok total across 36 layers. **Even reducing attention to zero caps the
win at ~2% of the metric.** Roofline (CALIBRATION §2) agrees: KV read is
~24 MB/token vs 8.8 GB of weights = ~0.27% of memory traffic; decode is
weight-memory-bound, not attention-bound.

## Candidates (all REJECTED — with numbers)

Op-level decode-shape bench (B200, per-call incl. launch; 1 query, GQA 32→8,
valid KV inside a padded max_len buffer). Reproduce:
`python -c "from omoe.ops.attention import decode_selftest; decode_selftest()"`
for correctness, and the timing figures below from the same shapes.

| kv_len | cur sdpa(full+mask) | length-aware sdpa | flashinfer single_decode | flashinfer +TC |
|---|---|---|---|---|
| 90  | 19.3 us | **16.2 us (1.19x)** | 17.2 us (1.12x) | 28.4 us (0.68x) |
| 128 | 19.3 us | **16.2 us (1.19x)** | 18.5 us (1.04x) | 16.4 us (1.18x) |
| 256 | 17.4 us | 18.1 us (0.96x) | 35.7 us (0.49x) | 17.3 us (1.01x) |
| 384 | 29.8 us | **16.8 us (1.77x)** | 38.2 us (0.78x) | 32.2 us (0.92x) |

All paths are numerically faithful to the fp32 reference (max_err ~1e-3, same
class as the current sdpa) — correctness is **not** the blocker.

### 1. `flashinfer_single_decode` (`flashinfer.decode.single_decode_with_kv_cache`) — REJECTED
- **Importable**: yes, flashinfer 0.6.14.
- **Not graph-capturable AND correct at once.** The kernel takes `kv_len` as a
  *tensor shape*, not a runtime value/mask. Under a static CUDA graph the shape
  is fixed at `max_len`, so it attends the zero-padding rows → **WRONG**:
  measured err **0.20** (full padded buffer) vs **0.0019** (valid slice).
  Feeding only the valid slice needs a dynamic shape → a host sync (`.item()`)
  → illegal inside a captured graph.
- **Not faster anyway**: 0.49x–1.18x vs the current sdpa at decode shapes
  (mostly slower); cudnn's flash-sdpa already wins here. `use_tensor_cores=True`
  is inconsistent (0.68x–1.18x).
- A correct-and-captured flashinfer decode would require paged KV + the
  `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` (large integration) for a
  ~2% theoretical ceiling that the profile says isn't there — not justified.

### 2. `sdpa_length_aware` (attend only the valid KV prefix, no mask) — REJECTED
- The cheap intermediate; consistently faster op-level (**1.19x–1.77x**) and
  numerically identical to the current sdpa.
- **Cannot be CUDA-graph-captured**: valid length is `idx+1` with `idx` a
  runtime GPU tensor; `k_buf[:idx+1]` needs a host sync — illegal in a captured
  graph. Inapplicable to the gate's static-graph decode path. Kept as a variant
  because it becomes the right choice if the path ever drops the graph or moves
  to paged KV with a runtime seq_len.

### 3. `flash_attn` (`flash_attn_with_kvcache`) — UN-IMPORTABLE
- `import flash_attn` → `ModuleNotFoundError: No module named 'flash_attn'`
  (re-confirmed; matches prior RESULT history). Noted and skipped.

## Winner

None. The correct engineering decision is to **keep the current masked `sdpa`**
on the decode path. Per PHILOSOPHY ("custom code is earned by a measured gap"):
reuse itself shows no gap-win here, and the roofline says none exists. The
attempt is recorded as two runnable REJECTED variants in `ops/attention.py` with
VERDICT docstrings + `decode_selftest()`.

## Roofline note — where the win actually is

Attention is **off** the critical path for this target (batch=1, short context).
The decode metric is dominated by:
- **GEMMs / weight loading** (~2.27 ms/tok device, 50% of device-busy) — the
  memory-bound floor is ~1.1–1.6 ms/tok (8.8 GB weights ÷ ~5.6–8 TB/s).
- **Per-kernel scheduling gaps** under the CUDA graph — device-busy sums to
  ~4.5 ms/tok but the wall metric is 13.6 ms/tok, so ~9 ms/tok is inter-kernel
  gap across ~4581 kernels. Reducing kernel **count** (fusion) wins
  super-linearly here (cf. the merged rmsnorm fusion). Attention is 1 kernel of
  36 layers; fusing/replacing it moves the metric by ~2% at most.

Next headroom is in the GEMMs and kernel-count reduction, not attention.

## Environment manifest (from the gate)

```
python 3.12.3  torch 2.12.0.dev20260408+cu128  cuda 12.8
gpu NVIDIA B200  178 GiB  sm_100
```

## Cost

- Wall-clock: `.task-started` 2026-07-12T02:15:58Z → 2026-07-12T02:50:12Z ≈ **34 min**.
- Candidates tried: **3** (flashinfer single_decode, length-aware sdpa,
  flash_attn[un-importable]); flashinfer TC path measured as a sub-variant.
- Gate runs: **2** (baseline + post-edit confirmation); both GATE PASS.
- Op-level decode benches: 2 scratch sweeps + the in-repo `decode_selftest()`.

## Files changed

- `omoe/ops/attention.py`: added `sdpa_length_aware` and
  `flashinfer_single_decode` variants (both with VERDICT docstrings), a
  `flashinfer` import guard, and a runnable `decode_selftest()`; registered both
  in the `attention` Op. **No change to `model.py` or any judge.**

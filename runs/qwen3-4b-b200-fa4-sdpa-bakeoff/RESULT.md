# RESULT — FlashAttention-4 (Cute) vs cuDNN SDPA bakeoff — Qwen3-4B / B200

**VERDICT: STOP (valid success).** No installable attention backend beats cuDNN
SDPA enough to clear either WIN bar at the primary board (B16×T512). FA4/Cute is
graph-capturable, numerically faithful, and marginally faster, but its edge over
cuDNN is **launch overhead that vanishes under the captured CUDA graph** — on
kernel GPU-time the two tie at T=512. cuDNN's flash SDPA is already at roofline
for this compute-bound causal-GQA shape. Delivered: opt-in `ANE_BATCHED_ATTN=fa4`
lever (gate-verified, default OFF) + the survey table below.

## Bottleneck / evidence

Task premise: after the qknorm-fuse WIN, sdpa is ~3.06 ms (~6% share) of the
~49.8 ms B16×T512 batched-prefill graph-replay wall. Recoverable ceiling ≈ that
share. Measured what a swap actually recovers.

- **Isolated microbench, EXACT layout** (B16, T512, H32, H_kv8, D128, causal
  GQA, bf16; N=8192), **CUDA-event GPU-time** median-of-200
  (`scratch/bench_fa4_sdpa.py`):

  | backend | ms (GPU-time) | maxabs vs cuDNN | speedup | notes |
  |---|---|---|---|---|
  | sdpa **cuDNN** (default) | 0.0686 | 0.0 | 1.000× | incumbent; default SDPBackend fires cuDNN |
  | sdpa FLASH | 0.1888 | 4.9e-4 | 0.363× | forced flash backend — much slower here |
  | sdpa EFFICIENT | FAIL | — | — | "No available kernel" (GQA + D=128 unsupported) |
  | **FA4/Cute dense** | 0.0686 | 4.9e-4 | **1.001×** | graph-capturable (replay maxabs 0.0); **ties cuDNN** |
  | FA4/Cute varlen | 0.0805 | 4.9e-4 | 0.853× | cu_seqlens packed; varlen-merge overhead |
  | flashinfer ragged | 0.2744 | — | 0.250× | known loser, **confirmed** (4× slower) — not re-explored further |

  Wall-clock (`perf_counter`, includes CPU launch) told a *different, misleading*
  story: FA4 dense 0.064 vs cuDNN 0.099 ms → "1.54×". That gap is **launch
  overhead**, erased for both under a captured graph — hence the GPU-time tie.

- **Smaller T is where FA4 has real GPU-time headroom** (kernel launch/tail-
  bound, not roofline-bound): T=128 FA4 dense **1.773× GPU-time** — but there
  attention is a tiny wall share, so the absolute e2e saving is still small.

- **E2E — pure graph-replay prefill wall, same-session A/B**
  (`scratch/bench_prefill_wall.py`, median-of-60):

  | board | cuDNN (sdpa) | FA4/Cute | Δ (FA4 saves) | ratio |
  |---|---|---|---|---|
  | **B16×T512** (primary) | 49.79 ms | 49.47 ms | **+0.33 ms** | 1.007× |
  | B16×T128 | 13.40 ms | 13.03 ms | +0.37 ms | 1.028× |

  The 0.33 ms is output-copy elimination (FA4 emits token-major NHD → no
  SDPA-style output transpose+reshape copy), **not** a faster kernel.

## WIN bars — both missed

- **WIN #1** (≥0.8 ms B16×T512 wall improvement + gate PASS): got **+0.33 ms**
  (1.007×). MISS.
- **WIN #2** (≥1.10× microbench at exact T=512 layout + e2e ≥0.5 ms + gate PASS):
  got **1.001×** microbench GPU-time. MISS (T=128's 1.77× is off-board and its
  e2e saving 0.37 ms < 0.5 ms too).

## Correctness — gate PASS both paths (acceptance authority)

`python -m omoe.gate 128`, B200, GPU3:

- **FA4 path** (`ANE_BATCHED_ATTN=fa4`): top-1 127/128=**99.2%**; distinct-B16
  99.0%, distinct-B64 99.6%, bprefill-B16-T128 99.4%; qk-toggle, Paris probe,
  batched, prefix all PASS. `graph decode 2.73 ms/tok`. **GATE PASS.**
- **Default path** (unset → cuDNN): top-1 127/128=**99.2%**; `graph decode 2.77
  ms/tok`. **GATE PASS** — confirms the added opt-in branch does not regress the
  default. FA4 maxabs 4.9e-4 vs cuDNN is the standard bf16 flash-vs-cudnn class
  (identical to sdpa-FLASH), a ≤1-ULP-faithful diff the teacher-forced gate
  accepts.

## What was tried (levers) & why STOP

1. `flash_attn.cute.flash_attn_varlen_func` (packed cu_seqlens) — installs, runs,
   faithful, but **slower** than cuDNN (0.85× GPU-time): varlen-merge overhead.
2. `flash_attn.cute.flash_attn_func` (dense, in-kernel causal GQA) — the best
   candidate: graph-capturable, faithful, **ties** cuDNN GPU-time at T=512.
3. Torch SDPA backends — default already dispatches **cuDNN** (the incumbent);
   FLASH is 0.36×, EFFICIENT has no kernel for GQA+D128.
4. flashinfer ragged — one-line re-confirm of the known ~4–6× loser.

No CUTLASS/ThunderKittens SM100 prefill was pursued: with FA4 (the strongest
SM100 flash kernel available) only tying cuDNN on GPU-time, the incumbent is at
roofline for this shape and another same-precision kernel cannot beat it. Budget
respected (≤4 backends, <5h).

## Recipe consulted / produced

- Consulted `recipes/sdpa-layout-dispatch` (WIN): **held** — layout decides
  dispatch; verified default SDPA fires cuDNN and forced-backend A/B (FLASH/
  EFFICIENT) confirmed the silent-fallback mechanism.
- Consulted `recipes/attention-decode-kernel-swap` (ANTI, "op-fast kernels not
  graph-capturable"): **did NOT hold for FA4** — FA4/Cute *is* graph-capturable
  (replay maxabs 0.0). The blocker here is roofline, not capture.
- Produced `recipes/attn-backend-gputime-under-graph` (ANTI): measure CUDA-event
  GPU-time (not eager wall-clock) when the production path is graph-captured — a
  candidate's wall lead is launch overhead the graph already erases.

## Reopen conditions

Longer T (≥2k) or larger H making attention a bigger, less-roofline-bound share;
or a backend exposing an fp8/quant epilogue cuDNN lacks (only then could B14
fp8-out re-open, on top of a kernel that first beats cuDNN — not the case here).

## Artifacts

- Opt-in path: `omoe/graph_decode.py` (`_fa4_attn_for`, `ANE_BATCHED_ATTN=fa4`;
  default `sdpa` unchanged; oracle `_attn*` untouched).
- Benches: `scratch/bench_fa4_sdpa.py`, `scratch/bench_prefill_wall.py`.
- Recipe: `recipes/attn-backend-gputime-under-graph.md` (+ INDEX).

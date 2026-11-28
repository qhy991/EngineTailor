# Common-optimization coverage — MiniMax-H3 / vendored h3.c / M5 Ultra, stage 2 (production length)

**Selected runtime:** `enginetailor/models/minimax_h3/vendor/h3c/`. That is upstream `8974cc05` + D1 + the stage-1
tip `fa12c653`, built by the lane `build.py` and run by `runner.py`.
- C/Objective-C/Metal.
- DiT GEMMs are int8 W8A8 NAX tensor-op kernels (`h3_shaders.metal`).
- DiT attention is MPSGraph BF16 `scaledDotProductAttention`, head-major (`h3_gpu.m:1530-1700`).
- The video VAE decode is 86% MPSGraph linear.
- No MLX and no Python on the inference path.

**Workload.** The owner's production episode: 1 × 243 + 5 × 362 frames at 1344×768. The ruler is m4-water-107
(screen) plus p4-water-362 (confirmation).

**Admission.** Layer E (byte-identical) until phase G wires a calibrated oracle-referenced Layer O. After that, a
non-exact change is admissible only through Layer O plus the agy + Gemini visual review (D6).

**Stage-1 coverage** (`campaigns/minimax-h3-native-m5ultra/OPTIMIZATION-COVERAGE.md`) closed the fixed-cost
mechanisms. Their remaining ceiling at production length is below 1% of a p362 run:
- DiT load 12.56 s = 0.3% of 4711.6 s;
- encoders 9.2 s = 0.2%;
- see `campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md`.

**Status values:** `enabled_verified`, `pending`, `tested_rejected`, `blocked`, `out_of_scope`.

| Mechanism | Scope | Selected source / backend | Evidence | Disposition | Next action |
|---|---|---|---|---|---|
| Graph compilation: local subgraph | per-op MPSGraph executables (SDPA/linear caches per `h3_gpu`) | `h3_gpu.m` `sdpaCache`/`linearCache` | stage-1 census: 50 SDPA spans per step, one fixed shape per process | enabled_verified (upstream) | none |
| Graph compilation: DiT block / step | 50 blocks in one command buffer per step, 20 submissions | `h3_dit.c` step loop | s2 census: idle 0.014 ms of 1072 ms per step (0.001%); host encode ≤ 0.05 s per run | out_of_scope: no host or idle headroom; graph-replay recipes PRECONDITION_FALSE | reopen if the m4 census shows idle > 1% of a step |
| Host scheduling and synchronization | stage pipeline; encoders overlapped with the DiT core load | stage-1 tip | stage-1 trials 4/14; p362 fixed cost < 1% | enabled_verified (stage 1) | none at production length |
| State and allocation reuse | text-encoder buffer recycling, prepared int8 mapping | stage-1 tip | stage-1 trial 20 | enabled_verified (stage 1) | VAE decode allocations: priced inside `small-levers-bundle` |
| Constant and weight preparation | int8 DiT weights and AdaLN tables offline (judge prepare step) | stage-1 tip | stage-1 trials 7/9 | enabled_verified (stage 1) | none |
| Fusion | denoise glue (gate+AdaLN+quantize, qkv+RoPE, fc1+SwiGLU are already fused kernels) | `h3_shaders.metal` | s2 census: removable glue + idle = 0.005% of the suite; glue 2.8% of a step | tested_rejected for exact fusion (stage 1 `denoise-exact-kernels`) | m4 census re-prices the glue share at production N |
| **Attention backend** | DiT self-attention, BF16 MPSGraph SDPA, N ≈ 34.5k (m4) to ≈ 116k (p362) | `h3_gpu_sdpa_bf16` → MPSGraph | p362 two-term fit: attention ≈ 87% of the process; s2: ≈ 107 TF/s ≈ 86% of BF16 peak | **pending**: `m4-kernel-census` (running) → `int8-attention` (O1), `bf16-flash-attention` (O2); both need Layer O | the census measures effective TF/s at production N |
| GEMM backend | int8 W8A8 NAX qkv/out/fc1/fc2 | `h3_shaders.metal` NAX kernels | s2: fc1 ≈ 221 TOPS of 236 (94%) | enabled_verified (upstream); re-tiling is byte-changing and the ceiling is ≤ 6% of GEMM | m4 census confirms the production-M throughput |
| VAE decode backend | video VAE decode, 86% MPSGraph linear | `h3_video_vae.c` | p362: 190.65 s = 4.0% | pending → `small-levers-bundle` (needs Layer O for a different linear route) | after census and G |
| Workload: prefill/decode/batching/prefix reuse | — | — | single-shot video DiT, batch 1, one video per fresh process | out_of_scope | — |
| Workload: quantization | int8 attention (QK/PV) on NAX; W8A8 is already the GEMM default | — | owner route: oracle-referenced gate (D4/D5) | pending: `oracle-gate-determinism` → `oracle-gate-calibration` → `int8-attention` | G phase |
| Workload: step reuse / token reduction / fewer layers | upstream knobs | — | OBJECTIVE: they stay off (they compute less of the model) | out_of_scope | — |
| GPU + ANE/CPU co-execution | DiT GEMM column split | — | GEMM ≈ 13% of p362; ANE FP16 rates bound the gain at ≤ 2.8% of p362 before joins/contention (`evidence/recipe-classification.md`) | out_of_scope (CEILING_BELOW_BAR) | reopen if GEMM > 35% of p362 after an attention change |

Updated 2026-11-28T06:45Z (stage-2 manager, campaign start).

# Common-optimization coverage — MiniMax-H3 / vendored h3.c / M5 Ultra

Selected runtime: `enginetailor/models/minimax_h3/vendor/h3c/` (upstream `antirez/h3.c` `8974cc05` + D1), built by the lane
`build.py`, run by `runner.py`. C/Objective-C/Metal; MPSGraph for some GEMM/SDPA paths and MPP/NAX tensor ops on M5
(`H3_METAL_HAS_TENSOR`, mode `qkv-attn`). No MLX, no Python on the inference path.
Admission: **Layer E only** (byte-identical frames + PCM). Every row's lever must preserve bytes.

Status values: `enabled_verified`, `pending`, `tested_rejected`, `blocked`, `out_of_scope`.
Stage shares are from `evidence/phase0-baseline.md` (v2 A/A trial 1). The suite is 343.7 s.

| Mechanism | Scope | Selected source / backend | Evidence | Disposition | Next action |
|---|---|---|---|---|---|
| Graph compilation — local subgraph | per-op MPSGraph executables (linear/MLP/SDPA/conv caches per `h3_gpu`) | `h3_gpu.m` `linearCache/mlpCache/sdpaCache/convCache` | source | present (upstream); MPSGraph executables are built per process | priced inside `process-startup-compile` |
| Graph compilation — DiT block | one denoise step = 50 blocks in one command buffer | `h3_dit.c` step loop, 1 submission per step | denoise host encode ≤ 0.05 s over 20 submissions (8200 direct dispatches) | not host-bound → replay headroom absent | none unless a census shows GPU idle between dispatches |
| Graph compilation — full denoise step / whole denoise | 20 steps | 20 submissions per run | same | out_of_scope (no host headroom; recipes `iterative-denoise-graph-replay`, `host-constant-hoist-*` PRECONDITION_FALSE) | reopen if the census shows inter-dispatch idle > 5% of denoise |
| Host scheduling & synchronization — stage pipeline | VAE enc → vision → text → DiT load → denoise → audio VAE → video VAE, strictly serial | `h3.c:1260-1625` | fixed cost ≈ 21 s/cell; DiT load text-independent | **pending** → `dit-load-weight-prep` (task `dit-load-prep-b`, running) | then `video-vae-decode` (decoder build during denoise), `fl2va-encoder-overlap` |
| Host scheduling — per-block quantize sync | 150 synchronous begin/submit/wait in `load_core` | `h3_dit.c:692-760`, `h3_gpu.m:913` | DiT load wait 13.7 s of 15.6 s | **pending** (lever 2 of `dit-load-prep-b`) | — |
| State & allocation reuse | per-stage fresh `h3_gpu` + fresh Metal buffers; text enc alloc 47 GiB (peak 3.8), video VAE dec 9.45 GiB | `h3_gpu_tensor_new` (`h3_gpu.m:~560`) | phase0 per-stage alloc column | pending | `text-encoder-path`, `video-vae-decode` |
| Memory residency / first touch | transformer weights mmap(MAP_PRIVATE) + NoCopy on M5; others pread-copied | `h3_gpu.m:604-700` | DiT load wait; cold smoke 3.8 M page faults | **pending** (`dit-load-prep-b` step 1 attributes it) | `dit-int8-offline-prep` if first touch of BF16 dominates |
| Constant & weight preparation | int8 re-quantization of every DiT block in every process; schedule/RoPE tables precomputed once per load | `load_core`, `h3_dit_schedule_precompute`, `prepare_rope` | DiT load 27.3% of suite | **pending** in-process (`dit-load-prep-b`); offline form needs a judge `prepare` step (`dit-int8-offline-prep`, todo) | infra decision after `dit-load-prep-b` attribution |
| Fusion | denoise glue (norm/adaln/gate/rope/cast/int8-input quant) | upstream already fuses several (`h3_gate_adaln_bf16_exact_simd`, `h3_qkv_rope_bf16_coop`, fused int8 inputs) | 8200 direct dispatches / run | pending (unpriced) | `denoise-exact-kernels` census first; exact same-order cuts only |
| Attention & GEMM backend | int8 MLP/QKV/attn-out GEMMs on NAX/MPP; GQA causal + SDPA | `h3_gpu.m`, `h3_shaders.metal` | denoise 46.3% of suite | pending | census vs measured MPP/NAX peak; replacement kernels inadmissible under Layer E unless same reduction order |
| VAE decode backend | video VAE conv/linear/attention, tiled | `h3_video_vae.c` | 10.5% of suite | pending | `video-vae-decode` (non-arithmetic levers first) |
| Process startup | shader compile + pipeline creation per stage (≤ 6 `h3_gpu_create` per process) | `h3_gpu.m:328-420` | unattributed 0.9 s/cell; audio VAE stage incl. its context only 0.37 s | pending (small ceiling) | `process-startup-compile` |
| Workload: prefill/decode/batching/prefix reuse | — | — | single-shot video DiT, batch 1, one video per fresh process (OBJECTIVE) | out_of_scope | — |
| Workload: quantization | int8 weights are upstream default; W8A8 beyond FC2 and `--use-int8-row-fc2` change bytes | — | Layer N unusable | tested_rejected by contract (`w8a8-beyond-fc2` skip_contract_forbidden) | reopen only with a calibrated Layer T (`layer-t-gate`) |
| Workload: step reuse / token reduction / fewer layers | upstream knobs | — | OBJECTIVE refuses them; cannot pass Layer E | out_of_scope | — |
| GPU + ANE co-execution | DiT GEMMs / VAE | — | ANE FP16-only vs BF16; Layer E | tested_rejected by contract (`ane-dit-offload`) | — |

Updated 2026-11-27T11:40Z (manager, campaign start).

## Update 2026-11-27T13:35Z

- **Host scheduling, stage pipeline:** **enabled_verified**. The text-independent DiT core (int8 preparation plus the
  AdaLN schedule) runs on a background thread behind the encoders. Integrated at `1dd32770`; judge trial 4 −7.63%,
  exact.
- **Host scheduling, per-block quantize sync:** pending. It stays inside the background core.
- **Memory residency and first touch:**
  - CPU prefault through the mapping: **tested_rejected**. +22–27 s serial, with no quantize-wait reduction
    (`dit-load-prep-b` §1).
  - Page-cache capacity: **pending**. About 119 GiB read per process is more than the cache holds (trial-4 order
    effect).
- **Constant and weight preparation:** AdaLN tables offline → `dit-adaln-offline-a` (running); int8 weights offline →
  `dit-int8-offline-prep` (todo). Both use the judge prepare step deployed at `a94ed131`.

## Update 2026-11-27T14:36Z

- **Constant and weight preparation, AdaLN tables:** **enabled_verified**. They are prepared offline by the judge
  prepare step and loaded at runtime. Integrated at `509745d5`; trial 7 −16.46% vs the baseline, increment −9.56%.
- **Memory residency, page-cache capacity:** partly addressed. Per-process reads fell by about 22.7 GiB, and the
  cross-process order effect is nearly gone (pair-0 −15.7% vs pair-1 −17.3%).
- **Constant and weight preparation, int8 weights:** pending → `dit-int8-offline-a` (running).

## Update 2026-11-27T15:51Z

- **Constant and weight preparation, int8 weights:** **enabled_verified**. They are prepared offline and mapped
  no-copy at runtime. Integrated at `460790e2`; trial 9 −21.64% vs the baseline, increment −6.20%.
- **Memory residency, mapped prepared weights:** **pending**. Evicted pages are first touched by the GPU in denoise
  step 1 (+2.3–3.3 s per cell) → `int8-residency-prefetch-a` (running).
- **Host scheduling, stage pipeline:** the DiT core is now hidden. The critical path is the encoder chain:
  VAE encoder → vision → text, serial → `fl2va-encoder-overlap`, then `text-encoder-path`.

## Update 2026-11-27T17:25Z

- **Memory residency, mapped prepared weights:** **enabled_verified**. A background 8 MiB `pread` warm-up is
  integrated at `8b91ba56`; trial 12, increment −2.02%.
  - A per-page touch walk was tested and rejected (trial 10: 1.66 GB/s, load window +4.6 s).
  - About 1 s per cell of GPU minor faults remains. A Metal residency set is pending.
- **Host scheduling, encoder chain:** pending → `fl2va-encoder-overlap-a` (running).

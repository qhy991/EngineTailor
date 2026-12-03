# Campaign PLAN — minimax-h3-native-m5ultra-stage3

Objective: `campaigns/minimax-h3-native-m5ultra-stage3/OBJECTIVE.md`
Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
Infra record: `campaigns/minimax-h3-native-m5ultra-stage3/infra/20261203-judge-optin-tier.md`

## Phase order (owner-approved 2026-12-03)

1. **Phase 0 — Infra & A/A (done at init):**
   - `optin-screen` / `optin-confirm` / `review` / `gate_judge --mode optin` / `libproc` fallback / stop-counter fix deployed and pinned.
   - `judge.json` points `lane_branch` to `campaign/minimax-h3-native-m5ultra-stage3` with `noise.m4 = 0.01`, `noise.p362 = 0.01`.
2. **Phase 1 — Track A (Video VAE opt-in options):**
   - `vae-bf16-optin-a`: implement `--use-bf16-vae` (default OFF, FP32 unchanged) in `h3_video_vae.c` + `main.c` + `h3.h` / `h3.c`, submit `optin-screen`, produce `review-pack`, pause for owner `review --decision approve`.
   - `vae-int8-optin-a`: implement `--use-int8-vae` routing the 145 decoder linears through existing NAX W8A8 int8 GEMM, submit `optin-screen`, owner review.
   - `vae-layers-optin-a`: implement `--vae-layers N`, sweep safe layer counts on `m4`, owner review.
3. **Phase 2 — Track C2 (Adaptive cross-step cache):**
   - `adaptive-cache-optin-a`: implement `--adaptive-cache` (TeaCache / TaylorSeer) in `h3_dit.c` + `main.c`, preserving early high-change steps and audio sync; submit `optin-screen`, owner review.
4. **Phase 3 — Track B (Register-resident NAX FlashAttention + modality-protected int8 Attention):**
   - `nax-attn-register-substrate-a` (measurement/op-level): register-resident `cooperative_tensor` online-softmax BF16 FlashAttention kernel in Metal 4 MPP, targeting ≥ MLX anchor (94/79 TF/s) at `N=34900/111350`.
   - `int8-attn-optin-a`: `--use-int8-attention` on top of register-resident substrate with Video×Video int8 QK (and PV study) + audio/text/anchor BF16 protection; submit `optin-screen`, owner review.
5. **Phase 4 — Track C1 (3D Spatio-Temporal Block-Sparse Attention):**
   - `sparse-attn-optin-a`: `--sparse-attention` inside the custom NAX FlashAttention kernel (3D window + Radial/SpargeAttn block skip, anchors + audio + text 100% dense); submit `optin-screen`, owner review.
6. **Phase 5 — Presets & `p4-water-362` qualification:**
   - Combine owner-approved opt-in switches into `--preset fast` / `--preset turbo`, run `optin-confirm` (`m4` + `p4-water-362` + 6×22-frame default exact checks), final owner review, promote to `main`.

## Standing rules

- Every opt-in candidate MUST keep the default (no-flag) path **100% Layer E byte-identical**.
- Never auto-merge a `PENDING_HUMAN_REVIEW` candidate without owner `minimax_h3_judge.py review --trial <N> --decision approve`.
- Re-pins of `JUDGE_CONFIG_SHA256` happen on `main` only; never merge `main` into the lane branch while `gate_judge.py` differs.

## Signature Apple Silicon Roadmap — Heterogeneous GPU + Dual-ANE (Stage 3-late / Stage 4)

To build a distinctive M5 Ultra heterogeneous architecture without fighting the current 84.3% attention bottleneck:

1. **Episode-level GPU (DiT) + Dual-ANE (Async Video VAE Decode & Encoders) Pipeline (`episode-ane-vae-pipeline`, opt-in `--ane-vae-pipeline`):**
   - **Architecture:** In multi-shot episode production (`1×243 + 5×362`), keep the 80-core GPU NAX 100% dedicated to Shot `k+1` DiT denoise while **two dedicated ANE helper processes** (unlocking both 16-core ANEs = `35.6 TF/s` FP16) asynchronously decode Shot `k`'s Video VAE latent (and encode Shot `k+2`'s conditioning).
   - **Hardware fit (M5 Ultra measured):**
     - `cotest` measured `χ ≈ 0%` interference between GPU compute-bound kernels and ANE `T=128` compute.
     - Video VAE decoder linears (`2048×2048` = 8 MB, `2048×6144` = 24 MB, `8192×2048` = 32 MB, `ff1` split into two `2048×8192` = 32 MB ops) fit **exactly inside M5 ANE's `≤ 32 MB / T=128` sweet spot** (avoiding the `≥ 128 MB` cliff).
     - Full `p362` Video VAE decode (~4.65 PFLOPs ≈ ~130 s on dual ANE) is 100% hidden behind Shot `k+1`'s GPU DiT denoise.
   - **ROI:** Once Stage 3 brings single-shot `p362` DiT down to 15–25 min, hiding Video VAE + Encoders on Dual-ANE recovers an orthogonal **+10%–15% episode throughput**.
   - **Placement & Gate:** Lives at the EngineTailor episode-runner layer (preserving single-process `h3c` sandbox rules); verify via concurrency interference probe (GPU DiT slowdown < 1.5%) + Stage 3 `review-pack` owner visual review.
2. **In-DiT GPU + Dual-ANE GEMM Offload (Conditional Reopen Trigger):**
   - Remains parked while DiT GEMM is 9.1% of `p362` (current ceiling < 1.3%).
   - **Reopen trigger:** once Track B + C reduce Attention enough that **DiT GEMM share rises to ≥ 35% of `p362`** (or ≥ 45% of `m4`), re-evaluate coarse-grained dual-ANE offload of independent branches (e.g., `fc1` gate/up split or conditioning projections, chunked at `T=128`, `≤ 32 MB/op`).


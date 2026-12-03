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

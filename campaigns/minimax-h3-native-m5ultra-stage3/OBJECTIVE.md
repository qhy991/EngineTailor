# MiniMax-H3 on Apple M5 Ultra, stage 3: opt-in acceleration profiles with owner human review

**Status:** opened by the owner on 2026-12-03.
- Stage 1 (`campaigns/minimax-h3-native-m5ultra/`): qualified and promoted to `main` (`8a01611f`, vendored `h3c` tip `fa12c653`; 22-frame suite `-28.66%`, `m4-water-107` `-2.92%`, 100% Layer E bit-exact).
- Stage 2 (`campaigns/minimax-h3-native-m5ultra-stage2/`): closed `stopped_incomplete` (`ef69156a`) after both non-exact routes died at automated numeric gate calibration (`int8-QK` audio 2.67× over bar at $k=0$; `VAE BF16` C1 9.6× vs 100×). Stage 2 delivered `p4-water-362` frozen capture (`e7ba33d0`), BF16 oracle store v1, m4 kernel census (attention 72.8% of m4 step / 84.3% of p362 process), NAX attention harness, and VAE frame evaluator.
- Owner inspection (2026-12-03): visual review of the Stage-2 VAE calibration videos showed `k2` (BF16 VAE), `n1` (int8 VAE weights), and `n3` (layer skip) are visually indistinguishable from FP32, while 4-bit `n2` degrades clearly. The owner authorized Stage 3 under an **opt-in + human-in-the-loop review** policy.

## Target and seed

- Same model (`MiniMaxAI/MiniMax-H3`, FL2VA, 134 GB), hardware (`1x Apple M5 Ultra`, `applegpu_g17d`, 80 GPU cores, 96 GB), and native engine (`enginetailor/models/minimax_h3/vendor/h3c/`) as stages 1 and 2.
- **Seed:** `main` at stage-3 initialization (vendored `h3c` equals stage 1's qualified bit-exact tip `fa12c653`).

## Goal and core invariants

**Deliver high-ROI opt-in acceleration options (and validated preset combinations) in `h3c` / EngineTailor that cut production-length (`1344x768`, 107–362 frames) generation time, while keeping the default path 100% bit-exact.**

1. **Default path stays 100% bit-exact (default OFF):**
   - Every new optimization in Stage 3 is **opt-in** (off by default).
   - Running `h3` without any new flag must remain **Layer E byte-identical** to the frozen capture on all cells (`s1–s6`, `m4-water-107`, `p4-water-362`) with zero latency regression.
2. **Coarse automated guardrails + owner human review (Human-in-the-loop):**
   - Stage 2's automated separation gates (100× MSE separation and $k=0$ audio M2 excess) are retired for opt-in options.
   - An opt-in candidate is eligible for owner review (`PENDING_HUMAN_REVIEW`) once it passes:
     - default-path Layer E bit-exactness check;
     - opt-in Layer S sanity (exit 0, frame count/dims, no suspicious stderr, footprint ≤ 84 GB, no escaped processes, no swap growth > 2 GB);
     - opt-in self-determinism (identical `frames_digest` and `audio_pcm_f32le_sha256` across paired runs);
     - real speedup on `m4-water-107` beyond `-noise.m4` against both incumbent and its own default path;
     - coarse collapse guardrail (for VAE opt-ins: bit-exact audio PCM + worst-frame PSNR ≥ 30 dB).
   - Every `PENDING_HUMAN_REVIEW` trial retains `baseline.mp4`, `candidate.mp4`, side-by-side comparison PNGs (first/mid/last/worst frame), and `REVIEW-SUMMARY.md` in `trials/<round>/review-pack/`.
   - **Merge authority:** only the owner upgrades `PENDING_HUMAN_REVIEW` → `ADMITTED_OPTIN` (or `REJECTED_HUMAN`) via `orchestrate/minimax_h3_judge.py review`. `gate_judge.py --mode optin` fails closed without that signed approval.
3. **Measurement cadence (owner 2026-12-03):**
   - **Routine development & per-option human review:** `optin-screen` on **`m4-water-107` × 2 pairs** (~36–55 min; early stop on pair 0 if slower).
   - **Major milestones & stage summary:** `optin-confirm` adding **6 × 22-frame default exact checks + `p4-water-362` × 1 pair** (~2.6 h) and full long-take review pack.

## Optimization tracks and execution order (owner-approved)

Execute in this order so large production wins land early without blocking on the hardest custom Metal kernel:

1. **Phase 1 — Track A: Video VAE opt-in options** (fastest wins, DiT & audio bit-exact)
   - `A1: --use-bf16-vae` — FP32 MPSGraph → BF16 MPSGraph (`m4` ceiling `-6.6%`, `p362` `-2.7%`).
   - `A2: --use-int8-vae` — route the 145 VAE decoder linears through existing NAX W8A8 int8 GEMM (`h3_shaders.metal`), with optional `--enginetailor-prepare` offline quantization.
   - `A3: --vae-layers N` — optional decoder layer thinning (sweep safe counts for owner review).
2. **Phase 2 — Track C2: Adaptive cross-step caching** (works directly on existing MPSGraph SDPA; early 1.4×–1.8× full-resolution win)
   - `C2: --adaptive-cache [mode]` — TeaCache / TaylorSeer adaptive step reuse driven by AdaLN modulation delta (full compute on early high-change steps, adaptive reuse/extrapolation on smooth mid/late steps, preserving audio/video sync).
3. **Phase 3 — Track B: Register-resident NAX FlashAttention substrate + modality-protected int8 Attention** (84.3% of `p362`)
   - `B1` (internal kernel milestone, op-level): register-resident NAX BF16 FlashAttention (`cooperative_tensor` online softmax + simdgroup shuffle, zero threadgroup score tile / loop barriers, `applegpu_g17d` dual-die scheduling), targeting ≥ MLX anchor (94/79 TF/s) and approaching MPSGraph (103/89 TF/s).
   - `B2: --use-int8-attention` — on top of `B1`, run Video×Video blocks (96.9% of tokens) in 236 TOPS int8 QK (and evaluate int8 PV), while **keeping audio (1.1%) + text/anchor (2.0%) blocks in BF16** to protect audio fidelity. Expected `p362` `-15%` to `-35%`.
4. **Phase 4 — Track C1: 3D Spatio-Temporal Block-Sparse Attention** (2.0×–3.0× on `p362`)
   - `C1: --sparse-attention [mode]` — block-level skipping (3D local window + Radial decay / SpargeAttn online pruning) inside the `B1/B2` NAX FlashAttention kernel, **keeping first/last frame anchors + all audio + all text tokens 100% dense**.
5. **Phase 5 — Composed presets & `p4-water-362` stage qualification**
   - Combine owner-approved opt-in flags into user-friendly presets (e.g. `--preset fast`, `--preset turbo`), qualify with `optin-confirm` on `m4` + `p362`, complete owner final review, and promote to `main`.

## Budget and boundaries

- **Window:** 96 h wall clock.
- **Task cap:** 30 tasks (read-only `change_class: measurement` / `archive_only` tasks do not increment `consecutive_stops`).
- **Estimated GPU budget:** ~30–45 GPU h (1 GPU, 1 worker serialized under shared lock).
- **Safety boundaries unchanged from Stage 2:** OS sandbox (`sandbox-exec`), pinned `ffmpeg`/`ffprobe`, static `refuse_process_apis` check, footprint ≤ 84 GB, swap growth ≤ 2 GB, `≥ 8` consecutive exact runs before judging any change adding concurrent GPU allocations/contexts.
- **Campaign gate:** `enginetailor.models.minimax_h3.gate_judge` (`--mode default` for bit-exact changes; `--mode optin` for opt-in changes requiring owner `ADMITTED_OPTIN` review).

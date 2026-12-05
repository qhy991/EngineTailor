# Objective: Qwen4-35B-A3B-FP8 Native Decode Stage 2 — Ceiling Breaker with agy-neon (M5 Ultra)

## 1. Mission & Verified Starting Anchor (`10.71 ms`, `-20.92%` vs oMLX)

Break past the current `10.71 ms` native decode plateau for `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, `~/qwen4-modeldir`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory), using **`agy-neon` (`Gemini 4 Neon High`)** workers managed by **`minimax-m4` (`infini-ai/minimax-m4:high`)**.

**Already Landed & Verified on `main` (DO NOT REGRESS):**
- **oMLX 0.8.2 server anchor:** `13.543 ms` (`e1k 13.071 / e4k 13.622 / e16k 13.858 ms`)
- **Stage 1 Round 1 (`997e9cbd`):** `10.881 ms` (`-19.66%` vs oMLX, 384/384 exact, 0 extra RAM) — PLE FP8 Metal gather, GDN 1-launch fused step, HC compiled write+views+2-in-1 GEMV, MoE 4-in-1+router+combine, zero-pad `BatchQSAKVCache` `masked_decode_sdpa` + `prep_qk`.
- **Stage 1 Rung 6 (`0b5ddc2d`, `QWEN4_OPT_HC_MSL`):** **`10.71 ms`** (`-20.92%` / `1.265x` vs oMLX, 5/5 paired blocks in 2 independent sessions, 384/384 = 100.000% exact, `verify ALL GREEN`).

## 2. Stage-1 Profiling Facts & Retired Dead Ends (DO NOT REPEAT)

From Stage 1's `trace-attach`, `trace-launch3` (397k shader rows), and `REPLAN-2026-12-05.md`:
- **Host leg is already hidden (`0.67 ms`):** engine is GPU-bound (`89.4%` command-buffer occupancy across ~320 buffers/token, median `22.1 us`).
- **GPU idle is `10.6% (~1.10 ms/token)`:** `48.7% (~0.54 ms)` is **`submit->start` after ~2 GPU drains/token (median `276 us` cold restart!)**, `38.2%` host-late, `13.1%` queued stall.
- **Weight byte breakdown (`5.75 GB/token`, `5.28 ms` floor @ `1088.7 GB/s`):**
  - **BF16 dense layers = `4.39 GB` (76% of all traffic!!):** 30L GDN + 10L QSA + 81 HC + 40L shared/router + `lm_head`.
  - **MXFP8 routed experts = `1.04 GB` (18%):** `1.38 ms` measured (`752 GB/s`) vs `0.95 ms` floor; each removed dependent gather dispatch saves `~8.5 us/layer` (`0.34 ms/token`).
- **Retired dead ends (DO NOT re-test):**
  1. Command-buffer packing knobs (`MLX_MAX_OPS_PER_BUFFER`, `QWEN4_EAGER_EVERY`, `set_command_buffer_caps`): rejected 3 independent times (noise or >72 GB OOM).
  2. Shipped 1-layer MTP with strict bit-exact multi-row verify: exact 384/384 but `+47.7%` slower (`11.32 -> 16.78 ms`, acceptance 0.41–0.74 vs 0.85+ break-even).
  3. Pure Python/MLX MoE structural tweaks (`MOE_ACT`, `MOE_VIEW`, `split_proj`): 0.0% / slower.
  4. Guessing `rms_norm` reduction order without reading MLX source (14/972 sites drifted 1 ULP).

## 3. Owner-Authorized Stage-2 Breakthrough Tracks (Worker: `agy-neon`)

**Win bar lowered to `min_e2e_gain = 1.5%` (`0.015`)** so verified paired bit-exact wins auto-merge cleanly and stack!

### Track 1 — Bit-Exact Ceiling Breaker (Default ON, 384/384 = 100.000% exact, target `<= 9.50 ms` / `-30%+` vs oMLX)
1. **GPU Drain Elimination (`~0.3–0.5 ms`):** Pinpoint and eliminate the ~2x `276 us`/token GPU command-buffer drains (`0.54 ms` cold-restart idle bubble) via trace/sync audit (check `BatchQSAKVCache` offset reads, eager dispatch cadence, implicit host waits).
2. **Exact MLX-Source HC Megakernel (`~0.4–0.7 ms`):** Read MLX 0.32.4's actual Metal `rms_norm` kernel source shipped inside the installed wheel (`mlx/include/mlx/backend/metal/kernels/`) and transcribe its exact thread/SIMD reduction order to fuse HC `write + rms_norm + mix` across all 81 sites with 0.0 bit diff.
3. **Exact MXFP8 `gather_qmm` + SwiGLU Epilogue & Grouped BF16 GEMV (`~0.5–0.9 ms`):** Transcribe `mlx/include/mlx/backend/metal/kernels/fp_quantized.h` (following oMLX `moe_verify_gather.py`) to fuse SwiGLU into the `gate_up` MXFP8 gather epilogue (removing 40 x `8.5 us` dependent gather boundaries), plus non-concatenated multi-output BF16 GEMVs for GDN (30L) & QSA (10L) + `dense_sdpa_gate`.

### Track 2 — Owner-Authorized Opt-In Phase 5 Dense-Weight Quantization (Bandwidth-Wall Breaker, target `~6.0–7.5 ms` / `1.8x–2.2x` vs oMLX)
- **Owner explicitly authorizes opt-in quantization** (`QWEN4_DENSE_QUANT=off|w8|q4`, **default `off` MUST remain 100.000% 384/384 bit-exact and `gate_native PASS`**!) targeting the **4.39 GB (76% of decode bytes) BF16 dense layers** (30L GDN projections, 10L QSA projections, 40L shared expert, and optionally `lm_head`, keeping sensitive HC/router weights in BF16).
- **Mandatory Opt-In Quality Gate (Inkling-2 Real-Prompt Standard):**
  1. Default-off `gate_native` **384/384 = 100.000% `GATE PASS` + `CONTROL PASS`** (zero regression on default path);
  2. Opt-in **Layer A Real-Prompt E2E** (long-form commentary from `enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json`, coding, reasoning, bilingual prompts, 256–512 tokens: complete side-by-side quality parity, zero loops/degeneration);
  3. Opt-in **Layer B Long-Context Semantic Needle Retrieval** (reusing `enginetailor/models/inkling2/semantic.py` / `native_semantic.py` design across `4k`/`16k` contexts: full-context exact retrieval pass vs local-tail control);
  4. Opt-in top-1 agreement vs `qwen4-capture.json` and teacher-forced PPL/KL divergence reported transparently in `RESULT.md`.

## 4. Required Skills & Workflow Rules

Every `TASK.md` MUST embed and obey:
- `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-attainable-roofline/SKILL.md`, `skills/enginetailor-launch-graph/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md`, `skills/enginetailor-hillclimb/SKILL.md`, `skills/enginetailor-engine-design/SKILL.md`, `skills/enginetailor-campaign-advisory/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`.
- Single worker serialized on `/tmp/enginetailor-metal.lock`, 1-block fast screen (~20s) before 5-block interleaved AB/BA + `native_smoke` + `gate_native` + `--negative-control`, peak memory <= 72 GB, zero swap growth.
- Note: `python -m enginetailor.smoke` fails in this frozen venv due to pre-existing missing `torch` in `harness.py`; use `native_smoke` + `gate_native` as declared lane authorities.

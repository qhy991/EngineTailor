# Objective: Qwen4-35B-A3B-FP8 Native Decode Stage 4 — Sub-5.3ms Mixed-Q4/NVFP4 & Sub-8ms Certified Exact (M5 Ultra)

## 1. Mission & Verified Starting Anchor (Stage 3 Tip `8fce47c6` on `main`)

Push `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, `~/qwen4-modeldir`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, MLX 0.32.4) to the next decode frontier using **`minimax-m4` (`infini-ai/minimax-m4:high`)** for BOTH manager and workers (stable local `magpie` gateway; **do NOT use `agy-neon`**).

**Verified Starting Anchor on `main` (`8fce47c6`, DO NOT REGRESS):**
- **oMLX 0.8.2 server anchor:** `13.543 ms` (`73.8 tok/s`)
- **Default Bit-Exact Path (`QWEN4_DENSE_QUANT=off`):** **`8.460 ms`** (`118.2 tok/s`, **`-37.53%` / `1.601×` vs oMLX**, `e1k 8.226 / e4k 8.492 / e16k 8.661 ms`, `384/384 = 100.000%` `gate_native PASS`, `CONTROL PASS 50.0%`, `64.36 GB` peak, +0 swap, GPU occupancy **99.19–99.25%**, ~46 CBs/tok).
  - Already landed: R1–R5 Inkling-2 transfers + R6 `QWEN4_OPT_HC_MSL` + Stage 2 `hc-megakernel` (`-11.95%`) + `mxfp8-gather-swiglu` (`-4.64%`) + `moe-down-combine` (`-2.59%`) + Stage 3 `tip-reprofile-graph` (`-3.56%`, fused QSA indexer + SDPA-gate epilogue).
- **Opt-In Full-W8 Path (`QWEN4_DENSE_QUANT=w8_full`, default `off`, `cat_g128`):** **`6.364 ms`** (`157.1 tok/s`, **`-53.01%` / `2.128×` vs oMLX**, `e1k 6.178 / e4k 6.378 / e16k 6.526 ms`, Layer A 5/5, Layer B 5/5, Teacher-forced `364/384 = 94.792%`, `e16k 100.0%`, PPL `1.6299 -> 1.6975`, `66.22 GB` peak, 0.0 MB swap growth).
  - Already landed in Stage 3 (`0f159eea`): 30L GDN + 10L QSA + untied `lm_head` + 40L `shared_expert` W8 (`3.862 -> 1.991 GB/tok`, `-48.44%`) plus kept ablation `w8_full_cat_g128_router_w8` (screened `6.206 ms`, TF `365/384 = 95.052%`).

## 2. Preserved Stage-3 Evidence & Quantified Remaining Headroom

1. **Preserved 9-Mode Q6/Q4/MXFP4/NVFP4 Microbenchmark (`campaigns/qwen4-native-m5ultra-stage4/evidence/microbench-q4-shapes.json` & `a2-q4-microbench-finding.md`):**
   - Across all 4 scoped roles (`3.862 GB` BF16 -> `1.991 GB` `w8_aff_g128` at `3.4718 ms`):
     - `q6_aff_g128`: `1.508 GB`, **`2.7741 ms`** (`-0.70 ms` vs W8, `1.252×`)
     - `q4_aff_g128`: `1.026 GB`, **`2.3341 ms`** (`-1.14 ms` vs W8, `1.487×`)
     - `q4_mxfp4_g32`: `1.026 GB`, **`2.2694 ms`** (`-1.20 ms` vs W8, `1.530×`)
     - **`q4_nvfp4_g16`**: `1.086 GB`, **`2.2394 ms`** (`-1.23 ms` vs W8, `1.550×`)
   - Note: `q4` modes spend slightly more per-byte dequant overhead than W8, so in-engine paired AB/BA + Inkling-2 Layer A/B quality screening MUST adjudicate the winning precision mix (e.g., `q4_nvfp4_g16` / `q4_mxfp4_g32` / `q4_aff_g128` / `q6_aff_g128` on GDN+QSA+shared_expert, keeping `lm_head` at W8 or Q6 if Q4 hurts quality, plus `router_w8` which already showed `-0.13 ms` with *better* TF `95.05%`).
2. **Untouched 40L Hyper-Connection BF16 Weights (`0.686 GB/token`, 11.8% of total weights):**
   - All 80 HC sites (`input_mix_weight_down [256, 8192]` + `input_mix_weight_up [8192, 256]`) remain BF16 (`0.686 GB`). Opt-in W8/Q6/Q4 quantization of HC (keeping `hc_norm`/`block_inject` in BF16) can cut another `~0.33–0.50 GB/token` (`~-0.30 to -0.50 ms`), opening a path to **`< 5.0 ms` (`> 200 tok/s`, `> 2.7×` vs oMLX)** if Layer A/B quality passes!
3. **Untouched Bit-Exact `lm_head` Lever (Inkling-2 Stage-4 Recipe `certified-quantized-screen-for-exact-argmax`):**
   - Default Bit-Exact (`8.460 ms`) still reads `1.017 GB` BF16 for untied `lm_head` (`248320 × 2048`) solely to compute `argmax`.
   - Inkling-2 Stage-4 (`a1c8e7af`, `recipes/certified-quantized-screen-for-exact-argmax.md`) proved that a `q8` screen + rigorous per-group error bound certificate + exact BF16 survivor recheck (median 1 survivor, 0 fallbacks) cuts `lm_head` traffic in half (`1.017 -> ~0.52 GB`, **`~-0.35 to -0.45 ms`**) with **100.000% mathematically constructed exact argmax** — pushing default Bit-Exact from `8.460 ms` toward **`~8.0 ms`**!

## 3. Pre-Authorized Execution Sequence (Execute Autonomously Without Pausing!)

**The owner has ALREADY pre-authorized this exact sequence — execute autonomously with `minimax-m4` workers:**

1. **Direction 1 — `qwen4-native-quant-mixed-q4` (Priority 1, Phase 5 `quant`, opt-in `default_on: false`, `strategic_merge: true`):**
   - Implement opt-in `QWEN4_DENSE_QUANT=q4_mixed` (and screened ablations: `q4_nvfp4`, `q4_mxfp4`, `q4_aff`, `q6_mixed`, with/without `router_w8`, keeping `lm_head` at W8 vs Q6/Q4 per quality).
   - Reuse `campaigns/qwen4-native-m5ultra-stage4/evidence/microbench-q4-shapes.json` (do NOT waste time re-running the identical 9-mode standalone microbench unless adding a new shape/mode).
   - Target: beat `w8_full` (`6.364 ms`) into **`~5.0–5.6 ms` (`178–200 tok/s`, `2.4×–2.7×` vs oMLX)** while passing **default-off 384/384 bit-exact** + **opt-in Layer A (5/5) + Layer B (5/5) Inkling-2 semantic retrieval** + transparent TF Top-1/KL/PPL report.
2. **Direction 2 — `qwen4-native-lmhead-certified-exact` (Priority 2, Phase 2 `tpot` / exact track, `strategic_merge: true`):**
   - Transfer `recipes/certified-quantized-screen-for-exact-argmax.md` to Qwen4's untied BF16 `lm_head` (`248320 × 2048`, `1.017 GB`).
   - Follow the recipe's 4 mandatory steps: (1) census real `||x||_1`, top-1/top-2 logit gaps, and survivor counts; (2) verify epilogue/argmax NaN & tie rules on MLX 0.32.4; (3) test constructed near-ties + full 384-position `gate_native` (`384/384 = 100.000%` exact, zero fallback regressions); (4) 5-block paired AB/BA against `8.460 ms` tip with peak memory `<= 72 GB` (`~64.9 GB` expected) and zero swap growth.
   - Target: **`8.460 -> ~8.0–8.1 ms`** (`-4% to -5.5%` bit-exact win, `~-40%` vs oMLX). Default ON (`QWEN4_OPT_LMHEAD_CERTIFIED=1`) if peak memory `<= 66 GB`, zero swap growth, and `384/384 = 100.000%` + `CONTROL PASS 50.0%` + 100% Layer A/B parity; otherwise opt-in (`default_on: false`).
3. **Direction 3 — `qwen4-native-quant-hc-and-polish` (Priority 3, Phase 5 `quant`, opt-in `default_on: false`, `strategic_merge: true`):**
   - Quantize 40L Hyper-Connection `input_mix_weight_{down,up}` (`0.686 GB` BF16 -> W8/Q6/Q4 inside the HC megakernel or dedicated fused MSL kernel, keeping `hc_norm`/`block_inject` in BF16) + integrate `router_w8` and any remaining `>= 1.5%` seam (e.g., `argmax_bfloat16` parallelization or Layer-1 PLE `0.042 GB`) into a unified fastest opt-in preset (`QWEN4_DENSE_QUANT=fast_max` or extending `q4_mixed`).
   - Target: push opt-in decode below **`5.0 ms` (`> 200 tok/s`, `> 2.7×` vs oMLX)** with full Layer A (5/5) + Layer B (5/5) quality verification!

*(Phase ordering note: `path_bringup`, `tpot` baseline, `ttft` scoped-skip, and `batched` scoped-skip are already established from Stages 1–3; advance directly to Priority 1 (`quant`) or run Priority 2 (`tpot`) cleanly without wasting tasks on re-baselining.)*

## 4. Mandatory Manager & Worker Operational Rules (ENFORCE STRICTLY)

1. **Worker Model Policy (`minimax-m4` ONLY):**
   - `~/.config/enginetailor/agent-pool-qwen4-stage4.json` sets BOTH `manager` and `worker` to **`minimax-m4`** (`claude / infini-ai/minimax-m4 / high`). **Do NOT specify `agy-neon`**; dispatch workers with default `minimax-m4` (or `--member minimax-m4`).
2. **NEVER Mutate a Direction While Its Task Is In Flight:**
   - Calling `set-direction` while a worker is running causes `collect` to refuse the stale direction snapshot and terminally escalate the campaign. Always wait for task completion before updating direction metadata.
3. **NEVER Omit `strategic_merge: true` in `RESULT.md` Frontmatter:**
   - Every verified ENABLE substrate (`default_on: false` for opt-in quant, or `default_on: true` for bit-exact) MUST include `strategic_merge: true` (YAML boolean, NOT string) and all required frontmatter fields (`verdict`, `gate`, `default_on`, `strategic_merge`, `win_bar_met`, `metric_name`, `metric_before`, `metric_after`, `metric_direction`, `regressions`, `direction_id`, `direction_outcome`, `direction_reason_code`, `direction_reason`, `direction_evidence`, `recipe_outcomes`, `summary`), plus final line `TASK-DONE <slug>`, and pass `CUDA_VISIBLE_DEVICES=0 python -m orchestrate.campaign.worker_handoff --slug <slug>` before finishing.
4. **Required Skills in Every `TASK.md`:**
   - Embed `enginetailor-profiling`, `metal-profile-report`, `enginetailor-attainable-roofline`, `enginetailor-launch-graph`, `enginetailor-measurement-design`, `enginetailor-hillclimb`, `enginetailor-engine-design`, `enginetailor-campaign-advisory`, `enginetailor-acceptance`, and reference `enginetailor-e2e-pipeline` / `enginetailor2apxinf` (from newly merged PR #661) for downstream serving-engine parity awareness.
5. **Hard Quality & Resource Guards:**
   - Default-off (`QWEN4_DENSE_QUANT=off`) MUST remain **`384/384 = 100.000%` `gate_native PASS` + `CONTROL PASS 50.0%` + `native_smoke PASS`** with zero regression vs `8.460 ms` and zero extra quant buffers allocated when off.
   - Opt-in quant MUST pass **Layer A (5/5 real prompts, 384 tokens, 0 loops/degeneration) + Layer B (5/5 1k/10k/16k needle retrieval, 0 leaks, 0/4 deep local-tail hits)** + report teacher-forced top-1/KL/PPL and free-running top-1 transparently.
   - Peak memory `<= 72 GB`, zero swap growth, single worker serialized on `/tmp/enginetailor-metal.lock`.
6. **Co-Residency Safety:**
   - Never touch `minimax-h3-native-m5ultra-stage3` files, worktrees, or tmux sessions.

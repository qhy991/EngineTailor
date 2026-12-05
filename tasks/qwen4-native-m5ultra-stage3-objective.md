# Objective: Qwen4-35B-A3B-FP8 Native Decode Stage 3 — Sub-8ms Exact & Sub-6ms Opt-In (M5 Ultra)

## 1. Mission & Verified Starting Anchor (Stage 2 Tip `820eb30c`)

Push `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, `~/qwen4-modeldir`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory) to the next hardware frontier using **`agy-neon` (`Gemini 4 Neon High`)** workers managed by **`minimax-m4` (`infini-ai/minimax-m4:high`)**.

**Verified Starting Anchor on `main` (DO NOT REGRESS):**
- **oMLX 0.8.2 server anchor:** `13.543 ms` (`73.8 tok/s`)
- **Default Bit-Exact Path (`QWEN4_DENSE_QUANT=off`):** **`8.754 ms`** (`114.2 tok/s`, **`-35.36%` / `1.547×` vs oMLX**, 384/384 = 100.000% `gate_native PASS`, `CONTROL PASS 50.0%`, `64.36 GB` peak, +0 swap)
  - Already landed: R1–R5 Inkling-2 transfers + R6 `QWEN4_OPT_HC_MSL` + Stage 2 `hc-megakernel` (`-11.95%`) + `mxfp8-gather-swiglu` (`-4.64%`) + `moe-down-combine` (`-2.59%`).
- **Opt-In W8 Path (`QWEN4_DENSE_QUANT=w8`, GDN+QSA projections only):** **`7.107 ms`** (`140.6 tok/s`, **`-47.52%` / `1.906×` vs oMLX**, Layer A 5/5, Layer B 5/5, Teacher-forced 94.53% 363/384, PPL +0.065, `65.61 GB` peak)

## 2. Quantified Remaining Headroom at `8.754 ms` / `7.107 ms`

1. **Untouched Dense BF16 Traffic (`~1.27 GB/token` still BF16 even under `w8`!) + W4 Compression (`~0.66 GB/token` further cut):**
   - `lm_head` (`[248320, 2048]` BF16, untied): **`1.017 GB`** -> W8 (`0.525 GB`, `~-0.45 to -0.55 ms`) or Q4 (`~0.27 GB`, `~-0.70 to -0.85 ms`). Note `tied-embedding-output-only-gptq-misses-input-consumer`: verify `lm_head` is truly untied from input embedding before quantizing.
   - 40L `shared_expert` (`gate`/`up`/`down` BF16): **`~0.252 GB`** -> W8/Q4 (`~-0.15 to -0.25 ms`).
   - 30L GDN + 10L QSA projections (currently `1.337 GB` at W8): mixed **`Q4` (`g64/g128`, `~0.68 GB`)** cuts another `~0.66 GB/token` (`~-0.65 to -0.80 ms`), keeping sensitive HC/router weights in BF16.
   - **Combined Opt-In Target:** `~5.0–5.8 ms` (`172–200 tok/s`, **`2.3×–2.7×` vs oMLX**).
2. **Untouched Bit-Exact Kernel & Graph Frontier (benefits BOTH default `8.754 ms` and opt-in `5–7 ms`!):**
   - **GDN 30L + QSA 10L producer-grid fusion (`~0.4–0.9 ms`):** `in_proj_{qkv,z,b,a}` (4 separate BF16 launches/layer, 120/token) + `out_proj` + QSA 4-proj prologue + `dense_sdpa_gate` + `e16k` sparse indexer/SDPA tail (`e16k` is still `+0.72 ms` above `e1k`!).
   - **Fresh Re-Profile at `8.754 ms` / `7.107 ms` + Decoder-Block / Full-Step Graph Cuts:** Stage 1's `gpu-drain` trace expired after 34% cumulative speedup; re-profiling at the new tip exposes remaining idle bubbles & launch bottlenecks (including pending `OPTIMIZATION-COVERAGE.md` decoder-block / graph rows).

## 3. Pre-Authorized Execution Sequence (NO Owner Pause Required Between Tracks!)

**The owner has ALREADY pre-authorized this exact sequence — execute autonomously without pausing to ask for phase-order approval:**

1. **Part 1 — Track B (Phases 1–2, Bit-Exact Kernel & Graph Frontier, max 2 tasks, target default `< 8.0 ms`):**
   - **Direction B1 (`qwen4-native-gdn-qsa-fusion`):** Bit-exact producer-grid / multi-output fusion for 30L GDN (`in_proj` / `out_proj`) + 10L QSA prologue / `dense_sdpa_gate` / `e16k` sparse attention (384/384 exact, default ON).
   - **Direction B2 (`qwen4-native-tip-reprofile-graph`):** Fresh GPU timeline re-profile at the post-B1 tip (checking remaining GPU drains, host-late gaps, and decoder-block / full-step graph-scope cuts); land any verified `>= 1.5%` bit-exact cut.
2. **Automatic Phase Advance (Pre-Authorized):**
   - As soon as Part 1 finishes (at most 2 tasks, or earlier if B1/B2 saturate), record Phase 1 (`path_bringup`) + Phase 2 (`tpot`) complete, record Phase 3 (`ttft`) and Phase 4 (`batched`) as scoped SKIPs (batch-1 decode-only contract), and advance directly to **Phase 5 (`quant`)**.
3. **Part 2 — Track A (Phase 5, Opt-In Bandwidth-Wall Breaker, target `~5.0–5.8 ms` / `>2.3×` vs oMLX):**
   - **Direction A1 (`qwen4-native-quant-full-w8`):** Extend `QWEN4_DENSE_QUANT=w8` (or `w8_full`) to cover **`lm_head` (1.017 GB, verify untied) + 40L `shared_expert` (0.252 GB)** on top of GDN+QSA W8; target `<= 6.5 ms` with default-off 384/384 bit-exact + Inkling-2 Layer A (5/5) + Layer B (5/5) + teacher-forced top-1/PPL/KL report.
   - **Direction A2 (`qwen4-native-quant-mixed-q4`):** Implement opt-in **`QWEN4_DENSE_QUANT=q4` / `q4_mixed`** (Q4 `g64/g128` on 30L GDN + 10L QSA + 40L shared_expert, sensitivity-protected BF16 on HC/router, sweep `lm_head` W8 vs Q4); target **`<= 5.8 ms`** (`>2.3×` vs oMLX) with full Inkling-2 Layer A (5/5) + Layer B (5/5) + teacher-forced PPL/KL quality verification.

## 4. Mandatory Manager & Worker Lessons from Stage 2 (ENFORCE STRICTLY)

1. **NEVER omit `strategic_merge: true` in ENABLE contracts:** Every `TASK.md` `win_bar` for opt-in or strategic ENABLE substrates MUST explicitly require `strategic_merge: true` in `RESULT.md` front matter so `merge.py` auto-merges verified wins instead of archiving them!
2. **MLX Metal Kernel Source Provenance:** The installed MLX wheel ships headers + compiled `mlx.metallib`, NOT `.metal` source files; always inspect pinned MLX source (already audited in `campaigns/qwen4-native-m5ultra-stage2/evidence/mlx-source-provenance.md`) and bind against the running metallib.
3. **Required Skills in every `TASK.md`:** Embed `enginetailor-profiling`, `metal-profile-report`, `enginetailor-attainable-roofline`, `enginetailor-launch-graph`, `enginetailor-measurement-design`, `enginetailor-hillclimb`, `enginetailor-engine-design`, `enginetailor-campaign-advisory`, `enginetailor-acceptance`.
4. **Hard Quality & Resource Guards:**
   - Default-off (`QWEN4_DENSE_QUANT=off`) MUST remain **384/384 = 100.000% `gate_native PASS` + `CONTROL PASS 50.0%` + `native_smoke PASS`** with zero regression and zero extra W8/Q4 memory allocated when off.
   - Opt-in quant (`w8`/`q4`) MUST pass **Layer A (5/5 real prompts, 384 tokens, 0 loops/degeneration) + Layer B (5/5 4k/16k needle retrieval, 0 leaks)** + report teacher-forced top-1/KL/PPL honestly.
   - Peak memory `<= 72 GB`, zero swap growth, single worker serialized on `/tmp/enginetailor-metal.lock`.

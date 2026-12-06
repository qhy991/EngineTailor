# Objective: Qwen4-35B-A3B-FP8 Native Decode Stage 5 — Full Quality Sign-Off, HC Quantization (<5.4ms) & Exact BF16-Cat (~7.5ms)

## 1. Mission & Verified Starting Anchor (Stage 4 Tip `cc87c904` merged on `main`)

Complete the final high-value M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, MLX 0.32.4) decode frontier for `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, `~/qwen4-modeldir`) using **`minimax-m4` (`infini-ai/minimax-m4:high`)** for BOTH manager and workers (`~/.config/enginetailor/agent-pool-qwen4-stage4.json`; **no `agy-neon`**).

**Verified Starting Anchor on `main` (DO NOT REGRESS):**
- **oMLX 0.8.2 server anchor:** `13.543 ms` (`73.8 tok/s`)
- **Default Bit-Exact Path (`QWEN4_DENSE_QUANT=off`):** **`7.891 ms`** (`126.7 tok/s`, **`-41.73%` / `1.716×` vs oMLX**, `384/384 = 100.000%` `gate_native PASS`, `CONTROL PASS 50.0%`, `0` certificate fallbacks, `<= 65.0 GB` peak, +0 swap).
  - Landed in Stage 4 (`fc027840`, `[WIN]`): Inkling-2 `certified-quantized-screen-for-exact-argmax` (`q8 g64` screen + rigorous error bound + exact BF16 survivor recheck) cut `8.439 -> 7.891 ms` (`-6.49%`, 5/5 blocks).
- **Opt-In Full-W8 Path (`QWEN4_DENSE_QUANT=w8_full`, default `off`):** **`6.360–6.364 ms`** (`157.1 tok/s`, **`-53.01%` / `2.128×` vs oMLX**, full Layer-A 5/5 + Layer-B 5/5 PASS, TF `364/384 = 94.792%`, `e16k 100.0%`, PPL `1.6975`, `66.22 GB` peak).
- **Opt-In Mixed-Precision Path (`QWEN4_DENSE_QUANT=q4_mixed`, variant `q6proj_q4lm`, default `off`):** **`5.957 ms`** (`167.9 tok/s`, **`-56.02%` / `2.274×` vs oMLX**, `-6.35%` vs `w8_full`, `65.68 GB` peak, 0 swap, PPL `1.6668` BETTER than `w8_full`, mean KL `0.04366`).
  - **Open Stage-4 obligation:** `q6proj_q4lm` passed 3 Layer-A windows and 1 `e16k` Layer-B needle, which is narrower than the `w8_full` 5/5 Layer-A + 5/5 Layer-B Inkling-2 bar (see `campaigns/qwen4-native-m5ultra-stage5/evidence/d1-layer-b-scope-gap.md`). Direction 1 closes this obligation first before building Direction 2 on top of it.

## 2. Pre-Authorized Stage-5 Execution Sequence (Execute Autonomously Without Pausing!)

**The owner has ALREADY pre-authorized these 3 focused directions — execute in order using `minimax-m4` workers:**

1. **Direction 1 — `qwen4-q4mixed-layer-ab` (Priority 1, Phase 5 `quant`, verification/confirmation task, `strategic_merge: true` if code/defaults updated):**
   - Run the complete `w8_full`-equivalent **5/5 Layer-A real-prompt E2E parity** (`commentary_e1k`, `commentary_e10k`, `coding_lru_cache`, `reasoning_math`, `bilingual_zh_en`; 384 tokens, 0 loops) + **5/5 Layer-B Inkling-2 semantic needle retrieval** (`inkling2_e1k_d0.5`, `inkling2_e10k_d0.1`, `inkling2_e10k_d0.5`, `inkling2_e10k_d0.9`, `qwen4_e16k_d0.5`; full-context PASS, no-needle 0/5, deep local-tail 0/4) on `q6proj_q4lm` (`5.957 ms`).
   - **Contingency built in:** If `q6proj_q4lm` fails ANY Layer-A or Layer-B probe (e.g. due to Q4 `lm_head`), immediately screen `q6_all` (Q6 projections + Q6 `lm_head`, or Q6 projections + W8 `lm_head`) on the same full 5/5 Layer-A + 5/5 Layer-B suite and promote the fastest variant that passes **100% (5/5 Layer-A + 5/5 Layer-B)** as the default `q4_mixed` variant, confirmed with 5-block paired AB/BA + default-off `384/384` gate.
2. **Direction 2 — `qwen4-quant-hc-polish` (Priority 2, Phase 5 `quant`, depends on Direction 1, opt-in `default_on: false`, `strategic_merge: true`):**
   - Harvest the largest remaining untouched BF16 weight block on the opt-in path: **40L Hyper-Connection `input_mix_weight_{down,up}` (`0.686 GB` BF16, ~0.92 ms = 15% of `q6proj_q4lm`!)** — quantize to W8/Q6 (keeping `hc_norm` and `block_inject_weight` in BF16, fused into the HC megakernel or dedicated fast Metal kernel) + integrate **`router_w8`** (already screened at `-0.13 ms` with *better* TF `95.05%` in Stage 3!) + **`argmax_bfloat16` parallelization** (~`-0.05 ms`, benefits both paths if default-on bit-exact!).
   - Target: push verified opt-in decode from `5.957 ms` down to **`~5.1–5.5 ms` (`182–196 tok/s`, `2.46×–2.65×` vs oMLX)** while passing full **5/5 Layer-A + 5/5 Layer-B** + **default-off 384/384 bit-exact** + peak `<= 72 GB` + zero swap growth.
3. **Direction 3 — `qwen4-exact-bf16-cat` (Priority 3, Phase 2 `tpot` / bit-exact track, `default_on: true`, `strategic_merge: true`):**
   - Stage-2 microbench showed concatenating sibling BF16 projections along the output dimension (`bf16_sep 3.038 ms -> bf16_cat 2.535 ms`, `-0.503 ms`) on 30L GDN (`in_proj_{qkv,z,b,a}`) and 10L QSA (`q/k/v/index_qk`). Because concatenation is along output dimension `N` (each row dot-product along `K=2048` is independent), test whether `bf16_cat` (plus optional exact `argmax_bfloat16` parallelization) reproduces **384/384 = 100.000% bit-exact** `gate_native PASS` + `CONTROL PASS 50.0%` + `100%` Layer-A/B parity and cuts default Bit-Exact from **`7.891 ms` toward `~7.4–7.6 ms`** (`-44% to -45%` vs oMLX) with zero extra peak memory (freeing/replacing the unfused BF16 weight copies so peak stays `<= 66 GB` and zero swap growth)!

*(Phase ordering note: `correctness_baseline`, `path_bringup`, `tpot` baseline, `ttft` scoped-skip, and `batched` scoped-skip are carried from Stages 1–4. Keep slugs concise so every `/goal` stays compact.)*

## 3. Mandatory Manager & Worker Operational Rules (ENFORCE STRICTLY)

1. **Worker Model Policy (`minimax-m4` ONLY):**
   - `~/.config/enginetailor/agent-pool-qwen4-stage4.json` locks BOTH `manager` and `worker` to `minimax-m4` (`claude / infini-ai/minimax-m4 / high`).
2. **NEVER Mutate a Direction While Its Task Is In Flight:**
   - Do not call `set-direction` on an active direction while its worker is running.
3. **NEVER Omit `strategic_merge: true` in `RESULT.md` Frontmatter:**
   - Every verified ENABLE/WIN must include `strategic_merge: true` (YAML boolean) + all mandatory frontmatter fields + final line `TASK-DONE <slug>` and pass `CUDA_VISIBLE_DEVICES=0 python -m orchestrate.campaign.worker_handoff --slug <slug>`.
4. **Required Skills in Every `TASK.md`:**
   - Embed `enginetailor-profiling`, `metal-profile-report`, `enginetailor-attainable-roofline`, `enginetailor-launch-graph`, `enginetailor-measurement-design`, `enginetailor-hillclimb`, `enginetailor-engine-design`, `enginetailor-campaign-advisory`, `enginetailor-acceptance`, and reference `enginetailor-e2e-pipeline` / `enginetailor2apxinf`.
5. **Hard Quality & Resource Guards:**
   - Default-off (`QWEN4_DENSE_QUANT=off`) MUST remain **`384/384 = 100.000%` `gate_native PASS` + `CONTROL PASS 50.0%` + `native_smoke PASS`** with zero regression vs `7.891 ms` and zero extra quant buffers allocated when off.
   - Opt-in quant MUST pass full **5/5 Layer-A + 5/5 Layer-B** + report teacher-forced top-1/KL/PPL honestly.
   - Peak memory `<= 72 GB`, zero swap growth, single worker serialized on `/tmp/enginetailor-metal.lock`.
6. **Co-Residency Safety:**
   - Never touch `minimax-h3-native-m5ultra-stage3` files, worktrees, or tmux sessions.

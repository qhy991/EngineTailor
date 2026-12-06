# Objective: Qwen4-35B-A3B-FP8 Stage 6 — Final Native Polish (`router_w8` + `argmax`) & Stage-8 APXinf Migration + Serving Optimization

## 1. Mission & Verified Starting Anchor (Stage 5 Tip `c4187705` on `main`)

Complete the final native decode polish on `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, `~/qwen4-modeldir/Qwen4-35B-A3B-FP8`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4), then execute **Stage 8 of `enginetailor-e2e-pipeline`** (`migrate -> serving-audit -> serving-opt -> serving-qualify`) into the declared downstream serving engine **APXinf** using **`minimax-m4` (`infini-ai/minimax-m4:high`)** for BOTH manager and workers (`~/.config/enginetailor/agent-pool-qwen4-stage4.json`; **no `agy-neon`**).

**Verified Starting Anchor on EngineTailor `main` (`c4187705`, DO NOT REGRESS):**
- **oMLX 0.8.2 server baseline:** `13.543 ms` (`73.8 tok/s`)
- **Default 100% Bit-Exact Path (`QWEN4_DENSE_QUANT=off`):** **`7.891 ms`** (`126.7 tok/s`, **`-41.73%` / `1.716×` vs oMLX**, `384/384 = 100.000%` `gate_native PASS`, `CONTROL PASS 50.0%`, 0 certificate fallbacks, `~64.9 GB` peak, +0 swap).
- **Opt-In Full-W8 Path (`QWEN4_DENSE_QUANT=w8_full`):** **`6.360–6.364 ms`** (`157.1 tok/s`, **`-53.01%` / `2.128×` vs oMLX**, Layer-A 5/5 + Layer-B 5/5, TF `364/384 = 94.792%`, `66.22 GB`).
- **Opt-In Mixed-Precision + HC-Quant Path (`QWEN4_DENSE_QUANT=q4_mixed` + `QWEN4_OPT_HC_QUANT=1`, default `off`):** **`5.850 ms`** (`170.9 tok/s`, **`-56.80%` / `2.315×` vs oMLX**, `e1k 5.639 / e4k 5.845 / e16k 6.048 ms`, Layer-A 5/5 + Layer-B 5/5, `e16k` 100% free-running, `66.02 GB` peak, 0.0 MB swap).

**Declared Downstream Serving Engine (Activates Stage 8 of `enginetailor-e2e-pipeline`):**
- **Target serving engine:** `APXinf` (`infinigence/ApxInf`, Rust + `apxinf-mlx` + `apxinf-serving`)
- **Dedicated clean APXinf worktree:** `/Users/infini-studio/Research/apxinf-qwen4-metal` (branch `feat/metal-qwen4-native` branched cleanly from `upstream/main`)
- **Read-only Metal reference worktree (do NOT modify):** `/Users/infini-studio/Research/apxinf-inkling2-opt` (contains the maintained Inkling-2-Mini Metal serving patterns: `crates/apxinf-model/src/metal_inkling2`, prefix-cache state snapshots, 2-pass `XATTN`, `slot_m4`, and ragged continuous batching `B=1..8`)
- **Model weights (reuse in place):** `/Users/infini-studio/qwen4-modeldir/Qwen4-35B-A3B-FP8`

---

## 2. Pre-Authorized Execution Sequence (Execute Autonomously Without Pausing!)

**The owner has ALREADY pre-authorized this complete two-part sequence:**

### Part 1 — Final Native EngineTailor Polish (1 bounded task before migration freeze)

1. **Direction 1 — `qwen4-router-w8-argmax` (Phase 5 `quant`, `default_on: false`, `strategic_merge: true`):**
   - Compose the two deliberately unbundled Stage-3/5 levers on top of `c4187705` (`5.850 ms` opt-in / `7.891 ms` exact):
     1. **`router_w8` composition**: wire Stage-3's `cat_g128_router_w8` (already screened at `-0.13 ms` with *better* TF `95.05%`) cleanly into the `q4_mixed` (`q6proj_q4lm`) + `QWEN4_OPT_HC_QUANT=1` opt-in lane (opt-in flag or default when `q4_mixed` + `hc_quant` is enabled, keeping `QWEN4_DENSE_QUANT=off` 100% untouched).
     2. **Parallel `argmax_bfloat16` (`~0.072 ms` stock shader -> ~`0.02 ms`, ~`-0.05 ms`)**: implement a multi-threadgroup parallel Metal argmax obeying MLX 0.32.4 exact NaN/tie rules (NaN is maximum, first NaN wins, ties go to smallest index). Test on constructed ties + NaNs + full `384/384` gate; keep opt-in (`QWEN4_OPT_FAST_ARGMAX`) unless proven `384/384 = 100.000%` bit-exact across all cases (in which case it accelerates BOTH default exact and opt-in lanes!).
   - **Target:** Opt-In `5.850 -> ~5.65–5.70 ms` (`~176 tok/s`, `~2.38×–2.40×` vs oMLX) with **5/5 paired AB/BA**, **5/5 Layer-A + 5/5 Layer-B**, **default-off 384/384 = 100.000% + CONTROL PASS 50.0%**, peak `<= 72 GB`, 0 swap.
   - **Freeze rule:** Once Direction 1 completes (merged or archived), freeze the resulting `campaign/qwen4-native-m5ultra-stage6` tip as the pinned EngineTailor source for Part 2 (Stage 8).

### Part 2 — Stage 8: APXinf Migration & Post-Migration Serving Optimization

Follow `skills/enginetailor2apxinf/SKILL.md`, `skills/enginetailor2apxinf/references/metal.md`, `skills/enginetailor-e2e-pipeline/SKILL.md` §8, `skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md`, and `/Users/infini-studio/Research/apxinf-qwen4-metal/skills/model-port-workflow/SKILL.md`:

2. **Direction 2 — `qwen4-apxinf-migrate` (`purpose: qualification`, depends on Direction 1):**
   - Port the frozen EngineTailor Qwen4-35B-A3B-FP8 native engine into `/Users/infini-studio/Research/apxinf-qwen4-metal` (`crates/apxinf-model/src/metal_qwen4` + `apxinf-serving` registration), referencing `/Users/infini-studio/Research/apxinf-inkling2-opt` read-only for APXinf Metal architecture conventions.
   - Port the **reference path first** (verifying exact `384/384` greedy parity against EngineTailor's frozen capture `qwen4-capture.json`), then port:
     - **Default-Lossless lane**: HC megakernel, GDN 1-launch fused step, fused QSA indexer + SDPA-gate epilogue, MoE `mxfp8-gather-swiglu` + `down-combine`, PLE GPU gather, and certified `lm_head` exact argmax screen (on greedy `T=0`, cleanly falling back to full BF16 logits when `T>0` or logprobs requested).
     - **Opt-In trade-off lane** (env/config gated, default OFF): `w8_full` and `q6proj_q4lm + hc_quant (+ router_w8)`.
   - **Deliverables:** Passing `cargo test` / Metal build in `/Users/infini-studio/Research/apxinf-qwen4-metal`, verified APXinf commits on branch `feat/metal-qwen4-native` (ZERO EngineTailor campaign/candidate IDs in APXinf code or commits!), single handoff record at `/Users/infini-studio/Research/apxinf-qwen4-metal/devlocal/metal-qwen4/PORT.md`, and EngineTailor `runs/qwen4-apxinf-migrate/RESULT.md` recording the pinned APXinf commit SHA, parity receipt, and frozen APXinf baseline latency.

3. **Direction 3 — `qwen4-apxinf-serving-audit` (`purpose: diagnostic`, depends on Direction 2):**
   - Run the complete **5-Axis Serving-Reality Audit** (`references/post-migration-serving-stage.md` §2) against the frozen APXinf Qwen4 binary/server on M5 Ultra:
     1. **Axis 1 — Multi-turn stateful prefix reuse:** inventory every non-KV mutable state (30L GDN FP32 recurrent state `32×128×128`, 30L `conv1d` state `8192×4`, 10L QSA `pooled_keys` & indexer state, PLE/position offsets) and run warm-vs-cold greedy token-identity after `D >= 64` decode tokens + `trim_to(LCP)`. Any warm-vs-cold divergence is a P0 defect.
     2. **Axis 2 — Long-context memory wall & KV BW slope:** cold context ladder from `4K` up to `>=80%` RAM (`16K / 64K / 128K / 256K+` as fits in 96 GB without swap) measuring macOS `phys_footprint` (`/usr/bin/time -l`), swap = 0, and TPOT slope $\alpha + \beta (N/1024)$.
     3. **Axis 3 — Production sampling coverage:** test `T=0`, `T=0.7`, `T=0.7 + top_p=0.95`, `T=1.0 + top_k=40 + top_p=0.95` with fixed seeds; verify parity and clean handling of certified-argmax fallback on `T>0`.
     4. **Axis 4 — Multi-request ragged continuous batching:** run concurrent unequal-length prompts at `B=1, 2, 4, 8` through APXinf serving; check per-slot `bit_exact` vs independent `B=1` and aggregate tok/s scaling.
     5. **Axis 5 — Host/API & cold-start envelope:** measure real HTTP/CLI cold vs warm TTFT/TPOT, tokenizer/template CPU overhead, and opt-in quant load/prep tax.
   - Output ranked serving-only defects & headroom table with exact byte/ms pricing.

4. **Direction 4 — `qwen4-apxinf-serving-opt` (`purpose: optimization`, depends on Direction 3):**
   - Fix any P0 serving defect discovered in Direction 3 (especially atomic GDN + conv1d + QSA prefix-cache snapshot/restore if warm-vs-cold drifts) and implement the highest-ROI serving-only optimizations in `/Users/infini-studio/Research/apxinf-qwen4-metal` while keeping **Default-Lossless** and **Opt-In** lanes strictly separated (e.g., atomic multi-turn prefix-cache state snapshots, long-context QSA/KV optimization, cross-request ragged continuous batching `B=1..8` sharing 5.67 GB weights + MoE expert deduplication).
   - Measure every gain against the frozen APXinf serving ruler (never edit the frozen bench during tuning) and verify 5-axis parity.

5. **Direction 5 — `qwen4-apxinf-serving-qualify` (`purpose: qualification`, depends on Direction 4):**
   - Run full 5-axis serving qualification (both Default-Lossless and Opt-In lanes) in `/Users/infini-studio/Research/apxinf-qwen4-metal`, audit `git diff upstream/main..HEAD` for zero EngineTailor history/ID leaks, update `devlocal/metal-qwen4/PORT.md`, and distill durable Metal serving lessons back into EngineTailor's `skills/enginetailor2apxinf/references/metal.md` (if new mechanisms were discovered).

---

## 3. Mandatory Manager & Worker Operational Rules (ENFORCE STRICTLY)

1. **Worker Model Policy (`minimax-m4` ONLY):** `~/.config/enginetailor/agent-pool-qwen4-stage4.json` locks BOTH `manager` and `worker` to `minimax-m4`. Keep slugs concise (`< 35` chars).
2. **NEVER Mutate a Direction While Its Task Is In Flight:** never call `set-direction` while a worker is running.
3. **EngineTailor vs APXinf Delivery Boundary:**
   - For Part 1 (`qwen4-router-w8-argmax`), code changes live inside the EngineTailor worktree with `strategic_merge: true` in `RESULT.md` and pass `worker_handoff`.
   - For Part 2 (Stage 8 APXinf tasks), production engine code changes live on branch `feat/metal-qwen4-native` inside `/Users/infini-studio/Research/apxinf-qwen4-metal` (leaving the EngineTailor task branch clean unless updating `skills/enginetailor2apxinf/references/metal.md` in Direction 5), with complete reproducible evidence, APXinf commit SHAs, and replay commands recorded in `RESULT.md` and `/Users/infini-studio/Research/apxinf-qwen4-metal/devlocal/metal-qwen4/PORT.md`.
   - **APXinf cleanliness rule:** Zero EngineTailor campaign/candidate/stage IDs in APXinf source, comments, commit messages, or branch names.
4. **Hard Quality & Resource Guards:**
   - Default-Lossless path MUST remain `384/384 = 100.000%` exact (and 100% warm-vs-cold / per-slot exact in APXinf).
   - Opt-In quantized lanes MUST remain default OFF, pass full 5/5 Layer-A + 5/5 Layer-B, and report TF Top-1/KL/PPL transparently.
   - Peak RAM `<= 72 GB` on single-request decode (and zero swap on long-context ladder), serialized on `/tmp/enginetailor-metal.lock`.
5. **Co-Residency Safety:** Never touch `minimax-h3-native-m5ultra-stage3` files/sessions or `/Users/infini-studio/Research/apxinf-inkling2-opt`.

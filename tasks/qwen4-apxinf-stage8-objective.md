# Objective: Qwen4-35B-A3B-FP8 Stage 8 — Autonomous APXinf Migration & Post-Migration Serving Optimization (M5 Ultra)

## 1. Mission & Pinned Migration Source

Migrate our fully verified, frozen `Qwen/Qwen4-35B-A3B-FP8` (rev `7e689cc8aa1658cac9c3186dacd502852f312385`, resident at `/Users/infini-studio/qwen4-modeldir/Qwen4-35B-A3B-FP8`) native Metal decode engine from EngineTailor (`7e4b6321` / `ec3a1d01`) into **APXinf** (`infinigence/ApxInf`) on Apple M5 Ultra (`applegpu_g17d`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4), then execute the full **5-Axis Serving-Reality Audit**, **Serving-Only Optimization**, and **Final Qualification** under EngineTailor's Stage-8 campaign governance (`migrate -> serving_audit -> serving_opt -> serving_qualify`) using **`minimax-m4`** for BOTH manager and workers (`~/.config/enginetailor/agent-pool-qwen4-stage4.json`).

**Pinned Frozen EngineTailor Reference Provenance (DO NOT RE-SEARCH IN ENGINETAILOR):**
- **Frozen EngineTailor source commit:** `7e4b6321` (integrating `ec3a1d01`, Stages 1–6 complete)
- **oMLX 0.8.2 baseline:** `13.543 ms` (`73.8 tok/s`)
- **Default 100% Bit-Exact Lane (`QWEN4_DENSE_QUANT=off`):** **`7.891 ms`** (`126.7 tok/s`, **`-41.73%` / `1.716×` vs oMLX**, `384/384 = 100.000%` exact vs `qwen4-capture.json`, 0 certificate fallbacks):
  - Mechanisms to port to APXinf **Default-Lossless** lane:
    1. PLE FP8 GPU shard gather
    2. 30L GDN 1-launch fused decode step (`omlx_qwen4_gdn_decode_step`)
    3. 81-site Hyper-Connection 3-kernel megakernel (`hc_mega_norm_write`, `hc_mega_down_inj`, `hc_mega_up_mix`)
    4. 40L MoE MXFP8 fused `gather_gate_up_swiglu` + `down_shared_combine` + `router_softmax_topk`
    5. 10L QSA zero-pad KV cache + `prep_qk` + fused indexer (`q_layernorm + MRoPE + direct BF16->FP32 score + 4-banked tight radix select`) + exact `sigmoid(gate)*output` SDPA Pass-2 epilogue
    6. Certified exact `lm_head` argmax screen (`q8 g64` screen + per-group error bound + exact BF16 survivor recheck) on greedy `T=0` (cleanly falling back to full BF16 logits when `T>0` or logprobs requested!)
- **Opt-In Quantized Lane (env/config gated, default OFF):** **`5.718 ms`** (`174.9 tok/s`, **`-57.78%` / `2.368×` vs oMLX**, Layer-A 5/5 + Layer-B 5/5 PASS, `66.02 GB` peak, 0 swap):
  - Mechanisms to port to APXinf **Opt-In** lane:
    1. `w8_full` (30L GDN + 10L QSA + `lm_head` + 40L `shared_expert` W8 g128)
    2. `q6proj_q4lm` + `hc_quant` (W8 g64 HC megakernel) + `router_w8` (concatenated into shared-expert W8 group)

**Pinned Downstream APXinf Target Worktree:**
- **External target repo (edit & commit product code here):** `/Users/infini-studio/Research/apxinf-qwen4-metal`
- **APXinf branch:** `feat/metal-qwen4-native` (branched cleanly from `upstream/main` `c2c7188d`)
- **Read-only Metal reference worktree (study patterns, DO NOT MODIFY):** `/Users/infini-studio/Research/apxinf-inkling2-opt` (contains `crates/apxinf-model/src/metal_inkling2`, prefix-cache state snapshots, SWA Ring-KV, 2-pass `XATTN`, `slot_m4`, and ragged continuous batching `B=1..8`)
- **Single APXinf handoff record:** `/Users/infini-studio/Research/apxinf-qwen4-metal/devlocal/metal-qwen4/PORT.md`

---

## 2. Stage-8 Phase Sequence (`migrate -> serving_audit -> serving_opt -> serving_qualify`)

Every Stage-8 task uses `change_class: measurement`, `integration_policy: archive_only`, and `gate_module: enginetailor.models.qwen4.gate_apxinf` on the EngineTailor side (so EngineTailor archives `RESULT.md`, evidence, and `verify ALL GREEN` cleanly while product Rust/Metal commits land on `feat/metal-qwen4-native` in `/Users/infini-studio/Research/apxinf-qwen4-metal`).

1. **Phase `migrate` (`floor_item: 8.1`, Direction `qwen4-apxinf-migrate`):**
   - Follow `skills/enginetailor2apxinf/SKILL.md`, `skills/enginetailor2apxinf/references/metal.md`, and `/Users/infini-studio/Research/apxinf-qwen4-metal/skills/model-port-workflow/SKILL.md`.
   - Implement native Rust + Metal Qwen4-35B-A3B-FP8 in `/Users/infini-studio/Research/apxinf-qwen4-metal/crates/apxinf-model/src/metal_qwen4/` (reference path first, then Default-Lossless fused kernels + Opt-In quantized lane) and wire `AutoModel` / `apxinf-serving` registration.
   - Verify: `cargo check -p apxinf-model` & tests PASS; **100% (`384/384`) greedy parity against EngineTailor's frozen `qwen4-capture.json`** on Default-Lossless; record frozen APXinf baseline timings (`e1k`/`e4k`/`e16k`) in `devlocal/metal-qwen4/PORT.md` and `RESULT.md`.
   - **Cleanliness rule (enforced by `gate_apxinf`):** ZERO EngineTailor campaign/candidate/stage IDs in APXinf source, comments, docs, or commit messages!

2. **Phase `serving_audit` (`floor_item: 8.2`, Direction `qwen4-apxinf-audit`, depends on `qwen4-apxinf-migrate`):**
   - Execute the complete **5-Axis Serving-Reality Audit** (`skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md` §2) against the frozen APXinf binary/server on M5 Ultra:
     1. **Axis 1 — Multi-turn stateful prefix reuse:** inventory all non-KV mutable states (30L GDN FP32 recurrent states `32×128×128`, 30L `conv1d` states `8192×4`, 10L QSA `pooled_keys` & indexer state, position offsets) and verify warm-vs-cold 100% greedy token identity after `D >= 64` decode tokens + `trim_to(LCP)`. Any divergence is a P0 defect.
     2. **Axis 2 — Long-context memory wall & KV BW slope:** cold context ladder from `4K` up to `>=80%` RAM (`16K / 64K / 128K+`) measuring macOS `phys_footprint` (`/usr/bin/time -l`), swap = 0, and TPOT slope vs context length.
     3. **Axis 3 — Production sampling coverage:** `T=0`, `T=0.7`, `T=0.7+top_p=0.95`, `T=1.0+top_k=40+top_p=0.95` with fixed seeds; verify exact parity vs 1-token reference and clean fallback off certified-argmax on `T>0`.
     4. **Axis 4 — Multi-request ragged continuous batching:** unequal-length concurrent prompts `B=1, 2, 4, 8`; check per-slot `bit_exact` vs independent `B=1` and aggregate tok/s scaling.
     5. **Axis 5 — Host/API & cold-start envelope:** real HTTP/CLI cold vs warm TTFT/TPOT, tokenizer/template CPU overhead, and opt-in quant load/prep tax.
   - Produce ranked serving-only defect & headroom ledger.

3. **Phase `serving_opt` (`floor_item: 8.3`, Direction `qwen4-apxinf-serving-opt`, depends on `qwen4-apxinf-audit`):**
   - Fix any P0 serving defect exposed by the audit (e.g. atomic GDN+conv1d+QSA prefix-cache snapshot/restore) and harvest the highest-ROI serving-only wins in `/Users/infini-studio/Research/apxinf-qwen4-metal` (e.g. multi-turn prefix reuse, long-context QSA/KV optimization, cross-request ragged continuous batching `B=1..8` sharing 5.67 GB weights + MoE expert deduplication), maintaining strict **Default-Lossless vs Opt-In** track separation and measuring against the frozen APXinf serving ruler.

4. **Phase `serving_qualify` (`floor_item: 8.4`, Direction `qwen4-apxinf-qualify`, depends on `qwen4-apxinf-serving-opt`):**
   - Final 5-axis serving qualification across both Default-Lossless and Opt-In lanes in `/Users/infini-studio/Research/apxinf-qwen4-metal`, full `git diff upstream/main..HEAD` cleanliness audit, final update to `devlocal/metal-qwen4/PORT.md`, and concise summary of any durable Metal lessons to feed back to `skills/enginetailor2apxinf/references/metal.md`.

---

## 3. Mandatory Operational Rules

1. **All tasks run on `minimax-m4`** (`agent-pool-qwen4-stage4.json`). Keep task slugs short (`<= 30` chars).
2. **NEVER call `set-direction` while a task for that direction is in flight.**
3. **Every Stage-8 TASK.md MUST set:**
   - `change_class: measurement`, `integration_policy: archive_only` (EngineTailor side)
   - `gate_module: enginetailor.models.qwen4.gate_apxinf`, `precision: fp8`, `fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8`
   - `campaign_phase` matching current Stage-8 phase (`migrate` / `serving_audit` / `serving_opt` / `serving_qualify`) and `floor_item` matching (`8.1` / `8.2` / `8.3` / `8.4`).
   - All mandatory `RESULT.md` frontmatter fields + final line `TASK-DONE <slug>`, passing `CUDA_VISIBLE_DEVICES=0 python -m orchestrate.campaign.worker_handoff --slug <slug>`.
4. **All GPU benchmarks serialized on `/tmp/enginetailor-metal.lock`**; peak RAM `<= 72 GB` on single-request decode and 0 swap growth.
5. **Co-Residency Safety:** Never touch `minimax-h3-native-m5ultra-stage3` or `/Users/infini-studio/Research/apxinf-inkling2-opt`.

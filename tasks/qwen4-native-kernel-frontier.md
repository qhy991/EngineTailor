---
task_contract_version: 2
change_class: candidate
integration_policy: automated
source_change_paths: "enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py,enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/language.py,enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py,enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/attn_fused.py,enginetailor/models/qwen4/native.py,enginetailor/models/qwen4/native_bench.py"
model: "Qwen/Qwen4-35B-A3B-FP8, rev 7e689cc8aa1658cac9c3186dacd502852f312385 (40 layers, hidden 2048, 30 BF16 Gated DeltaNet + 10 BF16 QSA sparse attention, 256 MXFP8 routed experts top-8 + 1 BF16 gated shared expert, 81 Hyper-Connection sites, layer-2 FP8 PLE)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.2.1, Metal 4, applegpu_g17d dual-die"
accelerator_count: 1
workload: "text-only decode at batch 1 and concurrency 1, 128 output tokens, EOS ignored, greedy, fresh request cache per visit, weights resident and warm, frozen EXPERIENCE.md windows e1k (1024) / e4k (4096) / e16k (16384)"
primary_metric: suite_tpot_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --out runs/qwen4-native-kernel-frontier/paired-ab-5blocks.json"
benchmark_repeats: 5
noise_budget: "5-block interleaved AB/BA calibrated at 0.15% total spread on Round 1 (10.876-10.892 ms); drift > 0.5% is a STOP, and every case (e1k, e4k, e16k) must remain non-regressed"
metric_level: L2
workload_coverage_policy_version: 1
workload_coverage: '{"kind":"text","scope":"Text-only decode at batch 1 and concurrency 1, 128 output tokens, at exactly 1024 / 4096 / 16384 input tokens. Each case is a decode-cycle profile, not a scored mix.","production_source":"No production distribution is declared for this target. The three lengths are the inkling-2 bring-up tier set (tasks/inkling2-mini-m5ultra-bringup.md front matter). Aggregation is per case only.","metrics":{"prefill":{"not_applicable":"This task optimizes the decode cycle. Prefill is reported as a guard by the bench but no prefill candidate is admissible."},"ttft":{"not_applicable":"TTFT is dominated by prefill, which this task does not optimize. The bench reports it as a guard."},"tpot":{"protocol":"suite_tpot_ms: decode wall time divided by 127 tokens after the first, over the frozen windows, EOS not allowed to stop generation. The metric boundary includes the decode visit schedule, command buffer submission, and the gap to the next decode step."},"request_latency":{"not_applicable":"Request latency is prefill plus decode. This task claims a decode-cycle change only, so request latency is reported but not used for admission."},"peak_memory":{"protocol":"mlx peak allocation in bytes per request plus process RSS and swap growth before and after the run. A candidate that grows swap is a resource STOP."}},"supported_input_lengths":[1024,4096,16384],"excluded_lengths":[{"input_tokens":2048,"reason":"Outside the frozen three-tier set the bench and capture tooling are built on.","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":8192,"reason":"Outside the frozen three-tier set.","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":32768,"reason":"Outside the frozen three-tier set, and QSA index and KV cost have no measured model on this chip yet.","evidence":"Qwen4 config full_attention_interval=4, indexer top-2048 budget"}],"cases":[{"id":"e1k","role":"guard","weight":0,"input_tokens":1024,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 1024 tokens, cut and hashed in the substrate task.","correctness_protocol":"Registered qwen4 gate, frozen capture from the unmodified runtime, teacher-forced top-1, and complete original/candidate answer review.","regression_rule":"No case may regress tpot beyond the calibrated twin margin. A per-case regression above the margin blocks admission even when the aggregate is positive."},{"id":"e4k","role":"guard","weight":0,"input_tokens":4096,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 4096 tokens, cut and hashed in the substrate task.","correctness_protocol":"Same as e1k.","regression_rule":"Same as e1k."},{"id":"e16k","role":"guard","weight":0,"input_tokens":16384,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Window of EXPERIENCE.md at exactly 16384 tokens, cut and hashed in the substrate task.","correctness_protocol":"Same as e1k.","regression_rule":"Same as e1k, plus a swap-growth guard: any increase in swapped-out bytes is a resource STOP."}],"aggregation":{"kind":"per_case_only","reason":"No production distribution is known, and this task profiles decode cycles rather than serving traffic. Each case is reported on its own; no weighted aggregate may be emitted.","evidence":"docs/WORKLOAD-COVERAGE.md permits per_case_only when no production distribution is known."}}'
campaign_phase: optimization
campaign_cell_status: OPEN
backlog_id: "qwen4-native-kernel-frontier"
backlog_status: ELIGIBLE
floor_item: "1.0"
recipe_ids: "exact-fusion-copies-the-stock-reduction-order,exact-row-local-producer-consumer-fusion,exact-latency-fixes-for-tiny-gemv-kernels,exact-fp32-gemv-from-bf16-weight-copy,exact-gemv-wide-multivector-one-pass,mlx-compiled-decode-exact-primitive-cuts,mlx-int-index-is-gather-use-views,moe-sorted-combine-one-kernel-bit-exact,g17d-cross-die-handoff-needs-coherent-device,metal-shader-table-drops-dispatches"
direction_policy_version: 0
lifecycle_policy_version: 1
target_id: "qwen4-35b-a3b-fp8-m5ultra-decode-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json"
optimization_intake_sha256: "ce2f6f15f2b606aa3733340e4a1dac64c8b6680b30ae2b55245eedc4e2793a4d"
ecosystem_candidate_ids: "none"
win_bar: "ENABLE = native_smoke SMOKE PASS + gate_native GATE PASS (target 384/384 = 100.0%, floor >= 98.0%) + CONTROL PASS (50.0%) + 5/5 paired AB/BA blocks won with drift <= 0.5% and zero swap growth. WIN = ENABLE plus >= 5% reduction in suite_tpot_ms below the Round-1 anchor 10.881 ms (target <= 10.33 ms, stretch <= 9.50 ms, >= 30% faster than oMLX 13.543 ms)."
headroom_citation: "Round-1 post-opt profile (runs/qwen4-native-r1-inkling-transfer/RESULT.md) places native decode at 10.881 ms vs ~5.3 ms warm byte floor (1088.7 GB/s): HC 81 sites = 18.29 ms sync vs 0.63 ms byte floor (1.5-2.5 ms recoverable via bit-exact Metal fusion); GDN 30 layers = 8.15 ms sync vs 1.97 ms floor (0.8-1.2 ms recoverable via bit-exact grouped BF16 GEMV); MoE 40 layers = 9.25 ms sync vs 1.20 ms floor (0.5-1.0 ms recoverable via shared-expert+combine fusion); QSA 10 layers = 3.73/5.99 ms sync vs 0.45 ms floor (0.4-0.8 ms recoverable via BF16 4-proj prologue + dense_sdpa_gate + sparse indexer/SDPA)."
budget_limit: "one worker (flash default, agy-neon primary escalation for custom MSL kernels, opus-high last resort only), <= 6h wall, <= 4 bounded kernel candidates; 1-block exact screen before 5-block paired AB/BA. Bar missed within budget -> record STOP in RESULT.md."
gate_module: enginetailor.models.qwen4.gate_native
gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8"
precision: fp8
fp8_baseline_attr: "omlx_qwen4_checkpoint_native_blockwise_fp8"
---

# TASK: Qwen4-35B-A3B-FP8 Native Decode — Round 2 Bit-Exact Custom Kernel Frontier (M5 Ultra)

**Slug:** `qwen4-native-kernel-frontier`
**Anchor:** `main` tip `997e9cbd` (`suite_tpot_ms = 10.881 ms`, `-19.66%` vs oMLX `13.543 ms`, 384/384 = 100.000% exact).
**Goal:** Push bit-exact single-token decode below `10.33 ms` (WIN) and toward `<= 9.50 ms` (`-30%+` vs oMLX) by transferring Inkling-2-Mini's custom bit-exact Metal kernel techniques to Qwen4-Exp's top 4 remaining bottlenecks.

## 1. Required Skills (Read & Follow Before Executing Each Phase)

You MUST read and apply the following repository skills at the exact phase where they apply. Do not improvise measurement, profiling, roofline, or acceptance rules that contradict them:

| Phase | Skill Path | Mandatory Rule |
|---|---|---|
| Profiling & bottleneck attribution | `skills/enginetailor-profiling/SKILL.md` | Measure stage-level sync + async timing before writing any kernel; price every candidate against the remaining wall time. |
| Metal / M5 Ultra traces | `skills/metal-profile-report/SKILL.md` | Always take GPU idle/busy from command-buffer intervals (`metal-shader-table-drops-dispatches`), never from incomplete shader-profiler rows. |
| Roofline & byte floors | `skills/enginetailor-attainable-roofline/SKILL.md` | Compute active bytes/token vs the warm M5 Ultra 1088.7 GB/s anchor before estimating recoverable headroom. |
| Launch & primitive graph cuts | `skills/enginetailor-launch-graph/SKILL.md` | Count MLX primitives/dispatches; replace integer indexing with slice views (`mlx-int-index-is-gather-use-views`) and eliminate hidden host syncs. |
| Paired A/B measurement | `skills/enginetailor-measurement-design/SKILL.md` | Screen fast (1 block, ~20 s, exact 384/384 check) first; confirm winners only via in-process interleaved 5-block AB/BA (`native_bench.py --paired-ab --blocks 5`) under `/tmp/enginetailor-metal.lock`. |
| Candidate hillclimbing | `skills/enginetailor-hillclimb/SKILL.md` | Isolate each rung with an env kill-switch, test one hypothesis at a time, record every rejected candidate in `RESULT.md` with exact numbers. |
| Engine architecture | `skills/enginetailor-engine-design/SKILL.md` | Keep all changes inside repo-vendored `enginetailor/models/qwen4/vendor/` & `native*.py`; never mutate original weights in place so `fast_decode.ENABLED=False` stays a faithful baseline. |
| Campaign discipline | `skills/enginetailor-campaign-advisory/SKILL.md` | Respect budget caps, stop cleanly on noise/diminishing returns, never self-extend or weaken gates. |
| Acceptance & gate sign-off | `skills/enginetailor-acceptance/SKILL.md` | Every kept change must pass `native_smoke`, `gate_native` (`GATE PASS`, target 384/384 = 100.0%), and `gate_native --negative-control` (`CONTROL PASS`). |

## 2. Economy, Model Selection & Workflow Policy (Mandatory)

This campaign enforces strict compute and token economy:

1. **Agent Pool & Model Tiering (`~/.config/enginetailor/agent-pool-qwen4.json` via `source ~/.config/enginetailor/qwen4-native-launch.sh`):**
   - **Manager / Planner:** `minimax-m4` (`infini-ai/minimax-m4:high`, via local magpie gateway).
   - **Default Worker (profiling, MLX/Python graph cuts, benchmarking, reporting):** `flash` (`infini-ai/deepseek-v4.1-flash:high`).
   - **Mid-Tier Worker (complex graph orchestration / MTP verify state management):** `minimax-m4` (`infini-ai/minimax-m4:high`).
   - **Hard-Kernel Escalation Worker (custom bit-exact MSL / Metal reduction-order kernels):** `agy-neon` (`agy / gemini-4-neon:high`) FIRST; `opus-high` (`claude-opus-5-5[1m]:high`, **never `xhigh`**) only as last-resort fallback.
   - **Lightweight Subagents (code search, log summarization):** `naive-flash` / `naive-lite`.
2. **Lean Single-Worker Workflow:**
   - Run direct single-worker `spawn` (`max_parallel_workers=1`) serialized on `/tmp/enginetailor-metal.lock`.
   - Do **NOT** launch multi-agent HMZ/rlar loops or concurrent GPU workers (single Metal lock; contention destroys pairing stability and wastes tokens).
   - **Two-stage measurement cadence to save GPU minutes:**
     - *Stage 1 (Fast Screen, ~20 s):* `native_bench.py --blocks 1` + verify `100.0%` top-1 on `e1k`/`e4k`/`e16k` AND `> 0.15 ms` net reduction. Reject immediately if any window drops below `100.0%` or regresses.
     - *Stage 2 (Confirm, ~3.5 min):* `native_bench.py --paired-ab --blocks 5` (`5/5` pairs won, `<= 0.5%` drift, `+0 GB` swap) + `native_smoke` + `gate_native` (faithful + `--negative-control`).

## 3. Inkling-2-Mini M5 Ultra Experience — Already Transferred vs Dead Ends

### Already Landed in Round 1 (`997e9cbd`, `10.881 ms`, `-19.66%` vs oMLX, 384/384 exact — DO NOT REGRESS)
- **R1 (`QWEN4_OPT_PLE`)**: GPU FP8 windowed shard gather kernel (`mlx-token-lookahead-presized-kv`, `ba43d049`) — removed layer-2 `mx.eval(flat)` host stall (`-1.41 ms`).
- **R2 (`QWEN4_OPT_GDN`)**: Separate BF16 `in_proj_{qkv,z,b,a}` + oMLX 1-launch `qwen4_decode_step_fused` (`exact-fusion-copies-the-stock-reduction-order`) — 0.0 bit diff (`-0.91 ms`).
- **R3 (`QWEN4_OPT_HC`)**: `@mx.compile` deferred write + `mx.fast.rms_norm` (cached FP32 `1+w`) + 2-in-1 BF16 `down+inject` + zero-cost slice views (`mlx-compiled-decode-exact-primitive-cuts`, `7a64f9e3`; `mlx-int-index-is-gather-use-views`) — `-0.49 ms`.
- **R4 (`QWEN4_OPT_MOE`)**: 4-in-1 BF16 `gate+shared_gate+shared_up+shared_scale` GEMV + `softmax_topk_row` + `fused_moe_combine` (`exact-row-local-producer-consumer-fusion`, `moe-sorted-combine-one-kernel-bit-exact`) — `-0.46 ms`.
- **R5 (`QWEN4_OPT_ATTN`)**: Zero-pad `BatchQSAKVCache` `masked_decode_sdpa` + `attn_fused.prep_qk` (direct `position_ids`) — `-0.22 ms` on `e16k`.

### Tested & Rejected Dead Ends (DO NOT REPEAT)
1. **GDN 4-in-1 concatenated `in_proj_all` (`[12352, 2048]`):** flipped `e1k` token 56 (`45.3%` top-1), slower, `+1.5 GB` RAM.
2. **`hc_fused._kernel_write_norm` (256-thread reduction, `precise=False/True`):** 1-ULP drift vs `mx.fast.rms_norm`, dropped `e1k`/`e4k` top-1 to `9.4%`/`1.6%`.
3. **Raw `QSAKVCache` (`QWEN4_BATCH_CACHE=0`):** passed `e1k`/`e16k` at `100.0%` but flipped `e4k` token 6 (`4.7%`).
4. **`_EAGER_DISPATCH = False`:** regressed `suite_tpot_ms` by `+0.57 ms`.


## 4. Prioritized Candidate Menu (Transfer Inkling-2 Kernel Recipes Directly)

Execute in strict ROI order; add an env kill-switch (`QWEN4_OPT_*`, default ON) for each kept rung and preserve `fast_decode.ENABLED=False` zero-mutation fallback.

1. **Candidate K1 — Bit-Exact Metal Hyper-Connections Fusion (81 sites, #1 headroom: 1.5–2.5 ms):**
   - *Inkling-2 recipes:* `exact-fusion-copies-the-stock-reduction-order`, `exact-row-local-producer-consumer-fusion`, `exact-latency-fixes-for-tiny-gemv-kernels` (commit `6ae0af7a`).
   - *Design:* Copy MLX's exact `rms_norm` thread mapping, reduction order, and FP contraction mode (avoiding `hc_fused._kernel_write_norm`'s 1-ULP drift!) so `deferred_write + hc_norm + down_inject_gemv + up_gemv + mix_scale` collapses from ~7–8 launches/site to **1–2 Metal launches/site** with **0.0 bit diff** against `fast_decode` R3.
   - *Model routing:* Escalate to `agy-neon` (`agy / gemini-4-neon:high`) FIRST when writing/verifying custom MSL reduction-order kernels; use `opus-high` only as last-resort fallback.

2. **Candidate K2 — Bit-Exact Grouped Multi-Output BF16 GEMV for GDN `in_proj` (30 layers, 0.8–1.2 ms):**
   - *Inkling-2 recipes:* `exact-fp32-gemv-from-bf16-weight-copy` (commit `e90c4137`), `exact-gemv-wide-multivector-one-pass`, `exact-latency-fixes-for-tiny-gemv-kernels`.
   - *Design:* Dispatch `in_proj_qkv` (`[8192,2048]`), `in_proj_z` (`[4096,2048]`), `in_proj_b` (`[32,2048]`), `in_proj_a` (`[32,2048]`) in **one Metal launch** reading `x` once while keeping **independent per-output weight pointers and exact MLX `gemv_t` K-reduction order** (no weight concatenation, 0 extra RAM, 0.0 bit diff).

3. **Candidate K3 — BF16 QSA Attention Prologue + `dense_sdpa_gate` + Sparse Indexer Cut (10 layers, 0.4–0.8 ms):**
   - *Inkling-2 recipes:* `exact-row-local-producer-consumer-fusion`, `mlx-compiled-decode-exact-primitive-cuts`.
   - *Design:* Group BF16 `q_proj/k_proj/v_proj/index_qk_proj` into one exact multi-output BF16 GEMV launch; enable `attn_fused.dense_sdpa_gate` on zero-pad `BatchQSAKVCache` dense decode (`e1k`, `e4k`); audit `indexer` + `masked_decode_sdpa` primitive count at `e16k`.

4. **Candidate K4 — MoE Shared-Expert SwiGLU + `down_proj` + `fused_moe_combine` Epilogue Fusion (40 layers, 0.5–1.0 ms):**
   - *Inkling-2 recipes:* `moe-sorted-combine-one-kernel-bit-exact`, `exact-row-local-producer-consumer-fusion`.
   - *Design:* Fuse `shared_expert` SiLU*up + `down_proj` (`[2048, 512]` BF16) * `sigmoid(shared_scale)` directly into `fused_moe_combine` (saving 120+ tiny dispatches/token) while preserving exact FP32 accumulation order.

## 5. Verification & Deliverable Checklist

1. Run all GPU workloads under `python orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- ...`.
2. Unit-test every custom Metal kernel against stock MLX on Layer 0/3 (`mx.array_equal` / 0.0 max abs diff).
3. Run 5-block interleaved AB/BA: `python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --out runs/qwen4-native-kernel-frontier/paired-ab-5blocks.json`.
4. Run acceptance gates:
   - `python -m enginetailor.models.qwen4.native_smoke` (`SMOKE PASS`)
   - `ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8` (`GATE PASS`, target 384/384)
   - `... --negative-control` (`CONTROL PASS`)
5. Record every kept AND rejected candidate with exact numbers in `runs/qwen4-native-kernel-frontier/RESULT.md`.

## 6. Real-Input Prompt & Long-Context Semantic Testing (Transferred from Inkling-2)

Do NOT rely solely on synthetic random tensors or only the 128-token fixed-window TPOT benchmark. Following Inkling-2's proven multi-layer real-prompt verification suite (`enginetailor/models/inkling2/native_e2e.py`, `native_semantic.py`, `testdata/inkling2-e2e-prompts.json`, `testdata/inkling2-prompts.json`):

1. **Layer A — Real-Prompt End-to-End Generation & Fluency Check (`native_e2e` style):**
   - Test on real-world long-form prompts (e.g., `EXPERIENCE.md` commentary prompts from `enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json`, coding/reasoning/Chinese+English real user prompts, 256–512 output tokens, fresh cache, greedy).
   - Verify complete original-vs-candidate answer parity, zero repetition loops / degeneration / garbage tokens, and real end-to-end TTFT + TPOT behavior (especially critical for QSA sparse-attention and MTP acceptance rates on natural text vs technical logs).
2. **Layer B — Long-Context Semantic Needle Retrieval (`native_semantic` style):**
   - Reuse the probe design of `enginetailor/models/inkling2/semantic.py` & `native_semantic.py`: insert factual needles at multiple depths across long real prompts (`4k` / `16k`), verify the optimized native Qwen4 engine retrieves the exact answer on the full context (while the local-tail control fails), catching silent GDN state corruption, QSA indexer/mask drop bugs, or MTP KV/GDN rollback bugs that short tests miss.
3. **Frozen Capture Gate (Mandatory):**
   - `native_smoke` (`SMOKE PASS`) + `gate_native` (`GATE PASS`, target 384/384 = 100.000% on `e1k`/`e4k`/`e16k`) + `gate_native --negative-control` (`CONTROL PASS`).

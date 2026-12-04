---
task_contract_version: 2
change_class: measurement
integration_policy: archive_only
source_change_paths: ""
model: "Qwen/Qwen4-35B-A3B-FP8, revision not pinned; the download is in flight (hf download into ~/.cache/huggingface/hub), 33 safetensor shards, 60.2 GB FP8 routed experts + 113.6 GB bf16 in the unquantized graph, block size [128,128], dynamic activation scales, FP8 only on routed-expert weights (F8_E4M3), everything else bf16, vocab 248320 untied, max_position_embeddings 1048576, mtp_num_hidden_layers 1"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "not yet defined: this task's first deliverable is the workload. Target shape is one text-only decode case at batch 1, greedy, 128 generated tokens, EOS does not stop, fresh cache per request, cut at exactly 1024 / 4096 / 16384 tokens from this repository's own EXPERIENCE.md, the same frozen windows the inkling-2 lane reuses. No vision tower, no n-gram prefill helper, no MTP in round 1"
primary_metric: suite_tpot_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.qwen4.bench --out runs/bench-qwen4 --twin --blocks 5   # NOTE: this module does not exist yet; see 'Known verdict' below"
benchmark_repeats: 5
noise_budget: "not calibrated - there is no baseline to be noisy against. The A/A twin must be measured and reported before any latency claim; a twin drift above 0.5 % is a STOP, not a smaller gain. Priors from this chip, all measured in the inkling-2 native lane: A/A twin within 0.5 % on suite_tpot_ms at 5 blocks, and the M5 Ultra applegpu_g17d shader-profiler table drops dispatches, so any stall hypothesis needs the GPU command-buffer interval table beside it"
metric_level: L2
workload_coverage_policy_version: 1
workload_coverage: '{"kind":"text","scope":"Text-only decode at batch 1 and concurrency 1, 128 output tokens, at exactly 1024 / 4096 / 16384 input tokens, no vision tower and no MTP. This is a scoping read: it decides whether Qwen4 earns an EngineTailor lane, not a performance claim.","production_source":"No production request distribution is declared for this target. The three lengths come from the inkling-2 bring-up lane, which registered 1024 / 4096 / 16384 token windows cut from this repository''s own EXPERIENCE.md (tasks/inkling2-mini-m5ultra-bringup.md front matter). Qwen4 is a new family with no served traffic, so aggregation is per case only.","metrics":{"prefill":{"protocol":"First decode step after the full input is in cache, measured end to end including the prefill-to-decode handoff; model load excluded"},"ttft":{"protocol":"Request start to the first materialized output token, including the prefill-to-decode handoff"},"tpot":{"protocol":"suite_tpot_ms: decode wall time divided by 127 tokens after the first, over the frozen windows, EOS not allowed to stop generation"},"request_latency":{"protocol":"Request start to all 128 materialized output tokens"},"peak_memory":{"protocol":"mlx peak allocation in bytes read after each request, plus process RSS before and after the run"}},"supported_input_lengths":[1024,4096,16384],"excluded_lengths":[{"input_tokens":2048,"reason":"scoping reads 3 of the 6 review-grid lengths; the tier set must stay identical to the inkling-2 windows so the same bench and capture tooling applies unchanged","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":8192,"reason":"same, outside the frozen 3-tier set","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":32768,"reason":"outside the frozen 3-tier set, and QSA top-2048 index selection plus the KV cache for 10 full-attention layers have no measured cost model on this chip yet; adding it would widen the decision this task exists to bound","evidence":"Qwen4 config full_attention_interval=4 over 40 layers, indexer top-2048 budget, fetched 2026-12-04"}],"cases":[{"id":"e1k","role":"guard","weight":0,"input_tokens":1024,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 1024 tokens, cut with the same windows the inkling-2 lane froze (tasks/inkling2-mini-m5ultra-bringup.md). The cut must be reproduced and hashed before any measurement","correctness_protocol":"Frozen capture from the unmodified runtime on this same checkpoint, produced before any EngineTailor edit, plus teacher-forced top-1 against a transformers reference over the frozen windows; free-running agreement is evidence only","regression_rule":"No performance claim is made in this task. The case reports a single paired A/A twin and the candidate/baseline difference with its sign convention; a twin drift above 0.5 % stops the run"},{"id":"e4k","role":"guard","weight":0,"input_tokens":4096,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 4096 tokens, same cut and hash discipline as e1k","correctness_protocol":"Same frozen capture and teacher-forced check as e1k","regression_rule":"Same paired twin rule as e1k"},{"id":"e16k","role":"guard","weight":0,"input_tokens":16384,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 16384 tokens, same cut and hash discipline as e1k","correctness_protocol":"Same frozen capture and teacher-forced check as e1k","regression_rule":"Same paired twin rule as e1k, plus a swap-growth guard: any increase in swapped-out bytes during the run is a resource STOP"}],"aggregation":{"kind":"per_case_only","reason":"No production distribution is known for a target with no served traffic, and the three cases are reading points, not a scored mix. Each case is reported on its own; no weighted aggregate may be emitted.","evidence":"docs/WORKLOAD-COVERAGE.md permits per_case_only when no production distribution is known; all three cases are zero-weight guards"}}'
campaign_phase: stage0_scoping
campaign_cell_status: CLOSED
backlog_id: "qwen4-metal"
backlog_status: PARKED
floor_item: ""
recipe_ids: "none"
direction_policy_version: 0
win_bar: "ENABLE = pinned revision + one decode case at each of 1024 / 4096 / 16384 tokens reproduced twice within the reported twin noise + a frozen capture produced from the unmodified runtime before any EngineTailor edit + a profile that separates GDN recurrence, QSA index and selected attention, MoE expert path, hyper-connection projection, and host dispatch cost. WIN is not defined for this task: scoping produces a lane and a baseline, not a gain. Any optimization candidate belongs to the task that follows this one"
headroom_citation: "no EngineTailor tip exists on this chip for Qwen4, so no recoverable share can be cited. The measured prior that bounds the work is the inkling-2 native campaign: verify glue fusion removed 9.33 %, true lookahead removed 5.49 %, and KV presizing removed launch cost, all at dispatch or launch boundaries; the MoE combine, expert-qmv, loop-mix and MTP-verify gains were architecture specific to inkling2_loop and cannot be priced for Qwen4 before its own profile exists. The oq4e result in the same lane, where a weight-precision change produced no decode gain, predicts that precision work will not move Qwen4 if its decode is host-bound. If the profile cannot attribute the dominant cost, propose a bounded diagnostic; do not invent a recoverable share"
budget_limit: "one worker, <= 8h wall, <= 2 measurement rounds; the deliverable is a decision, not a tuned pipeline. Round 1 runs the stock path on the real checkpoint and freezes the capture and twin. Round 2 prices the five cost classes and writes the lane decision. If the stock path cannot decode 128 tokens at one length inside the budget, record that in RESULT.md as the finding and stop; do not start writing kernels to rescue it"
gate_module: enginetailor.models.qwen4.gate
gate_command: "python -m enginetailor.models.qwen4.gate   # NOTE: not registered yet; see 'Known verdict' below"
precision: fp8
fp8_baseline_attr: ""
---

# TASK: Scope Qwen4 on Metal and decide whether it earns a lane

**Slug:** `qwen4-m5ultra-scoping`
**Role:** read-only scoping study. Two rounds, no kernels, no source edits.
**Owner question this answers:** does Qwen4-35B-A3B-FP8 decode on this M5 Ultra, and if it does, what does the cost break down into?
**Follow-on task:** `tasks/qwen4-m5ultra-optimization.md`, which uses the scoping profile as its dispatch baseline.

## 0. Known verdict: this contract cannot dispatch yet

The front matter fails the repository's own compiler, and that is expected:

```
python3 -m orchestrate.task_contract tasks/qwen4-m5ultra-scoping.md --print-json
task contract: FAIL - unregistered acceptance gate 'enginetailor.models.qwen4.gate'
```

The gate cannot already be registered because `enginetailor/models/qwen4/` does not
exist. The same bootstrap exception is recorded in
`tasks/minimax-h3-m5ultra-scoping.md` section 0 and in the inkling-2 bring-up
task. Treat this file as **parked** until the lane's substrate lands through the
owner-review path. Do not send it through the ordinary optimization dispatcher,
do not relabel `change_class` to make it pass, and do not invent a gate module.
It is read-only work, so `measurement` and `archive_only` are the honest class.

`precision: fp8` is not a compiler problem. `fp8` is in the controlled vocabulary
(`orchestrate/task_contract.py:47`), and `fp8_baseline_attr` may stay blank: the
strict check at line 545 only fires when the module supports fp8 and the
`--fp8-baseline-attr` flag. The gate is absent, so the check never runs.

The front matter also carries `workload_coverage` with all three tiers as
zero-weight guards under `aggregation.kind = per_case_only`. This task claims no
gain, so no weighted aggregate is allowed and no case is scored. That matches
what scoping actually produces.

## 1. What the model is (primary sources, read 2026-12-04)

`Qwen/Qwen4-35B-A3B-FP8`. `config.json` and `model.safetensors.index.json` were
read on disk as the download ran. The repository ships no `modeling_*.py`, so the
execution path was read from `transformers` main (`modeling_qwen4_moe.py`,
`configuration_qwen4_moe.py`). Tensor shapes came from safetensors headers over
HTTP range on 7 of 33 shards.

The arithmetic that decides the lane:

| component | bytes |
| --- | --- |
| routed-expert weights, F8_E4M3, block [128,128] | 60.2 GB |
| the same graph unquantized, bf16 | 113.6 GB |
| embeddings, lm_head, router, shared expert, attention, linear attention, hyper, PLE, vision | bf16, on top of the 60.2 GB |

The official fp8 checkpoint fits in 96 GB unified memory with room for KV and
activation state. The bf16 graph does not fit. So the Metal work on this model
starts from the fp8 checkpoint or does not start.

Architecture facts, each measured against config or the index:

- 40 layers, hidden 2048, vocab 248320 untied, max position 1048576.
- MoE: 256 routed experts, top-8, plus one shared expert gated by a learned
  sigmoid. `moe_intermediate_size` 512. Router is bias-free linear `[256,2048]`
  with top-k renormalization.
- Attention in a fixed 3:1 pattern. Every group of 4 layers runs 3 Gated
  DeltaNet layers then 1 sparse-attention layer. Full-attention layers are
  3, 7, ..., 39, so 10 of 40. There is no sliding window.
- Sparse-attention layers use 16 query heads and 2 key/value heads at
  `head_dim` 256, GQA 8:1. A separate MQA indexer (4 query heads, 1 key head,
  dimension 128) mean-compresses keys by 4, scores with ReLU, and selects a
  top-2048 token budget. The result is a data-dependent mask. Stock causal
  SDPA and FlashAttention cannot run it.
- KV cache exists only in the 10 sparse layers, 2 key/value heads by `head_dim`
  256 in both directions, bf16.
- Gated DeltaNet layers use 32 value heads and 16 query/key heads at dimension
  128, a causal conv1d `[8192,1,4]`, `A_log`, `dt_bias`, and a recurrent state
  `[32,128,128]` per layer.
- Norms are 1-centered RMSNorm at epsilon 1e-6, not Qwen3's 0-centered form.
  There is no final norm tensor; the model ends in a hyper-connection mixer.
- One MTP layer is in the config. Round 1 of this task does not use it.
- A 20B n-gram embedding exists as 12 shards at `[1250028,128]` in fp8 at
  `layers.1`. Round 1 does not use it.

## 2. Prior art on this Mac (the part that decides build versus adopt)

Read in order of how much of Qwen4 each one actually runs:

1. **oMLX 0.8.2 ships a Qwen4 experimental implementation.** The path is
   `/Applications/oMLX.app/Contents/Resources/omlx/patches/mlx_vlm_qwen4_exp_compat/`.
   It vendors `mlx_vlm.models.qwen4_exp` (config, language, vision, cache,
   `qsa_fast`, `qsa_nax`, `hc_fused`, `hc_prefill_nax`, `hc_projection`,
   `attn_fused`), a `virtual_ple` and `ple_load_resources` layer, and a
   `residency` module. The bundled prefill helper has an adapter at
   `prefill_helper/adapters/qwen4_exp.py` that splits at any layer and carries
   the residual streams, linear recurrent and conv state, QSA key/value and
   indexer state, and positions across the cut. The adapter composes the same
   qwen35 patches the inkling-2 and minimax-h3 lanes already priced:
   `qwen35_gdn_chunked`, `qwen35_gdn_prework`, `qwen35_fa256_attention`,
   `qwen35_verify_qmm`, `qwen35_moe_gate_up_fusion`, `qwen35_oq_a8`,
   `qwen35_q4_mlp`, and `mlx_lm_mtp.prompt_priming`.
   This is a working, if experimental, path for Qwen4 on Metal. Adopt first.
2. **The Qwen4 implementation in `mlx_vlm_qwen4_exp_compat` already contains
   optimization seams.** `qsa_fast.py` reads selected four-token blocks
   directly from the K/V cache and has native score, top-k, main, and Nax main
   gates. `hc_fused.py` fuses the hyper-connection stream norm, down and inject
   projections with activation, and the up projection with stream mixing; the
   prefill form folds the epilogues into tensor-unit kernels and checks a
   bitwise mismatch on first use. `language.py` has an fp8 dequantize helper
   and an MTP runtime with a one-row step. These are candidates, not
   measurements.
3. **EngineTailor already has a Gated DeltaNet lane on Metal.**
   `enginetailor/models/d3lite/` runs vllm-sr/d3-lite, which is 18 Gated
   DeltaNet layers plus 6 full attention layers on a Qwen3.5-0.8B backbone.
   `enginetailor/models/d3lite/kernels.py` exposes the ApxInf and Graft kernels
   as MLX callables with `Dk`, `Dv`, `Hk`, and `Hv` template parameters, so the
   head counts and dimensions are arguments, not constants. The same module
   carries `causal_depthwise_conv` and `rope_half_split`. It is registered in
   `orchestrate/gate_registry.py` as `enginetailor.models.d3lite.gate_final`.
   Qwen4's Gated DeltaNet is the same recurrence at different dimensions. This
   is the in-tree starting point for the linear-attention half of the model.
4. **`enginetailor/ops/gdn.py` is a torch reference** with the chunk and
   recurrent forms, plus `l2norm`, `causal_conv1d_fn`, and a FlashInfer chunk
   variant. It is the correctness authority for the GDN op class.
5. **Qwen3.5-122B-A10B-MoE is already in-tree** at
   `enginetailor/models/qwen35/model_moe.py` with
   `enginetailor/backends/qwen35_moe.py` implementing native block fp8 at
   `BLOCK = 128` and `torch.float8_e4m3fn`, and `enginetailor/models/qwen35/gate.py`
   registered as `gate_moe` for fp8. Qwen4 uses the same block size and the
   same fp8 dtype on the same tensor class. The fp8 weight loader, dequant
   rule, and gate shape transfer; the layer wiring does not.

**What does not transfer from the inkling-2 lane.** The inkling-2 native
campaign reached -54.40 % against oMLX MTP-off at tip `dd4cfdf3` with all
gates green. Its wins split into two classes. Dispatch and launch cuts are
engine generic and should be re-derived on Qwen4's own visit schedule:
verify glue fusion, true lookahead, KV presizing, and the metal shader table
for dispatch counting. The rest was written against `Inkling2Loop` and is
worthless here: MoE combine for 128 experts and hidden 2304, expert-qmv for
NVFP4 and MXFP8 weights, loop-mix for the shared-weight middle loop, the
teacher-forced gate calibrated on inkling's own trajectory, and the
SWA-window reasoning behind semantic layer B. Qwen4 has no loop and no
sliding window, and its sparse attention produces a data-dependent mask.
Copying any of those would measure the wrong model.

## 3. Round 1, adopt and measure

Pin `Qwen/Qwen4-35B-A3B-FP8` at an exact revision before any measurement is
archived. The download is in flight into `~/.cache/huggingface/hub`; record the
resolved commit hash from the cache's refs and the total byte count from the
index. Weights stay on disk where they are. Do not copy them into the repo.

Reproduce one decode case at each of 1024, 4096, and 16384 tokens, with the
windows cut from EXPERIENCE.md under the same rule the inkling-2 lane froze.
Cut once, hash once, and reuse the hashed file for every arm. The prompts are
characters, not the bytes `wc -c` reports, because the source is CJK heavy.
Reuse the cut discipline, not a re-derived tokenizer path.

For each case record:

- the frozen capture from the unmodified runtime, written before any
  EngineTailor edit, bound to the exact checkpoint revision and source commit;
- peak MLX allocation bytes and process RSS, with swap growth before and
  after;
- the wall split into prefill, the prefill-to-decode handoff, and decode;
- a paired A/A twin at 5 blocks, with the drift, using the same ABBA or BAAB
  block order the inkling-2 bench uses.

Round 1 needs no registered gate. The deliverable is a correct decode, a
capture, and a twin. State plainly which runtime executed it.

## 4. Round 2, price the five cost classes

On the round-1 capture, attribute wall time to the five classes this model
actually has:

| class | what it contains |
| --- | --- |
| GDN recurrence | the 30 Gated DeltaNet layers, causal conv, q/k norm, state read and write |
| QSA | the 10 indexers, key compression, score, top-k selection, and mask construction |
| selected attention | the 10 sparse-attention layers, gathered block read, weighted sum |
| MoE expert path | router, top-8 selection, 8 routed experts plus the shared expert, combine |
| host dispatch | Python visit schedule, array materialization, and the gap between command buffers |

For each class report its share of one decode cycle at e1k and e16k. Compare
the MoE expert path against a measured dense fp8 peak on this chip at the same
total M before proposing any GEMM change. Compare the GDN recurrence against
the d3lite kernel at matched dimensions before proposing any recurrence
kernel. Compare host dispatch against the GPU command-buffer interval table,
not against the shader table, because the inkling-2 measurement on this exact
GPU showed the shader table drops dispatches and overstates idle threefold.

Then answer, on one page, does a lane exist. Three outcomes are all valid and
must be stated plainly:

- **Adopt.** oMLX's qwen4_exp path and its existing fusions are fast enough
  and measurable enough that the honest move is a thin EngineTailor wrapper
  around them, not a native engine. Name which oMLX seams the wrapper would
  expose.
- **Lane.** The profile shows a specific, nameable recoverable share, for
  example GDN recurrence sitting far from the d3lite matched-dimension price,
  or host dispatch dominating the cycle at e1k. Write that as the follow-on
  task with its option menu.
- **Decline.** The model does not decode here at one length, or the weights do
  not fit with cache and activation state, or the fp8 path cannot produce 128
  tokens within the budget. Record the measured peak and the failing stage.

## 5. STOP conditions

- The stock path cannot decode 128 tokens at 1024 input inside 8h of worker
  time. Record it and stop. Do not write kernels to rescue it.
- Weights plus cache plus activation state exceed 96 GB even on the fp8
  checkpoint. Record the measured peak and stop.
- The A/A twin drift exceeds 0.5 % on any case. Stop and report it; do not
  subtract the drift from the candidate difference and present the remainder
  as a gain.
- Any impulse to compare QSA numbers against the inkling-2 SWA numbers, or
  to reuse inkling's semantic layer B as a Qwen4 guard. Qwen4 has no sliding
  window, so that guard measures nothing.
- Any impulse to start MTP, the n-gram prefill helper, or the vision tower in
  this task. Each is a separate lane question with its own cost model.

## 6. Why this is saved as a task rather than a note

The prior-art survey in section 2 is the expensive part. It took a real
inventory of the oMLX bundle, a fetch of the Qwen4 config and tensor headers,
and a read of the existing EngineTailor model directory. That is what gets
lost when the finding lives only in a chat log. It is recorded here against a
parked contract so the next person starts at the decision instead of the
search.

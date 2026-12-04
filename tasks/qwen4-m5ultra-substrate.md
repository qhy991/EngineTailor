---
task_contract_version: 2
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "enginetailor/models/qwen4/, enginetailor/models/qwen4/runner.py, orchestrate/gate_registry.py, targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json, tests/test_module_layout_is_consistent.py"
model: "Qwen/Qwen4-35B-A3B-FP8 pinned at revision 7e689cc8aa1658cac9c3186dacd502852f312385, run directly through oMLX's qwen4_exp path, no conversion and no repack. 40 layers (30 gated-delta-net linear_attention + 10 full_attention at full_attention_interval=4), hidden 2048, vocab 248320 untied, head_dim 256, GQA 16/2 on attention, MQA indexer 4/1/dim128 with indexer_compress_ratio=4 and indexer_budget=2048, hc_count=4 hyper-connections, 256 routed experts top-8 plus 1 shared, moe_intermediate_size 512, mtp_num_hidden_layers 1, max_position_embeddings 1048576, rms_norm_eps 1e-6 one-centered, ple_layer_ids=[2] with a 20.48 GB fp8 n-gram PLE embedding"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 96 GiB unified memory, macOS 27.2.1, Metal 4, oMLX (0.8.2 installed; 0.8.5 published the Qwen4 M5-Ultra-80c benchmarks), mlx 0.32.4"
accelerator_count: 1
workload: "two frozen text-only decode configurations of the same checkpoint: batch 1, concurrency 1, 128 output tokens, greedy, fresh cache, at exactly 1024 / 4096 / 16384 input tokens cut from this repository's EXPERIENCE.md, the same windows the inkling-2 lane froze. Text only. Configuration 1 is MTP off (the paired baseline); configuration 2 is MTP on."
primary_metric: suite_tpot_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.qwen4.bench --out runs/bench-qwen4 --twin --blocks 5"
benchmark_repeats: 5
noise_budget: "not yet calibrated; this task produces the A/A noise floor that the optimization task's --noise-floor-pct consumes. An A/A twin runs inside every measured run before any paired claim. Twin drift above 0.5 % is a STOP, not a smaller gain"
metric_level: L2
workload_coverage_policy_version: 1
workload_coverage: '{"kind":"text","scope":"Text-only decode at batch 1 and concurrency 1, 128 output tokens, at exactly 1024 / 4096 / 16384 input tokens, no vision tower, no n-gram prefill helper. Two configurations of one checkpoint: MTP off and MTP on. This task builds the lane and the paired baseline; it makes no performance claim.","production_source":"No production request distribution is declared for this target. The three lengths are the frozen inkling-2 windows cut from this repository own EXPERIENCE.md, reused so the same bench and capture tooling applies unchanged.","metrics":{"prefill":{"protocol":"First decode step after the full input is in cache, measured end to end including the prefill-to-decode handoff; model load excluded"},"ttft":{"protocol":"Request start to the first materialized output token, including the prefill-to-decode handoff"},"tpot":{"protocol":"suite_tpot_ms: decode wall time divided by 127 tokens after the first, over the frozen windows, EOS not allowed to stop generation"},"request_latency":{"protocol":"Request start to all 128 materialized output tokens"},"peak_memory":{"protocol":"mlx peak allocation in bytes read after each request, plus process RSS before and after the run and any swap growth"}},"supported_input_lengths":[1024,4096,16384],"excluded_lengths":[{"input_tokens":2048,"reason":"the tier set must stay identical to the inkling-2 windows so the same bench and capture tooling applies unchanged","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":8192,"reason":"same, outside the frozen 3-tier set","evidence":"tasks/inkling2-mini-m5ultra-bringup.md front matter workload"},{"input_tokens":32768,"reason":"outside the frozen set; QSA top-2048 selection plus the sparse-layer KV cache have no measured cost model on this chip","evidence":"Qwen4 config full_attention_interval=4, indexer_budget=2048"}],"cases":[{"id":"e1k","role":"guard","weight":0,"input_tokens":1024,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 1024 tokens, cut with the same windows the inkling-2 lane froze (tasks/inkling2-mini-m5ultra-bringup.md). The cut must be reproduced and hashed before any measurement","correctness_protocol":"A content-addressed Frozen Golden Capture from the unmodified oMLX path on the pinned checkpoint, plus teacher-forced top-1 over the frozen windows","regression_rule":"No performance claim is made. The case reports a paired A/A twin and its measured drift; drift above 0.5 % stops the run"},{"id":"e4k","role":"guard","weight":0,"input_tokens":4096,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 4096 tokens, same cut and hash discipline as e1k","correctness_protocol":"Same frozen capture and teacher-forced check as e1k","regression_rule":"Same paired twin rule as e1k"},{"id":"e16k","role":"guard","weight":0,"input_tokens":16384,"output_tokens":128,"max_context_tokens":1048576,"batch":1,"concurrency":1,"cache_state":"Fresh request cache per visit; weights resident and warm","input_suite":"Windows of EXPERIENCE.md at exactly 16384 tokens, same cut and hash discipline as e1k","correctness_protocol":"Same frozen capture and teacher-forced check as e1k","regression_rule":"Same paired twin rule as e1k, plus a swap-growth guard: any increase in swapped-out bytes during the run is a resource STOP"}],"aggregation":{"kind":"per_case_only","reason":"No production distribution is known for a target with no served traffic, and the three cases are reading points, not a scored mix.","evidence":"docs/WORKLOAD-COVERAGE.md permits per_case_only when no production distribution is known; all three cases are zero-weight guards"}}'
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "qwen4-metal"
backlog_status: ELIGIBLE
# 0.2, not 1.x: this is phase-0 bring-up and it runs outside ordinary dispatch
# (protected_infrastructure plus owner_review), so the campaign records its floor
# rather than dispatching it. Same shape as tasks/minimax-h3-native-engine.md and
# tasks/inkling2-mini-m5ultra-bringup.md.
floor_item: "0.2"
recipe_ids: "none"
direction_policy_version: 0
win_bar: "ENABLE = the lane imports, python -m enginetailor.smoke passes, the registered qwen4 gate prints GATE PASS on the faithful baseline and CONTROL PASS on the negative control, the positive control reports the injected delay on both the bench and the e2e runner, the A/A twin drift is measured and recorded, and the Frozen Golden Capture is archived with its sha256 for the pinned checkpoint. WIN is not defined for this task: it produces the lane and the paired baseline, not a gain; the paired A/A twin must hold drift <= 0.5 %, and drift above that stops the run"
headroom_citation: "no EngineTailor tip exists on this chip for Qwen4, so no recoverable share can be cited. The measured prior that bounds the work is the inkling-2 native campaign, whose closing number on tip dd4cfdf3 is -56.62 % vs oMLX MTP-off (305.30 s vs 703.78 s, 2.31x) in evidence/FRONTIER-SYNTHESIS-stage4.md. The parked optimization task cites -54.40 % for the same tip; that figure is stale. The transferable share here is the dispatch and launch class only. One external datum belongs in the record: llama.cpp reports 22 % faster generation on an Apple M5 with GGUF Q4_K_M plus 3 MTP draft tokens, which is the largest published Metal-side lever for this model"
budget_limit: "one worker, <= 6h wall, <= 2 measurement rounds, run under the parent orchestrator rather than a persistent campaign manager, as the inkling-2 bring-up lane was. Round 1 lands the external lane, the registration, the Frozen Golden Capture and a real load of the fp8 checkpoint. Round 2 runs the 4-check calibration and writes the owner sign-off bundle. Writing any decode kernel is out of scope"
gate_module: enginetailor.models.qwen4.gate
gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8"
precision: fp8
fp8_baseline_attr: "omlx_qwen4_checkpoint_native_blockwise_fp8"
---

# Qwen4-35B-A3B-FP8 on the M5 Ultra: substrate and gate bring-up

## 0. Why this task exists

Two contracts are parked for Qwen4 and neither can dispatch.
`tasks/qwen4-m5ultra-scoping.md` (`stage0_scoping`, `CLOSED`, `PARKED`) declares the
workload, the five cost classes and the prior-art survey; its section 0 records the
compiler refusal `task contract: FAIL - unregistered acceptance gate
'enginetailor.models.qwen4.gate'`. `tasks/qwen4-m5ultra-optimization.md`
(`optimization`, `OPEN`, `ELIGIBLE`, floor 1.1) is the decode-cycle optimization
contract, and its prerequisite table lists six rows that are "blocker, not warning":
a lane that imports and passes smoke, a registered gate for its precision, a bench
module, a content-addressed frozen capture, an `ecosystem/intake.json` whose sha256
replaces `PENDING_SUBSTRATE`, and `recipe_ids` that resolve.

`enginetailor/models/qwen4/` does not exist. This task creates it, on the
owner-reviewed infrastructure path that `skills/enginetailor-new-model-bringup/SKILL.md`
requires for substrate and gate work.

## 1. The lane is external, and that is a choice here, not a constraint

The inkling-2 bring-up lane was external because it had to be: `mlx-lm` has no
`inkling2_loop` architecture on `main`, oMLX ships the only implementation, and the
published `mlx-community` oQ build came out of oMLX's own quantizer. Qwen4 is
different and the difference should be stated rather than inherited. Qwen4 has day-0
support upstream in `transformers`, `llama.cpp`, `vLLM` and `SGLang`, on Apple
Silicon through `mlx-lm` and `mlx-vlm`, and oMLX carries custom Metal kernels for QSA
and the gated residual plus a dedicated `qwen4_exp` checkpoint path, PLE handling and
MTP.

The lane is still external, for three measured reasons:

1. **oMLX is the most Qwen4-specific Metal implementation available.** It is the only
   one with Qwen4-specific Metal kernels and a checkpoint path written for this model,
   and its own site publishes Qwen4 benchmark rows for this exact hardware class
   (M5 Ultra, 80 cores).
2. **The tooling transfers.** The inkling-2 preparation lane already drives oMLX over
   HTTP with locks held in order, an A/A twin inside every run and a cold cache per
   request. Reuse costs less than a new `model.py` oracle and a new `MODEL_SPECS` entry.
3. **MLX leads on this hardware.** A third-party comparison on this chip class reports
   MLX prefill well ahead of llama.cpp (roughly 1.6 to 1.7 ktok/s against 1.0 at 4K to
   32K) with 35 to 39 % sooner first token. That is reported, not measured here.

So the deliverable is the external-lane shape that `enginetailor/models/mlx` and
`enginetailor/models/llamacpp` already use: `__init__.py`, `gate.py`, `bench.py`,
`smoke.py`, a `runner.py` that imports its heavy dependencies lazily and drives oMLX
over HTTP, and **one additive `GATES` entry** in `orchestrate/gate_registry.py`:
`"enginetailor.models.qwen4.gate": "enginetailor.models.qwen4.gate"`. There is **no
`model.py`** and **no `MODEL_SPECS` entry**, because an external lane ships no
`enginetailor/models/<lane>/model*.py` for `orchestrate/guard.py` to key on. Do not
create one to satisfy a check that the lane shape does not require.

## 2. The checkpoint runs as it is

An earlier reading of this checkpoint concluded that its blockwise fp8 cannot stay
packed on Metal, that residency therefore costs the bf16 graph at 113.65 GB, and that
the lane would have to run a quantized repack made on this box or downloaded from
`mlx-community`. **That conclusion is wrong and is withdrawn.** It came from reading a
different model's fp8 helper and the prefill adapter, then inferring that every fp8
path dequantizes. It ignored the Qwen4-specific path.

oMLX ships `omlx/patches/mlx_vlm_qwen4_exp_compat/`, written for this exact layout.
Its `virtual_ple.py` names "the official FP8 checkpoint", exposes the raw `F8_E4M3`
PLE shards as streaming virtual tensors instead of materializing them, and its
`residency.py` estimates resident bytes from the checkpoint headers alone. Run against
the local checkpoint:

| quantity | value |
|---|---:|
| supported | **True** |
| checkpoint | 60.17 GB |
| PLE n-gram table | 20.48 GB (34.0 % of the checkpoint) |
| resident, +5 % overhead | **63.17 GB** |
| with the PLE mmapped | 41.67 GB |
| force PLE SSD offload at a 96 GiB ceiling | **False** |

oMLX's residency model is the checkpoint's own storage size plus five percent, so the
weights stay at their stored width, and 63.17 GB fits in 96 GiB with room for the
cache and activations. `model_settings.py` lists `qwen4_exp` in `_A8_EXACT_MODEL_TYPES`
with "routed-expert A8", and `model_profiles.py` carries `qwen4_ple_ssd_offload` and
`qwen4_gdn_decode_wide_proj` as Qwen4 settings, which agrees.

So the lane runs `Qwen/Qwen4-35B-A3B-FP8` directly and declares `precision: fp8`, a
token the contract vocabulary already carries. No conversion, no repack, no
third-party download. The estimator is header-based, so a real load is round 1's
proof, and the failure mode to watch is the allocator's peak on top of the 63 GB
rather than the weight bytes.

The byte decomposition is kept only as a cross-check, from the shard headers, 64,361
tensors:

| component | tensors | as stored |
|---|---:|---:|
| routed experts | 31,488 | 33.02 GB fp8 |
| PLE n-gram embedding | 137 | 20.48 GB fp8 |
| attention (incl. indexer) | 477 | 2.94 GB bf16 |
| embed + lm_head | 2 | 2.03 GB bf16 |
| dense MLP, router, shared expert | 313 | 0.84 GB bf16 |
| hyper-connections | 334 | 0.71 GB bf16 |
| vision | 117 | 0.07 GB |
| MTP | 4 | 0.02 GB |
| **total** | 64,361 | **60.16 GB** |

One correction from it survives and belongs in the parked scoping doc, which states
that only routed-expert weights are `F8_E4M3`: the PLE n-gram embedding is fp8 too, and
it is 34 % of the stored bytes. That is the number the `qwen4_ple_ssd_offload` knob is
aimed at.

## 3. The arms, and what the win is measured against

Two runtime configurations of the one checkpoint are measured in the same windows and
reported together:

1. **MTP off.** The paired baseline every optimization claim in the follow-on campaign
   is made against.
2. **MTP on**, the checkpoint's embedded native draft head.

No separate artifact exists per configuration. The pinned official checkpoint is the
only weight set involved.

MTP deserves an explicit sentence in `RESULT.md`. It is the largest published
Metal-side lever for this model (llama.cpp reports 22 % faster generation on an Apple
M5 with GGUF Q4_K_M and 3 draft tokens), oMLX ships it, and the parked optimization
task excludes it from round 1. That exclusion is defensible for a profiling round, but
the record should say which configuration each round measures, so nobody reads a
round-1 gain under MTP off as the model's headroom.

## 4. Deliverable: the frozen capture and the stock baseline

Produce the Frozen Golden Capture from the unmodified oMLX path on the pinned
checkpoint over the three frozen windows, content-addressed with its sha256, with the
tokenizer named. The operator's own survey records that Qwen4's tokenizer needs
`tiktoken` plus `trust_remote_code=True` and that `tokenizer-compat/` yields different
ids, so the capture must name which it used.

Say plainly in `RESULT.md` that this lane has **no independent oracle**. The
inkling-2 lane's bf16 oracle is unavailable, because the bf16 reference graph is
113.65 GB on a 96 GiB box, so the gate anchors on oMLX's own unmodified path plus
teacher-forced top-1. That is a weaker anchor and the follow-on win bar must say so.

Also run the external Peer Anchor so the lane is not measuring its own shadow:
llama.cpp with `ggml-org/Qwen4-35B-A3B-GGUF` at Q6_K, and the same with
`--spec-type draft-mtp --spec-draft-n-max 3`. Record both as context with the exact
build named. If llama.cpp is not installed on this box, say so and record the anchor
as unavailable rather than substituting a number from elsewhere.

## 5. Deliverable: the 4-check calibration

Per `skills/enginetailor-new-model-bringup/SKILL.md`, with the commands it names:

1. **Faithful baseline** prints `GATE PASS` inside the baseline-derived tolerance.
2. **Negative control** on a deliberately corrupted candidate prints `CONTROL PASS`,
   meaning it failed as it must. A deterministic check stays beside any semantic review.
3. **Positive control**: inject a known fixed delay into the target segment; the bench
   and the e2e runner must both report that exact delta. This is what catches a shadow
   bench, which is the specific risk of a lane whose "engine" is an HTTP hop.
4. **A/A noise floor** via `python -m enginetailor bringup calibrate-aa --command
   "<stock bench command>" --metric-regex "<regex>" --pairs 5 --max-drift-pct 0.5 --out
   runs/<slug>/aa_calibration.json`, recording median spread, tail spread, peak memory
   and swap growth. Any swap growth on unified memory is a hard resource STOP. Also run
   `python -m enginetailor.roofline calibrate --backend auto` and record this chip's
   peaks.

The stock A/A twin must exist before any candidate does. Two host facts are carried
from the inkling-2 lane and still hold: general `sudo -n` is refused, and the system
HTTP proxy on `127.0.0.1:7890` is honoured by `urllib` without the system's bypass
list, so a localhost request returns an empty `HTTP 503` and the runner must opt out
of proxies.

## 6. Deliverable: intake and hash

Create `targets/qwen4-35b-a3b-fp8-m5ultra-decode-v1/ecosystem/intake.json` in the
schema the existing targets use: a `decisions` list whose entries carry `candidate_id`,
`evidence[]` with `path` and `sha256`, `reason` and `status`. Its sha256 replaces
`PENDING_SUBSTRATE` in the optimization contract's `optimization_intake_sha256`, and it
is registered with `python -m enginetailor campaign register-intake --name <name>
--path <path> --sha256 <digest>`. Note the ordering trap: dispatch fails closed until
the intake is registered, so the bring-up campaign initializes with
`--ecosystem-policy optional` and the follow-on optimization campaign does not.

## 7. Corrections to carry into the two parked contracts

1. Pin the revision `7e689cc8aa1658cac9c3186dacd502852f312385`; drop "revision not
   pinned; the download is in flight".
2. Fix the precision-layout paragraph: the PLE n-gram embedding is fp8 too, 20.48 GB,
   34 % of stored bytes.
3. Strike any bf16-residency argument. The checkpoint runs at its stored width and
   residency is about 63 GB.
4. Keep `precision: fp8`; that token already exists in the contract vocabulary, so no
   extension is needed.
5. Replace the `headroom_citation`'s -54.40 % with the campaign's own -56.62 % on tip
   `dd4cfdf3`.
6. State that round 1 measures MTP off while the largest published Metal lever for
   this model is MTP.
7. Record the absent independent oracle and what the gate anchors on instead.
8. Point `benchmark_command` and `gate_module` at an external lane: no `model.py`, no
   `MODEL_SPECS` entry, one additive `GATES` entry.

## 8. Repo state found during this survey

`campaigns/qwen4-35b-a3b-fp8-m5ultra-decode/` holds only `HOST-CHECK.json`. A separate
clone sits at `/private/tmp/qwen4-pr-wt` on `feat/qwen4-scoping-task` (three doc
commits, clean tree); `main` carries the same three docs under different hashes.
`/tmp/qwen4_meta/` holds the fetched `config.json`, `modeling_qwen4_moe.py`,
`configuration_qwen4_moe.py` and a `bf16_index.json` whose `total_size` of
113,646,523,896 B is the bf16-expanded figure, useful only as a cross-check and no
longer as a residency claim.

`/tmp/qwen4_bytes1` (30,306,425,957) with `/tmp/qwen4_time1` (epoch 1796359648, Dec 4
11:27) is an unexplained leftover from an earlier fingerprint pass. It is not download
progress: no checkpoint bytes had landed by 11:27, and all 60.18 GB of that day's blobs
carry mtimes after 11:54. Nothing may be built on that number until it is re-derived.

The minimax-h3 closure report records that `python -m enginetailor.smoke` cannot pass
because `enginetailor/headroom/__main__.py` calls `sys.exit(main())` at import. **That
claim does not reproduce.** The call is guarded by `if __name__ == "__main__":`, and
importing `enginetailor.headroom.__main__` under this repo's `.venv` prints no exit.
Correct the closure report. Whether smoke passes end to end is untested here and is
this task's check to make.

## 9. Never

- Never invent a gate module, relabel the change class, or weaken a gate to make a
  contract compile.
- Never widen a gate tolerance to admit a candidate.
- Never add a `model.py` or a `MODEL_SPECS` entry to satisfy the internal-lane check
  that this external lane does not require.
- Never convert, repack or re-download the checkpoint to make it fit. It fits as it
  is, and that is the point.
- Never let a load push the machine into swap. Check swap before and after; growth is a
  hard STOP.
- Never present a cross-arm absolute number as the win, and never let the stock A/A
  twin stand in for a candidate comparison.
- Never start the vision tower or the n-gram prefill helper in round 1.
- Never claim an optimization result in this task. It produces a lane and a baseline.

## 10. Owner sign-off bundle

The pinned revision; the Frozen Golden Capture hashes and the tokenizer named; the
4-check calibration receipts; the external Peer Anchor table with llama.cpp's build
named or recorded as unavailable; `OBJECTIVE.md` budget and constraints; and the two
things the optimization contract needs to dispatch, the `GATES` entry and the intake
sha256.

## 11. Budget and execution shape

One worker, at most 6 hours wall, at most 2 measurement rounds, and it runs under the
parent orchestrator rather than a persistent campaign manager, exactly as the
inkling-2 preparation lane did. Every model load, benchmark and profile runs under the
shared accelerator lock `/tmp/enginetailor-metal.lock`, which the live
`minimax-h3-native-m5ultra-stage3` campaign holds until `2026-12-07T02:31:45Z`.
Residency does not serialize, and two resident models on this box is the thin margin
to watch. Round 1 lands the external lane, the registration, the Frozen Golden Capture
and a real load of the fp8 checkpoint. Round 2 runs the 4-check calibration and writes
the sign-off bundle. If it cannot be measured within the budget, record that as the
finding and stop; the optimization contract stays parked.

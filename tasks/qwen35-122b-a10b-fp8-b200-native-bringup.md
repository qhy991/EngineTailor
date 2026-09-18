---
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "omoe/model_qwen35_moe.py, omoe/loader_qwen35_moe.py, omoe/gate_qwen35_moe.py, omoe/bench_qwen35_moe.py, omoe/graph_decode_qwen35_moe.py, omoe/backends/qwen35_moe.py, tests/test_qwen35_moe_manifest.py, orchestrate/guard.py, orchestrate/gate_registry.py"
model: "Qwen/Qwen3.5-122B-A10B-FP8 @ a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9; text backbone only"
hardware: "exactly 1x NVIDIA B200 sm_100 selected from physical GPU 0, 1, or 2; physical GPU3 forbidden"
workload: "native OMoE single-GPU decode; exactly 32768 populated tokens/request; distinct B=16 and B=32; 128 sync-free greedy steps; vision and MTP excluded"
primary_metric: aggregate_decode_tokens_per_s
metric_direction: higher
benchmark_command: "python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5"
benchmark_repeats: 5
guardrail_command: "python -m omoe.smoke"
noise_budget: "paired median effect must exceed 3%; report all five raw samples, p10/p90, CUDA-event ms/step, wall tokens/s, and peak allocated/reserved memory"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: QWEN35-122B-OMOE-NATIVE-BRINGUP
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "closure-inventory-reachability-probe, decode-attention-context-bucket-graph, graph-replayed-autocast-weight-casts, moe-masked-grouped-gemm-block-m-by-expected-m, masked-varlen-grid-bound-by-real-token-upper-bound, register-budget-requires-occupancy-limiter-match"
direction_policy_version: 0
win_bar: "ENABLE = frozen environment closure + exact text-only native-FP8 checkpoint coverage + independent reference cross-check reported + negative control convicts + B=1/B=16/B=32 gate PASS + real 32768 state fidelity + B16 and B32 capacity PASS + median5 baseline/profile; no speedup claim is required in Stage 1"
headroom_citation: "new OMoE model-family bring-up has no native tip. Owner checkpoint census measured about 115.2 GiB text-generation weights and about 24 GiB B32/T32768 BF16 full-attention KV on a 183359 MiB B200; the prior SGLang reachability census identified dynamically reached SM100 FlashInfer MoE and DeepGEMM block-FP8 cubins, but no uncontended OMoE timing exists"
budget_limit: "one Codex gpt-5.6-sol high worker, <=24h wall; zero PTX/SASS speed candidates before ENABLE; at most one admitted external kernel backend per operator role; no package install, no stock site-packages edit, no second GPU, no GPU3 query/use, no SGLang/vLLM/TensorRT-LLM model runner"
gate_module: omoe.gate_qwen35_moe
gate_command: "python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8"
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
---

# TASK: bring up Qwen3.5-122B-A10B-FP8 natively inside OMoE

**Slug:** `qwen35-122b-a10b-fp8-b200-native-bringup`

**Role:** owner-authorized Stage-1 model-family substrate, correctness
authority, capacity proof, and frozen 32K decode baseline. This is not a
performance-candidate task.

**Checkpoint:** `$ANE_MODEL_DIR`, exact revision
`a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`.

**Pinned environment:**
`$HOME/.venvs/sglang-qwen35-122b`; PyTorch 2.11.0+cu130,
FlashInfer 0.6.14, DeepGEMM 0.1.4.post1, sgl-kernel 0.4.4, Triton 3.6.0,
safetensors 0.8.0.

## 0. Owner-review workflow and immutable boundaries

This is Stage 1 and runs outside ordinary campaign dispatch because the new
gate cannot be registered before it exists. The task starts from `base`, which
intentionally contains only the minimal OMoE substrate and Llama worked
example. Do not copy the Qwen3.5-2B family back from `main`; independently
implement the MoE family against the pinned checkpoint and admitted public
kernel APIs.

The front matter is legacy-mode by design: one-shot task compilation cannot
validate an acceptance gate that does not exist yet. Consequently the owner,
not automatic campaign merge, enforces the declared exact source paths. Do not
edit any other path. `orchestrate/guard.py` and `orchestrate/gate_registry.py`
changes must be additive and small. The final branch is owner-review only.

The worker is leased exactly one physical GPU through
`CUDA_VISIBLE_DEVICES`. Never inspect, select, reset, or use another device.
Physical GPU3 is forbidden even for `nvidia-smi`; use the logical visible
device only. Do not kill or compete with unrelated GPU processes.

## 1. Environment and checkpoint closure first

Before allocating model weights:

1. Run `python scripts/probe_vendor_env.py --require --out vendor-env.md`.
2. Record package versions, import origins, CUDA runtime, and public APIs used.
3. Parse `config.json` and `model.safetensors.index.json` without tensor loads.
4. Produce a deterministic manifest with every required text tensor's name,
   shard, shape, dtype, and byte count.
5. Prove all `model.visual.*` and `mtp.*` tensors are excluded.

Stop and report rather than installing or upgrading a package. Never modify
stock site-packages.

## 2. Architecture contract to verify from source and tensors

- 48 decoder layers: 36 `linear_attention`, 12 `full_attention`;
- hidden size 3072, 32 query heads, 2 KV heads, head dimension 256;
- 256 routed experts, top-8, expert intermediate 1024;
- shared expert plus shared-expert gate;
- checkpoint-native E4M3 block-FP8 expert/dense weights with 128x128 inverse
  scale blocks and dynamically quantized activations;
- BF16 activations, recurrent state, full-attention KV, and outputs;
- partial rotary dimension and multimodal-RoPE metadata as actually required by
  text-only positions;
- untied BF16 LM head;
- text generation excludes vision and MTP.

State which assumptions were confirmed and which were corrected.

## 3. Deliverables

| File | Contract |
| --- | --- |
| `omoe/loader_qwen35_moe.py` | shard-indexed selective loader; preserves FP8/scales; never builds a complete CPU dict or BF16 mirror; manifest-only mode requires no CUDA |
| `omoe/model_qwen35_moe.py` | frozen eager reference semantics plus separate candidate/backend seams; owns router, top-8, shared expert, GDN, full attention, norms, and untied LM head |
| `omoe/backends/qwen35_moe.py` | narrow public-kernel adapters with explicit scale/layout/workspace contracts; no SGLang model-runtime import |
| `omoe/graph_decode_qwen35_moe.py` | static-address B16/B32 graph path; full-attention KV, GDN conv/recurrent state, routing buffers, workspaces, and on-device greedy feedback; exact reset/restore |
| `omoe/gate_qwen35_moe.py` | independent oracle fixtures, faithful gate, and negative control; exactly one terminal `GATE PASS/FAIL` or `CONTROL PASS/FAIL` line |
| `omoe/bench_qwen35_moe.py` | fixed 32768 context, B16/B32, 128 steps, CUDA-event and wall timing, five raw repeats, peak memory, prefill secondary data |
| `tests/test_qwen35_moe_manifest.py` | CPU-only config/manifest/byte-accounting and exclusion tests |
| `orchestrate/gate_registry.py` | additive `omoe.gate_qwen35_moe` capability with only the faithful FP8 flag surface |
| `orchestrate/guard.py` | additive model spec freezing the reference/oracle symbols transitively |

The OMoE runtime may call FlashInfer, DeepGEMM, CUTLASS/Triton, or sgl-kernel
through documented public operator APIs. It must not invoke an SGLang, vLLM,
or TensorRT-LLM model runner, scheduler, server, cache manager, or distributed
engine. Do not copy a vendor model class wholesale.

## 4. Memory contract

Before full load, implement and run an exact estimator for:

- loaded text tensors by dtype and role;
- B16 and B32 32768-token full-attention KV;
- GDN convolution and recurrent state;
- routing/permutation/reduction buffers;
- expert and dense GEMM workspaces;
- logits/sampling buffers;
- CUDA Graph private pools and allocator reserve.

Require a conservative safety margin below 183359 MiB. A B32 OOM is a failed
capacity result; do not shrink the context, batch, model, cache, expert count,
or precision contract.

## 5. Correctness authority

The new oracle must not validate itself. Use independently generated
Transformers or pinned SGLang fixtures and unload the external implementation
before loading OMoE. Report, at minimum:

1. block-FP8 linear fixture with exact inverse-scale convention;
2. router logits, top-8 indices/weights, normalization, and routing histogram;
3. routed expert plus shared-expert composition;
4. GDN prefill and recurrent update;
5. full-attention output at short and long positions;
6. layer logits and end-to-end teacher-forced top-1;
7. distinct-prompt B16/B32 agreement;
8. graph versus eager output and exact post-32768 state reset/replay;
9. a negative control that reliably fails.

Global teacher-forced top-1 must be at least 98%. Report max/mean tensor error
and routing agreement as diagnostics; do not relax the bar to make a backend
pass. If the full independent reference cannot fit, freeze fixtures in a
separate unload/reload phase and document their hashes.

## 6. Frozen baseline

For each of B16 and B32:

- create deterministic distinct 32768-token sequences;
- populate real KV and GDN state; synthetic zero state is forbidden;
- exclude prefill from the decode timer but report prefill time separately;
- compile/capture, then restore the exact post-32768 state;
- run one untimed qualification repeat;
- run five timed repeats of 128 sync-free greedy steps;
- restore the same state before every repeat;
- retain all samples and positions;
- report CUDA-event median ms/batch-step, aggregate tokens/s, wall tokens/s,
  p10/p90, peak allocated/reserved memory, and any capacity failure.

Also produce a stage/kernel profile covering MoE GEMMs, route/permute/reduce,
full-attention KV streaming, GDN, dense projections, LM head, and graph gaps.
Do not perform PTX, inline-PTX, SASS, tile, stage, or schedule optimization in
this task. The profile is the evidence gate for the later performance campaign.

## 7. Acceptance and finish

ENABLE requires environment closure, exact loader coverage, independent
cross-check, convicting negative control, B1/B16/B32 faithful gate, exact graph
state restoration, B16/B32 32K capacity, the median-five baseline, and the
stage profile. A partial implementation is `STOP`, not a claimed model support.

Commit only the declared worker-owned source/tests. Keep `RESULT.md`, raw runs,
manifests, and profiles uncommitted for owner archive. End with:

```
TASK-DONE qwen35-122b-a10b-fp8-b200-native-bringup
```

The owner reviews and lands the branch, refreshes `base`, and only then resumes
the PTX/SASS performance campaign.

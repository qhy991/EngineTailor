---
task_contract_version: 2
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "moonshotai/Kimi-K3 revision 9f62e4e9fffbd0a83ddd60e1c209d828994b3569; weight-free local SiTU operator evidence"
hardware: "1x NVIDIA B200 sm_100 under the exclusive physical-GPU-0 campaign lease"
accelerator_count: 1
workload: "read-only pinned-SGLang K3 SiTU ABI and capture-seam qualification; no invented route distribution and no performance claim"
primary_metric: "abi_capture_evidence_complete"
metric_direction: "higher"
benchmark_command: "ANE_PREFILL_GEMM=fp8 PYTHONPATH=$HOME/sglang-kimi-k3-pinned/python $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_kimi_k3_situ --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128"
benchmark_repeats: 1
guardrail_command: "ANE_PREFILL_GEMM=fp8 PYTHONPATH=$HOME/sglang-kimi-k3-pinned/python $HOME/.venvs/omoe-flux-r2-runtime/bin/python -m omoe.gate_kimi_k3_situ --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128 --negative-control"
noise_budget: "not applicable: archive-only authority task; no latency comparison or retry"
metric_level: L2
cell: "17"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "K3-SITU-P0-ABI-CAPTURE"
backlog_status: ELIGIBLE
floor_item: "0.1"
recipe_ids: "isolated-block-harness-reveals-jit-subprocess-deps,zeros-like-preserve-format-keeps-stride-permutation"
direction_id: "k3-situ-d1-abi-capture"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "kimi-k3-b200-sglang-situ-v2"
ecosystem_policy_version: 1
optimization_intake_path: "targets/kimi-k3-b200-sglang-situ-v2/ecosystem/intake.json"
optimization_intake_sha256: "0c53793d7796dade5cc41a48116caa540355d18dfe35f3696f645bc7dd5111b2"
ecosystem_candidate_ids: "sglang-k3-pinned"
win_bar: "evidence SLA: complete the named ABI/capture ledger or return a precise executable STOP plan; no performance WIN or ENABLE is legal"
headroom_citation: "The lab experiment experiments/k3-situ-bringup-v1/experiment.json is DRAFT with zero workload rows; pinned source and target geometry justify authority capture, not performance headroom. Cell 17 and K3-SITU-P0-ABI-CAPTURE explicitly authorize this source-neutral prerequisite."
budget_limit: "one archive-only worker, at most 90 minutes wall, zero product-source changes, zero performance candidates, one faithful gate/control pair, and no package/environment mutation"
gate_module: omoe.gate_kimi_k3_situ
gate_command: "ANE_PREFILL_GEMM=fp8 PYTHONPATH=$HOME/sglang-kimi-k3-pinned/python python -m omoe.gate_kimi_k3_situ --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128"
precision: fp8
fp8_baseline_attr: kimi_k3_situ_mxfp4w_g32_mxfp8a_g128
---

# TASK: Establish Kimi-K3 SiTU ABI and lawful capture authority

Read `.task-contract.json` first. This is an archive-only measurement task.
Leave tracked product source exactly at the immutable dispatch base, implement
no candidate, modify no default, and self-dispatch nothing.

## Fixed authorities

- Geometry: `$HOME/kimi-k3-kernel-lab/target/target.json` at the
  contract-bound digest. Weight MXFP4 group size 32 and activation MXFP8 group
  size 128 are distinct facts.
- Runtime source: clean pinned SGLang commit
  `8d050dd880b8d176d6fa374f8663b6ee4560dc42`.
- Runtime Python:
  `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` with only the pinned
  SGLang `python/` added to `PYTHONPATH`.
- Lease: `ANE_CAMPAIGN_GPUS=0`, with exactly physical GPU 0 exposed to CUDA.
  `ANE_MODEL_DIR` and `ANE_CONDA_ENV` must be absent.
- Claim ceiling: local SiTU operator correctness and ABI reachability only.

## Required sequence

1. Record TASK/contract/base hashes, clean worktree, runtime/source commits,
   target digest, CUDA/GPU identity, package paths/versions, and the absence of
   forbidden target environment variables.
2. Read the K3 lab `AGENTS.md`, `DESIGN.md`, target, draft experiment, and both
   mini-system records. Read the pinned SGLang K3 model/quantization call sites
   and all four SiTU implementations. Do not treat stored prose as executed
   reachability.
3. Run the exact `gate_command` and require `GATE PASS`. Run the guardrail
   command and require `CONTROL PASS`. Preserve their structured output.
4. Produce an ABI ledger for all four lanes: entry point, source path and hash,
   condition/selector, input/output dtype and shape, strides/layout,
   scale/group contract, destination allocation ownership, empty-expert
   behavior, compilation/loading mechanism, and evidence status
   (source-derived versus executed).
5. Specify the smallest default-off capture seam that can record real
   prefill/decode row counts, expert-token histograms including zeros, shapes,
   strides, scale layouts, selected lane, and source/artifact identity without
   copying tensors or changing numerics. Reuse the lab's external adapter.
6. If an existing reviewed execution artifact already contains all required
   row facts, cite its immutable path/hash and draft the exact K3 lab CLI steps
   to add and freeze those rows. Otherwise provide an executable capture plan
   with command, selector, output schema, rollback, and claim boundary. Never
   invent or statistically synthesize production route distributions.
7. Record the lab schema's zero-dimension behavior and whether it can faithfully
   represent a zero-token expert. Do not edit generated projections or frozen
   records; propose a manager-owned follow-up only if a canonical source change
   is actually required.
8. Run the repository smoke/focused tests available at the immutable dispatch
   base, prove tracked source is unchanged, write `RESULT.md`, and run worker
   handoff.

## Verdict contract

A complete task is `STOP / TESTED_STOP / MEASURED_STOP`, `gate: PASS`,
`default_on: false`, `win_bar_met: false`, and `strategic_merge: false`. It
changes no source and makes no performance claim. If faithful gate/control,
identity, or required evidence cannot be established, report the precise FAIL
or STOP and executable reopen trigger; do not mutate the target to make it
pass.

Classify both declared recipes exactly once. Keep evidence under
`runs/kimi-k3-situ-p0-abi-capture/` and finish with:

`TASK-DONE kimi-k3-situ-p0-abi-capture`

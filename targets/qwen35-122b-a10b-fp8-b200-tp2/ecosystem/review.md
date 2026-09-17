# Ecosystem review — SGLang Qwen3.5-122B FP8 B200 TP2

Reviewed 2026-08-09 against the fixed tuple in `broad.json`. Discovery used
official upstream repositories and documentation, the pinned SGLang source,
the local checkpoint configuration, installed library metadata, and existing
process-local bring-up evidence. Admission here permits bounded trials only;
it does not establish correctness, performance, or provider qualification.

## Fixed runtime boundary

- SGLang commit `2a51dee179cb3ebde8cf54185017eba65217203a` is the only
  executable model runtime for this campaign. OMoE supplies campaign control,
  contracts, evidence, qualification, Capsule packaging, and Runtime Host
  admission; it must not introduce a second model runner.
- The model revision, FP8/BF16 precision contract, TP2 world size and workload
  matrix are immutable. GPU3 is outside the campaign authority.
- The current controller interpreter reports torch 2.13, whereas the pinned
  SGLang source requires torch 2.11. Provider launch must therefore bind a
  clean environment before any correctness or performance result is accepted.

## Candidate decisions

- `sglang-runtime`: admitted. This is the owner-selected provider and owns
  Qwen3.5 model execution, hybrid cache, TP scheduling, and model-facing
  runtime semantics. Its dirty development checkout is not a release artifact;
  workers must start from the pinned clean campaign/task source closure.
- `flashinfer-0.6.14`: admitted. The SGLang source pins the exact FlashInfer
  archive and existing reachability evidence observes its SM100 MoE kernels.
  Exact cubin hashes, scale layout, graph legality and routing-shape dispatch
  remain qualification requirements.
- `deepgemm`: admitted conditionally. It matches the block-FP8 GEMM lane and
  was dynamically reached, but wheel/source/JIT provenance and UE8M0 scale
  handling must be closed before a result can pass.
- `cutlass-sm100`: admitted as a bounded source-visible alternative. Only a
  clean checkout at the pinned SGLang dependency revision may produce a
  candidate. The modified local CUTLASS checkout is evidence, never authority.
- `nccl-2.29.7`: admitted for TP2 communication trials. The provider must
  record the actually loaded NCCL binary, topology-safe configuration, message
  sizes, protocols and graph-capture status. SGLang custom all-reduce remains
  an independent comparison lane.
- `pytorch-2.11`: admitted as the graph/custom-op/distributed substrate locked
  by SGLang. The controller's torch 2.13 installation is explicitly excluded
  from provider qualification.
- `triton-3.6`: admitted for bounded routing, GDN, cache and composition
  kernels already represented in SGLang. Generated SASS, resources and timing
  decide the result, not source appearance or PTX alone.
- `transformers-5.12.1`: admitted only for frozen architecture/checkpoint
  semantics and oracle fixtures. It is not a serving or benchmark backend and
  cannot replace SGLang.

## Bootstrap audit incident

During this control-plane audit, an inventory command and several campaign
status calls ran before `ANE_CAMPAIGN_GPUS=0,1,2` was pinned. The inventory
command truncated output after three rows, but `nvidia-smi` enumerates devices
before shell truncation; the historical status path likewise queried the
default device inventory before checking availability. These control-plane
calls did not satisfy the campaign's stronger "never query physical GPU3"
rule. No model, kernel, profiler, reset, or benchmark was run, and no
clean-baseline claim is derived from them. All future campaign commands and GPU
probes must carry the explicit 0,1,2 allowlist; the first provider task must
record a new compliant preflight before producing evidence.

## First-task consequence

P0 is provider qualification substrate, not kernel optimization: pin the clean
SGLang launch environment and dependency/binary closure; compile the exact TP2
ExecutionPlan and provider target cell; validate checkpoint and hybrid-cache
capacity; run CPU/meta and controlled two-rank launch preflights; then execute
the frozen correctness baseline with explicit process-ancestry evidence.
Instruction-level work begins only after that gate passes.

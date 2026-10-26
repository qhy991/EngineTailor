# OBJECTIVE — Qwen3.8-27B BF16 on M4 16GB with T7, 256K feasibility

Issue: https://github.com/qhy991/EngineTailor/issues/114

## Owner request and role

The owner requested an EngineTailor experiment using BF16 weights, their M4
Mac mini with 16GB unified memory, Samsung T7 storage, and at least 256K context.
They delegated storage roles and implementation choices and subsequently
explicitly authorized mounting the T7. This is a new ORCHESTRATOR campaign.
Use Codex Goal mode for the persistent manager and bounded workers. No waiver.
The deterministic supervisor owns verification/integration. The campaign manager
becomes the single Issue/Project tracking writer after the startup handoff.

## Fixed target

- Model: `Qwen/Qwen3.8-27B`, upstream revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Original checkpoint: 18 safetensors shards, 55563006776 declared bytes; inspect
  headers and verify downloaded content before use. Language weights remain BF16.
- Hardware: Apple M4 Mac mini, 16GB shared unified memory, one Metal GPU.
- Storage: the owner's Samsung T7, selected by real device and volume evidence
  after detection. No internal-disk substitution may be described as T7 evidence.
- Workload: pure text, batch 1, concurrency 1, fresh request state, no MTP,
  greedy decoding with thinking disabled through the pinned native chat template.
- Context means total tokenized input plus generated output, including chat
  template tokens. Native maximum is 262144. The final boundary request has
  262016 input tokens and up to 128 generated tokens. A capacity-only diagnostic
  may suppress EOS to exercise the full allocation, but is not semantic evidence.
- Semantic requests honor EOS; require a completed meaningful answer and report
  actual generated length and finish reason. Do not call forced continuation a
  meaningful answer. Separate maximum-capacity and real-output verdicts.
- Keep BF16 KV and the model's FP32 recurrent-state semantics in the initial
  design. This is the manager's conservative choice, not an extra owner demand.
  No lossy weight/KV quantization, token eviction, sliding-window substitution,
  summarization or retrieval-only proxy may satisfy this experiment.

## Question and completion evidence

Determine whether this target can execute the complete real-input workload,
what memory/I/O/scheduling it requires, and its measured cold load, prefill,
TTFT, decode TPOT, full-request time, peak memory and storage traffic.
There is no invented interactive-speed SLA. A very slow completed run is distinct
from a timeout, and neither proves a speedup. No throughput number for incomplete
requests. Allocation or a configured context limit does not prove 256K support.

Review 1024, 2048, 4096, 8192, 16384 and 32768 tokenized inputs, then add
65536, 131072 and 262016. Keep unknown/unmeasured rows explicit. Use a staged
capacity screen and predeclare each task's evaluated subset. The endpoint stays
required; passing smaller cases cannot reduce the target. Source acceptance
and final qualification require every declared supported case on one exact tip.
A production workload distribution is not yet known; do not fabricate weights
for an aggregate. This stage reports per-case absolute feasibility and timings.

## Phase 0 and dispatch prerequisites

1. Confirm T7 device/volume, writable free space and mount path. Mount an existing
   identified volume if needed; never format, repartition, delete user data or
   alter global swap/wired-memory settings. Physical absence requires the owner
   to connect the device. Preserve that blocker rather than retrying blindly.
2. Pin dependencies in a dedicated environment without mutating other campaigns.
   Inventory current packages and reusable assets first. Download only the exact
   official snapshot into a new experiment-owned T7 directory after storage fit
   is established. Preserve at least 20GiB free on the internal disk and reserve
   T7 workspace for original weights, KV, hidden slabs and bounded evidence.
3. Record broad ecosystem discovery and reviewed canonical intake before any
   task dispatch. Compare Transformers/Accelerate disk offload, MLX-LM Qwen3.5
   reuse and BF16-preserving llama.cpp conversion. No claimed OOTB 256K support.
4. Prepare real document/code questions, source licenses/provenance, exact
   tokenizer/template, generation settings and meaningful long dependencies
   before candidate edits. Freeze this experiment's complete original answers
   once from a separately trusted unoptimized BF16 reference. Do not adopt
   another experiment's corpus or an optimized candidate as the original.
5. Existing MLX and llama.cpp gates qualify other fixed targets. A reviewed new
   target gate/oracle adaptation and corrupt-output control are prerequisites
   for numerical acceptance. Prepare this as infrastructure review; workers must
   not modify their own judges. No source optimization task until the compiled
   contract, admitted intake, original corpus and required gate are available.
6. Perform an explicitly bounded storage and short-context baseline screen,
   then compare token-chunk-major vs layer-major prefill scheduling. Derive each
   next step from measured memory/I/O and correct state progression. No invented
   recoverable share or speedup estimate for an untested implementation.

## Candidate design and invariants

T7 stores original BF16 weights and exact per-layer KV/state spill where needed.
Compare conventional token chunks traversing every layer with a layer-major pass
that loads one layer, processes input chunks in causal order, writes that layer's
KV, and advances to the next layer. Bound hidden slabs, MLP intermediates, logits,
weight staging and Metal temporaries. Prefetch/double buffering is a later measured
option, not a presumption. Decode remains sequential through all layers and must
preserve all historical tokens. Count copies, storage waits, state handoff and
synchronization inside the full request boundary.

No remote GPU, paid service, network model server or other host is silently used
as the target. If a large-memory reference becomes necessary, prepare the exact
scope and use only separately authorized resources. A local CPU/disk reference
may be slow; that does not permit inventing original outputs or weakening gates.

## Budget and resource isolation

The owner delegated experiment choices without a numeric budget. This first stage
uses a conservative bounded maximum, not a promise to establish feasibility:

| Knob | Fixed value |
|---|---:|
| max_parallel_workers | 1 |
| max_tasks | 8 |
| max_wall_hours | 24 |
| worker_timeout_hours | 4 |
| max_consecutive_stops | 3, then evidence-backed replan |
| final evidence/verification reserve | at least 4 hours of the original window |

Pass the same values to `campaign init`; Markdown does not configure the CLI.
All preparation, downloads, queue time, runs and verification after initialization
consume the same stage window. No automatic budget renewal. Do not initialize
and burn the clock solely to wait for a missing physical disk or unreviewed base
inventory. Start when those preparation blockers are resolved.

Every Metal model load, compile, canary, gate, benchmark and profiler must acquire
both existing host locks in the established order: `/tmp/enginetailor-metal.lock`
then `~/.cache/enginetailor/metal-measure.lock`. Do not break another owner's lock
or terminate another campaign. Set allocator to one logical device (`0`) and
one worker; the model process must also use those locks, not just the controller.
CPU-only source inspection is allowed concurrently. Pin workload-specific memory,
swap and disk-growth termination limits before each run; stop only owned children.

## Acceptance, floor and stopping

Phase 0 feasibility observations are archive-only. No new source becomes accepted
merely because it loads, completes a small case, or fits by changing precision.
A later performance task must prospectively calibrate a paired stability protocol,
include per-case guards, and obtain independent confirmation. No minimum positive
effect-size floor for ENABLE; >=5% is only the optional major-WIN label.
Numerical, semantic, corrupt-control and source/evidence-binding checks all remain.

Maintain backend-neutral common floor coverage: local/block/whole-step compilation,
host synchronization, state allocation, weight preparation, fusion, attention and
GEMM backends. Record pending and inapplicable items with actual reasons. BF16-fixed
weight quantization, batching and MTP are outside this target; absence of CUDA does
not close graph work. No fresh fixed instruction overrides an existing oracle.

At the wall/candidate cap, preserve exact results and unresolved directions as
stopped_incomplete. Timeout/OOM/unknown is not global impossibility or saturation.
Only exact-tip independent qualification permits source promotion; delivery also
requires publish-target and actual public-entry hardware qualification.

## Startup state

See `targets/qwen38-27b-m4-16gb-t7-bf16-256k/PREPARATION.md` and `START.md`.
The initial storage preflight found no external physical disk. The normal base
refresh refused three unclassified already-merged recipe paths. Do not bypass
that refusal or initialize from a stale projection to hide it.

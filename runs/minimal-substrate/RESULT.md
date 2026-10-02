---
verdict: MAINTENANCE_PASS
change_class: protected_infrastructure
model: "Reusable substrate / complete Llama fixture"
hardware: "Apple M4, CPU"
workload: "Synthetic BF16 prefill, decode, KV state and generation"
primary_metric: structural_contract_failures
before: "536 projected paths; unrelated target dependencies"
after: "274 projected paths; one complete Llama path"
---

# Minimal complete substrate maintenance

Owner requested this infrastructure migration. The source was implemented and
checked on `task/minimal-substrate`, outside the main checkout. This is not a
candidate performance WIN or a real-model qualification. No optimization
campaign, GPU lease, model download or upstream experiment was launched.

## Result

The actual generated projection retains one existing Llama forward with weight
preparation, request ownership, KV appends and generation; a permanent reference;
shared operator checks; task contracts, independent verification, lifecycle and
reusable recipes. Unrelated model families, provider overlays, platform/native
runtime, active experiments and archived results are excluded only from base.
All main models and historical evidence remain intact.

`omoe.substrate` runs a deterministic two-layer synthetic BF16 CPU workload,
checks teacher forcing, logits, split prefill, independent requests and generation
scheduling, convicts corrupted candidates, and records five warmed CPU samples.
The fixture agreed 16/16 with maximum logit error 0. Its label is deliberately
SUBSTRATE CHECK PASS. Frozen real-model gates remain the target authority.

Llama judges now import the exact same shared checkpoint functions directly,
removing the Qwen facade dependency. All function/class ASTs in those three
judge/measurement modules, the model, harness and checkpoint implementation are
unchanged. Tests assert reader function identity. No reference math, tolerance,
quality threshold or timing interval was changed.

Projection verifies its 274-path inventory, smoke and complete fixture before
committing base; `--check` verifies a committed source without moving refs.
Its schema-v2 receipt additionally binds only two presentation copies (guide
and dependency list). Old receipts remain readable. A forged guide is rejected.
The existing MLX reproduction launcher continues from a fixed trusted existing
target commit rather than assuming that its model exists in generic base.

## Verification

- Main consumer, lifecycle, checkpoint, substrate and Llama semantic tests:
  100 passed, 107 subtests passed.
- Actual projected checkout: 290 passed, 1 skipped, 30 subtests passed;
  smoke and complete fixture passed. `--check` left main and base unchanged.
- Strict v2 maintenance contract passed. Shell syntax and whitespace checks
  passed. Exact source delta and bounded logs are archived alongside this report.
- Full repository smoke passed before and after the change with the unchanged
  checker. The inspected macOS 27 SDK's linker stubs require selecting the
  installed MacOSX15.4 SDK for that process; this is recorded in the guide.

An independently installed environment exposed a missing NumPy dependency in
Safetensors' checkpoint writer: the initial checkpoint round-trip checks failed.
NumPy 2.4.3 is now explicitly pinned. The initial failure logs are retained;
no checker was weakened. The environment contains no MLX, FastAPI, FlashInfer,
Triton or Transformers. The complete example also passed without an SDK override;
full smoke requires the documented compatible SDK on this host.
After installing the corrected dependency list, the independently installed
environment passed smoke, the complete fixture and all projected tests:
290 passed, 1 skipped, 30 subtests passed. That check projected the exact
`ff960d9` source commit and left refs unchanged.

Real-model target gate: **NOT_RUN**. The existing model has not been requalified
for M4, CUDA or another target. Synthetic CPU phase timings are demonstration
evidence, not a paired speedup result. No performance recipe was fabricated.

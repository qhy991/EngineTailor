---
slug: llama31-b200-cuda-graph-land-r2
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
sla_target:
metric_level: L2
cell: 1
gate_stage1: 126/128 = 98.4% PASS
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: recovered the verified default-OFF Llama fixed-buffer adapter; fresh graph checks and the full configured gate pass
---

# RESULT — recover and land the verified Llama graph substrate

## Verdict

**ENABLE.** This recovery reconstructs the one previously proven,
default-OFF Llama.forward_static adapter and the two retained reproducibility
harnesses. It does not change the eager tip path, invent a second candidate, or
claim a fresh latency WIN. The durable direction is that Llama now satisfies
the fixed-buffer model interface already consumed by the unchanged
GraphDecoder, enabling later CUDA-graph decode work without changing the
reference oracle.

The fresh required checks pass: graph replay agrees **128/128 at TG@4k** and
**128/128 at TG@8k**; python -m omoe.gate_llama 128 prints **GATE PASS** at
**126/128 = 98.4%**; and the negative control rejects both deliberately broken
paths.

## Five-step decision record

### 1. Memory

I read PHILOSOPHY.md, EXPERIENCE.md, recipes/INDEX.md, the archived failed
packaging run in runs/llama31-b200-cuda-graph-decode/, and the retained
worktree harnesses before editing. The archive establishes that the prior
candidate was technically green but absent from any commit; this task therefore
reuses that exact candidate and does not spend its one-candidate budget on new
optimization work.

Consulted recipes:

- projection-weight-fusion (CONDITIONAL): holds for the archived small-M
  decode candidate, which retains fused QKV and gate/up weights while the
  unfused eager reference remains untouched.
- residual-add-norm-fusion (CONDITIONAL): deliberately skipped. CUDA graph
  makes its launch reduction sub-linear, and this recovery authorizes no second
  candidate.
- attention-decode-kernel-swap (ANTI): still holds. Dynamic length-aware
  kernels conflict with the fixed tensor-valued length contract and are outside
  this task.
- qk-norm-rope-fusion-under-graph (CONDITIONAL): not applicable because
  Llama-3.1 has no Q/K norm; its warning about sub-linear launch cuts after
  capture still applies.

No package was installed or upgraded, and no vendor or site-packages source
was modified. No new recipe is warranted: this run re-verifies an existing
model adapter and does not discover a new transferable mechanism.

### 2. Evidence

The pre-registered headroom source,
runs/llama31-b200-tg-headroom-r2/RESULT.md, measured the following exclusive
B=1 bf16 eager-decode bottleneck:

| context | launches/token | GPU busy | explicit launch-API residence |
|---|---:|---:|---:|
| TG@4k | 1,132 | 32.43% | 5.733 ms/token |
| TG@8k | 1,132 | 32.72% | 7.846 ms/token |

That profile names launch submission as the legal lever; no single kernel
justifies NCU or a custom kernel. The archived graph run then showed the exact
adapter could replay correctly at both target depths. This recovery treats
those measurements as the memory/evidence that pre-registers the sole
hypothesis, and obtains fresh correctness evidence rather than re-profiling or
chasing known host timing noise.

The mandatory pre-edit and post-reconstruction python -m omoe.smoke runs both
printed **SMOKE PASS**.

### 3. Hypothesis

If the archived Llama.forward_static(input_id, idx, k_buf, v_buf, key_pos)
method is reconstructed byte-for-byte, then the unchanged GraphDecoder can
capture and replay Llama decode with teacher-forced top-1 agreement at or above
98% at both 4k and 8k. The full model-specific gate must remain green because
the default eager oracle and candidate path are untouched.

Failure signals were any source drift from the archived method, a capture
error, graph agreement below 98%, a red omoe.gate_llama, either broken
negative-control path escaping conviction, or a committed-branch guard failure.

### 4. Try

Exactly one implementation candidate was recovered:

- omoe/model_llama.py gains only the archived default-OFF
  Llama.forward_static method.
- scratch/check_llama_graph.py and scratch/bench_llama_graph_ab.py are
  byte-identical copies of the retained worktree harnesses.
- Llama.forward, forward_batched, forward_fast, every gate/bench/profile
  and harness, and GraphDecoder remain unedited.

The runtime variant remains named Llama.forward_static and carries its
one-block VERDICT (KEPT, ENABLE, default-OFF) docstring with the e2e result
that originally qualified it. No second candidate, kernel, fusion,
quantization, attention backend, threshold, or benchmark-policy change was
attempted.

### 5. Judge

All commands ran in the pinned sglang environment with
ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct,
on leased physical GPU 0 (NVIDIA B200, UUID
sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6, sm_100).

Fresh graph-specific check:

| fixed-buffer workload | replay agreement | verdict |
|---|---:|---|
| TG@4k, buffer 4,232, 128 steps | 128/128 = 100.0% | PASS |
| TG@8k, buffer 8,328, 128 steps | 128/128 = 100.0% | PASS |

Raw artifact:
runs/profile/llama31-b200-cuda-graph-land-r2/graph-check.json.

Fresh configured gate:

- B=1 teacher-forced top-1: **126/128 = 98.4% PASS**.
- B=4 distinct requests: **64/64 = 100.0% PASS**.
- Prefix reuse: full/reused both [60704, 791].
- Paris probe: PASS.
- Eager timing: median **17.67 ms/token**, min 17.22, max 17.81.
- Final line: **GATE PASS — eligible for acceptance.**

Fresh negative control:

- broken B=1 path: **114/128 = 89.1%**, correctly rejected.
- broken B=4 path: **59/64 = 92.2%**, correctly rejected.
- Final line: **CONTROL PASS — the gate convicts a broken kernel.**

The prior paired timing remains directional-only and invalid under its noise
contract, so this recovery reports no performance numerator or WIN. Completion
also requires the task's exact guard to pass against the committed branch
before the marker is emitted.

## Exact verification commands

    python -m omoe.smoke
    python scratch/check_llama_graph.py --depths 4096,8192 --steps 128 --json-out runs/profile/llama31-b200-cuda-graph-land-r2/graph-check.json
    python -m omoe.gate_llama 128
    python -m omoe.gate_llama 128 --negative-control
    python -m omoe.smoke
    python orchestrate/guard.py task/llama31-b200-cuda-graph-land-r2 --worktree $HOME/ane-llama31-b200-cuda-graph-land-r2 --warnings-as-errors

TASK-DONE llama31-b200-cuda-graph-land-r2

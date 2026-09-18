---
slug: llama31-b200-cuda-graph-land-r3
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_level: L2
cell: 1
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: commit-backed recovery of the verified default-OFF Llama fixed-buffer CUDA-graph adapter
---

# RESULT — commit-backed Llama graph substrate recovery

## Verdict

**ENABLE.** This run reconstructs the one previously reviewed
`Llama.forward_static` implementation and commits it with both retained
reproducibility harnesses. The eager default path is unchanged, so this is not
a latency WIN. It is durable substrate because Llama now implements the
fixed-buffer interface consumed by the unchanged `GraphDecoder`, enabling
later CUDA-graph decode work behind a default-OFF path.

Fresh graph replay agrees **128/128 at TG@4k** and **128/128 at TG@8k**.
`python -m omoe.gate_llama 128` prints **GATE PASS** at **126/128 = 98.4%**,
and the negative control convicts both deliberately broken paths.

## Five-step decision record

### 1. Memory

Before editing, I read `PHILOSOPHY.md`, `EXPERIENCE.md`,
`recipes/INDEX.md`, the prior decode and land-r2 reports, and the exact archived
patch. I also followed the `omoe-profiling` skill to choose the correct evidence
altitude. This task is a packaging recovery around one already-measured
hypothesis, so it consumes no new optimization candidate and does not repeat
paired timing.

Consulted recipes:

- `projection-weight-fusion` (CONDITIONAL): holds for this archived small-M
  decode implementation, which retains fused QKV and gate/up candidate weights
  while the separate eager reference remains untouched.
- `residual-add-norm-fusion` (CONDITIONAL): skipped; post-graph launch reduction
  was previously sub-linear and this task authorizes no second candidate.
- `attention-decode-kernel-swap` (ANTI): still holds; dynamic length-aware
  kernels do not satisfy the fixed tensor-valued length contract used here.
- `qk-norm-rope-fusion-under-graph` (CONDITIONAL): not applicable because
  Llama-3.1 has no Q/K norm, while its post-graph launch warning still applies.

No package was installed or upgraded, and neither vendor code nor stock
`site-packages` was modified. No new recipe is warranted because this run
re-verifies an existing model adapter rather than discovering a new mechanism.

### 2. Evidence

The pre-registered evidence in
`runs/llama31-b200-tg-headroom-r2/RESULT.md` measured the B=1 bf16 eager-decode
launch bottleneck:

| context | launches/token | GPU busy | explicit launch-API residence |
|---|---:|---:|---:|
| TG@4k | 1,132 | 32.43% | 5.733 ms/token |
| TG@8k | 1,132 | 32.72% | 7.846 ms/token |

That profile identifies CUDA-graph submission collapse as the legal lever; no
single kernel justifies NCU or a custom kernel. The two archived attempts then
showed the exact adapter could replay correctly, but their source was collected
before a commit. This run uses those measurements as evidence and freshly
rechecks correctness rather than manufacturing a second hypothesis.

The required pre-edit and post-reconstruction `python -m omoe.smoke` runs both
printed **SMOKE PASS**.

### 3. Hypothesis

If the archived `Llama.forward_static(input_id, idx, k_buf, v_buf, key_pos)`
method is reconstructed byte-for-byte, then the unchanged `GraphDecoder` can
capture and replay Llama decode with at least 98% teacher-forced top-1 agreement
at both 4k and 8k, while the untouched model-specific gate remains green.

Failure signals were any drift from the archived method, graph capture failure,
agreement below 98%, a red `omoe.gate_llama`, a broken negative-control path
escaping conviction, or a commit-aware guard failure.

### 4. Try

Exactly one implementation candidate was recovered:

- `omoe/model_llama.py` gains only the archived default-OFF
  `Llama.forward_static` method.
- `scratch/check_llama_graph.py` and
  `scratch/bench_llama_graph_ab.py` are byte-identical to the retained
  land-r2 harnesses.
- `Llama.forward`, `forward_batched`, `forward_fast`, every gate, benchmark,
  profile, and oracle harness, plus `GraphDecoder`, remain unedited.

The named runtime variant carries its one-block `VERDICT (KEPT, ENABLE,
default-OFF)` docstring with the e2e result that qualified it. No second
candidate, fusion, backend, quantization, threshold, or timing policy was tried.

### 5. Judge

All commands used conda environment `sglang`, bf16, and
`ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct`
on NVIDIA B200 sm_100 (physical GPU 0, UUID
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`).

Fresh graph-specific result:

| fixed-buffer workload | replay agreement | verdict |
|---|---:|---|
| TG@4k, buffer 4,232, 128 steps | 128/128 = 100.0% | PASS |
| TG@8k, buffer 8,328, 128 steps | 128/128 = 100.0% | PASS |

Artifact:
`runs/profile/llama31-b200-cuda-graph-land-r3/graph-check.json`.

Fresh configured gate:

- B=1 teacher-forced top-1: **126/128 = 98.4% PASS**.
- B=4 distinct requests: **64/64 = 100.0% PASS**.
- Prefix reuse: full/reused both `[60704, 791]`.
- Paris probe: PASS.
- Eager diagnostic timing: median **16.46 ms/token**, min 14.21, max 26.99.
- Final line: **GATE PASS — eligible for acceptance.**

Fresh negative control:

- Broken B=1 path: **114/128 = 89.1%**, correctly rejected.
- Broken B=4 path: **59/64 = 92.2%**, correctly rejected.
- Final line: **CONTROL PASS — the gate convicts a broken kernel.**

The gate timing is only a diagnostic printed by the unchanged authority. Per
`TASK.md`, no paired wall timing was rerun and no latency numerator or WIN is
claimed. The prior graph replay values of 4.450/4.598 ms/token remain
directional history because eager host noise invalidated the paired claim.

**Decision: ENABLE.** The candidate is correct, capture-ready, default-OFF,
and strategically reusable. The performance WIN bar is intentionally unmet.

## Exact verification commands

```bash
python -m omoe.smoke
python scratch/check_llama_graph.py --depths 4096,8192 --steps 128 \
  --json-out runs/profile/llama31-b200-cuda-graph-land-r3/graph-check.json
python -m omoe.gate_llama 128
python -m omoe.gate_llama 128 --negative-control
python -m omoe.smoke
python orchestrate/guard.py task/llama31-b200-cuda-graph-land-r3 \
  --worktree $HOME/ane-llama31-b200-cuda-graph-land-r3 \
  --warnings-as-errors
```

TASK-DONE llama31-b200-cuda-graph-land-r3

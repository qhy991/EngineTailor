---
slug: llama31-b200-graph-default-land-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: tg4k_bf16_ms_per_token
metric_before: 24.44230865694408
metric_after: 4.743682671687566
metric_direction: lower
sla_target:
metric_level: L2
cell: 1
gate_module: omoe.gate_llama
gate_stage1: 126/128 = 98.4% PASS
precision: bf16
fp8_baseline_attr:
raw_sample_artifacts:
  - runs/profile/llama31-b200-graph-decode-winqual/paired-ab.json
  - runs/profile/llama31-b200-graph-decode-winqual/paired-ab-default-off.json
  - runs/profile/llama31-b200-graph-decode-winqual/graph-check.json
  - runs/profile/llama31-b200-graph-decode-winqual/pp-guardrail.json
  - runs/profile/llama31-b200-graph-default-land-r2/graph-check.json
cost: about 10 minutes, one proven implementation, one guard correction, two configured gate runs
recipes: prefill-bucket-graph-capture held; no new recipe drafted
summary: guard-clean recovery of the measured Llama graph default WIN
---

# RESULT — Guard-clean Llama graph default landing

## Verdict

**WIN; retain CUDA-graph B=1 decode default-ON.** This task recovered the
already-measured implementation from candidate commit `1b442fd` and restored
the protected class binding to `forward_prefill = forward_fast`. No new
performance hypothesis or timing sample was introduced.

The accepted L2 performance record remains:

| workload | eager wall | graph wall | reduction | speedup |
|---|---:|---:|---:|---:|
| TG@4k | 24.442 ms/token | 4.744 ms/token | 80.6% | 5.15x |
| TG@8k | 21.634 ms/token | 4.900 ms/token | 77.4% | 4.42x |

Both rows clear the task's `>=5%` or `>=1 ms/token` WIN bar. The paired raw
samples and exclusivity evidence are preserved under
`runs/profile/llama31-b200-graph-decode-winqual/`.

## Five-step decision record

### 1. Memory

Read `PHILOSOPHY.md`, `TASK.md`, `EXPERIENCE.md`, `recipes/INDEX.md`, and the
`omoe-profiling` skill before touching source.

- Recipe `prefill-bucket-graph-capture` **held at the path-mechanism level**:
  this decode target also has fixed reusable KV buffers, excludes capture
  warm-up from steady-state work, and collapses many host submissions into one
  graph replay. Its fixed-buffer/capture preconditions are satisfied.
- The ledger's exact `llama31-b200-graph-decode-winqual` entry remained the
  controlling memory. It records a measured WIN rejected only because the
  candidate changed one protected class-level alias.

No recipe precondition flipped and no untried candidate was authorized. No new
recipe is drafted because this recovery adds no new transferable mechanism.

### 2. Evidence

The accepted exclusive evidence in
`runs/llama31-b200-graph-decode-winqual/RESULT.md` attributes the eager gap to
the launch boundary: 1,132 launches/token and explicit launch-API residence of
5.733 ms/token at TG@4k and 7.846 ms/token at TG@8k. The archived paired A/B
then measured 24.442 -> 4.744 ms/token and 21.634 -> 4.900 ms/token, with graph
teacher forcing 128/128 at both depths.

That evidence routes the profiling decision tree to CUDA-graph reuse, not NCU
or a custom kernel. Per `TASK.md`, no timing rerun was performed.

### 3. Hypothesis

If the code from `1b442fd` is recovered exactly except that
`forward_prefill = forward_fast` remains AST-identical to `main`, then the
existing `forward_fast` wrapper will still route multi-token prefill to the
preserved eager body while graph decode retains its proven correctness and the
commit-aware guard will accept the branch.

Falsifiers were graph agreement below 98% at either depth, a red full gate, an
escaped negative control, smoke failure, any additional source drift from
`1b442fd`, or a commit-aware guard failure.

### 4. Try

Recovered exactly one implementation:

- `GraphDecoder` can adopt an existing request's K/V buffers and exposes
  `step_logits`; default construction and `step()` remain compatible.
- `Llama.forward_fast` lazily dispatches CUDA B=1 one-token decode to a
  per-cache graph; `ANE_LLAMA_DECODE=eager` retains the former eager path.
- `_forward_fast_graph` owns request-local graph state and synchronizes cache
  length.
- `forward_fast_batched` remains explicitly eager.
- `forward_prefill = forward_fast` is restored exactly to the protected
  `main` binding; the wrapper itself sends multi-token input to
  `forward_fast_eager`.
- The paired harness and archived raw reproducibility artifacts from
  `1b442fd` are retained.

Before reporting, `git diff 1b442fd -- omoe/model_llama.py` showed only the
required alias restoration, while `omoe/graph_decode.py`, the paired harness,
and archived raw artifacts matched the proven commit. The inherited named
graph/eager variants retain their one-block `VERDICT` docstrings; no second
variant was added.

### 5. Judge

Required corrected-state verification, in task order:

| check | result |
|---|---|
| `python -m omoe.smoke` | `SMOKE PASS` |
| graph check TG@4k | 128/128 = 100.0% PASS |
| graph check TG@8k | 128/128 = 100.0% PASS |
| `python -m omoe.gate_llama 128` | `GATE PASS`; 126/128 = 98.4% |
| B=4 / prefix / Paris | 64/64; identical reuse; PASS |
| `python -m omoe.gate_llama 128 --negative-control` | `CONTROL PASS` |
| broken B=1 / B=4 controls | rejected at 114/128 and 59/64 |
| final `python -m omoe.smoke` | `SMOKE PASS` |

The fresh graph artifact is
`runs/profile/llama31-b200-graph-default-land-r2/graph-check.json`. The full
gate reported 4.76 ms/token (median of five) on NVIDIA B200 sm_100; this is a
correctness-gate guardrail, not a replacement performance qualification.

**Decision: WIN, default-ON, no regressions.** The commit-aware guard is run
only after the complete source/report commit, as required by `TASK.md`.

## Environment

All checks used conda environment `sglang`, BF16, and:

```bash
ANE_MODEL_DIR=/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct
TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
```

TASK-DONE llama31-b200-graph-default-land-r2

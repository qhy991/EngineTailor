---
slug: llama31-b200-cuda-graph-decode
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: tg4k_bf16_ms_per_token_directional_noisy
metric_before: 22.677119266518275
metric_after: 4.449775249668164
metric_direction: lower
metric_valid: false
tg4k_before_ms_per_token: 22.677119266518275
tg4k_after_ms_per_token: 4.449775249668164
tg8k_before_ms_per_token: 20.797956000023987
tg8k_after_ms_per_token: 4.597697297867853
sla_target:
metric_level: L2
cell: 1
gate_module: omoe.gate_llama
gate_stage1: 126/128 = 98.4% PASS
precision: bf16
fp8_baseline_attr:
raw_sample_artifacts:
  - runs/profile/llama31-b200-cuda-graph-decode/paired-ab.json
  - runs/profile/llama31-b200-cuda-graph-decode/graph-check.json
  - runs/profile/llama31-b200-cuda-graph-decode/pp-guardrail.json
guardrails: graph top-1 100% at both depths; full gate and controls PASS; PP implementation unchanged
cost: about 33 minutes, one implementation candidate, two gate runs
recipes: none drafted
summary: default-OFF Llama forward_static makes the existing GraphDecoder usable and correct; replay is stable but eager host noise invalidates a WIN claim
---

# RESULT — Llama-3.1-8B B=1 static CUDA-graph decode

## Verdict

**ENABLE the default-OFF Llama graph substrate; do not claim a latency WIN from
this worker run.** Candidate 1 adds only `Llama.forward_static`, using the
existing `GraphDecoder` lifecycle unchanged. The required graph-specific check
is **128/128 (100%) at TG@4k and 128/128 (100%) at TG@8k**, and the configured
`omoe.gate_llama` prints **GATE PASS** at 126/128 = 98.4%. Both negative
controls are convicted.

The replay path is independently stable at both target depths and every paired
run points in the same large direction. In the final run, TG@4k was
22.677 -> 4.450 ms/token and TG@8k was 20.798 -> 4.598 ms/token. These are
**directional only**: eager and paired-delta spans exceeded the declared noise
budget, so `win_bar_met: false` and `metric_valid: false`. The durable direction
is that Llama now implements the model-side fixed-buffer interface needed by
the already-maintained graph engine; the shipped eager path remains unchanged.

## Five-step decision record

### 1. Memory

Read `PHILOSOPHY.md`, `EXPERIENCE.md`, `recipes/INDEX.md`, the four recipes
pre-registered by the task, `omoe-profiling`, and the graph/host-overhead parts
of `cuda-ptx-sass-optimization`.

- `projection-weight-fusion`: **holds**. Llama's candidate already uses fused
  QKV and gate/up weights. The unfused `forward` oracle remains untouched; the
  graph check verifies candidate numerics.
- `residual-add-norm-fusion`: **conditional, deliberately skipped**. The graph
  makes its launch reduction sub-linear and this task reserved no candidate for
  it.
- `attention-decode-kernel-swap`: **ANTI still holds, skipped**. Static capture
  needs tensor-valued length masking; dynamic fast-kernel interfaces are not
  this task's lever.
- `qk-norm-rope-fusion-under-graph`: **not applicable**. Llama has no q/k norm.
  Its general warning about sub-linear launch cuts after graph capture still
  applies.

No package was installed or upgraded. No vendor or `site-packages` source was
modified. No new recipe was drafted: the transferable graph mechanism already
lives in `GraphDecoder`; this task supplies a model adapter, not a new general
kernel lesson.

### 2. Evidence

The cited exclusive trace in
`runs/llama31-b200-tg-headroom-r2/RESULT.md` measured, at B=1 bf16:

| context | launches/token | GPU busy | explicit launch-API residence |
|---|---:|---:|---:|
| TG@4k | 1,132 | 32.43% | **5.733 ms/token** |
| TG@8k | 1,132 | 32.72% | **7.846 ms/token** |

This task attacks only that directly measured launch-API share; it does not
claim the larger wall-minus-busy gap. Top GPU-busy roles from that report were
GEMM/copy-index/pointwise at 4k (45.0/28.4/16.4%) and copy-index/GEMM/pointwise
at 8k (40.2/33.9/12.8%). No single kernel dominated wall, so this task did not
pivot to NCU or custom kernels.

The mandatory pre-edit `python -m omoe.smoke` passed. The untouched eager
baseline artifact is
`runs/profile/llama31-b200-cuda-graph-decode/eager-baseline.json`. Its TG first
repeats incurred lazy backend setup and the raw spans were invalid, so it is
retained as evidence but not used as an acceptance denominator.

Every accepted correctness/timing invocation was immediately preceded by
`nvidia-smi` GPU and compute-process queries. The corresponding `*-pre-gpu.csv`
and `*-pre-compute.csv` files show physical GPU 0,
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, empty immediately before each run.
The campaign's outer process held `/tmp/ane-b200-gpu-0.lock` for the session.

### 3. Hypothesis

If Llama implements the existing static contract—one tensor input id, one
tensor position, fixed K/V buffers, and fixed key positions—then
`GraphDecoder` can be reused without modification. Replacing 1,132 eager
launches/token with one replay should clear the 5% bar at both depths, while
teacher-forced graph argmax agreement stays at least 98%.

The expected failure signals were a graph capture/interface error, agreement
below 98%, or replay latency not separating from the eager path. None occurred.
The only red signal was the host-noise validity requirement on the paired wall
claim.

### 4. Try

Candidate 1 adds `Llama.forward_static(input_id, idx, k_buf, v_buf, key_pos)`:

- candidate fused norm/QKV/gate-up behavior is retained;
- Llama-3 scaled RoPE is applied directly, with no Qwen q/k normalization;
- K/V writes use tensor-indexed `index_copy_` into fixed buffers;
- fixed-shape GQA SDPA attends over the buffer behind `key_pos <= idx`;
- the eager `Llama.forward` oracle, `GraphDecoder`, gates, benches, harness, and
  every judge remain unchanged.

The runtime variant is preserved as the named `Llama.forward_static` option
with this one-block verdict in its docstring:

> VERDICT (KEPT, ENABLE, default-OFF): Graph replay agreed 128/128 at both 4k
> and 8k and the full gate passed 126/128 (98.4%). Replay was stable at
> 4.45/4.60 ms/token versus directional eager medians 22.68/20.80, but
> eager/paired spans exceeded the task noise budget, so this is durable
> substrate rather than a WIN.

Smoke passed after every source edit. The small live capture probe first passed
2/2; the required full graph check then passed:

| fixed-buffer workload | graph replay agreement | verdict |
|---|---:|---|
| TG@4k, buffer 4,232, 128 decode replays | 128/128 = 100% | PASS |
| TG@8k, buffer 8,328, 128 decode replays | 128/128 = 100% | PASS |

Artifact: `runs/profile/llama31-b200-cuda-graph-decode/graph-check.json` contains
the reference inputs, reference argmax, graph argmax, and mismatch indices for
both depths.

### Paired A/B timing

The paired harness loads the model once, uses identical seeded prompts and
precomputed token inputs, excludes prefill/warm-up/first capture, synchronizes
only at timing boundaries, alternates eager/graph order, and retains all raw
samples and paired deltas. The final raw samples were:

| context/path | seven samples (ms/token) | median | span / allowed | valid? |
|---|---|---:|---:|---|
| TG@4k eager | 23.629, 23.556, 22.677, 20.813, 21.421, 24.686, 20.793 | 22.677 | 3.893 / 0.300 | NO |
| TG@4k graph | 4.462, 4.446, 4.449, 4.450, 4.492, 4.507, 4.410 | 4.450 | 0.096 / 0.300 | YES |
| TG@4k paired delta | 19.167, 19.110, 18.228, 16.363, 16.929, 20.179, 16.383 | 18.228 | 3.816 / 0.300 | NO |
| TG@8k eager | 21.348, 20.307, 20.533, 24.219, 22.412, 20.730, 20.798 | 20.798 | 3.913 / 0.300 | NO |
| TG@8k graph | 4.604, 4.596, 4.599, 4.602, 4.598, 4.575, 4.580 | 4.598 | 0.030 / 0.300 | YES |
| TG@8k paired delta | 16.744, 15.711, 15.934, 19.617, 17.814, 16.155, 16.218 | 16.218 | 3.907 / 0.300 | NO |

All five timing attempts are retained. Attempt 1 exposed an in-region host
argmax conversion in the initial scratch harness; it was corrected to honor
the contract's precomputed inputs and boundary-only synchronization. Attempts
2–5 used the corrected contract. CPU affinity and cyclic-GC hygiene were tried
without changing the workload. In every corrected run graph spans were only
0.030–0.099 ms, while eager spans were 1.559–5.340 ms. At decision time the
host reported CPU pressure around 44–49%. This consistently localizes the noise
to eager Python launch submission, but the task says noisy claims are invalid,
so the apparent 3.7–5.1x direction is not accepted as a WIN.

Raw artifacts:

- `paired-ab-attempt1-noisy.json` — rejected harness iteration, retained;
- `paired-ab-attempt2-noisy.json` through `paired-ab-attempt4-noisy.json` —
  corrected contract, rejected for eager/paired span;
- `paired-ab.json` — final corrected, affinity/GC-hardened run, still invalid.

### 5. Judge

The configured gate results are:

- `python -m omoe.gate_llama 128`: **GATE PASS**;
  teacher-forced top-1 **126/128 = 98.4%**; B=4 **64/64 = 100%**; prefix reuse
  full/reused `[60704, 791]`; Paris probe PASS; eager timing median 23.22
  ms/token (22.99–23.50).
- `python -m omoe.gate_llama 128 --negative-control`: **CONTROL PASS**;
  broken B=1 rejected at **114/128 = 89.1%**, broken B=4 rejected at
  **59/64 = 92.2%**.

PP guardrails use code that this task did not change:

| guardrail | untouched before median | after median | raw-span validity |
|---|---:|---:|---|
| PP@4k | 62.209 ms | 62.465 ms | both invalid (1.469 / 2.382 ms spans) |
| PP@8k | 129.627 ms | 130.765 ms | both invalid (6.114 / 5.282 ms spans) |

Artifact: `pp-guardrail.json`; baseline samples are in `eager-baseline.json`.
Because `forward_fast`/prefill was not edited, there is no candidate PP-path
change to merge and no measured regression is attributed to this branch.

**Decision: ENABLE.** Correctness, capture, replay stability, default-OFF scope,
and durable reuse are proven. `WIN` is rejected solely because the required
eager/paired wall spans are invalid. Evidence that would promote this exact
variant to WIN is one same-session paired A/B on a low-pressure host where
eager, graph, and paired-delta spans all satisfy max(0.5%, 0.3 ms); no new
implementation candidate is needed.

## Exact commands

Environment for every command:

```bash
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sglang
export CUDA_VISIBLE_DEVICES=0
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
export PYTHONPATH=.
```

Commands:

```bash
python -m omoe.smoke

python -m omoe.bench_llama --pp 4096,8192 --tg 4096,8192 \
  --decode 64 --path fast --repeats 7 \
  --json-out runs/profile/llama31-b200-cuda-graph-decode/eager-baseline.json

python scratch/check_llama_graph.py --depths 4096,8192 --steps 128 \
  --json-out runs/profile/llama31-b200-cuda-graph-decode/graph-check.json

python scratch/bench_llama_graph_ab.py --depths 4096,8192 --decode 64 \
  --repeats 7 --warmup 2 \
  --json-out runs/profile/llama31-b200-cuda-graph-decode/paired-ab.json

python -m omoe.bench_llama --pp 4096,8192 --tg '' --repeats 7 \
  --json-out runs/profile/llama31-b200-cuda-graph-decode/pp-guardrail.json

python -m omoe.gate_llama 128
python -m omoe.gate_llama 128 --negative-control
python -m omoe.smoke
```

TASK-DONE llama31-b200-cuda-graph-decode

---
slug: llama31-b200-tg-headroom-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: tg_static_graph_capturable_ms_per_token
metric_direction: lower
sla_target: 1.0
metric_level: L1
cell: 8
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: exclusive nsys attributes 5.73-7.85 ms/token to eager launch APIs, so the separate L1 graph trigger fires
---

# RESULT — Attribute Llama B=1 decode headroom on one exclusive B200 (r2)

## Verdict

**STOP this L0 measurement task with no tip-path change; FIRE the separate L1
static Llama CUDA-graph task.**  The conservative directly measured capturable
share is **5.733 ms/token (24.6% of instrumented wall) at TG@4k** and **7.846
ms/token (26.4%) at TG@8k**.  This counts only the residence time of the 1,132
per-token kernel-launch APIs that a static graph replaces; it does not claim
the larger 15.739/19.992 ms/token wall-minus-GPU-busy upper bound.  Both shapes
clear the task's 5% or 1 ms trigger by a wide margin.

The task permitted no optimization candidate, and none was written.  The
default path remains shipped `Llama.forward_fast`; `default_on: false` and
`win_bar_met: false` refer to this measurement branch, not to the separately
fired L1 backlog trigger.

## Five-step decision record

### 1. Memory

Read `PHILOSOPHY.md`, `EXPERIENCE.md`, `recipes/INDEX.md`, the required
`omoe-profiling` and `nsys-omoe` skills, and the pinned vendor manifest at
`runs/llama31-8b-b200/vendor-env.md`.  Consulted recipes:

- `residual-add-norm-fusion`: its launch-gap precondition **holds on this eager
  path**; the recipe's post-graph warning also means later small fusions must be
  judged on GPU-busy share, not launch count.
- `projection-weight-fusion`: small-M decode precondition **holds**, and the
  shipped fast Llama path already uses fused QKV and gate/up projections.  No
  candidate was permitted here.
- `attention-decode-kernel-swap`: long-context criticality **partly flips**
  (copy/index plus attention grows strongly at 8k), but the recipe's dynamic
  length/capture incompatibility still holds.  It is not the first lever while
  the larger eager launch gap remains.
- `qk-norm-rope-fusion-under-graph`: Llama has no QK norm, so the kernel-specific
  precondition is **N/A**; its general warning that graph replay makes launch
  collapse sub-linear remains relevant after L1 lands.

No package was installed or upgraded.  Manifest: Python 3.12.13, conda
`sglang`, torch 2.11.0+cu130, CUDA 13.0, FlashInfer 0.6.12, NVIDIA B200.

### 2. Evidence

`python -m omoe.smoke` passed before measurement and after each scratch-only
edit.  All accepted attribution artifacts use physical GPU 0,
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`, selected by
`CUDA_VISIBLE_DEVICES=0`.  Every timed capture has the two required endpoint
queries.  The continuously monitored captures additionally show exactly one
GPU-0 process, the capture's own Python PID:

| capture | pre/post proof | continuous proof | GPU-0 processes seen |
|---|---|---|---|
| exact bench attempt 1 | `bench-{pre,post}-{compute,gpu}.csv` | endpoint contract | GPU 0 empty at both endpoints |
| exact bench attempt 2 | `bench-repeat-{pre,post}-{compute,gpu}.csv` | endpoint contract | GPU 0 empty at both endpoints |
| full-warm wall attempt 1 | `wall-warmed-{pre2,post2}-{compute,gpu}.csv` | endpoint contract | GPU 0 empty at both endpoints |
| full-warm wall attempt 2 | `wall-monitored-{pre,post}-{compute,gpu}.csv` | `wall-monitored-pmon.txt`, `wall-monitored-dmon.txt` | PID 2842291 only |
| TG@4k nsys | `tg4k-{pre,post}-{compute,gpu}.csv` | `tg4k-pmon.txt`, `tg4k-dmon.txt` | PID 2885403 only |
| TG@8k nsys | `tg8k-{pre,post}-{compute,gpu}.csv` | `tg8k-pmon.txt`, `tg8k-dmon.txt` | PID 2907272 only |
| Llama gate | `gate-{pre,post}-{compute,gpu}.csv` | `gate-pmon.txt`, `gate-dmon.txt` | PID 3023286 only |

The compute-process CSVs sometimes list jobs on physical GPUs 1-3; every GPU
CSV shows physical GPU 0 at 0 MiB immediately before and after, and the pmon
logs show no second PID on GPU 0 during the accepted captures.  This is the
exclusive evidence missing from r1.

The exact required wall command was run twice.  Both failures are retained,
not filtered.  In each TG row the first repeat includes lazy SDPA/cuDNN setup
for dynamic lengths that the stock four-step warmup does not cover; the full
64-length scratch warmup removes that 300+ ms/token first-repeat pathology.

| artifact / metric | median | every raw repeat | span / allowed | valid? |
|---|---:|---|---:|---|
| `bench-raw.json` PP@4k ms | 62.836 | 61.789, 62.836, 62.672, 62.700, 63.114, 62.972, 63.708 | 1.919 / 0.314 | NO |
| `bench-raw.json` PP@8k ms | 130.228 | 128.003, 129.198, 128.735, 131.259, 130.749, 130.228, 131.377 | 3.374 / 0.651 | NO |
| `bench-raw.json` TG@4k ms/token | 23.778 | 355.725, 23.384, 23.895, 23.838, 23.778, 22.419, 23.347 | 333.306 / 0.300 | NO |
| `bench-raw.json` TG@8k ms/token | 24.032 | 358.700, 23.354, 24.032, 24.355, 24.748, 23.091, 23.260 | 335.608 / 0.300 | NO |
| `bench-raw-repeat.json` PP@4k ms | 62.647 | 61.775, 63.101, 63.337, 61.617, 61.530, 62.647, 63.295 | 1.807 / 0.313 | NO |
| `bench-raw-repeat.json` PP@8k ms | 129.927 | 127.765, 128.443, 132.622, 130.775, 130.920, 129.927, 128.931 | 4.857 / 0.650 | NO |
| `bench-raw-repeat.json` TG@4k ms/token | 16.959 | 310.053, 17.412, 17.988, 16.374, 15.287, 15.566, 16.959 | 294.766 / 0.300 | NO |
| `bench-raw-repeat.json` TG@8k ms/token | 20.443 | 311.355, 20.617, 20.282, 20.443, 19.952, 20.546, 20.229 | 291.403 / 0.300 | NO |

Full-warm wall captures also retain every sample and still fail the deliberately
strict 0.3 ms span contract; no value was dropped or averaged away:

| artifact / context | median ms/token | every raw repeat | span / allowed | valid? |
|---|---:|---|---:|---|
| `wall-warmed.json` TG@4k | 20.950 | 20.938, 19.870, 23.191, 21.394, 20.950, 20.121, 21.138 | 3.321 / 0.300 | NO |
| `wall-warmed.json` TG@8k | 20.401 | 21.094, 20.401, 19.858, 19.556, 23.628, 21.353, 19.515 | 4.113 / 0.300 | NO |
| `wall-warmed-monitored.json` TG@4k | 15.911 | 18.689, 17.514, 15.862, 15.911, 15.221, 15.122, 16.569 | 3.567 / 0.300 | NO |
| `wall-warmed-monitored.json` TG@8k | 18.409 | 18.891, 19.312, 18.348, 18.612, 18.409, 17.830, 17.412 | 1.899 / 0.300 | NO |

Continuous monitoring proves the residual variation is not a foreign GPU-0
process.  `wall-monitored-dmon.txt` records a fixed 1965 MHz active SM clock
but power-limit activity during active periods.  Consequently no stable wall
median is accepted; the trigger below uses same-window nsys attribution and
the explicit launch-API lower bound instead.

### 3. Hypothesis

The falsifiable hypothesis was: **if the eager `Llama.forward_fast` decode
timeline has at least 1 ms/token of explicit kernel-submission API residence,
on a single stream with GPU idle gaps, then a fixed-bucket static CUDA graph
can remove enough host/launch overhead to fire L1 even after reserving all
observed synchronization time for token feedback.**

The proposed graph boundary is the fixed-shape Llama decode body plus argmax
for a 4k or 8k KV bucket.  Input staging, graph replay, and reading the chosen
token back to the host remain outside; the report conservatively reserves all
current synchronization and memcpy API residence rather than counting either as a
win.

### 4. Try — focused Systems capture

Each report contains 16 post-warmup steady decode steps in one bounded
`cudaProfilerStart/Stop` + `steady_decode` NVTX range.  Model load, JIT, and
prefill are outside the capture.  Nsight Systems version is 2025.6.3.

| context | trace wall ms/token | GPU kernel-busy ms/token | wall-minus-busy upper ms/token | busy | internal GPU idle ms/token | launches/token | streams |
|---|---:|---:|---:|---:|---:|---:|---:|
| TG@4k | 23.292 | 7.553 | 15.739 | 32.43% | 15.590 | 1,132 | 1 |
| TG@8k | 29.716 | 9.723 | 19.992 | 32.72% | 19.799 | 1,132 | 1 |

CUDA API attribution inside the same NVTX range:

| context | kernel-launch APIs | launch API ms/token | memcpy APIs | memcpy ms/token | sync APIs | sync ms/token | graph calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| TG@4k | 18,112 (1,132/token) | **5.733** | 1,056 (66/token) | 0.692 | 33 (2.06/token) | 0.157 | 0 |
| TG@8k | 18,112 (1,132/token) | **7.846** | 1,056 (66/token) | 1.090 | 33 (2.06/token) | 0.137 | 0 |

The launch total is the disjoint sum of `cudaLaunchKernel` (12,448 calls),
`cuLaunchKernelEx` (3,088), and `cudaLaunchKernelExC` (2,576); their 18,112
calls exactly match the 18,112 GPU kernels.  The 32 stream synchronizations are
exactly two per decoded token; the 33rd synchronization is the amortized final
device sync.  There is no `cudaGraphLaunch` on the shipped path.

Top five GPU kernel classes by summed time:

| rank | TG@4k class | ms/token | busy share | TG@8k class | ms/token | busy share |
|---:|---|---:|---:|---|---:|---:|
| 1 | GEMM | 3.400 | 45.02% | copy/index | 3.910 | 40.21% |
| 2 | copy/index | 2.147 | 28.42% | GEMM | 3.298 | 33.92% |
| 3 | pointwise | 1.236 | 16.37% | pointwise | 1.242 | 12.77% |
| 4 | attention | 0.406 | 5.38% | attention | 0.910 | 9.36% |
| 5 | RMSNorm | 0.175 | 2.31% | RMSNorm | 0.177 | 1.82% |

At 8k the top individual GPU symbol is the BF16 `direct_copy` kernel used by
the GQA expansion: 58.641 ms over 16 steps, or 3.665 ms/token.  It is a later
floor-compliant lever (native GQA/paged attention to avoid replicated K/V), but
it does not displace the larger first-order graph opportunity.  No one kernel
dominates wall, so this task correctly did **not** escalate to NCU.

### 5. Judge

The conservative graph-capturable lower bound is the explicit launch API time:

- TG@4k: **5.733 / 23.292 = 24.6%** of trace wall.
- TG@8k: **7.846 / 29.716 = 26.4%** of trace wall.

This excludes all 0.692/1.090 ms/token memcpy API residence, reserves all
0.157/0.137 ms/token synchronization API residence as unavoidable token
feedback, and ignores a further 9.849/12.009 ms/token of wall-minus-busy after
subtracting both launch and synchronization API residence.  The L1 trigger
therefore **FIRES** at both contexts.

`python -m omoe.gate_llama 128` on the unchanged tip:

- **GATE PASS**.
- teacher-forced top-1: **126/128 = 98.4%** (bar 98%);
- B=4 distinct requests: **64/64 = 100%**;
- prefix reuse: full `[60704, 791]`, reused `[60704, 791]`;
- Paris probe: PASS;
- eager decode: **22.93 ms/token**, median of 5 (min 22.24, max 23.07).

## Reproduction commands

Environment for every command:

```bash
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sglang
export CUDA_VISIBLE_DEVICES=0
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
export PYTHONPATH=.
```

Required wall command (second capture changes only `--json-out` to
`bench-raw-repeat.json`):

```bash
python -m omoe.bench_llama --pp 4096,8192 --tg 4096,8192 \
  --decode 64 --path fast --repeats 7 --require-noise \
  --json-out runs/profile/llama31-b200-tg-headroom-r2/bench-raw.json
```

Focused captures:

```bash
nsys profile -o runs/profile/llama31-b200-tg-headroom-r2/tg4k \
  --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  python runs/profile/llama31-b200-tg-headroom-r2/trace_llama_decode.py \
    --mode trace --depth 4096 --trace-steps 16 --warm-steps 64 \
    --json-out runs/profile/llama31-b200-tg-headroom-r2/tg4k-trace-meta.json

nsys profile -o runs/profile/llama31-b200-tg-headroom-r2/tg8k \
  --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  python runs/profile/llama31-b200-tg-headroom-r2/trace_llama_decode.py \
    --mode trace --depth 8192 --trace-steps 16 --warm-steps 64 \
    --json-out runs/profile/llama31-b200-tg-headroom-r2/tg8k-trace-meta.json
```

For each `shape` in `tg4k tg8k`:

```bash
nsys export --type=sqlite --force-overwrite=true \
  --output=runs/profile/llama31-b200-tg-headroom-r2/${shape}.sqlite \
  runs/profile/llama31-b200-tg-headroom-r2/${shape}.nsys-rep
nsys export --type=json --force-overwrite=true \
  --output=runs/profile/llama31-b200-tg-headroom-r2/${shape}-export.json \
  runs/profile/llama31-b200-tg-headroom-r2/${shape}.nsys-rep
nsys stats \
  --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum,osrt_sum \
  --format csv --output runs/profile/llama31-b200-tg-headroom-r2/${shape} \
  --force-overwrite true --filter-nvtx steady_decode \
  runs/profile/llama31-b200-tg-headroom-r2/${shape}.sqlite
python runs/profile/llama31-b200-tg-headroom-r2/analyze_trace.py \
  --sqlite runs/profile/llama31-b200-tg-headroom-r2/${shape}.sqlite \
  --trace-meta runs/profile/llama31-b200-tg-headroom-r2/${shape}-trace-meta.json \
  --out runs/profile/llama31-b200-tg-headroom-r2/${shape}-analysis.json
```

## Artifacts and scope

All artifacts are under `runs/profile/llama31-b200-tg-headroom-r2/`:

- raw wall JSON and every exclusivity CSV;
- continuous pmon/dmon logs;
- `tg4k.nsys-rep`, `tg8k.nsys-rep`;
- full exported SQLite and JSON for both traces;
- NVTX-filtered CSV summaries and reduced `*-analysis.json`;
- scratch `trace_llama_decode.py` and `analyze_trace.py`.

No oracle, gate, model, harness, `bench_llama.py`, dependency, or default path
was changed.  No variant was attempted, so no variant/VERDICT docstring or new
recipe is applicable.  Wall time was approximately 26 minutes from
`.task-started`, inside the 90-minute budget; candidate count is zero.

TASK-DONE llama31-b200-tg-headroom-r2

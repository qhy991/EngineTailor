---
slug: llama31-b200-graph-decode-winqual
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
tg4k_before_ms_per_token: 24.44230865694408
tg4k_after_ms_per_token: 4.743682671687566
tg8k_before_ms_per_token: 21.634189140968374
tg8k_after_ms_per_token: 4.899581952486187
metric_level: L2
cell: 8
gate_module: omoe.gate_llama
gate_stage1: 126/128 = 98.4% PASS
precision: bf16
fp8_baseline_attr:
raw_sample_artifacts:
  - runs/profile/llama31-b200-graph-decode-winqual/paired-ab.json
  - runs/profile/llama31-b200-graph-decode-winqual/graph-check.json
  - runs/profile/llama31-b200-graph-decode-winqual/pp-guardrail.json
guardrails: graph 128/128 at both depths; PP implementation unchanged; full gate and controls PASS
cost: about 25 minutes, one runtime candidate, two configured gate runs
recipes: none drafted
summary: exclusive CUDA-event and wall A/B qualifies Llama graph decode at both depths and ships it default-ON with an eager kill switch
---

# RESULT — WIN-qualify Llama-3.1-8B B=1 CUDA-graph decode

## Verdict

**WIN; ship graph decode default-ON.** On the task's exclusive NVIDIA B200,
the same-session interleaved A/B measured:

| workload | eager wall | graph wall | paired delta | reduction | speedup |
|---|---:|---:|---:|---:|---:|
| TG@4k | 24.442 ms/tok | 4.744 ms/tok | 19.520 ms/tok | 80.6% | 5.15x |
| TG@8k | 21.634 ms/tok | 4.900 ms/tok | 16.770 ms/tok | 77.4% | 4.42x |

Both rows clear the pre-registered `>=5%` and `>=1 ms/token` bars by a wide
margin. CUDA-event timing independently shows the same result, graph replay is
128/128 correct at both fixed-buffer depths, and the configured default-path
gate passes at 126/128 = 98.4%. `Llama.forward_fast` now selects graph decode
for CUDA B=1 one-token steps by default. `ANE_LLAMA_DECODE=eager` restores the
preserved former implementation exactly.

## Five-step decision record

### 1. Memory

I read `PHILOSOPHY.md`, `EXPERIENCE.md`, `recipes/INDEX.md`, the merged
`Llama.forward_static` and `GraphDecoder`, the `omoe-profiling` and
`cuda-ptx-sass-optimization` skills, and the pinned manifest at
`runs/llama31-8b-b200/vendor-env.md`. Llama's source confirms that Q and K go
directly into RoPE: **Llama-3.1 has no Q/K norm**, and none was added.

Consulted recipes and target preconditions:

- `projection-weight-fusion` — **holds and is already present**: the candidate
  uses fused QKV and gate/up projections while the frozen oracle issues
  separate row-view GEMMs. Teacher-forced validation covers its BF16 risk.
- `residual-add-norm-fusion` — **conditional, skipped**: its launch reduction is
  sub-linear after graph capture and is outside this qualification cycle.
- `attention-decode-kernel-swap` — **ANTI still holds, skipped**: dynamic
  length interfaces remain incompatible with this fixed static capture.
- `qk-norm-rope-fusion-under-graph` — **not applicable** because Llama has no
  Q/K norm; its warning about post-graph launch cuts remains relevant.

The manifest pins Python 3.12.13, conda `sglang`, torch 2.11.0+cu130,
CUDA 13.0, FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0, and sgl-kernel
0.4.4. No package was installed or upgraded, no stock `site-packages` was
changed, and no vendor deepening was needed. This follows
`docs/library-source-fusion.md`; the cited manifest was produced by
`scripts/probe_vendor_env.py`.

### 2. Evidence

The exclusive L0 trace in `runs/llama31-b200-tg-headroom-r2/RESULT.md`
measured the actual target bottleneck before this cycle:

| context | eager launches/token | GPU busy | explicit launch-API residence |
|---|---:|---:|---:|
| TG@4k | 1,132 | 32.43% | 5.733 ms/token |
| TG@8k | 1,132 | 32.72% | 7.846 ms/token |

Its top GPU-busy roles were GEMM/copy-index/pointwise at 4k
(45.0/28.4/16.4%) and copy-index/GEMM/pointwise at 8k
(40.2/33.9/12.8%). No individual kernel dominated wall, so the profiling
decision tree stops at the host/launch boundary; NCU and custom kernels were
not justified.

`python -m omoe.smoke` passed before the first edit and after every edit. The
pinned physical device was GPU 0,
`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6` (NVIDIA B200 sm_100).

### 3. Hypothesis

If the already-correct fixed-buffer Llama step is replayed as one CUDA graph,
then replacing roughly 1,132 eager host launch submissions with one
`cudaGraphLaunch` per token will recover at least the directly attributed
5.733/7.846 ms/token at 4k/8k. The graph must retain at least 98% teacher-forced
top-1 agreement and leave prefill unchanged.

Falsifiers were a capture error, less than 5% or 1 ms/token at both depths,
graph agreement below 98%, a red configured gate, a negative control escaping
conviction, or a PP regression outside the unchanged path's noise.

### 4. Try

One runtime candidate was qualified and made default:

- `GraphDecoder` can adopt an existing request's fixed KV buffers and expose a
  logits-returning replay step.
- `Llama.forward_fast` keeps multi-token prefill eager, but lazily captures a
  per-request graph on the first B=1 decode token and replays thereafter.
- The former public implementation is retained verbatim as the named
  `forward_fast_eager` variant and selected by `ANE_LLAMA_DECODE=eager`.
- The B=4 fallback explicitly remains eager; this task does not claim batching.
- The frozen `Llama.forward`, `forward_batched`, `__init__`, helpers, gates,
  benches, profiles, harness, loader, and oracle semantics are untouched.

An AST/executable-body comparison confirms the former `forward_fast` body is
identical to the new `forward_fast_eager` body. Both named runtime variants and
`forward_static` contain their required one-block `VERDICT` docstrings.

The task-local paired harness now loads once; uses identical seeded prompts and
teacher-forced inputs; warms model/JIT/prefill, graph capture, and first replays
before timing; alternates eager/graph order; uses both CUDA events and wall
clock; profiles launch submissions and summed kernel busy time; and records an
`nvidia-smi` snapshot before and after every accepted pair. Foreign samples are
retained as invalid and recaptured rather than averaged.

### 5. Judge

#### Same-session paired A/B

| metric | TG@4k eager -> graph | TG@8k eager -> graph |
|---|---:|---:|
| wall median | 24.442 -> 4.744 ms/tok | 21.634 -> 4.900 ms/tok |
| CUDA-event median | 24.441 -> 4.742 ms/tok | 21.632 -> 4.898 ms/tok |
| paired CUDA-event delta | 19.521 ms/tok | 16.769 ms/tok |
| wall minus CUDA-event | 0.0019 -> 0.0017 ms/tok | 0.0024 -> 0.0014 ms/tok |
| summed kernel busy (profiled) | 7.899 -> 4.857 ms/tok | 10.146 -> 5.273 ms/tok |
| wall minus kernel busy | 16.543 -> ~0 ms/tok | 11.488 -> ~0 ms/tok |
| host submissions | 1,131 launch APIs -> 1 graph launch/token | 1,131 -> 1 |

The small negative raw graph wall-minus-busy estimates (-0.113/-0.373 ms) are
profiler perturbation across separate instrumented and uninstrumented windows;
they are reported as approximately zero, not as impossible negative idle time.
CUDA events are measured inside every unprofiled accepted window and track wall
within 0.003 ms/token. The wall reduction is larger than the L0-attributed
launch residence at both depths, so the graph removes that floor and additional
launch-induced GPU timeline idle. The one-launch result is observed directly
as `cudaGraphLaunch` by same-session torch.profiler, not inferred from source.

All seven accepted pairs per depth passed both endpoint exclusivity checks.
The final artifact also retains 14 invalid 4k attempts and two invalid 8k
attempts caused by short foreign jobs; none contributes to a median. Every
accepted pair individually clears the task bar. All raw wall, CUDA-event,
paired-delta, order, PID, process, and memory samples are in `paired-ab.json`.

#### Correctness authority and graph-specific coverage

- `python -m omoe.gate_llama 128` on the **default graph path**:
  **GATE PASS**; B=1 **126/128 = 98.4%**, B=4 eager fallback **64/64**,
  prefix full/reused `[60704, 791]`, Paris PASS, median decode **4.90 ms/token**.
- `python -m omoe.gate_llama 128 --negative-control`: **CONTROL PASS**;
  broken B=1 rejected at **114/128 = 89.1%**, broken B=4 rejected at
  **59/64 = 92.2%**.
- Graph-specific reference-teacher forcing: **128/128 at TG@4k** and
  **128/128 at TG@8k**, with no mismatch steps.

The unchanged gate still labels its timing line “eager decode”; after this
default switch that line exercises `forward_fast`, which dispatches B=1 decode
to graph unless `ANE_LLAMA_DECODE=eager` is set. The judge itself was not edited.

#### PP guardrail

The default wrapper dispatches only `input_ids.numel() == 1` with a non-empty
cache. Multi-token PP calls the preserved `forward_fast_eager` body exactly;
`forward_prefill` also points directly to that named eager body. Measured
default-path medians are **62.698 ms at PP@4k** and **129.579 ms at PP@8k**.
The pre-default archived medians were 62.209 and 129.627 ms; changes of
+0.489/-0.048 ms are within the observed 3.071/2.986 ms spans. The 4k and 8k
prefill implementation is executable-body identical, so no PP regression is
attributed to this decode-only switch.

**Decision: WIN, default-ON.** No second candidate is needed. No new recipe was
drafted: this run qualifies the already-recorded CUDA-graph launch-collapse
mechanism rather than discovering a new transferable lesson.

## Exact commands

All commands used conda environment `sglang` with:

```bash
export CUDA_VISIBLE_DEVICES=0
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
export PYTHONPATH=.
```

```bash
python -m omoe.smoke
python scratch/bench_llama_graph_ab.py --depths 4096,8192 --decode 64 \
  --repeats 7 --warmup 2 --exclusivity-retries 30 \
  --json-out runs/profile/llama31-b200-graph-decode-winqual/paired-ab.json
python scratch/check_llama_graph.py --depths 4096,8192 --steps 128 \
  --json-out runs/profile/llama31-b200-graph-decode-winqual/graph-check.json
python -m omoe.bench_llama --pp 4096,8192 --tg '' --repeats 7 --path fast \
  --json-out runs/profile/llama31-b200-graph-decode-winqual/pp-guardrail.json
python -m omoe.gate_llama 128
python -m omoe.gate_llama 128 --negative-control
python -m omoe.smoke
```

The generic `scripts/bench_progress.sh --omoe-only` path remains hardwired to
the Qwen3-4B `omoe.gate`/`bench_matrix` stack, so running it would record the
wrong model and judge. The orchestrator should add this Llama-specific L2 row
from the artifacts above rather than manufacture a Qwen row for this slug.

TASK-DONE llama31-b200-graph-decode-winqual

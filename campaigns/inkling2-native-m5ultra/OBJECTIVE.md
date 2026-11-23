# Inkling-2-Mini on the Apple M5 Ultra — EngineTailor native engine, operator optimization

Owner-authorized 2026-11-23. This campaign succeeds `inkling2-mini-m5ultra-bringup` (oMLX lane,
closed `complete_with_skips`). Its history, ledger and evidence stay there as reference.

## Target

| Field | Value |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini` revision `b85c3cfa615fc413cc9af3379f491b963f3b586a`, arm `original` (`~/ApxInf-Model/Inkling-2-Mini`) |
| Hardware | 1× Apple M5 Ultra (Mac17,15), 80 GPU cores, 96 GB unified memory, macOS 27.0, Metal 4 |
| Engine | **EngineTailor's in-tree engine** (`enginetailor/models/inkling2/`): `native.py` with the vendored oMLX 0.8.2 Inkling-2 text engine under `vendor/` (Apache-2.0, `vendor/VENDOR.md`). **No oMLX at runtime**: no `omlx-server`, no `omlx` import. |
| Interpreter | the bundled `mlx` interpreter (`native.python_env()`): MLX 0.32.4, mlx-lm 0.32.3.dev8 |
| Workload | formal long-context commentary prompts (Wealth of Nations), chat-templated to exactly 1024 / 10240 / 102400 tokens, outputs 1024 and 8192, batch 1, greedy, EOS ignored, thinking budget 0, fresh cache per request (`testdata/inkling2-e2e-prompts.json`) |

## Goal

**Beat oMLX's end-to-end latency on this workload with our own engine, through operator (kernel) work.**

Two stages, in order:

1. **Stage 1, MTP off (this campaign's main line).**
   - Primary metric: `suite_request_latency_s`, the sum over the six cells of the median TTFT plus
     generation time.
   - Comparison: the clean **oMLX MTP-off** baseline, measured 2026-11-23 on one server with stock
     settings except `mtp_enabled=false`: `suite_request_latency_s` **703.78 s**
     (`~/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json`).
   - Starting point: the native engine passed validation
     (`runs/inkling2-native-m5ultra/validation/VALIDATION.md`). It is **+9.6%** behind oMLX on the
     quick tier.
     - Faster prefill up to 10k tokens.
     - **17% slower prefill at 100k**.
     - About 5% slower decode.
   - Measured: oMLX's decode cost per token is nearly the same with and without MTP on this machine
     (a verify cycle costs about twice a standard step, and it emits about 1.6 tokens). So this
     comparison prices operator work fairly.
2. **Stage 2, MTP on (only after stage 1 has a verified win).**
   - Port the DSpark draft (`tasks/inkling2-native-engine.md`, Stage B).
   - Compare against the clean oMLX MTP-on baseline (`suite_request_latency_s` 718.53 s).

## Acceptance (the trusted judge; workers never measure themselves into a result)

Every candidate is a committed change. It is measured only by `orchestrate/inkling2_native_judge.py`,
submitted through the queue from inside the worker's fence:
`orchestrate/inkling2_judge_service.py --engine native request ...`.
The ledger records every trial, failures included.

- `fast`: quick tier (3 cells × 1024 out) × 2. Screening only, never admission.
- `full`: all six cells × 3. Then, each in its own process:
  - teacher-forced gate and its negative control: **recorded only, never a veto** (owner decision
    2026-11-23).
    - They are a numerical-fidelity alarm. A candidate that falls well below the 98.4% validation
      score (for example toward 80%) needs a human look at the operator it changed.
    - The native engine scored 98.438% (6 rank-1 near-ties).
  - `native_semantic` (gates admission);
  - 0 garbled.
- `ADMITTED` requires all of:
  - semantic PASS;
  - 0 garbled;
  - no cell's TTFT regresses more than 2%;
  - the suite improves more than 3% against the stage's baseline.

These thresholds come from the A/A and baseline analysis in `docs/CALIBRATION.md`.

**For operator work** a single kernel often lands under the 3% suite bar. The manager therefore keeps
two kinds of evidence apart:
- (a) **attribution and op/layer evidence**: per-region primitive counts, named-kernel GPU time,
  per-visit timing. It is screening and planning evidence, recorded in the run archive.
- (b) **an admitted judge trial**: the only end-to-end claim.

Several operator changes can be combined into one candidate and admitted together. An op-level win
with no end-to-end gain is recorded as a loser, with its evidence.

**Never edit:**
- the gate;
- `reference_scorer.py`, the oracle and the reference pins;
- the prompt files;
- the evaluators (`e2e.py`, `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`);
- the stored baselines;
- any threshold.

The judge refuses a candidate that changes any of them.

## Method: attribution first, then operators

Measured facts carried over (`campaigns/inkling2-mini-m5ultra-bringup/`, `runs/inkling2-mini-m5ultra-bringup/phase0/`):

- **Decode is not GPU-throughput-bound.**
  - The Metal System Trace showed the GPU executing work about 15% of decode wall time, with about
    174 encoders per MTP cycle.
  - The commit-policy probe implies at least 7 ms of GPU time per 1k-context forward.
  - These two disagree. The real split must be priced before any kernel is written
    (`OWNER-NOTE-20261123T1725-operator-attribution.md`).
- **The engine compiles only each layer's `_pre`/`_post`** (`vendor/model_impl.py:603-604`).
  Attention, MoE routing glue, loop messages and the lm-head run as separate graph segments, across
  48 layer visits per forward.
- **Already ruled out:**
  - the `MLX_MAX_OPS_PER_BUFFER` commit policy;
  - weight precision as a decode lever;
  - GPU+ANE co-execution for prefill (ceiling about 0.1% of the suite).
- **Instruments:**
  - `mx.export_to_dot` before `mx.eval`: per-region primitive counts. Host-only, safe alongside a
    judge trial.
  - `mx.metal.start_capture`: a `.gputrace` with named kernels and GPU time. Needs the GPU.
  - `mx.metal.get_peak_memory`.
  - `enginetailor.models.inkling2.profile_capture` / `profile_analyze`.

Order for every task:
1. timeline;
2. bottleneck op;
3. per-op;
4. per-layer;
5. end-to-end acceptance.

Workers load and cite these skills:
- `skills/enginetailor-profiling`;
- `skills/metal-profile-report` and its M5 notes;
- `skills/enginetailor-measurement-design`;
- `skills/enginetailor-launch-graph` (launch/host-bound work);
- `.claude/skills/apple-ane` (only for ANE work);
- the Metal KernelWiki (`$ENGINETAILOR_METAL_KERNELWIKI/mwiki query ...`; cite page ids).

## Boundaries

- One GPU:
  - every model load, benchmark and profile goes through the judge or holds
    `/tmp/enginetailor-metal.lock`;
  - no `omlx-server` runs while this campaign measures.
- Memory:
  - each engine process may reach at most 84 GB of physical footprint (Metal buffers included);
  - the machine must keep swap growth within 2 GB per trial;
  - an in-process harness never runs beside another model process.
- Workers write only their worktree and `/tmp`. The judge alone writes its ledger.
- Do not push remote refs. Do not request general sudo. Never print credentials.

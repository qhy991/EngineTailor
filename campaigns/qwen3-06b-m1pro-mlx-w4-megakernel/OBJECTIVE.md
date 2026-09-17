# OBJECTIVE — Qwen3-0.6B / M1 Pro / direct W4 product + Metal MegaKernel

## Owner-authorized campaign cell

- **Cell:** `14`.
- **Status:** **OPEN** (owner declined the 2026-07-29 saturation proposal by
  directing the campaign to continue).
- **Backlog:** `M4P`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-device-timestamp`, terminal and
  archived with two independently verified timer STOPs.
- **Changed premise:** do not infer a product verdict from unstable isolated
  role timings. Instantiate exactly one fixed native W4 MLP product candidate
  and let the repository's direct balanced product A/B plus teacher-forced gate
  decide it. This is not permission to redraw the archived device timer,
  host-wall W4 recensus, residual/RMSNorm MegaKernel, or affine-W6 search.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind venv: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | current native default `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked best evidence | gate 127/128, sequential B4 64/64, split 2/2, Paris; 11.117 ms/token |
| External reference | Ollama Q8_0: 14.030 ms/eval-token and 15.317 ms/wall-token |

Memory is disclosure-only. The owner prioritizes decode latency; do not reject a
safe candidate for increased residency.

## Measured headroom and direct-product discriminator

`runs/mlx-decode-roofline-attribution/RESULT.md` measured real Qwen weights,
five interleaved rounds, and found:

- W8 transformer-only GPU saving: **2.427 ms/token**;
- W4 transformer-only GPU saving: **3.350 ms/token**;
- incremental W8-to-W4 transformer ceiling: **0.923 ms/token**, **8.30%** of
  the locked 11.117 ms/token product anchor;
- W4 realizes only 64–73% of its byte-ratio ideal, so byte-linear projections
  and CUDA performance transfers are forbidden.

The later current-tip MLP recensus observed **8.07–8.98% apparent** W4
`gate_up + down` headroom, but failed its isolated-role sign/CV conditions.
The command-buffer successor also failed its true-null stability SLA. Those
runs forbid another role-timer conclusion; they do not contain a W4 model
candidate, product A/B, or W4 quality verdict. This campaign changes the
instrument and decision level: the first candidate is judged only by the
complete-product balanced A/B and the sacred teacher-forced gate.

## Mandatory order

1. **Reuse the accepted product path.** Preserve compiled parity seams,
   M-scoped W8 q/k/v/o, and tied-table W8 exactly. Add a named default-OFF
   variant that changes only decode-shape (`M=1`) fused `gate_up` and
   `down_proj` packing/execution to native MLX affine W4, group size 64. For
   `M>1`, retain the accepted BF16 transformer arithmetic. Do not tune group
   size or role scope after seeing results.
2. **Gate before speed.** Run smoke, the unchanged MLX gate, and the exact
   negative control. The minimum legal quality floor is the repository law:
   main >=126/128, sequential B4 >=63/64, split-prefill 2/2, Paris, and
   negative-control conviction. Report any movement from the fresh W8 default
   baseline; do not hide a tolerated one-token change.
3. **One authoritative product A/B.** If the gate passes, run direct
   same-process schema-v2 A/B with two warmups per arm and six balanced
   ABBA/BAAB blocks. A WIN requires B/A <=0.950, all six block effects
   negative, block-ratio population CV <=3%, and no protected guardrail
   regression. No retry, sample deletion, sidecar, admission wait, or favorable
   redraw.
4. **Only then consider a Metal MLP MegaKernel.** If native W4 becomes the
   verified default, profile the new tip. A custom Metal consumer is legal only
   if a coherent incremental MLP/subgraph bucket remains >=5% of the new
   product wall. It must beat the native W4 baseline and pass the same gate and
   product bars. If native W4 stops, or the post-W4 incremental bucket is below
   5%, close rather than inventing a speculative kernel.

## MegaKernel portability constraints

- The referenced MegaKernel landscape is a mechanism catalog, not portable
  Metal code. CUDA cooperative-grid kernels, persistent SM task interpreters,
  Hopper thread-block clusters/DSMEM, and GPU-initiated multi-GPU communication
  are excluded on this M1 Pro target.
- Metal supplies no documented device-wide cooperative barrier or
  cross-threadgroup forward-progress contract for this path. Do not implement
  an atomic spin grid barrier or a whole-model multi-threadgroup persistent
  kernel.
- Legal mechanisms are threadgroup-local fusion, a correctly synchronized
  multi-dispatch command-buffer/ICB path with a measured >=5% encode/submit
  consumer, or a different Metal-native subgraph that needs no global barrier.
- Existing negative evidence remains binding: W8 cross-stream prefetch and
  enlarged MLX command-buffer thresholds regressed or were neutral; the
  residual/RMSNorm Metal candidate is not redrawn.

## Correctness and benchmark contract

- The reference oracle, gate, harness, workload, and teacher-forced semantics
  are immutable.
- Every Metal/model command holds
  `flock /tmp/ane-m1pro-metal.lock`.
- Primary acceptance metric: balanced direct product post-first-token
  milliseconds per token; lower is better.
- Acceptance authority: `python -m omoe.gate_mlx` plus the protected
  schema-v2 product A/B command chosen by the Manager from the current tip.
- Keep every attempted implementation as a named variant with a one-block
  e2e VERDICT. Only a supervisor-verified `WIN + default_on=true` may merge to
  the product default.
- No installed-package mutation, oracle/judge edit, hidden workload change, or
  concurrent Metal timing.

## Scope, budget, and agent configuration

- At most 3 dispatched tasks, 24 wall-hours, 2 workers, and 2 consecutive
  sub-bar STOPs. Only one Metal measurement may run at a time.
- Reuse earlier floor evidence where the exact model/runtime/default contract
  is unchanged; record concrete measured SKIPs for inapplicable CUDA-only
  mechanisms.
- Manager and Workers use Codex `gpt-5.6-sol`, reasoning effort `xhigh`,
  standard service tier. Codex Fast mode is disabled.
- Preserve unrelated dirty paper, figure, exporter, quantization, and run
  files in the main worktree.

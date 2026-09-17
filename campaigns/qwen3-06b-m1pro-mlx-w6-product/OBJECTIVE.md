# OBJECTIVE — Qwen3-0.6B / M1 Pro / direct W6 product discriminator

## Owner-authorized campaign cell

- **Cell:** `14`.
- **Status:** **OPEN** (owner directed continued optimization after the fixed
  W4 quality STOP).
- **Backlog:** `M4W6`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-w4-megakernel`, independently verified,
  archived, and closed with no default change.
- **Changed premise:** the fixed W4 product candidate established a W4 quality
  failure, not a W6 verdict. The archived affine-W6 run stopped at an unstable
  isolated-role profiler and created no model candidate, no W6 gate result, and
  no product A/B. Instantiate exactly one fixed native W6 product candidate and
  let the sacred gate plus direct balanced product A/B decide it. Do not retry
  the archived host/device timers or infer a win from isolated medians.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind venv: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | current native default `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked best evidence | gate 127/128, sequential B4 64/64, split 2/2, Paris; 11.117 ms/token |
| Fresh noisy-host reference | unchanged-default gate 12.542680 ms/token |
| External reference | Ollama Q8_0: 14.030 ms/eval-token and 15.317 ms/wall-token |

Memory is disclosure-only. The owner prioritizes decode latency; do not reject a
safe candidate for increased residency.

## Measured headroom and direct-product discriminator

`runs/mlx-decode-roofline-attribution/RESULT.md` measured real Qwen weights and
identified group-64 W8 projection traffic as the remaining byte-addressable
decode bucket. `runs/mlx-affine-w6-qmm-search/RESULT.md` then constructed native
affine W6 packs from the same immutable BF16 weights:

- nominal packed-byte reduction from W8 to W6 projects to an **8.65%**
  all-projection ceiling against the locked 11.117 ms/token product anchor;
- the group-64 raw role medians were directionally favorable in six of seven
  roles but noisy, and their net diagnostic sum was only about **0.546
  ms/token**, roughly **4.8–4.9%** of the same-session/locked wall;
- every isolated role failed the frozen stability test (ratio CV
  **10.23–52.34%**), so that run correctly admitted no scope and made no
  performance claim;
- unlike W4, W6 has never been evaluated as a complete model candidate and has
  no teacher-forced quality verdict.

This is deliberately a borderline discriminator. The physical ceiling clears
5%, while the noisy realized local medians sit near the bar. Only a same-process
product A/B can determine whether MLX scheduling hides or exposes the saving.
A result below 5% is a STOP, not a near-win.

## Mandatory order

1. **Reuse the accepted product path.** Reuse the existing native affine pack
   and candidate-registration mechanisms. Add one named default-OFF candidate
   that changes all currently W8 decode-shape roles — q/k/v/o, fused
   `gate_up`, `down_proj`, and tied `lm_head` — to native MLX affine W6,
   group size 64, only for `M=1`. Preserve compiled parity seams and the BF16
   `M>1` path exactly. Do not tune group size, layer subset, role scope, scales,
   or thresholds after observing results.
2. **Gate before speed.** Run smoke, a fresh unchanged-default gate, the W6
   candidate gate, and the exact negative control. The minimum legal quality
   floor is main >=126/128, sequential B4 >=63/64, split-prefill 2/2, Paris,
   and negative-control conviction. Report every movement from the fresh W8
   baseline.
3. **One authoritative product A/B.** Only if the candidate gate passes, run
   direct same-process schema-v2 A/B with two warmups per arm and six balanced
   ABBA/BAAB blocks. A WIN requires B/A <=0.950, all six block effects
   negative, block-ratio population CV <=3%, and no protected guardrail
   regression. No retry, sample deletion, sidecar, admission wait, or favorable
   redraw.
4. **Graduate only the identical implementation.** If and only if the product
   bar passes, make that exact native W6 policy default-on in the candidate
   branch, rerun smoke and the complete gate/control, and leave a kill switch.
   Supervisor guard, smoke, gate, and product re-measure remain authoritative.
5. **MegaKernel remains conditional.** Only after a verified W6 default may a
   fresh current-tip profile admit a Metal-native consumer. It must identify a
   coherent incremental subgraph or encode/submit bucket >=5% of the new
   product wall. If W6 stops or the residual is below 5%, close the campaign.

## MegaKernel portability constraints

- [Awesome-MegaKernel](https://github.com/qhy991/Awesome-MegaKernel) is a
  mechanism catalog, not portable Metal code.
- Metal exposes no documented device-wide cooperative barrier or
  cross-threadgroup forward-progress contract for this path. CUDA cooperative
  grids, atomic spin grid barriers, Hopper clusters/DSMEM, and whole-model
  multi-threadgroup persistence are forbidden.
- Legal consumers are threadgroup-local fusion or a correctly synchronized
  multi-dispatch/ICB path with independently measured >=5% headroom.
- Existing negative evidence remains binding: enlarged command-buffer
  thresholds were neutral/worse; the direct two-stream packed-W8 prefetch probe
  rose from about 4.0–4.8 ms to 13.2 ms for empty dependencies and 15.3 ms with
  prefetch; attention is about 2%; the residual/RMSNorm Metal candidate is not
  redrawn.

## Correctness and benchmark contract

- The reference oracle, gate, harness, workload, and teacher-forced semantics
  are immutable.
- Every Metal/model command holds
  `flock /tmp/ane-m1pro-metal.lock`.
- Primary acceptance metric: balanced direct-product post-first-token
  milliseconds per token; lower is better.
- Acceptance authority: `python -m omoe.gate_mlx` plus the protected
  schema-v2 product A/B command selected from the current tip by the Manager.
- Keep the attempted implementation as a named variant with a one-block e2e
  VERDICT. Only a supervisor-verified `WIN + default_on=true` may merge.
- No package/site-package mutation, oracle/judge edit, hidden workload change,
  concurrent Metal timing, or local-median performance claim.

## Scope, budget, and agent configuration

- At most 2 dispatched tasks, 16 wall-hours, 2 workers, and 1 sub-bar STOP.
  Task 2 is conditional on a verified Task-1 W6 WIN and fresh >=5% residual
  headroom. Only one Metal measurement may run at a time.
- Reuse exact-target Phase 0/1 evidence and record measured SKIPs for
  inapplicable CUDA-only mechanisms.
- Manager and Workers use Codex `gpt-5.6-sol`, reasoning effort `xhigh`,
  standard service tier. Codex Fast mode is disabled.
- Preserve unrelated dirty paper, figure, exporter, quantization, and run
  files in the main worktree.

# OBJECTIVE — Qwen3-0.6B / M1 Pro / maximal MLX command-buffer aggregation

## Owner authorization and changed premise

- **Cell:** `14`, **OPEN** by the owner's continued hardware-limit objective.
- **Backlog:** `M4CBX`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-command-buffer`, independently
  verified, archived, and closed after the fixed 100-op policy produced a
  stable 3.296% product improvement but missed the 5% bar.
- **One historical candidate:** `MLX_MAX_OPS_PER_BUFFER=4096` and
  `MLX_MAX_MB_PER_BUFFER=512`. These exact values were fixed and exercised
  before the 100-op product result in the archived synthetic owned-role device
  timer. They have never been tested on the complete shipping product path.
  This campaign therefore does not select a new threshold from the 100-op
  outcome and is not a sweep or favorable retry.

The new product result supplies the missing calibration: removing nine
command-buffer boundaries recovered 0.3434065 ms/token at stable 6/6 negative
blocks and 1.3835% CV. Applying that measured 38.156 microseconds per removed
boundary to a pre-registered 2–3-buffer schedule projects 0.687–0.725
ms/token, 6.59–6.96% of the same-session 10.4190 ms/token default. The
projection is only admission evidence; direct product A/B remains authority.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked anchor | 11.117 ms/token; gate 127/128, B4 64/64, split 2/2, Paris |
| External anchor | Ollama Q8_0 14.030 ms/eval-token, 15.317 ms/wall-token |

Memory is disclosure-only. Decode latency is primary; TTFT and request e2e
must remain within 3%.

## Reuse-first implementation

Reuse commit `216136f48e0320b571f139f76aa61f60295599b2` from branch
`task/mlx-command-buffer-aggregation`: its process-start fail-closed policy
bootstrap, two long-lived clean-child product runner, exact archived
stage-counter interposer, raw evidence schema, and tests. Do not retype the
runner or mutate the shared MLX wheel.

Retain the rejected `max-ops-100` variant and its VERDICT. Add exactly one
named candidate:

```text
max-ops-4096-mb-512
MLX_MAX_OPS_PER_BUFFER=4096
MLX_MAX_MB_PER_BUFFER=512
```

It remains default-OFF until every graduation condition passes. The explicit
`mlx-default` kill switch must unset both variables before MLX initialization.

## Frozen decision sequence

1. Smoke, immutable environment manifest, and fresh accepted-default
   gate/control. Every model/Metal command holds
   `/tmp/ane-m1pro-metal.lock`.
2. Candidate gate/control before speed: main `>=126/128`, sequential B4
   `>=63/64`, split-prefill `2/2`, Paris, negative control `0/128 + 0/64`.
3. Run separate clean mechanism children through the reused interposer. Both
   arms must issue exactly 1,046 dispatches/token. Candidate must use at most
   **3 command buffers/token**. A larger count, error, or graph change is
   terminal STOP before the product draw.
4. If and only if the mechanism gate passes, run one formal product draw:
   two warmups per arm, then exactly six blocks
   `ABBA, BAAB, ABBA, BAAB, ABBA, BAAB`; one request at a time, two
   long-lived clean children, one model load each, no concurrent Metal work.
   Preserve every sample and process/environment record.
5. WIN requires candidate/accepted median post-first ms/token `<=0.950`, all
   six block effects negative, population ratio CV `<=3%`, TTFT ratio
   `<=1.03`, request-e2e ratio `<=1.03`, and no protected regression.
6. Only a complete WIN may flip the policy default to
   `max-ops-4096-mb-512`. Then re-run smoke, unchanged gate/control, the
   identical process product draw, and
   `scripts/bench_progress.sh --omoe-only --note <slug>`. The kill switch and
   already-initialized/conflicting-policy failures remain mandatory.

No retry, second value, intermediate 200/256 policy, MB-only policy,
post-result tuning, sample deletion, process restart, regrouping, or
post-graduation relaxation is legal.

## Scope and budget

- One task, one fixed candidate, one formal pre-graduation product draw, one
  identical post-graduation confirmation only after WIN, one STOP budget,
  one active worker, at most 6 wall-hours.
- Preferred changes are the reused scheduling policy/runner/interposer/tests
  plus focused edits for the new named policy. Oracle, gate, harness, existing
  benchmarks/profilers/fixtures, shared venv, `site-packages`, MLX wheel,
  model snapshot, and model arithmetic remain immutable.
- Phase 0 is a measured compatibility skip from the two archived predecessors;
  the task attacks floor item `1.2`.
- Manager and worker: Codex `gpt-5.6-sol`, reasoning `xhigh`, standard service
  tier, Fast disabled.
- A STOP returns Cell 14 to a closure proposal. The separately measured Q/K
  RMSNorm→RoPE Metal MegaKernel premise is not part of this task and requires
  its own owner continuation after this scheduling discriminator ends.

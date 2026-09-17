# OBJECTIVE — Qwen3-0.6B / M1 Pro / Q/K RMSNorm→RoPE Metal MegaKernel

## Owner authorization and changed premise

- **Cell:** `14`, **OPEN** by the owner's continued hardware-limit objective.
- **Backlog:** `M4QK`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-command-buffer-max`, independently
  verified and archived after maximal aggregation exposed an overlap
  inversion and produced a product STOP.
- **Distinct candidate:** one layer-local `metal-qk-norm-rope` kernel. This is
  not a redraw of the archived residual/add-RMSNorm MegaKernel and does not
  alter command-buffer scheduling.

The newly archived actual-MLX trace identifies a concrete shipping seam. Each
of 28 layers executes four Q RMSNorm, four K RMSNorm, four Q RoPE, and four K
RoPE dispatches. One combined Q+K kernel per layer replaces 448 dispatches with
28, removing exactly 420 dispatches/token and reducing the full graph from
1,046 to 626. The measured `2.908506 us/dispatch` calibration projects
`1.221573 ms/token`, 11.72% of the same-session 10.419 ms/token accepted path;
at 65% realization the recoverable share is still 7.62%. This projection is
admission evidence only. The end-to-end product A/B remains authority.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Accepted engine | `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Candidate | `metal-qk-norm-rope`, default-OFF until complete graduation |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked anchor | 11.117 ms/token; gate 127/128, B4 64/64, split 2/2, Paris |
| External anchor | Ollama Q8_0 14.030 ms/eval-token, 15.317 ms/wall-token |

Memory is disclosure-only. Decode latency is primary; TTFT and request e2e
must remain within 3%. Every model or Metal command must hold
`/tmp/ane-m1pro-metal.lock`.

## Reuse-first implementation envelope

Consult and cite:

- `qk-norm-rope-fusion-under-graph`;
- `cross-backend-norm-rope-cast-parity`;
- `compile-fusion-of-parity-mandated-seams`;
- `residual-add-norm-fusion` only as the excluded prior direction.

Reuse branch `task/mlx-metal-megakernel-b4-parity-repair` at
`8b37fad3f4188d8871d908bf6ed496fb3c7b8967`, but only its width-128 TG256
reduction, Metal compilation wrapper, norm-state memo pattern, and focused
parity probes. Do not reuse its threaded residual block/model call or residual
rewiring. Reuse the clean, two-long-lived-child A/B architecture from
`task/mlx-command-buffer-max-policy` at
`6ed841d24b861a2e290010de47223f270dc4071f`; extract or generalize the
measurement surface surgically rather than enabling either rejected scheduling
policy.

The candidate must first install the complete shipping W8/lm-head/compiled-seam
base, then patch only each Qwen3 Attention instance. A bare-public base is
invalid because it would silently remove accepted W8 and compiled optimizations.

## One fixed kernel and routing contract

Exactly one implementation and geometry are legal:

- one Metal call per layer;
- 24 threadgroups: 16 Q heads plus 8 K heads;
- TG256, head dimension 128;
- BF16 Q/K projection inputs, FP32 norm weights, accepted cached cos/sin row;
- FP32 sum-of-squares and weight multiplication;
- an explicit BF16 normalized intermediate before RoPE;
- rotate-half, multiply, and add in the accepted compiled seam's exact order;
- Q output `[1,16,1,128]`, K output `[1,8,1,128]`.

Use the custom kernel only when all fixed decode predicates hold: `B=1`,
`L=1`, cache present, BF16 inputs, head dimension 128, 16 Q heads, 8 K heads,
matching epsilon, memoized FP32 norm weights, and an already materialized RoPE
table covering the requested offset. Every other case calls the captured
shipping Attention implementation. Prefill, M>1, B>1, table growth, memo miss,
V, cache update, mask, offset, SDPA, and all QMV paths remain unchanged.

No atomic or grid-wide barrier, residual fusion, KV-store fusion, SDPA/QMV
fusion, geometry search, command-buffer policy change, MTL4, function
stitching, or ICB is permitted.

## Frozen decision sequence

1. Read the recipes and predecessor evidence. Smoke, focused parity/unit tests,
   immutable environment manifest, and a fresh accepted-default gate/control.
2. Build the one fixed candidate. Smoke after every edit. Candidate positive
   gate must achieve at least 126/128 main, 63/64 sequential B4, split 2/2,
   and Paris; the exact negative control must convict 0/128 and 0/64.
3. Before product timing, run a matched actual-MLX final-token trace. It must
   show exactly:
   - 28 custom Q/K norm→RoPE kernel calls;
   - 626 total dispatches/token;
   - 169 accepted W8 QMV, 28 SDPA, and 56 KV-copy dispatches preserved;
   - no surviving old Q/K RMSNorm or RoPE grids.
   Any mechanism miss is terminal STOP before product timing.
4. If and only if the mechanism gate passes, run one process-isolated formal
   product draw. Use two long-lived clean children, one model load per arm, two
   warmups per arm, then exactly six blocks
   `ABBA, BAAB, ABBA, BAAB, ABBA, BAAB`; serialize every request, preserve
   every raw sample, and do not retry or restart either child.
5. WIN requires candidate/accepted median post-first ms/token `<=0.950`, all
   six block effects negative, block-ratio population CV `<=3%`, TTFT ratio
   `<=1.03`, request-e2e ratio `<=1.03`, and every correctness/mechanism check.
6. Only a complete WIN may make `metal-qk-norm-rope` the shipping default.
   Then re-run smoke, unchanged gate/control, the identical product protocol,
   and `scripts/bench_progress.sh --omoe-only --note <slug>`. Keep an explicit
   kill switch to the accepted pre-candidate engine.

No retry, second geometry, partial layer/head mask, post-result tuning, sample
deletion, regrouping, favorable redraw, or guardrail relaxation is legal.

## Scope and budget

- One task, one candidate, one formal pre-graduation product draw, one
  identical post-graduation confirmation only after WIN, one STOP budget, one
  active worker, at most 8 wall-hours.
- Phase 0 is a measured compatibility skip from the archived accepted
  gate/control and actual-MLX trace; the task attacks floor item `1.2`.
- Oracle, gate, harness, fixtures, existing reference benchmarks/profilers,
  shared venv, `site-packages`, MLX wheel, model snapshot, and accepted
  non-Q/K model paths remain immutable.
- Manager and worker: Codex `gpt-5.6-sol`, reasoning `xhigh`, standard service
  tier, Fast disabled.
- A STOP returns Cell 14 to a closure proposal. A verified WIN may merge and
  becomes the new baseline for any later campaign.

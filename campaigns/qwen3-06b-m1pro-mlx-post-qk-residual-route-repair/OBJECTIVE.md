# OBJECTIVE — Qwen3-0.6B / M1 Pro / packed-embedding-aware residual MegaKernel

## Owner authorization and fixed target

- **Cell:** `14`, kept **OPEN** by the owner's 2026-07-29 instruction to verify
  the residual MegaKernel and merge it only if it has a genuine latency WIN.
- **Backlog:** `M4QRR`, **ELIGIBLE**.
- **Accepted floor:** native `metal-qk-norm-rope` on current `main`.
- **Candidate:** exactly one
  `metal-qk-residual-rmsnorm-live-seam`, default-OFF until graduation.
- **Model:** `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- **Hardware/runtime:** one Apple M1 Pro 14-core GPU, 16 GiB unified memory,
  Metal 4; immutable SoundMind Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3.
- **Workload:** B=1 greedy no-think, prompt 512, output 128, max context 2048.
- **Resource:** every model or Metal command holds
  `/tmp/ane-m1pro-metal.lock`.
- **Agents:** Codex `gpt-5.6-sol`, `xhigh`, standard speed, Fast disabled.

The prior fixed candidate is archived at
`runs/mlx-metal-qk-residual-rmsnorm-tg128/` and preserved on commit `21b961f`.
It passed correctness but never reached the live seam: actual MLX stayed
626→626 dispatches with zero residual custom calls. This objective is a
route-repair task, not permission to alter the kernel geometry or redraw the
same inactive candidate.

## Changed precondition and falsifiable diagnosis

The archived candidate installs the accepted Q/K path, which installs the
accepted `w8-lmhead` tied table. Its route predicate then requires:

```text
model.embed_tokens.weight.dtype == bfloat16
```

The accepted table is an MLX `QuantizedEmbedding`: its resident packed weight
is `uint32`, while its gathered activation is BF16. The storage predicate
therefore rejects every real decode call before the activation can be tested.
This predicts the measured zero active calls and identical A/B kernel sequence.

The worker must verify this diagnosis against the pinned runtime and actual
model before changing source. If it does not hold exactly, STOP rather than
searching for another cause. The one legal source change is to replace the
invalid storage-dtype assumption with a packed-embedding-aware check of the
live activation, while retaining all existing B=1/L=1/width-1024/cache/epsilon/
memo/kill-switch predicates and complete current-QK fallback.

## Measured admission

The accepted trace contains 56 residual Adds and 57 non-Q/K RMSNorm chains of
four dispatches each. Replacing those 284 dispatches with 56 fused plus one
plain TG128 call removes exactly 227:

```text
626 - (56 + 4*57) + 57 = 399 dispatches/token
227 * 2.908506 us = 0.660231 ms/token
0.660231 / 7.173209 = 9.204% structural ceiling
65% realization = 0.429150 ms/token = 5.983%
```

This actual-MLX dispatch trace and calibration are the profiling/headroom
authority. Memory is disclosure-only. Product post-first latency is primary;
TTFT and request e2e may regress by at most 3%.

## Reuse and immutable surfaces

Read the strict task contract first, then PHILOSOPHY, AGENTS, EXPERIENCE,
CAMPAIGNS Cell 14, BACKLOG M4QRR, recipes/INDEX, and these recipes:

- `residual-add-norm-fusion`;
- `compile-fusion-of-parity-mandated-seams`;
- `cross-backend-norm-rope-cast-parity`;
- `qk-norm-rope-fusion-under-graph`.

Reuse commit `21b961f` for the preserved rejected variant, TG128/four-read
Metal body, real fixture, counters, and product instrument. Do not overwrite
its REJECTED verdict or rename it into a winner. Create the distinct live-seam
variant and keep both runnable. Preserve accepted Q/K calls, W8 QMV, tied-table
quantization, KV cache, SDPA, masks, MLP, lm-head, and command-buffer policy.

The oracle, model reference semantics, gate, harness, existing fixtures,
existing benchmark/profile semantics, MLX wheel, shared environment, model
snapshot, and site-packages are forbidden edit surfaces.

## Frozen sequence

1. Smoke before edits. Record environment/model/device/source provenance and a
   fresh accepted baseline/gate/control.
2. Prove on the actual pinned model that the accepted tied table has packed
   `uint32` storage and produces BF16 gathered activations; prove that this
   exact mismatch convicted the archived predicate. Otherwise terminal
   `STOP_DIAGNOSIS`.
3. Implement only `metal-qk-residual-rmsnorm-live-seam`; rerun smoke and
   focused tests. The real fixture must reproduce `Sum=0x42f5fc93`, factor
   `0x4038aa8c`, residual bits, and normalized BF16 bits.
4. Run one fresh balanced accepted-vs-accepted true null using two clean
   long-lived children, two warmups/arm, and exactly
   `ABBA,BAAB,ABBA,BAAB,ABBA,BAAB`. Headline must be in `[0.98,1.02]`,
   population block-ratio CV `<=5%`, and all route/compile/cache/allocator/host
   fields complete. Any miss is terminal `STOP_INSTRUMENT_FLOOR`.
5. Before product timing, run an actual `mlx_lm.generate_step` eligible-token
   route probe and matched stage-counter mechanism trace. Require:
   - eligible-token counter delta exactly: active model `1`, fallback model `0`,
     custom `57`, fused `56`, plain `1`;
   - residual kill-switch counter delta exactly: active model `0`, fallback
     model `1`, custom/fused/plain `0`;
   - total dispatches A `626`, B `399`;
   - Q/K custom `28 -> 28`, W8 QMV `169 -> 169`, SDPA `28 -> 28`,
     KV copy `56 -> 56`;
   - old Add `56 -> 0`, and old non-Q/K copy/square/sum/epilogue
     `57 -> 0` each.
   Any miss is terminal `STOP_ROUTE_OR_MECHANISM`; no repair or retry.
6. Run the unchanged candidate Gate and control. Require main `>=127/128`,
   sequential B4 exactly `64/64`, split-prefill `2/2`, Paris, and control
   `0/128 + 0/64`.
7. Only after all prior gates pass may one formal balanced product A/B run with
   the same children, warmups, six blocks, raw retention, and dynamic fields.
8. WIN requires post-first B/A `<=0.950`, all six block effects negative,
   population ratio CV `<=3%`, TTFT ratio `<=1.03`, request-e2e ratio `<=1.03`,
   and every prior condition green.
9. Only a complete WIN may become default-on. Preserve a residual-only kill
   switch restoring the complete current Q/K default, rerun smoke and bare
   default Gate/control, run one identical confirmation, and invoke the
   macOS-capable progress recorder.
10. The supervisor independently runs guard → smoke → Gate/control. Only its
    verified complete WIN may auto-merge to `main`; otherwise archive STOP with
    main unchanged.

## Budget and prohibitions

- One worker, one candidate, one fixed width-1024 TG128/four-read geometry,
  one null, one route/mechanism trace, one formal product draw, one WIN-only
  confirmation, one STOP, at most 6 wall-hours.
- No second diagnosis, geometry, route predicate, candidate, partial scope,
  retry, restart after a measured request, sample deletion/regrouping, redraw,
  post-result tuning, or threshold change.
- No quantization, Q/K, QMV, KV, SDPA, MLP, lm-head, command-buffer, MTL4,
  function-stitching, or ICB change.
- A result below 5%, any positive block, excess CV, or any guardrail miss stays
  default-OFF and is not merged.

# OBJECTIVE — Qwen3-0.6B / M1 Pro / post-QK residual/RMSNorm Metal MegaKernel

## Owner authorization and changed premise

- **Cell:** `14`, explicitly kept **OPEN** by the owner's 2026-07-29
  continuation toward the M1 Pro hardware limit.
- **Backlog:** `M4QR`, **ELIGIBLE**.
- **Accepted floor:** merged native `metal-qk-norm-rope` at `d2896a0`,
  archived in `runs/mlx-metal-qk-norm-rope/`.
- **Distinct candidate:** one incremental
  `metal-qk-residual-rmsnorm-tg128` composition.

This is not an unchanged redraw of the archived residual/RMSNorm candidate.
That branch installed the old W8/lm-head base and also owned width-128 Q/K
norms. The new accepted engine already owns those Q/K seams through 28
verified TG256 calls and has a different 626-dispatch graph. The new candidate
must install/preserve that current engine first, then patch only the remaining
width-1024 residual/norm seams. It also adds the balanced true-null and dynamic
fields required by the archived variance-forensics reopen discriminator.

## Fixed target and measured admission

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Accepted engine | `metal-qk-norm-rope` |
| Candidate | `metal-qk-residual-rmsnorm-tg128`, default-OFF until graduation |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Accepted product evidence | 7.173209 ms/token confirmation; gate 127/128, B4 64/64, split 2/2, Paris |
| External anchor | Ollama Q8_0 14.030 ms/eval-token, 15.317 ms/wall-token |

The accepted trace contains 56 residual Adds plus 57 non-Q/K RMSNorm chains
of four dispatches each: 284 dispatches. Replacing them with 56 fused
residual-add/RMSNorm calls and one initial plain-RMSNorm call removes exactly
227 and targets **626 -> 399 dispatches/token**. At the measured
`2.908506 us/dispatch`, this is `0.660231 ms/token`, **9.204%** of the current
confirmation denominator. A conservative 65% realization remains
`0.429150 ms/token`, **5.983%**, above the fixed 5% admission bar.

Memory is disclosure-only. Decode latency is primary; TTFT and request e2e
must remain within 3%. Every model or Metal command must hold
`/tmp/ane-m1pro-metal.lock`.

## Reuse-first implementation envelope

Consult and cite:

- `residual-add-norm-fusion`;
- `compile-fusion-of-parity-mandated-seams`;
- `cross-backend-norm-rope-cast-parity`;
- `qk-norm-rope-fusion-under-graph`.

Reuse `task/mlx-metal-megakernel-b4-parity-repair` at
`8b37fad3f4188d8871d908bf6ed496fb3c7b8967` only for:

- the real width-1024 failure fixture;
- the accepted TG128 FP32 reduction tree;
- BF16 residual-add, FP32 square/sum/weight order, and BF16 output boundary;
- its Metal wrapper and focused fixture probes.

Do not reuse its old W8/lm-head installer, width-128 TG256 path, Q/K norm
ownership, old model rewiring wholesale, or old product result. Compose from
the current `metal-qk-norm-rope` implementation and preserve its 28 Q/K calls
bit-for-bit. Reuse the process-isolated six-block product runner and exact
Metal stage-counter from `runs/mlx-metal-qk-norm-rope/`.

## One fixed candidate and routing contract

Exactly one geometry and candidate are legal:

- width 1024 only;
- TG128, four reads per thread;
- one threadgroup per row;
- 56 decode residual-add/RMSNorm calls plus one initial plain-RMSNorm call;
- BF16 residual add and live residual output;
- FP32 sum-of-squares, mean/epsilon/precise-rsqrt, and weight multiplication;
- BF16 normalized output;
- no atomic or grid-wide barrier.

Use the custom seam only for the exact B=1, L=1 BF16 width-1024 decode
conditions and accepted epsilon/weight memo state. Every ineligible shape,
prefill, B>1, L>1, memo miss, or kill-switch state must call the captured
current-QK fallback. The residual-only kill switch must restore the complete
`metal-qk-norm-rope` engine.

The candidate must not change Q/K norm-RoPE, W8 QMV, SDPA, KV cache, masks,
RoPE tables, MLP, lm-head, command-buffer policy, MTL4, function stitching,
ICB, model weights, packages, or site-packages.

## Frozen decision sequence

1. Read recipes and all three predecessor archives. Validate the strict task
   contract, smoke, focused real-fixture tests, environment/model manifest,
   and a fresh current-default gate/control.
2. Calibrate the product instrument before candidate timing with one balanced
   current-QK **A=A true null**: two clean long-lived children, one model load
   per arm, two warmups/arm, then exactly
   `ABBA, BAAB, ABBA, BAAB, ABBA, BAAB`. Preserve all raw samples. The null
   headline must lie in `[0.98,1.02]` and block-ratio population CV must be
   `<=5%`; otherwise terminal `STOP_INSTRUMENT_FLOOR`.
3. Every null and candidate request must record, without adding a timing
   barrier:
   - current Q/K and residual candidate active/fallback counts;
   - Metal kernel-create, recompile, and cache-miss counts;
   - MLX active/cache/peak allocator bytes;
   - process RSS, load average, memory-pressure or available host allocator
     fields, user/system CPU, context switches, and page faults.
   Fields unavailable on this pinned macOS runtime must fail closed before the
   product draw, not be silently omitted.
4. Build only the fixed candidate and rerun smoke/focused tests. The real
   fixture must reproduce accepted `Sum=0x42f5fc93`, factor `0x4038aa8c`,
   residual bits, and normalized BF16 bits.
5. Candidate correctness must reach at least 127/128 main, exactly 64/64
   sequential B4, split-prefill 2/2, and Paris; the negative control must
   convict 0/128 and 0/64. Any miss is terminal STOP.
6. Before product timing, run one matched actual-MLX final-token trace:
   - accepted A exactly 626 dispatches;
   - candidate B exactly 399 dispatches;
   - Q/K custom calls 28 -> 28;
   - residual/norm custom calls 0 -> 57, of which 56 fused and one plain;
   - W8 QMV 169, SDPA 28, and KV copy 56 unchanged;
   - old residual Add 56 -> 0;
   - old non-Q/K copy/square/sum/epilogue counts 57 each -> 0.
   Any miss is terminal `STOP_MECHANISM`.
7. Only after the null, correctness, and mechanism gates pass may the one
   formal product A/B run, with the same process-isolated children, warmups,
   six-block schedule, serialization, and raw retention as the null.
8. WIN requires candidate/accepted median post-first ms/token `<=0.950`, all
   six block effects negative, block-ratio population CV `<=3%`, TTFT ratio
   `<=1.03`, request-e2e ratio `<=1.03`, and every prior gate green.
9. If candidate variance exceeds the calibrated null, the only permitted
   analysis is the pre-registered dynamic-field model: it must explain at
   least 50% of excess log-block-ratio variance, keep slope sign under every
   single-block omission, and transfer to the null. This analysis cannot
   delete samples, change the WIN bars, or authorize another product draw.
10. Only a complete WIN may make the composition default-on. Then run smoke,
    unchanged gate/control, one identical confirmation, and the macOS-capable
    progress-record path. Keep the residual-only kill switch to current QK.

No retry, restart after a measured request, second geometry, partial mask,
second candidate, sample deletion/regrouping, favorable redraw, post-result
tuning, or guardrail relaxation is legal.

## Scope and budget

- One task, one candidate, one true-null calibration, one formal product draw,
  one WIN-only confirmation, one STOP budget, one active worker, at most
  8 wall-hours.
- Phase 0 is a measured compatibility skip from the archived current-QK
  gate/control, trace, and product confirmation; the task attacks floor item
  `1.2`.
- Oracle, gate, harness, existing fixtures/reference tools, shared venv,
  MLX wheel, model snapshot, packages, and accepted non-residual paths remain
  immutable.
- Manager and worker: Codex `gpt-5.6-sol`, reasoning `xhigh`, standard service
  tier, Fast disabled.
- A STOP returns Cell 14 to closure review. A verified WIN may merge and is
  the new baseline for any later campaign.

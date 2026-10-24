---
slug: m1pro-residual-gap-16k
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 53.119
metric_after: 57.177
metric_direction: lower
sla_target:
metric_level: L2
cell: m1pro-residual-gap-16k
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;decode-m1-gemv-vs-e2e-hbm=HELD;attention-decode-kernel-swap=DID_NOT_HOLD;metal-shader-registration-history=NOT_APPLICABLE
direction_id: m1pro-residual-gap-16k
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The 16K residual (fusion 29.319 ms vs stock mlx_lm 27.416 ms, paired median of 10 alternating repeats) is real and stable but is NOT carried by one consumer at >=50 %; the largest isolated consumer is the padded-KV boolean-mask SDPA form the compiled block is forced to use (+0.786 ms/token, 42 % of the residual), with the candidate's session/seam host path carrying the other half (seams-only arm +0.919 ms/token, 49 %) and the generator's state() eval +0.166 ms/token (9 %). Because no single named consumer clears the bar, the single-consumer attribution is falsified and the direction stops; fully recovering the whole 1.87 ms would only reach the MLX floor (ratio 1.00), not beat it.
direction_evidence: RESULT.md,runs/m1pro-residual-gap-16k/residual-profile.json,runs/m1pro-residual-gap-16k/residual_probe.py
direction_reopen_trigger: A single engine change measured to remove >=50 % of the paired 16K residual - e.g. mask-free exact-length or tiled/online-softmax decode attention whose length stays a runtime argument (no per-position retrace), or a decode block whose KV write does not re-allocate the full padded buffer - with a same-process paired A/B against stock mlx_lm.generate_step at all three tiers and the unchanged gate.
summary: Archive-only attribution of the fusion-vs-stock-MLX TPOT residual on the M1 Pro. Same-process paired A/B (10 alternating repeats/tier, 128 greedy tokens, fresh KV) reproduces the registered gap at all three tiers (1.0946/1.0762/1.0684); the barrier decomposition and four causal ablations show the residual splits between the padded-KV masked-SDPA form (42 % at 16K) and the candidate's session/seam host path (49 %), so no single consumer reaches the 50 % bar and the direction stops. Gate PASS 218/218 on the exact measured blob.
---

# RESULT — m1pro-residual-gap-16k (where the 1.07x TPOT residual lives)

Diagnostic, archive-only. No source change is delivered: the worktree carries
the already-verified fast path
(`enginetailor/models/mlx/candidate_fusion.py`, blob sha256
`6a2afd1131f8b7a53b188656dfaf1185d1ba1d014b46b2ad6953dbcb58ed665c`, restored
from `08e12ce4`), measured at `HEAD = a2395d49`, and committed unchanged so the
handoff can bind a candidate commit. Every number below was taken from that
blob.

No `bench_context` run: the dispatch pinned the paired same-process A/B as the
measurement boundary (the registered 10-block bench costs ~40 min against a
90 min diagnostic budget). The registered gate was run and passes.

## 1. Paired A/B (acceptance evidence)

Same process, alternating order, fresh KV per request, 128 greedy tokens,
`mlx 0.31.2 / mlx-lm 0.31.3`, Qwen3-0.6B BF16 at revision
`c1899de2…`, B=1. Paired median of 10 alternating repeats per tier.

| tier | fusion TPOT ms | stock `generate_step` ms | paired delta ms | ratio | positive deltas | TTFT ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 12.279 | 11.226 | +1.062 | 1.0946 | 10/10 | 1.110 |
| 4096 | 15.579 | 14.477 | +1.105 | 1.0762 | 10/10 | 1.139 |
| 16384 | 29.319 | 27.416 | +1.874 | 1.0684 | 10/10 | 1.102 |

The gap is deterministic (10/10 positive at every tier) and matches the
registered bench's ratios (1.0969/1.0736/1.0692). The fusion token stream is
byte-stable across repeats; it is *not* equal to stock mlx_lm's greedy stream
(first divergence inside the first 128 tokens at every tier), which is expected
for the non-bit-equal fused seams — the registered gate, not stock equality, is
the accept authority, and it passes.

## 2. Per-token barrier decomposition (both arms, 16 steps/tier)

Roles are `MlxSession.profile_decode_top1`'s; the stock arm mirrors
`generate_step`'s step structure (forward → logsumexp → argmax → async_eval →
synchronize → `.item()`).

| tier | arm | total | lazy_graph_build | argmax_build | async_schedule | sync_wait | scalar |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | fusion | 12.651 | 0.594 | 0.001 | 3.310 | 8.597 | 0.002 |
| 1024 | stock | 12.559 | 0.827 | 0.003 | 2.169 | 9.551 | 0.002 |
| 4096 | fusion | 16.369 | 0.620 | 0.001 | 5.061 | 10.661 | 0.002 |
| 4096 | stock | 16.248 | 0.894 | 0.004 | 4.151 | 10.900 | 0.002 |
| 16384 | fusion | 29.599 | 0.666 | 0.002 | 18.010 | 11.008 | 0.004 |
| 16384 | stock | 30.393 | 1.007 | 0.006 | 18.006 | 11.217 | 0.007 |

Reading it honestly: the pure host build is **cheaper** in the fusion arm at
every tier (0.666 vs 1.007 ms at 16K), so per-layer Python/dispatch is not the
residual. At 16K `async_schedule` (the `mx.async_eval` submit) absorbs ~18 ms in
*both* arms: that phase is Metal queue backpressure, not host work, so the
"host-control share" (63.1 % fusion / 62.6 % stock) must not be read as host
cost, and it cannot separate the arms — their barriered totals differ by less
than 1 ms while the streamed gap is 1.87 ms. The decomposition is reported
because the contract requires it; the attribution below comes from the causal
ablations, not from this split.

## 3. Attribution (causal ablations, all same-process paired, 16K)

| term | how measured | ms/token | share of D |
|---|---|---:|---:|
| **D** fusion − stock | paired A/B, 10 reps | **+1.874** | 100 % |
| **C** padded-KV + boolean-mask SDPA form | stock model with *only* its decode attention form replaced by the block's (full-capacity KV + `arange(cap) <= offset` mask), paired vs stock, 10 reps | **+0.786** | 42 % |
| **E** seams-only arm (fused norm/RoPE wrappers, compiled blocks off) | `ENGINETAILOR_FUSION_BLOCKS=0` runner, paired vs stock, 10 reps | **+0.919** | 49 % |
| **B** compiled block on top of the seams-only arm | D − E | +0.955 | 51 % |
| B excluding the attention form | B − C | +0.169 | 9 % |
| **G** generator `state()` eval | candidate `generate_tokens` vs the same loop without `mx.async_eval(*state())`, paired, tokens identical | +0.166 | 9 % |
| **W** seam wrapper dispatch | op-level: 112 norm + 56 rope calls/token through the candidate wrappers vs stock modules, build+exec | +0.228 | 12 % |

Per tier, the same ladder: at 1024 D 1.062 / C 0.325 (31 %) / E 0.765 (72 %) /
B 0.298; at 4096 D 1.105 / C 0.192 (17 %) / E 0.777 (70 %) / B 0.328. The
attention form is therefore a **long-context** consumer (it grows with KV
length), while the seam/session host path is a roughly constant ~0.8 ms/token
that dominates at 1K/4K.

Of E's 0.919 ms, only 0.394 is attributed inside this diagnostic (W 0.228 +
G 0.166); ~0.53 ms/token of the seams-only arm remains unattributed (its forward
is the accepted eager block, so it is host-path overhead the probe could not
place on one seam).

## 4. Padded-KV capacity vs exact-length SDPA, 16384

Isolated `mx.fast.scaled_dot_product_attention`, ET shapes (16 q / 8 kv heads,
head_dim 128, bf16), 20 reps, median per call (×28 = per token):

| case | ms/call | delta vs stock form | ×28 ms/token |
|---|---:|---:|---:|
| live-length view, mask=None (stock form) | 0.6249 | — | — |
| live-length contiguous, mask=None | 0.6445 | +0.0196 | +0.55 |
| padded 16640, mask=None | 0.6859 | +0.0610 | +1.71 |
| live-length view + boolean mask | 0.7653 | +0.1404 | +3.93 |
| padded 16640 + block's boolean mask | 0.7398 | +0.1149 | +3.22 |

Pure padding (16640 vs 16385 keys, +1.6 % bytes) costs +2.6 % of the call; the
boolean mask costs +18–22 %. The compiled-block per-layer probe (50 reps,
synthetic one-layer decode at 16385 live / 16640 capacity) agrees in sign —
mask +0.088, KV `slice_update` +0.170, full attention form +0.235, exact-capacity
vs padded −0.028 ms/layer — but its absolute deltas overstate the real model by
~1.7× (residual ×28 = +3.18 vs the measured +1.87), so it is used only for
sign/ratio, never for the headline.

## 5. Conclusion (required naming)

**No single consumer carries ≥50 % of the paired 16384 residual.** The largest
*isolated* consumer is the padded-KV boolean-mask SDPA form at +0.786 ms/token
(42 %) — the compiled block cannot call the stock mask-free, live-length
attention because its capacity is a static compile-time shape, so it must attend
over the padded buffer with an explicit mask. The other half is the candidate's
session/seam host path (seams-only arm +0.919 ms, 49 %, of which the generator's
`state()` eval is 0.166 and the seam wrappers 0.228). Per the task's own rule
(no consumer ≥50 % ⇒ falsified/inconclusive) this diagnostic does not admit a
single-consumer attribution, and the verdict is STOP.

Lever recommendation if this direction is reopened — bundle two changes, since
neither alone clears the bar:

1. **Decode attention with a runtime length** (tiled / online-softmax over the
   live prefix, or a custom Metal decode-attention kernel taking `kv_len` as a
   graph argument). Removes the boolean mask and the padded read for the 26
   well-populated tiles and keeps one trace per model: worth up to ~0.79
   ms/token at 16K (2.9 % of 16K TPOT), ~0 at 1K/4K.
2. **Seam/session host path**: hoist `float(self.base/scale/eps)` and the
   `x[..., :dims]` slice out of the per-call rope/norm wrappers, and drop the
   `mx.async_eval(step, *state())` cache-state eval (the lookahead does not need
   it): worth ~0.39 ms/token at every tier (3.5 % at 1K).

Even recovering the entire residual (1.87 ms/token at 16K, 1.06–1.11 ms at
1K/4K) lands the candidate *at* the stock-MLX floor (ratio 1.00) and no better,
which is the second reason the direction stops rather than opens a new
campaign cell.

## 6. Limits and deviations

- The registered `bench_context` was not run (dispatch noise budget); the
  primary metric above is the diagnostic's same-process paired medians
  (fusion 57.177 vs stock 53.119 ms suite sum), not the registered 10-block
  bench, so `win_bar_met` is false on measurement scope alone.
- Ablations are timing-only and numerically not equivalent to the shipped path
  (the form arm and the blocks-off arm change the attention form / seam
  wrappers); token streams were checked where equality is expected.
- The `async_schedule` phase includes Metal queue backpressure at 16K; treat the
  four-phase split as wall-clock bookkeeping, not GPU-busy time.
- Deviation: the contract asks for the measurement to be taken at
  `HEAD = a2395d49` with the candidate uncommitted. The probe ran there; the
  exact measured blob was then committed unchanged (same sha256) so the handoff
  can bind a candidate commit. Bytes measured = bytes committed.

TASK-DONE m1pro-residual-gap-16k

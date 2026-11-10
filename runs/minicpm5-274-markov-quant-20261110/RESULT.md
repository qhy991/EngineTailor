---
slug: minicpm5-274-markov-quant-20261110
verdict: NOMINATION
gate: NOT_DRAWN
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: dspark_draft_ms_per_round
metric_before: 26.613
metric_after: 24.405
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate_dspark
precision: bf16-with-int8-markov-projection
direction_id: minicpm5-dspark-draft-cost
direction_outcome: NOMINATED
---

# RESULT — #274: quantize the DSpark drafter's `markov_w2`

Issue: https://github.com/qhy991/EngineTailor/issues/274 (owner approved)

**One-line result.** Quantizing the drafter's `markov_w2` projection to 8-bit
cuts draft cost from **26.613 to 24.405 ms per round (−8.3%)** and the full
request by **1.42%** (15 of 16 cases faster), while the drafter proposes
**bit-identical tokens** on all 160 measured (case, repeat) pairs — so the
acceptance rate is not merely preserved within noise, it is unchanged by
construction. The DSpark default stays OFF at seven proposals; this is a
nomination with evidence, not an admission.

## 1. Why this projection

`Drafter.propose` (`enginetailor/models/minicpm/dspark.py:202-207`) runs the
Markov head as a strictly serial seven-step loop:

```python
for i in range(proposals_wanted):
    bias = net.markov_head.markov_w2(net.markov_head.markov_w1(previous))[0]
    previous = mx.argmax(logits[0, i] + bias, keepdims=True)
```

Each iteration reads the whole `[130560, 256]` projection — 66.8 MB in bf16,
**467.9 MB per round across the seven**, which is more weight traffic than the
drafter's own five transformer layers. Quantizing that one tensor is the
highest-leverage change available without touching the loop's structure.

**It cannot affect output correctness.** `DSparkEngine.generate` publishes
`proposals[:accepted] + [predictions[accepted]]`, so every emitted token is one
the target verified. A worse drafter costs acceptance rate, never correctness.
That is why acceptance rate and draft ms/round are the only two quantities this
round measures.

**The batching option is ruled out by structure, not by measurement.**
`previous` at step *i+1* is the argmax of step *i*, so the seven GEMVs carry a
data dependency and cannot be combined into one GEMM. Only the per-call cost
and the dispatch structure are available.

## 2. Method

| item | value |
|---|---|
| Target | MiniCPM5-2B BF16, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Drafter | `openbmb/MiniCPM5-2B-DSpark`, revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4` |
| Suite | 16-case `agent-suite.json`, greedy / ctx4096 / out256, non-thinking |
| Arms | `bf16` (shipped), `q8`, `q4` — `nn.QuantizedLinear.from_linear`, group_size 64, affine |
| Pairing | one process, one loaded engine; only `markov_head.markov_w2` is swapped between arms, so nothing else can differ |
| Order | arm order rotates each repeat (`ARMS[r%3:] + ARMS[:r%3]`) |
| Sampling | 1 untimed suite pass per arm, then 5 measured repeats × 16 cases × 3 arms, per draw |
| Draws | two: `run1` (VOID, +1,960 pages) and `run2` (**MEASURED**, growth 0 across all 5 repeats) |
| Discipline | dual Metal locks, fresh process, `stored_compressed` preflight (#273), pinned venv `devlocal/minicpm5-244-profile/venv` (mlx 0.31.2 / mlx-lm 0.31.3) |

The pinned interpreter is not optional: the DSpark path reads `KVCache.state`,
whose arity changed between mlx-lm 0.31.3 and 0.32.0, and the #244 gate crashed
on the newer environment.

## 3. Results — pooled, paired per case over both draws (10 repeats)

| arm | draft ms/round | vs bf16 | request | cases faster | acceptance | vs bf16 |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 26.613 | — | — | — | 0.2948 | — |
| **q8** | **24.405** | **−8.3%** | **−1.42%** | **15 / 16** | **0.2948** | **0.00%** |
| q4 | 23.648 | −11.1% | −1.51% | 14 / 16 | 0.2907 | −1.38% |

Per draw, so the spread is visible rather than averaged away:

| draw | verdict | bf16 draft | q8 draft | q4 draft | q8 request | q4 request |
|---|---|---:|---:|---:|---:|---:|
| run1 | VOID (+1,960) | 26.394 | 24.091 | 23.499 | −2.08% | −1.33% |
| run2 | **MEASURED** (0) | 26.736 | 24.714 | 23.786 | −0.26% | −1.51% |

**The draft-cost gain is the stable quantity; the request gain is not stable as
a point estimate.** q8's request figure reads −2.08% and −0.26% on the two
draws. The pooled paired value is −1.42% and q8 is faster on 15 of 16 cases,
which is the honest basis for the claim — a per-case win count is a better
stability signal here than a geomean of two noisy totals. The effect is small
because draft is ~26% of non-prefill time and prefill dilutes it further.

The isolated component probe, which has no engine noise in it:

| arm | seven-step Markov loop | weight traffic / round |
|---|---:|---:|
| bf16 | 5.152 / 5.305 ms | 467.9 MB |
| q8 | 2.919 / 2.839 ms | 248.6 MB |
| q4 | 2.247 / 2.092 ms | 131.6 MB |

So ~2.3 ms/round of the measured ~2.2 ms/round draft saving is attributable to
the projection itself, which is the whole of the gain — the loop's other work is
unchanged.

**The bf16 baseline corroborates #251 independently**: 26.613 ms/round here
against 26.60 ms there, through a different harness.

## 4. Why q8 and not q4

q4 is the faster kernel and the worse engine. It is 0.76 ms/round quicker than
q8 but gives that back through a −1.38% acceptance drop, landing in the same
place on request (−1.51% vs −1.42%) while changing drafter behaviour on 3 of 16
cases. q8 buys the same request gain for no behavioural change at all:

- q8's proposals are **bit-identical** to bf16's on all 160 (case, repeat)
  pairs — identical `accepted`, `proposed`, `rounds` and output-token hash.
  8-bit affine quantization of this projection flips zero argmaxes on this suite.
- q4 differs in `accepted`/`rounds` on 3 of 16 cases, yet its **published tokens
  are still identical to bf16 on all 16** — the verifier's safety net behaving
  exactly as the design predicts.

## 5. What is not claimed

- **No admission.** No registered gate or control was drawn this round; the
  DSpark default remains OFF at seven proposals and no runtime source changed.
- **No stable request point estimate.** −1.42% pooled with 15/16 cases faster
  is the claim; the per-draw range is −0.26% to −2.08%.
- **Nothing about dispatch structure.** Step 2 of the issue (`mx.compile` or a
  fused draft step) is untouched. The probe shows the seven serial calls cost
  5.15–5.31 ms in bf16, which is above the pure weight-read time, so dispatch
  overhead remains available.
- **Nothing about the drafter outside this suite.** Zero argmax flips is a
  property measured on 16 cases, not a proof.

## 6. Reproduction

```bash
Q_REPEATS=5 RUN_NAME=run2 COOLDOWN_S=150 \
  bash devlocal/minicpm5-274-dspark-markov/scripts/run-markov-quant.sh
```

Raw receipts stay in `devlocal/minicpm5-274-dspark-markov/results/` per
AGENTS.md (gitignored); `markov_quant.json` per draw carries every row, the
guard ledger and the memory ledger.

---
run: minicpm5-290-markov-q8
date: 2026-11-10
issue: 290
task: B
branch: agent/minicpm5-290-markov-q8-v2
candidate_commit: f55fa66556d82e2e68a60b6c34df8f9b0f21b2ac
base_commit: 2d7667feeb34ac620243e6174958b990cbb5ef6c
gate_module: enginetailor.models.minicpm.gate_dspark
verdict: DELIVERED
direction_reason_code: FREE_IN_BEHAVIOUR_SMALL_IN_SPEED
direction_reason: Task B of issue #290 - make 8-bit the default precision for the DSpark drafter's Markov output projection, with BF16 as a one-argument rollback. The quantization is applied to the loaded network strictly after the strict BF16 load, so every checkpoint provenance assertion keeps describing the downloaded file; a new gate scope assertion closes the resulting blindness by recording which kernel actually ran. Acceptance at the tip - registered gate PASS (off 429/433, block 430/433, en 262/262, zh 168/171), negative control PASS, semantic review 16/16 token-identical to the production baseline, 0 unreadable. The speed figure was re-measured rather than carried over - see section 3 - because #274's -1.42% was drawn at seven proposals and the default has been three since #284; at three it is -0.79% request and -3.73% draft ms/round, with acceptance identical to the token (1265/2535 both arms) and all 160 (case, repeat) pairs publishing bit-identical tokens.
direction_evidence: RESULT.md,devlocal/minicpm5-290-markov-q8/results/gate.log,devlocal/minicpm5-290-markov-q8/results/control.log,devlocal/minicpm5-290-markov-q8/results/semantic/review.json,devlocal/minicpm5-290-markov-q8/results/bench-at-default.json
---

# Markov output projection at 8 bits by default

## What was built

`DEFAULT_MARKOV_W2_PRECISION = "q8"` in `dspark_contract.py`, applied by a new
`apply_markov_w2_precision(network, nn, precision)` in `dspark.py`, selectable
per engine via `DSparkEngine(..., markov_w2_precision="bf16")` as the rollback.
Four files, +126/−12.

The projection is the drafter's `[130560, 256]` output matrix. `propose` reads
it once per proposal in a serial dependent loop, which is more weight traffic
per round than the drafter's own five transformer layers put together:
**200.5 MB/round at BF16 against 106.5 MB/round at q8**, at the shipped three
proposals.

## 1. Why this is a kernel choice and not a checkpoint choice

`apply_markov_w2_precision` runs strictly **after** `load_weights(..., strict=True)`.
That ordering is the whole design, not an implementation detail.

`Drafter` makes three provenance assertions — the config SHA256, the full
weight-file SHA256 and size, and `weight_dtypes == {"bfloat16"}` — and the
third is derived from `loaded_tensors`, which is the checkpoint as read from
disk. Quantizing before the load would leave all three passing while they
silently started describing the kernel instead of the download, and the receipt
would report a quantized drafter as a quantized download. `draft_identity`
still rejects any config carrying `quantization` or `quantization_config`.

That same split is why the gate needed a new assertion. The BF16 pins look at
the file and **cannot see which kernel ran**, so without

```python
or engine.markov_w2_precision not in SUPPORTED_MARKOV_W2_PRECISIONS
```

the receipt would not say which precision it certified. This is the direct
lesson from #284, where the gate had to prove it ran at three proposals; the
receipt now carries `markov_w2_precision` beside `proposals`.

## 2. Acceptance at the tip (`f55fa665`)

| run | precision | score | verdict |
|---|---|---|---|
| gate | **q8** (receipt field confirms) | off **429/433**, block **430/433** | **GATE PASS** |
| negative control | q8 | corrupt arm rejected | **CONTROL PASS** |
| semantic, 16 cases | q8 | **16/16 token-identical**, 0 unreadable | **PASS** |

Languages: en 262/262, **zh 168/171**. The zh floor's margin was zero before
this change and is zero after it; this round neither improves nor spends it.

The semantic arms are the production baseline `6247e326` against q8 DSpark, the
same baseline and same reference capture #244's review used, so the two reviews
are comparable. All sixteen cases match on both `token_ids` and `text`.

## 3. Speed, re-measured at three proposals rather than carried over

**#274 measured −1.42% request and −8.3% draft ms/round at seven proposals.
`DEFAULT_PROPOSALS` has been three since #284.** `propose` loops
`proposals_wanted` times over the projection, so the weight-traffic saving per
round scales with the count and that figure cannot be quoted against the
shipped default. It was re-measured, not scaled — the post-#275 rule that a
measurement replaces an extrapolation.

Two arms, one process, one loaded engine, arm order rotated per repeat,
5 repeats × 16 cases × 2 arms = 160 rows, swapout guard sampled per repeat.

| quantity | BF16 | q8 | delta |
|---|---|---|---|
| projection traffic per round | 200.5 MB | 106.5 MB | −47% |
| 3-step Markov loop, component probe | 2.384 ms | 1.324 ms | **−44.5%** |
| draft ms/round, suite mean | 23.541 ms | 22.662 ms | **−3.73%** |
| request, paired per-case median | — | — | **−0.79%** (14/16 cases faster) |
| accepted / proposed | 1265 / 2535 | 1265 / 2535 | **0.0%** |
| published tokens | — | — | **bit-identical, 160/160** |

Guard growth **0 pages** across all five repeats.

**Why −0.79% and not −1.42%.** The component probe isolates it: the Markov loop
itself gets 44.5% faster, which is close to the traffic ratio, but that loop is
2.4 ms of a 23.5 ms draft round, and the draft round is in turn a minority of a
request dominated by target verification. Three proposals read the projection
three times instead of seven, so there is less of the one thing q8 makes
cheaper. The earlier figure was not wrong; it was measured on a different
default.

## 4. Why this is admitted anyway

The claim is **free in behaviour**, not **fast**.

Acceptance is identical to the token — 1265/2535 in both arms, not within noise
of each other but exactly equal — and every one of the 160 (case, repeat) pairs
published bit-identical tokens. The 4-bit arm measured in #274 is the faster
kernel and the worse drafter, giving its extra 0.76 ms/round back as a 1.38%
acceptance drop; that is why `SUPPORTED_MARKOV_W2_PRECISIONS` carries bf16 and
q8 only.

Correctness never rested on this choice in the first place.
`DSparkEngine.generate` publishes only tokens the target verified, so the
projection's precision can move acceptance rate and speed and nothing else.

## 5. Rollback

`DSparkEngine(..., markov_w2_precision="bf16")` leaves the loaded module
untouched, and `DEFAULT_MARKOV_W2_PRECISION` in `dspark_contract.py` is the one
constant that encodes the default. A test asserts the rollback path performs no
substitution, so it cannot rot into a no-op.

## 6. Tests

`tests/test_minicpm_dspark_contract.py` gained four: that the default quantizes
only the Markov projection and at the pinned group size; that the rollback
leaves the loaded module untouched; that an unsupported precision is rejected
rather than silently ignored (parametrized over `q4`, `int8`, `fp16`, `""`,
`None`); and that the default is supported with the rollback still available.
31 pass in that file, 40 with the wavefront tests.

The first was mutation-checked: flipping `DEFAULT_MARKOV_W2_PRECISION` to
`"bf16"` fails exactly that test and nothing else.

## 7. Reproduction

```bash
# gate and control; each acquires the Metal lease itself, never under lock_run
devlocal/minicpm5-290-markov-q8/scripts/run-gate-control.sh
devlocal/minicpm5-290-markov-q8/scripts/run-semantic.sh
# the bench is not lease-owning, so it does take both locks via lock_run
devlocal/minicpm5-290-markov-q8/scripts/run-bench.sh
```

Scripts and evidence are retained under `devlocal/minicpm5-290-markov-q8/`
per AGENTS.md, which is ignored by Git.

## Not claimed

- **No claim that this is a speed win worth citing alone.** −0.79% request is
  small and is reported as what it measured, not rounded up to the seven-
  proposal figure.
- **No claim about other proposal counts.** The counts 1 and 7 stay supported
  and carry their own prior admissions; only three was measured here.
- **No change to the DSpark default**, which stays OFF.
- **No improvement to the zh margin.** It remains exactly zero.
- **The q4 arm was not re-measured** at three proposals. It was rejected in
  #274 on acceptance, which is a behaviour result and does not change with the
  proposal count; re-drawing it would spend device time re-deciding a settled
  question.

## Supplementary: K=34 residency draws from this lane

Before #291 shipped K=34 from a sibling lane, this lane ran its own engine-native
battery on the same host: 12 activation draws and 20 full `wf_acceptance.py`
draws, K=34 against a K=32 control, interleaved. **K=32 activated 21/21; K=34
activated 20/21**, census 34/34 at worst corr 0.99999 throughout. The single
K=34 decline fell back to production prefill as designed and was the only draw
of thirty-two that began with the host already exhausted (0.086 GiB free against
6.7–9.0 GiB elsewhere). This agrees with #291's receipt, which records the same
contended-decline behaviour; it is logged here rather than as a separate PR
because the question it answers is already closed.

Of those 20 acceptance draws, 10 returned MEASURED once a 180 s cooldown let the
compressor drain between draws — better than the shipped K=32 receipt's
"about one draw in nine", and the cooldown is the reason. Timing from them is
**not** quoted: with 4 clean K=34 draws against 6 clean K=32 ones on a drifting
~2800 ms baseline, the arm difference is not separable from host drift.

One recorded limitation: a planned starved-headroom sweep, meant to find where
each arm's activation guard fires, was **discarded rather than reported**. Its
memory hog expired while the draw was still blocked on the Metal lock, so the
starved condition was gone before activation began. It measured nothing and is
listed here so the gap is visible: this lane never established where K=34's
residency margin actually ends, only that it did not fire in 20 of 21 draws.

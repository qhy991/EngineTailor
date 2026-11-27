---
id:          speculative-acceptance-beats-the-bandwidth-wall
op:          decode.speculative-verification
technique:   speculative-decoding
bottleneck:  memory-bandwidth
hardware:    applegpu_g16p (Apple M4, 16 GiB unified, MLX 0.31.2, Metal)
regime:      decode, B=1, greedy, 16-case agent suite, context<=4096, output<=256
verdict:     CONDITIONAL
effect:      at three proposals (verification width 4) decode falls 52.52 -> 33.01 ms per decoded token (median of 8 clean repeats, IQR 0.65) = -24.4% suite request against the registered dspark-off arm, worst repeat -23.3%, with 128 of 128 case-repeats token-identical to BF16 M=1 greedy; the shipped seven-proposal width is no faster at request level and diverges on 4 of 16 cases
evidence:    8 repeats x 16 cases x 4 arms, interleaved with order reversed on odd repeats, vm_stat sampled around every arm-repeat, Swapouts delta 0 across all 64; acceptance identical to three decimals in every arm-repeat and reproducing the registered bench's 2.063 at seven proposals
source:      runs/minicpm5-244-dspark-width-20261109
date:        2026-11-09
transfer: applegpu_g17d/Inkling-2-Mini MLX 0.32.4 2026-11-24 HELD (once the verify was exact, depth-2 DSpark at 1.74-2.06 tokens/cycle beat the step in every judge cell, trial 26 503.12 s vs 598.72 s; the width<=4 exactness sub-claim FAILED-TO-HOLD: the target disagreed with itself at width 2; see exact-speculative-verify-per-row-kernel-identity)
model-scope: dense-transformer, gqa, speculative-draft-head
preconditions: decode is bandwidth-bound at M=1 and already near the achievable DRAM rate (measure achieved GB/s against a calibrated roofline first, chaining ops inside one eval); a trained drafter exists; greedy decoding, so exactness is checkable by token equality; the target can be evaluated at several row widths
failure-modes: pricing the round in bytes instead of measured time; assuming the drafter's file size is its round cost; assuming the maximum proposal count is the optimal one; comparing total_ms/decoded across arms; batching verification without checking the target agrees with itself at that width; combining an M-scoped quantization lane with multi-row verification
code: enginetailor/models/minicpm/dspark.py:Drafter.propose,Drafter.forward_block,DSparkEngine.generate; enginetailor/models/minicpm/engine.py:Session.verify_top1,Session._decode_pipelined,Engine.__init__; enginetailor/models/minicpm/candidate.py:m_scoped_projection
---

## Why speculation is the lever when the roofline is already met

On this target decode read **4,498,739,200 B** of BF16 weights per step against
a measured **94.2 GB/s** streaming rate, and the shipped lane ran at **92.5% of
it**. Isolated decode GEMVs summed to 99.0% of streaming. There was no rate
left to win, and every remaining idea that made decode faster had to make it
read fewer bytes *per emitted token*.

Speculation is the only lever in that family that does not change precision. It
spends one draft round plus one multi-row verification and publishes
`accepted + 1` tokens, so the per-token byte cost falls with acceptance while
arithmetic stays exact — in principle. The three mechanisms below are what
"in principle" cost on real hardware.

## Mechanism 1: verification width ≤ 4 preserves bit-exactness; width 8 does not

Greedy speculative decoding is supposed to be token-identical to greedy
decoding. The accept rule guarantees it *given one premise*: the implementation
keeps a proposal only when the target's own row predicts the same token, so
every published token is one the target chose.

The premise is that the target is **one function**. It is not. Take the drafter
out entirely, run one greedy trajectory, feed it back at different row widths
and compare:

| verification width | exact cases (no quantization lane) |
|---:|---|
| 1 | **16/16** |
| 2 | **16/16** |
| 4 | **16/16** |
| 8 | 12/16 |

The four cases that diverge at width 8 are **exactly** the four the full
speculative comparison diverged on, with zero proposals in the loop. Row width
reproduces the entire divergence by itself.

Note the shape of the break. Widths 2 and 4 are bit-identical to one-row
decoding, so this is not "batching changes the reduction order" in a way that
grows with M. Something in the M=8 path differs from the M=2 and M=4 paths,
which points at a kernel or tiling switch near the top of that range. **Identify
the width where your target stops agreeing with itself before you choose a block
size.** It is one cheap probe — one engine, one trajectory, two feed patterns —
and it is the difference between an exact lever and an unauditable one.

The divergences are not cosmetic, and they are not a quality argument in either
direction. Of four, two were wording-level and two were substantive; both
substantive ones happened to favour the batched path (it supplied a valid
counterexample where the sequential path supplied an invalid one, and it obeyed
a field the sequential path dropped). With n = 2 that is a coin flip at
near-ties. Report it as "the two paths differ", not as a quality win.

## Mechanism 2: the optimal proposal count is not the maximum proposal count

The intuition is that more proposals per round means more accepted tokens per
round means fewer rounds. The first two links hold and the third does not pay,
because the round gets more expensive at the same time.

Medians over 8 clean repeats, decode ms per decoded token:

| width | accepted/round | draft/round | verify/round | round ms | tokens/round | ms/token |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000 | 0.00 | 52.52 | 52.52 | 1.000 | 52.52 |
| 2 | 0.725 | 21.02 | 56.96 | 77.98 | 1.709 | 45.63 |
| **4** | 1.497 | 22.96 | 58.62 | **81.58** | 2.467 | **33.06** |
| 8 | 2.063 | 26.54 | 73.53 | **100.07** | 3.014 | 33.20 |

Width 8 accepts **1.38×** more per round and pays **1.23×** more per round. The
extra rows very nearly cost what they return, and at request level the narrow
width is **faster** (−24.4% versus −22.5% against the same baseline), while
being the only one of the two that is bit-exact.

Break-even stated as accepted-per-round, against the one-row step:

| width | round cost in steps | break-even a | measured a | margin |
|---:|---:|---:|---:|---:|
| 2 | 1.485 | 0.485 | 0.725 | 1.50× |
| **4** | **1.553** | **0.553** | **1.497** | **2.71×** |
| 8 | 1.905 | 0.905 | 2.063 | 2.28× |

Sweep the proposal count. The curve is flat near its optimum and the optimum is
not at the end, so a configuration chosen as "the most the drafter offers" is
likely to be both slower and less exact than one chosen by measurement.

### Price the round in measured time, not in bytes

The byte model got the ranking right and the margin badly wrong. Counted in
bytes the width-8 round is 1.476 decode steps, implying break-even at
a ≥ 0.476 and −51.8% per token at the measured acceptance. **Measured was
−27.8%**, because both speculative lanes run below the rate their byte counts
assume: verification +43% over its byte prediction, drafting +54%. In measured
time the same round costs **1.905 steps** and break-even is **a ≥ 0.905** — and
that criterion, unlike the byte one, correctly predicts the sign of every
individual case, including the four that are net *losers* under speculation.

Two byte-accounting traps worth naming, because both were hit:

1. **A drafter's file size is not its round cost.** This drafter has no output
   head: its forward ends in the *shared* target `lm_head`, 534.8 MB over seven
   rows, which is in the target's file and not the drafter's.
2. **Proposals are not free picks from one logit set.** Each proposal applied a
   `[vocab, 256]` Markov projection, 66.8 MB each, so seven proposals cost
   467.9 MB — more than the drafter body. They are also a *sequential dependent*
   loop, seven serialized dispatches rather than one streamed read, which is
   most of that lane's 54% overrun. Drafting was 26.5% of all non-prefill time.

## Mechanism 3: an M-scoped quantization lane and speculative verification are mutually exclusive

This target shipped a weight-only int8 gate lane scoped to one row
(`weight-only-w8-scoped-by-m-metal`), dispatched on the traced shape:

```python
if quant is not None and x.ndim >= 2 and x.shape[1] == 1:
    return mx.quantized_matmul(...)   # affine int8 group-64
return fallback(x, weight)            # BF16
```

That guard makes the lane **structurally unreachable at M ≥ 2**. A multi-row
verifier is therefore running different arithmetic from an M=1 decoder for
reasons that have nothing to do with reduction order, and no choice of block
size fixes it. Measured: at int8 on, verification widths 2 and 4 lose exactly
the three cases where the int8 lane and BF16 disagree with each other, on top of
the width effect.

**So exactness must name its reference.** Against canonical BF16 M=1 greedy,
width ≤ 4 with the lane off is exact. Against the *shipped default*, which
includes the lane, **no** speculative width is exact. The two accepted
optimizations are incompatible as built, and the cost of running speculation is
giving the lane up (and, on this engine, also giving up pipelined decode,
because the tapped target forces it off).

A diagnostic consequence worth keeping: because the lane is unreachable at
M ≥ 2, turning it off changed the speculative arm **not at all** — bit-identical
on all 16 cases, same round and acceptance counts — while changing the
sequential baseline on 3 of 16. That makes the switch a clean one-variable
control, and it is how the two mechanisms were separated. It also establishes,
separately, that this admitted lane is not output-equivalent on this workload;
it was admitted on a reconstruction-RMS budget and a paired timing bench, never
on token equality.

The obvious repair — widen the guard to `x.shape[1] <= 4` — would also cut
verification bytes by about 9%. It is exact only if the quantized matmul is
row-wise identical at M=4 and M=1, which is precisely the assumption that just
failed for BF16 between M=4 and M=8. Measure it; do not assume it.

## Measurement discipline this direction required

Three protocol errors were made and caught here; each is cheap to avoid.

1. **Timing one op per device submit.** The first roofline probe reported decode
   GEMVs at 25–48 GB/s. That was the 0.191 ms command-buffer round trip, not the
   kernel. Chain dependent ops inside one eval and take the slope over chain
   length.
2. **Running arms in sequential blocks.** The first proposal-count scan gave each
   arm its own block, so drift landed unevenly and the last arm read 39.73
   ms/token against 33.1–33.6 in four later paired runs. Interleave the arms and
   reverse the order on alternate repeats.
3. **Mixing two statistics in one table.** Comparing `(draft+verify)/decoded`
   from one run against `total_ms/decoded` from another showed a 50-point spread
   at the same arm; both numbers were in the same files. `total_ms/decoded`
   amortizes a per-request prefill over decoded tokens, so it measures each
   case's prompt-to-answer ratio more than its speed — within one arm it spanned
   5.2× across cases on prompt shape alone, where the decode-only statistic
   spanned 2.7×.

Report **median and IQR over repeats plus the single worst repeat**, with
`vm_stat` sampled around every arm-repeat rather than around the run. Swap is
not uniform across arms: one contaminated run cost about 3.4 ms/token at one arm
while leaving another near its clean value, which a run-level sample cannot see.
Acceptance per round doubles as a free configuration fingerprint — under greedy
decoding on a fixed suite it is deterministic, so two arms reporting the same
acceptance means the parameter never reached the loop.

## Applicability

Transfers to any B=1 greedy decode path that is already near its bandwidth
roofline and has a trained drafter. Order of work: (1) confirm decode is
bandwidth-bound and measure achieved GB/s honestly; (2) find the verification
width at which the target stops agreeing with itself, with the drafter removed;
(3) sweep the proposal count and price each round in measured time, not bytes;
(4) check whether any M-scoped lane in the stack is excluded by multi-row
verification before claiming exactness against the shipped default; (5) report
dispersion over repeats with per-repeat memory accounting.

Not established here: which kernel changes behaviour between M=4 and M=8;
whether a widened quantization guard stays row-exact; any admission, since no
registered gate, control or benchmark was drawn on the narrow-width arms.

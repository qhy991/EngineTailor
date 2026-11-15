---
id: ane-offload-needs-independent-gpu-work
op: gemm.projection
technique: accelerator-offload
bottleneck: engine-contention
hardware: Apple M4 (Mac16,10) 16 GiB, Core ML CPU_AND_NE beside MLX GPU, macOS 26.5, MLX 0.32.3 / coremltools 9.0
regime: prefill, B=1; measured T from 78 to 8192 tokens across three models; decode is covered as the three priced-out fallbacks, not as an offload
verdict: CONDITIONAL
effect: same offload shape, three outcomes on one decision chain — MiniCPM5-2B wavefront engine-native prefill en -19.67% / zh -22.74% (harness kernel ceiling -24.4% / -27.2%); Clef-Flash9B W1 share 5632->8352 +3.31% at T=462-504 rising to +13.06% at T=1832-1878 (same code, gain is a function of T); Qwen3.5-4B+DLite STOP twice on the same chain — first criterion (4) with 0.000 s of dependency-independent non-MLP window against a 0.76 s ANE leg, then criterion (2)'a with 16.0 ms of longest CONTIGUOUS GPU-retained MLP against a 60 ms bar, FAIL 10/10 at weight 1.000
evidence: runs/dlite-prefill-p0-20261112/RESULT.md §B.6 ((4) = 0.000 s is structural, not noise; (2) passed at 12.707 s); runs/dlite-ane-share-p1-20261113/RESULT.md §C/§D (segments 2/5/9/17, longest contiguous 21.39 ms median n=72, retained 16.0 ms at f=0.25 = 3.7x short, 10.7 ms at f=0.50 = 5.6x short; 1296 timed windows, VOID 0); runs/dlite-prefill-step-20261113/RESULT.md (NOSYNC arm -0.276%); runs/dlite-decode-p0-20261113/RESULT.md §5.2 (round cost 3.3-5.2% e2e); runs/dlite-decode-accept-20261113/RESULT.md (acceptance ceiling 0.00%); runs/dlite-decode-tree-pricing-20261113/RESULT.md (break-even coverage does not exist in [0,1]^7); docs/ANEWeave.md §1/§2/§5d; runs/qwen-image21-round25-ane-attn-20261109/RESULT.md §6e/§6f/§8.2; runs/jev-ane-wavefront/RESULT.md (diagonal K=2 GPU/ANE wavefront on the Jev text stack, registered suite 20267.8 -> 18072.1 ms = +12.43%, gate_final PASS, default on under minicpm-ocr-env-coreml, rollback JEV_ANE_WAVEFRONT=0); runs/jev-ane-wavefront-probe/RESULT.md (probe 10.0-17.9% on all four long rows, suite -13.1%, max|dp| 0.0073)
source: issue #353 round 55, 2026-11-13 — paper-only distillation, zero device, zero source change; every number cited from an existing RESULT
date: 2026-11-13
code: enginetailor/models/jev/ane.py:Wavefront,_wavefront_forward,enabled
model-scope: Apple-silicon single-request compositions that already run, or are considering running, one Core ML program per layer beside an MLX GPU path
preconditions: the GPU keeps work in the same window that is neither upstream nor downstream of the offloaded op (dependency independence — a long window inside the dependency chain is worth zero); that GPU-retained work is ONE CONTIGUOUS submission, with no mx.eval / mx.synchronize between its submission and the predict's return; the GPU graph is submitted with mx.async_eval before the blocking predict; the offload cuts a dimension where weight volume and arithmetic shrink together; resident weights fit in physical (wired) RAM at the layer count actually shipped; per-arm swapouts recorded and a rollback arm proves switch-at-0 byte-identical
failure-modes: passing criterion (2) on a window that is entirely inside the offloaded op's dependency chain (DLite's 12.707 s of non-MLP GPU work, of which 0.000 s is usable); reading a request-total per-layer figure as if it were one contiguous window (87.6 ms total vs 21.36 ms longest segment — passes a 60 ms bar on the wrong quantity and fails on the right one); pricing an offload from a standalone probe rate without the same-Engine contention tax (0.55x here); measuring overlap with mx.eval instead of mx.async_eval and reading the serial sum as absence of hardware concurrency; quoting one length's gain as the lever's gain when it varies 4x across T; sizing residency at a sweep's first point rather than its ceiling; treating a compiled-size bound as the memory constraint when the weights land in wired memory
transfer: "MiniCPM-OCR-Jev/M1 Pro 16 GB 2026-11-01 HELD (first shipped instance of the diagonal wavefront: registered suite 20267.8 -> 18072.1 ms = +12.43%, gate_final PASS at 0.42x stock worst error, default on under minicpm-ocr-env-coreml)", "MiniCPM5-2B/M4 2026-11-02 HELD (wavefront merged #270, gate 433/433, engine-native -19.67%/-22.74%)", "Clef-Flash9B/M4 2026-11-11 HELD WITH T-DEPENDENCE (+3.31% -> +13.06%, same code; T=1000 interpolation +4.80% falsified the step hypothesis)", "Qwen3.5-4B+DLite/M4 2026-11-13 FAILED-TO-HOLD TWICE ((4) = 0.000 s dependency-independent window; then (2)'a contiguity destroyed by PREFILL_STEP=512, FAIL 10/10 at weight 1.000)", "Qwen-Image-2.1/M4 2026-11-09 FAILED-TO-HOLD for attention shapes (X1 +8.6%, X2 +16.1%, X3 +4.0%)"
supersedes: none — complements ane-offload-marginal-trade-and-engine-contention (marginal trade and contention tax), m4-blocking-ane-predict-yields-no-gpu-concurrency (submission mode), ane-resident-mlp-gain-needs-unified-memory-headroom (residency), ane-gpu-unit-pricing-shape-regime-flips (unit vs composition pricing)
---

# An ANE offload buys time only where the GPU has independent work to do in the same window

The question this recipe answers is the one that cost six parked levers and three
models to learn: **before building an ANE offload, does this workload even have
room for one?** The answer is not a property of the ANE, the model, or the op.
It is a property of **what the GPU is doing while the `predict` is in flight** —
and specifically of whether that work is *independent* and *contiguous*.

## The mechanism in one line

An offload converts GPU arithmetic into Engine arithmetic. That is only a win if the
GPU spends the freed time on **work it could not already have done** — so the payoff is

```
gain = (GPU time genuinely reclaimed) - (Engine marginal time, after the contention tax)
```

and the first term is **zero** whenever the GPU has nothing independent queued in that
window. Every negative in the ledger below is a different way of making that first term
zero or small, and no amount of ANE tuning recovers it.

## The decision chain (run it in this order; stop at the first NO)

### (2) Window length — is the candidate overlap window as long as the ANE leg?

This is the easy one, and **it passes almost everywhere.** It is also the one that
misleads, because the quantity it measures is a *total*, and the next two steps ask
about *structure*. DLite passed it twice:

| round | candidate overlap partner | window | ANE leg | (2) |
|---|---|---:|---:|---|
| prefill-P0 | all non-MLP GPU work at 8K | **12.707 s** (bar 1.0 s) | 0.76 s | PASS, easily |
| ane-share-P1 | GPU-retained MLP, 8K at f=0.25 | **10.27 s** | 0.76 s | PASS, **13.5x headroom** |

A window 13.5x the leg, and the lever still died — at the next two steps, both times.
**Never stop at (2).**

### (4) Dependency independence — is any of that window outside the offloaded op's chain?

The window must contain GPU work that is **neither upstream nor downstream** of the
op you are offloading. Otherwise the GPU cannot run it *while* waiting — it either
produced the `predict`'s input or consumes its output.

**This is where DLite's first attempt died, structurally.** In
`mlx_lm/models/qwen3_5.py`'s `DecoderLayer.__call__`:

```
r   = linear_attn/self_attn(input_layernorm(x))
h   = x + r
out = h + mlp(post_attention_layernorm(h))
```

layer *i*'s MLP eats the **same layer's** mixer output, and layer *i+1* eats layer
*i*'s `out`. So for the ANE call on layer *i*'s MLP, the quantity of non-MLP GPU work
that is neither upstream nor downstream of it is **zero**, at both granularities:

| comparison | ANE leg | usable non-MLP window | |
|---|---:|---:|---|
| whole request (pre-registered wording) | 0.76 s | **0.000 s** | FAIL |
| per layer (32 calls, equivalent) | 23.8 ms | **0.000 s** | FAIL |

`0.000 s` here is a **structural conclusion read off the call graph, not a measurement
that came out small** — which is why no probe, host, or OS version changes it. The
12.707 s that passed (2) is real GPU work; not one second of it can hide an ANE call.

### (2)'a Contiguity — is the independent window ONE submission, or N segments?

Switching the overlap partner to **the GPU's own retained MLP share** fixes
independence (the GPU computes its own columns while the ANE computes the others) —
this is Clef's `P = S - overlap` structure, and it is why prefill-P0's STOP did *not*
kill ANE column splitting. But the window must then be *contiguous*: no `mx.eval` and
no `mx.synchronize` between submitting it and the `predict` returning.

**This is where DLite's second attempt died, and it is worth reading carefully because
the total looked fine.** `enginetailor/models/qwen35_dlite/engine.py:167-171` runs
`prefill()` in `PREFILL_STEP = 512` chunks with an `mx.eval` on all cache state at each
chunk boundary. So "one layer's MLP work" in a single request is not one segment but
`calls` segments:

| case | T | segments/layer | shapes |
|---|---:|---:|---|
| 6 short cases | 78-407 | **2** | [T-1, 1] |
| documents-2048 | 2048 | **5** | [512x3, 511, 1] |
| agent-4096 | 4096 | **9** | [512x7, 511, 1] |
| agent-8192 / documents-8192 | 8192 | **17** | [512x15, 511, 1] |

Two quantities, and only one of them is the criterion's:

| quantity (documents-2048) | value | retained at f=0.25 | retained at f=0.50 |
|---|---:|---|---|
| per-layer total across the whole request | 87.6 ms | 65.7 ms -> would PASS | 43.8 ms -> FAIL |
| **longest contiguous segment** (the criterion's quantity) | **21.36 ms** | **16.02 ms -> FAIL** | **10.68 ms -> FAIL** |

Read the wrong row and the lever looks half-alive at f=0.25; read the right one and it
is out by an order of magnitude — **3.7x short at f=0.25, 5.6x short at f=0.50** on the
long cases. The criterion was pre-registered on the contiguous quantity and the judgment
followed it; the total-based table was reported *only* to show the gap.

**(2)'a FAIL on 10/10 cases, weight 1.000/1.000.** The longest contiguous segment
converges to **21.39 ms** across all long cases (median, n=72, p5 21.02 / p95 21.78) and
runs at 94.8% of the host's BF16 GEMM peak — the segment is not slow, it is *short*.
The split itself was nearly free (B vs A: +1.05% at f=0.25, +0.59% at f=0.50 at T=512),
which is exactly why contiguity is the whole story: a cheap split into a window that
cannot hide anything still buys nothing.

### R1 — is the cut direction one where weight volume shrinks with the arithmetic?

ANE effective throughput is set by **resident weight volume**, not by token count:

| weights | rows | measured rate |
|---:|---:|---:|
| 35 MB | 2816 | **6.13 TMAC/s** |
| 82 MB | 6656 | **5.36 TMAC/s** |
| 151 MB | 12288 | **3.85 TMAC/s** |

So cut **columns** (weights and arithmetic shrink together) and never **tokens** (weights
stay resident, arithmetic falls — X3 landed at 3.55 TMAC/s, the worst tier, and measured
+4.0%). And 4x the tokens buys only +6.3% rate: token count does not amortize weight traffic.

### R2 — is the marginal trade positive **after the contention tax**?

```
Engine marginal rate x share  >  GPU time reclaimed
```

With a second Core ML program already resident in the same dependency chain, the new
program runs at **0.55x its standalone rate** (1.88 -> 1.04 TMAC/s) *and* slows the
untouched neighbour by 11.3%. Standalone probe rates are not composition rates.

### R3 — does the other engine have equivalent work in that same window?

Holds for: MLP column split (GPU computes its own columns), wavefront (GPU computes
attention/GDN while ANE computes MLP). Fails for: partial attention heads (the GPU has
nothing left to run), cross-request batching (the GPU is itself the bottleneck).

### R4 — where does the critical path move once you succeed?

Once **host-serialized Engine time exceeds GPU slack**, the critical path leaves the GPU
and further offload only slows things down. X2's whole-head split is the lesson: each
moved head cost the Engine 3.46 ms and returned the GPU 1.1 ms, flat across h=4/8/16, so
every head count lost (+11.1% / +20.8% / +373%).

## Three models, one chain, three endings

| model | (2) window | (4) independence | (2)'a contiguity | R3 independent GPU work | outcome |
|---|---|---|---|---|---|
| **MiniCPM5-2B** | long enough | yes | contiguous | **yes** — GPU runs attention/GDN | **WIN** engine-native prefill **-19.67% en / -22.74% zh** (harness kernel ceiling -24.4% / -27.2%) |
| **Clef-Flash9B** | **grows with T** | yes | contiguous | yes, **but its size is a function of T** | **CONDITIONAL** +3.31% at T~480 -> **+13.06%** at T~1850, same code |
| **Qwen3.5-4B+DLite** | 12.707 s / 10.27 s, passes twice | **0.000 s** (non-MLP partner) | **16.0 ms vs 60 ms** (MLP partner) | untested — chain stopped before it | **STOP** twice, (2)'a FAIL 10/10, weight 1.000 |

The middle row is the one people misread. Clef is **structurally the same offload as
MiniCPM5's** and it works — but quoting its gain as a single number is wrong by 4x
depending on which length you measured. The mechanism is R2's shape: larger T makes the
GPU leg (attention/GDN) heavier, so there is more room to hide the `predict` behind.

**And a measurement discipline that came out of exactly this**: the first read used only
T=850 and T=1832 and announced "a 4x step at T~1024". Interpolating T=1000 gave **+4.80%**
— between both edges and above the noise floor — which **falsified the step hypothesis**.
The truth is "flat, then steep, with the rise between 1000 and 1850". Register the
prediction before measuring the middle point, so the model can be wrong.

## The six parked levers, by mechanism

These are DLite's six pre-registered rounds. They split into two groups, and the split
is the point: **three died on the offload chain above, and three died on the decode wall
that an offload was supposed to help with.** Anyone arriving at this target will reach
for group A, then fall back to group B. Both are priced.

### Group A — the ANE offload chain

| # | lever | mechanism it died of | number | evidence |
|---|---|---|---|---|
| **A1** | non-MLP GPU window as the overlap partner | **dependency independence** (chain step 4) — every non-MLP segment is up- or downstream of the layer's MLP; structural, read off the call graph | (4) = **0.000 s** vs a 0.76 s leg, after (2) passed at 12.707 s | `runs/dlite-prefill-p0-20261112/RESULT.md` §B.6 |
| **A2** | GPU-retained MLP as the overlap partner (per-layer column split) | **contiguity** (chain step 2'a) — `PREFILL_STEP=512` cuts the window into 2-17 segments | longest retained **16.0 ms** at f=0.25 vs a 60 ms bar = **3.7x short**; FAIL 10/10, weight 1.000 | `runs/dlite-ane-share-p1-20261113/RESULT.md` §C/§D |
| **A3** | raising `PREFILL_STEP` to restore A2's contiguity | **the repair itself is negative** — not insufficient gain, actively worse | weighted ΔS **+0.000%** vs a +8.35% bar; every candidate strictly slower (1024: +1.31/+3.26/+1.87/+2.00%); sync points cost only **13.8-18.5 µs** each (0.22 ms = 0.001% of S at 8K), and the NOSYNC arm removing *all* of them scored **-0.276%** with 3 of 4 cases slower | `runs/dlite-prefill-step-20261113/RESULT.md` |

A3 is the one that closes group A. The obvious fix for A2 is "make the chunks bigger",
and it was measured: the barriers are not what costs the time, so removing them does not
buy the window back. **The mechanism behind A3's negative is unknown** — only memory
pressure is excluded (the NOSYNC arm's peak was lower in all four cases).

### Group B — the decode wall the offload was meant to relieve

| # | lever | mechanism it died of | number | evidence |
|---|---|---|---|---|
| **B4** | round-cost axis (make each speculative round cheaper) | **bandwidth floor** — bytes already explain most of the round | round **120.124 ms**; 9.7480 GB/round at the in-repo anchor 89-94 GB/s (**not** M4's 120 GB/s nominal) = 103.70-109.53 ms, so bytes explain **86.3-91.2%**; recoverable above the floor = **3.3-5.2% e2e**, riding the A4 5% line — and this is the *loosest* reading (weights only, no KV) | `runs/dlite-decode-p0-20261113/RESULT.md` §5.2 |
| **B5** | acceptance axis (accept more of the draft) | **the accept rule is already maximal** — `engine.py:313-335` is longest-matching-prefix, and after the first miss a row's input token is the wrong `d[acc]`, so the target's argmax is not its own greedy continuation; no accept rule can get more | ceiling = measured = **3.4638 token/round**; A4 needs **3.9896 (+15.18%)**; ceiling gain **0.00%** | `runs/dlite-decode-accept-20261113/RESULT.md` |
| **B6** | tree / multi-candidate speculation (the new-algorithm escape from B5) | **break-even does not exist** — setting every widened position's coverage to 1.0 gives the best any coverage vector could deliver, and it is still short | measured marginal verify cost **m = 1.6391 ms/row**, CI [1.5134, 1.7686], 10/10 cases same sign; break-even needs **m < 1.3869** (draft free) or 0.5939 (serial); 0 survivors of 16384 shapes on all three pre-registered readings | `runs/dlite-decode-tree-pricing-20261113/RESULT.md` |

B5 and B6 are a matched pair: B5's PARK explicitly names "a new algorithm that prices
its own per-round verify cost" as its reopen clause, B6 is that clause being honoured,
and the answer was STOP on arithmetic alone with **zero device time**. Note also the
boundary the rounds kept: **the acceptance axis and the round-cost axis are two
different axes**, and neither PARK may be cited to close the other.

## Reopen triggers (one verifiable condition each)

| # | reopen when |
|---|---|
| **A1** | the call graph changes so that some GPU work is genuinely outside the offloaded MLP's dependency chain (cross-layer pipelining, or a second request in flight) — verified by re-measuring `max_i window_i`, **never** the non-MLP total that already passes |
| **A2** | the **longest contiguous** GPU-retained MLP segment reaches 60 ms/layer at the intended f — *and* the resulting activation peak is measured on the 8K cell (the capture already sits at 10.85 GB of a 16 GiB machine, so this is a memory question, not only a timing one) |
| **A3** | a host with more memory makes step >= 2048 and the 32K cell measurable for the first time (but ①'s failure at the 1024 step is memory-independent, so ① must pass first); or the "removing sync points makes it slower" mechanism is profiled into something addressable |
| **B4** | (a) a lever lands on target verify — 86.3% of round bytes, but it needs a numeric-path change and a 542-case qualify, so it is not P0 scale; (b) the 10.59-16.42 ms residual is profiled into a removable component (needs Metal System Trace); (c) the bandwidth anchor itself moves (different hardware, or an MLX allocation-strategy change) |
| **B5** | a drafter whose teacher-forced per-position curve converts to weighted acceptance **>= 3.9896** (or agent-4096 **>= 5.4987**) |
| **B6** | the true marginal cost at **rows > 8** comes in below **1.3869 ms/row** — the optimal shape needs 25 rows and measurement stopped at 8, so every number there is out-of-range linear extrapolation, an uncertainty larger than `m`'s own CI. Measure it by sweeping rows in {8,12,16,24,32} at fixed ctx. Even if it flips, **k>1 coverage still has to be measured** to get from "might pay" to "does pay" |

Two things that look like reopen triggers and are not: the real cost of the tree mask
(read as 0 here — if nonzero it only makes B6's STOP firmer, so it is a bill to pay on
reversal, not a path to it), and **any progress on the acceptance axis as grounds to
reopen the round-cost axis**, or the reverse.

## ANTI shapes — do not try an ANE offload on these

1. **A window inside the offloaded op's own dependency chain.** If every candidate
   segment produced the `predict`'s input or consumes its output, the window is worth
   zero no matter how many seconds it totals — A1's 12.707 s that yielded 0.000 s.
2. **A segmented GPU window.** Any phase that drains the GPU on a fixed stride
   (`PREFILL_STEP`-style chunking, per-chunk `mx.eval` on cache state) has no contiguous
   window to hide a `predict` in, *whatever* the per-request total says — A2.
3. **A phase whose barriers are not what cost the time.** Before planning to coarsen a
   chunking stride, measure the barriers: at 13.8-18.5 µs each they are 0.001% of the
   wall, and removing all of them went *negative* — A3.
4. **A cut that keeps weights resident while shedding arithmetic.** Token-wise splits put
   the ANE in its worst rate tier (3.55 vs 5.36 TMAC/s) and pay for it — X3's +4.0%.
5. **A second program in a dependency chain that already has one.** Pay the 0.55x
   contention tax and an 11.3% slowdown on the untouched neighbour before claiming anything.
6. **A GPU-bound workload with no idle window.** Batching and scheduling cannot create
   independent work that does not exist — X7's 0%.
7. **A wall that is already explained by bytes.** If a measured byte floor accounts for
   86-91% of the phase, the offload is competing for the remaining tenth — B4.

## How to use this before building

1. Capture the phase and read **two** quantities per layer, never one: the **longest
   contiguous** GPU-retained segment, and how much of the window is **outside the
   offloaded op's dependency chain**. If the engine chunks with barriers, find the
   stride first. A total that passes (2) tells you nothing until both of these pass.
2. Check R1 (cut direction), R2 (marginal trade *with* the contention tax), R3 (independent
   work in-window), R4 (where the critical path lands if you win).
3. Only then price the Engine side, and submit the GPU graph with `mx.async_eval` — a
   blocking `mx.eval` arm measures a serial sum by construction and will tell you
   concurrency does not exist when it does.
4. Carry the length dependence: if the gain moves with T, report the grid, not a number.
5. Before falling back to speculative decoding as the alternative lever, read group B:
   on this target all three of its axes were priced out, two of them without a device.

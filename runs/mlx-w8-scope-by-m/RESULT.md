---
slug: mlx-w8-scope-by-m
verdict: STOP
stop_reason: MEMORY_UNACCEPTABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none on the tip default (DEFAULT_MLX_VARIANT untouched, lane is opt-in); the lane itself costs +115.61 MB peak vs the BF16 default, which is the stop reason
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.812391
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: M-scoping works on time and fails on bytes — dispatching W8 at M=1 and BF16 at M=512 keeps the decode gain (median block B/A 0.812391 = -18.76%, five negative blocks, CV 1.1526%), restores TTFT to within noise (+7.535 / +1.408 / -6.499 ms across three independent measurements against the unscoped lane's +70.440 ms) and takes net request e2e to -18.51% / -16.87% against the unscoped -12.98%, with the gate at the anchor 126/128 and the control convicted — but peak memory is 2607.37 MB against the BF16 tip default's 2491.77 MB on the same instrument, +115.61 MB, because holding both weight sets costs 468.06 MB of packed weight against only 352.32 MB of redundant BF16 the default was already wasting.
---

# Scope W8 by M: the prescription is right about time and wrong about bytes

**One-line verdict.** Every timing condition in the win bar is met, several of
them decisively — and the lane still **STOPs on memory**. Dispatching the merged
W8 quantization on M keeps the decode win (**−18.76%**, five same-sign negative
blocks, block CV **1.1526%**), gives back essentially all of the unscoped lane's
**+70.440 ms** TTFT cost (measured deltas **+7.535 / +1.408 / −6.499 ms**, i.e.
straddling zero inside a per-arm TTFT sd of 8–10 ms), and improves net request
e2e from the unscoped **−12.98%** to **−18.51% / −16.87%**. But two weight sets
must be resident, and on this target that is **+115.61 MB of peak over the BF16
tip default** — the pre-committed `MEMORY_UNACCEPTABLE` line.

| win-bar condition | bar | measured | |
|---|---|---|---|
| gate main top-1 | ≥ 126/128 (98.4375%) | **126/128 = 98.438%** | ✅ (at the floor) |
| gate sequential B4 | ≥ 63/64 | **63/64 = 98.438%** | ✅ |
| gate split-prefill | 2/2 | **2/2** (`oracle_matches=2`) | ✅ |
| gate Paris probe | present | `"The capital of France is **Paris**."` | ✅ |
| negative control | convicted | **0/128 and 0/64** | ✅ |
| (2) median block B/A | ≤ 0.950 | **0.812391 (−18.76%)** | ✅ |
| (2) five same-sign negative blocks | yes | **yes** (worst −16.77%) | ✅ |
| (2) block CV | ≤ 3.0% | **1.1526%** (confirmation run) | ✅ |
| (3) TTFT restored to within noise | +70.440 ms removed | **+7.535 / +1.408 / −6.499 ms** | ✅ |
| (4) net request e2e | better than −12.98% | **−18.51% / −16.87%** | ✅ |
| (5) peak memory measured + attributed | reported | **2607.37 MB, attributed to the byte** | ✅ |
| **STOP: peak ≤ BF16 tip default** | ≤ 2491.77 MB | **2607.37 MB (+115.61)** | ❌ **STOP** |

---

## 1. Step 1 MEMORY — what the archive already knew

- `recipes/INDEX.md` still has no MLX weight-only recipe. The governing one is
  [`blockscaled-fp8-scope-by-M`](recipes/blockscaled-fp8-scope-by-M.md)
  (**CONDITIONAL**): weight-only/low-precision GEMM wins where the projection is
  bandwidth-bound and loses as M grows, so **scope by M rather than choose
  globally**. Its own step 1 is "microbench GEMM-only first on the exact
  projection shapes — if the kernel isn't faster at your M, stop." That is
  exactly §2 below.
- `EXPERIENCE.md:258` — `mlx-w8-confirm` **[ENABLE]**, the merged lane this task
  scopes: decode −20.41%, TTFT +30.51%, net e2e −12.98%, peak 1577.73 MB. Its
  own "what would reopen the default-ON question" names this task.
- `EXPERIENCE.md:256` — `mlx-w8-transformer-decode` [STOP/UNSTABLE], the same
  bits measured on a contended host. Read as a **measurement-surface** warning,
  not a lever ANTI: it is why §5 judges CV before ratios.
- `EXPERIENCE.md:196` — `qwen3-4b/b200/tg-weight-only-probe` [REJECTED-STOP],
  lm_head-only W8 on B200. Not applicable (different model, hardware and role
  scope), as `mlx-w8-confirm` already established.

No ANTI applies. The lever is the one the CONDITIONAL recipe prescribes.

## 2. Step 2 EVIDENCE — where the +70.440 ms actually is

Before writing the candidate, the **shape law itself** was measured on this box,
on the **real pinned snapshot weights** (all 28 layers per timed pass,
interleaved round-robin arms, per-round medians — the same instrument as
`scripts/mlx_decode_roofline_probe.py`'s discriminator, extended along M).
`evidence/m-sweep-probe.json`:

| M | BF16 (ms/forward) | W8 (ms/forward) | W8 speedup | W8 − BF16 |
|---|---|---|---|---|
| 1 | 5.4913 | 3.0425 | **1.805×** | **−2.4488** |
| 2 | 15.4730 | 4.1703 | 3.710× | −11.3027 |
| 4 | 15.9782 | 7.7474 | 2.062× | −8.2308 |
| 8 | 15.7963 | 14.9387 | 1.057× | −0.8576 |
| 16 | 14.5814 | 20.5550 | 0.709× | +5.9736 |
| 64 | 25.3789 | 35.5942 | 0.713× | +10.2153 |
| 256 | 78.1053 | 121.7353 | 0.642× | +43.6300 |
| **512** | **158.6545** | **240.2327** | **0.660×** | **+81.5782** |

Two facts decide the design:

1. **The crossover is between M=8 and M=16.** W8 wins through M=8 and loses from
   M=16 — the recipe's shape law reproduces on Metal, at a *located* crossover.
2. **The prefill penalty is entirely these six GEMMs.** Summed over the roles,
   W8 costs **+81.578 ms** at M=512 against the merged lane's measured TTFT
   regression of **+70.440 ms**. A queue-saturated microbench slightly overstates
   an in-model phase, so the honest reading is: the projection GEMMs at M=512
   account for **all** of the TTFT cost, leaving nothing material for attention,
   norms, sampling or host work.

Per-role at M=512 (the attribution the scope has to attack):

| role | shape | BF16 ms | W8 ms | Δ ms | share of the +81.578 |
|---|---|---|---|---|---|
| gate_up_fused | 512×1024 @ 1024×6144 | 57.190 | 96.338 | **+39.148** | 48.0% |
| down_proj | 512×3072 @ 3072×1024 | 33.729 | 49.619 | +15.890 | 19.5% |
| q_proj | 512×1024 @ 1024×2048 | 18.199 | 30.443 | +12.243 | 15.0% |
| o_proj | 512×2048 @ 2048×1024 | 23.658 | 31.387 | +7.729 | 9.5% |
| v_proj | 512×1024 @ 1024×1024 | 12.792 | 16.324 | +3.532 | 4.3% |
| k_proj | 512×1024 @ 1024×1024 | 13.087 | 16.123 | +3.037 | 3.7% |

The cost is spread roughly in proportion to weight bytes — **no single role can
be scoped to recover it**, which is why the candidate keeps BF16 for all six.

## 3. Step 3 HYPOTHESIS — the falsifiable claim

> Dispatching the *merged* quantization on M — quantized GEMV at M=1, the
> accepted default's BF16 arithmetic at M>1 — will (a) preserve the decode gain
> (median block B/A ≤ 0.950, five same-sign negative blocks), (b) remove
> essentially all of the +70.440 ms TTFT cost, since §2 shows that cost *is* the
> six projection GEMMs at M=512, and (c) stay net memory-positive against the
> BF16 tip default, because the packed weight set it adds (468 MB) is smaller
> than the redundant BF16 gate/up copy the accepted default already carries plus
> the 855 MB the unscoped lane was measured to save.

**(a) and (b) confirmed. (c) falsified, and that is the finding.** The default's
redundancy is 352.32 MB, not 468.06 MB, so the dual-weight lane lands 115.61 MB
*above* the default rather than below it.

## 4. Step 4 TRY — what was built

`omoe/mlx_candidate_w8_scoped.py` (new, sha256 `4cdf5ccf…0abf8`) plus **one**
additive line in `omoe/mlx_runner.py`:
`"w8-scoped": "omoe.mlx_candidate_w8_scoped",` inside
`EXTERNAL_MLX_CANDIDATE_MODULES`. `git diff --stat` = 1 file, 1 insertion, plus
the new candidate file. `DEFAULT_MLX_VARIANT` is untouched at
`omoe/mlx_runner.py:49`. `python -m omoe.smoke` → **PASS** before and after.

**The quantization is imported, not restated.** `QUANT_BITS`,
`quant_group_size()`, `QUANT_MODE`, `ATTENTION_PROJECTIONS` and the
`quantized_matmul`/`dequantize` consistency probe all come from
`omoe.mlx_candidate_w8_transformer` (sha256 `22e9f7d1…876f2`, unchanged from the
merge), so bits=8, group_size=64, affine mode and the seven quantized roles
**cannot drift**. This lane changes *when*, never *what*.

**Self-containment.** `_variant_external_public_base` returns `_variant_public()`,
so `install()` first re-installs the accepted default's substrate through the
runner's *own* calls — `_assert_order_preserving`, then `_compiled_table_rope`
and `_compiled_weight_rmsnorm` on the seam instances — and the fused gate/up
projection, before any quantization. Without that, arm B would start ~13.4%
behind the shipping default.

**The dispatch** is `int(x.shape[-2]) > W8_MAX_TOKENS_PER_FORWARD` (=1) on the
projection call: BF16 above, quantized GEMV at or below. The M>1 branch is
literally `mlx.nn.Linear.__call__`'s bias-free body (`x @ self["weight"].T`) and,
for the MLP, the runner's `x @ self._omoe_gate_up_weight.T` on the *same memoized
fused array the accepted default builds*, so the prefill is not "BF16-like", it
is the default's arithmetic.

**A dispatch bug is silent, so it is asserted at install** — `_assert_scoped_dispatch`
proves, on a real projection, that the M=512 arm is **bit-identical** to
`x @ weight.T` and that the M=1 arm returns the quantized result and *not* the
BF16 one. A lane that quietly ran BF16 on decode would report a beautiful TTFT
and no decode win; a lane that quietly ran W8 at M=512 would report the opposite.

**Residency.** Both sets stay resident (the TASK's option 1). The accepted
default carries the gate/up projection **twice** — `_fused_gate_up_mlp` memoizes
`concat(gate, up)` and never drops the halves — so this lane materializes the
same fused concat, **drops the halves** (as the merged lane does) and harvests
352.32 MB back. §7 shows that is 115.61 MB short of paying for the packed set.

## 5. The gate (acceptance authority)

```
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --candidate-variant w8-scoped \
  --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

```
stage=batch_sequential agree=63 total=64 percent=98.438 threshold=98.0 PASS
stage=split_prefill_equivalence cases=2 full_equals_incremental=2 oracle_matches=2 PASS
stage=paris expected='Paris' text="The capital of France is **Paris**." PASS
peak_memory_bytes=2607370100
GATE PASS top1=126/128 median_ms_per_token=11.762706
```

Negative control (same command + `--negative-control`): `negative_teacher_forced
agree=0 total=128` and `negative_batch agree=0 total=64` — **convicted on both**.

**Worth stating plainly: 126/128 is one step *below* the unscoped lane's 127/128,
even though this lane's prefill is BF16-exact.** It meets the anchor (≥126/128)
and it sits *at* the floor. This is not a contradiction — a more faithful prefill
produces a *different* KV/logit trajectory, and which of the ~128 argmaxes sit
near a decision boundary is not monotone in prefill fidelity. It is, however, a
reason not to treat "BF16 prefill ⇒ better quality" as proven: on this workload
it was one step worse. Anyone reopening this lane should read the quality story
as "at the anchor", not "above it".

## 6. Step 4 measurement — the paired product A/B

`flock … python -m omoe.bench_mlx_product_ab --candidate-variant w8-scoped …`
Two warmups/arm, five ABBA/BAAB blocks, 10 exact samples/arm, same process,
serial, measured **directly** under `flock`. No sidecar, no admission wait, no
host monitor.

**The primary run missed the stability bar and the contract's one confirmation
was spent.** Both runs are reported; per the noise budget the clean run is
judged and the dirty one is *not* averaged into it.

### Primary — `evidence/product-ab.json` — block CV 4.5497% ❌

| block | order | A ms/tok | B ms/tok | Δ | B/A |
|---|---|---|---|---|---|
| 0 | ABBA | 11.874008 | 9.166366 | −2.707642 | 0.771969 |
| 1 | BAAB | **10.996612** | 9.356606 | −1.640006 | **0.850863** |
| 2 | ABBA | 11.907602 | 9.217369 | −2.690232 | 0.774074 |
| 3 | BAAB | 11.929697 | 9.156493 | −2.773205 | 0.767538 |
| 4 | ABBA | 11.913682 | 9.177592 | −2.736090 | 0.770340 |

median B/A **0.771969 (−22.80%)**, all five negative, **CV 4.5497%** — over the
3.0% bar. The outlier is **arm A in block 1** reading 10.997 against 11.87–11.93
in every other block; arm B is flat at 9.156–9.357 throughout. Per-arm raw CV:
A **3.972%**, B **2.432%** — an order of magnitude above the 0.3976% solo
instrument floor, i.e. the host, not the lane.

### Confirmation — `evidence/product-ab-confirm.json` — block CV 1.1526% ✅

| block | order | A ms/tok | B ms/tok | Δ | B/A |
|---|---|---|---|---|---|
| 0 | ABBA | 15.227603 | 12.444346 | −2.783257 | 0.817223 |
| 1 | BAAB | 14.928958 | 12.424954 | −2.504004 | 0.832272 |
| 2 | ABBA | 14.952359 | 12.147160 | −2.805199 | 0.812391 |
| 3 | BAAB | 14.137701 | 11.460127 | −2.677573 | 0.810608 |
| 4 | ABBA | 13.959133 | 11.295664 | −2.663468 | 0.809195 |

- **median block B/A = 0.812391 → −18.76%** (bar ≤ 0.950) ✅
- all five **same-sign negative**; worst block −16.77% ✅
- mean 0.816338, sd 0.009409 → **block CV 1.1526%** (bar ≤ 3.0%) ✅

The confirmation ran on a *slower* host (arm A 14.884 vs 11.691 ms/token) but a
*steadier* one — which is exactly why this protocol judges the paired ratio and
not the absolutes.

**Is the decode gain "materially shrunk" against the merged −20.41%?** No. The
two runs bracket it (−22.80% and −18.76%), and the M-dispatch cannot be firing on
decode steps: `_assert_scoped_dispatch` proves at install that M=1 returns the
quantized result and not the BF16 one, and would have raised otherwise.

## 7. TTFT, decode phase and request e2e — against both references

TTFT is reported as a **median over the declared repeats with its spread**, never
as a single sample, and from **three independent measurements** — the two A/B
runs (10 samples/arm each) and the isolated per-variant memory probe (3 samples,
separate processes, `evidence/memory-*.json`).

| measurement | arm A TTFT (ms) | arm B TTFT (ms) | Δ | A sd | B sd |
|---|---|---|---|---|---|
| A/B primary (n=10) | 240.665 | 248.200 | **+7.535 (+3.13%)** | 8.119 | 10.221 |
| A/B confirmation (n=10) | 298.063 | 299.471 | **+1.408 (+0.47%)** | 13.110 | 158.415\* |
| memory probe (n=3, isolated) | 277.648 | 271.149 | **−6.499 (−2.34%)** | 2.295 | 1.432 |

\* one 799.974 ms outlier sample in arm B; the median is robust to it and the
min/max band is 277.688–799.974 (the other nine sit at 277.7–321.2).

**The three deltas straddle zero — the sign is not even stable across
instruments.** Both A/B deltas sit inside a single arm-A standard deviation
(+7.535 vs sd 8.119; +1.408 vs sd 13.110); the isolated probe puts the candidate
6.499 ms *ahead* of the default, which at its sd of 2.295 is a real reading on
that instrument and not a tie. What all three agree on is that this lane's TTFT
is the BF16 default's TTFT to within the run-to-run spread. Against the unscoped
lane's **+70.440 ms / +30.51%**, the prefill cost is not "substantially removed"
— it is **gone**. Condition (3) is met about as cleanly as this instrument can
express it.

Phase accounting, both A/B runs:

| | primary | confirmation | unscoped `w8-transformer` (merged) |
|---|---|---|---|
| TTFT | +7.535 ms (+3.13%) | +1.408 ms (+0.47%) | **+70.440 ms (+30.51%)** |
| decode phase (127 tokens) | −327.810 ms (−22.01%) | −371.324 ms (−19.60%) | −274.082 ms (−20.48%) |
| **net request e2e** | **−320.275 ms (−18.51%)** | **−369.916 ms (−16.87%)** | −203.670 ms (**−12.98%**) |

Condition (4) is met on both runs: **−18.51% and −16.87% against −12.98%**. The
merged lane's own projection — that removing the prefill penalty would move net
e2e "toward ~−17.5%" — lands between the two measurements.

## 8. Step 5 memory — measured, and attributed to the byte

Peak MLX memory for all three variants, **same instrument, same frozen workload**
(512-token prompt, 128 output tokens through `mlx_lm.generate.generate_step`),
each in **its own process** so the peaks are isolated — the paired A/B co-loads
both arms and its peak is shared, so it can attribute nothing.

The instrument is validated: this probe measures the unscoped lane at
**1577.73 MB**, the archived gate figure **to the byte**, and measures this lane
at **2607.37 MB**, which is exactly what this session's gate printed
(`peak_memory_bytes=2607370100`).

| variant | peak MB | weights MB | non-weight MB | BF16 | uint32 |
|---|---|---|---|---|---|
| BF16 tip default | **2491.77** | 1559.36 | 932.40 | 1559.10 | 0 |
| merged `w8-transformer` | **1577.73** | 794.17 | 783.56 | 353.50 | 440.40 |
| **`w8-scoped` (this lane)** | **2607.37** | 1674.97 | 932.40 | 1234.31 | 440.40 |

### The unscoped lane's saving, fully attributed

Default − unscoped = **914.04 MB** on one instrument (the TASK's 855.23 MB figure
compares against an archived default peak of 2432.96 MB measured on an earlier
build; the 58.81 MB difference is instrument, not lane). It decomposes as:

| component | MB | what it is |
|---|---|---|
| BF16 → packed | **−412.74** | the six roles' 880.80 MB BF16 replaced by 468.06 MB packed |
| redundant fused gate/up | **−352.32** | `_fused_gate_up_mlp` memoizes `concat(gate, up)` **and keeps the halves**; the W8 lane never keeps either |
| M=512 prefill transient | **−148.84** | the BF16 GEMM path's peak headroom above `mx.quantized_matmul`'s (932.40 vs 783.56 MB non-weight) |
| **total** | **−914.04** | closes to 0.14 MB |

**That is the answer to "attribute the remaining ~442 MB":** it was never one
thing. **352.32 MB** is a redundant BF16 copy the accepted default carries and
nobody had noticed, and **~90 MB** (148.84 MB here, less the 58.81 MB instrument
offset) is the BF16 prefill's larger transient — a cost the *default* pays and
the W8 lane avoids.

### Why the dual-weight lane cannot be memory-positive here

| | MB |
|---|---|
| packed weight set this lane adds | **+468.06** |
| redundant fused BF16 gate/up it harvests | **−352.32** |
| **net vs the BF16 tip default** | **+115.61** |

Non-weight peak is **identical to −0.00 MB** between this lane and the default —
both run the BF16 prefill, so they allocate the same transients. **The entire
+115.61 MB is weights, and it is arithmetic, not tuning:** the only redundancy
available to harvest is 352.32 MB and the packed set costs 468.06 MB. Keeping
one BF16 weight set (880.80 MB, in either fused or unfused form — they are the
same bytes) is what M-scoping *is*, and the packed set is fixed by the merged
configuration, which this task may not re-tune.

There is no version of "both weight sets resident" that fits under
2491.77 MB. The only levers would be dropping roles from the quantized set or
changing the group size — both explicitly forbidden, and both would be tuning to
the razor rather than engineering to it.

## 9. Step 5 JUDGE — STOP / MEMORY_UNACCEPTABLE

The pre-committed rubric is unambiguous: *"`stop_reason: MEMORY_UNACCEPTABLE` —
the scoped candidate's peak memory exceeds the BF16 tip default."* It does:
**2607.37 MB vs 2491.77 MB on one instrument, +115.61 MB (+4.64%)**, and vs the
archived 2432.96 MB it is +174.41 MB. Both comparisons exceed, so the verdict
does not depend on which default figure is used.

This is a **STOP with every other condition met**, which is worth stating
precisely, because the three other STOP reasons are all *falsified* here:

- **not** `DECODE_REGRESSED` — median block B/A 0.812391, five negative blocks.
- **not** `SCOPE_INEFFECTIVE` — the opposite: §2 shows the +70.440 ms *is* the
  six projection GEMMs at M=512, and §7 shows scoping removes it entirely. The
  `blockscaled-fp8-scope-by-M` prescription **reproduces on Metal**, with the
  crossover located between M=8 and M=16.
- **not** `UNSTABLE_PRODUCT_AB` — CV > 3.0% on the primary only; the one
  authorized confirmation came back at 1.1526%.

So the finding is not "M-scoping doesn't work". It is: **on this target,
M-scoping is a time/space trade, not a free win.** It buys 70 ms of TTFT and
~5.5 points of request e2e for 115.61 MB of peak — on a 16 GiB box whose
`max_recommended_working_set_size` is 12.71 GB. Whether that trade is worth
taking is exactly the kind of decision the razor was written to force upward,
and the numbers to take it are now on the table.

### What would reopen it — measured, not speculated

The TASK's option 2 was expected to be a loser ("dequantizing ~880 MB of weights
per request is likely to cost more than the +70.440 ms"). **It was measured and
it is not.** Same instrument, three interleaved arms at M=512
(`evidence/dequant-arm-probe.json`):

| prefill arm | ms/forward (six roles) | vs BF16 | resident cost |
|---|---|---|---|
| BF16 (this lane) | 151.165 | — | +880.80 MB |
| `mx.quantized_matmul` (unscoped lane) | 235.018 | **+83.853** | 0 |
| `x @ mx.dequantize(packed).T` | 169.772 | **+18.607** | **0** |

Dequantizing inside the prefill forward costs **+18.607 ms** and needs **no
resident BF16 copy at all** — peak would stay at the unscoped lane's
**1577.73 MB, 914 MB *below* the BF16 default**. It removes ~74% of the prefill
penalty instead of 100%, and its prefill is numerically W8 rather than BF16 (the
gate would be the unscoped lane's quality story, 127/128, not this lane's
126/128). That is the one design on this frontier that could clear the memory
razor and the timing bars together, and it is one authorized A/B away from being
known. It could not be run here: the contract authorizes exactly one primary A/B
plus one confirmation, and the confirmation was spent on the primary's CV.

Also reopening this lane: **the accepted default's redundant 352.32 MB gate/up
copy is a standalone finding.** `_fused_gate_up_mlp` memoizes `concat(gate, up)`
and never drops `gate_proj.weight` / `up_proj.weight`. Dropping the halves after
the memo is built would return 352.32 MB of peak **to the tip default itself**,
with no numerics change whatsoever — and it would move this lane's overhead from
+115.61 MB to +468.06 MB relative to a leaner default, i.e. it makes the tip
better and this lane's razor *harder*, which is the honest way round.

**Budget honored.** One primary A/B + one confirmation (spent only because the
primary's CV was 4.5497%), one positive gate, one negative control, plus the
TTFT/e2e and memory measurements the TASK requires. Every GPU command wrapped in
`flock /tmp/ane-m1pro-metal.lock`, measured directly, no sidecar, no admission
wait, no host monitor, no `quiescent_metal_measure.py`. No `pip install`. No
edits to oracle, gate, harness, bench, profile or fixtures. Evidence under
`evidence/` only; nothing written under `runs/<slug>/`; `RESULT.md` left
untracked at the worktree root per `.gitignore:9`. Wall ≈ 26 minutes
(`.task-started` 02:20:26Z → 02:45:59Z), against a ≤ 4 h budget.

## 10. Variant VERDICT docstring

`omoe/mlx_candidate_w8_scoped.py` carries its design docstring; its standing
verdict after this task:

> **VERDICT (mlx-w8-scope-by-m, 2026-07-25): STOP / MEMORY_UNACCEPTABLE,
> registered opt-in, default-OFF.** M-scoped weight-only W8 (bits, group size,
> mode and roles imported unchanged from the merged `w8-transformer` lane):
> quantized GEMV at M ≤ 1, the accepted default's BF16 arithmetic at M > 1.
> Gate PASS 126/128 = 98.438% (at the 126/128 anchor), B4 63/64, split-prefill
> 2/2, Paris, control convicted 0/128 + 0/64. Paired product A/B median block
> B/A 0.812391 (−18.76%), five negative blocks, CV 1.1526%; TTFT restored to
> within noise (+7.535 / +1.408 / −6.499 ms across three measurements vs the
> unscoped lane's +70.440 ms); net request e2e −18.51% / −16.87% vs the unscoped
> −12.98%. **Stopped on peak memory: 2607.37 MB vs the BF16 tip default's
> 2491.77 MB (+115.61 MB), because the packed set costs 468.06 MB while the only
> harvestable redundancy — the default's duplicate fused gate/up copy — is
> 352.32 MB.** `DEFAULT_MLX_VARIANT` untouched. Reopens on the measured
> dequantize-at-prefill design (+18.607 ms at M=512, zero resident cost).

## 11. Ambiguities recorded

1. **`ANE_MODEL_DIR`.** The dispatch prompt exports
   `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`. `/mnt` does not exist on
   this macOS box and this TASK targets `Qwen/Qwen3-0.6B`. Per the portable-venv
   policy ("honor TASK.md as the environment source of truth") every command here
   ran with **`ANE_MODEL_DIR` unset** and `HF_HUB_OFFLINE=1`; the gate resolved
   `revision=c1899de289a04d12100db370d81485cdf75e47ca` from the HF cache, matching
   the contract. Same resolution as `runs/mlx-w8-confirm/`.
2. **Where `RESULT.md` goes.** TASK.md §prose says "commit … `RESULT.md`", the
   machine contract says leave it **untracked** at the worktree root and never
   force-add it (`.gitignore:9` anchors `/RESULT.md`). The hard rule wins: this
   file is untracked; the commit carries the two source paths and the raw
   evidence.
3. **Which default peak is "the BF16 tip default".** The archived figure is
   2432.96 MB; this session measures 2491.77 MB on the instrument that reproduces
   the unscoped lane's archived peak to the byte. Both are reported; the verdict
   is the same against either.

## 12. Evidence

| file | what |
|---|---|
| `evidence/gate-w8-scoped.log` | positive gate — GATE PASS top1=126/128, `peak_memory_bytes=2607370100` |
| `evidence/gate-w8-scoped-negative-control.log` | control convicted 0/128 + 0/64 |
| `evidence/product-ab.json` / `.log` | primary paired A/B (20 formal samples), block CV 4.5497% |
| `evidence/product-ab-confirm.json` / `.log` | the one authorized confirmation, block CV 1.1526% — judged |
| `evidence/m-sweep-probe.json` | BF16 vs W8 on real weights across M=1…512; the crossover and the per-role M=512 attribution |
| `evidence/dequant-arm-probe.json` | the third prefill design measured: `x @ mx.dequantize(packed).T` at +18.607 ms |
| `evidence/memory-*.json` | isolated peak/resident/census for the default, the unscoped lane and this lane |
| `evidence/provenance-*.txt` | uptime / top / vm_stat around each measured run (provenance only) |

TASK-DONE mlx-w8-scope-by-m

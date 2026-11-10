---
slug: minicpm5-wf-aney-kbudget
candidate_commit: c30fee016a3d895e1bbeae96d1aa0316ed28c878
verdict: NOMINATION
gate: NOT_RUN
timing: MEASURED  # round 32, five clean draws; see section 10
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: split_prefill_ms_median_long_cells
metric_before: 2805.5
metric_after: 2081.4
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: fp16
recipe_outcomes: ane-program-can-execute-wrongly-under-identical-bytes=NEW, ane-resident-mlp-gain-needs-unified-memory-headroom=HELD
direction_id: minicpm5-252-ane-fp16-kbudget
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On the clean 37-layer set, fp16 perturbation is flat at 1.03-1.09x the reference noise floor from K=20 to K=37 with zero non-tie top-1 flips, so numerics do not cap the budget; residency does, between K=34 (fits) and K=37 (voids). K=32 delivers -24.9/-28.4% and -25.8/-27.2% across two clean runs. int8 is withdrawn: 23 of 42 programs execute incorrectly on the Neural Engine.
direction_evidence: RESULT.md
direction_reopen_trigger: An owner decision on K, then a registered gate + control + bench draw on a runtime that wires the budget.
summary: fp16 ANE MLP offload is limited by unified-memory residency, not by precision; the ruler that shows this is a reference noise floor, because the registered corpus cannot separate K=20 from K=37.
---

# #252 — the fp16 ANE wavefront's real ceiling is residency, and the registered gate cannot see it

**This is a read-only archive of a measurement round. Nothing here is an
admission.** No registered gate, control or benchmark was drawn as an
acceptance; no runtime source was changed; no default moved. The ANE wavefront
remains off. **K=32 is a recommendation awaiting the owner's decision**, not a
shipped value.

Every number below is reproduced by the scripts named in §8 from receipts that
stay in the worktree under `devlocal/minicpm5-252-ane-fp16/` per AGENTS.md. The
three tables are printed by `make_archive_tables.py` and pasted unedited, so the
report and its evidence cannot drift.

## 1. What the round was asked to settle, and what changed about the question

The round began as "does the fp16 budget pass the registered gate". It stopped
being that question when the gate turned out not to be able to answer it.

The frozen corpus is `targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle.json`
— 16 cases, 433 tokens, en 262 and zh 171 — and the rule is overall ≥98% **and**
each language ≥98%. zh needs ≥168 and the baseline scores exactly 168, so the
margin on zh is **zero**. With zero margin, a single token decides a PASS, and
the tokens available to decide it are the ones nobody should be deciding on:

| category | steps in `retrieve-zh-exception` | reference top-2 gap |
|---|---|---:|
| exact tie | 19 | **0.0** |
| exact tie | 22 | **0.0** |
| near tie | 29 | 0.375 |
| near tie | 30 | **0.25** |
| the other 29 steps | — | 0.50 … 13.94 |

Two of those four steps carry the whole question. **Step 22 is an exact tie**
(`由于` 7308 against `无法` 8585, logits equal, `mx.argmax` takes the lower
index) and it is the single token by which every ANE tier scores 431/433 against
the baseline's 430/433. **The extra point is a coin, not accuracy.** **Step 30
has a 0.25-logit margin**, and it is the single token by which K=25 fails while
every superset of K=25 passes — a non-monotonicity no precision boundary
produces.

For scale: the fp32 floor arm's own max deviation is **1.595** and the ANE
arms' is **1.3125**. Both are more than five times the margin at step 30. On
these steps the reference implementation has not itself resolved the answer to
within its own noise.

So the decision metric was replaced, on the owner's instruction, by a
**calibrated reference noise floor**: run the same MLP at strictly higher
precision (fp32 in, bf16 out) on the same engine, and measure how far
production bf16 already sits from a better answer. That is error the product
already carries. A perturbation at or below it is not a new risk.

## 2. The floor is real and its zero point is exactly zero

| arm | what it perturbs | rel-RMSE median | max abs | gate |
|---|---|---:|---:|---|
| `rerun` | nothing — same path twice | **0.000000** | **0.0000** | 430/433 |
| `pinned_split` | pinned k/v + K=2 split prefill, MLP still on GPU | **0.000000** | **0.0000** | 430/433 |
| `gpu_f32_mlp` | the MLP computed in fp32 | 0.028450 | 1.5953 | 431/433 |

`rerun` and `pinned_split` are **bit-identical on all 433 steps**. A ruler whose
zero reads zero is the precondition for trusting anything it measures, and this
one does.

The floor arm moves **5 gate tokens** and scores 431/433 (en 261/262, zh
170/171). It repairs two of the baseline's three zh mismatches and introduces
two of its own. **Raising precision changes the zh score** — which is the
clearest statement available that roughly two tokens of zh's 168/171 are bf16
noise rather than model capability. This is flagged for the owner; it is not a
finding this round acts on.

## 3. Numerics: flat at the floor from K=20 to K=37

On that scale, every fp16 budget from K=20 to K=37 sits at the floor.

Scope: `long_cases_only`, 75 steps. Ratios are against the fp32 floor arm on the same scale.

| tier | rel-RMSE median | ×floor | max abs | ×floor | bit-exact steps | flips | at ties | at non-ties | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| floor: fp32 MLP | 0.028450 | 1.00× | 1.5953 | 1.00× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| rerun | 0.000000 | 0.00× | 0.0000 | 0.00× | 75/75 | 0 | 0/2 | **0/73** | PASS 430/433 |
| pinned_split | 0.000000 | 0.00× | 0.0000 | 0.00× | 75/75 | 0 | 0/2 | **0/73** | PASS 430/433 |
| fp16 K=20 | 0.029392 | 1.03× | 1.4375 | 0.90× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| fp16 K=24 | 0.029947 | 1.05× | 1.3125 | 0.82× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| fp16 K=28 | 0.030359 | 1.07× | 1.3125 | 0.82× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| fp16 K=32 | 0.030084 | 1.06× | 1.3125 | 0.82× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| fp16 K=34 | 0.030682 | 1.08× | 1.3125 | 0.82× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |
| fp16 K=37 | 0.030989 | 1.09× | 1.3125 | 0.82× | 0/75 | 1 | 1/2 | **0/73** | PASS 431/433 |

Baseline (`full`, no ANE): 430/433. Negative control rejected in every run: True, True, True, True, True, True, True, True, True.


**Opening 17 more layers moves the median from 1.03× to 1.09× and leaves max
abs unchanged** — flat at 0.82× of the floor from K=24 onward. Every tier flips
exactly one token, always the exact tie at step 22, and **zero of 73 non-tie
steps flip in any tier**. The negative control (every oracle token shifted by
one) is rejected in all nine runs.

**Within the clean layer set, numerics do not cap the budget.** That is the
round's central result, and it is the opposite of what the gate suggested when
K=25 failed.

## 4. Residency: K=34 fits, K=37 does not

Timing protocol: 12 rounds per arm per cell, MLX cache limit 256 MiB, swapout
guard sampled throughout, a run whose guard grows is void rather than reported.

| K | en (T=2029) | zh (T=2032) | wavefront median en / zh (ms) | `full` median en / zh (ms) | `gpu_k2` en / zh | guard max growth | min free+spec | verdict |
|---:|---:|---:|---|---|---|---:|---:|---|
| 20 | −16.16% | −15.39% | 2360.1 / 2390.5 | 2815.2 / 2825.3 | +2.7% / +4.9% | **0** | 0.225 GiB | `MEASURED` |
| 24 | −20.28% | −17.64% | 2247.4 / 2322.2 | 2819.1 / 2819.5 | +3.0% / +3.3% | **0** | 0.331 GiB | `MEASURED` |
| 24 (repeat) | −20.78% | −20.80% | 2230.7 / 2230.8 | 2815.8 / 2816.7 | +2.8% / +2.9% | **0** | 0.504 GiB | `MEASURED` |
| 28 | −23.63% | −23.85% | 2139.8 / 2161.3 | 2802.1 / 2838.3 | +2.3% / +2.6% | **0** | 0.302 GiB | `MEASURED` |
| 32 | −24.89% | −28.44% | 2094.9 / 2012.3 | 2789.2 / 2812.1 | +3.4% / +2.5% | **0** | 0.323 GiB | `MEASURED` |
| 32 (repeat) | −25.81% | −27.16% | 2081.4 / 2054.6 | 2805.5 / 2820.7 | +3.0% / +2.7% | **0** | 0.437 GiB | `MEASURED` |
| 34 | −29.20% | −26.72% | 1986.0 / 2067.5 | 2805.1 / 2821.5 | +2.6% / +2.8% | **0** | 0.266 GiB | `MEASURED` |
| 37 | — | — | — | — | — | **9012** | 0.487 GiB | `VOID_SWAPOUTS` |

Guard samples per run: 20=30, 24=30, 24 (repeat)=30, 28=30, 32=30, 32 (repeat)=30, 34=30, 37=1.


**The ceiling is between K=34 and K=37.** K=34 is the largest budget measured
to fit, with guard growth 0 across 30 samples. K=37 voids on 9012 swapout
pages. Its `min free+spec` cell reads 0.487 GiB only because the run stopped at
the first sample; it is not comparable to the `MEASURED` rows.

The noise harness agrees. It allocates far less than the timing harness, yet
K=37 still pages during **program load**: `pages_boot` 24,951,052 →
`pages_after_programs` 24,953,976, **+2924 pages**, while K=20/24/28/32/34 are
identical at boot, after load and at end. There is no harness disagreement
about K=37. An earlier claim by this agent that K=37's paging was intermittent
was withdrawn on this evidence.

The `gpu_k2` control arm reads +2.3%…+3.4% in every cell (the one exception is
K=20's zh at +4.9%), and the `full` baseline reads 2789–2838 ms across seven
independent runs, a 1.8% band. Budgets are therefore comparable to each other.
The wavefront's absolute median falls monotonically with K — en 2360 → 2247 →
2231 → 2140 → 2095 / 2081 → 1986 — which is the more trustworthy sequence,
because it is not divided by a baseline that moves.

**Where ≥20% actually begins.** K=24 straddles the line: its two runs read zh
−17.64% and −20.80%. The first budget at which both cells clear 20% in every
run is **K=28**.

## 5. int8 is withdrawn, and the reason is not precision

The int8 tier was reported last round at 36× the floor. **That reading is
withdrawn.** It did not measure quantization. 23 of the 42 int8 programs
execute incorrectly on the Neural Engine.

Layer 6, one program, one input, one session:

| compute unit | rel-RMSE | correlation | output RMS | reference RMS |
|---|---:|---:|---:|---:|
| `CPU_ONLY` | **0.0179** | **0.99990** | 0.2456 | 0.2485 |
| `CPU_AND_NE` | **148.3** | **0.2193** | **36.89** | 0.2485 |

The CPU reading is exactly probe-6's recorded single-layer int8 error, so the
weights and the quantization configuration are correct. A recompile reproduces
the ANE result bit for bit at the same byte count, so this is deterministic and
not a flaky build. An output RMS of 36.89 against a reference 0.2485 is not a
precision shortfall; it is unrelated to the answer.

## 6. The full census: 42 layers, two precisions, two compute units

Criterion: correlation against the GPU bf16 MLP on a real activation ≥0.99 **and finite**. Cells are `rel-RMSE/corr`; bold is a failure.

`ref RMS` is the RMS of the **reference MLP output** for that layer (`want_rms` in the receipt), not of its input.

| L | in budget | ref RMS | fp16 ANE | fp16 CPU | int8 ANE | int8 CPU | reading |
|---:|---|---:|---|---|---|---|---|
| 0 | yes | 0.07 | 0.0030/1.00000 | 0.0083/0.99997 | 0.0079/0.99997 | 0.0109/0.99994 | ok |
| 1 | **excluded** | 0.78 | 0.0763/0.99956 | **non-finite** | **45.4924/0.16773** | **non-finite** | fp16 CPU-only; int8 bad on both |
| 2 | yes | 0.10 | 0.0027/1.00000 | 0.0148/0.99994 | 0.0100/0.99995 | 0.0159/0.99990 | ok |
| 3 | yes | 0.08 | 0.0040/0.99999 | 0.0120/0.99993 | 0.0145/0.99989 | 0.0184/0.99983 | ok |
| 4 | yes | 0.10 | 0.0041/0.99999 | 0.0114/0.99994 | 0.0154/0.99988 | 0.0188/0.99982 | ok |
| 5 | yes | 0.12 | 0.0038/0.99999 | 0.0121/0.99993 | 0.0144/0.99990 | 0.0189/0.99982 | ok |
| 6 | yes | 0.25 | 0.0034/0.99999 | 0.0155/0.99993 | **148.2558/0.21931** | 0.0179/0.99990 | **int8 ANE-only** |
| 7 | **excluded** | 11.84 | **0.9361/0.68162** | **non-finite** | **2.6884/0.00668** | **non-finite** | fp16 bad on both; int8 bad on both |
| 8 | **excluded** | 0.50 | **0.4611/0.98853** | 0.0109/0.99998 | **58.0581/0.06641** | 0.0146/0.99994 | **fp16 ANE-only**; **int8 ANE-only** |
| 9 | yes | 0.31 | 0.0049/0.99999 | 0.0257/0.99988 | **99.5848/0.25497** | 0.0258/0.99984 | **int8 ANE-only** |
| 10 | yes | 0.25 | 0.0030/1.00000 | 0.0178/0.99990 | **117.1433/0.18373** | 0.0210/0.99985 | **int8 ANE-only** |
| 11 | yes | 0.28 | 0.0030/1.00000 | 0.0172/0.99992 | **104.1585/0.26757** | 0.0169/0.99989 | **int8 ANE-only** |
| 12 | yes | 0.21 | 0.0040/0.99999 | 0.0131/0.99992 | 0.0150/0.99989 | 0.0203/0.99980 | ok |
| 13 | yes | 0.24 | 0.0047/0.99999 | 0.0156/0.99991 | **156.0443/0.24263** | 0.0195/0.99983 | **int8 ANE-only** |
| 14 | yes | 0.29 | 0.0029/1.00000 | 0.0119/0.99995 | **142.1831/0.19531** | 0.0155/0.99988 | **int8 ANE-only** |
| 15 | yes | 0.21 | 0.0040/0.99999 | 0.0111/0.99994 | 0.0155/0.99988 | 0.0187/0.99983 | ok |
| 16 | yes | 0.19 | 0.0040/0.99999 | 0.0110/0.99994 | 0.0158/0.99988 | 0.0188/0.99982 | ok |
| 17 | yes | 0.19 | 0.0041/0.99999 | 0.0136/0.99991 | 0.0163/0.99987 | 0.0206/0.99979 | ok |
| 18 | yes | 0.20 | 0.0038/0.99999 | 0.0115/0.99994 | 0.0143/0.99990 | 0.0175/0.99985 | ok |
| 19 | yes | 0.18 | 0.0044/0.99999 | 0.0129/0.99992 | 0.0174/0.99985 | 0.0214/0.99977 | ok |
| 20 | yes | 0.22 | 0.0041/0.99999 | 0.0120/0.99993 | 0.0156/0.99988 | 0.0194/0.99981 | ok |
| 21 | yes | 0.25 | 0.0039/0.99999 | 0.0111/0.99994 | 0.0155/0.99988 | 0.0183/0.99983 | ok |
| 22 | yes | 0.44 | 0.0026/1.00000 | 0.0135/0.99996 | **66.6899/0.47178** | 0.0149/0.99991 | **int8 ANE-only** |
| 23 | yes | 0.23 | 0.0043/0.99999 | 0.0126/0.99992 | 0.0216/0.99977 | 0.0246/0.99970 | ok |
| 24 | yes | 0.24 | 0.0043/0.99999 | 0.0122/0.99993 | 0.0177/0.99984 | 0.0213/0.99977 | ok |
| 25 | yes | 0.26 | 0.0043/0.99999 | 0.0125/0.99992 | 0.0187/0.99983 | 0.0221/0.99976 | ok |
| 26 | yes | 0.34 | 0.0041/0.99999 | 0.0123/0.99992 | **486.1543/0.02560** | 0.0223/0.99975 | **int8 ANE-only** |
| 27 | yes | 0.31 | 0.0042/0.99999 | 0.0124/0.99992 | **315.5147/0.03046** | 0.0230/0.99975 | **int8 ANE-only** |
| 28 | yes | 0.35 | 0.0041/0.99999 | 0.0118/0.99993 | 0.0182/0.99983 | 0.0214/0.99977 | ok |
| 29 | yes | 0.31 | 0.0044/0.99999 | 0.0129/0.99992 | **93.3295/0.01713** | 0.0234/0.99973 | **int8 ANE-only** |
| 30 | yes | 0.34 | 0.0043/0.99999 | 0.0130/0.99992 | 0.0212/0.99978 | 0.0245/0.99970 | ok |
| 31 | yes | 0.33 | 0.0043/0.99999 | 0.0129/0.99992 | **155.0957/0.10812** | 0.0241/0.99971 | **int8 ANE-only** |
| 32 | yes | 0.32 | 0.0044/0.99999 | 0.0133/0.99991 | **128.1381/0.01326** | 0.0235/0.99972 | **int8 ANE-only** |
| 33 | yes | 0.33 | 0.0044/0.99999 | 0.0131/0.99991 | 0.0167/0.99986 | 0.0209/0.99978 | ok |
| 34 | yes | 0.34 | 0.0044/0.99999 | 0.0133/0.99991 | **86.1622/0.04835** | 0.0211/0.99978 | **int8 ANE-only** |
| 35 | yes | 0.35 | 0.0044/0.99999 | 0.0135/0.99991 | **117.6757/0.02509** | 0.0216/0.99977 | **int8 ANE-only** |
| 36 | yes | 0.37 | 0.0044/0.99999 | 0.0138/0.99991 | **111.5876/0.04075** | 0.0271/0.99963 | **int8 ANE-only** |
| 37 | yes | 0.38 | 0.0045/0.99999 | 0.0138/0.99990 | **109.3007/0.01757** | 0.0232/0.99973 | **int8 ANE-only** |
| 38 | yes | 0.43 | 0.0045/0.99999 | 0.0137/0.99991 | **165.9819/0.00918** | 0.0306/0.99953 | **int8 ANE-only** |
| 39 | yes | 0.52 | 0.0044/0.99999 | 0.0132/0.99991 | **249.4263/0.02081** | 0.0284/0.99960 | **int8 ANE-only** |
| 40 | **excluded** | 5.64 | **0.8030/0.71497** | **non-finite** | **34.8408/0.01355** | **non-finite** | fp16 bad on both; int8 bad on both |
| 41 | **excluded** | 7.28 | **0.5022/0.88862** | **non-finite** | **27.5084/0.01683** | **non-finite** | fp16 bad on both; int8 bad on both |

| precision | bad on ANE | bad on CPU | **ANE-only** | bad on both |
|---|---:|---:|---:|---:|
| fp16 | 4 → [7, 8, 40, 41] | 4 → [1, 7, 40, 41] | **1 → [8]** | 3 → [7, 40, 41] |
| int8 | 23 → [1, 6, 7, 8, 9, 10, 11, 13, 14, 22, 26, 27, 29, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41] | 4 → [1, 7, 40, 41] | **19 → [6, 8, 9, 10, 11, 13, 14, 22, 26, 27, 29, 31, 32, 34, 35, 36, 37, 38, 39]** | 4 → [1, 7, 40, 41] |

**Two distinct causes, which must not be merged — merging them is what made the
first reading wrong.**

**Cause A: fixed-point scale saturation (L1/7/8/40/41).** These layers fail on
**CPU as well**, and four of them return non-finite values there. The
`SiLU(g)×u` intermediate carried at the fixed 2⁸ scale exceeds the ANE's
effective range (~2¹⁵); the CPU's range is wider, which is why L8 fails only on
ANE while its siblings fail on both. This is a property of the scale fed to the
program, not of the Neural Engine. **It is probe-8's known set and probe-8 has
the fix**: re-fit the down-projection scale per layer (`s_down` = 6/1/6/4/4),
which takes all five to 0.0002–0.0005 at identical bytes and identical
placement. Every K budget in this round excludes exactly these five
(`OVER_BUDGET = {1, 7, 8, 40, 41}`), which is why the budgets top out at 37.

**Cause B: Neural Engine mis-execution (19 int8 layers).** Reference output RMS
in the normal range (0.25–0.52), CPU error 0.015–0.031, ANE rel-RMSE 58–486 and
correlation 0.009–0.47. Scale-unrelated, and with no known fix.

**A correction to this agent's own first census.** The first pass reported "0 of
42 fail on CPU, every failure is ANE-only". That was wrong. The pass test was
`corr < 0.99` with no finiteness check, and `nan < 0.99` is False, so the four
non-finite CPU rows were counted as passes. The table above is the recount with
finiteness tested first. The stored receipt's `summary` block has been
recomputed from its own rows and keeps the original beside it as
`summary_original`, so the error stays auditable rather than erased.

**The guard lesson.** The guard used when rebuilding these programs was exact
byte equality to the size probe-6 recorded. **All 42 passed and 23 were wrong.**
A correct program and an incorrect one are byte-identical, so the guard cannot
separate them in principle. The effective check is the correlation census above:
real activations, the compute unit the deployment will use, and **a finiteness
test before the threshold comparison**. Recorded as
`recipes/ane-program-can-execute-wrongly-under-identical-bytes.md`.

## 7. Status, scope and what is not claimed

**Not admitted. Nothing is wired.**

- No registered gate, `gate_dspark`, control or benchmark was drawn as an
  acceptance. The `gate` figures in §3 are the registered scorer called inside
  the measurement harness for comparison between arms, not an acceptance draw.
- No runtime source changed. The ANE wavefront default is unchanged and off.
- **K=32 is a recommendation pending the owner's decision.** It is the
  reproducibility-checked middle: two independent clean runs at −24.9%/−28.4%
  and −25.8%/−27.2%, minimum free+speculative 0.32–0.44 GiB.
- **K=34 is usable but unconfirmed**: one run, and its minimum free+speculative
  is **0.266 GiB**. On another host or under another load that headroom may not
  hold. It needs a guard re-run on the target machine before it is quoted.
- **K=37 is not recommended.** Its numerics are fine; it does not fit.

**Scope of the benefit.** The percentages apply to the two long cases (T≈2030),
the only two of the 16 whose prompt exceeds the 1024 split and therefore the
only two where the ANE path runs. The other 14 are bit-identical for every ANE
tier — 358 of 433 steps bit-exact is exactly those 14 cases. **This is not a
request-level number** and must not be added to DSpark's request −16.3%.

**Single-run cells.** K=20, K=28 and K=34 have one timing run each; K=24 and
K=32 have two. A single point estimate should not be quoted alone: K=34's en/zh
ordering is the reverse of K=32's (29.2/26.7 against 25.8/27.2), so a 1–3 point
swing between the two cells is still present.

**Relation to #258.** #258 records −27.92% en / −35.05% zh for the 42-layer
re-scaled tier, against a **2666.0 ms** baseline, where this round's `full`
baseline is 2789–2838 ms. **The percentages are on different bases and must not
be compared directly.** The two paths are not in competition: this round uses
only already-clean layers and needs no recalibration, while #258's path
recovers the five saturating layers and so has the higher ceiling. The second
is the extension of the first.

## 8. Reproduction

Scripts in `devlocal/minicpm5-252-ane-fp16/scripts/` (untracked per AGENTS.md):

| script | what it produces |
|---|---|
| `wf_noise_floor.py` | the floor and every ANE tier on one scale, plus the registered gate per arm |
| `wf_kbudget.py` | guarded timing per budget, three arms per cell |
| `wf_int8_cpu_vs_ane.py` | the 42-layer × 2-precision × 2-compute-unit census |
| `wf_int8_diagnose.py` | the layer-6 contrast and its recompile reproduction |
| `wf_zh_gaps.py` | the per-step reference top-2 margin behind §1 |
| `make_archive_tables.py` | the three tables in this report |
| `summarize_noise.py` | the cross-tier comparison |
| `fix_census_summary.py` | recomputes the census summary from its own rows with finiteness |

Receipts under `devlocal/minicpm5-252-ane-fp16/results/`:
`noise-floor/`, `noise-ane-k{20,24,28,32,34,37}/`, `kbudget-k{20,24,28,32,34,37}-r12/`,
`kbudget-k32-repeat/`, `kbudget-k24-control/`, `cpu-vs-ane/`, `int8-diagnose/`,
`zh-gaps/`, `gate-k{20..25}/`, `map-k*.json`.

Issue thread: the census is posted at
<https://github.com/qhy991/EngineTailor/issues/252#issuecomment-6749338953> and
the budget reading at
<https://github.com/qhy991/EngineTailor/issues/252#issuecomment-6750231054>.

## 9. Verdict

**NOMINATION.** Numerics are not the binding constraint on the fp16 ANE
wavefront; unified-memory residency is, and it binds between K=34 and K=37.
A deliverable form exists today at K=32 without recalibrating anything.

**int8: STOP**, scoped as "the compiled artifact is not trustworthy", not "the
precision is insufficient" — the two have entirely different follow-ups.

**The registered corpus cannot adjudicate this change.** Its zh margin is zero
and the deciding steps are two exact ties and two sub-0.4-logit near-ties.
Admitting a budget on it would be admitting on a tie-break. The owner decision
this round asks for is whether "within the reference noise floor" is acceptable
as an admission basis.

Answers the owner's request on #270: turn K=32's "−25 to −28%" into a number
that can be quoted. The short answer is that it can be quoted as a **range with
a stated baseline**, not as a single figure, and §10.3 explains why.

Supplements §4 and §7 above. `gate: NOT_RUN` and `default_on: false` are
unchanged — this is timing evidence, not an admission.

### 10.1 Conditions

Three new draws on 2026-11-10, each a fresh process, each holding both device
locks exclusively, 6 order-rotated rounds per arm per cell, `mx.synchronize()`
fencing every arm inside the harness. Pooled below with the two clean draws
already in `RESULT.md` §4, for **five clean runs** in total.

Preflight before each draw and after the last: locks free, no measurement-lane
process above 5% CPU, zero swapout growth at rest.

**One deviation, recorded rather than hidden.** The owner asked for load < 1.
That is unattainable on this host: sustained load is **1.9–2.2** with nothing
measuring, from desktop software — `logioptionsplus_agent` ×3 (≈61% CPU
combined), `WindowServer`, `trustd`, `WallpaperMacintoshExtension` — plus the
agent session needed to run the work. It did not decay over 30 minutes of
polling, floor 1.86. The draws ran with a documented ceiling of 2.6. No
measurement lane competed in any draw. The empirical check on whether this
host measures reliably at that load is `runs/minicpm5-mlxlm-comparison-20261110`,
drawn the same hour: 0.5% median and 1.6% max draw-to-draw spread.

### 10.2 The five clean runs

Prefill, T≈2030, median ms over the rounds in each run.

| run | cell | full | wavefront | gpu_k2 | wf vs full | guard growth | samples |
|---|---|---:|---:|---:|---:|---:|---:|
| `k32-clean-run1/pass2` | en | 2632.2 | 2097.7 | 2772.7 | −20.31% | 0 | 18 |
| `k32-clean/pass1` | en | 2754.6 | 2082.5 | 2886.7 | −24.40% | 0 | 18 |
| `k32-clean/pass2` | en | 2789.0 | 2134.5 | 2885.3 | −23.47% | 0 | 18 |
| `kbudget-k32-r12` | en | 2789.2 | 2094.9 | — | −24.89% | 0 | 30 |
| `kbudget-k32-repeat` | en | 2805.5 | 2081.4 | — | −25.81% | 0 | 30 |
| `k32-clean-run1/pass2` | zh | 2797.9 | 2003.6 | 2893.7 | −28.39% | 0 | 18 |
| `k32-clean/pass1` | zh | 2820.5 | 2136.7 | 2971.6 | −24.24% | 0 | 18 |
| `k32-clean/pass2` | zh | 2805.8 | 2057.6 | 2888.5 | −26.66% | 0 | 18 |
| `kbudget-k32-r12` | zh | 2812.1 | 2012.3 | — | −28.44% | 0 | 30 |
| `kbudget-k32-repeat` | zh | 2820.7 | 2054.6 | — | −27.16% | 0 | 30 |

**Guard growth is 0 in every row**, across 18 or 30 samples each. The
`gpu_k2` control runs 2.95–5.36% *slower* than `full` in all three new draws,
which is the expected sign and confirms the wavefront gain is not an artifact
of the chunking itself.

### 10.3 The quotable number, and why it is a range

| cell | wavefront (median, spread) | full baseline (median, spread) | wf vs full |
|---|---|---|---|
| en | **2094.9 ms**, 2.5% | 2789.0 ms, 6.2% | **−24.4%** (range −20.3 … −25.8) |
| zh | **2054.6 ms**, 6.5% | 2812.1 ms, 0.8% | **−27.2%** (range −24.2 … −28.4) |

Quote it as **≈ −24% (en) / −27% (zh) at T≈2030, ±4 points run to run**, or
better, quote the absolute wavefront prefill of **≈2.09 s / ≈2.05 s against a
`full` baseline of ≈2.79 s / ≈2.81 s**.

**A single figure such as "−25%" is not supportable.** Both terms of the ratio
move between runs, and they move differently per cell: on `en` the baseline is
the noisier term (6.2% against the wavefront's 2.5%), while on `zh` it is the
wavefront (6.5% against the baseline's 0.8%). A percentage quoted from one run
can therefore land anywhere in a four-point band for reasons that have nothing
to do with the budget.

### 10.4 The void, and what actually caused it

The first draw of the session voided at `retrieve-en-exception:ref` with
**4328 pages** of swapout growth, against a void threshold of 1024.

The diagnosis captured at the moment of the void names **no competing lane**:
both locks unheld, no Python, MLX, Core ML or ANE process present, only desktop
daemons. The cause is in the memory ledger instead.

| | compressor | stored compressed | result |
|---|---:|---:|---|
| voided draw, after programs | 5.64 GiB | 7.07 GiB | VOID, 4328 pages |
| next draw, after programs | 2.99 GiB | 4.50 GiB | MEASURED, growth 0 |

The machine was carrying ~7 GiB of compressed memory left over from the
`minicpm5-mlxlm-comparison` run that had just loaded two complete models. The
voided draw flushed exactly that: swapouts moved 28564429 → 28568757, a delta
of **4328**, the void figure itself. Every draw afterwards, with pressure
cleared, measured with zero growth.

**The lesson for the guard.** A K=32 draw needs a machine whose *memory
pressure* is clear, not merely one that is idle. Load average, lock ownership
and CPU share all read clean in the voided draw. The predictive signal was
`compressor` / `stored_compressed`, which no preflight was checking. A
preflight for this harness should refuse on compressed-memory residue, and the
cheap remedy is to let the machine settle, or to spend one throwaway draw, after
any run that loaded large models.

### 10.5 What this does not measure

**TTFT here is prefill, and there is no TPOT or full-request figure.** The
wavefront exists only in the devlocal harness
(`devlocal/minicpm5-252-ane-fp16/scripts/wf_kbudget.py`, run from a separate
root); the shipped engine has no wavefront path and no on/off switch, because
#252 task B has not been started. Decode never passes through the wavefront, so
a TPOT or request-level number for wavefront-on cannot exist until that
integration lands. The numbers above are prefill on the two long cases.

Peak memory per arm is likewise not reported: the harness measures residency
through the page ledger (`free`, `inactive`, `speculative`, `wired`,
`compressor`), not through a per-arm MLX peak, so a peak-memory column would
have to be fabricated. §10.2's guard-growth column and §10.4's ledger are the
residency evidence this harness actually produces.

**Still not admitted.** No registered gate, control or acceptance was drawn
here. The default remains off.

### 10.6 Reproduction

```
devlocal/minicpm5-252-ane-fp16/scripts/preflight-idle.sh       # refuses if dirty
LOAD_CEIL=2.6 WF_ROUNDS=6 \
  devlocal/minicpm5-252-ane-fp16/scripts/run-k32-clean-paired.sh
```

Receipts under `devlocal/minicpm5-252-ane-fp16/results/k32-clean-20261110*/`,
one `staged.json` per pass, each carrying its full guard sample list; void
diagnoses alongside as `*-void-diagnosis.log`.

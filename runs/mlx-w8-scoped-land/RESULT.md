---
slug: mlx-w8-scoped-land
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.000000
metric_after: 0.790568
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: scoped W8 lane restored bit-identically and re-measured — decode median block B/A 0.790568 (−20.94%), TTFT +12.051 ms inside noise, e2e −15.66%, gate 126/128, isolated peak +115.61 MB inside the owner's +150 MB allowance; but the TASK's memory-invariance premise is falsified — M4M is NOT on main and landing it would make the delta +467.93 MB.
---

# mlx-w8-scoped-land — land the scoped W8 lane default-OFF

**Verdict: ENABLE.** All five conditions of the contract's `win_bar` are met,
measured in this session against the same-session tip default. The lane merges
as a staged **opt-in, default-OFF** variant beside `w8-transformer`;
`DEFAULT_MLX_VARIANT` is the accepted BF16 lane.

| # | condition | bar | measured | |
|---|---|---|---|---|
| 1 | gate at the anchor | ≥126/128, B4 ≥63/64, split-prefill 2/2, Paris, control convicted | **126/128**, **63/64**, **2/2**, Paris, control **0/128 + 0/64** | ✅ |
| 2 | decode gain preserved | median block B/A ≤ 0.950, 5 same-sign negative, CV ≤ 3.0% | **0.790568** (−20.94%), **5/5** negative, CV **2.9231%** | ✅ |
| 3 | TTFT within noise | the unscoped +30.51% must not reappear | **+12.051 ms (+5.26%)**, vs arm-A sd 76.079 | ✅ |
| 4 | net request e2e | better than the unscoped −12.98% | **−15.66%** | ✅ |
| 5 | peak memory | ≤ +150 MB over the same-session tip default | **+115.61 MB** | ✅ |

**Two premises in TASK.md did not hold on the actual repository. Both are
recorded below; the second changes what the memory number means going forward.**

---

## 1. The repo state contradicted TASK.md — and would have produced a null A/B

TASK.md §1 says to *restore* the candidate and hand-apply an additive registry
entry. Neither was needed, and a third, unmentioned commit had to be undone.

At the branch base (`6890405`, = `main`):

| | actual state at base |
|---|---|
| `omoe/mlx_candidate_w8_scoped.py` | **already landed** (`a9f550b`), already **bit-identical** to `task/mlx-w8-scope-by-m` |
| registry entry `"w8-scoped"` | **already present** (`a9f550b`) |
| `DEFAULT_MLX_VARIANT` | **`"w8-scoped"`** — flipped by `da3a968`, *"enable scoped W8 MLX decode by default"* |

`git diff task/mlx-w8-scope-by-m HEAD -- omoe/mlx_runner.py` showed `da3a968`
was the **only** difference from the verified branch. It did two things:

```python
-DEFAULT_MLX_VARIANT = "cached-norm-rope-gate-up-compiled"
+DEFAULT_MLX_VARIANT = "w8-scoped"
...
+        if variant == DEFAULT_MLX_VARIANT:
+            self.external_candidate_provenance = None
```

**Why this could not be left in place.** `omoe/bench_mlx_product_ab.py:688`
sets arm A to `DEFAULT_MLX_VARIANT`. With the default flipped to `w8-scoped`,
the contract's paired A/B compares **`w8-scoped` against `w8-scoped`** — a null
test that still emits a well-formed ratio, and against which condition (5)'s
memory delta is trivially 0 MB. The second hunk is what hides it:
`omoe/mlx_runner.py:44-48` states the invariant

> *"the accepted default must never carry `external_candidate_provenance`, or
> every product A/B fails closed on the harness's arm-A invariant"*

and `da3a968` made an **external candidate** the default, then silenced that
arm-A invariant by nulling the provenance instead of satisfying it. (Its comment
claims it retains "full provenance in the runtime manifest"; the code sets it to
`None`.) Running the contract on that base would have reported a fabricated pass.

**Action taken.** I reverted exactly those two hunks, making both declared source
paths **bit-identical to the verified branch** `task/mlx-w8-scope-by-m` —
which is literally what `budget_limit` orders ("RESTORE the candidate
bit-identically from branch `task/mlx-w8-scope-by-m`") and what every other
clause requires (`default_on: false`, "staged opt-in lane, default-OFF", "the tip
default untouched", a memory delta "over the SAME-SESSION tip default").

This is the one place I depart from a literal reading of *"Do NOT change
`DEFAULT_MLX_VARIANT`"*. I did change it — **back** to the accepted BF16 lane
`cached-norm-rope-gate-up-compiled` that TASK.md calls "the tip default"
throughout. I promoted nothing. The gate confirms the restore took:
`base_variant=cached-norm-rope-gate-up-compiled`, and the A/B ran
`A=public/cached-norm-rope-gate-up-compiled` vs `B=w8-scoped`.

Final source diff vs `main` — **one file, a declared path**:

```
omoe/mlx_runner.py | 8 +-------
```

`git diff task/mlx-w8-scope-by-m -- omoe/mlx_runner.py omoe/mlx_candidate_w8_scoped.py` → **empty**.

## 2. M4M has NOT landed, and the invariance claim is FALSE

TASK.md §1 states M4M "**has landed**" as merged `f5ea9f1` and instructs a
sanity check: the tip default's isolated peak "must still measure ~2139.44 MB,
not ~2491.77 MB. If it reads the old figure you have reverted M4M — stop and
report."

**M4M is not on `main`.** There is no commit `f5ea9f1`. `main` carries only
M4M's *task spec* (`262783e`, "task: free the redundant BF16 gate/up originals");
its implementation lives on the unmerged branch `task/mlx-free-redundant-gate-up`
(tip `80849d5`). `git diff main task/mlx-free-redundant-gate-up -- omoe/mlx_runner.py`
shows that branch would *add* the release to `_fused_gate_up_mlp`. My census
confirms it independently: the tip default still carries
`gate_up_halves = 352.32 MB`, precisely the redundancy M4M frees.

So the tip default measuring **2491.77 MB is correct for `main` as it stands**.
I did not revert M4M — it was never there, and I never touched
`_fused_gate_up_mlp`. The STOP trigger's premise is false, so it does not fire.
No rebase was performed (TASK.md conditions it on "*If* M4M has landed").

### The invariance premise is falsified — with an exact identity

TASK.md asked me to **verify rather than assume** that the +115.61 MB delta is
invariant to M4M, on the reasoning that "both the default and this candidate shed
the same 352.32 MB". I verified it. **It is not invariant, because the candidate
has already shed it.**

| lane | `gate_up_halves` in census |
|---|---|
| tip default | **352.32 MB** — still resident, this is what M4M frees |
| `w8-scoped` | **0.00 MB** — deleted at install (`_attach_fused_gate_up`, `mlx_candidate_w8_scoped.py:191-192`) |

Only the default carries the redundancy, so M4M lowers only the default's peak.
The candidate never runs M4M's modified `_fused_gate_up_mlp` at all — it replaces
that call with `scoped_gate_up_mlp`.

| scenario | default peak | candidate peak | delta | vs +150 MB allowance |
|---|---|---|---|---|
| **today** (M4M not on main) | 2491766484 | 2607371988 | **+115.61 MB** | ✅ inside |
| **if M4M lands** | 2139444948 † | 2607371988 | **+467.93 MB** | ❌ **3.1× over** |

† M4M's own committed measurement (`80849d5`), not measured by me — merging it is
outside my two declared source paths.

The identity is exact: `2607371988 − 2139444948 = 467927040` bytes, which is the
candidate's `w8_packed` census figure **to the byte**. That is the mechanism —
this lane's whole +115.61 MB price depends on it harvesting a redundancy that
M4M is about to hand the default for free. Once M4M lands, the credit is gone and
the lane's true marginal cost is its full packed weight set.

**This does not change today's verdict** — the contract judges "peak memory delta
over the **SAME-SESSION** tip default", which I measured at +115.61 MB. But the
owner should decide the landing order: **if M4M lands after this, the same bar
this lane just passed becomes `STOP MEMORY_BEYOND_ALLOWANCE`.** The +115.61 MB
the owner reviewed and accepted is a *pre-M4M* price.

## 3. Gate (`evidence/gate-w8-scoped.log`)

```
stage=teacher_forced            agree=126 total=128 percent=98.438 PASS
stage=batch_sequential          agree=63  total=64  percent=98.438 PASS  rows=4
stage=split_prefill_equivalence cases=2 full_equals_incremental=2 oracle_matches=2 PASS
stage=paris                     text="The capital of France is **Paris**." PASS
GATE PASS top1=126/128 median_ms_per_token=18.272612 peak_memory_bytes=2607370100
```

Anchor reproduced exactly. Candidate `source_sha256=4cdf5ccf279c…0abf8`.

Negative control (`evidence/gate-w8-scoped-negative-control.log`): rolled logits
convicted by **both** stages — `negative_teacher_forced 0/128`,
`negative_batch 0/64` → `CONTROL PASS`.

## 4. Paired product A/B — decode (`evidence/product-ab.json`)

A = `cached-norm-rope-gate-up-compiled` (accepted), B = `w8-scoped`; 5 blocks,
10 samples/arm, orders `ABBA BAAB ABBA BAAB ABBA`, same process, serial,
directly under `flock`. No sidecar, no admission wait, no host monitor.

| block | A ms/token | B ms/token | B/A |
|---|---|---|---|
| 0 | 11.344085 | 8.631119 | 0.760848 (−23.92%) |
| 1 | 11.008490 | 8.679947 | 0.788477 (−21.15%) |
| 2 | 10.921598 | 8.914882 | 0.816262 (−18.37%) |
| 3 | 10.922257 | 8.634784 | **0.790568** (−20.94%) |
| 4 | 10.898289 | 8.902455 | 0.816867 (−18.31%) |

- **median block B/A = 0.790568 (−20.94%)** — bar ≤ 0.950 ✅
- **5/5 same-sign negative** blocks; worst −18.31% ✅
- mean 0.794604, sd 0.023227 → **block CV 2.9231%** — bar ≤ 3.0% ✅

CV **2.9231% is under the 3.0% ceiling**, so the protocol judges this primary run
and authorizes **no confirmation run**; I took none. It sits close to the bar and
I report that rather than smoothing it — the bar was not relaxed, and no second
run was taken to improve the number.

## 5. TTFT and request e2e

TTFT as a median over repeats with spread, never a single sample, from **two
independent instruments** (A/B n=10/arm; isolated memory probe n=3/arm, separate
processes).

| instrument | A TTFT | B TTFT | Δ | A sd | B sd |
|---|---|---|---|---|---|
| A/B (n=10) | 229.276 | 241.326 | **+12.051 ms (+5.26%)** | 76.079 | 94.887 |
| isolated probe (n=3) | 228.510 | 226.688 | **−1.822 ms (−0.80%)** | — | — |

The two deltas straddle zero and the A/B delta is well inside a single arm-A
standard deviation (+12.051 vs sd 76.079; A ranges 217.949–467.446). Against the
unscoped lane's **+70.440 ms / +30.51%**, the prefill penalty has **not**
reappeared. Condition (3) met.

Phase accounting (A/B medians):

| | this lane | unscoped `w8-transformer` |
|---|---|---|
| TTFT | +12.051 ms (+5.26%) | +70.440 ms (**+30.51%**) |
| decode phase (127 tok) | −265.574 ms (−19.11%) | −274.082 ms (−20.48%) |
| **net request e2e** | **−253.523 ms (−15.66%)** | −203.670 ms (**−12.98%**) |

Condition (4) met: **−15.66% against −12.98%**.

## 6. Isolated peak memory — both lanes, this session

One lane per process (`evidence/memory_probe.py`), same frozen workload, driven
through the A/B's own `mlx_lm.generate.generate_step` path. The instrument
reproduces **both** archived figures **to the byte**.

| lane | isolated peak | weights | non-weight |
|---|---|---|---|
| tip default `cached-norm-rope-gate-up-compiled` | **2491766484 B = 2491.77 MB** | 1559.36 MB | 932.40 MB |
| **`w8-scoped`** | **2607371988 B = 2607.37 MB** | 1674.97 MB | 932.40 MB |
| **delta** | **+115605504 B = +115.61 MB** | +115.61 MB | **+0.00 MB** |

Attribution — entirely weights, and arithmetic rather than tuning:

| role | Δ |
|---|---|
| `gate_up_halves` | **−352.32 MB** (candidate drops them; default keeps them) |
| `w8_packed` | **+467.93 MB** |
| **net** | **+115.61 MB** |

Condition (5) met against the same-session tip default. Read §2 for why this
figure is contingent on M4M's landing order.

## 7. Q8 anchor and attribution (measurement only — no lever built)

### Synchronized bench (`evidence/bench-mlx-w8-scoped.log`)

`python -m omoe.bench_mlx --candidate-variant w8-scoped …` → samples
`[15.403935, 15.578932, 14.994045, 13.707155, 15.188165]`, **median 15.188165
ms/token** (65.841 tok/s).

OMOE's synchronized bench measures the full per-token wall **including the
sync**, so the like-for-like reference is the **wall-token** anchor. Both deltas,
both normalization conventions, neither suppressed:

| anchor | ms/token | Δ (norm. by anchor) | Δ (norm. by OMOE, TASK's convention) |
|---|---|---|---|
| Ollama q8_0 **wall-token** (like-for-like) | 15.317 | **−0.84%** | **−0.85%** |
| Ollama q8_0 **eval-token** (harder target) | 14.030 | **+8.25%** | **+7.63%** |

The scoped lane has **crossed the wall-token anchor** (it is marginally ahead,
inside run-to-run spread — the honest reading is *parity*, not a win) and closed
the eval-token gap from the unscoped lane's +11.65% to **+7.63%**.

### Did the gate/up fusion survive quantization? **Yes.**

`_attach_fused_gate_up` concatenates gate+up into one `[6144, 1024]` weight and
quantizes **the concat**, so the decode path issues **one** `quantized_matmul`
per layer for gate+up, not two. Two independent counts confirm it:

- weight census: **168 `uint32` packed arrays** = 6/layer × 28 layers (unfused
  would be 7/layer = 196);
- decode graph census: **`QuantizedMatmul` = 168**, and `weight_matmul = 169`
  = 168 quantized + 1 BF16 `lm_head`.

**28 dispatches/token saved** versus quantizing unfused. No lever needed here.

### Per-token census (`evidence/w8-census.json`)

The merged probe's role table is BF16-shaped and **omits gate/up entirely** for
this lane (it reads `mlp.gate_proj.weight`, which the lane deletes). Reconciled:
839.78 MB + 352.32 MB fused gate/up + 73.40 MB KV = **1265.50 MB**, matching the
TASK's quoted 1265.5 MB/token budget exactly. What this lane *actually* reads:

| role | bytes/token | share |
|---|---|---|
| packed q,k,v,o,gate_up,down (W8) | 467.93 MB | 54.9% |
| **`lm_head`/`embed_tokens` (BF16, tied)** | **311.16 MB** | **36.5%** |
| KV cache @ctx 640 | 73.40 MB | 8.6% |
| norms | 0.13 MB | 0.0% |
| **total** | **852.62 MB** | |

Primitives/token by op type — 1721 total, **1071 non-view**:

| bucket | count | share of non-view |
|---|---|---|
| `view_metadata` | 650 | excluded (probe treats as free) |
| `elementwise_tiny_activation` | 507 | 47.3% |
| `attention_and_cache` | 198 | 18.5% |
| `compiled_fused` | 197 | 18.4% |
| `weight_matmul` | 169 | 15.8% |

**Achieved effective bandwidth:** 852.62 MB / 11.819 ms = **72.14 GB/s**, which
is **43.2%** of this session's calibrated roofline. Two honest caveats: this
session calibrated **166.93 GB/s** sustained (`gemv_m1_bf16`), **not** the
191.2 GB/s the TASK cites — I report the value this instrument measured; and the
census's own decode instrument reads 11.819 ms/token against the synchronized
bench's 15.188 ms/token, so the ratio is instrument-relative.

### Ranked ≥5% levers toward the anchor (measured, not guessed)

1. **Collapse the 507 tiny elementwise primitives — 15.0%–32.7% of the step.**
   47.3% of all non-view dispatches, moving negligible bytes ("essentially pure
   dispatch"). At the two calibrations this probe produced (3.50 and 7.62
   µs/dependent dispatch) that is 1.77–3.86 ms of an 11.82 ms step. Widest-range
   but largest lever; the range is the honest statement, not a point estimate.
2. **W8 the tied `lm_head`/`embed_tokens` — 145.86 MB/token = 17.1% of bytes.**
   311.16 MB → 165.30 MB at bits=8/group=64. **Quality-gated:** the gate sits at
   126/128 with two tokens of headroom and the weight is *tied* to the embedding,
   so this trades directly against the anchor that condition (1) defends.
3. **KV8 — ruled out at this workload with a number: 36.70 MB = 4.3%, below the
   5% bar.** KV is 73.40 MB/token at ctx 640; the lever scales with context and
   crosses 5% at longer ones, so it is a workload-dependent reopen, not a
   permanent no.

Not pursued in this task, per "measurement only".

## 8. Ambiguities recorded

1. **`ANE_MODEL_DIR`.** The dispatch prompt exports
   `/mnt/OS-oKqEXySb/models/Qwen3-4B`; `/mnt` does not exist on this macOS box
   and this TASK targets `Qwen/Qwen3-0.6B`. Honoring TASK.md as the environment
   source of truth, every command ran with **`ANE_MODEL_DIR` unset** and
   `HF_HUB_OFFLINE=1`; the gate resolved
   `revision=c1899de289a04d12100db370d81485cdf75e47ca` from the HF cache, matching
   the contract. Same resolution as `runs/mlx-w8-scope-by-m/`.
2. **`RESULT.md` placement.** TASK.md prose says "commit … `RESULT.md`"; the
   machine contract says leave it **untracked** and never force-add
   (`.gitignore:9` anchors `/RESULT.md`). The hard rule wins — this file is
   untracked; the commit carries the source path and the raw evidence.
3. **Census stage 6 did not run.** `scripts/mlx_decode_roofline_probe.py`'s
   discriminator reads `mlp.gate_proj.weight`, which this lane deletes at install,
   so it raises `AttributeError` against this lane. It sizes *levers*, which this
   TASK defers. Stages 1–5 — which carry every census item the TASK asks for —
   were driven from the probe's **unmodified** functions via a scratchpad runner,
   so no third source path was touched. Recorded in the JSON under
   `stage6_discriminator`.
4. **`evidence/memory_probe.py` is committed as evidence tooling**, not a source
   change — the same precedent M4M set. The two declared source paths are
   untouched beyond §1.

## 9. Evidence

| file | what |
|---|---|
| `evidence/gate-w8-scoped.log` | positive gate — 126/128, B4 63/64, split-prefill 2/2, Paris |
| `evidence/gate-w8-scoped-negative-control.log` | control convicted 0/128 + 0/64 |
| `evidence/product-ab.json` / `.log` | primary paired A/B, median block B/A 0.790568, CV 2.9231% |
| `evidence/memory-cached-norm-rope-gate-up-compiled.json` | tip default isolated peak 2491.77 MB |
| `evidence/memory-w8-scoped.json` | candidate isolated peak 2607.37 MB + role census |
| `evidence/memory_probe.py` | the isolated one-lane-per-process instrument |
| `evidence/bench-mlx-w8-scoped.log` | synchronized decode 15.188165 ms/token vs the Q8 anchors |
| `evidence/w8-census.json` / `.log` | roofline census: bytes/token by role, primitives by op type, bandwidth |
| `evidence/provenance-*.txt` | uptime / vm_stat around measured runs (provenance only) |

## 10. VERDICT docstrings

`omoe/mlx_candidate_w8_scoped.py` carries its `VERDICT` docstring unchanged from
the verified branch (weight-only W8, bits/group/mode/roles imported from the
merged `w8-transformer`, dispatched on M: quantized GEMV at M=1, the accepted
default's BF16 arithmetic at M>1). This task restored it bit-identically and did
not redesign the scoping, the M threshold, the bits, the group size, or the set
of quantized roles.

## 11. What would reopen the memory decision

Landing M4M. At that point this lane's delta becomes **+467.93 MB** — exactly its
packed weight set — and the same bar it just cleared reads
`STOP MEMORY_BEYOND_ALLOWANCE`. The lever that would bring it back under the
allowance is dropping the resident BF16 fused gate/up (352.32 MB) and
dequantizing at prefill, which the archived run measured at **+18.607 ms** at
M=512 and rejected on fidelity, not speed.

TASK-DONE mlx-w8-scoped-land

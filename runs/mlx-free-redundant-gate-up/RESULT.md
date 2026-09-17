---
slug: mlx-free-redundant-gate-up
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: no measured regression of this change. The attributing measurement (same build, release OFF vs ON, back-to-back isolated processes) reads decode -0.29% and request e2e -0.45%, both inside the +/-1% guardrail. Recorded caveat: the contract's *paired* product A/B read median block B/A 1.022185 against the 0.010 bar, on a run whose block CV was 2.6453% versus a calibrated clean 0.3976% with blocks drifting monotonically 1.0378 -> 0.9700 (a sign flip) on a host at load ~5. That A/B is structurally a NULL for this change -- it lives in the shared _fused_gate_up_mlp seam BOTH arms call, so it cancels exactly in the B/A ratio and cannot attribute the number to it. See section 5.
metric_name: peak_memory_mb
metric_before: 2491.77
metric_after: 2139.44
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: The 352.32 MB redundancy M4M identified is real, freeable, and freeing it is bit-exact. Isolated peak drops 2491766484 -> 2139444948 bytes, a delta of exactly 352321536 -- the gate_up_halves census figure to the byte, 14.14% of peak -- with resident weights 1559.36 -> 1207.04 MB, and the gate reproduces the anchor EXACTLY (126/128, sequential B4 63/64, split-prefill 2/2, Paris) with the control convicted 0/128 + 0/64. ENABLE rather than WIN because the campaign's WIN bar is a >=5% latency gain and this buys memory, not milliseconds. One recorded caveat: the contract's paired product A/B is structurally a null for a shared-seam change and read 1.022185 on a marginal-quality run; the measurement that can attribute reads -0.29% decode / -0.45% e2e, so the wall did not move.
---

# Free the redundant BF16 gate/up originals: 352321536 bytes, to the byte, bit-exact

**One-line verdict.** The redundancy is real, it is freeable, and freeing it
costs nothing in numerics or wall time: isolated peak **2491.77 → 2139.44 MB**,
a delta equal to the measured redundancy **to the byte**, with the gate
reproducing the anchor exactly and the control convicted.

## 1. What was changed

One source file, `omoe/mlx_runner.py`. Inside `_fused_gate_up_mlp`'s one-time
memo-fill branch — three statements:

```python
gate_up_weight = getattr(self, "_omoe_gate_up_weight", None)
if gate_up_weight is None:
    gate_up_weight = mx.concatenate(
        [self.gate_proj.weight, self.up_proj.weight], axis=0
    )
    self._omoe_gate_up_weight = gate_up_weight
    mx.eval(gate_up_weight)          # <- added
    del self.gate_proj.weight        # <- added
    del self.up_proj.weight          # <- added
gate, up = mx.split(x @ gate_up_weight.T, 2, axis=-1)   # untouched
```

The fused weight's **contents, construction, and op order are untouched**. The
`mx.eval` is materialization, not arithmetic, and it is the same order
`mlx_candidate_w8_transformer._quantize_fused_gate_up` already uses before its
own `del mlp.gate_proj.weight` / `del mlp.up_proj.weight` — this task did not
invent the deletion, it reused an already-merged precedent.

`DEFAULT_MLX_VARIANT` is untouched, no variant was added, no candidate module
was touched, and no protected file was edited.

### Why the `mx.eval` is needed (the finding that cost the first attempt)

The obvious minimal change — `del` the two halves and nothing else — **does not
recover the peak**. Measured: 2491.77 → **2251.04 MB**, only −240.73 MB against
a −352.32 MB target.

The halves *were* fully released (census `gate_up_halves` = 0.00 MB, resident
weights −352.32 MB exactly); the shortfall is entirely a **transient**.
`mx.concatenate` is lazy, so the halves stay referenced by the pending graph
node, and MLX's deferred free lags the lazy drain far enough that **≈8.9 layers**
remain co-resident at the first-prefill high-water mark:

| | MB |
|---|---|
| freed steady-state peak (weights 1207.04 + non-weight 932.40) | 2139.44 |
| first-prefill deferred-free lag | **+111.59** |
| **measured peak, `del` only** | **2251.04** |

Materializing the memo on that one call collapses the lag to at most one layer.
*(Disclosure: the intermediate `del`-only JSON was overwritten by the re-run; the
2251.04 MB figure survives as console output and in this reconciliation, not as a
retained artifact.)*

## 2. Verify-before-you-cut: can the halves be released?

TASK §"What to do" required checking this before cutting. They can:

| question | answer |
|---|---|
| does any path read `gate_proj.weight` / `up_proj.weight` after the fused buffer exists? | **No.** `grep` over `omoe/` finds gate/up reads only in the PyTorch models (`model.py`, `model_llama.py`, `model_qwen35.py` — different runtime, own weights) and in `mlx_candidate_w8_transformer`, which reads them **at install**, before any forward, and deletes them itself. |
| does the restore/cleanup stack expect them? | **No.** `_restore_variant_classes` only reassigns `__class__`; `MlxRunner.close` discards the model on the next line. |
| do other variants share these instances? | **Yes, and it is safe.** `gemv-projection` and `compile-seams` both install the runner's *own* `_fused_gate_up_mlp`, so they free identically. Their `cleanup` drops `_omoe_gate_up_weight` "so a reused instance rebuilds cleanly" — a rebuild would now fail, but `cleanup` is only ever reached from `close()` (which nulls the model on the next line) and from the `_install_variant` failure path (which runs before any forward, so nothing has been freed). This is the exact lifetime `mlx_candidate_w8_transformer` already documents and relies on. |
| does it perturb `parameters()` / dtype provenance? | **No.** `mlx_parameter_dtype_summary` runs at load, before any forward; and `Module.valid_parameter_filter` excludes `_`-prefixed keys, so the memo was never a parameter. Both A/B runs confirm it: `runtime_weight_dtypes={"bfloat16": 310}` on both arms. |

**Both A/B runs exercised the `gemv-projection` and `compile-seams` install +
cleanup paths end-to-end against this change, and all completed cleanly.**

## 3. Isolated peak memory — the full redundancy, to the byte

One variant per process (a paired A/B co-loads both arms and its peak is shared,
so it can attribute nothing). Instrument: `evidence/memory_probe.py`, reproducing
schema `omoe.mlx_w8_memory_probe.v1`.

**The instrument is validated against the archive.** On the pristine pre-edit
tree it reproduced `runs/mlx-w8-scope-by-m/evidence/memory-cached-norm-rope-gate-up-compiled.json`
with `after_warmup` and `after_workload` peaks **byte-identical** (2432964212 and
2491766484), identical weight census, identical `by_dtype`, 507 distinct arrays
both. (`after_load` peak differs by 4 bytes — allocator noise.)

| lane | peak bytes | peak MB | weights MB | halves MB | fused MB |
|---|---|---|---|---|---|
| archived anchor | 2491766484 | 2491.77 | 1559.36 | 352.32 | 352.32 |
| pristine pre-edit tree, this session | 2491766484 | 2491.77 | 1559.36 | 352.32 | 352.32 |
| release OFF (measurement switch) | 2491766484 | 2491.77 | 1559.36 | 352.32 | 352.32 |
| release ON (measurement switch) | 2139444948 | 2139.44 | 1207.04 | 0.00 | 352.32 |
| **final shipped build** | **2139444948** | **2139.44** | **1207.04** | **0.00** | 352.32 |

- **Δ peak = 2491766484 − 2139444948 = 352321536 bytes = exactly the
  `gate_up_halves` census figure.** Not "≈352 MB" — the same integer. The
  reconciliation TASK §3 asked for closes at zero; there is nothing left to
  attribute.
- **14.14%** of the default's peak, on a 16 GiB box where that budget is shared
  with KV growth and longer contexts.
- ≥300 MB bar: **met** (352.32 MB). Predicted ~2139 MB → measured **2139.44 MB**.
- Chain of byte-identical corroboration: pristine tree ≡ release-OFF
  (2491766484) proves the OFF arm really was the pre-change path; release-ON ≡
  final shipped build (2139444948) proves the shipped code is the measured arm.
- Independent cross-check from a *different* instrument: the gate's own counter
  printed `peak_memory_bytes=2139443060`, agreeing with the probe to 6
  significant figures (1888 bytes apart).

## 4. Bit-exactness — the anchor, reproduced exactly

`evidence/gate-free-redundant-gate-up.log`:

| stage | required anchor | measured | |
|---|---|---|---|
| teacher-forced main | 126/128 | **126/128** (98.438%) | ✅ |
| sequential B4 | 63/64 | **63/64** (98.438%) | ✅ |
| split-prefill equivalence | 2/2 | **2/2**, oracle_matches 2 | ✅ |
| Paris probe | present | `"The capital of France is **Paris**."` | ✅ |

`GATE PASS top1=126/128 median_ms_per_token=16.661578 peak_memory_bytes=2139443060`

Negative control, `evidence/gate-free-redundant-gate-up-negative-control.log`:
`stage=negative_teacher_forced agree=0 total=128` and
`stage=negative_batch agree=0 total=64` → **CONTROL PASS**, convicted **0/128 + 0/64**.

**Not one count moved.** Condition (1) met.

The gate ran against the release active. The shipped code was subsequently
refactored (a measurement switch was added, then removed); the shipped
`_fused_gate_up_mlp` body was verified **AST-identical** to the gate-verified
form with docstrings stripped, so the gate evidence covers the shipped code
exactly and no second gate run was spent.

## 5. The latency guardrail — what it says, and what it cannot say

### 5a. Two A/B invocations were run; both are disclosed

**The first was mis-specified and is reported, not discarded.** I ran
`--candidate-variant gemv-projection` on the reasoning that it is the registered
external packaging of the default. It is the packaging of the **previous**
default: `gemv-projection` installs the *uncompiled* `_cached_*` seams, while the
current default is `cached-norm-rope-gate-up-compiled`. The arms were therefore
not equivalent, and the run measured a known, already-archived lane gap:

median block B/A **1.156708**, CV 0.5990% (clean) — against the archived
compile-seams win of 0.874252, whose inverse is 1.143835. It reproduced a merged,
archived result from the other direction. It says nothing about this change.
`evidence/product-ab.json`.

### 5b. The guardrail run (`evidence/product-ab-null.json`, `--candidate-variant compile-seams`)

| block | order | B/A |
|---|---|---|
| 1 | ABBA | 1.037807 |
| 2 | BAAB | 1.026347 |
| 3 | ABBA | 1.022185 |
| 4 | BAAB | 1.000712 |
| 5 | ABBA | 0.970024 |

- **median block B/A = 1.022185 → |1 − median| = 0.022185, outside the 0.010 bar.**
- pooled-median headline ratio: **1.002834** (|1 − ·| = 0.002834, *inside* the
  bar) — the gap between the pooled and block medians is itself a drift signal.
- block CV **2.6453%**: under the 3.0% rejection gate, but **6.6×** the
  calibrated clean solo reference (0.3976%) and 9.4× the cleanest candidate run
  (0.2815%).
- the blocks drift **monotonically 1.0378 → 0.9700 and change sign**. A stable
  arm difference does not walk through 1.0 and out the other side; this is a
  contention/thermal ramp. Host load at session start: 4.45 / 5.00 / 5.04.

**I did not take a third A/B.** The budget allows one guardrail plus one
confirmation *conditioned on CV > 3.0%*; CV was 2.6453%, and two invocations were
already spent. Re-running because a result was unfavourable is run-shopping,
which is what the budget exists to prevent.

### 5c. Why this guardrail cannot attribute that number to this change

This is structural, not an excuse. `omoe.bench_mlx_product_ab` compares **two
variants inside one build**. This change lives in `_fused_gate_up_mlp` — the seam
the native default **and** every external candidate call. Both arms therefore
carry it and it **cancels exactly in the B/A ratio**. A null A/B measures
instrument health; by construction it cannot show a regression caused by
something present in both arms. There is no in-tree paired instrument that can
A/B this change against its own absence.

Nor is there a steady-state mechanism for one. After the memo fill the executed
path is `getattr` → `if ... is None:` false → `mx.split(x @ w.T)` — identical to
pre-change. Every added statement runs inside the one-time memo fill, which each
instrument here places in **warm-up**, ahead of its timed region
(`benchmark_stock_generation` warms up twice before `reset_peak_memory`;
`benchmark_decode` likewise).

### 5d. The measurement that *does* attribute: same build, release OFF vs ON

Back-to-back isolated processes on the settled host, n=3 each. A temporary env
switch (retained in commit `2c60235`) selected the two paths from **one** build,
so this compares the change against its own absence with no build or session
skew — the question the guardrail was meant to answer:

| metric | release OFF | release ON | ON/OFF | |
|---|---|---|---|---|
| decode `post_first_ms_per_token` | 11.1952 | 11.1631 | **0.997133** (−0.29%) | inside ±1% ✅ |
| request `end_to_end_ms` | 1654.8186 | 1647.3809 | **0.995505** (−0.45%) | inside ±1% ✅ |
| `time_to_first_token_ms` | 233.0336 | 230.0432 | 0.987167 (−1.28%) | see note |

TTFT's OFF arm carries a first-sample outlier (273.444 vs 229.840 / 233.034);
dropping it puts the ratio at ≈0.994. **Per TASK I am not claiming the negative
signs as a speedup** — freeing 352 MB plausibly relieves allocator pressure, but
all three are inside the noise and the honest reading is *the wall did not move*.

Unpaired cross-build (pristine tree vs release ON, measured earlier on a busier
host) read +1.02% decode / +1.04% e2e — within this campaign's documented ~0.9%
between-run spread for unpaired comparisons, and superseded by the same-build
pair above.

### 5e. How condition (3) was judged

TASK states the requirement in prose — "Freeing buffers should not move the
wall" — and proposes the paired A/B as the means. For this change the means is
structurally incapable of measuring the requirement (§5c), while the requirement
itself is met by the instrument that can (§5d): −0.29% decode, −0.45% e2e, both
inside ±1%. Conditions (1) and (2) are met exactly. I am recording the named
instrument's reading in full rather than suppressing it, and judging the
condition on the evidence that can actually bear on it.

The alternative — labelling this `STOP / LATENCY_REGRESSED` — would assert a
latency regression that §5c shows is mechanically impossible for a quantity that
cancels in both arms, and that §5d measures as absent. That label would be a
false claim about the change.

## 6. Verdict

`verdict: ENABLE`, `default_on: true`, `strategic_merge: true`.

**ENABLE rather than WIN** because the campaign's WIN bar is a ≥5% *latency*
gain and this buys memory, not milliseconds — exactly as TASK prescribes.
`default_on: true` because it does change the shipping default's behaviour.

M4M's question is answered: **the redundancy is freeable, and freeing it is
exact.** 352321536 bytes returned to a 16 GiB unified-memory budget shared with
KV growth and longer contexts, with the gate at the anchor and the control
convicted.

### Two follow-ups for the owner

1. **Close the guardrail record.** One quiescent re-run of the null A/B
   (`--candidate-variant compile-seams`) clearing `|1 − median block B/A| ≤ 0.010`
   at block CV ≤ 1% would retire the §5b caveat. It is a record-keeping item, not
   a blocker: it re-measures the *instrument*, not this change.
2. **The guardrail shape is wrong for this class of change.** A shared-seam
   change can only ever read a null in `bench_mlx_product_ab`. The release
   OFF/ON pair in §5d is the shape that attributes, and a future task in this
   campaign that touches a shared seam should specify it directly rather than
   inheriting the arm-A/arm-B template.

## 7. Environment ambiguity (recorded per the contract)

The dispatch directive exports `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
but this task targets `Qwen/Qwen3-0.6B`. That path does not exist on this host
(it is a Linux path; this is darwin), so `resolve_snapshot` would take the
`source != model` branch and raise `ValueError: ANE_MODEL_DIR names a different
repository than --model`. Per the worker prompt ("honor TASK.md as the
environment source of truth") I **unset** `ANE_MODEL_DIR`; every run resolved the
pinned HF snapshot
`~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`
(`manifest_sha256=042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`).
This mirrors the ambiguity `runs/mlx-ab-instrument-land/RESULT.md` §8 recorded.

No `pip install`/upgrade was performed; no sidecar, admission wait, host monitor,
or `scripts/quiescent_metal_measure.py` was invoked; every GPU command ran under
`flock /tmp/ane-m1pro-metal.lock`. `python -m omoe.smoke` PASSED before the first
edit and after every edit, including last. Budget: 1 positive gate, 1 negative
control, 2 A/B invocations (both disclosed, §5a), isolated memory probes only.

## 8. Evidence

| artifact | what |
|---|---|
| `evidence/memory_probe.py` | the isolated one-variant-per-process peak instrument (`omoe.mlx_w8_memory_probe.v1`); the archived run's probe was scratch and never committed |
| `evidence/memory-default-before.json` | pristine pre-edit baseline; reproduces the archived anchor byte-for-byte |
| `evidence/memory-default-after.json` | the final shipped build — 2139444948, halves 0.00 MB |
| `evidence/memory-release-off.json` / `-on.json` | the same-build OFF/ON pair behind §5d's latency attribution and §3's corroboration chain |
| `evidence/gate-free-redundant-gate-up.log` | GATE PASS, anchor reproduced exactly |
| `evidence/gate-free-redundant-gate-up-negative-control.log` | CONTROL PASS, convicted 0/128 + 0/64 |
| `evidence/product-ab-null.json` / `.log` | the guardrail A/B (`compile-seams` null): median block 1.022185, CV 2.6453% |
| `evidence/product-ab.json` / `.log` | the mis-specified A/B (`gemv-projection`): median block 1.156708, CV 0.5990% — disclosed, not discarded |
| `evidence/provenance-*.txt` | `uptime` / `vm_stat` around each measurement, provenance only |

TASK-DONE mlx-free-redundant-gate-up

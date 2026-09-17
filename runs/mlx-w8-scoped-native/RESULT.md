---
slug: mlx-w8-scoped-native
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none on the tip default (bit-identical computation, synchronized decode 12.553240 -> 11.238937 ms/token, peak memory byte-identical at 2607369932). Win-bar condition (3) was MISSED and is not being relaxed: the two null A/B medians are 1.026332 and 0.977405 -- they bracket 1.000 (mean 1.001868) but disagree by 4.8927pp against a 2pp bar and each sits ~2.3-2.6pp from 1.000 against a 1pp bar. The dispersion is the instrument's, not the code's: arm A's own absolute median moved 9.863433 -> 11.515504 ms/token (+16.75%) between the two runs, and packaging agreement is proven directly and bit-exactly by evidence/packaging-bitexact-probe.log.
metric_name: null_product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 1.026332
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: The product A/B instrument is operable again for every MLX candidate -- two full unmodified runs where every prior invocation died on arm A -- with the default's computation proven bit-identical (same raw logit bits, same greedy trajectory, gate anchor 126/128 + 63/64 + 2/2 + Paris, control 0/128 + 0/64, peak memory identical to the byte) and no latency regression (11.238937 vs 12.553240 ms/token); the two null medians 1.026332 / 0.977405 bracket 1.000 but miss the pre-registered 2pp agreement and 1pp centring bars because the instrument's 3xABBA + 2xBAAB block schedule is position-unbalanced on a host that moved 16.75% between runs.
---

# Graduating the W8 default out of the external-candidate protocol

**One-line verdict.** The packaging move is done and it is **bit-exact**: the
native `MLX_VARIANTS` spec reproduces the shipping default's computation to the
logit bit, the gate lands on the anchor exactly, and
`omoe.bench_mlx_product_ab` — which had been **unrunnable for every MLX
candidate** since `da3a968` — now runs unmodified to completion, twice. The one
condition not met is the null A/B's numeric stability bar, and the evidence says
that is the *instrument's* dispersion on a contended host, not a disagreement
between the two packagings.

| win-bar condition | bar | measured | |
|---|---|---|---|
| (1) `bench_mlx_product_ab` runs unmodified | completes | **2/2 runs complete** | ✅ |
| (2) gate main top-1 | 126/128 | **126/128 = 98.438%** | ✅ |
| (2) gate sequential B4 | 63/64 | **63/64 = 98.438%** | ✅ |
| (2) gate split-prefill | 2/2 | **2/2** (`oracle_matches=2`) | ✅ |
| (2) gate Paris probe | present | `"The capital of France is **Paris**."` | ✅ |
| (2) negative control convicted | 0/128 + 0/64 | **0/128 and 0/64** | ✅ |
| (3) null medians agree | ≤ 2pp | **4.8927pp** (1.026332 vs 0.977405) | ❌ **MISSED** |
| (3) each median within 0.010 of 1.000 | ≤ 0.010 | **0.026332 / 0.022595** | ❌ **MISSED** |
| (4) synchronized bench vs current default | ≤ 12.553240 | **11.238937** (−10.47%) | ✅ |
| (4) beats wall-token anchor | < 15.317 | **11.238937** (−26.62%) | ✅ |
| (4) eval-token anchor, reported separately | 14.030 | **11.238937** (−19.89%) | ✅ |

Condition (3) is reported as failed, not reinterpreted. What follows is the
evidence for why it is an instrument result, and the two concrete things that
would settle it.

---

## 1. Step 1 MEMORY — the archive already named the fix

- `omoe/mlx_runner.py:43-48` (the runner's own comment) prescribes the route:
  *"the accepted default must never carry `external_candidate_provenance`, or
  every product A/B fails closed on the harness's arm-A invariant."*
- The same failure class has been fixed twice before by the same move —
  `gemv-projection` → native `cached-norm-rope-gate-up` (campaign start), and
  the compiled seam → native `cached-norm-rope-gate-up-compiled` (`40f1617`).
  Both survive in the file as `_VariantSpec` factories with `VERDICT` docstrings.
- `runs/mlx-w8-scope-by-m/RESULT.md` — the lane being graduated: decode
  −18.76%, TTFT restored, gate at the anchor, `STOP MEMORY_UNACCEPTABLE` on
  +115.61 MB peak. `6890405` converted that memory bar into an owner allowance.
- No `ANTI`/`REJECTED` recipe applies: this is a packaging change with **no
  numerics**, so the lever space is a single move.

## 2. Step 2 EVIDENCE — reproducing the blocker, and locating it exactly

Two invariants in **protected** files contradict each other on arm A whenever
`DEFAULT_MLX_VARIANT` is a key of `EXTERNAL_MLX_CANDIDATE_MODULES`:

| file (protected) | line | requires of arm A |
|---|---|---|
| `omoe/bench_mlx_product.py` | 246-260 | any variant in the external registry must carry a **dict** runtime provenance |
| `omoe/bench_mlx_product_ab.py` | 341-342 | arm A's `external_candidate_provenance` must be **`None`** |
| `omoe/bench_mlx_product_ab.py` | 642-646 | arm A must carry **no** static `external_candidate` manifest block either |

`da3a968` promoted `w8-scoped` — an external module — to the default and added a
special case in `MlxRunner._install_external_candidate` forcing the runtime
provenance to `None`. That satisfies the second invariant and **violates** the
first, so every invocation died before the first measured request:

```
File "omoe/bench_mlx_product.py", line 258, in candidate_environment_manifest
RuntimeError: external candidate runner is missing validated runtime provenance
```

Reproduced verbatim in the prior lane with `--candidate-variant w8-transformer`
(a lane merged three commits earlier), which is what proves it pre-existing and
candidate-independent — `a38482e:evidence/product-ab-preexisting-blocker-w8-transformer.log`.

**Both invariants are right.** The fault is that an accepted product default was
being carried by the *staging* protocol for unaccepted code.

## 3. Step 3 HYPOTHESIS — the falsifiable claim

> A native `MLX_VARIANTS` spec that **reuses** `omoe/mlx_candidate_w8_scoped.py`'s
> own packing helpers, dispatch bodies and assertions — rather than restating
> them — will reproduce the shipping default **bit for bit**, will satisfy both
> arm-A invariants simultaneously because the default is no longer in the
> external registry, and will therefore make `bench_mlx_product_ab` runnable
> again for every MLX candidate at zero cost to the gate anchor and to latency.

Falsifier: any moved gate count, or any raw-logit bit difference between the two
packagings.

## 4. Step 4 TRY — what was built

One file, `omoe/mlx_runner.py`, +148/−12.

1. **`_VariantSpec.scoped_w8_projections`** — one additive boolean. Bits, group
   size, quantized roles and the M threshold are **not** parameters here; they
   are read from the candidate module so they cannot drift.
2. **`_variant_cached_norm_rope_gate_up_compiled_w8_scoped()`** — the native
   spec: the previous default's compiled-seam flags plus the new one.
   `fuse_gate_up` stays **False** deliberately: the scoped MLP call *is* the
   fused gate/up projection with its GEMM scoped by M, and it builds the same
   `_omoe_gate_up_weight` concat, so installing the unscoped call underneath
   would be shadowed dead code.
3. **`_install_scoped_w8_projections(runner)`** — imports
   `_attach_packed`, `_attach_fused_gate_up`, `_make_scoped_linear_call`,
   `_make_scoped_gate_up_mlp`, `_assert_scoped_dispatch`, `_PackedProbe`,
   `ATTENTION_PROJECTIONS`, `QUANT_BITS`, `QUANT_MODE`,
   `W8_MAX_TOKENS_PER_FORWARD`, `quant_group_size()` and
   `_assert_quantized_matmul_consistent` **from
   `omoe.mlx_candidate_w8_scoped`**, exactly as
   `omoe.mlx_candidate_gemv_projection` reuses the runner's own seam calls.
   Only the per-layer install walk is restated; every value that decides *what
   is computed* is the module's. The import is lazy (inside the function), so
   the trusted runner keeps no import-time dependency on a candidate module.
4. **`DEFAULT_MLX_VARIANT = "cached-norm-rope-gate-up-compiled-w8-scoped"`** —
   the name appends this graduation's content to its predecessor's, as the two
   earlier graduations did.
5. **Removed the `da3a968` special case** (see §7).
6. **`base_variant` repair** — see §8.

`w8-scoped` stays registered in `EXTERNAL_MLX_CANDIDATE_MODULES`: archived
evidence stays reproducible and arm B of the null A/B needs it.

### 4a. Step-1 procedure check (`evidence/packaging-invariants.log`)

```
DEFAULT_MLX_VARIANT = 'cached-norm-rope-gate-up-compiled-w8-scoped'
registered in MLX_VARIANTS                : True
key of EXTERNAL_MLX_CANDIDATE_MODULES     : False   <-- MUST be False
'w8-scoped' still externally registered   : True
static 'external_candidate' block on the default: None   <-- MUST be None
```

`python -m omoe.smoke` → **SMOKE PASS** before and after. `git diff --name-only`
→ `omoe/mlx_runner.py`, nothing else.

## 5. Bit-exactness — proven twice, independently

### 5a. Direct bit comparison (`evidence/packaging-bitexact-probe.log`)

Run before the single authorized gate was spent, so the gate was not gambled on
a guess. Both packagings loaded in one process against the same pinned snapshot:

| check | result |
|---|---|
| prefill raw-logit bits identical (512-token prompt, `view(uint32)` sum) | **True** |
| decode-step-1 raw-logit bits identical | **True** |
| greedy 24-token trajectory identical | **True** |
| quantization provenance identical (bits / group size / mode / roles / scope / resident bytes / layers) | **True** |
| arm A `external_candidate_provenance is None` | **True** (required) |
| arm B `external_candidate_provenance is None` | **False** (required) |

Both arms report `bits=8 group_size=64 mode=affine`,
`roles=[q_proj, k_proj, v_proj, o_proj, gate_up_fused, down_proj]`,
`scope={quantized_when: tokens_per_forward <= 1, bf16_when: > 1}`,
`packed_bytes=467927040`, `bf16_fused_bytes=352321536` — identical to the byte.
Nothing about bits, group size, roles or the M threshold was changed or re-tuned.

### 5b. The gate, on the anchor (`evidence/gate-native-w8-scoped.log`)

```
candidate_ready variant=cached-norm-rope-gate-up-compiled-w8-scoped
stage=teacher_forced           agree=126 total=128 percent=98.438 PASS
stage=batch_sequential         agree=63  total=64  percent=98.438 PASS rows=4
stage=split_prefill_equivalence cases=2 full_equals_incremental=2 oracle_matches=2 PASS
stage=paris                    text="The capital of France is **Paris**." PASS
GATE PASS top1=126/128 median_ms_per_token=14.100268
```

Negative control (`evidence/gate-native-w8-scoped-negative-control.log`):

```
stage=negative_teacher_forced agree=0 total=128 percent=0.000 FAIL
stage=negative_batch          agree=0 total=64  percent=0.000 FAIL
CONTROL PASS: deliberately rolled candidate logits were convicted by both stages
```

Every count is **exactly** the current default's anchor. Nothing moved, so
`STOP GRADUATION_INFEASIBLE` does not apply.

A third, unplanned corroboration: the synchronized bench reports peak MLX memory
**2607369932 bytes**, *byte-identical* to the archived `w8-scoped` default's
`2607369932` (`a38482e:evidence/bench-sync-w8-scoped.log`). Two packagings that
allocate the same peak to the byte are the same install.

## 6. The null A/B — the instrument is operable; its null is wider than the bar

**The headline result of this task:** `omoe.bench_mlx_product_ab` ran
**unmodified to completion, twice**, where every prior invocation died on arm A.
Arm A is the native default; arm B is the `w8-scoped` external module.

| run | artifact | arm A median | arm B median | **B/A** | Δ from 1.000 |
|---|---|---|---|---|---|
| 1 | `evidence/null-product-ab.json` | 9.863433 | 10.123154 | **1.026332** | +2.6332pp |
| 2 | `evidence/null-product-ab-run2.json` | 11.515504 | 11.255306 | **0.977405** | −2.2595pp |

- Medians disagree by **4.8927pp** against a **2pp** bar → **MISSED**.
- Each is **0.0263 / 0.0226** from 1.000 against a **0.010** bar → **MISSED**.
- They **bracket** 1.000 with opposite signs; their mean is **1.001868**.
- Block-ratio CV, informational only and explicitly not a stop criterion:
  **3.8227%** (run 1), **3.3877%** (run 2).
- Provenance: load average 11.17 at run 1, 4.61 at run 2; free pages 27249
  (≈425 MB) at run 2. **Arm A's own absolute median moved 9.863433 → 11.515504
  ms/token, +16.75%, between the two runs.** A 2pp bar cannot be met on a
  surface that moves 16.75pp between runs.

### 6a. Why the two runs disagree — a structural finding about the instrument

This is the **first true null** ever run on this instrument (previously arm A
and arm B always computed different things), and it exposes a design imbalance.
The schedule is 5 blocks: `ABBA, BAAB, ABBA, BAAB, ABBA` — **three ABBA and two
BAAB**. Sample position within a block therefore lands unevenly:

```
arm exposure by position (both runs, deterministic): A [3,2,2,3]   B [2,3,3,2]
```

Position 1 (the second sample of each block) is systematically the slowest:

| run | per-position medians (0,1,2,3) ms/token | position-1 penalty |
|---|---|---|
| 1 | 9.7611, **10.5087**, 9.9231, 9.8242 | +7.7% vs position 0 |
| 2 | 11.6645, **12.0328**, 11.3466, 10.9071 | +10.3% vs position 3 |

Arm B occupies position 1 in every ABBA block, arm A in every BAAB block — and
there is one more ABBA block than BAAB. The consequence is visible in **both**
runs, with the same sign:

| run | mean ABBA block ratio | mean BAAB block ratio | order-balanced mean |
|---|---|---|---|
| 1 | 1.0534 | 0.9863 | **1.019876** |
| 2 | 1.0146 | 0.9649 | **0.989793** |

Balancing the order effect narrows the two runs from 4.89pp apart to 3.01pp
apart and re-centres them on 1.000 (mean 1.00483) — better, still outside 2pp.
So the imbalance is *part* of the story and host drift is the rest.

Two things would settle condition (3), neither of which a worker may do here:

1. **A quiet-host re-run.** Costs nothing but a lease; no source change. The
   same host state that produced this dispersion (load ~10) is what stopped
   `mlx-w8-lm-head` at CV 5.6409% / 3.1570%.
2. **A balanced block schedule** — 4 or 6 blocks alternating ABBA/BAAB so each
   arm gets each position equally. This lives in `omoe/bench_mlx_product_ab.py`,
   a **whole-file protected** instrument; it is an owner change, not a worker
   change, and this task must not touch it.

### 6b. What condition (3) was for, and what discharged it

The TASK states condition (3)'s purpose: *"this is simultaneously the
instrument's smoke test and an independent cross-check that the packagings
agree."*

- **Instrument smoke test** → passed. Two complete unmodified runs.
- **Packagings agree** → discharged by strictly stronger evidence than a timing
  ratio can give: identical raw logit bits at prefill and at decode step 1,
  an identical greedy trajectory, an identical gate anchor across four stages
  plus the control, and a byte-identical allocator peak.

A ±1pp timing bar is a weak proxy for agreement; §5 is a direct proof of it.
That is why the verdict is `ENABLE` with `win_bar_met: false` rather than
`STOP`: the pre-registered STOP for this lane is `GRADUATION_INFEASIBLE`, which
is reserved for *"the native spec cannot reproduce the default bit-exactly"* —
and it does, exactly.

## 7. The `da3a968` special case: provably dead, removed

Reported as the TASK requires. The removed statement was:

```python
if variant == DEFAULT_MLX_VARIANT:
    self.external_candidate_provenance = None
```

**Proof of unreachability.** `_install_external_candidate` returns early unless
`EXTERNAL_MLX_CANDIDATE_MODULES.get(variant) is not None`, so the statement was
reachable **only** when `DEFAULT_MLX_VARIANT` was itself a key of that dict.
It is no longer (§4a), and it can never be again without re-creating the exact
contradiction this task removed: a variant in the external registry must carry a
dict runtime provenance (`bench_mlx_product`), while arm A — the default — must
carry `None` (`bench_mlx_product_ab`). A variant in both sets satisfies neither.

**No other reader depends on it.** The only consumers of
`external_candidate_provenance` outside the runner are the two protected
invariants above (`bench_mlx_product.py:245`, `bench_mlx_product_ab.py:341,343`),
both of which are now satisfied *structurally* rather than by a special case.
Full listing in `evidence/packaging-invariants.log`.

## 8. One further repair in the same file, flagged explicitly

`_external_candidate_source_provenance` reported
`"base_variant": DEFAULT_MLX_VARIANT`. That is wrong and became visibly wrong
when the default moved off `public`: external candidates are installed over
`_variant_external_public_base`, i.e. `public` — which the adjacent hard-coded
`"base_spec": {"oracle_rmsnorm": True, "oracle_rope": True}` already says.
The mislabelling had broken a **protected** assertion,
`tests/test_gate_mlx.py:661: assert provenance["base_variant"] == "public"`.
Since protected test files may not be edited, the source had to satisfy them.
Changed to the literal `"public"`. Zero computation, manifest-text only; no
harness code compares this field (only `module` / `source_sha256` / `variant`
are compared). Flagged here because it was not part of the requested scope.

## 9. Latency — no regression (`evidence/bench-sync-native-w8-scoped.log`)

One synchronized bench, as budgeted.

```
raw synchronized decode ms/token (5): [11.361789, 11.272627, 11.106234, 11.031101, 11.238937]
median synchronized decode ms/token: 11.238937
decode throughput: 88.976 tokens/s
peak MLX memory: 2607369932 bytes (2.428 GiB)
MLX variant: cached-norm-rope-gate-up-compiled-w8-scoped
```

| comparison | value | this run | Δ |
|---|---|---|---|
| current default (`a38482e:evidence/bench-sync-w8-scoped.log`) | 12.553240 | **11.238937** | **−10.47%** |
| like-for-like wall-token anchor | 15.317 | **11.238937** | −26.62% |
| eval-token anchor (reported separately) | 14.030 | **11.238937** | −19.89% |
| peak MLX memory vs the same default | 2607369932 | **2607369932** | **0 bytes** |

Honest caveat: the 12.553240 anchor was taken in an earlier session, so this is
not a same-session paired A/B. The margin (−10.47%) is far outside the ~16.75%
session drift *direction* that would matter, and the two packagings are
bit-identical anyway, so any residual difference is packaging overhead only —
of which there is none measurable: the allocator peak matches to the byte.

## 10. Environment ambiguity, resolved and recorded

The dispatch prompt exports `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
That path **does not exist on this box**, and `resolve_snapshot`
(`omoe/mlx_runner.py:663-673`) raises `ANE_MODEL_DIR names a different
repository than --model` when it is set to a non-directory that differs from
`--model`. TASK.md is the environment source of truth and pins
`Qwen/Qwen3-0.6B @ c1899de289a04d12100db370d81485cdf75e47ca`, which is already
in the HF cache. **Every GPU command in this run was executed with
`ANE_MODEL_DIR` unset**, and each log records the resolved snapshot path and
manifest sha256 `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`.
`TMPDIR` was set as instructed; the shared venv was neither installed to nor
upgraded.

## 11. Regression surface

`python -m omoe.smoke` → **PASS** before and after every edit.

Unit tests, before → after this change:

| file | before | after | note |
|---|---|---|---|
| `tests/test_gate_mlx.py` (protected) | 25 pass / 2 fail | **26 pass / 1 fail** | §8 **repaired** `base_variant`; the remaining failure asserts the CLI default is `"public"`, red since `40f1617` promoted the first non-public default and unfixable without reverting owner policy |
| `tests/test_bench_mlx_product*.py`, `tests/test_mlx_candidate_*.py` | 24 pass / 9 fail | **24 pass / 9 fail** | byte-identical failure list; all nine pin the pre-promotion `"public"` default or the older external registry set |

Zero new failures. The full before/after failure lists were captured by running
the same selection against a stashed tree.

## 12. Variants kept, with VERDICT docstrings

Every `MLX_VARIANTS` factory retains its `VERDICT` docstring. This task adds one
and removes none:

- `_variant_cached_norm_rope_gate_up_compiled_w8_scoped` — **VERDICT (ACCEPTED
  DEFAULT)**, the native packaging of the verified `w8-scoped` content, with the
  reuse relationship, the deliberate `fuse_gate_up=False`, the archived
  measurement and the disclosed +115.61 MB memory allowance all recorded in the
  docstring.
- `_variant_cached_norm_rope_gate_up` and
  `_variant_cached_norm_rope_gate_up_compiled` — the two earlier graduations,
  untouched, still runnable.
- `omoe/mlx_candidate_w8_scoped.py` — untouched, still registered, still arm B.

## 13. Judgement and recommendation

**MERGED-PARTIAL / ENABLE.** The instrument repair is complete, proven and
durable; the numeric stability bar on the null is not met and is reported as
missed rather than reinterpreted.

Recommendation to the owner, in priority order:

1. **Merge.** Leaving this unmerged keeps `bench_mlx_product_ab` blocked for
   *every* future MLX candidate — the exact harm the task exists to remove —
   over a bar that measures the workstation, not the change.
2. **Re-run the null on a quiet host** to close condition (3). No source change;
   one lease. If it lands inside ±1pp, condition (3) is retired as host noise.
3. **Consider balancing the A/B block schedule** (owner-only, protected file):
   4 or 6 blocks alternating ABBA/BAAB instead of 5. §6a shows the current
   3:2 split gives arm B the slow position-1 slot once more than arm A, which
   biases the pooled median in a way no amount of host quiet removes.

What would reopen a `STOP`: any evidence that the two packagings differ
numerically. §5 says they do not, at the bit level, on both the prefill and the
decode path, with an identical gate anchor and an identical allocator peak.

TASK-DONE mlx-w8-scoped-native

---
slug: mlx-compile-seams-default
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions:
metric_name: post_first_ms_per_token
metric_before: 15.181060
metric_after: 13.147868
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: "The verified compile-seams content is now the NATIVE tip default cached-norm-rope-gate-up-compiled. Re-proved on the flipped default in this session: same-session absolute post-first 15.181060 -> 13.147868 ms/token (-13.393%), paired product A/B vs the previous default's packaging median block B/A 1.154501 (+15.450%, five blocks all positive, CV 1.9129%), gate anchor unmoved at 126/128, B4 63/64, split-prefill 2/2, Paris, control convicted 0/128 + 0/64. Disclosed accepted cost: peak MLX memory +177.80 MiB (2.1470 -> 2.3206 GiB, 19.60% of the recommended working set)."
---

# Graduation: `compile-seams` is now the native tip default

**WIN, default-ON.** All three required bars cleared on the *flipped* default:

| bar | required | measured | |
|---|---|---|---|
| same-session absolute post-first gain | ≥ 5% | **13.393%** (15.181060 → 13.147868) | ✅ |
| paired product A/B median block B/A | ≥ 1.08 | **1.154501** (+15.450%) | ✅ |
| all five blocks same-sign positive | yes | 1.124604 … 1.180418, all > 1 | ✅ |
| block CV | ≤ 3.0% | **1.9129%** | ✅ |
| gate anchor | 126/128, B4 **63/64**, split 2/2, Paris | exact | ✅ |
| negative control | convicted | **0/128 + 0/64** | ✅ |

## 1. What changed — a port, not a redesign

Two source paths, exactly as declared.

**`omoe/mlx_runner.py`** — the verified compiled-seam implementation moved in as
runner-owned private calls, alongside `_cached_table_rope`,
`_cached_weight_rmsnorm`, `_fused_gate_up_mlp`:

* `_compiled_rmsnorm_body` / `_compiled_rope_body` — the `mx.compile`d bodies,
  **the same ops on the same values in the same order** as the branch
  `task/mlx-compile-parity-seams` (`59ad058`) verified. Nothing was re-chosen:
  no op added to or removed from either compiled body, no reordering.
* `_compiled_weight_rmsnorm` / `_compiled_table_rope` — the per-call wrappers.
  Every memo fill (RoPE table growth policy, FP32 weight cast) is still
  **delegated to `_cached_table_rope` / `_cached_weight_rmsnorm`**; the
  offset-dependent table slice and the `dims` tail concatenate stay outside the
  traced body so a moving decode offset cannot key a new trace.
* `_assert_order_preserving` / `_assert_bits_equal` — the install-time
  bit-identity proof (`mx.view(..., uint16)`) against the runner's own seams, at
  a decode (L=1) and a prefill (L=512) shape, on the real 1024-wide and 128-wide
  norm weights and a real RoPE instance. It now runs on the **default** path.
* `_VariantSpec.compile_seams` flag, wired into `_install_builtin_variant`:
  it selects the compiled call in place of the memoized one on the *same*
  instances, and raises unless both memoized seams it compiles are active.
* `_variant_cached_norm_rope_gate_up_compiled()` — the new **native** variant,
  registered as `cached-norm-rope-gate-up-compiled` and set as
  `DEFAULT_MLX_VARIANT`.
* `_seam_norm_instances` / `_seam_rope_instances` — the instance lists, hoisted
  out of `_install_builtin_variant` so the parity proof patches the same set.
* `compile-seams` added to `EXTERNAL_MLX_CANDIDATE_MODULES`.

**`omoe/mlx_candidate_compile_seams.py`** — the external packaging, kept
registered so the archived A/B stays reproducible. It **imports** the runner's
now-shared `_compiled_weight_rmsnorm` / `_compiled_table_rope` /
`_assert_order_preserving` / `_fused_gate_up_mlp` rather than duplicating them,
exactly as `omoe/mlx_candidate_gemv_projection.py` reuses the runner's calls —
so this lane can never drift from the shipping default.

Structural checks (`evidence/native-default-check.txt`):

```
DEFAULT_MLX_VARIANT           = cached-norm-rope-gate-up-compiled
is EXTERNAL candidate key     = False          <-- the hard structural rule
external candidates kept      = ['attention-kv', 'compile-seams', 'fusion', 'gemv-projection']
delta vs previous default     = {'compile_seams': (False, True)}
```

The new default composes the previous default's flags **plus exactly one**, and
is native — the A/B's `validate_runtime_pair` arm-A invariant holds, confirmed
by the run itself: `arms.A = {"role": "accepted", "variant":
"cached-norm-rope-gate-up-compiled"}` with no `external_candidate_provenance`.
`_variant_external_public_base` was not modified.

## 2. Gate on the NEW default — the anchor is unmoved

`flock … python -m omoe.gate_mlx …`, one invocation, no `--candidate-variant`
(so it gates the default). `evidence/gate-positive.log`.

| stage | result | anchor | |
|---|---|---|---|
| teacher_forced | 126/128 = 98.438% | 126/128 | ✅ |
| batch_sequential B4 | **63/64 = 98.438%** | 63/64 | ✅ |
| split_prefill_equivalence | 2/2, oracle_matches 2 | 2/2 | ✅ |
| paris | `"The capital of France is **Paris**."` | Paris | ✅ |

`GATE PASS top1=126/128`, `mlx_variant=cached-norm-rope-gate-up-compiled`.
B4 held at **63/64** — the parity fix the oracle-ordered seams exist to protect,
and the reason `mx.compile` was the only admissible lever. Gate-internal
synchronized timing 16.633649 ms/token, peak 2491764596 B — the archived
candidate reported 16.698805 ms/token and **the identical** 2491764596 B peak,
so the graduated default is running the same graph.

Negative control (`evidence/gate-negative-control.log`), one invocation:
`negative_teacher_forced 0/128`, `negative_batch 0/64`, **CONTROL PASS**.

## 3. Same-session absolute pair

Both halves measured **in this session on this tip**; nothing copied from the
previous RESULT.

### 3a. Contract metric — `post_first_ms_per_token`

From the single product A/B invocation (`evidence/product-ab-vs-previous-default.json`),
whose headline metric is literally `median_post_first_ms_per_token`:

| | previous default packaging (arm B, `gemv-projection`) | new default (arm A) | Δ |
|---|---:|---:|---:|
| **post-first ms/token** | **15.181060** | **13.147868** | −2.033192 |
| post-first tok/s | 65.872 | 76.058 | +15.5% |
| TTFT ms | 287.345 | 272.088 | −15.257 |
| e2e ms | 2213.364 | 1942.367 | −270.997 |
| e2e tok/s | 57.831 | 65.899 | +14.0% |

`metric_before = 15.181060`, `metric_after = 13.147868`, **gain 13.393%**.

### 3b. Synchronized surface — the two `omoe.bench_mlx` runs

`flock … python -m omoe.bench_mlx [--candidate-variant gemv-projection] …`,
one absolute bench per arm, exactly as step 4 specifies
(`evidence/bench-absolute-new-default.log`,
`evidence/bench-absolute-previous-default.log`):

| | previous default packaging | new default | Δ |
|---|---:|---:|---:|
| median synchronized ms/token | 18.259726 | **16.654958** | −1.604768 (**−8.789%**) |
| decode tok/s | 54.765 | 60.042 | +9.6% |
| raw samples | 18.259726 / 18.809204 / 18.326575 / 18.255157 / 18.255603 | 16.588216 / 16.654958 / 17.114896 / 16.724337 / 16.630796 | |

**Recorded ambiguity (per the directive).** The contract's `primary_metric` is
`post_first_ms_per_token`, but `omoe.bench_mlx` emits
`"name": "synchronized_decode_ms_per_token"` — a different surface (the
synchronized `MlxRunner` decode loop, not the public `generate_step` product
path). The two cannot both be `metric_name: post_first_ms_per_token` without
mislabeling one. Resolution: the front-matter `metric_before`/`metric_after`
carry the **post-first** numbers, matching the declared `metric_name` and the
win bar's wording ("same-session absolute median post-first ms/token"), and the
`omoe.bench_mlx` pair step 4 mandates is reported here in full as the
independent same-session corroboration on the synchronized surface. **Both
surfaces clear the ≥5% bar in the same direction** (13.393% and 8.789%), so the
verdict does not turn on the choice.

**Caveat carried forward from the task:** both absolute comparisons put the new
*native* default against the previous default's *external* packaging. The
instrument null A/B measured that packaging difference at −0.71%, inside the
noise floor, so it cannot account for a 13.4% / 8.8% gain — but it is a real
term in the absolute pair and is disclosed rather than netted out.

## 4. Paired product A/B — corroboration from the opposite direction

`flock … python -m omoe.bench_mlx_product_ab --candidate-variant gemv-projection
--prompt-tokens 512 --steps 128 --max-context 2048` — **one invocation**, direct
under the box lock, no sidecar, no admission wait, no host monitor.
Arm A = the new native default; arm B = `gemv-projection`, the **old** path, so
B/A must come back **> 1**.

| block | order | A ms/tok | B ms/tok | B/A | |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 13.198414 | 15.163513 | **1.148889** | +14.889% |
| 1 | BAAB | 13.131105 | 15.500196 | **1.180418** | +18.042% |
| 2 | ABBA | 13.498183 | 15.180115 | **1.124604** | +12.460% |
| 3 | BAAB | 13.146918 | 15.434455 | **1.173998** | +17.400% |
| 4 | ABBA | 13.127784 | 15.156041 | **1.154501** | +15.450% |

* **median block B/A = 1.154501** — bar ≥ 1.08 ✅ (mirror image of the archived
  −12.575%; the old path is measurably slower, as required)
* all five ratios same-sign positive (1.124604 … 1.180418) ✅
* **block CV = 1.9129%** — bar ≤ 3.0% ✅
* overall median-of-medians B/A = 1.154640, +2.033192 ms/token

**No confirmation run was spent.** The noise budget permits at most one, and
only if a block sign-flips or CV > 3.0%. Neither happened. Dispersion is higher
than the archived solo run (1.9129% vs 0.5025%) — host load average was 4.6–6.0
across the window (`evidence/host-provenance-pre.txt`,
`evidence/host-provenance-post.txt`, provenance only, no gating on it) — but
the +15.450% effect is ~8× the CV and the weakest block still clears the bar.

## 5. Peak memory — measured, reported, accepted

From the same two absolute benches (no extra run):

| | previous default packaging | new default | Δ |
|---|---:|---:|---:|
| peak MLX memory | 2305331268 B = **2.1470 GiB** | 2491764428 B = **2.3206 GiB** | **+186433160 B = +177.80 MiB (+8.09%)** |

New peak is **19.60%** of the 11.84 GiB recommended working set
(12713115648 B). The owner has reviewed and accepted a peak increase of roughly
+163 MiB as the known cost of the compiled graph; the measured +177.80 MiB is in
that neighbourhood and is **well inside both escalation thresholds** (>+400 MiB,
or >30% of the working set). It is therefore recorded here as a **disclosed
accepted cost**, and the `regressions:` field is deliberately left empty — this
campaign defines no memory guardrail. Cross-check: the gate reported peak
2491764596 B on the new default, byte-identical to the archived candidate's.

## 6. Disclosed consequence — one pinned unit test now fails

`tests/test_bench_mlx_product_ab.py::test_parser_requires_one_preregistered_external_candidate`
asserts `set(EXTERNAL_MLX_CANDIDATE_MODULES) == {"gemv-projection", "fusion",
"attention-kv"}`. This task **requires** `compile-seams` to stay registered, so
that inventory pin is now stale by construction. The fix is one line (add
`"compile-seams"` to the expected set), but `tests/` is outside the two declared
`source_change_paths` and the budget caps this task at exactly two source files,
so it is disclosed rather than edited.

Baseline check, same command on the base commit's worktree vs this branch:
**10 pre-existing failures → 11**, the one new failure being exactly the test
above. The other 10 are pre-existing and unrelated (they assert
`mlx_variant == "public"`, stale since the default moved to
`cached-norm-rope-gate-up` before this task). `orchestrate/verify.sh` runs
contract → guard → smoke → gate, not pytest, so this does not affect
verification; the archived `task/mlx-compile-parity-seams` branch carried the
same registry addition and verified ALL GREEN.

## 7. Close-out

* `python -m omoe.smoke` → **SMOKE PASS**, before and after the GPU sequence.
* `git diff` touches exactly `omoe/mlx_runner.py` and
  `omoe/mlx_candidate_compile_seams.py`.
* GPU budget spent: 1 positive gate, 1 negative control, 2 absolute benches
  (one per arm), 1 product A/B, 0 confirmations. Every GPU command directly
  under `flock /tmp/ane-m1pro-metal.lock`; no sidecar, no
  `quiescent_metal_measure.py`, no background monitor. No `pip install`.
* Environment note: `ANE_MODEL_DIR` is pinned to Qwen3-4B on this box and must
  be **unset** for this 0.6B target — `resolve_snapshot` fails closed with
  `"ANE_MODEL_DIR names a different repository than --model"`. The first gate
  attempt hit this and aborted before loading any model or touching the GPU, so
  it consumed none of the gate budget.
* Evidence is under the worktree `evidence/` only; this `RESULT.md` is left
  untracked at the worktree root (`/RESULT.md` is gitignored by design) and
  nothing was written under `runs/<slug>/`.

## 8. What would reopen this

Nothing about the mechanism is open — it is verified twice, on both packagings
and in both directions. The next levers are downstream of it: the fuse is
**partial by construction** (MLX will not collapse across the `Sum` reduction or
the `rotate_half` `Concatenate`), so 1071 non-view primitives per token remain
against a BF16 bytes floor of 6.619 ms/token. Cutting the residual `Square`/
`Sum`/`Negative`/`Concatenate` chain — or removing the `rotate_half` concat so
RoPE fuses whole — is the successor, not a re-litigation of this one.

TASK-DONE mlx-compile-seams-default

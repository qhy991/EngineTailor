---
slug: mlx-v2-fusion-host-dispatch
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
stop_reason: host_contention
summary: fusion gate-PASSes bit-exactly and shows a stable ~4.7% unquiesced product dry-run, but the authoritative quiescent product-A/B sidecar admitted 0/30 windows so no MEASURED_PRODUCT_AB exists.
---

# RESULT — `mlx-v2-fusion-host-dispatch` (cell 11, backlog M3F)

**Verdict: STOP — `host_contention` (`BASELINE_UNTRUSTED`).** The candidate is
correct and installed (gate PASS, bit-exact, control convicted) and a stable
*unquiesced* product-A/B dry-run points at `PRODUCT_HOST_DISPATCH_HIDDEN`
(~4.7% < 5%), but the box could not be quiesced (0/30 admitted windows), so the
**authoritative `MEASURED_PRODUCT_AB` was never produced** and neither a WIN nor
the substantive HIDDEN verdict can be *claimed*. The mechanism hypothesis is
**unresolved, not falsified.** The `fusion` candidate is kept on the branch,
default-OFF, for re-scoring on a quiescent host.

## Decision-protocol trace (memory → evidence → hypothesis → try → judge)

**MEMORY.** `parity-seam-table-memoization` (WIN, KEPT/archive-only, default-OFF)
recovered −6.310% on the *synchronized adapter* path via a bit-exact
primitive-count reduction (RoPE cos/sin table memoization −5.71% carries it;
RMSNorm FP32 weight-cast −0.25% is below drift). The product path was never
measured with a variant installed — the stock bench "installs no variant" (the
contract defect M3F exists to fix). M1P found `generate_step` pipelines host
dispatch under `mx.async_eval` (indirect attribution: 0.0076% removable
boundary). REJECTED and not re-run: universal QKV fusion (main 126→125,
K/V not bit-identical), projection remedies, RMSNorm-weight-cast as a standalone
lever.

**EVIDENCE (profile-first, this box, today).** `omoe.profile_mlx --candidate-variant
public` (`evidence/profile-adapter-public.json`): steady decode **19.489
ms/token**, `async_schedule` 12.903 ms (**62.52%**) + `lazy_graph_build` 3.063 ms
(**14.84%**) = **77.39% host/control ceiling**, `sync_wait` only 22.61% →
**dispatch-bound confirmed today** (recipe precondition #1 holds; box noisier
than the 16.44 ms/token historical baseline). `omoe.profile_mlx_stock` could not
re-run: its stored baseline
(`runs/qwen3-06b-m1pro-mlx-stock-path-profile/evidence/stock-product-baseline.json`)
is **schema-incompatible** with the reconciled harness (`ValueError: baseline
schema mismatch`) — flagged for the manager to re-cut. Product-path residence
therefore rests on M1P + the direct A/B below.

**HYPOTHESIS (falsifiable).** Installing the bit-exact RoPE-table +
RMSNorm-weight memoization into the model instance that public `generate_step`
runs removes 7,168 RoPE-table rebuilds and 113×N weight casts per request and
moves the paired product-A/B median block B/A ratio by **≥5%** (WIN) — *or*
`mx.async_eval` overlaps the freed host dispatch and it moves **<5%**
(`PRODUCT_HOST_DISPATCH_HIDDEN`).

**TRY.** `omoe/mlx_candidate_fusion.py` (`CANDIDATE_VARIANT="fusion"`,
`install(runner)→cleanup`) patches the **selected runner's own** rope + norm
instances via `runner.install_private_call` (no global class patch;
`global_class_patch_allowed` False) on top of the accepted-public
oracle-norm/rope base, **reusing** the runner's verified bit-exact
`_cached_table_rope` / `_cached_weight_rmsnorm` (no new numerics). Focused test
`tests/test_mlx_candidate_fusion.py`: 5/5 PASS incl. MLX bit-exactness across the
1024-row table growth boundary. `omoe.smoke` PASS before and after.

**JUDGE.** Gate green and bit-exact; adapter reduction reproduced; product
dry-run stable at ~4.7% — but the authoritative quiescent sidecar refused
admission. Per the task's step-4 protocol this is a STOP on `host_contention`,
**not** an automatic second sidecar against unchanged structural contention.

## Gate (numerics — the only accept authority), raw Metal lock

| run | teacher-forced | seq B=4 | split-prefill | Paris | decode ms/tok | peak |
|---|---|---|---|---|---|---|
| **fusion** | 126/128 (98.438%) PASS | 63/64 (98.438%) PASS | 2/2 PASS | PASS | 18.488013 | 1.905 GiB |
| public (guardrail) | 126/128 PASS | 63/64 PASS | 2/2 PASS | PASS | 19.543897 | 1.719 GiB |
| fusion `--negative-control` | 0/128 **convicted** | 0/64 **convicted** | — | — | — | — |

`fusion` counts are **identical** to accepted-public → the reduction is
bit-exact at the gate; the negative control proves the gate is discriminative.
Provenance (from the gate JSON): `protocol=omoe.mlx_candidate.v1`,
`module=omoe.mlx_candidate_fusion`,
`source_sha256=93f0d2cff1211d0f46e52768b77606f58abceb48ae573f77d7b049ceca5e39a3`
(pre-docstring-update), `base_variant=public`, `base_spec={oracle_rmsnorm,
oracle_rope}`, `global_class_patch_allowed=false`.

## Adapter A/B (measured, back-to-back gate timing — synchronized path)

`18.488013 / 19.543897 = 0.94600` → **−5.40%** (host dispatch fully exposed;
historical −6.31%). Confirms the primitive reduction does move the wall when the
step is synchronized.

## Product-A/B — authoritative sidecar: NOT MEASURED (`host_contention`)

`scripts/quiescent_metal_measure.py --measurement-kind product-ab` ran the full
`--deadline-seconds 5400` and reported **`NO_QUIESCENT_WINDOW`,
`child_started=false`** (`evidence/quiescence-product-ab.json`). **0 of 30**
calibration windows admitted. Blocker frequency across the 30 windows:

| blocker | windows |
|---|---|
| `foreign_cpu_median_above_limit` | 30/30 |
| `foreign_cpu_p95_above_limit` | 30/30 |
| `swapin_activity` | 30/30 |
| `pageout_activity` | 26/30 |
| `load_above_limit` | 13/30 |
| `disk_io_above_limit` | 6/30 |
| `not_on_ac_power` | 3/30 |

Root cause is **structural, owner-side contention**: co-resident owner
processes (Chrome/Codex, the campaign-manager CLI, a uvicorn server) plus system
daemons (a `duetexpertd` spike) held load at ~7–8 on 8 cores, and memory
pressure (15G/16G used, active swap) drove `swapin/pageout` every window. A
worker may not kill owner/system processes, so the host could not be brought to
the sidecar's quiescence standard — the same 0/30 outcome as the v1 exact-v2
attempt. `evidence/product-ab.json` was never written. **No `MEASURED_PRODUCT_AB`
⇒ no WIN and no authoritative `PRODUCT_HOST_DISPATCH_HIDDEN` claim.** One sidecar
of the ≤2 budget was spent; a second was withheld (no changed conditions; "no
automatic retry").

## Product-A/B — non-authoritative dry-run (signal only, unquiesced)

Direct `omoe.bench_mlx_product_ab --candidate-variant fusion` (raw lock, no
sidecar; `evidence/product-ab-dryrun.json`), 2 warmups/arm + 5 ABBA/BAAB blocks:

- arm A (public) median post-first **16.156542** ms/token; arm B (fusion)
  **15.414135** ms/token; B−A **−0.742** ms/token.
- headline `candidate_over_accepted_ratio` **0.954049** → 4.595%.
- five recomputed paired-block B/A ratios: **[0.948249, 0.953040, 0.954847,
  0.953212, 0.950586]**, **median 0.953040 → 4.696% speedup**.
- **stable** by the sidecar's preregistered limits (CV≈0.0025 ≤ 0.03; MAD/median
  ≈0.0019 ≤ 0.02; max/min≈1.0070 ≤ 1.08) despite the contention — the paired
  ABBA/BAAB design cancels most systematic noise.

This is **not admissible** (unquiesced), but it is the substantive engineering
signal: the −5.40% adapter reduction transfers to **~4.7%** on the product path,
i.e. `mx.async_eval` overlaps ~0.7pp of the freed host dispatch but **not all of
it** (a sharper, directly-measured refinement of M1P's "hidden"). The win bar is
median block ratio ≤ 0.950; the dry-run sat at 0.953 — **just short**.

## Mechanism (why the adapter win shrinks on the product path)

The custom adapter adds `mx.synchronize()` per token → host dispatch is fully on
the critical path, so removing per-token primitives (RoPE table rebuild, weight
cast) is a direct wall cut (−5.40%). Public `generate_step` instead keeps its
`mx.async_eval` one-token lookahead and synchronizes `generation_stream` only at
request boundaries (`docs/MLX-STOCK-BASELINE.md`, "What is actually timed"), so
token N+1's host dispatch overlaps token N's GPU execution. The freed dispatch is
therefore *partially* hidden and the same reduction yields only ~4.7%.

## Kept-variant discipline & budget

`omoe/mlx_candidate_fusion.py` (+ its test) is retained on the branch,
default-OFF, with a `VERDICT (STOP: host_contention)` docstring. `git diff`
touches **only** the two allowed paths. Budget: 1 of ≤2 sidecar runs used; 4
gate-class runs (fusion, public, control, adapter-timing via the same gates) ≤ 4;
no `pip install`/upgrade; no oracle/gate/harness/runner edits.

## Single most-supported next lever (for BACKLOG.md M3F — not self-extended)

1. **Measurement, not mechanism, is the blocker.** Re-run the *exact* `fusion`
   sidecar (already gate-passing and staged) on a **quiescent** host — an
   owner-side Phase-0 quiesce (close Chrome/Codex, pause the campaign CLI +
   uvicorn, relieve memory pressure) is the one action that resolves WIN(≥5%) vs
   `PRODUCT_HOST_DISPATCH_HIDDEN`(<5%). The dry-run predicts HIDDEN.
2. **If a quiescent run confirms <5%:** the product-path ceiling is `async_eval`
   overlap, not primitive count — a ≥5% product win then requires a **GPU-work**
   reduction (fewer/cheaper Metal kernels per token), *not* further host-dispatch
   trimming. Reclassify M3F from `path_bringup` host-dispatch to a GPU-work lever.
3. **Infra:** re-cut `stock-product-baseline.json` for the reconciled
   `profile_mlx_stock` schema so product-path residence is re-profilable.

TASK-DONE mlx-v2-fusion-host-dispatch

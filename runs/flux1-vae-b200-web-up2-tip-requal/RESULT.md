---
slug: flux1-vae-b200-web-up2-tip-requal
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 18.746416091918945
metric_after: 17.293231964111328
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=HELD
direction_id: flux-vae-web-up2-gn-silu-triton
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Fresh exact-tip evidence requalified the already-integrated six-site up2 default and its rollback with green gates, controls, reachability, rounded-residual semantics, and noise-valid timing; this archive-only task changed no source or default."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-up2-tip-requal/authority.json,runs/flux1-vae-b200-web-up2-tip-requal/qualification.json,runs/flux1-vae-b200-web-up2-tip-requal/literal-benchmark.json
direction_reopen_trigger:
summary: "Exact-tip up2 default and rollback requalified on the exclusive leased B200; no source or default changed, so the contract verdict is STOP."
---

# Result: STOP

The exact integration tip is fully requalified. Both faithful lanes printed
`GATE PASS`, both sensitivity lanes printed `CONTROL PASS`, the default and
rollback kernel paths matched their declared reachability, and both timing
blocks met the task noise contract on an exclusive physical GPU 3.

This is the task-mandated `STOP / TESTED_STOP / MEASURED_STOP`, not a new
product win. The six-site up2 source and default were already integrated at
`e94efbf9de6a5d13172177f26319f4ee7703eb79`; this worker made no source,
selector, or default change. Accordingly, `default_on: false` means this task
did not turn a default on, and `win_bar_met: false` means it cannot claim a new
WIN even though the fresh paired observation reproduced a material benefit.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, the archived
   source-WIN evidence, and all three declared recipes before execution. The
   historical measurements were used only to preregister expected reachability
   and semantics; every verdict below comes from fresh exact-tip evidence.
2. **EVIDENCE** — Followed the `omoe-profiling` and CUDA timing-contract skills.
   This task explicitly forbids nsys/NCU and new candidates, so the authorized
   evidence ladder was protected-source audit, faithful/control gates, one
   bounded per-arm CUDA-activity reachability diagnostic, same-process CUDA-
   event A/B, and the literal L2 benchmark.
3. **HYPOTHESIS** — At the pinned tip, the already-integrated default would
   remain gate-faithful, execute exactly the six up2 sites as 18 named Triton
   launches while retaining up3 and native attention, preserve BF16-rounded
   residual/FP32-statistics semantics, and remain materially faster than the
   explicit rollback. The rollback would also pass the gate and contain only
   the accepted 21-launch up3 family.
4. **TRY** — Requalified those two pre-existing arms with distinct compilation
   cache entries and made zero product or test edits. Build, warmup, profiling,
   allocation setup, synchronization, and output checks were outside the paired
   timed intervals.
5. **JUDGE** — The hypothesis held, all authorities are green, and no regression
   was found. The legal outcome is nevertheless STOP because this archive-only
   recovery changes no source/default and cannot reconstruct the stale
   `TESTED_WIN`.

## Acceptance authorities

| lane | selector | observed agreement | result |
|---|---:|---|---|
| integrated default faithful | `ANE_FLUX_VAE_UP2_GN=1` | rel-L2 `7.096376e-03`, cosine `0.999974906` | `GATE PASS` |
| integrated default control | `ANE_FLUX_VAE_UP2_GN=1` | rel-L2 `1.458849`, cosine `-0.068038166` | `CONTROL PASS` |
| explicit rollback faithful | `ANE_FLUX_VAE_UP2_GN=0` | rel-L2 `7.108198e-03`, cosine `0.999974847` | `GATE PASS` |
| explicit rollback control | `ANE_FLUX_VAE_UP2_GN=0` | rel-L2 `1.458734`, cosine `-0.068047486` | `CONTROL PASS` |

Every output was finite BF16 with shape `(1, 3, 1024, 1024)`. The independent
Diffusers reload agreed exactly with the oracle in both faithful lanes; the
input and all 244 parameter/buffer tensors remained untouched. Default and
rollback used fresh task-local `gate-default` and `gate-rollback` compilation
cache roots. Full structured receipts are in `authority.json`.

## Reachability and semantics

One bounded diagnostic process built and warmed both exact compiled arms,
profiled one decode per arm, then re-warmed before timing:

| named Triton kernel | rollback / accepted up3 | integrated default | up2 delta |
|---|---:|---:|---:|
| `_plain_partial_welford_kernel` | 5 | 10 | 5 |
| `_residual_partial_welford_kernel` | 2 | 3 | 1 |
| `_merge_welford_kernel` | 7 | 13 | 6 |
| `_affine_silu_kernel` | 7 | 13 | 6 |
| total | 21 | 39 | **18** |

Both arms executed exactly one
`cudnn_generated_fort_native_sdpa_sm100_flash_fprop...` launch. The exact
static closure remained one C512 plain site, four C256 plain sites, and one
C256 residual site behind the mutually exclusive `use_up2` branch. Together
with the exact 18-launch differential, this proves the default reached every
declared up2 site without an incumbent GroupNorm fallback there, while rollback
executed no up2 candidate site and retained accepted up3/native attention.

Fresh real-tensor residual evidence also held: the candidate's returned BF16
sum equaled both the explicit FP32-add-then-BF16 result and the next norm input
bit-for-bit. Its activated output versus FP32 statistics/affine plus exact SiLU
had rel-L2 `1.608773e-05`, cosine `1.0`, and max absolute error `0.00390625`;
neither output aliased an input. All three eager residual boundaries were
bitwise equal to their next consumer inputs.

## Paired metric

Both arms were compiled and warmed before an order-balanced six-round
same-process A/B. Events were pre-created; there was no compile, explicit
allocation setup, synchronization, selector read, or output check between each
start/end event pair.

| arm | six CUDA-event samples (ms) | median (ms) | span / budget (ms) |
|---|---|---:|---:|
| rollback | `18.813951, 18.640480, 18.748545, 18.744287, 18.731552, 18.871008` | `18.746416` | `0.230528 / 1.000000` |
| integrated default | `17.143072, 17.042463, 17.280224, 17.306240, 17.489664, 17.376352` | `17.293232` | `0.447201 / 1.000000` |

The fresh paired difference is `1.453184 ms` or `7.751797%` lower. Outputs were
finite BF16 `(1, 3, 1024, 1024)` channels-last tensors; default versus rollback
had rel-L2 `0.002997718`, cosine `0.999995530`, and max absolute difference
`0.0322265625`. The distinct in-memory cache attributes were
`_compiled_decode_up3_mid_attn` and
`_compiled_decode_up3_mid_attn_up2`, and object identity was distinct.

## Literal front-matter benchmark

The exact command was run once in a fresh default-only cache after its three
excluded warmups:

`python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile`

Samples were `17.805729, 18.113152, 17.947647, 17.960447, 18.110559 ms`.
The exact-tip denominator is therefore **`17.960447311401367 ms`**, median of
five, with span `0.307422638 ms <= 1.000000 ms`; `noise_ok=true`. The complete
unchanged `RESULT_JSON`, provenance, selector resolution, output receipt, and
before/after process checks are in `literal-benchmark.json`.

## Recipe outcomes

- `native-fragment-reachability-gates-fuse=HELD`: selector state alone was not
  used. Fresh per-arm execution counts proved exact reachability, including the
  18-launch default differential, 21-launch rollback, and one native attention
  launch in each arm.
- `residual-add-norm-fusion=HELD`: the one dependency-closed up2 residual site
  returned the BF16-rounded sum bit-for-bit before FP32 statistics, while the
  faithful gate passed. The evidence supports the recipe's numerical seam,
  without attributing the product benefit to launch removal alone.
- `walloss-b200-pointwise-portfolio=HELD`: fresh evidence covered the complete
  six-site fixed-shape portfolio, not a singleton, preserved the rounded
  residual/FP32-statistics contract, and reproduced a noise-valid paired e2e
  benefit.

No recipe was changed: this measurement task is archive-only.

## Final audit and delivery state

- `python -m orchestrate.task_contract ... --check-compiled`: PASS initially
  and finally.
- `python -m omoe.smoke`: PASS initially, after the evidence-driver edit, and
  finally.
- Focused FLUX VAE tests: `72 passed` initially and finally.
- `orchestrate/guard.py --warnings-as-errors`: PASS initially and finally;
  protected file hashes remained exact.
- Physical device: GPU index 3,
  `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, NVIDIA B200 sm_100. Every
  admission, gate-boundary, timing-boundary, and final process inventory found
  no foreign process.
- `HEAD == .task-base == e94efbf9de6a5d13172177f26319f4ee7703eb79`;
  tree `33c26a3dec1bfa31a0095bb43ddcb541bd93434d`; zero commits after base,
  zero staged files, and zero tracked diffs.

This task created only uncommitted runtime evidence under `runs/**` plus this
uncommitted `RESULT.md`. It made no source, test, recipe, index, intake,
campaign, dependency, package, site-package, selector, default, or ledger
change, so there is intentionally no worker commit.

TASK-DONE flux1-vae-b200-web-up2-tip-requal

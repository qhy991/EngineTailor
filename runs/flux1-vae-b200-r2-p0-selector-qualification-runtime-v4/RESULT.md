---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v4
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: selector-profile rollback resize-launch invariant failed with 4 observed versus 2 required
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-r2-p0-selector-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The manager-pinned selector process exited 1 because rollback emitted four resize-like launches versus the two-launch control, so no timing/profile authority is admitted despite three green correctness lanes."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v4/evidence/qualification.json
direction_reopen_trigger:
summary: "Exact-tip gates and the literal metric were internally green, but selector qualification failed closed on rollback resize count 4 versus required 2."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v4

## Outcome

`FAIL / TESTED_FAIL`. The exact campaign tip, model/runtime pins, resource
closure, all 19 immutable manager controls, CUDA health, initial/final smoke,
both 101-test suites, accepted gate, negative control, combined rollback gate,
and the literal median-of-five all passed their local checks.

The single authorized manager-pinned selector process then emitted a complete
two-arm receipt but failed one required invariant. The rollback arm reported
`restored_selected_resize_launches=4`; TASK.md and the pinned launcher require
exactly `2`. Its check
`rollback_restores_two_selected_resize_launches` was therefore false, the
launcher printed `SELECTOR PROFILE FAIL`, and the process exited `1`.

The task permits no profile retry and admits the metric only after an entirely
green sequence. Consequently `metric_profile_authority` is false. The valid
literal samples are retained as partial evidence but are not promoted into
`metric_before` or `metric_after`. There is no source/default change, WIN,
ENABLE, headroom claim, performance-attribution conclusion, or candidate
recommendation.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   declared recipes. `ceiling-estimates-expire-when-the-tip-moves` required a
   fresh exact-tip observation rather than reuse of runtime-v1/v2/v3 results.
   `native-fragment-reachability-gates-fuse` required dynamic accepted versus
   rollback counts; selector flags and static source were not treated as proof.
2. **Evidence.** I bound the dispatch commit/tree, task/contract/direction and
   intake hashes, resource closure, all manager-control/model/source hashes,
   worktree-local imports, runtime pins, leased UUID, synchronized BF16 CUDA
   execution, three correctness lanes, literal benchmark, full two-arm symbol
   ledgers, and a continuous UUID-scoped process ledger. NCU, nsys, network,
   dependency changes, and candidate trials were forbidden and were not used.
3. **Hypothesis.** A qualifying exact-tip selector process would emit accepted
   Welford counts `(10,3,13,13)=39`, rollback `(5,2,7,7)=21`, differential
   `(5,1,6,6)=18`, two versus zero strided-dgrad launches, zero selected
   accepted resize launches, exactly two restored rollback resize/fprop
   launches, and one native SM100 SDPA per arm while preserving input and all
   244 tensors.
4. **Try.** The three gates and literal benchmark ran once in the required
   order with distinct immediate pre/post physical-UUID receipts and fresh
   accepted/rollback cache roots. The manager launcher then ran once from the
   exact worktree root and generated the specialized driver plus complete JSON
   ledger. No retry was used.
5. **Judge.** Twenty selector checks passed, including every Welford, dgrad,
   SDPA, output, input, model-state, cache, and contamination check. The one
   rollback resize-count check failed (`4 != 2`). TASK.md classifies any wrong
   count or launcher failure as `FAIL / TESTED_FAIL`, so the literal metric and
   profile are not authority.

## Immutable closure and environment

| Item | Recorded value |
|---|---|
| Dispatch commit / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Task / compiled-contract SHA-256 | `bb2fd4cd89ded882fe919dcf7ee755f7fd580235c4f098799cf74e6ed0e18d5a` / `11479b779d652db4053d2be9ce0e39e418a65b65153f31662ea5f824fcd18d9f` |
| Direction / intake SHA-256 | `b1e8682fdddcd528cc3a154d238bf184a6d15bc60198dbae3f7c230c03989171` / `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807` |
| Resource closure → worker start | `2026-08-09T04:25:29Z` → `2026-08-09T04:28:56Z`, 207 seconds (limit 300) |
| Worker Python | `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` |
| Model directory | `$HOME/models/flux1-dev-r2/vae` |
| Model config / weights SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` / `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Lease | physical GPU 3, `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, NVIDIA B200 sm_100 |
| Required runtime | Python 3.12.3; Torch `2.11.0+cu130`; CUDA `13.0`; Triton `3.6.0`; Diffusers `0.39.0`; pytest `9.0.2`; cuDNN Frontend `1.26.0`; backend API `91900` |
| Optional runtime | FlashInfer `0.6.14`; DeepGEMM `0.1.4.post1`; sgl-kernel `0.4.4`; SGLang absent |

`PYTHONPATH` was empty and every inspected `omoe` import resolved inside this
worktree. `torch.accelerator.current_stream()` returned the visible CUDA
stream, and a synchronized `256x256` BF16 matmul was finite with FP32 sum
`2147450880.0`.

## Authority ledger

| Authority | Outcome |
|---|---|
| 19 manager controls + initial compiled contract | PASS, exact hashes and v2 contract |
| Task-start physical-UUID process receipt | PASS, exact GPU 3/UUID, no foreign compute process |
| Continuous UUID monitor | PASS, 790 samples at 0.5 s, max gap 0.513 s, zero foreign/unclean samples |
| CUDA stream/BF16 matmul + vendor probe | PASS |
| Initial smoke / focused tests | `SMOKE PASS`; 101 passed |
| Accepted selector gate | `GATE PASS`, rel-L2 `7.099970e-03`, cosine `0.999974966` |
| Negative control | `CONTROL PASS`, rel-L2 `1.458800`, cosine `-0.068035007` |
| Combined rollback gate | `GATE PASS`, rel-L2 `7.108198e-03`, cosine `0.999974847` |
| Literal benchmark | Local PASS; five valid samples, not admitted after selector failure |
| Manager-pinned selector process | **FAIL**, one attempt, exit 1, rollback resize count `4 != 2` |
| Monitor stop/reap | PASS, exit 0 and process reaped |
| Final smoke / focused tests | `SMOKE PASS`; 101 passed |
| Protected-source/git/process audit + final contract | PASS |

Every gate reported finite BF16 `(1,3,1024,1024)` output, untouched input, and
all 244 parameter/buffer tensors and contents unchanged.

## Literal metric and raw profile evidence

The single literal benchmark produced:

| Sample | `vae_decode_ms` |
|---:|---:|
| 1 | 16.082687377929688 |
| 2 | 16.138687133789062 |
| 3 | 16.130783081054688 |
| 4 | 16.069536209106445 |
| 5 | 16.096128463745117 |

Median was `16.096128463745117 ms`; span was `0.06915092468261719 ms`, below
the `1.0 ms` noise budget. The full `RESULT_JSON` recorded GPU busy
`14.627571 ms`, profiled wall `16.234549 ms`, and 215 launches. Its largest raw
symbols were the 12-launch SM100 convolution (`4.112964 ms`), 13-launch
`_affine_silu_kernel` (`2.079941 ms`), seven-launch SM100 fprop convolution
(`1.276002 ms`), and one native SM100 SDPA (`0.926080 ms`). These are raw
measurements only; the failed selector authority forbids a performance or
headroom conclusion.

## Selector execution proof and failure

| Check | Required | Observed | Result |
|---|---:|---:|---|
| Accepted Welford `(plain,residual,merge,affine)` | `(10,3,13,13)` / 39 | `(10,3,13,13)` / 39 | PASS |
| Rollback Welford | `(5,2,7,7)` / 21 | `(5,2,7,7)` / 21 | PASS |
| Differential | `(5,1,6,6)` / 18 | `(5,1,6,6)` / 18 | PASS |
| Accepted / rollback strided-dgrad | `2 / 0` | `2 / 0` | PASS |
| Accepted selected resize | `0` | `0` (sole resize-like launch was up0) | PASS |
| Rollback restored selected fprop | `2` | `2` | PASS |
| Rollback restored selected resize | `2` | **4** | **FAIL** |
| Native SM100 SDPA per arm | `1 / 1` | `1 / 1` | PASS |
| Legacy attention fallback | `0 / 0` | `0 / 0` | PASS |
| Outputs / input / model state | valid / untouched / 244 unchanged | valid / untouched / 244 unchanged | PASS |

The full accepted and rollback CUDA symbol arrays are untruncated in
`evidence/selector-profile.json`. The generated driver SHA-256 is
`456b3e41cd896d3c36c0301a6bf793aec89a7f0ded2bb0dc2780d1066e71ae22`
and binds the manager template SHA-256
`da0e90749089dae85766ffce3f6d5a2c86ac033a15f7165262cff42507c58fe4`.

## Process-contamination evidence

The monitor sampled only the leased physical UUID from before CUDA preflight
through the selector process. It recorded 790 samples and 179 compute-process
rows; every row was a descendant of task root PID `2045422` with start tick
`22466896`. There were zero foreign rows, zero non-descendant rows, zero
unclean samples, and no sample-level inventory errors. Two short-lived
`[No data]` exit-race leaf rows had unavailable leaf command/cwd after process
exit; their PGID and complete ancestry to the task root were preserved, so both
were classified as task descendants. The parent waited for the monitor,
recorded exit status 0, and proved the monitor PID was reaped.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: this dispatch collected a
  fresh exact-tip literal observation and did not reuse historical timing. The
  failed qualification means no denominator or ceiling was admitted.
- `native-fragment-reachability-gates-fuse=HELD`: dynamic per-arm symbols and
  counts, rather than selector flags, exposed the exact route mismatch that
  failed qualification. Static reachability alone would not have found it.

No recipe was edited because this task is source-neutral and the observation
is a task-control mismatch, not a generalizable optimization mechanism.

## Mutation and handoff audit

No product source, test, recipe, index, intake, dependency, site package,
default, campaign file, or shared ledger changed. No commit was created:
`.task-base == HEAD == campaign ref`, commits after base are zero, and tracked
and staged diffs are empty.

All 19 copied controls were hash-bound before the authority sequence and again
in the final audit. Before handoff, only the two task-created executable `.py`
controls outside `runs/**` were removed, as required; their hashes and the
generated-driver closure remain in evidence. The other 17 non-executable
manager/prior-run/ecosystem inputs, including the registered intake, remain
untracked and present for independent supervisor verification.

The complete fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v4/evidence/qualification.json`
(SHA-256 `ecb52b5f80295031a187206d1f049e6eb4b45c612c60265eb47c0a0046c6fe73`).

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v4

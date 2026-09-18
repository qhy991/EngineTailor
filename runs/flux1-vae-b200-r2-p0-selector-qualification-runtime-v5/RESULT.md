---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v5
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: continuous physical-UUID monitor had a 12.63547464000294-second sample gap above the 1-second limit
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
direction_reason: "The sole continuous UUID monitor recorded a 12.63547464000294-second sampling gap above the immutable 1-second bound, so the otherwise-green fresh gates, literal metric, and corrected selector profile are not qualification authority."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v5/evidence/qualification.json,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v5/evidence/monitor-summary.json
direction_reopen_trigger:
summary: "Fresh exact-tip gates and all 23 corrected selector checks passed, but the one-shot monitor gap forces a source-neutral verifier-rejected FAIL."
---

# Result — FLUX VAE R2 Phase-0 selector qualification runtime-v5

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The exact campaign tip, model and
runtime pins, 16 immutable controls, compiled contract, CUDA health, vendor
probe, initial/final smoke, both 101-test suites, accepted gate, negative
control, combined rollback gate, literal median-of-five, and all 23 corrected
selector checks passed their local checks.

The sole continuous physical-device monitor did not satisfy the task's timing
contract. It sampled the correct GPU 3 UUID 985 times with zero foreign compute
rows, zero identity errors, and zero unclean per-sample inventories, but the gap
before sample 64 was `12.63547464000294 s`, exceeding the hard `1 s` maximum.
The monitor therefore exited `2`. It was stopped and reaped, and no retry was
used.

TASK.md requires an entirely green sequence before admitting the literal metric
or profile. Consequently `metric_profile_authority` is false, `metric_before`
and `metric_after` are intentionally blank, and this run makes no performance,
headroom, WIN, ENABLE, candidate, source, or default-change claim. The accepted
selectors remain ON because `default_on: false` means this measurement changed
nothing.

## Five-step decision record

1. **Memory.** I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, and both
   declared recipes. `ceiling-estimates-expire-when-the-tip-moves` required one
   coherent fresh exact-tip observation instead of stitching in runtime-v4's
   otherwise-valid gates or `16.096128 ms` median.
   `native-fragment-reachability-gates-fuse` required dynamic accepted-versus-
   rollback execution counts rather than treating selector flags or source
   inspection as proof.
2. **Evidence.** I bound the dispatch commit/tree, task/contract/direction and
   intake hashes, resource closure, manager controls, model/source hashes,
   worktree-local imports, runtime pins, leased UUID, synchronized BF16 CUDA
   execution, three correctness lanes, one literal benchmark, full two-arm
   symbol ledgers, 16 endpoint process receipts, and the continuous UUID-scoped
   ledger. NCU, nsys, network, dependency changes, candidate trials, and source
   edits were forbidden and were not used.
3. **Hypothesis.** The corrected selector would emit accepted Welford counts
   `(10,3,13,13)=39`, rollback `(5,2,7,7)=21`, differential
   `(5,1,6,6)=18`, dgrad `2/0`, one native SM100 SDPA per arm, accepted resize
   symbol `_16`, and rollback extras `_27/_28/_42/_43`: two semantic resize
   sites represented by four physical symbols plus two restored fprop launches.
4. **Try.** The three gates, literal benchmark, and manager launcher each ran
   once in the required order with distinct accepted/rollback caches and clean
   pre/post physical-UUID receipts. The manager-generated driver produced one
   profiled decode per arm after three excluded warmups and emitted untruncated
   symbol arrays. No authority was retried.
5. **Judge.** The runtime hypothesis and all 23 selector controls passed, but
   the monitor's global sampling-gap check failed. The immutable zero-retry
   noise/contamination contract makes that one red authority dispositive, so
   the run is `FAIL`, not the green `STOP` that the local selector result alone
   would have supported.

## Immutable closure and environment

| Item | Recorded value |
|---|---|
| Dispatch commit / campaign ref | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Task / compiled-contract SHA-256 | `247419e4edb92b832816eb310d855739bdf67b53f2aa926842047d2a89de9823` / `7bc97f9d84578eb713853fb096a9d5b494c1275eaf9703a5c9e42fc8bf724d58` |
| Corrected replan / intake SHA-256 | `496656f977d75405ccb17304e9910d5de3eb94fa93018bb6e3dad924d030b1d0` / `af88f62f1899309fbccd4f198fb1e8411e9c07d2fe93c6517a5b2d726500b807` |
| Resource closure → worker start | `2026-08-09T05:15:30Z` → `2026-08-09T05:17:11Z`, 101 seconds (limit 300) |
| Worker Python | `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` |
| Model directory | `$HOME/models/flux1-dev-r2/vae` |
| Model config / weights SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` / `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Lease | physical GPU 3, `sha256:d52a8965cb16039f8981cf945b49554622a612cc970f45f5f5b3945109d1921b`, NVIDIA B200 sm_100; recovery `None` |
| Required runtime | Python 3.12.3; Torch `2.11.0+cu130`; CUDA `13.0`; Triton `3.6.0`; Diffusers `0.39.0`; pytest `9.0.2`; cuDNN Frontend `1.26.0`; backend API `91900` |
| Optional runtime | FlashInfer `0.6.14`; DeepGEMM `0.1.4.post1`; sgl-kernel `0.4.4`; SGLang and `flash_attn.cute` absent |

`PYTHONPATH` was empty and every inspected `omoe` import resolved inside this
worktree. The initial and final 200-distribution inventory hash was identical:
`4c614f479408a4f90be4a2bb8eefbba96e3e0848c6976bb5d0c90309d563fa4a`.
`torch.accelerator.current_stream()` returned the visible CUDA stream, and a
synchronized `256x256` BF16 matmul was finite with FP32 sum
`2147450880.0`.

## Authority ledger

| Authority | Outcome |
|---|---|
| 16 manager controls + initial/final compiled contract | PASS, exact hashes and v2 contract |
| Task-start and 15 other point receipts | PASS, exact GPU 3/UUID, no foreign compute process |
| CUDA stream/BF16 matmul + vendor probe | PASS |
| Initial smoke / focused tests | `SMOKE PASS`; 101 passed |
| Accepted selector gate | `GATE PASS`, rel-L2 `7.105430e-03`, cosine `0.999974906` |
| Negative control | `CONTROL PASS`, rel-L2 `1.458809`, cosine `-0.068033367` |
| Combined rollback gate | `GATE PASS`, rel-L2 `7.108198e-03`, cosine `0.999974847` |
| Literal benchmark | Local PASS; five valid samples, not admitted |
| Manager-pinned selector process | Local PASS; all 23 checks, not admitted |
| Continuous UUID monitor | **FAIL**, 985 samples, maximum gap `12.63547464000294 s > 1 s` |
| Monitor stop/reap | Process reaped; parent wait status `2` from the gap failure |
| Final smoke / focused tests | `SMOKE PASS`; 101 passed |
| Protected-source/git/process audit | PASS |

Every gate reported finite BF16 `(1,3,1024,1024)` output, untouched input, and
all 244 parameter/buffer tensors and contents unchanged.

## Literal metric — retained, not authority

The one literal benchmark emitted these five CUDA-event samples:

| Sample | `vae_decode_ms` |
|---:|---:|
| 1 | 16.064512252807617 |
| 2 | 16.023008346557617 |
| 3 | 16.065631866455078 |
| 4 | 16.027616500854492 |
| 5 | 16.159711837768555 |

The raw median was `16.064512252807617 ms`; span was
`0.1367034912109375 ms`, below the `1.0 ms` local noise budget. The complete
`RESULT_JSON` records GPU busy `14.631790 ms`, profiled wall `16.171681 ms`,
profiled CUDA-event time `16.107391 ms`, and 215 launches. Raw buckets were
convolution `7.388936 ms / 61`, SiLU `2.416393 ms / 37`, compiled norm/glue
`1.561495 ms / 74`, other `1.448981 ms / 33`, attention
`0.924729 ms / 1`, linear `0.888984 ms / 8`, and copy `0.002272 ms / 1`.
These values are preserved only as rejected partial evidence; the monitor gap
forbids using them as a denominator, performance attribution, or headroom
claim.

## Corrected selector execution proof — locally green

| Check | Required | Observed | Local result |
|---|---:|---:|---|
| Accepted Welford `(plain,residual,merge,affine)` | `(10,3,13,13)` / 39 | `(10,3,13,13)` / 39 | PASS |
| Rollback Welford | `(5,2,7,7)` / 21 | `(5,2,7,7)` / 21 | PASS |
| Differential | `(5,1,6,6)` / 18 | `(5,1,6,6)` / 18 | PASS |
| Accepted / rollback strided-dgrad | `2 / 0` | `2 / 0` | PASS |
| Accepted resize-like set | `_16` once, incumbent up0 | `_16` once | PASS |
| Rollback extra resize-like set | `_27,_28,_42,_43` once each | exact | PASS |
| Semantic sites / physical symbols | `2 / 4` | `2 / 4` | PASS |
| Restored selected fprop | `2` | `2` | PASS |
| Native SM100 SDPA per arm | `1 / 1` | `1 / 1` | PASS |
| Legacy attention fallback | `0 / 0` | `0 / 0` | PASS |
| Outputs / input / model state | valid / untouched / 244 unchanged | exact | PASS |

`_27` and `_42` are the two semantic resize producers. `_28` and `_43` are
their separate Conv2d-bias epilogues whose generated names inherit resize
tokens; they are not extra semantic resize operations. The accepted arm's
sole `_16` symbol is the unselected incumbent up0 site. The full accepted and
rollback CUDA symbol arrays are untruncated in `evidence/selector-profile.json`.
The generated driver SHA-256 is
`991a4013ad7ab1885ef8cc96129578ac01f527e022a40f62f18086c6ac78abc0`.

## Monitor failure and contamination evidence

The monitor ran once at a requested `0.5 s` interval from
`05:28:14.859Z` through `05:36:44.534Z`. It recorded 985 exact-identity
samples and 168 task-descendant compute rows. There were zero foreign rows,
zero non-descendant rows, zero sample errors, zero identity drifts, and zero
unclean individual snapshots. The terminal summary nonetheless failed because
sample 64 at `05:29:04.250Z` followed the preceding sample by
`12.63547464000294 s`. The immutable contract evaluates that global gap in
addition to per-sample cleanliness. The complete JSONL ledger, live status,
summary, parent wait proof, and reap receipt are retained. No replacement
monitor or measurement was attempted.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: runtime-v5 collected a
  fresh exact-tip observation and did not reuse runtime-v4 timing or gates. The
  failed qualification means the fresh denominator is not admitted either.
- `native-fragment-reachability-gates-fuse=HELD`: dynamic per-arm symbols and
  counts, rather than flags or static source, proved the corrected two-semantic-
  site/four-physical-symbol mapping and all route invariants.

No recipe was drafted or edited: this task is source-neutral and corrects a
campaign-specific counting control, not a reusable runtime mechanism.

## Mutation and handoff audit

No product source, test, recipe, index, intake, dependency, site package,
default, campaign source, or shared ledger changed. No commit was created:
`.task-base == HEAD == campaign ref`, commits after base are zero, and tracked
and staged diffs are empty.

All materialized controls were hash-bound before the authority sequence and
again in the final audit. The runtime-v5 launcher and runtime-v1 template were
the only two copied executable `.py` controls outside the current run and were
removed before handoff. Their hashes and the generated-driver closure remain in
evidence. The other 14 non-executable manager/prior-run/ecosystem inputs remain
untracked and present for independent verification.

Two pre-authority shell-assembly diagnostics are retained rather than hidden:
one caught a locally mistyped expected hash string, and one stopped on an unset
`PYTHONPATH` echo before the environment Python began. The formal end-to-end
control/environment preflight passed; neither diagnostic invoked a compiled
contract, smoke, gate, benchmark, selector, or CUDA authority. They do not alter
the independent terminal monitor failure.

The complete fail-closed receipt is
`runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v5/evidence/qualification.json`
(SHA-256 `1ebdbce332b3c20f0aa8b942293b71a9879206387c74c2eb23e850ea3f4664ca`).

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v5

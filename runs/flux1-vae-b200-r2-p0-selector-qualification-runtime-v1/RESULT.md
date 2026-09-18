---
slug: flux1-vae-b200-r2-p0-selector-qualification-runtime-v1
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: qualification authority incomplete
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
direction_reason: "The single authorized two-arm profiler exited before model import, so the task-required complete selector ledger is missing and the no-retry contract rejects qualification despite green gate, control, rollback, and literal timing."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v1/evidence/qualification.json
direction_reopen_trigger:
summary: "Runtime-v1 gates and literal timing were green, but the single selector-profile authority failed before capture; qualification therefore fails closed with no source or default change."
---

# Result

`FAIL`: exact-tip runtime-v1 correctness gates passed and the literal timing
receipt was internally valid, but this task did not establish selector
qualification. The single authorized two-arm profiler process exited before
model import with `ModuleNotFoundError: No module named 'omoe'`; it therefore
emitted neither a complete accepted/rollback symbol ledger nor the required
selector counts. The contract permits zero profile retries and says any
missing authority is `FAIL / TESTED_FAIL`, so no retry was attempted and no
partial observation is reported as a denominator, selector authority, or
performance conclusion.

No product source, test, recipe, index, intake, dependency, default, or tracked
file changed. `HEAD` remains the immutable dispatch tip, and this measurement
task created no commit.

## Five-step decision record

1. **Memory.** I consulted the two task-declared recipes before GPU work.
   `ceiling-estimates-expire-when-the-tip-moves` required a fresh measurement
   on this exact integration tip. `native-fragment-reachability-gates-fuse`
   required dynamic reachability proof rather than flags, static calls, cache
   names, or a truncated profiler summary.
2. **Evidence.** The compiled contract, pinned manager controls, model hashes,
   runtime closure, leased physical GPU, CUDA preflight, source hashes, and
   immutable tip were recorded before acceptance work. The accepted gate,
   negative control, combined rollback gate, literal median-of-five, and final
   test/audit lanes completed as listed below.
3. **Hypothesis.** One bounded accepted-versus-rollback Torch-profiler process
   could repair the earlier evidence gap by proving the exact up2/up3 Welford
   differential, both selected strided-dgrad launches, the incumbent up0 path,
   and native-SDPA reachability from complete CUDA symbol ledgers.
4. **Try.** A task-local evidence driver was invoked once with both accepted
   flags enabled. Python resolved the script directory rather than the
   worktree root and failed to import `omoe` before model load, compilation,
   warmup, or profiling. It profiled zero accepted and zero rollback decodes.
5. **Judge.** The hypothesis was not tested to authority. Because the task
   explicitly forbids retrying a failed profiler authority, qualification is
   verifier-rejected. The correct bounded disposition is `FAIL`; no selector,
   source, or default decision follows from this run.

## Immutable closure and environment

| Item | Recorded value |
|---|---|
| Dispatch commit | `1e497ab21b1f64cd4f4112d7708c5540aecccade` |
| Dispatch tree | `e52d8285f92fc48c51864553a04da6f5b76f4e33` |
| Worker Python | `$HOME/.venvs/omoe-flux-r2-runtime/bin/python` |
| Model directory | `$HOME/models/flux1-dev-r2/vae` |
| Model config SHA-256 | `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| Model weights SHA-256 | `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| Runtime | Python 3.12.3; Torch `2.11.0+cu130`; CUDA 13.0; Triton 3.6.0 |
| Required Python packages | Diffusers 0.39.0; pytest 9.0.2; cuDNN Frontend 1.26.0; backend runtime API 91900 |
| Optional packages | FlashInfer 0.6.14; DeepGEMM 0.1.4.post1; sgl-kernel 0.4.4; SGLang absent |
| Lease | `CUDA_VISIBLE_DEVICES=2` |
| Physical device | NVIDIA B200, CC 10.0, UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`, PCI `00000000:07:00.0` |

The historical manager health note covered allowlisted GPUs 0 and 1, not this
task's GPU 2. This task therefore relies on its fresh GPU-2 proof: current
stream acquisition and a synchronized finite 256x256 BF16 matmul passed, with
no foreign compute process in the required inventories. The vendor receipt is
new task evidence and is not described as byte-identical to a predecessor.

## Required authority sequence

| Authority | Outcome | Receipt |
|---|---|---|
| CUDA preflight | PASS | `evidence/cuda-preflight.txt` |
| Vendor/runtime probe | PASS for the pinned tip-critical closure | `evidence/vendor-env.md` |
| Initial smoke | INCOMPLETE RECEIPT; wrapper lost the terminal status, so it is not promoted to authority | `evidence/smoke-initial.txt` |
| Initial focused suite | PASS, 101 tests in 10.37 s | `evidence/focused-tests-initial.txt` |
| Accepted gate | `GATE PASS` | `evidence/gate-accepted.txt` |
| Negative control | `CONTROL PASS` | `evidence/gate-negative-control.txt` |
| Combined rollback | `GATE PASS` | `evidence/gate-rollback.txt` |
| Literal benchmark/profile | Internally valid timing receipt; not promoted to task-level metric/profile authority | `evidence/literal-benchmark.txt` |
| Two-arm selector profiler | FAIL before import; no retry | `evidence/selector-profile-command.txt` |
| Final smoke | `SMOKE PASS` | `evidence/smoke-final.txt` |
| Final focused suite | PASS, 101 tests in 10.16 s | `evidence/focused-tests-final.txt` |
| Final guard/contract/source audit | PASS | `evidence/final-audit.txt` |

The incomplete initial smoke receipt is independently disqualifying under the
task's missing-authority rule. The later full smoke pass demonstrates the
final tree imports and op harness are healthy, but it does not retroactively
manufacture the missing initial command receipt.

## Correctness and rollback gates

| Lane | Flags `(ConvTranspose, up2 GN)` | Verdict | rel-L2 | Cosine | State |
|---|---:|---|---:|---:|---|
| Accepted | `(1, 1)` | GATE PASS | `7.098082e-03` | `0.999974906` | finite BF16 `(1,3,1024,1024)`; input and all 244 tensors unchanged |
| Negative control | `(1, 1)` | CONTROL PASS | `1.458809e+00` | `-0.068039693` | finite BF16 `(1,3,1024,1024)`; input and all 244 tensors unchanged |
| Combined rollback | `(0, 0)` | GATE PASS | `7.108198e-03` | `0.999974847` | finite BF16 `(1,3,1024,1024)`; input and all 244 tensors unchanged |

These results support `gate: PASS`; they do not substitute for the required
dynamic selector ledger.

## Literal timing observation

The exact front-matter command ran once on the accepted arm and preserved its
unmodified `RESULT_JSON`.

- CUDA-event samples: `16.03171157836914`, `16.354719161987305`,
  `16.346784591674805`, `16.43155288696289`, and
  `16.405471801757812` ms.
- Observed median: `16.354719161987305 ms`.
- Span: `0.39984130859375 ms`, within the `1.0 ms` noise budget.
- Profile summary: `14.561238 ms` GPU busy, `16.196044016396627 ms`
  profiled wall, `16.125343322753906 ms` event time, and 215 launches.
- Bucket totals: convolution `7.360806 ms / 61`, SiLU
  `2.387428 ms / 37`, compiled fused norm/glue `1.560219 ms / 74`, other
  `1.447063 ms / 33`, attention `0.925869 ms / 1`, linear
  `0.878157 ms / 8`, and copy `0.001696 ms / 1`.

The literal top-k output happened to show two strided-dgrad launches and one
native-SDPA launch, but it is truncated and has no rollback arm. TASK.md
explicitly rejects that shape of evidence as selector authority. Consequently
the front matter leaves `metric_before` and `metric_after` empty, and the
qualification receipt sets `metric_profile_authority: false` and records no
performance conclusion.

## Missing selector proof

The required accepted/rollback proof was not emitted. In particular, this run
has no authoritative counts for the accepted Welford tuple `(10, 3, 13, 13)`,
the rollback tuple `(5, 2, 7, 7)`, the exact differential of 18 up2 launches,
the two accepted strided-dgrad launches versus zero rollback launches, the
absence of selected resize, the incumbent up0 fprop path, or one native-SDPA
launch per arm. The machine receipt records zero profiled decodes, no complete
symbol ledgers, and no selector-profile JSON.

## Recipe outcomes

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the old terminal-tip
  timing was not reused as current authority; this task remeasured the exact
  pinned tip. The fresh observation remains quarantined because another
  required authority failed.
- `native-fragment-reachability-gates-fuse=HELD`: flags, static source, cache
  names, and partial top-k symbols were correctly treated as insufficient.
  Missing complete dynamic reachability evidence prevented qualification.

No recipe was edited because this measurement produced no new generalizable
mechanism beyond the two declared recipes.

## Final mutation and provenance audit

- `python -m orchestrate.task_contract TASK.md --repo-root . --check-compiled .task-contract.json`: PASS.
- Protected guard: PASS; judges and oracle untouched.
- `.task-base`, `HEAD`, and `campaign/flux1-vae-b200-web-continuation-r2` all
  resolve to `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Commit tree remains `e52d8285f92fc48c51864553a04da6f5b76f4e33`;
  commits after `.task-base`: 0.
- Tracked and staged diffs are empty. Only manager-provided controls,
  sidecars, `RESULT.md`, and `runs/**` evidence remain untracked.
- Qualification receipt:
  `runs/flux1-vae-b200-r2-p0-selector-qualification-runtime-v1/evidence/qualification.json`
  (SHA-256 `f23b7b815c647dac7257c2799b34ac3a272098bb84633702e186330a4843873e`).

This terminal result does not dispatch a successor or recommend a candidate.
Any new attempt must be a new manager-authorized task with a new authority
budget; this task's no-retry contract is exhausted.

TASK-DONE flux1-vae-b200-r2-p0-selector-qualification-runtime-v1

---
slug: flux1-vae-b200-web-p0-tip-requal-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.136512756347656
metric_after: 19.136512756347656
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-web-p0-tip-requal
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At immutable tip 1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e, all required faithful, control, rollback, and selector-execution authorities passed and a fresh 19.136512756347656 ms median established the current denominator; no candidate or source change was authorized."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-p0-tip-requal-r3/qualification.json
direction_reopen_trigger:
summary: "Exact continuation tip requalified unchanged at 19.136512756347656 ms with every Phase-0 authority green and no source or default-path change."
---

# FLUX VAE continuation-tip Phase-0 requalification r3

## Outcome

`STOP` is the required clean measurement verdict. Commit
`1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` passed the exact worktree-root
contract, pinned environment, protected-source, faithful/control, rollback,
selector-execution, and timing authorities unchanged. This task changed no
product source or default. The accepted up3 and cuDNN Frontend mid-attention
selectors remain default ON; `default_on: false` means this measurement task
changed no default.

The fresh metric authority is `19.136512756347656 ms`, used identically for
`metric_before` and `metric_after`. The lower value than an archived prior
session is not claimed as a product speedup: this is an unpaired exact-tip
denominator refresh. Product `WIN` and `ENABLE` are forbidden by this Phase-0
contract, so `win_bar_met: false` and `strategic_merge: false` are intentional.

## Five-step decision record

1. **Memory.** I read `recipes/INDEX.md`, the two exact task-declared recipes,
   relevant FLUX/VAE entries in `EXPERIENCE.md`, and the registered ecosystem
   intake. The intake selected no candidate, and the newer manager-owned
   `flux-vae-mid-attention-sm100` recipe is intentionally not part of this
   immutable worker contract.
2. **Evidence.** The headroom citation's historical `1.392256 ms` spread is
   cross-session uncertainty, not recoverable headroom. The task forbids
   profiling, nsys, NCU, and candidate sampling, so evidence came from source
   pins, vendor/runtime/model receipts, smoke, 47 focused tests, four prescribed
   gates, generated-runner execution counts, and the literal timing block.
3. **Hypothesis.** With source and environment unchanged, the exact integration
   tip should pass the faithful gate, convict the negative control, retain both
   rollback lanes, execute both accepted default overlays, avoid the removed
   whole-decode graph and legacy attention fallback, and yield one noise-valid
   median-of-5 denominator.
4. **Try.** Zero candidates and zero edits were legal. Two default-lane
   prechecks encountered an unrelated process on physical GPU 0 and exited
   before model import while their cache remained empty. After that process was
   idle, each of the four authority processes ran once in its own fresh cache,
   with continuous physical-process monitoring, followed by exactly one fresh
   benchmark lifecycle with three excluded warmups and five retained samples.
5. **Judge.** Every authority held and the first benchmark block met the noise
   rule. Verdict: `STOP` / `TESTED_STOP` / `MEASURED_STOP`; no merge, source
   commit, timing retry, repair, profile, recipe change, or self-dispatch.

## Immutable provenance and environment

| Receipt | Observed |
|---|---|
| branch | `task/flux1-vae-b200-web-p0-tip-requal-r3` |
| `HEAD` / `.task-base` / task ref / both campaign tips | `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` |
| tree | `087154d65e2143a870edf86565d9fdc696886483` |
| commits or tracked/staged/worktree diffs since dispatch | `0` / none |
| TASK SHA-256 | `bdbb57c2cce1b0328336479e00be09fbeef43ed27a2043e31fdd463fe5798234` |
| compiled contract SHA-256 | `7d541a37c3a805ed3140ac9148170b40ce0d8f84e1352e42693509ef5c02729a` |
| broad / review / intake SHA-256 | `c52e2a93...314b` / `c013467c...b302` / `12a0b174...2f68` |
| model config | 820 bytes; `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| model weights | 167,666,902 bytes; `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| model directory | `$HOME/models/flux1-vae/vae` |
| runtime | Python 3.12.13; Torch 2.11.0+cu130; CUDA 13.0; Triton 3.6.0; Diffusers 0.39.0 |
| attention backend | nvidia-cudnn-frontend 1.26.0; cuDNN backend 91900 |
| leased GPU | physical index 0; `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`; NVIDIA B200 sm_100 |
| authority exclusivity | continuous sampling found zero foreign processes in all gates and timing; final memory `0 MiB` |
| selector defaults | raw up3/mid-attention variables unset; both effective values `true` |

The exact required command
`python -m orchestrate.task_contract TASK.md --repo-root . --check-compiled .task-contract.json`
printed PASS both initially and finally. All three ecosystem inputs remained
byte-pinned and untracked. The required vendor probe passed in conda environment
`sglang`; no package, site-packages, network, model, or dependency mutation was
performed. `CUDA_VISIBLE_DEVICES` remained the literal dispatch lease `0`.

## CPU and protected-source authority

- Required vendor probe: PASS.
- Initial `python -m omoe.smoke`: PASS.
- `python -m pytest -q tests/test_flux_vae_mid_attn.py tests/test_flux_vae_up3.py`:
  47 passed.
- Final `python -m omoe.smoke`: PASS.
- Initial and final `orchestrate/guard.py ... --warnings-as-errors`: PASS.
- Protected gate, benchmark, loader, model, and harness worktree bytes equal
  their `HEAD` blobs. Tracked, staged, and worktree diffs are empty.

## Four-lane correctness and rollback matrix

Every executed process used a distinct cache root and continuous process
sampling. Each gate loaded and content-checked the checkpoint twice, proved
independent reference storage with Diffusers agreement `rel-L2=0` /
`cosine=1`, returned finite BF16 `(1,3,1024,1024)` output, and left the input
plus all 244 parameter/buffer tensors and contents untouched.

| lane | raw selectors | effective path | agreement | authority |
|---|---|---|---|---|
| default faithful | up3 unset; mid unset | up3 + native mid | rel-L2 `7.108198e-03`; cosine `0.999974847` | `GATE PASS` |
| negative control | up3 unset; mid unset | accepted path with rotated latent channels | rel-L2 `1.458734e+00`; cosine `-0.068043888` | `CONTROL PASS` |
| native-attention rollback | up3 unset; mid `0` | up3 + literal legacy mid block | rel-L2 `7.092400e-03`; cosine `0.999974966` | `GATE PASS` |
| full post-bring-up rollback | up3 `0`; mid `0` | incumbent fullgraph compile | rel-L2 `7.095241e-03`; cosine `0.999974847` | `GATE PASS` |

## Default execution proof without profiling

Flag state alone is not execution evidence. The sole generated Inductor runner
in every fresh cache produced this differential matrix:

| lane | native cuDNN SDPA | legacy attention | up3 plain / residual / merge / affine |
|---|---:|---:|---:|
| default | 1 | 0 | 5 / 2 / 7 / 7 |
| negative control | 1 | 0 | 5 / 2 / 7 / 7 |
| native-attention rollback | 0 | 1 | 5 / 2 / 7 / 7 |
| full rollback | 0 | 1 | 0 / 0 / 0 / 0 |
| benchmark | 1 | 0 | 5 / 2 / 7 / 7 |

The default gate wrapper SHA-256 is
`f0121ecdcf46acd6f07bed4814f1609353ebc9d259d723a3fa74b0c29f957c06`;
the benchmark independently reproduced the matrix with wrapper SHA-256
`e1926e4f136a947a1d9ff9b0a3abed54bb83f246d5cd3da7b881d83cb11b14a0`.
All runners record `Runner(partitions=[])`; pinned Torch states that empty
partition maps skip `cudagraphify`. A tracked-source search found zero matches
for `ANE_FLUX_VAE_CUDAGRAPH`, `flux_vae_graph`, or `reduce-overhead` in the
FLUX runtime and focused tests. Thus the gate-checked default executed both
accepted overlays, no legacy attention fallback, and no removed whole-decode
graph. This is generated-code inspection, not a profile capture.

## Fresh literal metric

Exact command from the compiled contract:

```text
python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

The fresh process used its three default warmups as the single excluded
compile/warmup lifecycle, then retained every CUDA-event sample:

| repeat | vae_decode_ms |
|---:|---:|
| 1 | 19.136512756347656 |
| 2 | 19.073055267333984 |
| 3 | 19.14147186279297 |
| 4 | 19.072704315185547 |
| 5 | 19.291200637817383 |

Median: `19.136512756347656 ms`. Span: `0.21849632263183594 ms` against
`max(1 ms, 2% of median) = 1.000000 ms`; `noise_ok=true`. No sample was
dropped, no in-lane contamination occurred, and no retry was used. Output was
finite BF16 `(1,3,1024,1024)`. The retained `RESULT_JSON` contains the latent
shape, seed, timing method, all samples, output shape, model receipt, and
runtime provenance.

## Recipe outcomes

| recipe | outcome | concrete consequence |
|---|---|---|
| `ceiling-estimates-expire-when-the-tip-moves` | HELD | The archived cross-session spread was not reused as headroom; this task established a fresh exact-tip denominator. |
| `native-fragment-reachability-gates-fuse` | HELD | Effective execution was established from generated-runner call sites and rollback differentiation, not inferred from default-on flags. |

No new transferable optimization mechanism was learned in this
measurement-only task, so no recipe draft or update is authorized.

## Mutation and evidence audit

- Zero source, test, recipe, index, intake, campaign, shared-ledger,
  dependency, environment, or default-path changes.
- Zero optimization candidates, profile captures, nsys runs, or NCU runs.
- Zero commits after `.task-base`; there is no worker-owned code to commit, so
  `HEAD` correctly remains the immutable integration tip.
- `RESULT.md` and `runs/flux1-vae-b200-web-p0-tip-requal-r3/**` remain
  uncommitted worker evidence for orchestrator collection.
- No symlinks, profiler reports, or oversized generated compile caches exist in
  the bounded run directory; compile caches live in task-named temporary roots.
- Machine-readable evidence is in
  `runs/flux1-vae-b200-web-p0-tip-requal-r3/qualification.json`; raw command
  logs and continuous process inventories are under the task-local `evidence/`
  directory.

TASK-DONE flux1-vae-b200-web-p0-tip-requal-r3

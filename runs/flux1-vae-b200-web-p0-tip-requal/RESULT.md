---
slug: flux1-vae-b200-web-p0-tip-requal
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.69353675842285
metric_after: 19.69353675842285
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD;flux-vae-mid-attention-sm100=HELD
direction_id: flux-vae-web-p0-tip-requal
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Phase 0 established the exact 1aa88078 continuation-tip denominator at 19.69353675842285 ms with environment, source, faithful/control, rollback, selector, and noise authorities green and no product or default-path change."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-p0-tip-requal/qualification.json
direction_reopen_trigger:
summary: "Exact continuation tip requalified unchanged at 19.69353675842285 ms; Phase 0 established the current denominator without changing product source."
---

# FLUX VAE continuation-tip Phase-0 requalification

## Outcome

`STOP` is the required clean measurement verdict. Commit
`1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` passed the pinned environment,
protected-source, faithful/control, rollback, selector-execution, and timing
authorities unchanged. This task changed no product source or default. The
underlying accepted up3 and cuDNN Frontend mid-attention selectors remain
default ON; `default_on: false` means this measurement task changed no default.

The fresh metric authority is `19.69353675842285 ms`, used identically for
`metric_before` and `metric_after`. Product `WIN` and `ENABLE` are forbidden for
this Phase-0 contract, so `win_bar_met: false` and `strategic_merge: false` are
intentional even though every authority lane is green.

## Five-step decision record

1. **Memory.** I read `recipes/INDEX.md`, the FLUX/VAE entries in
   `EXPERIENCE.md`, all three task-declared recipes, and the registered ecosystem
   intake. The intake's task selection is empty (`selected_candidate_ids: []`),
   so no implementation candidate was authorized.
2. **Evidence.** The task cites archived exact-tip values of `18.285440 ms`,
   `19.677696 ms`, and `19.444384 ms`; their `1.392256 ms` range is measurement
   uncertainty requiring a fresh denominator, not recoverable optimization
   headroom. I fixed source/model/runtime/GPU provenance, ran smoke and 47
   focused tests, and collected the prescribed correctness and timing evidence.
   The contract forbids nsys, NCU, and profile capture, so no kernel profile or
   wall-share interpretation was produced.
3. **Hypothesis.** With source and environment unchanged, the exact integration
   tip should pass the faithful gate, convict the negative control, preserve both
   rollback lanes, execute both accepted default overlays, and yield one
   noise-valid median-of-5 denominator.
4. **Try.** Zero candidates and zero edits were legal. I ran four authority
   processes with distinct compile caches, then exactly one literal benchmark
   process with three excluded warmups and five retained CUDA-event samples.
5. **Judge.** Every authority held and the first benchmark block met the noise
   rule. Verdict: `STOP` / `TESTED_STOP` / `MEASURED_STOP`; no merge, recipe
   change, source commit, retry, repair, or self-dispatch.

## Immutable provenance and environment

| Receipt | Observed |
|---|---|
| branch | `task/flux1-vae-b200-web-p0-tip-requal` |
| `HEAD` / `.task-base` / task ref / both campaign tips | `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` |
| tree | `087154d65e2143a870edf86565d9fdc696886483` |
| commits or tracked/index/worktree diffs since dispatch | `0` / none |
| TASK SHA-256 | `3aad3e464ca42912d5fdf291864d44412d94d031085ccd57672c771cdca5863f` |
| compiled contract SHA-256 | `91b1ce6e4cb8ae31c290fd54e85d4c386421d1ed4abb2bdaef5bf1f7d4f060c9` |
| registered intake SHA-256 | `12a0b17453d589ac249dff01d0a2e46650cc94a8559f24e17d80a265e1d62f68` |
| model config | 820 bytes; `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| model weights | 167,666,902 bytes; `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| model directory | `$HOME/models/flux1-vae/vae` |
| runtime | Python 3.12.13; Torch 2.11.0+cu130; CUDA 13.0; Triton 3.6.0; Diffusers 0.39.0 |
| attention backend | nvidia-cudnn-frontend 1.26.0; cuDNN backend 91900 |
| leased GPU | physical index 0; `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`; NVIDIA B200 sm_100 |
| exclusivity | no compute process before or after any GPU lifecycle; final memory `0 MiB` |
| selector defaults | raw up3/mid-attention variables unset; both effective values `true` |

`CUDA_VISIBLE_DEVICES` remained the literal dispatch lease `0`. The required
vendor probe passed in the immutable `sglang` environment, and no package,
site-packages, network, or model mutation occurred. The registered intake and
the curated `flux-vae-mid-attention-sm100` recipe are intentionally excluded
from the stripped target tree; I read their canonical `main` copies and verified
the intake hash without copying either into the task worktree.

The initial task-contract helper invocation used this stripped task tree as its
repository root and therefore reported the projection-excluded intake as
missing. The retained follow-up used canonical `main` as `--repo-root`, checked
the same task-local TASK and compiled contract bytes, and printed
`task contract: PASS (v2)`. This controller path-resolution false negative is
not a gate or target failure.

## CPU and protected-source authority

- Required vendor probe: PASS.
- Initial `python -m omoe.smoke`: PASS.
- `python -m pytest -q tests/test_flux_vae_mid_attn.py tests/test_flux_vae_up3.py`:
  47 passed.
- Final `python -m omoe.smoke`: PASS.
- Final `orchestrate/guard.py ... --warnings-as-errors`: PASS.
- Protected gate, benchmark, loader, model, and harness worktree bytes equal
  their `HEAD` blobs. Tracked, staged, and worktree diffs are empty.

## Four-lane correctness and rollback matrix

Every process used a distinct cache root and an empty pre/post process inventory.
Each gate loaded and content-checked the checkpoint twice, proved independent
reference storage with Diffusers agreement `rel-L2=0` / `cosine=1`, returned
finite BF16 `(1,3,1024,1024)` output, and left the input plus all 244
parameter/buffer tensors and contents untouched.

| lane | raw selectors | effective path | agreement | authority |
|---|---|---|---|---|
| default faithful | up3 unset; mid unset | up3 + native mid | rel-L2 `7.095269e-03`; cosine `0.999974966` | `GATE PASS` |
| negative control | up3 unset; mid unset | same accepted path; rotated latent channels | rel-L2 `1.458734e+00`; cosine `-0.068047486` | `CONTROL PASS` |
| native-attention rollback | up3 unset; mid `0` | up3 + literal legacy mid block | rel-L2 `7.092400e-03`; cosine `0.999974966` | `GATE PASS` |
| full post-bring-up rollback | up3 `0`; mid `0` | incumbent fullgraph compile | rel-L2 `7.090093e-03`; cosine `0.999974906` | `GATE PASS` |

The cache roots and complete stdout are retained in the four gate logs and
`qualification.json`.

## Default execution proof without profiling

Flag state alone is not execution evidence. After the default `GATE PASS`, I
audited the sole generated Inductor runner in that lane's fresh cache. Its
executable call sites contain:

| generated default call | count |
|---|---:|
| `torch.ops.cudnn.sdpa.default(...)` | 1 |
| legacy `aten._scaled_dot_product_efficient_attention.default(...)` | 0 |
| up3 `_plain_partial_welford_kernel_*.run` | 5 |
| up3 `_residual_partial_welford_kernel_*.run` | 2 |
| up3 `_merge_welford_kernel_*.run` | 7 |
| up3 `_affine_silu_kernel_*.run` | 7 |

The wrapper SHA-256 is
`cbfbe17a76dc5cfa87da38a1501495758e94e36df8133b6082debe0fcd6d5535`.
The same matrix flips to one legacy attention call and zero native calls in the
mid-attention rollback, then to zero up3 calls in the full rollback. This proves
the gate-checked default candidate executed the accepted native attention and
seven-site up3 closure rather than merely having their flags set.

The default runner also records `partitions=[]`; pinned Torch documents that
empty partition maps skip `cudagraphify`. Source search found zero occurrences
of `ANE_FLUX_VAE_CUDAGRAPH`, `flux_vae_graph`, or `reduce-overhead` under the
runtime/tests. Thus the removed whole-decode graph and legacy attention fallback
were not selected. This is generated-code inspection, not a profile capture.

## Fresh literal metric

Exact command from the compiled contract:

```text
python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

The process had one fresh compile/warmup lifecycle; its three warmups were
excluded before the following retained CUDA-event block:

| repeat | vae_decode_ms |
|---:|---:|
| 1 | 19.83830451965332 |
| 2 | 19.738975524902344 |
| 3 | 19.693151473999023 |
| 4 | 19.645151138305664 |
| 5 | 19.69353675842285 |

Median: `19.69353675842285 ms`. Span: `0.19315338134765625 ms` against
`max(1 ms, 2% of median) = 1.000000 ms`; `noise_ok=true`. No sample was dropped,
no contamination was observed, and no retry was used. Output was finite BF16
`(1,3,1024,1024)`. The emitted `RESULT_JSON` preserves the latent shape, seed,
timing method, all five samples, output shape, complete model receipt, and
runtime provenance. Raw selectors were unset and the benchmark's generated
wrapper independently reproduced the native-attention plus `5/2/7/7` up3
execution pattern.

## Recipe outcomes

| recipe | outcome | concrete consequence |
|---|---|---|
| `ceiling-estimates-expire-when-the-tip-moves` | HELD | The archived cross-session spread was not reused as headroom; this task established a fresh exact-tip denominator. |
| `native-fragment-reachability-gates-fuse` | HELD | Effective execution was established from the generated runner's call sites, not inferred from default-on environment values. |
| `flux-vae-mid-attention-sm100` | HELD | The default runner contains one native cuDNN SDPA call and no legacy attention call, while the explicit native-attention rollback separately remains green. |

No new transferable optimization mechanism was learned in this measurement-only
task, so no recipe draft or update is authorized.

## Mutation and evidence audit

- Zero source, test, recipe, intake, campaign, shared-ledger, dependency, or
  environment changes; zero candidate sampling and zero profile captures.
- Zero commits after `.task-base`. There is no worker-owned code to commit, so
  `HEAD` correctly remains the immutable integration tip.
- `RESULT.md` and `runs/flux1-vae-b200-web-p0-tip-requal/**` are present only as
  uncommitted worker evidence for orchestrator collection.
- No symlinks, NCU reports, nsys reports, or oversized artifacts exist in the
  bounded task-local run directory.
- Machine-readable evidence is in
  `runs/flux1-vae-b200-web-p0-tip-requal/qualification.json`; raw command logs
  are under `runs/flux1-vae-b200-web-p0-tip-requal/evidence/`.

TASK-DONE flux1-vae-b200-web-p0-tip-requal

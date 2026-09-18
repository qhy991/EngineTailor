---
slug: flux1-vae-b200-terminal-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 19.677696228027344
metric_after: 19.677696228027344
metric_direction: lower
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
direction_id: flux-vae-terminal-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Exact tip 1aa88078 passed immutable-source, four-lane correctness, fresh timing, and one-trace saturation qualification unchanged; no new individually source-reachable disjoint consumer clears the fresh 5% or 1 ms bar."
direction_evidence: RESULT.md,runs/flux1-vae-b200-terminal-qualification/qualification.json,runs/flux1-vae-b200-terminal-qualification/nsys-summary.md
summary: "Exact current FLUX VAE tip qualified unchanged at 19.677696 ms; accepted up3/native-attention execution was proven and every residual legal direction remains terminal below the task bars."
---

# Exact-tip FLUX VAE saturation qualification

## Outcome

`STOP` is the required clean measurement outcome. The exact campaign tip passed
all immutable-source, correctness/control/rollback, timing, exclusivity, trace,
and archive checks. This task made zero product, test, recipe, default, package,
or stock-source changes; it ran zero optimization candidates and created no
commit. The existing up3 and native mid-attention defaults remain ON, while
`default_on: false` above means this measurement task changed no default.

The fresh metric authority is `19.677696228027344 ms`, used identically for
`metric_before` and `metric_after`. The one production trace found no new
guard-safe, individually source-reachable disjoint consumer at or above either
`0.983885 ms` (5%) or `1.000000 ms`.

## Five-step decision record

1. **Memory.** I skimmed `recipes/INDEX.md` and the FLUX/VAE entries in
   `EXPERIENCE.md`. TASK `recipe_ids` is empty, so no recipe was claimed as a
   consultation contract. The controlling memory was the archived Phase-1
   closure: five of five registered directions were already tested and
   terminal; up3 and native mid-attention were accepted, while convolution and
   whole-decode replay were measured STOPs.
2. **Evidence.** Before any hypothesis, I fixed the exact source/model/runtime
   receipts, ran initial smoke and 47 focused tests, then used the allowed
   system-timeline altitude from `nsys-omoe`. The contract explicitly forbade
   NCU, so no kernel-internal profiler was run. The fresh trace names all 221
   launches and separates device activity from launch gaps.
3. **Hypothesis.** With source unchanged, the exact accepted up3 and native
   mid-attention identities should execute, the removed whole-decode graph and
   legacy attention should remain absent, and any apparent current wall gap
   should reconcile to the already measured graph STOP rather than form a new
   consumer.
4. **Try.** Zero optimization candidates were legal. I ran the four required
   isolated-cache authority lanes, the literal benchmark once, and exactly one
   post-metric nsys capture of five steady default invocations.
5. **Judge.** The hypothesis held. Correctness, rollbacks, selectors, kernel
   identities, source provenance, and archive bounds are green; the raw gap and
   convolution exposure reduce to Phase-1 legal ceilings below both fresh bars.
   Verdict: `STOP`, no merge, no recipe draft, no self-dispatch.

## Immutable provenance and environment

| Receipt | Observed |
|---|---|
| branch | `task/flux1-vae-b200-terminal-qualification` |
| `HEAD` / `.task-base` / task ref / campaign tip | `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e` |
| tree | `087154d65e2143a870edf86565d9fdc696886483` |
| commits or tracked diffs since dispatch | `0` / none |
| TASK SHA-256 | `b717432fc0f5abc85d56df22ce66b758d33b6cd3d67a8b9f0f227074bf337aec` |
| compiled contract SHA-256 | `bbc01db8bd358b32f2f77ad1715b24d8d8471d9139a0654d75380ca56b6fb607` |
| focused intake SHA-256 | `717bd191ee7ae1f48bc549c738cfd2f5af9222390de3f372e6939add7f1d785a` |
| model config | 820 bytes; `ad6f0acb584ceb3d136d1e32b684dec65db24bffe9223df2bac0b45539d4e6b5` |
| model weights | 167,666,902 bytes; `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| model directory | `$HOME/models/flux1-vae/vae` |
| runtime | Python 3.12.13; Torch 2.11.0+cu130; CUDA 13.0; Triton 3.6.0; Diffusers 0.39.0 |
| attention backend | nvidia-cudnn-frontend 1.26.0; cuDNN backend 91900 |
| leased GPU | physical index 0; `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`; NVIDIA B200 sm_100 |
| exclusivity | zero compute processes before and after every wrapped GPU lifecycle; initial/final memory 0 MiB |

`CUDA_VISIBLE_DEVICES` remained the literal dispatch lease `0`. The manager's
untracked ecosystem snapshot/intake files stayed control-plane inputs and were
not modified or committed. All compile, Triton, CUDA, and extension caches were
fresh per lane under the pinned external `TMPDIR`, never under source.

The cuDNN Frontend package logged its existing multiple-libcudart discovery
warning on native-attention lanes. I did not alter
`CUDNN_FRONTEND_CUDART_LIB_NAME`: the task freezes the environment and the
focused suite checks that importing the backend does not mutate it. The exact
Torch/CUDA/frontend/backend/device contract validated at runtime, so this was
not package drift. The logs also retain the non-authoritative Torch/Diffusers
warnings instead of suppressing them.

## CPU, contract, and protected-source authority

- Compiled v2 task contract: PASS.
- Initial `python -m omoe.smoke`: PASS.
- `python -m pytest -q tests/test_flux_vae_mid_attn.py tests/test_flux_vae_up3.py`:
  47 passed.
- Final `python -m omoe.smoke`: PASS.
- `orchestrate/guard.py ... --warnings-as-errors`: PASS.
- Task-local source audit: PASS. Protected oracle/gate/benchmark/loader/harness
  blobs are byte-identical to `HEAD`; tracked/index diffs are empty; the removed
  `ANE_FLUX_VAE_CUDAGRAPH` / `flux_vae_graph` / `reduce-overhead` path has zero
  source matches.

## Four-lane correctness and rollback matrix

Every lane used a distinct cache root, loaded and content-checked the checkpoint
twice, proved separate reference storage with independent Diffusers agreement
`rel-L2=0` / `cosine=1`, returned finite BF16 `(1,3,1024,1024)` output, and
proved the seeded input plus all 244 parameter/buffer tensors and contents
untouched.

| lane | raw selectors | effective path | cache suffix | agreement | authority |
|---|---|---|---|---|---|
| default faithful | up3 unset; mid unset | up3 ON + native mid ON | `gate-default-0e8w69f1` | rel-L2 `7.088994e-03`; cosine `0.999974906` | `GATE PASS` |
| convicted control | up3 unset; mid unset | same accepted path; rotated latent channels | `gate-negative-control-ruim68gy` | rel-L2 `1.458737e+00`; cosine `-0.068047345` | `CONTROL PASS` |
| native-attention rollback | up3 unset; mid `0` | up3 ON + literal legacy mid block | `gate-mid-attn-rollback-z32_6dwp` | rel-L2 `7.093812e-03`; cosine `0.999974966` | `GATE PASS` |
| full post-bring-up rollback | up3 `0`; mid `0` | incumbent fullgraph compile | `gate-full-rollback-v7slgg98` | rel-L2 `7.095169e-03`; cosine `0.999974847` | `GATE PASS` |

The negative control therefore convicts the continuous-output gate by a wide
margin; no lane passed through a weakened threshold or changed oracle.

## Fresh literal metric

Command, unchanged from the compiled contract:

```text
python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

The process used one fresh compile/warmup lifecycle and the benchmark's three
excluded warmups, followed by the literal retained block:

| repeat | vae_decode_ms |
|---:|---:|
| 1 | 19.84284782409668 |
| 2 | 19.666208267211914 |
| 3 | 19.677696228027344 |
| 4 | 19.66547203063965 |
| 5 | 19.792768478393555 |

Median: `19.677696228027344 ms`. Span: `0.17737579345703125 ms` against
`1.000000 ms`; `noise_ok=true`. No outlier was dropped and no retry was legal or
used.

The fresh value is `+1.392256228 ms / +7.6140%` from the nominal archived
`18.285440 ms`, beyond `max(1 ms, 2%)`. Retained evidence localizes this as a
same-source launch-gap-level shift, not source/kernel regression: current nsys
mean wall/kernel-active is `19.693123/17.194901 ms`, versus the archived direct
current-tip trace `19.606045/17.226106 ms`—only `+0.087078/-0.031205 ms`—with
the same 221 direct kernels and accepted identities. The fresh metric and trace
agree, while device kernel time did not regress. The evidence does not isolate a
narrower host scheduling cause, so no unsupported cause or permitted-noise retry
is asserted.

## Sole production nsys capture

Exactly one capture was run after timing with Nsight Systems
2025.6.3.541. Load, compile, eight warmups, and output setup occurred before
`cudaProfilerStart`; five steady default decodes were captured with CUDA, NVTX,
OS runtime, kernel, and CUDA-graph node tracing.

| repeat | NVTX wall | kernel active | device union | wall-device | pre-first | internal gaps | post tail | kernels |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20.463438 | 17.143591 | 17.144583 | 3.318855 | 2.239133 | 1.053502 | 0.026220 | 221 |
| 1 | 19.573613 | 17.161607 | 17.162727 | 2.410886 | 1.560341 | 0.818526 | 0.032019 | 221 |
| 2 | 19.341644 | 17.181801 | 17.182793 | 2.158851 | 1.400711 | 0.737148 | 0.020992 | 221 |
| 3 | 19.499347 | 17.223495 | 17.224519 | 2.274828 | 1.414975 | 0.831391 | 0.028462 | 221 |
| 4 | 19.587572 | 17.264009 | 17.265033 | 2.322539 | 1.497827 | 0.791548 | 0.033164 | 221 |
| mean | 19.693123 | 17.194901 | 17.195931 | 2.497192 | 1.622597 | 0.846423 | 0.028171 | 221 |

All five repeats used one stream. Each had zero memcpy, one 18,432-byte memset,
zero allocation/free APIs, zero `cudaGraphLaunch*`, and null graph/node IDs.
Launch APIs were exactly 158 `cuLaunchKernel`, 60 `cuLaunchKernelEx`, and 3
`cudaLaunchKernel_v7000` per repeat. Five `cudaEventSynchronize` calls are
reported but not added to kernel active: their residence overlaps GPU work.

Dynamic default proof:

- exact native mid-attention kernel
  `cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16_knob_7_128x128x512_4x1x1_cga1x1x1_kernel0_0`:
  one launch/repeat;
- legacy `fmha_cutlassF_bf16_aligned_32x128_gmem_sm80`: zero;
- `_plain_partial_welford_kernel`: 5/repeat;
- `_residual_partial_welford_kernel`: 2/repeat;
- `_merge_welford_kernel`: 7/repeat;
- `_affine_silu_kernel`: 7/repeat.

The largest exact kernels were the s64 convolution core at `4.892970 ms` per
repeat, the s256 convolution core at `1.982529 ms`, up3 affine-SiLU at
`1.396604 ms`, and native SDPA at `0.920317 ms`.

## Non-additive exposure and Phase-1 reconciliation

Fresh bars are `0.983885 ms` (5%) and `1.000000 ms`. Raw perfect deletion is a
semantic upper bound, not a legal implementation.

| non-additive role | launches/repeat | raw perfect-deletion ceiling | fresh share | disposition |
|---|---:|---:|---:|---|
| convolution core + padding | 35 | 7.515932 ms | 38.1952% | Phase-1 four-engine/preparation over-credit bounded the legal source route to `0.355123 ms / 1.861%`; STOP |
| Inductor fused glue roll-up | 155 | 6.133758 ms | 31.1711% | aggregate of many semantic ops, not one disjoint source seam; compiled-tip attribution already mapped it; no unnamed/sub-floor split |
| accepted up3 custom | 21 | 2.379666 ms | 12.0932% | live accepted implementation; prior paired win `3.833616 ms / 15.6493%`; not deletable residual work |
| accepted native SDPA | 1 | 0.920317 ms | 4.6770% | below both fresh bars; prior paired mid-attention win `2.682047 ms / 12.7915%` remains accepted |
| attention projection/glue | 9 | 0.245228 ms | 1.2462% | below both bars |
| direct-launch gap envelope | — | 2.497192 ms | 12.6905% | real safe same-process 221-node replay saved only `0.580816–0.919904 ms / 3.02–4.67%`; STOP |

The process-separated graph result of `1.218271 ms / 6.30%` remains explicitly
non-authoritative. Once fail-closed selector/state checks and caller-owned output
are charged, all three same-process pairs miss the fresh `0.983885 ms` and
`1 ms` bars. Gross direct-launch gap is therefore not a new source consumer.

Phase-1 reconciliation is complete:

- compiled-tip attribution mapped the production launch set without source;
- up3 is present and retains its measured win;
- native mid-attention is present, retains its measured win, and the legacy
  fallback is absent;
- the convolution direction remains capped at `0.355123 ms`;
- whole-decode replay remains absent and capped below both bars.

No genuinely new, source-reachable, guard-safe disjoint consumer individually
clears either bar.

## Archive, mutation, and cost audit

- One `.nsys-rep`, one exported SQLite, zero NCU artifacts, zero network/package
  operations, zero stock-source mutation, zero candidate sampling/implementation.
- Every run artifact is below 45 MiB; the largest is the 1,769,472-byte SQLite.
  There are no symlinks and total evidence is under 3 MiB before RESULT/manifest.
- `RESULT.md` and `runs/**` remain uncommitted. No worker-owned source exists to
  commit, so `HEAD` correctly remains the immutable campaign tip.
- Core evidence: `qualification.json`, `source-audit.json`,
  `nsys-analysis.json`, `nsys-summary.md`, `nsys/terminal.nsys-rep`, and the
  authority logs under `logs/`.
- Two transparent task-local controller setup receipts are retained: the first
  provenance helper lacked the repo on `sys.path`, and the first source-audit
  helper misclassified permitted run/manager inputs. Both were corrected only
  inside untracked evidence; neither invoked an authority gate, changed source,
  or represented environment/package drift. The retry/final receipts are green.
- Work began at `2026-08-04T19:11:46Z`; all authority, timing, trace, and final
  audit work completed well inside the task wall budget.

No generalizable new mechanism was learned, so no recipe was drafted. A future
manager may reopen only on measured evidence for a distinct exact source seam
whose current recoverable ceiling clears the then-current bar; this worker does
not nominate or dispatch one.

TASK-DONE flux1-vae-b200-terminal-qualification

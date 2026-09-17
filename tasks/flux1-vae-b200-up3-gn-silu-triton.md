---
task_contract_version: 2
change_class: candidate
source_change_paths: "omoe/backends/flux_vae_up3.py,omoe/model_flux_vae.py,tests/test_flux_vae_up3.py,recipes/INDEX.md,recipes/flux-vae-up3-groupnorm-coalescing.md"
integration_policy: automated
model: "FLUX.1 AutoencoderKL decoder; ModelScope AI-ModelScope/FLUX.1-dev vae; weights sha256 f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"
hardware: "1x NVIDIA B200 sm_100 under one exclusive campaign GPU lease; CUDA 13.0; torch 2.11.0+cu130"
workload: "decode-only latent B=1,C=16,H=128,W=128 to BF16 RGB 1024x1024; seed=0; fixed-shape torch.compile candidate; median-of-5 CUDA-event timing; exclude load, compile, input creation, output checks, encode, DiT, and IO"
primary_metric: "vae_decode_ms"
metric_direction: "lower"
benchmark_command: "python -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile"
benchmark_repeats: 5
guardrail_command: "python -m omoe.gate_flux_vae"
noise_budget: "one leased B200 with no foreign process on its physical UUID before or after a timing block; invalidate any externally overlapped block; candidate-off/on each receive at least three warmups and five CUDA-event samples in one order-balanced same-process run; require span <=2% or 1 ms, whichever is larger; allow one complete retry only for a timestamped contamination or noise failure"
metric_level: L2
cell: "16"
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "FLUX-VAE-P1-UP3-GN-SILU-TRITON"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "walloss-b200-pointwise-portfolio,native-elementwise-256bit-vectorization,bitexact-triton-needs-scalar-lowering-sm100,native-fragment-reachability-gates-fuse,single-launch-bytes-set-the-bandwidth-roofline,epilogue-transcendental-lowering,header-jit-source-fusion,ceiling-estimates-expire-when-the-tip-moves,residual-add-norm-fusion"
direction_id: "flux-vae-up3-gn-silu-triton"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "flux1-vae-b200"
ecosystem_policy_version: 1
optimization_intake_path: "targets/flux1-vae-b200/ecosystem/intake.json"
optimization_intake_sha256: "bd572dd1d742d6a07980670f6de6f912f65a41e580c5e2546d0d5f70d51017a7"
ecosystem_candidate_ids: "triton"
win_bar: ">=5% e2e or >=1 ms absolute"
headroom_citation: "runs/flux1-vae-b200-compiled-tip-attribution-r2/evidence/attribution.md maps seven exact up3 GroupNorm/SiLU/residual chains to 6.720121 ms (27.663% of the accepted 24.293184 ms tip). The family needs 1.174821x / 14.8807% local reduction to save 1 ms or 1.220628x / 18.0750% to clear 5%. Representative residual-inclusive C128 NCU measured 981.152 us, 2,147,522,304 DRAM-read bytes, 16 load sectors/request, about 91% excessive sectors, 77.1% long-scoreboard stalls, and no spills."
budget_limit: "one Codex ultra-effort non-fast worker, at most 4h wall and three candidate configurations total; finish source experimentation by 3h15, begin final report by 3h30, and hand off by 3h50; one exact baseline, one op-family projection sweep, at most one integrated exact candidate plus one numerics-lowering variant, at most one targeted candidate NCU launch after an op-level projection clears the 1 ms bar; never profile the full decoder with NCU; no package installation, environment mutation, generated-cache edits, or stock Diffusers/Torch/Triton/site-packages edits"
gate_module: omoe.gate_flux_vae
gate_command: "python -m omoe.gate_flux_vae"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Coalesce the fixed-shape FLUX VAE up3 GroupNorm/SiLU family

Read `.task-contract.json` first. This is one bounded candidate task against
the accepted 24.293184 ms compiled tip. The frozen eager oracle and every judge
remain untouched. Work only on the candidate seam and self-dispatch nothing.

## Exact target and candidate boundary

The verified trace identifies seven non-additive up3 chains, each reached once
per decode and totaling 6.720121 ms / 34 physical launches:

| signature / exact site | current exposure | fixed tensor contract |
|---|---:|---|
| `up_blocks[3].resnets[0].norm1 -> nonlinearity` | 1.270967 ms | BF16 logical `(1,256,1024,1024)`, input stride `(268435456,1,262144,256)`, GN32, 8,388,608 values/group |
| four C128 plain `norm -> nonlinearity` sites | 2.959547 ms total | BF16 logical `(1,128,1024,1024)`, input stride `(134217728,1,131072,128)`, GN32, 4,194,304 values/group |
| two C128 `BF16 residual add -> norm -> nonlinearity` sites | 2.489608 ms total | same C128 contract; the rounded sum is also consumed as the next shortcut |

The exact seven source sites are resnet0 `norm1`, resnet0 `norm2`, the resnet0
sum feeding resnet1 `norm1`, resnet1 `norm2`, the resnet1 sum feeding resnet2
`norm1`, resnet2 `norm2`, and the resnet2 sum feeding decoder
`conv_norm_out -> conv_act`. Physical launch groups are `175-178`,
`181-184+186`, `189-193`, `196-200`, `204-208`, `211-215`, and `218-222`.
Physical launch 203 is outside the declared overlay; do not count it.

The portfolio must measure at or below 5.720121 ms to project a 1 ms saving,
or at or below 5.5054618 ms to project 5%. No single chain is eligible alone.
Implement and judge a reusable three-signature family: C256 plain, C128 plain,
and C128 residual-inclusive.

## Protected and allowed source

Allowed product source is exactly the front-matter list. The intended seam is:

- new `omoe/backends/flux_vae_up3.py` for repo-owned fixed-contract Triton
  operators and the candidate-only up3 decode closure;
- candidate-only edits in `omoe/model_flux_vae.py`, retaining the literal
  `variant="compile"` as the gate/benchmark-selected candidate and an explicit
  `ANE_FLUX_VAE_UP3=0` incumbent-compile rollback;
- CPU-safe structural tests in `tests/test_flux_vae_up3.py`.

Do not change `FluxVAEDecoder.__init__`, `configure_runtime`,
`scale_flux_latents_for_decode`, `_decode_upstream`, or `decode`. Do not touch
`omoe/gate_flux_vae.py`, `omoe/bench_flux_vae.py`, `omoe/loader_flux_vae.py`,
`omoe/smoke.py`, `omoe/harness.py`, `orchestrate/**`, `omoe/ops/**`, upstream
Diffusers, stock packages, or any generated Inductor/cache file. Reuse all
convolutions, mid attention, up blocks 0-2, and output convolution unchanged.

Triton 3.6 has a native SM100 lowering and is appropriate here because the
measured problem is a memory/coalescing reduction, not tensor-core compute.
That fact is an implementation option, not proof of speed. A natural first
implementation is `torch.library.triton_op` plus `wrap_triton`, with fake/meta
registration so `torch.compile(fullgraph=True)` keeps a real custom-op launch.
A repo-owned custom-op boundary is also legal if the preferred wrapper is
unavailable. Silent eager or incumbent fallback is a failed candidate.

## Mandatory semantics

- GroupNorm uses 32 groups, correction 0, epsilon `1e-6`, FP32 statistics and
  affine arithmetic, and BF16 output. Verify actual weight/bias dtype and every
  stride instead of assuming them.
- Start with the exact SiLU expression used by the incumbent. Approximate
  transcendental lowering is a separate final candidate only after the exact
  family is correct and locally fast enough; never mix it silently.
- Residual-inclusive forms must materialize the same BF16-rounded residual sum
  before FP32 statistics and return that rounded sum where the next shortcut
  consumes it. Prove alias ownership before any in-place write.
- JIT, autotuning, allocation, metadata inspection, and verification happen
  before timing. Unsupported shapes and `ANE_FLUX_VAE_UP3=0` use the untouched
  incumbent compiled path.

The incumbent faithful result already consumes 88.7% of the rel-L2 allowance
(`7.097091e-3` against `8e-3`), so a green local tolerance is not acceptance.
Only the unchanged full gate is authoritative.

## Required evidence sequence

1. Record the immutable base/HEAD, task hashes, environment, checkpoint,
   physical GPU UUID, and process inventory. Run smoke, the exact incumbent
   gate/control with `ANE_FLUX_VAE_UP3=0`, and one clean literal benchmark.
2. Reproduce the three real signatures and measure the full incumbent chains,
   not only their largest leaf. Build a bytes/traffic floor and a weighted
   family projection with all seven invocation counts. Preserve exact tensors,
   strides, weights, bias, rounded residuals, raw CUDA-event samples, outputs,
   and commands.
3. Implement exact semantics first. Test each signature against the incumbent
   with max-abs, rel-L2, cosine, finite/dtype/stride checks, and rounded-residual
   equality where applicable. Prove candidate dispatch and candidate kernel
   counts; a clean null caused by fallback is STOP, not correctness.
4. Before model integration, require the measured weighted family projection
   to save at least 1 ms. If it misses, STOP without broadening the source or
   trying an attention/convolution candidate.
5. For a projected candidate, inspect its Triton IR/PTX and final SASS where
   available: vector load/store width, sectors/request implication, FP
   contraction/packed operations, registers, shared/local memory, spills, and
   occupancy. Apply the scalar-lowering recipe only to an actual unrounded
   multiply-add seam; do not cargo-cult a block-size rule.
6. At most once, follow `.agents/skills/ncu-report-skill/SKILL.md` on one exact
   candidate representative launch. Compare duration, DRAM bytes, L1 sectors/
   request, L2 hit, long-scoreboard stalls, occupancy, registers, and spills to
   archived launch 189. Never run NCU across the decoder.
7. Integrate through the named candidate seam. Run the faithful gate, negative
   control, rollback gate, and one same-process order-balanced incumbent/
   candidate A/B with at least five samples per arm. Then run the literal
   benchmark command once on candidate default.
8. Check the leased GPU's physical UUID immediately before and after every GPU
   timing/gate block. Unmanaged TP4 jobs have previously ignored ANE flock
   files. If a foreign process overlaps, mark the entire block invalid, wait
   for a clean window, and use the one allowed retry. Never accept or average
   contaminated samples.
9. Run final smoke, tests, guard-relevant source audit, gate/control/rollback,
   immutable protected-function proof, commit, RESULT, and worker handoff.

## Decision rules

- `WIN`: unchanged gate and control pass; rollback passes; candidate dispatch
  is proved; the clean same-session paired median saves **>=1 ms absolute OR
  >=5%**; the literal candidate benchmark is consistent within noise; no
  unexplained spill/local-memory or moved-outside-metric work. Make the new
  `compile` candidate default and retain `ANE_FLUX_VAE_UP3=0` rollback.
- `STOP`: the local family projection misses 1 ms, exactness/gate fails, the
  integrated paired result misses both OR bars, only fallback executed, or the
  candidate cap expires. Routine reject source is archival evidence, not live
  campaign code. State a concrete reopen trigger.
- `FAIL`: smoke, protected guard, faithful gate/control authority, rollback, or
  required evidence integrity is red. `ENABLE` is not authorized for scaffolding
  without a qualifying performance result.

Classify all nine declared recipes exactly once. Existing recipes already
cover the expected mechanisms; create the optional new recipe only if the run
discovers a genuinely transferable new mechanism, otherwise leave it absent.
Report all candidates and rejects, exact cost, and at most two manager-owned
new directions without dispatching them.

Keep `RESULT.md` and `runs/**` untracked. Run:

`python -m orchestrate.campaign.worker_handoff --slug flux1-vae-b200-up3-gn-silu-triton`

The exact final non-empty line is:

`TASK-DONE flux1-vae-b200-up3-gn-silu-triton`

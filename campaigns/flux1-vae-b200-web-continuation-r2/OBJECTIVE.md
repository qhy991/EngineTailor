# OBJECTIVE — FLUX.1 VAE B200 web continuation R2

## Owner authorization

- The owner explicitly authorized continued optimization on 2026-08-08.
- Create a new coverage-v1 campaign. Do not rewrite or force-reopen
  `flux1-vae-b200-web-continuation`, which exhausted its task and wall budgets
  in `stopped_incomplete` after its final read-only qualification lacked two
  selector-specific launch counters.
- Resume from the audited integration tip
  `1e497ab21b1f64cd4f4112d7708c5540aecccade`, preserving the historical
  substrate pin `6ecff2b46cb416c79dddcc4a41e9a0ac9bd192bc` and the two verified
  default-on wins already integrated there. The predecessor is evidence, not
  newly dispatched work.

## Fixed target

| Field | Value |
|---|---|
| Model | FLUX.1 AutoencoderKL decoder only; weights `$HOME/models/flux1-vae` |
| Hardware | 1x NVIDIA B200 sm_100 |
| Engine | omoe `flux_vae` family at the audited predecessor integration tip |
| Environment | pinned shared environment recorded by predecessor vendor receipts; no worker package mutation |
| Workload | BF16, batch 1, 1024px decode only |
| Primary metric | `vae_decode_ms`, median of five CUDA-event samples, lower is better |
| Correctness | unchanged `python -m omoe.gate_flux_vae` continuous-output gate plus convicted negative control |

The reference decoder, scaling helpers, gate, harness, input construction, and
metric semantics are frozen. Full DiT/txt2img, encode, 2048px, and quantization
without a separately frozen quality contract remain out of scope.

## Accepted tip and rollback

The immutable opening tip is
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. It contains:

- accepted up3 GroupNorm/SiLU Triton;
- accepted native SM100 cuDNN Frontend mid attention;
- accepted up2 GroupNorm/SiLU Triton;
- accepted default-on up1+up2 ConvTranspose replacement.

The last verified paired source win reduced `17.458240509033203` to
`16.214783668518066 ms` (`-1.2434568405151367 ms`, `-7.1225%`). The archived
terminal attempt observed `16.167327880859375 ms` and green smoke/tests/gates,
but is not qualification authority because it exceeded its hard wall and did
not emit proof of exactly 18 up2 and 21 up3 named launches.

Rollback for every new candidate is the independently requalified current
integration tip at that candidate's dispatch time.

## Scientific goal

First repair the terminal qualification evidence gap without changing source.
Then beat the requalified tip using current-tip measurements, existing oMoE
recipes, public implementation evidence, and standard Blackwell optimization
levers. Reuse an existing implementation before writing a custom kernel.

The manager must consult and explicitly classify at least these recipes:

- `ceiling-estimates-expire-when-the-tip-moves`;
- `native-fragment-reachability-gates-fuse`;
- `flux-vae-mid-attention-sm100`;
- `flux-vae-convolution-geometry-sm100`;
- `flux-vae-host-cudagraph-sm100`;
- `torch-compile-fusion-reopens-graph-replay-stop`;
- `attn-backend-gputime-under-graph`.

Candidate generation must be driven by fresh source-mapped profiling. The
preferred bounded search axes are:

1. establish or falsify the exact up0 resize/consumer layout boundary, then
   test a separately gated up0 ConvTranspose only if its conservative closure
   clears the live bar;
2. rank the remaining convolution sites by source closure and test a distinct
   reachable implementation, layout, or fusion portfolio rather than another
   knob-only replay of the convicted geometry ANTI recipe;
3. test GroupNorm/SiLU/residual or producer-consumer fusion only where the
   exact closure has enough recoverable time and the frozen gate remains valid;
4. test channels-last/layout-copy elimination only with allocation/layout
   reachability proof and end-to-end paired A/B;
5. revisit compile/graph composition only when a changed precondition produces
   at least the live admission bar after safety overhead.

KernelWiki, NCU, IKET, CuTe/PTX, and custom kernels are earned by a measured
hotspot. Public claims and isolated microbenchmarks are hypotheses, never wins.

## Success metrics

1. Primary: lower `vae_decode_ms@1024` versus the same-process current tip.
2. WIN bar: at least 5% e2e or at least 1 ms absolute, recomputed after every
   integrated win.
3. Correctness: gate PASS, convicted negative control PASS, immutable oracle
   and model tensor fingerprints.
4. Evidence: median-of-five with bounded noise, source-to-kernel reachability,
   paired A/B for every performance claim, and independent verification.
5. Completion: all registered directions and snapshotted recipes dispositioned
   and one green read-only final qualification at the exact final tip.

## Budget

| knob | value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 12 |
| max_wall_hours | 36 |
| auto_merge | true for independently verified eligible source only |
| min_e2e_gain | 0.05, with the explicit 1 ms alternate bar |
| max_consecutive_stops | 3 |

## Required opening sequence

1. Print campaign status and requalify exact tip `1e497ab2...` with no source
   change. The bounded profiler must emit and archive selector-specific proof
   of exactly 18 up2, 21 up3, two accepted strided-dgrad sites, and one native
   SM100 SDPA launch. Use a worker wall that can complete the registered
   commands; do not retry inside the task.
2. If qualification is green, capture a fresh exact-tip literal median and
   source-mapped residual attribution. Previous ceilings are evidence only.
3. Refresh focused public-source/public-docs review for the measured hotspots,
   update a reviewed intake, and register its exact hash before any mutating
   candidate task.
4. Register and dispatch at most one serial candidate direction at a time.
   Every task cites an exact floor item, live admission bar, recipe set,
   falsifier, source-reachability evidence, and rollback.
5. After every verified terminal event, update PLAN and either dispatch the
   next legal direction, evidence-close it, or perform the required replan.
6. End with a new read-only exact-tip qualification; only its independently
   green archive is promotion authority.

## Human escalation

Escalate only if a candidate requires changing oracle/gate semantics, changing
the pinned workload/precision, introducing an unaudited runtime dependency, or
editing upstream Diffusers outside the legal vendor/candidate surface.

## Authoritative predecessor evidence

- `campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase6-budget-terminal-20260806.md`
- `runs/flux1-vae-b200-web-terminal-qualification/RESULT.md`
- `runs/flux1-vae-b200-web-terminal-qualification/evidence/qualification.json`
- `runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/RESULT.md`
- `runs/flux1-vae-b200-web-p2-post-up2-attribution/RESULT.md`
- `targets/flux1-vae-b200/ecosystem/intake.web-continuation-p2-20260806.json`

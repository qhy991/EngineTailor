# Qwen-Image-2.1 M4: complete image latency

The owner authorized twelve hours after demonstrated local feasibility and
subsequently requested the latest remote task-launch workflow and two main
image sizes: **512x512 and 1024x576 (16:9)**. Complete image generation time is
the primary metric. Quality, execution fidelity and resource limits constrain
adoption. Do not use language-token agreement as an image-quality measure.

## Fixed clock and ownership

Read CLOCK.json. The window is 2026-10-11T00:43:14Z through 12:43:14Z (Beijing
08:43:14 through 20:43:14). Source-search cutoff is 09:13:14Z (17:13:14 Beijing),
preserving 3.5 hours for full final verification, archiving and delivery. Remote
workflow reconciliation, trusted gate preparation, originals, calibration,
queueing, approvals and failures consume this same window. Do not reset it.
The higher resolution was requested after 512 feasibility; its feasibility is
still required inside this existing window. Do not claim it works in advance.

Use Codex Astra/xhigh/fast0 and real tracked Goal, at most three logical workers
and six total tasks, including calibration, evaluation and final qualification.
The manager alone dispatches and owns PLAN. The root bootstrap agent owns the
new trusted gate/control adaptation; it does not dispatch competing source
tasks. Its explicit readiness receipt is required before gated work. Read
MANAGER-HANDOFF.md and preparation/BOOTSTRAP.json for the current handoff.

Every GPU/model load, compile, correctness check, timer, profile and service
shares `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. These logical
slots are one physical M4. Stop CPU tests, builds, broad searches and hash scans
during timing. Keep model processes bounded; inspect real PIDs, result files
and progress rather than treating tmux presence as progress. Track preparations
with run-preparation and acknowledge each terminal result with a review.

## Target and measured feasibility

Target ID: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`.
Model: JoyFusionAI/Qwen-Image-2.1-MLX-4bit at
`c78c0880dfa969d42a406e6abfadc2375bfa118d`. Runtime reference: mflux
`f0bf9cf0506a2ae15115af1c72e3dc0093e41597`, MLX 0.32.3, installed in the
isolated `tmp/qwen-image21/venv`. Preserve its dependency receipt and licenses.
M4 16 GiB, macOS 27.0.1; no other host. Transformer is affine 4-bit, text encoder
BF16, VAE mixed 4-bit/BF16. This is neither GGUF q4_k_m nor an all-4-bit model.

The 20 model files have verified sizes and published hashes. Three 512 draws
completed in 220.71, 210.41 and 212.72 seconds. Full-image review passed basic
composition and Chinese/English lettering. The repeated EN seed produced exactly
identical decoded RGB. Peak process footprint reached 6.51 GB; MLX reported up
to 5.85 GB. These counters differ; continuous reserved peak remains unknown.
Read reports/qwen-image21-m4-preparation-20261011/ for raw evidence. This is
feasibility, not a qualified optimized engine. Larger resolutions need their
own evidence. No editing, image-to-image, batches or interactive-server claims.

## Inputs and timing

Keep 40 denoising steps, linear scheduler, guidance 1, one image/fresh process,
low-RAM and the pinned upstream VAE policy. No LoRA, step-cache/TeaCache,
precision downgrade, smaller image, changed text, steps or scheduler. Propose
four original outputs: the real EN three-cup composition and ZH bilingual cafe
poster, each at both requested sizes. Review complete originals and candidates;
record quality failures honestly rather than removing them from the denominator.

Time both resolution cases separately using the same EN composition and seed.
Primary latency spans process creation, imports/weight access, prompt encoding,
compilation, all denoising steps, VAE and saving the completed image. Also report
available stage times, not invented phase attribution. No cache flush is implied
by fresh process; retain identical operating-system cache policy in both arms.
Use all prescribed paired samples; never select a lucky redraw. An observer that
saves trajectories is not a performance benchmark.

The trusted protocol is prospectively frozen after reference calibration.
Independent evaluation must confirm a positive paired complete-latency gain,
with no arbitrary positive effect-size floor, and no slower resolution median.
Until a numerical tolerance has separate evidence and review, only exact-no-drift
transformations may be accepted. This initial restriction is not a conclusion
that numerically different kernels cannot help. Quality review, finite/shape
checks, reference trajectory comparisons, full-rollout image comparisons and
actual corrupt-output negative controls are required. Frozen original images,
initial noise, text inputs and trajectory observations cannot be replaced with
later accepted candidates. Missing independent numbers stay unknown.

## Preparation, exploration and acceptance

The latest upstream workflow (2706958d, PR #31) separates exploration from
evaluation. Read docs/TASK-INTENTS.md and the local REMOTE-WORKFLOW-REVIEW.md.
An `exploration` task must be archive_only, with a prospective request/time cap;
its local checks do not trigger full independent acceptance and cannot merge
source. Warmups and repeats count toward its request cap. A promising result
becomes a separate `evaluation` task with independently verified original-corpus,
numerical, semantic, timing and resource evidence. Do not manufacture PASS for
screening tasks. Final qualification uses the existing read-only lifecycle;
`task_intent: final_qualification` is reserved and unsupported.

Before source dispatch, require both-size feasibility, a trusted image-specific
gate and precision registration, reviewed observer equivalence/negative control,
complete immutable originals and registered ecosystem intake. Evaluation also
requires A/A calibration. These must be enforced in the compiled contract.
The root is implementing this protected adaptation; the manager must not edit
the acceptance machinery or ask an optimization worker to do it. Prepare the
intake and plan while waiting, then consume its exact readiness receipt.

Fresh base -> campaign -> task is the runtime lifecycle. The first new target
candidate may select pinned upstream components through a readable target-owned
entry; it must prove an actual net gain. No zero-gain bringup is an ENABLE.
Do not optimize the shared installed mflux or main. The reference installation
stays immutable. Trusted preparation files do not constitute a target engine.

Measure actual text-encode, denoising, VAE and phase handoff costs. Existing
whole-transformer compilation, text-prefix caching and fused norm/RoPE are
already in upstream; re-labeling them is not progress. Assess local, block and
whole-denoising-step scopes separately. Reuse applicable recipes and focused
ecosystem evidence before custom kernels. Fuse only when removed work exceeds
new synchronization, memory, compilation and scheduling costs end to end.

Budget from full observed worker + independent + archive costs. At 512, even
two cases x five pairs can cost over an hour per draw; the larger case costs
are still unknown. Six task slots are a cap, not a quota. Reserve final time
before exploration/evaluation, and stop dispatching if the complete chain cannot
fit. Three consecutive STOPs require evidence-based replan, not blind retries
or a saturation claim. Record prospective experiment plans and attributed
feedback/reviews, retain every terminal archive and update recipes/INDEX where
a transferable lesson exists.

At cutoff, only selected-tip final qualification and delivery remain. Only an
independently green exact-tip and public-entry qualification permit source
promotion or hardware-qualified target claims. At hard end, stop model work,
clean owned processes and archive completed evidence; pause the heartbeat and
wait for user budget. Never auto-renew. Old text-agent stages remain terminal.
No remote push in this new model campaign; prior-result PR #29 is already open.

# Qwen-Image-2.1 on M4: feasibility before the 12-hour campaign

Issue: https://github.com/qhy991/EngineTailor/issues/27

Owner authorization: prepare `JoyFusionAI/Qwen-Image-2.1-MLX-4bit` on the local
Apple M4 / 16 GiB, then start **12 hours only after actual feasibility passes**.
The owner freed local disk; approximately 38.5 GB was available at preparation
admission. The formal campaign clock has not started. Old text-agent campaigns
remain terminal and keep their original clocks and failures.

## Fixed source and storage

- Model revision: `c78c0880dfa969d42a406e6abfadc2375bfa118d` of
  [JoyFusionAI/Qwen-Image-2.1-MLX-4bit](https://huggingface.co/JoyFusionAI/Qwen-Image-2.1-MLX-4bit).
  Repository files total 20,479,441,512 bytes. Preserve its `qwen-research` license.
- Runtime under review: [mflux](https://github.com/mflux-community/mflux) commit
  `f0bf9cf0506a2ae15115af1c72e3dc0093e41597` (source version 0.22.0).
  Its actual release tag is `v.0.22.0`; installation here pins the reviewed Git
  commit, not a moving branch. The model card's earlier conversion commit is
  `8c00dab2505a96019df9d30bc9c223bf20d733c4`.
- Isolated environment: `tmp/qwen-image21/venv/`; existing text-agent environment
  remains unchanged. Weights: `model-cache/hub/`, at the exact snapshot revision.
- All model loads, compilation, generation and profiling must hold the existing
  single-Metal lock `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
  Check for other live accelerator jobs before admission. Downloads use no GPU.

## What the 4-bit name does and does not establish

The model card describes a 4-bit transformer and partly quantized VAE; the
Qwen3-VL text encoder remains BF16. Disk size and another machine's reported
peak do not establish feasibility on this 16 GiB host.

The selected runtime creates latents, encodes the prompt, runs the denoising
loop, then decodes with the VAE. Its CLI registers a memory-saver callback.
`--low-ram` also selects VAE tiling and a cache limit; a single-seed process can
release the transformer before VAE decoding. Use one seed per process.
The runtime's image `generation_time` comes from the denoising progress bar;
measure complete process/request wall time separately so encoding, loading and
VAE cost cannot disappear from the reported end-to-end number.

Upstream text-prefix reuse and fused Q/K norm+RoPE are already part of this
baseline. Measure them before proposing their reinvention. Step-cache/TeaCache
reuses prior noise predictions and changes the trajectory; keep it disabled.
Keep 40 steps, linear scheduler, guidance 1.0, no negative prompt, no LoRA and
the original weights. The text-only export is not a complete editing checkpoint.

## Bounded initial feasibility

1. Finish isolated installation, save dependency/source versions, and download
   the exact model snapshot. Validate file sizes and the published weight hashes
   before loading. Leave at least 8 GB free during subsequent generation.
2. Run one English 512×512 image, seed 42, 40 steps, low-RAM mode. Record the
   complete command, outputs, exit status, dimensions, process wall time, peak
   RSS, host swap/disk observations and any available allocator measurements.
   Preserve loading/encoding observations; post-encoding reset peaks are not
   whole-process memory peaks.
3. If safe, run one Chinese prompt and repeat the English seed in fresh
   processes. Inspect the complete images for blank/corrupt output and basic
   prompt adherence; compare the repeated original. Every failure remains in
   the record. One completed image alone is not stability or engine acceptance.
4. The owner selected 512×512 and 1024×576 (16:9). Run the bounded 1024×576
   feasibility case after the safe 512 repeat. Do not infer larger support
   from the model card. Report each resolution separately.

Each run is bounded to 30 minutes. Abort its own process group on sustained RSS
over 13 GiB (10 seconds), host swap growth over 2 GiB, or free disk below 8 GB.
These are conservative local feasibility bounds, not claims about the model's
theoretical memory requirement. A resource abort is evidence, not permission to
change weights, truncate prompts or silently reduce the sampling schedule.

Initial real prompts (fixed before model generation):

- English / seed 42: `A studio product photograph of exactly three ceramic cups
  on a wooden table: a red cup on the left, a blue cup in the center, and a green
  cup on the right. Plain cream background, soft window light, no writing.`
- Chinese / seed 43: `一张简洁的咖啡店海报，米白色背景。画面中央是一杯拿铁，旁边放着两颗咖啡豆。
  海报顶部清晰写着四个汉字“今日咖啡”，底部写着“COFFEE”。柔和自然光，干净的平面设计。`

## Before source optimization

The successful 512 repeat anchored the fixed clock at 2026-10-11T00:43:14Z.
It ends at 12:43:14Z; source search ends at 09:13:14Z. Larger-resolution
feasibility, baseline/oracle preparation and queue/failure time consume it. Use a separate campaign,
Astra/xhigh/fast0, a real tracked Goal and one persistent manager as dispatcher.
Retain at most three logical workers with one physical Metal lease. Set attempt
and full final-qualification reserves from measured complete-run costs.

Use the EN composition and ZH bilingual poster at both requested resolutions.
The four-image quality set and two-resolution timing set keep prompt/seed
settings fixed. Earlier six-prompt breadth was a proposal, not a frozen corpus. Freeze original full images, prompt/settings hashes,
initial noise, and reference trajectory observations once. Define and review a
diffusion-specific gate before source dispatch: finite/shape checks, same-input
reference stage/trajectory comparisons, final image metrics, corrupt-output
negative controls and full-image semantic review. Language-token 98% agreement
is not an image gate. Calibrate repeated reference runs before setting numerical
tolerances, then freeze them prospectively; a failed candidate cannot set its
own tolerance.

Keep task quality, engine fidelity and speed separate. Report complete image
latency, encoding time, per-step denoising time, VAE time, load/handoff costs,
memory and failures. Profile actual phase shares. Assess local fusion, block
compilation and whole-step execution separately; only independently verified
net end-to-end gains are eligible. Retain a rollback and all rejected evidence.

Register the broad ecosystem snapshot/intake and its exact target before the
first bounded task. This preparation note is not that registration, a successful
model run, an oracle approval or a hardware-qualified target.

Source inspection and upstream retrieval are recorded in
[EXECUTION-REVIEW.md](EXECUTION-REVIEW.md) and
[ECOSYSTEM-REVIEW.md](ECOSYSTEM-REVIEW.md). The selected upstream implementation
already compiles its joint/image denoising forward with `mx.compile`; graph
coverage therefore starts by inspecting that real execution and its reset
costs, rather than treating compilation as absent.

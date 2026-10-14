# Ecosystem review for Qwen-Image-2.1 feasibility

Research date: 2026-10-10 UTC. This preparation review precedes the final workload
envelope. It does not register a campaign intake or admit a source experiment.
Coverage is partial. Sources cover runtime, compiler, scheduling/cache, kernels,
quantization/conversion, reference pipeline and evaluation. Multi-device
communication is outside the single-M4 target.

| Candidate and pinned revision | Finding | Preparation disposition |
|---|---|---|
| [mflux](https://github.com/mflux-community/mflux/tree/f0bf9cf0506a2ae15115af1c72e3dc0093e41597), MIT | Native MLX Qwen-Image-2.1 path; low-RAM component lifetime, tiled VAE, text-prefix reuse, local fusion and whole-step compilation are already present. | Use unchanged for feasibility. Independent correctness and performance still required. |
| [MLX 0.32.3](https://github.com/ml-explore/mlx/tree/64ea011cb65f14d9ce2737e60db9a4ae91ed7441), MIT | Selected compiler/Metal runtime. Native attention and quantized matrix multiplication are relevant library alternatives before custom kernels. | Keep the installed version pinned; profile actual dispatches before a kernel experiment. |
| [Diffusers reference](https://github.com/huggingface/diffusers/blob/85c9fa4caee33d1c5b473395784471d2d7957c1b/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py), Apache-2.0 | Provides an independently readable Qwen-Image-2.1 scheduling and pipeline reference. | Consult semantics. No claim that its full precision checkpoint fits this host or matches the selected quantization numerically. |
| [Official Qwen repository](https://github.com/QwenLM/Qwen-Image-2.1/tree/1993c3a4821f977df0b6dd2661ff5b40239aa55a) | Primary architecture/model source. | Preserve upstream model license and supported modes; this preparation uses only the selected text-to-image export. |
| [JoyFusionAI export](https://huggingface.co/JoyFusionAI/Qwen-Image-2.1-MLX-4bit/tree/c78c0880dfa969d42a406e6abfadc2375bfa118d), model license retained locally | Requested checkpoint, mixed component precision. Its BF16 text encoder remains the key feasibility uncertainty. | Download and hash-check this exact export. Other 4-bit exports are not silent substitutes. |
| [Orbiter context-reuse implementation](https://github.com/Orbiter/mflux-server/blob/7e26074e4da5be36eb34d1c27ab50a9afa6cdabb/docs/qwen21-metal-performance.md), Apache-2.0 | Describes explicit cache ownership, layout sensitivity and reference/image checks. Its measurements use a different device, precision and older runtime; reported denoising excludes other phases. | Retain mechanisms as reference. Current mflux already has context reuse, so copying the adapter is not a new candidate without a demonstrated difference. |
| [The-Focus-AI runner](https://github.com/The-Focus-AI/qwen-image-2.1-mlx/tree/c9b83063bcfe79ecd6200e7b2ab89d15306b8703), license unresolved | Compares older mflux and GGUF paths on M4 Max/64 GiB, with different weights and settings. Notes process lifetime and memory problems. | Use only as an external lead. Its speed/memory numbers are not evidence for M4/16 GiB; do not copy unlicensed code or change this checkpoint. |

The broad search also found fully quantized text-encoder exports, approximate
step reuse, fewer-step runners and a custom context-cache checkpoint. These
change precision/settings or duplicate already selected work. They are deferred
until their exact source, quality and workload implications are reviewed; none
is enabled in the baseline.

The official Qwen evaluation literature includes composition, text rendering,
real-world fidelity and creative tasks. Those categories can inform a small
fixed real-prompt suite. A local handful of images cannot be advertised as a
score on an official benchmark, and an image embedding score alone cannot
replace full-image review of object count, positions and legible text.

Queries used: `Qwen Image 2.1 MLX Metal MFlux compile quantized attention low ram
github`; `Qwen Image 2.1 inference benchmark diffusion official text image
evaluation`. Primary source copies and dependency pins are retained beside this
review. A web fetch transiently failed; pinned GitHub raw-source requests
succeeded. The runner repository license endpoint returned 404 and remains
unknown.

After the actual supported workload is selected, serialize the canonical
snapshot and intake using `orchestrate.ecosystem_snapshot` and
`orchestrate.optimization_intake`. Preserve these preparation decisions and do
not turn upstream speed claims into local measured gains.

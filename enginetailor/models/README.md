# Model and target source map

Start with the workload you want to run or change. `enginetailor.models`
(implemented in `enginetailor/models/`) currently
contains model-family implementations, backend adapters and operator gates.
They are **not interchangeable levels of support**, and most are not yet
isolated target packages. The [architecture](../../docs/ARCHITECTURE.md) defines the
intended organization; the [migration plan](../../docs/TARGET-ENGINE-MIGRATION.md)
records the delivered organization and target qualification obligations.

The paths below exist in the release-preparation tree. A gate entry identifies
the checker, not proof that it passes in your environment. Use the pinned task,
weights, dependencies and benchmark protocol for a reproduction.

## Native and upstream-backed workload implementations

| Scope | Read execution | Preparation / state | Gate and measurement |
|---|---|---|---|
| MiniCPM-OCR-Jev, Apple M1 Pro BF16 B1 original path | [guide](jev/README.md), [MLX adapter](jev/engine.py), [CLI](jev/run.py) | Upstream MLX-VLM 0.7.11 classifier, original crop plus supplied OCR rendering, at most 3072 tokens | [independent FP32 CPU reference](jev/reference.py), [offline numerical diagnostic](jev/gate.py), `run bench`; not registered optimization acceptance or hardware-qualified delivery |
| Qwen3 native LLM | [oracle/legacy API](qwen3/model.py), [standalone BF16 target](qwen3/b300_bf16_b1/README.md), [run](qwen3/run.py) | [loader](qwen3/loader.py), [graphs](qwen3/graph_decode.py), [plan](qwen3/plan.py) | [gate](qwen3/gate.py), [PP/TG bench](qwen3/bench_pp_tg.py) |
| MiniCPM5-2B, Apple M4 BF16 B1 | [engine and generation](minicpm/engine.py), [selected forward](minicpm/candidate.py), [official DSpark schedule](minicpm/dspark.py), [public modes](../../targets/minicpm5-2b-m4-bf16-agent-v1/DSPARK-USAGE.md) | `Engine` owns weights/compiler/kernel closures; request sessions own native target/draft KV, pending hidden taps and accepted-prefix publication; default `dspark-off`, qualified manual `dspark-on`; fresh-request agent-v1, context≤4096/output≤256 | [contract](minicpm/contract.py), [final OFF/ON gate](minicpm/gate_dspark_final.py), [joint benchmark](minicpm/bench_dspark.py); [exact qualified public target and evidence](../../campaigns/minicpm5-m4-dspark-24h/FINAL-DELIVERY-REPORT.md) |
| Llama native LLM | [oracle/legacy API](llama/model.py), [standalone B300 target](llama/b300_bf16_b1/README.md) | [plan](llama/plan.py); shared checkpoint I/O and B=1 graph mechanism | [gate](llama/gate.py), [HF cross-check](llama/gate_hf.py), [bench](llama/bench.py) |
| Qwen3.5 dense, language-only | [execution map](qwen35/README.md), [model](qwen35/model.py), [run](qwen35/run.py) | [cache](qwen35/cache.py), [prefill](qwen35/prefill.py), [decode](qwen35/decode.py), [graphs](qwen35/graph_decode.py) | [gate](qwen35/gate.py) |
| d3-lite decision model, Apple M1 Pro MLX | [guide](d3lite/README.md), [engine and options](d3lite/engine.py), [kernels](d3lite/kernels.py) | one forward per question; shared weights, F16 copies and compiled graph per `Arm` | [gate](d3lite/gate.py), [collect](d3lite/collect.py), [paired bench](d3lite/bench.py) |
| Qwen3.5 native MoE | [execution map](qwen35/README.md), [model](qwen35/model_moe.py) | [state/weights](qwen35/state_moe.py), [loader](qwen35/loader_moe.py), [graphs](qwen35/graph_decode_moe.py) | [gate](qwen35/gate_moe.py), [bench](qwen35/bench_moe.py) |
| Pi05 action generation | [path guide](pi05/README.md), [oracle/entry](pi05/model.py), [candidate runtime](pi05/runtime.py), [backbone](pi05/gemma.py) | [loader](pi05/loader.py), [compile](pi05/compile.py), [graph](pi05/graph.py) | [gate](pi05/gate.py), [bench](pi05/bench.py) |
| WallOSS action generation, external model | [guide](walloss/README.md), [oracle](walloss/model.py), [dispatch](walloss/runtime.py), [flow](walloss/flow.py), [native swaps](walloss/swiglu.py) | [loader](walloss/loader.py) | [gate](walloss/gate.py), [bench](walloss/bench.py) |
| Oasis rollout, upstream DiT/VAE | [guide](oasis/README.md), [rollout / oracle](oasis/model.py), [denoiser runtime](oasis/runtime.py), [context](oasis/context.py) | [loader](oasis/loader.py), [glue](oasis/glue.py) | [gate](oasis/gate.py), [reference gate](oasis/gate_ref.py), [bench](oasis/bench.py) |
| Flux VAE decode only | [oracle](flux/model_vae.py), [candidate runtime](flux/runtime.py), [guide](flux/README.md) | [loader](flux/loader_vae.py) | [gate](flux/gate_vae.py), [bench](flux/bench_vae.py) |

These implementations target different outputs. Teacher-forced token agreement
is an LLM contract; action chunks, images and rollout trajectories use their
own gates. Copying the Qwen gate or token-loop API into every lane is incorrect.

## External runtime and operator integrations

| Integration | Current scope | Entry and contract |
|---|---|---|
| MLX | Target-pinned MLX-LM adapter and candidate portfolio, including Qwen3-0.6B on M1 Pro | [guide](mlx/README.md), [runner](mlx/runner.py), [gate](mlx/gate.py), [product bench](mlx/bench_product.py), [environment](../../docs/MLX-METAL.md) |
| llama.cpp / Metal | External GGUF inference and measurement; not a native model implementation | [guide](llamacpp/README.md), [contract](llamacpp/metal_contract.py), [gate](llamacpp/gate_metal.py), [bench](llamacpp/bench_metal.py) |
| Qwen3.5 SGLang TP2 | External provider lane, distinct from native MoE | [guide](qwen35/SGLANG-TP2.md), [contract](qwen35/sglang_tp2_contract.py), [gate](qwen35/gate_sglang_tp2.py), [provider package](../../targets/qwen35-122b-a10b-fp8-b200-tp2/provider_plugin/README.md) |
| OMDepth | External stereo model; EPE/D1 gate | [guide](omdepth/README.md), [gate](omdepth/gate.py), [intake (archived)](../../docs/ARCHIVE.md) |
| Kimi K3 SiTU | Operator correctness and ABI gate only; no full-model quality or throughput claim | [guide](kimi/README.md), [operator gate](kimi/gate_k3_situ.py), [intake (archived)](../../docs/ARCHIVE.md) |

GLM-5.2 is not shipped in this release. Its separate
[glm52-min branch (archived)](../../docs/ARCHIVE.md)
is a design reference, not another supported EngineTailor command.

## Experimental image snapshot

[Qwen Image 2.1 fc25 on Apple M4](../../targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md)
is a runnable snapshot with 512×512 and 1024×576 reproduction commands.
It preserves an explicit candidate selection and paired image observations.
It is not a qualified model-family runtime or a default engine registration.

## Reading and changing a target

1. Find the current source entry above and its exact task or scoreboard in the
   [documentation map](../../docs/README.md). Pin model, hardware, precision and
   workload before interpreting a result.
2. Read the loader and state ownership, then the candidate forward and
   generation/rollout loop. Inspect the independent oracle and gate separately.
3. Follow explicit dependencies. Llama's old loader import is a compatibility
   facade over shared I/O; its standalone runtime does not import Qwen. MLX,
   WallOSS and provider lanes require external implementations.
4. Run the structural smoke and the task's own gate/benchmark under its pinned
   environment. Only independent target qualification admits a runtime change.
5. Make candidate changes through the [task lifecycle](../../docs/TARGET-LIFECYCLE.md).
   Retain a selected implementation, required rollback or measured conditional
   alternative; archive routine rejected code and its evidence.

See the [final delivery record](../../docs/REFACTOR-COMPLETION.md),
[dense/VAE code-refactoring record](../../docs/MODEL-RUNTIME-REFACTOR.md)
and [action/rollout follow-up](../../docs/ACTION-ROLLOUT-REFACTOR.md) for
implemented boundaries and unrun GPU qualification.

This index is a navigation document, not a new runtime registry. Existing gate,
plan, guard and export contracts remain authoritative.

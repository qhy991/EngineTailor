# Ecosystem review for qwen4-35b-a3b-fp8-m5ultra-decode-v1 (2026-12-04)

Discovery is seeded from `tasks/qwen4-m5ultra-scoping.md` and `tasks/qwen4-m5ultra-substrate.md`.
Every candidate revision, license and canonical repository below was re-read from the network on
2026-12-04: the GitHub REST API for git repositories, the Hugging Face API for model repositories.
The lane drives oMLX over HTTP, so the optimization surface is oMLX's own settings and the Metal
path, not a vendored engine.

| candidate | role | fit | decision | why |
|---|---|---|---|---|
| `omlx` | runtime | compatible | admitted_for_trial | The measured runtime and the optimization surface. Its Qwen4 serving path, its settings and its five custom Metal kernels are what this lane tunes. Tagged Apache-2.0 upstream, so it is pinnable. |
| `mlx` | runtime | compatible | admitted_for_trial | The array runtime the decode path executes on. Its Metal kernels and `mx.compile` / `mx.fast` ops are the operator surface. |
| `mlx-lm` | runtime_extension | plausible | deferred | Upstream main carries a `qwen4_exp` implementation, but the lane runs oMLX's patched `mlx-vlm` path, not `mlx-lm`. A second, unpinned implementation of the same architecture would confuse a comparison. |
| `llama-cpp` | runtime | plausible | deferred | A different kernel stack (ggml Metal). It is a comparison arm for the reported M5 `draft-mtp` gain, not an operator source. |
| `vllm` | runtime | incompatible | rejected | The core package has no Metal or MPS GPU backend at this revision; it cannot execute this checkpoint on the M5 Ultra. |
| `qwen4-oq8e-mtp` | quantization | plausible | deferred | A community MLX build at a different precision (oQ8e). Weight precision is not this task's decode lever. |
| `qwen4-oq4e-mtp` | quantization | plausible | deferred | The oQ4e build of the same family, same reason. |

## oMLX has a verified pinnable upstream

The scoping note allowed that oMLX might be a local application with no pinnable upstream. It is not.
The installed bundle identifies itself as the public project:

- `/Applications/oMLX.app/Contents/MacOS/oMLX` embeds `https://github.com/jundot/omlx`,
  `https://github.com/jundot/omlx/issues/new`, and the releases API
  `https://api.github.com/repos/jundot/omlx/releases`.
- `Info.plist` reports `CFBundleIdentifier` `app.omlx`, `CFBundleShortVersionString` `0.8.2`,
  `CFBundleVersion` `3849`; `_version.py` reports `0.8.2` and `_build_info.py` reports build
  `261121130448-macos26-27`.
- GitHub reports `jundot/omlx` as Apache-2.0; tag `v0.8.2` resolves to commit
  `5eeec7757f83bfc99eeb87abe49686d00a0bba1f`.

So oMLX is recorded as a candidate pinned to that revision. The bundle's embedded wheels were
built from a checkout, so the DMG was not verified byte-for-byte against the tag; the pin is the
0.8.2 release line, not a content hash of the app. This differs from the scoping note's default,
which the evidence overrides.

## Findings behind the decisions

- oMLX runs this checkpoint as it is. Its header-based residency estimator returns `supported=True`:
  checkpoint 60.17 GB, PLE 20.48 GB, resident 63.17 GB under a 96 GiB ceiling, no forced PLE SSD
  offload. The checkpoint declares `model_type: qwen4_moe` (`config.json` at revision `7e689cc8`,
  architectures `Qwen4MoeForConditionalGeneration`, hidden 2048, `full_attention_interval` 4,
  `indexer_budget` 2048, a 3:1 linear/full layer pattern, `moe_intermediate_size` 512,
  `max_position_embeddings` 1048576). oMLX 0.8.2 keys its Qwen4 path on `qwen4_exp` and carries no
  `qwen4_moe` alias, so serving needs a `config.json` copy with `model_type` flipped. No weight byte
  differs.
- The five shipped Metal kernels are present as
  `omlx/custom_kernels/{attention,lowbit,oqh,quant_matmul,sparse_index}/*.metallib`. The bundled engine
  versions are MLX 0.32.4, mlx-lm `0.32.3.dev8+g0d4d3d04f` (commit `0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d`),
  and mlx-vlm 0.7.11 (commit `138d7617d39653b39a5cbc379b1b5907a4481d67`).
- The bundled mlx-lm commit `0d4d3d04` predates `qwen4_exp`; that model directory exists at newer
  upstream revisions (verified present at main `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca`, which the
  candidate pins). oMLX's Qwen4 code path is its patched mlx-vlm `qwen4_exp`, a separate
  implementation from mlx-lm's.
- llama.cpp carries `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py` and
  `models/templates/Qwen4-35B-A3B.jinja` at revision `7a7142b2`, plus `draft-mtp` speculative
  decoding. The reported 22% faster generation on an Apple M5 with GGUF Q4_K_M plus
  `--spec-type draft-mtp` was measured here and is cited, not re-derived.
- vLLM has no Metal or MPS backend at revision `1a3421c7`; the device paths under `vllm/platforms/`
  are cpu, cuda, rocm, tpu, xpu and zen_cpu, none of them Metal.

## Excluded from the snapshot

- The base checkpoint `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0, revision `7e689cc8`) is the target tuple
  itself, not a candidate.
- Any out-of-tree Metal port of vLLM is unverified and is not pinned here.

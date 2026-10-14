# Qwen3-0.6B / M4 framework comparison — 2026-10-07

[简体中文](REPORT.zh-CN.md) · [All model tables](../../docs/FRAMEWORK-COMPARISON.md)

Four complete configurations: 320 measured requests plus 320 warmups. No discarded draws. This is a read-only benchmark of delivered source, not a new optimization campaign or source qualification.

| Framework | TTFT ms | TPOT ms/token | Completion ms | Confirmed cases | Uncertain |
|---|---:|---:|---:|---:|---:|
| enginetailor | 49.33 | 15.91 | 220.41 | 16/16 | 0 |
| mlx-bf16 | 50.72 | 14.35 | 221.23 | 15/16 | 1 |
| sglang-bf16 | 45.85 | 15.29 | 208.40 | 14/16 | 2 |
| llama-f16 | 31.29 | 14.53 | 187.06 | 15/16 | 1 |

## Measurement scope

- Apple M4 Mac mini, 16 GiB. Exact hardware/OS: [plan.json](plan.json).
- EngineTailor qualified target `6d60bf84c949a0f1310f58007f25d206266f41cd`, extracted by `git archive` into a temporary directory. Imports were checked to resolve there. No main/campaign/runtime source was edited.
- Official `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, BF16. llama.cpp uses a local F16 conversion of these weights; it is not a precision-identical baseline. GGUF/binary/converter hashes and the conversion log are retained in the [supplement](../qwen3-m4-llama-20261007/plan.json).
- Existing sixteen bilingual questions, original answers and explicit no-thinking token envelope; exact inputs were checked against the frozen originals. Greedy sampling, natural EOS, maximum 160 outputs, context 2048, batch/concurrency 1. No prefix reuse. Every round starts a new server, warms the entire suite, measures the entire suite, then stops its owned process group.
- Five rounds per backend; the first three rotate/reverse backend order. llama.cpp ran afterwards, not interleaved with them. All runs share the Mac Metal lock.
- End-to-end loopback HTTP client clock, including response delivery and terminal notification. Model loading, compilation paid during warmup, tokenization, JSON request serialization and lock wait are excluded. EngineTailor and MLX use the same thin HTTP adapter; SGLang and llama.cpp use their native servers. The runner's existing synchronized execution and upstream asynchronous generation remain their actual product behaviors.
- Native token IDs determine output count; HTTP chunks do not. Terminal EOS is excluded from visible tokens, but its execution/notification is included in completion. TTFT is arrival of the first visible token; TPOT is `(last_visible_arrival - first_visible_arrival)/(visible_tokens-1)`.
- For every metric: per-question median of five, geometric mean within each category, then equal-weight geometric mean of four categories. No confidence interval or superiority test was preregistered. Output lengths can differ. This is not the P512/O128 synchronized decode gate, nor a throughput/p99 benchmark.

## Versions and source

EngineTailor and stock MLX: MLX 0.31.2, MLX-LM 0.31.3, Transformers 5.4.0. SGLang source `734cf3cf3b9201a5beb104649acd29f05edcd1e5` (distribution reports `0.0.0.dev0`), MLX 0.32.3, MLX-LM 0.32.0, Transformers 5.17.0, Torch 2.13.0. All 4,139 installed SGLang Python files matched its pinned source archive in a post-run audit. llama.cpp b11400 / `0bb496d`, Metal and Flash Attention enabled. Exact server commands are in each job's metadata.

[Package census: EngineTailor/MLX](packages-enginetailor-mlx.json), [SGLang](packages-sglang.json), [source/converter audit](environment-audit.json). Package/source audits were collected after measurement; they do not imply monitoring every loaded byte throughout execution.

## Full-answer review and limits

The reviewer read all sixteen original answers and all unique complete backend answers. Each backend/case produced the same text across all ten warmup/measured occurrences, giving 640 hash-bound records. EngineTailor is identical to every original. For peers, the added word “original” in the English Voldemort answer preserves the same inherited wrong name and is equivalent. The Chinese station answer adds a destination claim and is uncertain. SGLang additionally removes the platform component from the English station answer and is uncertain. Uncertainty is not a pass or an optimization acceptance.

Original answers include wrong house, station and character claims; “16/16 unchanged” is not factual accuracy. [Full pairs](pairs.md), [per-case review with all occurrence hashes](quality-review.json), [raw-sample manifest](sample-manifest.json).

Some short-answer measurements are noisy: the largest per-case completion max/min over five draws is 2.096 for EngineTailor, 4.264 for MLX, 1.131 for SGLang and 1.291 for llama.cpp. Every draw remains in [summary.json](summary.json), with median, range, MAD and raw timings. A shared lock excludes cooperating Metal jobs, not all OS activity; no continuous thermal/power/background-load trace was collected. Do not claim statistical significance or explain the entire cross-version/F16 gap as engine source quality. No model service remains intentionally resident.

## Reproduction and CPU audit

Run `python3 reports/qwen3-m4-framework-20261007/summarize.py` to recompute and validate all 640 samples; it also checks the locally retained GGUF and binary hashes. It writes derived summary/review files only and does not run a model.

For a new measurement, use fresh sibling directories under `reports/`; copy only `run.py` and `program/` for the first run, and `run.py` for the llama supplement. Adjust the explicit local interpreter/snapshot/binary paths and the supplement's `PREV`. Never reuse or overwrite these raw results. Dependencies come from the package inventories, and model bytes must match the pinned manifests. The target commit must be available locally.

Run each measurement under `orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- <python> <new-report>/run.py`. The first run requires existing EngineTailor/MLX and SGLang environments; no downloads are performed. It launches only loopback services and closes them on completion. For the supplement, use the pinned llama.cpp converter with `--outtype f16 --outfile <new-file.gguf>` against the same snapshot, save its log, and set `MODEL` to that file. The exact command used is recorded in the companion report.

The benchmark owns only external measurement adapters. The qualified engine, reference oracle, numerical gates and frozen original answers remain unchanged.

# llama.cpp supplementary Qwen3-0.6B measurement

Results and full-answer review: [English](../qwen3-m4-framework-20261007/REPORT.md), [Chinese](../qwen3-m4-framework-20261007/REPORT.zh-CN.md).

Five complete rounds, each with 16 warmup and 16 measured requests, using the identical frozen input IDs and client measurement helper from the first three backends. This supplement ran after them, not in an interleaved four-way comparison. F16 is converted from their official BF16 checkpoint.

The existing pinned converter was invoked without network access:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /Users/haiyan-mini/LocalModels/MiniCPM5-2B-official/.convert-venv/bin/python \
  /Users/haiyan-mini/LocalModels/MiniCPM5-2B-official/vendor/ggml-org-llama.cpp-0bb496d/convert_hf_to_gguf.py \
  /Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --outfile /private/tmp/enginetailor-qwen3-06b-framework-20261007-f16.gguf --outtype f16
```

Weights are not committed. [Plan](plan.json) binds the GGUF, server binary, inputs, first-run plan, program and conversion log. Every job retains native SSE events, output tokens, timing, metadata and server logs. Use a fresh directory/file for reproduction; do not overwrite these raw results.

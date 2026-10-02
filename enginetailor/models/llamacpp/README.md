# llama.cpp / Metal adapter

This package verifies and measures an **external llama.cpp engine** for
Qwen3.5-2B Q4_K_M on Apple Silicon. Model loading, KV state, generation and Metal
kernels live in that checkout; this package owns subprocess inputs and evidence.
It does not implement a Python token loop.

| Responsibility | Source |
| --- | --- |
| Checkout, GGUF and executable admission; isolated profile environment | [metal_contract.py](metal_contract.py) |
| Same-quant teacher-forced comparison and fixed completion | [gate_metal.py](gate_metal.py) |
| Paired decode board and prompt guardrail | [bench_metal.py](bench_metal.py) |
| Runtime/fixture preflight | [smoke_metal.py](smoke_metal.py) |
| Fixed teacher-forced text | [testdata/qwen35_m2_teacher_forced.txt](testdata/qwen35_m2_teacher_forced.txt) |

Set `ENGINETAILOR_LLAMA_DIR` to an absolute external checkout and `ENGINETAILOR_MODEL_DIR` to the
absolute **GGUF file**, not its containing directory. `ENGINETAILOR_LLAMA_BUILD_DIR`
optionally overrides `build-m2-opt` under the checkout. Admission requires Darwin
arm64, clean candidate commit `dafeb464e` descending from `030ebb558`, the exact
GGUF name/size/SHA-256 in `metal_contract.py`, and four built binaries:
`llama-perplexity`, `llama-completion`, `llama-bench`, `test-backend-ops`.
The completion and perplexity executables also report their build identity.
No source checkout, build or model download is performed by this adapter.

`ENGINETAILOR_LLAMACPP_PROFILE` selects `fallback`, `q4`, `swiglu` or `combined` (default).
The contract strips inherited GGML/LLAMA/DYLD switches and applies the selected
profile to each child process. The fallback is the same quantized model with
the two candidate paths disabled.

After provisioning that pinned runtime, the entrypoints are:

```bash
python -m enginetailor.models.llamacpp.smoke_metal
python -m enginetailor.models.llamacpp.gate_metal
python -m enginetailor.models.llamacpp.gate_metal --negative-control
python -m enginetailor.models.llamacpp.bench_metal
```

The gate emits JSON provenance and a terminal PASS/FAIL: at least 98% same-top
agreement, exact fixed completion containing Paris, and native operator checks.
Its negative control also executes the Metal runtime. Benchmark output is JSON
with paired ratios and a separate BENCH PASS/STOP marker; `--quick` is a reduced
board, and `ENGINETAILOR_LLAMACPP_EVIDENCE` writes the report to a file. A zero benchmark
exit status alone does not mean the WIN bar passed. These checks do not qualify
other GGUFs, BF16 quality, other devices, or a general serving API.

# SGLang DeepGEMM transformers compatibility interpreter

`scripts/python_sglang_deepgemm_compat` is an explicit, default-off provider
interpreter for the frozen Llama B200 c16 serving environment.

It keeps the conda `sglang` environment authoritative for Python, torch
2.11, CUDA 13, FlashInfer 0.6.12, DeepGEMM 0.1.4, SGLang and compiled
extensions. The installed SGLang configuration modules require a newer
Transformers API than that environment currently exposes, so the wrapper
selectively overlays only the already-installed provider copies of:

- Transformers 5.12.1
- huggingface-hub 1.27.0
- tokenizers 0.22.2

The overlay is a temporary directory of symlinks. It never installs, copies,
or edits a package and does not affect ordinary `python` commands. Campaigns
must opt in by pinning the wrapper's absolute path as `ENGINETAILOR_PYTHON`; the pinned
verifier then uses exactly the same interpreter closure as the worker.

Qualification requires all of the following before a serving task:

```bash
scripts/python_sglang_deepgemm_compat - <<'PY'
from enginetailor.backends.fp8_gemm import (
    deepgemm_fp8_prerequisites_available,
    _llama_decode_fp8_backend,
)
assert deepgemm_fp8_prerequisites_available()
assert _llama_decode_fp8_backend() == "deepgemm"
PY
scripts/python_sglang_deepgemm_compat -m enginetailor.smoke
```

The c16 controller must still attest `decode_fp8_backend=deepgemm`; this
wrapper is not permission to relax that check.

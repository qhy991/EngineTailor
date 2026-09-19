"""Explicit runtime dependency descriptors.

Static imports are not sufficient for omoe: model modules dynamically import
selected backends and several backends load CUDA source files at runtime.  The
profile is therefore an explicit, reviewable lower bound.  It is packaging
metadata, not a rule for choosing which target the manager should optimize.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from orchestrate.gate_registry import GATES


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    arch: str
    source_files: tuple[str, ...]
    required_distributions: tuple[str, ...]
    observed_distributions: tuple[str, ...]
    source_swiglu_distributions: tuple[str, ...]
    capabilities: tuple[str, ...]
    gate_modules: tuple[str, ...]
    model_types: tuple[str, ...]
    execution_mode: str = "local-engine"


_COMMON = (
    "omoe/__init__.py",
    "omoe/checkpoint.py",
    "omoe/sequence.py",
    "omoe/backends/decode_graph.py",
    "omoe/engine_plan.py",
    "omoe/serve_openai.py",
    "omoe/models/qwen3/loader.py",
    "omoe/kv_cache.py",
    "omoe/models/qwen3/graph_decode.py",
    # rmsnorm/rope currently use the Op container at import time.  Keeping the
    # harness is conservative until runtime primitives are physically split.
    "omoe/harness.py",
    "omoe/ops/__init__.py",
    "omoe/ops/rmsnorm.py",
    "omoe/ops/rope.py",
    "omoe/backends/__init__.py",
)

_PROVIDER_COMMON = (
    "omoe/__init__.py",
    "omoe/engine_plan.py",
)

_RUNTIME_ABI_SOURCES = (
    "omoe/versioned_snapshot_http.py",
    "omoe/runtime/__init__.py",
    "omoe/plugin_sdk.py",
    "omoe/runtime/abi.py",
    "omoe/runtime/contracts.py",
    "omoe/runtime/flashinfer_paged.py",
    "omoe/runtime/generation.py",
    "omoe/runtime/host.py",
    "omoe/runtime/model_registry.py",
    "omoe/runtime/observability.py",
    "omoe/runtime/paged_attention.py",
    "omoe/runtime/paged_kv.py",
    "omoe/runtime/paged_scheduler.py",
    "omoe/runtime/providers.py",
    "omoe/runtime/requests.py",
    "omoe/runtime/scheduler.py",
    "omoe/runtime/admission.py",
    "omoe/runtime/service_control.py",
    "omoe/runtime/structured_output.py",
    "omoe/runtime/torch_paged_kv.py",
    "omoe/artifacts/__init__.py",
    "omoe/artifacts/capsule.py",
    "omoe/artifacts/catalog.py",
    "omoe/artifacts/catalog_http.py",
    "omoe/artifacts/compiler_specialization.py",
    "omoe/artifacts/plugin_package.py",
    "omoe/artifacts/plan_envelope.py",
    "omoe/artifacts/supply_chain.py",
)

_OPTIONAL_MODEL_REGISTRY_SOURCE = "omoe/runtime/model_registry.py"

_QWEN3 = _COMMON + (
    "omoe/models/qwen3/target_adapter.py",
    "omoe/models/qwen3/legacy_b1.py",
    "omoe/models/qwen3/b300_bf16_b1/__init__.py",
    "omoe/models/qwen3/b300_bf16_b1/weights.py",
    "omoe/models/qwen3/b300_bf16_b1/forward.py",
    "omoe/models/qwen3/b300_bf16_b1/engine.py",
    "omoe/models/qwen3/b300_bf16_b1/generate.py",
    "omoe/models/qwen3/plan.py",
    "omoe/models/qwen3/model.py",
    "omoe/backends/attention.py",
    "omoe/backends/dg_swiglu.py",
    "omoe/backends/fp8_gemm.py",
    "omoe/backends/fused_add_rmsnorm_quant.py",
    "omoe/backends/gemm.py",
    "omoe/backends/mlp.py",
    "omoe/backends/native_kvstore.py",
    "omoe/backends/native_qknorm.py",
    "omoe/backends/native_rmsnorm_a.py",
    "omoe/backends/native_rope_store.py",
    "omoe/backends/native_swiglu.py",
    "omoe/backends/norm.py",
    "omoe/backends/rmsnorm_native_b.py",
    "omoe/backends/rope.py",
    "omoe/backends/sgl_fused_qknorm_rope_store.py",
    "omoe/backends/sgl_jit_ops.py",
    "omoe/backends/sgl_jit_aot.py",
    "omoe/backends/sgl_jit_runtime.py",
    "omoe/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh",
    "omoe/kernels/fused_add_rmsnorm_quant/fused_add_rmsnorm_group_quant.cuh",
    "omoe/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh",
)

_QWEN3_BF16_C16 = _QWEN3

_LLAMA = _COMMON + (
    "omoe/models/llama/target_adapter.py",
    "omoe/models/llama/b300_bf16_b1/__init__.py",
    "omoe/models/llama/b300_bf16_b1/weights.py",
    "omoe/models/llama/b300_bf16_b1/forward.py",
    "omoe/models/llama/b300_bf16_b1/engine.py",
    "omoe/models/llama/b300_bf16_b1/generate.py",
    "omoe/models/llama/plan.py",
    "omoe/models/llama/model.py",
    "omoe/backends/dg_swiglu.py",
    "omoe/backends/rope.py",
    "omoe/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh",
)

_V1_OPTIONAL_PLAN_SOURCES = frozenset(
    {
        "omoe/engine_plan.py",
        "omoe/models/qwen3/plan.py",
        "omoe/models/llama/plan.py",
    }
)

_CORE_DISTRIBUTIONS = (
    "torch",
    "safetensors",
    "tokenizers",
    "fastapi",
    "uvicorn",
)

_QWEN3_OBSERVED_DISTRIBUTIONS = (
    "flashinfer-python",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "nvidia-cutlass-dsl-libs-cu13",
    "sglang-kernel",
    "sglang",
    "sgl-deep-gemm",
    "flash-attn-4",
    "triton",
)

_QWEN3_MINIMAL_OBSERVED_DISTRIBUTIONS = tuple(
    name for name in _QWEN3_OBSERVED_DISTRIBUTIONS if name != "sglang"
)

_SGL_JIT_RUNTIME_DISTRIBUTIONS = (
    "apache-tvm-ffi",
    "ninja",
)

_LLAMA_OBSERVED_DISTRIBUTIONS = (
    "flashinfer-python",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "nvidia-cutlass-dsl-libs-cu13",
    "flash-attn-4",
)

_SOURCE_SWIGLU_DISTRIBUTIONS = (
    "sgl-deep-gemm",
    "apache-tvm-ffi",
    "ninja",
    "packaging",
    "cuda-python",
    "cuda-toolkit",
)

_OPENAI_CAPABILITIES = (
    "GET /health",
    "GET /v1/models",
    "POST /v1/completions",
    "POST /v1/chat/completions",
    "SSE streaming",
    "greedy decoding only",
)

PROFILES: dict[str, RuntimeProfile] = {
    "qwen3": RuntimeProfile(
        name="qwen3",
        arch="qwen3",
        source_files=_QWEN3,
        required_distributions=_CORE_DISTRIBUTIONS,
        observed_distributions=_QWEN3_OBSERVED_DISTRIBUTIONS,
        source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
        capabilities=_OPENAI_CAPABILITIES,
        gate_modules=("omoe.models.qwen3.gate",),
        model_types=("qwen3",),
    ),
    # The fixed Qwen3-4B BF16 OpenAI serving lane (B200, c16) uses only four
    # SGL JIT operations.  Their exact CUDA/header assets are materialized by
    # release qualification, so the 122-dependency SGLang serving framework is
    # deliberately outside this runtime closure.
    "qwen3-bf16-c16": RuntimeProfile(
        name="qwen3-bf16-c16",
        arch="qwen3",
        source_files=_QWEN3_BF16_C16,
        required_distributions=(_CORE_DISTRIBUTIONS + _SGL_JIT_RUNTIME_DISTRIBUTIONS),
        observed_distributions=_QWEN3_MINIMAL_OBSERVED_DISTRIBUTIONS,
        source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
        capabilities=_OPENAI_CAPABILITIES,
        gate_modules=("omoe.models.qwen3.gate",),
        model_types=("qwen3",),
    ),
    "llama": RuntimeProfile(
        name="llama",
        arch="llama",
        source_files=_LLAMA,
        required_distributions=_CORE_DISTRIBUTIONS,
        observed_distributions=_LLAMA_OBSERVED_DISTRIBUTIONS,
        source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
        capabilities=_OPENAI_CAPABILITIES,
        gate_modules=("omoe.models.llama.gate",),
        model_types=("llama",),
    ),
    "engine-provider": RuntimeProfile(
        name="engine-provider",
        arch="external-provider",
        # The target implementation lives in its bound provider wheel.  The
        # bundle retains only the protocol facade and shared Runtime ABI/control
        # plane; it must not silently grow a second local Qwen implementation.
        source_files=_PROVIDER_COMMON,
        required_distributions=_CORE_DISTRIBUTIONS,
        # Target dependencies belong to the signed plugin wheelhouse, not to
        # this shared Host profile. Qualification still records the complete
        # environment, while this closure remains model/provider agnostic.
        observed_distributions=(),
        source_swiglu_distributions=(),
        capabilities=_OPENAI_CAPABILITIES
        + (
            "external EngineProvider",
            "provider-declared parallel topology",
            "Host-leased accelerators only",
        ),
        # External-provider qualification may use any owner-reviewed gate. The
        # strict task contract freezes the selected module/argv and the profile
        # descriptor freezes its markers; filename discovery is never used.
        gate_modules=tuple(sorted(GATES)),
        model_types=("*",),
        execution_mode="engine-provider",
    ),
}


def profile(name: str) -> RuntimeProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown runtime profile {name!r}; choose {choices}") from exc


def profile_for_source(
    name: str,
    *,
    schema_version: int,
    source_exists: Callable[[str], bool],
) -> RuntimeProfile:
    """Resolve the source closure without rewriting an issued V1 schema.

    Plan modules became mandatory with export schema V2. Historical V1 source
    commits predate those files, so their frozen descriptor must omit only
    those known additions. The checkpoint/decode extraction and target adapter
    are separately detected source-layout additions (all schema versions).
    Once a target adapter is present, every file in its closure is mandatory.
    Issued descriptors remain frozen. Other missing files remain hard errors;
    normal generated-bundle import checks still reject a broken source tree.
    """
    selected = profile(name)
    pre_extraction = set()
    if not source_exists("omoe/sequence.py"):
        pre_extraction.add("omoe/sequence.py")
    if not source_exists("omoe/checkpoint.py"):
        pre_extraction.add("omoe/checkpoint.py")
    if not source_exists("omoe/backends/decode_graph.py"):
        pre_extraction.add("omoe/backends/decode_graph.py")
    if name.startswith("qwen3") and not source_exists("omoe/models/qwen3/target_adapter.py"):
        pre_extraction.update(
            path for path in selected.source_files
            if path in {"omoe/models/qwen3/target_adapter.py", "omoe/models/qwen3/legacy_b1.py"}
            or path.startswith("omoe/models/qwen3/b300_bf16_b1/")
        )
    if name == "llama" and not source_exists("omoe/models/llama/target_adapter.py"):
        pre_extraction.update(
            path for path in selected.source_files
            if path == "omoe/models/llama/target_adapter.py"
            or path.startswith("omoe/models/llama/b300_bf16_b1/")
        )
    if pre_extraction:
        selected = replace(selected, source_files=tuple(
            path for path in selected.source_files if path not in pre_extraction
        ))
    if source_exists(_OPTIONAL_MODEL_REGISTRY_SOURCE):
        selected = replace(
            selected,
            source_files=selected.source_files + (_OPTIONAL_MODEL_REGISTRY_SOURCE,),
        )
    if schema_version == 3:
        return replace(
            selected,
            source_files=selected.source_files
            + tuple(
                source
                for source in _RUNTIME_ABI_SOURCES
                if source != _OPTIONAL_MODEL_REGISTRY_SOURCE
            ),
        )
    if schema_version == 2:
        return selected
    if schema_version != 1:
        raise ValueError(f"unsupported runtime profile schema {schema_version}")
    source_files = tuple(
        path
        for path in selected.source_files
        if path not in _V1_OPTIONAL_PLAN_SOURCES or source_exists(path)
    )
    return replace(selected, source_files=source_files)


def profile_descriptor(selected: RuntimeProfile) -> dict[str, Any]:
    """Freeze the profile semantics so old artifacts outlive registry growth."""
    from orchestrate.gate_registry import capability

    descriptor = {
        "schema_version": (
            2 if selected.execution_mode != "local-engine" else 1
        ),
        "name": selected.name,
        "arch": selected.arch,
        "source_files": list(selected.source_files),
        "required_distributions": list(selected.required_distributions),
        "observed_distributions": list(selected.observed_distributions),
        "source_swiglu_distributions": list(selected.source_swiglu_distributions),
        "capabilities": list(selected.capabilities),
        "gates": [
            {
                "module": module,
                "faithful_marker": capability(module).faithful_marker,
                "control_argv_suffix": list(
                    capability(module).control.argv_suffix
                ),
                "control_marker": capability(module).control.expected_marker,
            }
            for module in selected.gate_modules
        ],
        "model_types": list(selected.model_types),
    }
    if selected.execution_mode != "local-engine":
        descriptor["execution_mode"] = selected.execution_mode
    return descriptor

"""Canonical model-plan codec for the qualified Qwen3.5 SGLang TP2 cell."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from enginetailor.plugin_sdk import RuntimeOptions, PlanError

ARCH = "qwen35_moe"
MODEL_NAME = "Qwen/Qwen3.5-122B-A10B-FP8"
MODEL_REVISION = "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9"
HARDWARE = "2x NVIDIA B200"
WORKLOAD = "TP2 decode B1/B8/B32/B108 and prefill 1K/8K/32767"
PRECISION = "fp8"
SERVED_MODEL_NAME = "qwen35-122b-a10b-fp8"
CAPACITY = 108
MAX_LENGTH = 32768
ACCELERATOR_COUNT = 2
SGLANG_REVISION = "2a51dee179cb3ebde8cf54185017eba65217203a"
REFERENCE_SHA256 = "de1f7fcb24473e75368eb0bb08ccc443a99fc2767d954472291c5fcf3c875652"
GATE_RECEIPT_SHA256 = "68544fe2050d7ae78ff3abf443e8d2cfcaa2277b2b97abc8c58407f117398d98"
PROVIDER_ENVIRONMENT_SHA256 = (
    "1da0e0e7d335f7e0abeac97381e0e8fab1ee491a8ce2b9e4b5376db11e5e90fa"
)

REQUIRED_OPTIONS = RuntimeOptions.from_dict(
    {
        "ENGINETAILOR_BATCHED_ATTN": "flashinfer",
        "ENGINETAILOR_KV_ATTENTION_BACKEND": "flashinfer",
        "ENGINETAILOR_KV_LAYOUT": "paged",
        "ENGINETAILOR_KV_PAGE_SIZE": "16",
        "ENGINETAILOR_KV_PREFIX_CACHE": "1",
        "ENGINETAILOR_SERVE_CBATCH": "1",
    }
)


@dataclass(frozen=True)
class Qwen35SGLangPlan:
    """Only the target-specific choices consumed by the SGLang provider."""

    options: RuntimeOptions
    kind: str = ARCH
    model_revision: str = MODEL_REVISION
    sglang_revision: str = SGLANG_REVISION
    reference_sha256: str = REFERENCE_SHA256
    gate_receipt_sha256: str = GATE_RECEIPT_SHA256
    provider_environment_sha256: str = PROVIDER_ENVIRONMENT_SHA256
    server_context_length: int = 32774
    user_max_length: int = 32768
    kv_cache_dtype: str = "bf16"
    fp8_gemm_backend: str = "deep_gemm"
    moe_runner_backend: str = "flashinfer_trtllm"
    mem_fraction_static: str = "0.80"
    max_running_requests: int = 128
    cuda_graph_max_bs_decode: int = 128

    def __post_init__(self) -> None:
        if self.options != REQUIRED_OPTIONS:
            raise PlanError("Qwen3.5 provider options differ from the qualified cell")
        fixed = {
            "kind": ARCH,
            "model_revision": MODEL_REVISION,
            "sglang_revision": SGLANG_REVISION,
            "reference_sha256": REFERENCE_SHA256,
            "gate_receipt_sha256": GATE_RECEIPT_SHA256,
            "provider_environment_sha256": PROVIDER_ENVIRONMENT_SHA256,
            "server_context_length": 32774,
            "user_max_length": 32768,
            "kv_cache_dtype": "bf16",
            "fp8_gemm_backend": "deep_gemm",
            "moe_runner_backend": "flashinfer_trtllm",
            "mem_fraction_static": "0.80",
            "max_running_requests": 128,
            "cuda_graph_max_bs_decode": 128,
        }
        drift = [name for name, value in fixed.items() if getattr(self, name) != value]
        if drift:
            raise PlanError(
                "Qwen3.5 provider plan differs from qualification at: "
                + ", ".join(drift)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "model_revision": self.model_revision,
            "sglang_revision": self.sglang_revision,
            "reference_sha256": self.reference_sha256,
            "gate_receipt_sha256": self.gate_receipt_sha256,
            "provider_environment_sha256": self.provider_environment_sha256,
            "server_context_length": self.server_context_length,
            "user_max_length": self.user_max_length,
            "kv_cache_dtype": self.kv_cache_dtype,
            "fp8_gemm_backend": self.fp8_gemm_backend,
            "moe_runner_backend": self.moe_runner_backend,
            "mem_fraction_static": self.mem_fraction_static,
            "max_running_requests": self.max_running_requests,
            "cuda_graph_max_bs_decode": self.cuda_graph_max_bs_decode,
            "runtime_options": self.options.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Qwen35SGLangPlan:
        expected = set(cls(options=REQUIRED_OPTIONS).to_dict())
        if not isinstance(value, Mapping) or set(value) != expected:
            raise PlanError("Qwen3.5 provider model plan has an invalid schema")
        fields = dict(value)
        fields["options"] = RuntimeOptions.from_dict(fields.pop("runtime_options"))
        return cls(**fields)


class Qwen35ModelPlanPlugin:
    arch = ARCH

    def compile(self, *, capabilities, options, precision):
        if capabilities.device_kind != "cuda":
            raise PlanError("Qwen3.5 TP2 provider requires CUDA")
        if precision != "fp8":
            raise PlanError("Qwen3.5 TP2 provider requires checkpoint-native FP8")
        if not capabilities.flashinfer or not capabilities.deepgemm:
            raise PlanError("Qwen3.5 TP2 provider requires FlashInfer and DeepGEMM")
        return Qwen35SGLangPlan(options=options)

    def from_dict(self, value):
        return Qwen35SGLangPlan.from_dict(value)


MODEL_PLAN = Qwen35ModelPlanPlugin()

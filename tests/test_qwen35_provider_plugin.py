from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from enginetailor.artifacts import CapsuleDescriptor, CompilerSpecializationManifest
from enginetailor.artifacts.plugin_package import PluginPackageManifest
from enginetailor.engine_plan import (
    ExecutionPlan,
    ParallelExecutionPlan,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.plugin_sdk import (
    CapabilitySnapshot,
    DiscoveredPlugin,
    PluginConformanceError,
    check_engine_provider_plugin,
    check_model_plan_plugin,
    register_model_plan_plugin,
    resolve_engine_provider_bootstrap,
)
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    CapsuleLoadSpec,
    DeploymentPolicy,
    GenerationRequest,
    LocalRuntimeHost,
)

_SOURCE = (
    Path(__file__).parents[1]
    / "targets/qwen35-122b-a10b-fp8-b200-tp2/provider_plugin/src"
)
sys.path.insert(0, str(_SOURCE))

from enginetailor_qwen35_sglang_tp2 import (
    MODEL_PLAN,
    Qwen35SGLangPlan,
    SGLangTP2Provider,
)
from enginetailor_qwen35_sglang_tp2.plan import (
    HARDWARE,
    MODEL_NAME,
    MODEL_REVISION,
    REQUIRED_OPTIONS,
    SERVED_MODEL_NAME,
    WORKLOAD,
)

register_model_plan_plugin(MODEL_PLAN)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_qwen35_signed_discovery_resolves_one_typed_provider_bootstrap() -> None:
    provider = SGLangTP2Provider(lambda _model_plan, _model_dir: object())
    bootstrap = resolve_engine_provider_bootstrap(
        (
            DiscoveredPlugin("engine_provider", provider.name, provider),
            DiscoveredPlugin("model_plan", MODEL_PLAN.arch, MODEL_PLAN),
        )
    )
    assert bootstrap.model_plan is MODEL_PLAN
    assert bootstrap.engine_provider is provider

    with pytest.raises(PluginConformanceError, match="name differs"):
        resolve_engine_provider_bootstrap(
            (
                DiscoveredPlugin("engine_provider", provider.name, provider),
                DiscoveredPlugin("model_plan", "wrong-arch", MODEL_PLAN),
            )
        )


def _plan(*, capacity: int = 108) -> ExecutionPlan:
    target = TargetSpec(
        model=MODEL_NAME,
        revision=MODEL_REVISION,
        hardware=HARDWARE,
        workload=WORKLOAD,
        arch="qwen35_moe",
        precision="fp8",
        device_kind="cuda",
        capacity=capacity,
        max_len=32768,
        served_model_name=SERVED_MODEL_NAME,
        accelerator_count=2,
    )
    return compile_execution_plan(
        target,
        CapabilitySnapshot(
            device_kind="cuda",
            flashinfer=True,
            deepgemm=True,
            attributes=(
                ("compute_capability", "10.0"),
                ("cuda_runtime", "13.0"),
                ("device_name", "NVIDIA B200"),
            ),
        ),
        options=REQUIRED_OPTIONS,
        parallel=ParallelExecutionPlan(
            provider="sglang-qwen35-tp2",
            world_size=2,
            tensor_parallel_size=2,
            collective_backend="nccl",
        ),
    )


def test_qwen35_model_plan_codec_and_provider_conformance() -> None:
    check_model_plan_plugin(
        MODEL_PLAN,
        capabilities=CapabilitySnapshot(
            device_kind="cuda", flashinfer=True, deepgemm=True
        ),
        options=REQUIRED_OPTIONS,
        precision="fp8",
    ).require()
    plan = _plan()
    assert isinstance(plan.model, Qwen35SGLangPlan)
    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan

    marker = object()
    created_with = []
    provider = SGLangTP2Provider(
        lambda execution_plan, _model_dir: created_with.append(execution_plan)
        or marker
    )

    def validate_engine(engine):
        assert engine is marker

    check_engine_provider_plugin(
        provider,
        plan=plan,
        model_dir="/models/qwen35",
        validate_engine=validate_engine,
    ).require()
    assert created_with == [plan]

    assert not provider.supports(_plan(capacity=107))
    assert not provider.supports(
        replace(
            plan,
            capabilities=replace(
                plan.capabilities,
                attributes=tuple(
                    (name, "12.0" if name == "cuda_runtime" else value)
                    for name, value in plan.capabilities.attributes
                ),
            ),
        )
    )


def test_qwen35_provider_loads_through_runtime_host_without_replanning() -> None:
    plan = _plan()

    class Engine:
        def generate_request(self, request):
            yield "ok", "stop"

        def close(self):
            pass

    provider = SGLangTP2Provider(lambda _model_plan, _model_dir: Engine())
    descriptor = CapsuleDescriptor(
        capsule_id="qwen35-tp2@" + "a" * 64,
        bundle_id="qwen35-tp2-qualified",
        manifest_sha256="b" * 64,
        qualification_receipt_sha256="c" * 64,
        plan_hash=plan.plan_hash,
        runtime_abi=CURRENT_RUNTIME_ABI,
        model=plan.target.model,
        revision=plan.target.revision,
        hardware=plan.target.hardware,
        workload=plan.target.workload,
        precision=plan.target.precision,
        arch=plan.target.arch,
        capacity=plan.target.capacity,
        max_len=plan.target.max_len,
    )
    host = LocalRuntimeHost(engine_providers={provider.name: provider})
    instance = host.load(
        CapsuleLoadSpec(descriptor, plan, "/models/qwen35"),
        DeploymentPolicy(max_queue_size=108),
    )
    events = tuple(instance.generate(GenerationRequest("request", "hello", 1)))
    assert [event.text for event in events] == ["ok"]
    assert events[-1].terminal
    instance.close()


@pytest.mark.skipif(
    not (Path(__file__).parents[1] / "runs/qwen35-122b-a10b-fp8-b200-tp2-p0/capsule-admission-v1").is_dir(),
    reason="capsule-admission-v1 fixture is not bundled in the public release",
)
def test_qwen35_capsule_inputs_are_hash_bound_and_loadable() -> None:
    root = (
        Path(__file__).parents[1]
        / "runs/qwen35-122b-a10b-fp8-b200-tp2-p0/capsule-admission-v1"
    )
    plan = ExecutionPlan.from_json_bytes((root / "execution-plan.json").read_bytes())
    assert plan.target.arch == "qwen35_moe"
    manifest = CompilerSpecializationManifest.from_json_bytes(
        (root / "compiler-specializations.json").read_bytes()
    )
    manifest.verify_artifacts(root)
    assert manifest.manifest_sha256 == _sha256(
        root / "compiler-specializations.json"
    )
    wheel = next((root / "wheelhouse").glob("*.whl"))
    plugin_manifest_path = root / "plugin-package-manifest.json"
    plugin_manifest = PluginPackageManifest.from_json_bytes(
        plugin_manifest_path.read_bytes()
    )
    assert plugin_manifest.wheel.sha256 == _sha256(wheel)
    assert [
        (entrypoint.kind, entrypoint.name)
        for entrypoint in plugin_manifest.entrypoints
    ] == [
        ("engine_provider", "sglang-qwen35-tp2"),
        ("model_plan", "qwen35_moe"),
    ]
    evidence = (root / "qualification-inputs.json").read_text()
    assert _sha256(wheel) in evidence
    assert _sha256(plugin_manifest_path) in evidence
    release_request_path = root / "release-request.json"
    release_request = json.loads(release_request_path.read_bytes())
    assert release_request_path.read_bytes() == (
        json.dumps(
            release_request,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()
    assert release_request["status"] == "awaiting-owner-signature"
    assert release_request["product_win"] is False
    assert release_request["plugin_package"]["manifest_sha256"] == _sha256(
        plugin_manifest_path
    )
    assert release_request["plugin_package"]["dependency_lock"] == (
        plugin_manifest.dependency_lock.to_dict()
    )
    assert release_request["requested_signature"] == {
        "algorithm": "ed25519",
        "key_role": "provider-plugin-publisher",
        "key_id": "<owner-assigned>",
        "output_path": "provider-plugin.signed.json",
        "private_key_policy": (
            "external-owner-controlled-never-stored-by-target-agent"
        ),
    }
    assert _sha256(release_request_path) in evidence

#!/usr/bin/env python3
"""Materialize hash-bound Qwen3.5 TP2 plan and Capsule input evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from enginetailor.artifacts import (
    CompilerArtifact,
    CompilerBinding,
    CompilerResourceUsage,
    CompilerSpecialization,
    CompilerSpecializationManifest,
    TensorABI,
)
from enginetailor.artifacts.plugin_package import (
    PluginEntrypoint,
    PluginPackageManifest,
)
from enginetailor.artifacts.supply_chain import WheelhouseLock
from enginetailor.engine_plan import ParallelExecutionPlan, TargetSpec, compile_execution_plan
from enginetailor.plugin_sdk import (
    PLUGIN_SDK_VERSION,
    CapabilitySnapshot,
    register_model_plan_plugin,
)
from enginetailor.runtime import CURRENT_RUNTIME_ABI


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def canonical(value) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    source = repo / "targets/qwen35-122b-a10b-fp8-b200-tp2/provider_plugin/src"
    sys.path.insert(0, str(source))
    from enginetailor_qwen35_sglang_tp2 import MODEL_PLAN
    from enginetailor_qwen35_sglang_tp2.plan import (
        ACCELERATOR_COUNT,
        CAPACITY,
        HARDWARE,
        MAX_LENGTH,
        MODEL_NAME,
        MODEL_REVISION,
        PRECISION,
        REQUIRED_OPTIONS,
        SERVED_MODEL_NAME,
        WORKLOAD,
    )

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True)
    register_model_plan_plugin(MODEL_PLAN)
    target = TargetSpec(
        model=MODEL_NAME,
        revision=MODEL_REVISION,
        hardware=HARDWARE,
        workload=WORKLOAD,
        arch="qwen35_moe",
        precision=PRECISION,
        device_kind="cuda",
        capacity=CAPACITY,
        max_len=MAX_LENGTH,
        served_model_name=SERVED_MODEL_NAME,
        accelerator_count=ACCELERATOR_COUNT,
    )
    plan = compile_execution_plan(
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
    (output / "execution-plan.json").write_bytes(plan.to_json_bytes())

    compiler_source = (
        repo
        / "profile/qwen35-tp2-p1-clean-ncu-census/artifacts/"
        "prefill-attention-32767-prefix16k"
    )
    kernel_root = (
        output
        / "runtime/compiler-specializations/qwen35-prefill-attention"
    )
    kernel_root.mkdir(parents=True)
    stages = {
        ".source": "source",
        ".ttir": "ttir",
        ".ttgir": "ttgir",
        ".llir": "llir",
        ".ptx": "ptx",
        ".cubin": "cubin",
        ".json": "metadata",
    }
    artifacts = []
    for filename in sorted(stages):
        name = "_fwd_kernel" + filename
        source_path = compiler_source / name
        destination = kernel_root / name
        shutil.copyfile(source_path, destination)
        relative = destination.relative_to(output).as_posix()
        artifacts.append(
            CompilerArtifact(
                stage=stages[filename],
                path=relative,
                sha256=digest(destination),
                size=destination.stat().st_size,
            )
        )
    specialization = CompilerSpecialization(
        specialization_id="qwen35.prefill_attention.int64.sm100",
        kernel="_fwd_kernel",
        target="cuda.sm100",
        compiler="triton",
        compiler_version="3.6.0",
        cache_key_sha256=(
            "8ddb048895df0281870c06bd3305f27e22ecff9d58aeebc79b94a6e908f0f35d"
        ),
        tensor_abi=(
            TensorABI("q", "bfloat16", 3, "tokens_heads_dim256", "contiguous", 16, 64),
            TensorABI("qo_indptr", "int64", 1, "batch_plus_one", "contiguous", 8, 64),
        ),
        bindings=(
            CompilerBinding("constant", "HEAD_DIM", "256"),
            CompilerBinding("constant", "num_stages", "1"),
            CompilerBinding("constant", "num_warps", "8"),
            CompilerBinding(
                "source",
                "extend_attention_sha256",
                "258d41e45d7550fe37ec96318f17f36d7441cef5a74b6b45bc286b9f3b6d595d",
            ),
            CompilerBinding("toolchain", "cuda", "13.0"),
            CompilerBinding("toolchain", "triton", "3.6.0"),
        ),
        artifacts=tuple(sorted(artifacts, key=lambda item: (item.stage, item.path))),
        resources=CompilerResourceUsage(222, 0, 65544, 0, 0, 256),
    )
    compiler_manifest = CompilerSpecializationManifest(
        runtime_abi=CURRENT_RUNTIME_ABI,
        specializations=(specialization,),
    )
    compiler_manifest.verify_artifacts(output)
    compiler_path = output / "compiler-specializations.json"
    compiler_path.write_bytes(compiler_manifest.to_json_bytes())

    wheel = args.wheel.resolve()
    expected_wheel = "enginetailor_qwen35_sglang_tp2_provider-0.1.0-py3-none-any.whl"
    if wheel.name != expected_wheel or digest(wheel) != (
        "f5c5df761a3d116b9fb12360bbc104bc76dd6b84839b14604110a66c6865b197"
    ):
        raise RuntimeError("provider wheel differs from the reproducible build")
    wheelhouse = output / "wheelhouse"
    wheelhouse.mkdir()
    shutil.copyfile(wheel, wheelhouse / wheel.name)
    wheelhouse_lock = WheelhouseLock.from_directory(wheelhouse)
    plugin_manifest = PluginPackageManifest(
        distribution="enginetailor-qwen35-sglang-tp2-provider",
        version="0.1.0",
        sdk_version=PLUGIN_SDK_VERSION,
        runtime_abi=CURRENT_RUNTIME_ABI,
        dependency_lock=wheelhouse_lock,
        wheel=wheelhouse_lock.records[0],
        entrypoints=(
            PluginEntrypoint(
                "engine_provider",
                "sglang-qwen35-tp2",
                "enginetailor_qwen35_sglang_tp2",
                "ENGINE_PROVIDER",
            ),
            PluginEntrypoint(
                "model_plan",
                "qwen35_moe",
                "enginetailor_qwen35_sglang_tp2",
                "MODEL_PLAN",
            ),
        ),
    )
    plugin_manifest_path = output / "plugin-package-manifest.json"
    plugin_manifest_path.write_bytes(plugin_manifest.canonical_bytes())

    release_request = {
        "schema_version": 1,
        "kind": "enginetailor.provider-plugin-signing-request",
        "status": "awaiting-owner-signature",
        "product_win": False,
        "plugin_package": {
            "manifest_path": "plugin-package-manifest.json",
            "manifest_sha256": digest(plugin_manifest_path),
            "wheelhouse_path": "wheelhouse",
            "dependency_lock": wheelhouse_lock.to_dict(),
            "distribution": plugin_manifest.distribution,
            "version": plugin_manifest.version,
            "runtime_abi": plugin_manifest.runtime_abi.to_dict(),
            "entrypoints": [item.to_dict() for item in plugin_manifest.entrypoints],
        },
        "requested_signature": {
            "algorithm": "ed25519",
            "key_role": "provider-plugin-publisher",
            "key_id": "<owner-assigned>",
            "output_path": "provider-plugin.signed.json",
            "private_key_policy": "external-owner-controlled-never-stored-by-target-agent",
        },
        "next_steps": [
            "owner signs the exact canonical plugin-package manifest",
            "Export-V3 binds the signed statement and explicit trusted public key",
            "unchanged schema-v4 qualification produces the immutable bundle",
            "owner seals and signs the Capsule/OCI statement under its release role",
            "dual-trust admission enters LocalRuntimeHost before Provider construction",
        ],
    }
    release_request_path = output / "release-request.json"
    release_request_path.write_bytes(canonical(release_request))

    evidence = {
        "schema_version": 1,
        "kind": "enginetailor.target-capsule-inputs",
        "status": "qualified_baseline",
        "product_win": False,
        "plan_sha256": digest(output / "execution-plan.json"),
        "plan_hash": plan.plan_hash,
        "compiler_specializations_sha256": digest(compiler_path),
        "provider_wheel_sha256": digest(wheelhouse / wheel.name),
        "plugin_package_manifest_sha256": digest(plugin_manifest_path),
        "release_request_sha256": digest(release_request_path),
        "plugin_sdk": PLUGIN_SDK_VERSION,
        "authority": {
            "schema_v4_gate_receipt_sha256": "68544fe2050d7ae78ff3abf443e8d2cfcaa2277b2b97abc8c58407f117398d98",
            "schema_v4_reference_sha256": "de1f7fcb24473e75368eb0bb08ccc443a99fc2767d954472291c5fcf3c875652",
            "provider_environment_sha256": "1da0e0e7d335f7e0abeac97381e0e8fab1ee491a8ce2b9e4b5376db11e5e90fa",
            "attention_ncu_diagnosis_sha256": "5f50bbee82b1ccf58da57f597490c679bbbd8e0055b46a49694258cbf0fd1653",
        },
        "next_gate": "unchanged schema-v4 and three same-session service rounds before WIN",
    }
    (output / "qualification-inputs.json").write_bytes(canonical(evidence))
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

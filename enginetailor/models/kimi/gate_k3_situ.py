"""Owner-reviewed Kimi-K3 SiTU operator acceptance authority.

Faithful acceptance::

    ENGINETAILOR_CAMPAIGN_GPUS=0 CUDA_VISIBLE_DEVICES=0 ENGINETAILOR_PREFILL_GEMM=fp8 \
      PYTHONPATH="$ENGINETAILOR_K3_SGLANG_ROOT/python" \
      python -m enginetailor.models.kimi.gate_k3_situ \
      --fp8-baseline-attr=kimi_k3_situ_mxfp4w_g32_mxfp8a_g128

Sensitivity control appends ``--negative-control`` and is CPU-only.  This gate
owns operator correctness and ABI reachability.  It deliberately does not own
performance workload rows, model quality, or end-to-end K3 throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


EXPECTED_ATTR = "kimi_k3_situ_mxfp4w_g32_mxfp8a_g128"
EXPECTED_SGLANG_COMMIT = "8d050dd880b8d176d6fa374f8663b6ee4560dc42"
EXPECTED_MODEL_REVISION = "9f62e4e9fffbd0a83ddd60e1c209d828994b3569"
EXPECTED_TARGET_SHA256 = (
    "c47fd5714b2e249c83571d1a7406e8507ac035888ad3220733d224975e56998b"
)
# Host pins for the K3 lab machine. These are equality assertions, not
# discovery: on a different install, point them at the local checkout.
_K3_ROOT = Path(os.environ.get("ENGINETAILOR_K3_ROOT", Path.home()))
EXPECTED_PYTHON = Path(
    os.environ.get(
        "ENGINETAILOR_K3_PYTHON", _K3_ROOT / ".venvs/enginetailor-flux-r2-runtime/bin/python"
    )
)
SGLANG_ROOT = Path(
    os.environ.get("ENGINETAILOR_K3_SGLANG_ROOT", _K3_ROOT / "sglang-kimi-k3-pinned")
)
LAB_TARGET = Path(
    os.environ.get(
        "ENGINETAILOR_K3_LAB_TARGET", _K3_ROOT / "kimi-k3-kernel-lab/target/target.json"
    )
)

SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
MOE_INTERMEDIATE_SIZE = 3072
WEIGHT_GROUP_SIZE = 32
ACTIVATION_GROUP_SIZE = 128
PLAIN_ATOL = 3e-2
PLAIN_RTOL = 2e-2


class GateError(RuntimeError):
    """A target identity, ABI, oracle, or sensitivity invariant failed."""


def _emit(event: str, **fields: object) -> None:
    print(
        json.dumps(
            {"event": event, **fields},
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command(*argv: str, cwd: Path) -> str:
    process = subprocess.run(
        list(argv),
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if process.returncode:
        detail = (process.stderr or process.stdout).strip().splitlines()
        raise GateError(
            f"command failed ({argv[0]}): "
            f"{detail[-1] if detail else process.returncode}"
        )
    return process.stdout.strip()


def _oracle(value: Any) -> Any:
    """Independent FP32 definition; never calls an SGLang activation helper."""
    import torch

    hidden = value.shape[-1] // 2
    gate = value[..., :hidden].float()
    up = value[..., hidden:].float()
    gate = SITU_BETA * torch.tanh(gate / SITU_BETA) * torch.sigmoid(gate)
    up = SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA)
    return gate * up


def _agreement(actual: Any, expected: Any) -> dict[str, float | bool]:
    import torch

    actual_float = actual.float()
    expected_float = expected.float()
    delta = (actual_float - expected_float).abs()
    maximum = float(delta.max().item()) if delta.numel() else 0.0
    denominator = expected_float.abs().clamp_min(1e-4)
    maximum_relative = (
        float((delta / denominator).max().item()) if delta.numel() else 0.0
    )
    passed = bool(
        torch.allclose(
            actual_float,
            expected_float,
            atol=PLAIN_ATOL,
            rtol=PLAIN_RTOL,
        )
    )
    return {
        "passed": passed,
        "max_abs": maximum,
        "max_rel": maximum_relative,
    }


def _load_target() -> dict[str, Any]:
    if not LAB_TARGET.is_file():
        raise GateError(f"K3 target authority is missing: {LAB_TARGET}")
    observed = _sha256(LAB_TARGET)
    if observed != EXPECTED_TARGET_SHA256:
        raise GateError(
            "K3 target authority digest mismatch: "
            f"expected {EXPECTED_TARGET_SHA256}, observed {observed}"
        )
    try:
        target = json.loads(LAB_TARGET.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read K3 target authority: {exc}") from exc
    geometry = target.get("geometry", {})
    model = target.get("model", {})
    software = target.get("software", {})
    expected = {
        "activation": "SiTU",
        "activation_format": "MXFP8",
        "activation_situ_beta": SITU_BETA,
        "activation_situ_linear_beta": SITU_LINEAR_BETA,
        "moe_intermediate_size": MOE_INTERMEDIATE_SIZE,
        "weight_format": "MXFP4",
        "weight_group_size": WEIGHT_GROUP_SIZE,
    }
    if any(geometry.get(key) != value for key, value in expected.items()):
        raise GateError("K3 target geometry no longer matches the gate fixture")
    if model.get("revision") != EXPECTED_MODEL_REVISION:
        raise GateError("K3 model revision no longer matches the gate fixture")
    if software.get("serving_revision") != EXPECTED_SGLANG_COMMIT:
        raise GateError("SGLang revision no longer matches the gate fixture")
    return target


def _validate_provider() -> dict[str, object]:
    if Path(sys.executable) != EXPECTED_PYTHON:
        raise GateError(
            f"wrong K3 interpreter: {sys.executable} != {EXPECTED_PYTHON}"
        )
    if os.environ.get("ENGINETAILOR_MODEL_DIR"):
        raise GateError("ENGINETAILOR_MODEL_DIR is forbidden for the weight-free SiTU gate")
    if os.environ.get("ENGINETAILOR_CONDA_ENV"):
        raise GateError("ENGINETAILOR_CONDA_ENV is forbidden for the pinned K3 venv")
    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise GateError("ENGINETAILOR_PREFILL_GEMM=fp8 is required by the FP8 contract")
    lease = os.environ.get("ENGINETAILOR_CAMPAIGN_GPUS", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if lease != "0" or visible != "0":
        raise GateError(
            "K3 SiTU gate requires the exact physical GPU-0 lease "
            f"(lease={lease!r}, visible={visible!r})"
        )
    if not SGLANG_ROOT.is_dir():
        raise GateError(f"pinned SGLang root is missing: {SGLANG_ROOT}")
    head = _command("git", "rev-parse", "HEAD", cwd=SGLANG_ROOT)
    if head != EXPECTED_SGLANG_COMMIT:
        raise GateError(f"wrong pinned SGLang commit: {head}")
    if _command("git", "status", "--porcelain=v1", cwd=SGLANG_ROOT):
        raise GateError("pinned SGLang checkout is dirty")
    target = _load_target()

    import torch
    import sglang.kernels.ops.kimi_k3.activation as activation
    import sglang.kernels.ops.kimi_k3.moe as moe

    source_python = (SGLANG_ROOT / "python").resolve()
    for module in (activation, moe):
        module_path = Path(module.__file__).resolve()
        if source_python not in module_path.parents:
            raise GateError(f"K3 kernel module escaped pinned source: {module_path}")
    if not torch.cuda.is_available():
        raise GateError("CUDA is unavailable")
    if torch.cuda.device_count() != 1:
        raise GateError("the K3 gate must see exactly one leased CUDA device")
    if torch.cuda.get_device_name(0) != "NVIDIA B200":
        raise GateError(f"unexpected device: {torch.cuda.get_device_name(0)}")
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise GateError(
            f"unexpected compute capability: {torch.cuda.get_device_capability(0)}"
        )
    return {
        "sglang_commit": head,
        "target_id": target["target_id"],
        "device": torch.cuda.get_device_name(0),
        "compute_capability": "10.0",
    }


def _plain_cases() -> list[dict[str, object]]:
    import torch
    from sglang.kernels.ops.kimi_k3 import situ_and_mul

    generator = torch.Generator(device="cpu").manual_seed(20260811)
    rows = []
    cases = (
        ("decode-bf16", 1, torch.bfloat16, False),
        ("prefill-bf16-row-strided", 17, torch.bfloat16, True),
        ("decode-fp32-to-bf16", 3, torch.float32, False),
    )
    for name, count, dtype, row_strided in cases:
        cpu = torch.randn(
            count,
            MOE_INTERMEDIATE_SIZE * 2,
            generator=generator,
            dtype=torch.float32,
        ).mul_(3.0)
        if row_strided:
            parent = torch.empty(
                count,
                MOE_INTERMEDIATE_SIZE * 2 + 16,
                dtype=dtype,
                device="cuda",
            )
            value = parent[:, : MOE_INTERMEDIATE_SIZE * 2]
            value.copy_(cpu.to(dtype=dtype, device="cuda"))
        else:
            value = cpu.to(dtype=dtype, device="cuda")
        pristine = value.clone()
        expected = _oracle(value).to(torch.bfloat16)
        actual = situ_and_mul(value, None, SITU_BETA, SITU_LINEAR_BETA)
        torch.cuda.synchronize()
        report = _agreement(actual, expected)
        untouched = bool(torch.equal(value, pristine))
        shape_ok = tuple(actual.shape) == (count, MOE_INTERMEDIATE_SIZE)
        dtype_ok = actual.dtype == torch.bfloat16
        finite = bool(torch.isfinite(actual).all().item())
        passed = bool(report["passed"] and untouched and shape_ok and dtype_ok and finite)
        rows.append(
            {
                "name": name,
                "row_stride": int(value.stride(0)),
                "input_untouched": untouched,
                "shape_ok": shape_ok,
                "dtype_ok": dtype_ok,
                "finite": finite,
                **report,
                "passed": passed,
            }
        )
    return rows


def _masked_post_quant_case() -> dict[str, object]:
    import torch
    from sglang.kernels.ops.kimi_k3 import situ_and_mul_masked_post_quant

    experts, padded_tokens, topk = 4, 3, 2
    generator = torch.Generator(device="cpu").manual_seed(20260812)
    value = torch.randn(
        experts,
        padded_tokens,
        MOE_INTERMEDIATE_SIZE * 2,
        generator=generator,
        dtype=torch.float32,
    ).mul_(3.0).to(dtype=torch.bfloat16, device="cuda")
    pristine = value.clone()
    masked_m = torch.tensor([3, 0, 2, 1], dtype=torch.int32, device="cuda")
    groups = MOE_INTERMEDIATE_SIZE // ACTIVATION_GROUP_SIZE
    output = torch.full(
        (experts, padded_tokens, MOE_INTERMEDIATE_SIZE),
        -1.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    scales = torch.full(
        (experts, padded_tokens, groups),
        -1.0,
        dtype=torch.float32,
        device="cuda",
    )
    situ_and_mul_masked_post_quant(
        value,
        output,
        scales,
        ACTIVATION_GROUP_SIZE,
        masked_m,
        beta=SITU_BETA,
        linear_beta=SITU_LINEAR_BETA,
        scale_ue8m0=False,
        topk=topk,
        transposed=False,
        swizzle=False,
    )
    torch.cuda.synchronize()

    quant_equal_elements = 0
    quant_total_elements = 0
    scale_close = True
    dequant_close = True
    max_dequant_abs = 0.0
    for expert, valid_rows in enumerate(masked_m.cpu().tolist()):
        if not valid_rows:
            continue
        reference = _oracle(value[expert, :valid_rows])
        grouped = reference.view(valid_rows, groups, ACTIVATION_GROUP_SIZE)
        reference_scale = grouped.abs().amax(dim=-1).clamp_min(1e-10) / 448.0
        reference_quant = (
            grouped / reference_scale.unsqueeze(-1)
        ).to(torch.float8_e4m3fn).view(valid_rows, MOE_INTERMEDIATE_SIZE)
        actual_quant = output[expert, :valid_rows]
        quant_equal_elements += int((actual_quant == reference_quant).sum().item())
        quant_total_elements += actual_quant.numel()
        scale_close = scale_close and bool(
            torch.allclose(
                scales[expert, :valid_rows],
                reference_scale,
                atol=1e-8,
                rtol=3e-5,
            )
        )
        dequant = (
            output[expert, :valid_rows]
            .float()
            .view(valid_rows, groups, ACTIVATION_GROUP_SIZE)
            * scales[expert, :valid_rows].unsqueeze(-1)
        )
        max_dequant_abs = max(
            max_dequant_abs,
            float((dequant - grouped).abs().max().item()),
        )
        # The pinned masked kernel intentionally compiles with CUDA fast math,
        # so an exact FP8 code match against PyTorch's precise transcendental
        # path is not an invariant.  Judge the independently dequantized value
        # at the E4M3 quantization envelope instead of hiding the distinction.
        dequant_close = dequant_close and bool(
            torch.allclose(dequant, grouped, atol=3e-2, rtol=7e-2)
        )

    invalid_untouched = True
    for expert, valid_rows in enumerate(masked_m.cpu().tolist()):
        invalid_untouched = invalid_untouched and bool(
            torch.equal(
                output[expert, valid_rows:].float(),
                torch.full_like(output[expert, valid_rows:].float(), -1.0),
            )
            and torch.equal(
                scales[expert, valid_rows:],
                torch.full_like(scales[expert, valid_rows:], -1.0),
            )
        )
    input_untouched = bool(torch.equal(value, pristine))
    passed = scale_close and dequant_close and invalid_untouched and input_untouched
    return {
        "name": "routed-mxfp8-group128-with-empty-expert",
        "passed": passed,
        "activation_group_size": ACTIVATION_GROUP_SIZE,
        "weight_group_size": WEIGHT_GROUP_SIZE,
        "masked_m": masked_m.cpu().tolist(),
        "quant_equal_fraction": (
            quant_equal_elements / quant_total_elements
            if quant_total_elements
            else 1.0
        ),
        "scale_close": scale_close,
        "dequant_close": dequant_close,
        "invalid_rows_untouched": invalid_untouched,
        "input_untouched": input_untouched,
        "max_dequant_abs": max_dequant_abs,
    }


def run_faithful() -> tuple[bool, dict[str, object]]:
    provider = _validate_provider()
    plain = _plain_cases()
    masked = _masked_post_quant_case()
    passed = all(bool(row["passed"]) for row in plain) and bool(masked["passed"])
    return passed, {
        "provider": provider,
        "plain_cases": plain,
        "masked_post_quant": masked,
        "claim_scope": "kimi_k3_situ_operator_correctness_and_abi_reachability",
    }


def run_negative_control() -> tuple[bool, dict[str, object]]:
    """Prove the numerical judge convicts corruption without importing CUDA."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(20260813)
    value = torch.randn(2, 256, generator=generator, dtype=torch.float32)
    expected = _oracle(value)
    corrupted = expected.clone()
    corrupted[0, 0] += 2.0
    report = _agreement(corrupted, expected)
    convicted = not bool(report["passed"])
    return convicted, {
        "control": "single-output-corruption",
        "convicted": convicted,
        **report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp8-baseline-attr", required=True)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    marker = "CONTROL" if args.negative_control else "GATE"
    try:
        if args.fp8_baseline_attr != EXPECTED_ATTR:
            raise GateError(
                "wrong fp8 baseline attribute: "
                f"{args.fp8_baseline_attr!r} != {EXPECTED_ATTR!r}"
            )
        passed, report = (
            run_negative_control() if args.negative_control else run_faithful()
        )
        _emit("k3_situ_gate", **report)
        if not passed:
            raise GateError("one or more K3 SiTU acceptance checks failed")
    except (GateError, OSError, RuntimeError, ValueError) as exc:
        _emit("k3_situ_gate_error", error=str(exc), variant=marker.lower())
        print(f"{marker} FAIL: {exc}", flush=True)
        return 1
    print(
        f"{marker} PASS: Kimi-K3 SiTU operator authority "
        f"({EXPECTED_ATTR})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

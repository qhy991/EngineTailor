"""Candidate runtime dispatch for the Wall-OSS VLA family.

The official Wall-X model owns the actual flow implementation.  This module
only exposes that implementation through a named candidate seam so the gate
can compare it with :class:`omoe.model_walloss.WallOSSModel`'s frozen public
oracle.  Imports from Wall-X stay inside call sites so the CPU smoke sweep does
not require the external checkout.
"""

from __future__ import annotations

import copy
import inspect
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import torch

from omoe.backends import native_swiglu


@dataclass(frozen=True)
class CandidateResult:
    """Model-independent result returned by a Wall-OSS candidate."""

    normalized_actions: Any
    actions: Any
    path: str


ACCEPTED_EXECUTOR_ATTRIBUTE = "_omoe_fixed_index_executor_native_gqa"
CANDIDATE_EXECUTOR_ATTRIBUTE = (
    "_omoe_fixed_index_executor_native_gqa_swiglu"
)
_MISSING = object()


@dataclass(frozen=True)
class ScopeContract:
    sites: int
    rows: int
    gate_up_width: int
    intermediate: int


SCOPE_CONTRACTS = {
    "vision": ScopeContract(32, 2048, 6912, 3456),
    "prefix": ScopeContract(36, 606, 22016, 11008),
    "action": ScopeContract(36, 32, 4096, 2048),
}
EXPECTED_SWAP_SITES = sum(contract.sites for contract in SCOPE_CONTRACTS.values())
LAST_CONTEXT_STATS: dict[str, Any] | None = None


@dataclass(frozen=True)
class SwiGLUSwapRecord:
    name: str
    parent: Any
    key: str | int
    original: torch.nn.Module
    replacement: torch.nn.Module


class NativeWallOSSSwiGLUMLP(torch.nn.Module):
    """Projection-preserving MLP wrapper for one measured Wall-OSS scope."""

    def __init__(self, original: torch.nn.Module, scope: str):
        super().__init__()
        try:
            contract = SCOPE_CONTRACTS[scope]
        except KeyError as exc:
            raise ValueError(f"unknown Wall-OSS SwiGLU scope {scope!r}") from exc
        for attribute in ("gate_up_proj", "down_proj", "act_fn"):
            if not hasattr(original, attribute):
                raise TypeError(
                    f"{scope} MLP lacks required attribute {attribute!r}"
                )
        activation_name = type(original.act_fn).__name__.lower()
        if "silu" not in activation_name:
            raise TypeError(
                f"{scope} MLP activation must be SiLU, got "
                f"{type(original.act_fn).__name__}"
            )
        if bool(getattr(original, "use_selective_recompute", False)):
            raise RuntimeError(
                f"{scope} MLP selective recompute is outside the inference contract"
            )

        projected_width = getattr(original.gate_up_proj, "out_features", None)
        down_width = getattr(original.down_proj, "in_features", None)
        if (
            projected_width is not None
            and int(projected_width) != contract.gate_up_width
        ):
            raise ValueError(
                f"{scope} gate_up width {projected_width} "
                f"!= {contract.gate_up_width}"
            )
        if down_width is not None and int(down_width) != contract.intermediate:
            raise ValueError(
                f"{scope} down input width {down_width} "
                f"!= {contract.intermediate}"
            )

        self.original = original
        self.scope = scope
        self.contract = contract

    @property
    def gate_up_proj(self) -> torch.nn.Module:
        return self.original.gate_up_proj

    @property
    def down_proj(self) -> torch.nn.Module:
        return self.original.down_proj

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "Wall-OSS native SwiGLU candidate is inference-only"
            )
        gate_up = self.original.gate_up_proj(hidden_state)
        expected = (self.contract.rows, self.contract.gate_up_width)
        if tuple(gate_up.shape) != expected:
            raise RuntimeError(
                f"{self.scope} gate_up shape {tuple(gate_up.shape)} != {expected}"
            )
        if (
            not gate_up.is_cuda
            or gate_up.dtype != torch.bfloat16
            or not gate_up.is_contiguous()
        ):
            raise RuntimeError(
                f"{self.scope} gate_up must be contiguous CUDA bf16; got "
                f"device={gate_up.device}, dtype={gate_up.dtype}, "
                f"stride={tuple(gate_up.stride())}"
            )

        activated = native_swiglu.swiglu(gate_up)
        expected_output = (self.contract.rows, self.contract.intermediate)
        if (
            tuple(activated.shape) != expected_output
            or activated.dtype != torch.bfloat16
            or not activated.is_cuda
            or not activated.is_contiguous()
        ):
            raise RuntimeError(
                f"{self.scope} native SwiGLU returned an invalid tensor: "
                f"shape={tuple(activated.shape)}, dtype={activated.dtype}, "
                f"device={activated.device}, stride={tuple(activated.stride())}"
            )
        return self.original.down_proj(activated)


def _replace_swiglu(
    records: list[SwiGLUSwapRecord],
    *,
    name: str,
    parent: Any,
    key: str | int,
    scope: str,
) -> None:
    original = parent[key] if isinstance(key, int) else getattr(parent, key)
    if not isinstance(original, torch.nn.Module):
        raise TypeError(f"{name} is not a torch module")
    replacement = NativeWallOSSSwiGLUMLP(original, scope)
    if isinstance(key, int):
        parent[key] = replacement
    else:
        setattr(parent, key, replacement)
    records.append(
        SwiGLUSwapRecord(
            name=name,
            parent=parent,
            key=key,
            original=original,
            replacement=replacement,
        )
    )


def restore_native_walloss_swiglus(
    records: list[SwiGLUSwapRecord],
) -> None:
    for record in reversed(records):
        if isinstance(record.key, int):
            record.parent[record.key] = record.original
        else:
            setattr(record.parent, record.key, record.original)


def install_native_walloss_swiglus(
    model: torch.nn.Module,
) -> list[SwiGLUSwapRecord]:
    """Replace the exact 32 vision + 36 prefix + 36 action MLP inventory."""

    try:
        visual_blocks = model.visual.blocks
        layers = model.model.layers
    except AttributeError as exc:
        raise TypeError("unexpected Wall-OSS model topology") from exc
    if len(visual_blocks) != SCOPE_CONTRACTS["vision"].sites:
        raise RuntimeError(
            f"expected 32 vision blocks, found {len(visual_blocks)}"
        )
    if len(layers) != SCOPE_CONTRACTS["prefix"].sites:
        raise RuntimeError(f"expected 36 action layers, found {len(layers)}")

    records: list[SwiGLUSwapRecord] = []
    try:
        for index, block in enumerate(visual_blocks):
            _replace_swiglu(
                records,
                name=f"visual.blocks.{index}.mlp",
                parent=block,
                key="mlp",
                scope="vision",
            )
        for index, layer in enumerate(layers):
            experts = layer.moe.experts
            if len(experts) != 2:
                raise RuntimeError(
                    f"model.layers.{index}.moe expected two experts, "
                    f"found {len(experts)}"
                )
            _replace_swiglu(
                records,
                name=f"model.layers.{index}.moe.experts.0",
                parent=experts,
                key=0,
                scope="prefix",
            )
            _replace_swiglu(
                records,
                name=f"model.layers.{index}.moe.experts.1",
                parent=experts,
                key=1,
                scope="action",
            )
    except Exception:
        restore_native_walloss_swiglus(records)
        raise
    if len(records) != EXPECTED_SWAP_SITES:
        restore_native_walloss_swiglus(records)
        raise RuntimeError(
            f"expected {EXPECTED_SWAP_SITES} MLP swaps, found {len(records)}"
        )
    return records


def _warm_native_specializations(model: torch.nn.Module) -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("native SwiGLU warmup cannot run during graph capture")
    try:
        parameter = next(model.parameters())
    except StopIteration as exc:
        raise RuntimeError("Wall-OSS model has no parameters") from exc
    if not parameter.is_cuda or parameter.dtype != torch.bfloat16:
        raise RuntimeError(
            "Wall-OSS native SwiGLU requires a CUDA bf16 model; got "
            f"device={parameter.device}, dtype={parameter.dtype}"
        )
    for scope in ("vision", "prefix", "action"):
        contract = SCOPE_CONTRACTS[scope]
        probe = torch.zeros(
            (contract.rows, contract.gate_up_width),
            device=parameter.device,
            dtype=torch.bfloat16,
        )
        native_swiglu.swiglu(probe)


def _set_or_delete(model: Any, name: str, value: Any) -> None:
    if value is _MISSING:
        if hasattr(model, name):
            delattr(model, name)
    else:
        setattr(model, name, value)


@contextmanager
def native_walloss_swiglus(
    model: torch.nn.Module,
    *,
    negative_control: bool,
) -> Iterator[list[SwiGLUSwapRecord]]:
    """Install exact swaps while isolating the candidate native-GQA graph."""

    global LAST_CONTEXT_STATS

    if "OMOE_SWIGLU_NATIVE_SO" in os.environ:
        raise RuntimeError(
            "Wall-OSS native SwiGLU candidate forbids OMOE_SWIGLU_NATIVE_SO"
        )

    accepted_executor = getattr(model, ACCEPTED_EXECUTOR_ATTRIBUTE, _MISSING)
    candidate_executor = getattr(model, CANDIDATE_EXECUTOR_ATTRIBUTE, _MISSING)
    candidate_was_warm = candidate_executor is not _MISSING
    _set_or_delete(model, ACCEPTED_EXECUTOR_ATTRIBUTE, candidate_executor)

    records: list[SwiGLUSwapRecord] = []
    call_count_before = native_swiglu.CALL_COUNT
    completed = False
    try:
        records = install_native_walloss_swiglus(model)
        _warm_native_specializations(model)
        yield records
        completed = True
    finally:
        live_candidate = getattr(
            model,
            ACCEPTED_EXECUTOR_ATTRIBUTE,
            _MISSING,
        )
        restore_native_walloss_swiglus(records)

        validation_error: RuntimeError | None = None
        call_count_after = native_swiglu.CALL_COUNT
        call_delta = call_count_after - call_count_before
        if completed:
            expected_delta = (
                # The skip-final mutation shortens the ten-update schedule to
                # nine updates: warm 3 + vision 32 + prefix 36 + action 9*36.
                395
                if negative_control
                else (107 if candidate_was_warm else 287)
            )
            if call_delta != expected_delta:
                validation_error = RuntimeError(
                    "Wall-OSS native SwiGLU dispatch count "
                    f"{call_delta} != expected {expected_delta}"
                )
            elif not negative_control and live_candidate is _MISSING:
                validation_error = RuntimeError(
                    "Wall-OSS candidate did not create or reuse its graph executor"
                )
            else:
                if not negative_control:
                    setattr(
                        model,
                        CANDIDATE_EXECUTOR_ATTRIBUTE,
                        live_candidate,
                    )
                LAST_CONTEXT_STATS = {
                    "swaps": len(records),
                    "call_count_before": call_count_before,
                    "call_count_after": call_count_after,
                    "call_delta": call_delta,
                    "expected_call_delta": expected_delta,
                    "negative_control": negative_control,
                    "candidate_executor_was_warm": candidate_was_warm,
                }

        _set_or_delete(
            model,
            ACCEPTED_EXECUTOR_ATTRIBUTE,
            accepted_executor,
        )
        if validation_error is not None:
            raise validation_error


def _prepare_context(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
) -> dict[str, Any]:
    """Call the official input-preparation stage with its public-call defaults."""

    supplied = dict(model_inputs)
    supplied.update(
        {
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "num_inference_timesteps": int(num_flow_steps),
            # Private Wall-X prepared fields are never caller-controlled.
            "prepared_action_interval": None,
            "prepared_padding_action": None,
        }
    )

    # ``generate_flow_action`` spells out this private method's arguments and
    # passes None for every omitted public-call option.  Deriving the names from
    # the bound signature keeps this adapter aligned with the pinned Wall-X
    # source without importing or copying that implementation.
    signature = inspect.signature(model._prepare_flow_action_inputs)
    kwargs = {name: supplied.get(name) for name in signature.parameters}
    return model._prepare_flow_action_inputs(**kwargs)


def official_eager(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED (ENABLE, not a speedup): factor the official prepare → execute → finalize flow path without changing its math; the Wall-OSS family gate measured rel-L2 0.0, cosine 1.0, and exact `(1,32,26)` output against the public oracle, while the skipped-final-update control was rejected at rel-L2 0.2173 / cosine 0.9782; retained as the faithful candidate seam and negative control."""

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="official_eager",
    )
    action_trajectory, _attention_maps = model._execute_flow_action(ctx)
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def _prepare_candidate_context(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool,
    path: str,
) -> tuple[dict[str, Any], str]:
    ctx = _prepare_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
    )

    if negative_control:
        # A shallow context copy is sufficient: the only deliberate change is a
        # new view of the immutable timestep schedule.  The model, its weights,
        # the caller's inputs, and the original context are never modified.
        ctx = copy.copy(ctx)
        times = ctx["times"]
        if len(times) < 3:
            raise ValueError(
                "skip-final-update control needs at least two flow updates"
            )
        ctx["times"] = times[:-1]
        path += ":skip_final_update"
    return ctx, path


def _finalize_candidate_result(
    model: Any,
    ctx: dict[str, Any],
    action_trajectory: Any,
    path: str,
) -> CandidateResult:
    normalized_actions = action_trajectory[-1]
    finalized = model._finalize_flow_action_output(action_trajectory, ctx)
    actions = finalized["predict_action"]
    return CandidateResult(
        normalized_actions=normalized_actions,
        actions=actions,
        path=path,
    )


def fused_rmsnorm(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED: temporarily swap exactly the 73 ordinary action-expert RMSNorm modules to a public `torch.nn.functional.rms_norm` wrapper that preserves Wall-X FP32 variance, FP32 weight, BF16 output, and `(tensor, None)` API; this redispatch gate_walloss PASSed at rel-L2 7.173054e-04 / cosine 0.999999762, CONTROL PASS still rejected skipped-update at rel-L2 0.2172822 / cosine 0.978198886, archived clean launch census showed RMSNorm 5,840→2,190 launches and total 25,886→22,236, and same-run median-5 e2e improved 595.250→543.195 ms (-8.75%), clearing the 5% bar."""

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fused_rmsnorm",
    )
    with fused_action_rmsnorms(model):
        action_trajectory, _attention_maps = model._execute_flow_action(ctx)
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — KEPT/default-off: retain the original environment-selected fixed-index suffix composition and its B200 experiment history; on Thor its pre-repair native-GQA default failed before capture, while the separately named `fixed_index_capture_sdpa` passed the repaired gate and won 606.693→340.845 ms (-43.82%), so legacy selection remains explicit rather than sharing the accepted SDPA executor."""

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [execute_fixed_index_action(model, ctx)]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_sdpa(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — KEPT/default-off rollback: restore official post-cache projection-dtype Q/K/V ordering and source-select the retained repeated-K/V PyTorch-SDPA suffix graph without environment mutation; it remains the explicit rollback after native GQA passed the Thor gate/control and lowered the same-process median-5 action latency 340.177→292.656 ms (-13.97%), outside the 6.804 ms noise threshold."""

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture_sdpa",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_action(
                    model,
                    ctx,
                    attention_mode="sdpa",
                )
            ]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_native_gqa(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED/explicit rollback: source-select the inherited ordinary FlashAttention-2 native-GQA suffix graph with repaired post-cache Q/K/V dtype parity and storage distinct from SDPA; on Thor it passed gate/control at rel-L2 7.048976e-4 / cosine 0.999999762 and lowered same-process median-5 latency 340.177→292.656 ms (-13.97%), then remained the zero-native-call `ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa` kill switch after the separately gated SM110 SwiGLU composition won 292.327→278.899 ms (-13.428 ms)."""

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_capture_native_gqa",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_action(
                    model,
                    ctx,
                    attention_mode="native_gqa",
                )
            ]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_capture_native_gqa_swiglu(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — MERGED/default-on: replace exactly the measured 32 vision, 36 prefix-expert, and 36 action-expert `silu(gate) * up` fragments with the source-built SM110 standalone native SwiGLU kernel while retaining every official projection and the accepted native-GQA fixed-index flow; the corrected one-shot control proved 395 shortened-path calls, the faithful gate passed at rel-L2 3.492546e-03 / cosine 0.999993801, and one-resident-model opposite-order median-5 improved explicit `fixed_index_capture_native_gqa` 292.327→278.899 ms (-13.428 ms, -4.594%), beyond the 5.847 ms noise threshold, with one capture, nine replays, stable pointers, cold/warm dispatch deltas 287/107, no fallback, and zero native calls through the explicit rollback."""

    from vendor.walloss_fixed_index import execute_fixed_index_action

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms
    with native_walloss_swiglus(
        model,
        negative_control=negative_control,
    ):
        ctx, path = _prepare_candidate_context(
            model,
            model_inputs,
            action_horizon=action_horizon,
            action_dim=action_dim,
            num_flow_steps=num_flow_steps,
            negative_control=negative_control,
            path="fixed_index_capture_native_gqa_swiglu",
        )
        with fused_action_rmsnorms(model):
            if negative_control:
                action_trajectory, _attention_maps = model._execute_flow_action(
                    ctx
                )
            else:
                action_trajectory = [
                    execute_fixed_index_action(
                        model,
                        ctx,
                        attention_mode="native_gqa",
                    )
                ]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: directly capture the pinned 638-token full prefill, all 36 persistent 606-token prefix K/V writes, first Euler update, and nine remaining postfix/Euler updates in exactly one flat CUDA graph; this source-only R7 implementation has not run its leased-B200 Phase-A numerical gate or paired benchmark yet and therefore requires explicit `ANE_WALLOSS_VARIANT=fixed_index_flat_outer` opt-in."""

    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    ctx, path = _prepare_candidate_context(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
        path="fixed_index_flat_outer",
    )
    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_flat_outer_action(model, ctx)
            ]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer_vision_graph(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: capture the pinned fixed-shape two-camera vision tower as one direct CUDA graph, then execute the independently accepted and unchanged R7 single flat action graph; Phase-A and the paired benchmark remain mandatory before this path can be considered a win."""

    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )
    from vendor.walloss_vision_graph import scoped_vision_graph_forward

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    with scoped_vision_graph_forward(model) as vision_patch:
        ctx, path = _prepare_candidate_context(
            model,
            model_inputs,
            action_horizon=action_horizon,
            action_dim=action_dim,
            num_flow_steps=num_flow_steps,
            negative_control=negative_control,
            path="fixed_index_flat_outer_vision_graph",
        )
        vision_patch.assert_complete()

    with fused_action_rmsnorms(model):
        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(ctx)
        else:
            action_trajectory = [
                execute_fixed_index_flat_outer_action(model, ctx)
            ]
    return _finalize_candidate_result(model, ctx, action_trajectory, path)


def fixed_index_flat_outer_vision_graph_prepared(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — EXPERIMENTAL/default-off: reproduce the certified fixed request around one unchanged R9 vision graph and one unchanged R7 action graph, using the separately accepted Wall-X fixed action-interval/padding API, one single-use R7 admission token, and exact full-width finalization to remove pre-action CUDA D2H waits; Phase A, mutation testing, profiling, fresh-process validation, gate/control, and paired timing remain mandatory, while R9 stays the rollback."""

    from vendor.walloss_fixed_index import (
        EXPECTED_ACTION_DIM,
        EXPECTED_ACTION_HORIZON,
        EXPECTED_FLOW_STEPS,
    )
    from vendor.walloss_fixed_index.flat_outer import (
        execute_fixed_index_flat_outer_action,
    )
    from vendor.walloss_prepared_inputs import (
        PREPARED_INPUTS_MODEL_ATTRIBUTE,
        PreparedInputsContractError,
        PreparedInputsExecutor,
    )
    from vendor.walloss_vision_graph import scoped_vision_graph_forward

    from omoe.ops.walloss_rmsnorm import fused_action_rmsnorms

    if (
        int(action_horizon) != EXPECTED_ACTION_HORIZON
        or int(action_dim) != EXPECTED_ACTION_DIM
        or int(num_flow_steps) != EXPECTED_FLOW_STEPS
    ):
        raise PreparedInputsContractError(
            "R11 requires action_horizon=32, action_dim=26, num_flow_steps=10"
        )

    path = "fixed_index_flat_outer_vision_graph_prepared"

    def execute_and_finalize(
        ctx: dict[str, Any],
        *,
        prepared_executor: PreparedInputsExecutor | None = None,
    ) -> CandidateResult:
        candidate_path = path
        if negative_control:
            ctx = copy.copy(ctx)
            times = ctx["times"]
            if len(times) < 3:
                raise ValueError(
                    "skip-final-update control needs at least two flow updates"
                )
            ctx["times"] = times[:-1]
            candidate_path += ":skip_final_update"

        if negative_control:
            action_trajectory, _attention_maps = model._execute_flow_action(
                ctx
            )
        else:
            admission = (
                None
                if prepared_executor is None
                else prepared_executor.issue_action_admission(ctx)
            )
            if admission is None:
                action = execute_fixed_index_flat_outer_action(model, ctx)
            else:
                action = execute_fixed_index_flat_outer_action(
                    model,
                    ctx,
                    certified_admission=admission,
                )
            action_trajectory = [action]
        if prepared_executor is not None and not negative_control:
            normalized_actions = action_trajectory[-1]
            actions = prepared_executor.finalize_full_width_actions(
                action_trajectory,
                ctx,
            )
            return CandidateResult(
                normalized_actions=normalized_actions,
                actions=actions,
                path=candidate_path,
            )
        return _finalize_candidate_result(
            model,
            ctx,
            action_trajectory,
            candidate_path,
        )

    executor = getattr(model, PREPARED_INPUTS_MODEL_ATTRIBUTE, None)
    if executor is None:
        with scoped_vision_graph_forward(model) as vision_patch:
            ctx = _prepare_context(
                model,
                model_inputs,
                action_horizon=action_horizon,
                action_dim=action_dim,
                num_flow_steps=num_flow_steps,
            )
            vision_patch.assert_complete()
        candidate = PreparedInputsExecutor.bind_from_official(
            model,
            model_inputs,
            ctx,
        )
        with fused_action_rmsnorms(model) as fused_records:
            result = execute_and_finalize(ctx)
        if not negative_control:
            # Retain and cold-validate the exact wrapper objects whose
            # parameter topology the accepted R7 graph captured.
            candidate.bind_fused_records(fused_records)
            candidate.seal()
            setattr(model, PREPARED_INPUTS_MODEL_ATTRIBUTE, candidate)
        return result

    if not isinstance(executor, PreparedInputsExecutor):
        raise PreparedInputsContractError(
            "model prepared-input executor attribute has an unexpected type"
        )
    with executor.hot_context(
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        expect_action_replay=not negative_control,
    ) as ctx:
        # Keep the executor-owned single-writer lock through both graph
        # execution and official finalization.
        return execute_and_finalize(
            ctx,
            prepared_executor=executor,
        )


def cuda_graph_replay(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    negative_control: bool = False,
) -> CandidateResult:
    """VERDICT — REJECTED: the profile showed 684.920 ms wall versus 98.434 ms summed kernel time and 25,886 launches, so fixed-shape action CUDA-graph replay was the correct high-headroom hypothesis; the first trial stopped on an overly strict DOF-mask guard, then two corrected capture trials failed before numerical comparison (the first explicitly at stream-capture-unsupported dynamic boolean indexing and the bounded fixed-index retry still invalidated capture), so no performance number is admissible; default-off and deliberately non-runnable until Wall-X exposes a capture-safe fixed-index execution API, at which point the direction may be reopened and re-gated."""

    del (
        model,
        model_inputs,
        action_horizon,
        action_dim,
        num_flow_steps,
        negative_control,
    )
    raise RuntimeError(
        "cuda_graph_replay is REJECTED/default-off: official Wall-X action "
        "execution is not CUDA-capture-safe; see the variant VERDICT"
    )


CANDIDATE_VARIANTS: dict[str, Callable[..., CandidateResult]] = {
    "cuda_graph_replay": cuda_graph_replay,
    "fixed_index_capture": fixed_index_capture,
    "fixed_index_capture_native_gqa": fixed_index_capture_native_gqa,
    "fixed_index_capture_native_gqa_swiglu": (
        fixed_index_capture_native_gqa_swiglu
    ),
    "fixed_index_capture_sdpa": fixed_index_capture_sdpa,
    "fixed_index_flat_outer": fixed_index_flat_outer,
    "fixed_index_flat_outer_vision_graph": fixed_index_flat_outer_vision_graph,
    "fixed_index_flat_outer_vision_graph_prepared": (
        fixed_index_flat_outer_vision_graph_prepared
    ),
    "fused_rmsnorm": fused_rmsnorm,
    "official_eager": official_eager,
}


def select_variant(variant: str | None = None) -> tuple[str, Callable[..., CandidateResult]]:
    """Resolve a variant; set ``ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa``
    to restore the accepted pre-SwiGLU rollback.
    """

    name = variant or os.environ.get(
        "ANE_WALLOSS_VARIANT",
        "fixed_index_capture_native_gqa_swiglu",
    )
    try:
        implementation = CANDIDATE_VARIANTS[name]
    except KeyError as exc:
        available = ", ".join(sorted(CANDIDATE_VARIANTS))
        raise ValueError(
            f"unknown Wall-OSS candidate {name!r}; available: {available}"
        ) from exc
    return name, implementation


def run_candidate(
    model: Any,
    model_inputs: Any,
    *,
    action_horizon: int,
    action_dim: int,
    num_flow_steps: int,
    variant: str | None = None,
    negative_control: bool = False,
) -> CandidateResult:
    """Run one selected Wall-OSS candidate."""

    name, implementation = select_variant(variant)
    result = implementation(
        model,
        model_inputs,
        action_horizon=action_horizon,
        action_dim=action_dim,
        num_flow_steps=num_flow_steps,
        negative_control=negative_control,
    )
    if result.path.split(":", 1)[0] != name:
        raise RuntimeError(
            f"candidate {name!r} returned inconsistent path {result.path!r}"
        )
    return result

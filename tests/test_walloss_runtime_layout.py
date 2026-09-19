"""CPU contracts for the Wall-OSS source split; no Wall-X checkout required."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest
import torch

from omoe.models.walloss import contracts, flow, runtime, swiglu


class _NormalizeRelocation(ast.NodeTransformer):
    """Ignore only explicit live-hook qualification and its local import."""

    def visit_ImportFrom(self, node):
        if node.level == 1 and node.module is None and len(node.names) == 1:
            if node.names[0].name == "runtime" and node.names[0].asname == "_runtime":
                return None
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "_runtime":
            return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
        return self.generic_visit(node)

    def visit_Global(self, node):
        if node.names == ["LAST_CONTEXT_STATS"]:
            return None
        return node


def _canonical(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            {
                key: _canonical(value)
                for key, value in ast.iter_fields(node)
                if not (key == "type_params" and not value)
            },
        ]
    if isinstance(node, list):
        return [_canonical(value) for value in node]
    if node is Ellipsis:
        return {"constant": "ellipsis"}
    return node


def _digest(node):
    canonical = _canonical(_NormalizeRelocation().visit(node))
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


# Pinned to the pre-extraction implementation. No git history needed in CI.
BASE_DIGESTS = {
    "CandidateResult": "d8c965babd336568b0fc0fb3203c0f8859f986b70d067f22b8197e0c792106fe",
    "NativeWallOSSSwiGLUMLP": "a277bd1e0a54dc5ac62eff09cfb9c824c94009c41922b583b36ebc15249a35ff",
    "ScopeContract": "3f9c844a08ece8bc6a2ee364350dc5608ed5cb0ba09b22dabbbc35d9aad63bac",
    "SwiGLUSwapRecord": "8343cdd2eaf0226a7f7231825bd57e18c26a427a3d721860c3907832951095ae",
    "_finalize_candidate_result": "62b0252cb221aa0629ebf38b851bbbf2ccf392d6ddbd71bdb2f7ffeedc5cb583",
    "_prepare_candidate_context": "603125536a10880aaa84f57fb4c735b9c3e70cbf2b5438140c2bf1a5cd7e48f4",
    "_prepare_context": "67db77c1ed5a7befcc6df541b2254b3f26e1974522de26f770519f63933e3a95",
    "_replace_swiglu": "aba5011305f39f50820e0ea638b158991821bc73ea4b552ebd3264aea8bbf415",
    "_set_or_delete": "25f17eeaba26a47d6f3912fb2b63a85e0865aafce7680dcd0db71e570a715c77",
    "_warm_native_specializations": "9232fbbb2390babfa2b67ff974252d643914aebaf3febb7f01885f766acd9658",
    "cuda_graph_replay": "6e6acf9ba6521a95d159f32d6a06cec1b85106491240dfdbf16a8a08095d52ca",
    "fixed_index_capture": "b68413853eecf657ecd2e57d9f2f8058ec368461d660e274996d60e9aae3bc1c",
    "fixed_index_capture_native_gqa": "3a132a69867e1d18167531540c688ce169dd49d2f289041f1601be0551e8c096",
    "fixed_index_capture_native_gqa_swiglu": "4f863104735d06b6e442a0b2b5017761702b79275a914f785b86df3043f55a5f",
    "fixed_index_capture_sdpa": "ffba0e73eb3e01227390243d5cce64050d167edca9c87e3cd456fbb3ba5279e4",
    "fixed_index_flat_outer": "de5334f605881ba64302df7821d075e7d1365d9d11ba2c21ef9da74494256860",
    "fixed_index_flat_outer_vision_graph": "32c5ba3accd66f3c9d6d88eff921d28139327d2855efc8fb95542f04d95d1ab0",
    "fixed_index_flat_outer_vision_graph_prepared": "2a78522b4be90a7e1bbe4efcf26151d78cfc04e2284ab70c69b8005f6ed3c2e2",
    "fused_rmsnorm": "b313313c340209379f4569e18f528f06e19a0325a39189db349e4101cdaa24ef",
    "install_native_walloss_swiglus": "0a1efa1a5de7b5ce6e647778a5faa6e1d319e7a07b08de2dcb75ed1c02e41603",
    "native_walloss_swiglus": "16f5162804657e659adb4f3b4753d34c0a18fba01a3092ffb874ec34661063ce",
    "official_eager": "70565603981b50a618519d2bafefffdfaded27ad6fe99683e6c6d0404720cfb7",
    "restore_native_walloss_swiglus": "3787ffb80cfdbdac570ef73554c99966dc69613ff80da7d650e70cce3f3b4561",
    "run_candidate": "8ca6aa93be20e392c260c73035345153b44b245896b7d927360a90521160ba29",
    "select_variant": "5decaf58376baacf888a5ebc660f7da73d1c4a7c57022f9e6eb4631f8598c53a",
}


def test_all_execution_bodies_match_the_dispatch_base():
    found = {}
    for module in (contracts, swiglu, flow, runtime):
        for node in ast.parse(Path(module.__file__).read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert node.name not in found, f"duplicate implementation: {node.name}"
                found[node.name] = _digest(node)
    assert found == BASE_DIGESTS


def test_registry_keeps_real_source_visible_callable_identity():
    assert not hasattr(flow, "CANDIDATE_VARIANTS")
    for name, function in runtime.CANDIDATE_VARIANTS.items():
        assert function is getattr(runtime, name) is getattr(flow, name)
        assert inspect.getsourcefile(function) == flow.__file__
        assert "VERDICT" in function.__doc__
    assert runtime.native_walloss_swiglus is swiglu.native_walloss_swiglus
    assert runtime.CandidateResult is contracts.CandidateResult


def test_official_flow_keeps_live_hooks_and_control_schedule(monkeypatch):
    events = []
    schedule = torch.arange(4)
    original_context = {"times": schedule}

    class Model:
        def _execute_flow_action(self, ctx):
            events.append(("execute", ctx["times"].tolist(), torch.is_grad_enabled()))
            return ["first", "last"], None

        def _finalize_flow_action_output(self, trajectory, ctx):
            events.append(("finalize", trajectory[-1]))
            return {"predict_action": "physical"}

    monkeypatch.setattr(runtime, "_prepare_context", lambda *a, **kw: original_context)
    with torch.no_grad():
        result = runtime.run_candidate(
            Model(),
            {},
            action_horizon=32,
            action_dim=26,
            num_flow_steps=10,
            variant="official_eager",
            negative_control=True,
        )
    assert result == contracts.CandidateResult(
        "last", "physical", "official_eager:skip_final_update"
    )
    assert events == [("execute", [0, 1, 2], False), ("finalize", "last")]
    assert original_context["times"] is schedule
    assert schedule.tolist() == [0, 1, 2, 3]


def test_dispatch_still_rejects_mismatched_result_paths(monkeypatch):
    monkeypatch.setitem(
        runtime.CANDIDATE_VARIANTS,
        "bad",
        lambda *a, **kw: contracts.CandidateResult(None, None, "other"),
    )
    with pytest.raises(RuntimeError, match="inconsistent path"):
        runtime.run_candidate(
            None, {}, action_horizon=32, action_dim=26, num_flow_steps=10, variant="bad"
        )

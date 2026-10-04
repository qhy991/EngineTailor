"""CPU checks for model-specific prompt and immutable semantic evidence contracts."""
from argparse import Namespace
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orchestrate import semantic_compare as sc
from orchestrate.change_policy import is_whole_file_protected
from orchestrate.gate_registry import validate_invocation


@pytest.fixture(autouse=True)
def preserve_config(monkeypatch):
    for key in ("RUNTIME", "SUITE", "MODEL", "REVISION", "GENERATION"):
        monkeypatch.setattr(sc, key, getattr(sc, key))


def configure(tmp_path):
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema_version": 1, "max_new_tokens": 256,
        "max_context": 4096, "cases": [{"id": "one", "language": "en",
        "category": "tool", "messages": [{"role": "user", "content": "Find the file."}],
        "tools": [{"type": "function", "function": {"name": "find"}}], "rubric": "Preserve intent."}]}))
    sc.configure_target("minicpm-mlx", suite)
    return suite


def test_model_switch_is_explicit_and_resets_qwen_protocol(tmp_path):
    with pytest.raises(ValueError, match="experiment-specific"):
        sc.configure_target("minicpm-mlx", None)
    suite = configure(tmp_path)
    assert sc.MODEL == "openbmb/MiniCPM5-2B"
    assert sc.REVISION == "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
    assert sc.GENERATION["max_new_tokens"] == 256
    sc.configure_target("mlx", suite)
    assert sc.MODEL == "Qwen/Qwen3-0.6B"
    assert sc.GENERATION["max_new_tokens"] == 160
    assert sc.GENERATION["max_context"] == 2048


def test_generation_budget_and_eos_are_model_specific(tmp_path):
    configure(tmp_path)
    session = SimpleNamespace(prefill_top1=lambda _: 1, decode_top1=lambda _: 1)
    assert len(sc.greedy_answer(session, [7], {9})) == 256
    session.prefill_top1 = lambda _: 9
    assert sc.greedy_answer(session, [7], {9}) == [9]
    case = {"id": "one", "prompt_token_ids": [7]}
    row = {**case, "token_ids": [1] * 256, "generated_tokens": 256,
           "finish_reason": "length", "text": "answer", "raw_text": "answer"}
    sc.validate_answer(row, case, {9})
    row.update(token_ids=[1] * 160, generated_tokens=160)
    with pytest.raises(ValueError, match="stop record"):
        sc.validate_answer(row, case, {9})
    row.update(token_ids=[9, 1], generated_tokens=2, finish_reason="eos")
    with pytest.raises(ValueError, match="after EOS"):
        sc.validate_answer(row, case, {9})


def test_registry_and_transitive_reference_protection():
    cap = validate_invocation("enginetailor.models.minicpm.gate",
        ["python", "-m", "enginetailor.models.minicpm.gate", "--candidate-variant=candidate"],
        precision="bf16", fp8_baseline_attr="")
    assert cap.smoke_module == "enginetailor.models.minicpm.smoke"
    for path in ("enginetailor/models/minicpm/contract.py", "enginetailor/models/minicpm/reference.py",
                 "enginetailor/models/minicpm/gate.py", "enginetailor/models/minicpm/bench.py",
                 "targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json", "mlx/core.py", "mlx_lm/models/llama.py"):
        assert is_whole_file_protected(path)
    assert not is_whole_file_protected("enginetailor/models/minicpm/engine.py")
    with pytest.raises(ValueError):
        validate_invocation("enginetailor.models.minicpm.gate",
            ["python", "-m", "enginetailor.models.minicpm.gate", "--candidate-variant=fusion"],
            precision="bf16", fp8_baseline_attr="")


def test_messages_and_tools_are_present_in_complete_review_markdown(tmp_path):
    suite = json.loads(configure(tmp_path).read_text())
    native = '<tool_call><function=find><parameter=query>budget</parameter></function></tool_call>'
    row = {"text": native, "raw_text": native, "finish_reason": "eos", "generated_tokens": 4,
           "replacement_characters": 0, "unexpected_controls": 0}
    pair = {**suite["cases"][0], "original": row, "candidate": row, "identical": True}
    sc.write_pairs_markdown(tmp_path, [pair], {"original_commit": "a", "candidate_commit": "b",
        "baseline_variant": "public", "candidate_variant": "candidate"})
    text = (tmp_path / "pairs.md").read_text()
    assert "Find the file." in text and '"tools"' in text and "256 new tokens" in text
    assert text.count("```text\n" + native + "\n```") == 2


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def test_frozen_original_reused_and_tampering_rejected_without_qwen_import(tmp_path, monkeypatch):
    suite_path = configure(tmp_path)
    suite = json.loads(suite_path.read_text())
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--allow-empty", "-qm", "source")
    head = git(repo, "rev-parse", "HEAD")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    identity = {"path": str(snapshot), "model": sc.MODEL, "revision": sc.REVISION,
                "manifest_sha256": "checkpoint-hash", "files": []}
    inputs = {"generation": sc.GENERATION, "eos_token_ids": [9],
              "cases": [{"id": "one", "prompt_token_ids": [7]}]}
    monkeypatch.setattr(sc, "read_suite", lambda path=None: suite)
    monkeypatch.setattr(sc, "snapshot_identity", lambda path: identity)
    monkeypatch.setattr(sc, "fixed_inputs", lambda *args: inputs)
    monkeypatch.setattr(sc, "minicpm_metal_lock", nullcontext)
    fake_core = ModuleType("mlx.core")
    fake_core.metal = SimpleNamespace(is_available=lambda: True)
    fake_core.device_info = lambda: {"device_name": "Apple M4", "memory_size": 17179869184}
    fake_mlx = ModuleType("mlx")
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    monkeypatch.setitem(sys.modules, "orchestrate.local_experiment", None)
    monkeypatch.delenv("ENGINETAILOR_SEMANTIC_REFERENCE", raising=False)
    roles = []
    def worker(source, role, variant, output, snapshot, timeout):
        roles.append(role)
        sc.save_json(output / f"{role}.json", {"schema": sc.SCHEMA, "role": role,
            "source_commit": head, "variant": variant, "snapshot_sha256": "checkpoint-hash",
            "inputs_sha256": sc.sha256(output / "inputs.json"), "answers": [{"id": "one",
            "prompt_token_ids": [7], "text": "Answer<eos>", "raw_text": "Answer<eos>",
            "token_ids": [1, 9], "generated_tokens": 2, "finish_reason": "eos",
            "replacement_characters": 0, "unexpected_controls": 0}]})
    monkeypatch.setattr(sc, "run_worker", worker)
    monkeypatch.setattr(sc, "evidence_tokenizer", lambda _: SimpleNamespace(
        decode=lambda ids, skip_special_tokens: "Answer" if skip_special_tokens else "Answer<eos>"))
    args = Namespace(candidate_worktree=repo, baseline=head, output=tmp_path / "original",
        prepare_reference=True, reference=None, snapshot=snapshot, baseline_variant="public",
        candidate_variant="candidate", timeout=60)
    assert sc.collect(args) == 0
    assert roles == ["original"]
    original = args.output
    args.reference, args.output, args.prepare_reference = original, tmp_path / "candidate", False
    assert sc.collect(args) == 0
    assert roles == ["original", "candidate"]
    with pytest.raises(ValueError, match="identified"):
        sc.check_review(args)
    review = json.loads((args.output / "review.json").read_text())
    review["reviewer"] = {"name": "CPU fixture reviewer", "kind": "agent",
                          "method": "Read both complete answers and compare semantic claims."}
    sc.save_json(args.output / "review.json", review)
    assert sc.check_review(args) == 0
    saved = original / "original.json"
    saved.chmod(0o644)
    saved.write_text(saved.read_text() + "\n")
    args.output = tmp_path / "tampered"
    assert sc.collect(args) == 1
    assert "frozen original artifact changed" in json.loads((args.output / "receipt.json").read_text())["error"]


def test_missing_metal_lock_refuses_collection_before_device_use(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_ACCELERATOR_LOCK", raising=False)
    with pytest.raises(ValueError, match="explicit absolute"):
        with sc.minicpm_metal_lock():
            raise AssertionError("must never acquire without a lock path")


def test_native_template_shared_with_numerical_gate(tmp_path):
    from enginetailor.models.minicpm import contract
    sc.configure_target("minicpm-mlx", contract.SUITE_PATH)
    suite = sc.read_suite()
    assert len(suite["cases"]) == 16
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 9}))
    calls = []
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return [1, 2, 3]
    inputs = contract.fixed_inputs(suite, tmp_path, tokenizer=Tokenizer())
    assert inputs["generation"] == sc.GENERATION
    assert len(calls) == 16
    for case, (messages, kwargs) in zip(suite["cases"], calls):
        assert messages == case["messages"]
        assert kwargs["enable_thinking"] is False
        assert kwargs["add_generation_prompt"] is True
        assert kwargs.get("tools") == case.get("tools")


def test_qwen_questions_and_no_think_template_remain_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "qwen-suite.json"
    path.write_text(json.dumps({"schema_version": 1, "max_new_tokens": 160,
        "max_context": 2048, "cases": [{"id": "question", "question": "Who is Harry?",
                                        "rubric": "Preserve meaning."}]}))
    sc.configure_target("mlx", path)
    suite = sc.read_suite()
    seen = []
    def encode(text):
        seen.append(text)
        return SimpleNamespace(ids=[3, 4])
    monkeypatch.setattr(sc, "evidence_tokenizer", lambda _: SimpleNamespace(encode=encode))
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [9]}')
    inputs = sc.fixed_inputs(suite, tmp_path)
    assert seen == ["<|im_start|>user\nWho is Harry? /no_think<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"]
    assert inputs["generation"]["max_new_tokens"] == 160
    assert inputs["cases"] == [{"id": "question", "prompt_token_ids": [3, 4]}]

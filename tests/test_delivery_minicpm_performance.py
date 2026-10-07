"""CPU-only public own-corpus routing and failure tests; no model/device loads."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from orchestrate import target_entry, target_minicpm_dspark as old
from orchestrate import target_minicpm_performance as adapter
from enginetailor.models.minicpm import dspark_contract, gate_dspark, gate_dspark_final, bench_dspark

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / f"campaigns/{adapter.CAMPAIGN}/delivery-review/target-spec.performance.DRAFT.json"
OWN = ROOT / f"campaigns/{adapter.CAMPAIGN}/reference/oracle.json"


def ready_spec():
    spec = json.loads(DRAFT.read_text())
    spec["source_commit"] = "a" * 40
    spec["experiment_binding"].update(accepted_source_commit="a" * 40,
        final_qualification_source_commit="b" * 40,
        final_qualification_receipt_sha256="c" * 64)
    return spec


def bindings():
    return [dspark_contract.REFERENCE_SHA256, gate_dspark.REFERENCE_SHA256,
            gate_dspark_final.REFERENCE_SHA256, bench_dspark.REFERENCE_SHA256,
            bench_dspark.ORIGINAL_SHA256]


def test_draft_structure_valid_but_public_execution_is_failclosed():
    from orchestrate.campaign.target_publish import _validate_delivery
    spec = json.loads(DRAFT.read_text())
    _validate_delivery(spec)
    adapter.validate_spec(spec, publication_ready=False)
    with pytest.raises(ValueError, match="immutable source"):
        adapter.validate_spec(spec)
    adapter.validate_spec(ready_spec())
    assert spec["delivery"]["semantic_reference"] == adapter.SEMANTIC_REFERENCE
    assert not any(path.startswith("campaigns/") for path in
                   spec["common_runtime_files"] + spec["overlay_files"] + spec["delivery"]["tools"])
    assert "performance_contract.py" not in json.dumps(spec)
    assert spec["generated_source_overrides"] == []


@pytest.mark.parametrize("mutation", ["old-receipt", "old-semantic-path", "oracle", "original", "seed",
    "default-on", "fp8", "batch", "warm-kv", "public-variant", "wrong-command", "unbound-source", "source-escape", "wrong-lock"])
def test_spec_refuses_wrong_experiment_mode_selection_or_source(mutation):
    spec = ready_spec()
    if mutation == "old-receipt": spec["delivery"]["semantic_receipt_sha256"] = "0" * 64
    elif mutation == "old-semantic-path": spec["delivery"]["semantic_reference"] = "campaigns/minicpm5-m4-dspark-24h/original-output"
    elif mutation in ("oracle", "original", "seed"):
        key = {"oracle": "reference_sha256", "original": "original_sha256", "seed": "original_source_commit"}[mutation]
        spec["experiment_binding"][key] = "0" * len(spec["experiment_binding"][key])
    elif mutation == "default-on": spec["delivery"]["modes"]["default"] = "dspark-on"
    elif mutation == "fp8": spec["precision"] = "fp8"
    elif mutation == "batch": spec["scope"]["batch"] = 2
    elif mutation == "warm-kv": spec["scope"]["fresh_kv_per_request"] = False
    elif mutation == "public-variant": spec["selected_variant"] = "public"
    elif mutation == "wrong-command": spec["gate_command"] = spec["gate_command"].replace(adapter.MODULE, "orchestrate.target_minicpm_dspark")
    elif mutation == "unbound-source": spec["source_commit"] = "d" * 40
    elif mutation == "wrong-lock": spec["delivery"]["resource"]["lock"] = "/other/metal.lock"
    else: spec["common_runtime_files"].append("../research/engine.py")
    with pytest.raises(ValueError): adapter.validate_spec(spec)


def test_own_corpus_is_external_and_historical_adapter_keeps_old_binding(tmp_path):
    public_root = tmp_path / "public"; public_root.mkdir()
    env = {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(OWN)}
    assert adapter.external_corpus(public_root, env) == OWN
    before = bindings()
    with pytest.raises(ValueError): old.external_corpus(env)
    historical = ROOT / "campaigns/minicpm5-m4-dspark-24h/reference/oracle.json"
    with pytest.raises(ValueError, match="own frozen"):
        adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(historical)})
    wrong = tmp_path / "wrong.json"; wrong.write_text("{}")
    with pytest.raises(ValueError): adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(wrong)})
    with pytest.raises(ValueError): adapter.external_corpus(public_root, {})
    inside = public_root / "oracle.json"; inside.write_bytes(OWN.read_bytes())
    with pytest.raises(ValueError, match="external"):
        adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(inside)})
    alias = public_root / "oracle-link.json"; alias.symlink_to(OWN)
    with pytest.raises(ValueError, match="external"):
        adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(alias)})
    external_alias = tmp_path / "external-oracle-link.json"; external_alias.symlink_to(OWN)
    assert adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(external_alias)}) == OWN
    internal_alias = tmp_path / "internal-oracle-link.json"; internal_alias.symlink_to(inside)
    with pytest.raises(ValueError, match="external"):
        adapter.external_corpus(public_root, {"ENGINETAILOR_MINICPM_REFERENCE_CORPUS": str(internal_alias)})
    assert bindings() == before


@pytest.mark.parametrize("override", [None, "~/.cache/enginetailor/metal-measure.lock", "absolute"])
def test_shared_resource_lock_default_and_exact_override_pass(override):
    spec = ready_spec()
    if override == "absolute":
        override = str(Path(spec["delivery"]["resource"]["lock"]).expanduser().resolve())
    env = {} if override is None else {"ENGINETAILOR_ACCELERATOR_LOCK": override}
    adapter.verify_resource_lock(spec, env)


@pytest.mark.parametrize("action", ["check", "infer", "gate", "control", "bench"])
@pytest.mark.parametrize("override", ["/other/metal.lock", ""])
def test_wrong_ambient_lock_refused_before_public_preflight_or_model_delegation(tmp_path, monkeypatch, action, override):
    spec = ready_spec(); path = tmp_path / "target-spec.json"; path.write_text(json.dumps(spec))
    monkeypatch.setenv("ENGINETAILOR_TARGET_SPEC", str(path))
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", override)
    before = bindings()
    with mock.patch.object(adapter, "verify_public_tree") as verify, \
         mock.patch.object(old, "public_mode") as mode, mock.patch.object(old, "main") as execute:
        with pytest.raises(ValueError, match="shared Metal lock"):
            adapter.main([action])
    verify.assert_not_called(); mode.assert_not_called(); execute.assert_not_called()
    assert bindings() == before


@pytest.mark.parametrize("action,mode,fail", [("gate", "dspark-off", False),
    ("control", "dspark-off", False), ("gate", "dspark-on", False),
    ("control", "dspark-on", False), ("control", "dspark-on", True)])
def test_unchanged_public_numerical_mode_and_control_routing_restores(tmp_path, monkeypatch, action, mode, fail):
    before = bindings(); seen = []
    def judge(*args, **kwargs):
        assert bindings() == [adapter.REFERENCE_SHA256] * 4 + [adapter.ORIGINAL_SHA256]
        seen.append(kwargs)
        if fail: raise RuntimeError("control interrupted")
        return {}, 0
    monkeypatch.setenv("ENGINETAILOR_MINICPM_REFERENCE_CORPUS", str(OWN))
    selected = "run_untapped" if mode == "dspark-off" else "run"
    with mock.patch.object(gate_dspark_final, selected, side_effect=judge) as run:
        if fail:
            with pytest.raises(RuntimeError):
                with adapter.corpus_binding(OWN, root=tmp_path):
                    old.validation_action(action, "weights", "draft", root=tmp_path, mode=mode)
        else:
            with adapter.corpus_binding(OWN, root=tmp_path):
                assert old.validation_action(action, "weights", "draft", root=tmp_path, mode=mode) == 0
        assert run.call_count == 1
    assert seen == [{"runtime_worktree": tmp_path, "corrupt": action == "control", "reference_path": OWN}]
    assert bindings() == before


def test_source_manifest_and_import_escape_fail_before_execution(tmp_path):
    spec = ready_spec()
    with mock.patch.object(target_entry, "verify", return_value={"source_commit": "d" * 40}):
        with pytest.raises(ValueError, match="source differ"):
            adapter.verify_public_tree(tmp_path, spec)
    with mock.patch.object(target_entry, "verify", return_value={"source_commit": spec["source_commit"]}):
        with pytest.raises(ValueError, match="import escaped"):
            adapter.verify_public_tree(tmp_path, spec)


def test_exact_tree_imports_pass_and_one_escaped_candidate_fails(monkeypatch):
    spec = ready_spec()
    with mock.patch.object(target_entry, "verify", return_value={"source_commit": spec["source_commit"]}):
        adapter.verify_public_tree(ROOT, spec)
        monkeypatch.setitem(adapter.sys.modules, "enginetailor.models.minicpm.candidate",
                            SimpleNamespace(__file__="/other-checkout/enginetailor/models/minicpm/candidate.py"))
        with pytest.raises(ValueError, match="import escaped"):
            adapter.verify_public_tree(ROOT, spec)


@pytest.mark.parametrize("action", ["check", "infer", "gate", "control", "bench"])
def test_main_delegates_unchanged_public_action_after_own_preflight(tmp_path, monkeypatch, action):
    spec = ready_spec(); path = tmp_path / "target-spec.json"; path.write_text(json.dumps(spec))
    monkeypatch.setenv("ENGINETAILOR_TARGET_SPEC", str(path))
    monkeypatch.setenv("ENGINETAILOR_MINICPM_REFERENCE_CORPUS", str(OWN))
    before = bindings()
    def execute(argv):
        assert argv == [action]
        expected = [adapter.REFERENCE_SHA256] * 4 + [adapter.ORIGINAL_SHA256] if action in {"gate", "control", "bench"} else before
        assert bindings() == expected
        return 17
    with mock.patch.object(adapter, "verify_public_tree") as verify, mock.patch.object(old, "main", side_effect=execute):
        assert adapter.main([action]) == 17
    verify.assert_called_once_with(tmp_path, spec)
    assert bindings() == before


def test_public_entry_preserves_external_reference_and_resets_ambient_mode(tmp_path, monkeypatch):
    spec = ready_spec(); (tmp_path / "target-spec.json").write_text(json.dumps(spec))
    monkeypatch.setattr(target_entry, "__file__", str(tmp_path / "run.py"))
    monkeypatch.setenv("ENGINETAILOR_MINICPM_REFERENCE_CORPUS", str(OWN))
    monkeypatch.setenv("ENGINETAILOR_TARGET_MODE", "dspark-on")
    exact_lock = str(Path(spec["delivery"]["resource"]["lock"]).expanduser().resolve())
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", exact_lock)
    monkeypatch.setenv("PYTHONPATH", "/research/escape")
    seen = []
    def process(argv, *, cwd, env):
        seen.append((argv, cwd, env)); return SimpleNamespace(returncode=0)
    with mock.patch.object(target_entry, "verify"), mock.patch.object(target_entry.subprocess, "run", side_effect=process):
        assert target_entry.main(["gate", "--snapshot", str(tmp_path / "weights")]) == 0
    argv, cwd, env = seen[0]
    assert adapter.MODULE in argv and "orchestrate.lock_run" in argv
    assert argv[argv.index("--lock") + 1] == exact_lock
    assert cwd == tmp_path and env["ENGINETAILOR_TARGET_MODE"] == "dspark-off"
    assert env["ENGINETAILOR_MINICPM_REFERENCE_CORPUS"] == str(OWN)
    adapter.verify_resource_lock(spec, env)
    assert "PYTHONPATH" not in env


def test_original_semantic_receipt_and_source_bytes_are_distinct_and_bound():
    reference = ROOT / adapter.SEMANTIC_REFERENCE
    assert hashlib.sha256((reference / "receipt.json").read_bytes()).hexdigest() == adapter.SEMANTIC_RECEIPT_SHA256
    assert hashlib.sha256((reference / "original.json").read_bytes()).hexdigest() == adapter.ORIGINAL_SHA256
    assert hashlib.sha256(OWN.read_bytes()).hexdigest() == adapter.REFERENCE_SHA256
    assert adapter.ORIGINAL_SHA256 != adapter.REFERENCE_SHA256
    original = json.loads((reference / "original.json").read_text())
    assert original["source_commit"] == adapter.ORIGINAL_SOURCE_COMMIT
    assert original["variant"] == "candidate" and len(original["answers"]) == 16


def test_actual_unchanged_language_scorer_retains_chinese_floor_under_own_binding(tmp_path):
    cases = [{"id": lang, "language": lang, "token_ids": [17] * 50} for lang in ("en", "zh")]
    predictions = {"en": [17] * 50, "zh": [18, 18] + [17] * 48}
    before = bindings()
    with adapter.corpus_binding(OWN, root=tmp_path):
        result = gate_dspark_final.score(cases, predictions)
        assert result["agreement"] == .98
        assert result["languages"]["zh"]["agreement"] == .96
        assert not result["passed"]
    assert bindings() == before


def test_escaped_import_preflight_never_reaches_public_execution(tmp_path, monkeypatch):
    spec = ready_spec(); path = tmp_path / "target-spec.json"; path.write_text(json.dumps(spec))
    monkeypatch.setenv("ENGINETAILOR_TARGET_SPEC", str(path))
    with mock.patch.object(target_entry, "verify", return_value={"source_commit": spec["source_commit"]}), \
         mock.patch.object(old, "main") as execute:
        with pytest.raises(ValueError, match="import escaped"):
            adapter.main(["infer", "--prompt", "A real question"])
    execute.assert_not_called()

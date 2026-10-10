"""CPU-only checks of text-agent admission; these do not qualify Metal."""
import copy
import contextlib
import hashlib
import json
from pathlib import Path

import pytest

from enginetailor.models.mlx import agent_text_protocol as protocol
from enginetailor.models.mlx import gate_agent_text as gate
from enginetailor.models.mlx import gate_semantic_agent_text as semantic
from orchestrate.gate_registry import capability, validate_invocation
from orchestrate.task_contract import TaskContractError, compile_task_contract


def arms(ratio=.999):
    result = []
    for pair, order in enumerate(protocol.PAIRS):
        for position, letter in enumerate(order):
            role = "base" if letter == "A" else "candidate"
            value = 100 * (ratio if role == "candidate" else 1)
            result.append({"pair": pair, "position": position, "role": role,
                "rows": [{"id": case, "token_ids": [3, 4, 151645], "visible_tokens": 2,
                    "finish_reason": "eos", "peak_memory_bytes": 2000,
                    "max_observed_active_plus_cache_bytes": 2500, "error": None,
                    "timing": {"e2e_ms": value, "ttft_ms": value * .2, "tpot_ms": value * .5}}
                    for case in protocol.PERFORMANCE_IDS]})
    return result


def test_positive_gain_has_no_effect_floor_and_two_distinct_protocols():
    result = protocol.decide_pairs(arms(.99999999))
    assert result["gain_passed"] and result["sign_test_one_sided_p"] == 1 / 64
    assert len(result["pairs"]) == 6
    assert result["protocol"]["schema"] != "enginetailor.realqa_pair.v2"
    assert not protocol.decide_pairs(arms(1))["gain_passed"]
    assert protocol.decide_pairs(arms(1))["calibration_passed"]


@pytest.mark.parametrize("failure", ["missing_arm", "order", "missing_case", "scope", "nan", "memory", "error", "visible", "tpot"])
def test_incomplete_or_invalid_pair_cannot_pass(failure):
    data = arms()
    row = data[0]["rows"][0]
    if failure == "missing_arm": data.pop()
    elif failure == "order": data[0]["role"] = "candidate"
    elif failure == "missing_case": data[0]["rows"].pop()
    elif failure == "scope": row["id"] = "easier-case"
    elif failure == "nan": row["timing"]["e2e_ms"] = float("nan")
    elif failure == "memory": row["peak_memory_bytes"] = protocol.LIMIT + 1
    elif failure == "error": row["error"] = "OOM"
    elif failure == "visible": row["visible_tokens"] = 0
    elif failure == "tpot": row["timing"]["tpot_ms"] = None
    with pytest.raises(ValueError):
        protocol.decide_pairs(data)


def test_positive_mean_without_six_positive_pairs_fails():
    data = arms(.99)
    for arm in data:
        if arm["pair"] == 5 and arm["role"] == "candidate":
            for row in arm["rows"]:
                row["timing"]["e2e_ms"] = 101
    result = protocol.decide_pairs(data)
    assert result["candidate_base_ratio"] < 1 and not result["gain_passed"]


@pytest.mark.parametrize("metric", ["e2e_ms", "ttft_ms", "tpot_ms"])
def test_case_and_phase_guards_are_three_percent(metric):
    data = arms(.99)
    for arm in data:
        if arm["role"] == "candidate":
            for row in arm["rows"][:2]:
                row["timing"][metric] = {"e2e_ms": 103.1, "ttft_ms": 20.62, "tpot_ms": 51.55}[metric]
    assert not protocol.decide_pairs(data)["guardrails_passed"]


def full_case_ids():
    seeds = json.loads((Path(__file__).parents[1] / "targets/text-agent-eval-v1/cases.json").read_text())["cases"]
    return [f"{case['id']}--{length}--{position}" for case in seeds
        for length in ("short", "2k", "8k", "32k") if length == "short" or case["long_context_eligible"]
        for position in (("natural",) if length == "short" else ("front", "middle", "end"))]


def numerical_rows():
    return [{"id": case, "token_ids": [1] * 100, "reference_token_ids": [1] * 100, "error": None}
            for case in protocol.round_case_ids(full_case_ids())]


def test_round32_is_prospective_balanced_and_keeps_manifest_order():
    from collections import Counter
    full = full_case_ids()
    selected = protocol.round_case_ids(full)
    assert len(full) == 212 and len(selected) == 32
    assert selected == [case for case in full if case in protocol.COHORT32]
    assert Counter(case.split("--")[0].rsplit("-", 1)[1] for case in selected) == {"zh": 16, "en": 16}
    assert Counter(case.split("--")[1] for case in selected) == {"short": 14, "2k": 6, "8k": 6, "32k": 6}
    assert len({case.split("--")[0] for case in selected}) == 32
    assert set(protocol.PERFORMANCE_IDS) <= set(selected)
    assert "aggregate-zh--2k--front" in selected
    assert "policy-en--32k--end" in selected
    for invalid in (full[:-1], full[:-1] + [full[0]],
                    [case.replace("policy-en--32k--end", "policy-en--32k--elsewhere") for case in full]):
        with pytest.raises(ValueError):
            protocol.round_case_ids(invalid)


def test_numerical_complete_scope_group98_and_corrupt_control():
    rows = numerical_rows()
    ids = [row["id"] for row in rows]
    assert len(ids) == 32
    assert protocol.numerical_decision(rows, ids)["passed"]
    assert protocol.numerical_decision(rows, ids, corrupt=True)["control_passed"]
    rows[0]["token_ids"] = [2] * 3 + [1] * 97
    result = protocol.numerical_decision(rows, ids)
    assert not result["cases"][0]["passed"] and result["passed"]
    for row in rows:
        if "--32k--" in row["id"]:
            row["token_ids"] = [2] * 3 + [1] * 97
    assert not protocol.numerical_decision(rows, ids)["passed"]
    with pytest.raises(ValueError):
        protocol.numerical_decision(rows[:-1], ids)
    with pytest.raises(ValueError):
        protocol.numerical_decision(rows[::-1], ids)


def test_semantic_pairs_select_fixed32_from_complete_public212():
    original = [{"id": case, "prompt_ids": [1, 2], "token_ids": [3], "text": "Full answer.",
                 "raw_text": "Full answer.", "finish_reason": "stop", "error": None}
                for case in full_case_ids()]
    candidate = copy.deepcopy([row for row in original if row["id"] in protocol.COHORT32])
    pairs = semantic.make_pairs(original, candidate)
    assert [pair["id"] for pair in pairs] == protocol.round_case_ids(full_case_ids())
    assert all(pair["identical"] for pair in pairs)
    for invalid_original, invalid_candidate in ((candidate, candidate), (original, original),
            (original, candidate[::-1]), (original, candidate[:-1])):
        with pytest.raises(ValueError):
            semantic.make_pairs(invalid_original, invalid_candidate)
    candidate[-1]["id"] = next(case for case in full_case_ids() if case not in protocol.COHORT32)
    with pytest.raises(ValueError):
        semantic.make_pairs(original, candidate)


def review_fixture():
    payload = {"token_ids": [1, 2], "text": "The original model's complete wrong answer.",
               "raw_text": "The original model's complete wrong answer.", "finish_reason": "stop",
               "scoring": {"status": "fail"}}
    pairs = [{"id": "case", "original": copy.deepcopy(payload), "candidate": copy.deepcopy(payload), "identical": True}]
    review = {"schema": semantic.SCHEMA, "policy": semantic.POLICY, "pairs_sha256": "pinned",
        "reviewer": {"kind": "agent", "name": "test reviewer", "method": "Read complete original and candidate answers."},
        "cases": [{"id": "case", "status": "identical", "complete_answers_read": True,
                   "reason": "The candidate preserves the original incorrect claim without introducing a change.",
                   "original_task_status": "failed", "candidate_task_status": "failed"}]}
    return pairs, review


def test_original_task_errors_are_not_optimization_regression():
    pairs, review = review_fixture()
    semantic.validate_review(review, pairs, "pinned")


@pytest.mark.parametrize("failure", ["reviewer", "pending", "uncertain", "regression", "unread", "score", "pin", "missing"])
def test_full_answer_review_never_autopasses(failure):
    pairs, review = review_fixture()
    if failure == "reviewer": review["reviewer"]["name"] = ""
    elif failure in {"pending", "uncertain", "regression"}: review["cases"][0]["status"] = failure
    elif failure == "unread": review["cases"][0]["complete_answers_read"] = False
    elif failure == "score": review["cases"][0]["candidate_task_status"] = "passed"
    elif failure == "pin": review["pairs_sha256"] = "different"
    elif failure == "missing": review["cases"] = []
    with pytest.raises(ValueError):
        semantic.validate_review(review, pairs, "pinned")


def test_changed_outputs_need_excerpts_and_equivalence_reason():
    pairs, review = review_fixture()
    pairs[0]["candidate"]["text"] = "A differently phrased but unchanged claim."
    pairs[0]["identical"] = False
    review["cases"][0]["status"] = "equivalent"
    with pytest.raises(ValueError):
        semantic.validate_review(review, pairs, "pinned")
    row = review["cases"][0]
    row.update(original_excerpt=pairs[0]["original"]["text"], candidate_excerpt=pairs[0]["candidate"]["text"],
               introduced_change="The words differ but the same mistaken assertion is preserved.")
    semantic.validate_review(review, pairs, "pinned")


def test_registry_requires_explicit_mode_and_separate_semantic_authority():
    registered = capability(protocol.GATE_MODULE)
    assert registered.trusted_entry and registered.semantic_module.endswith("gate_semantic_agent_text")
    validate_invocation(protocol.GATE_MODULE, ["python", "-m", protocol.GATE_MODULE, "--mode=gain"],
                        precision="bf16", fp8_baseline_attr="")
    for suffix in ([], ["--mode=calibrate", "--measure-only"], ["--mode=gain", "--negative-control"]):
        with pytest.raises(ValueError):
            validate_invocation(protocol.GATE_MODULE, ["python", "-m", protocol.GATE_MODULE, *suffix],
                                precision="bf16", fp8_baseline_attr="")


def test_new_protocol_is_exposed_without_claiming_realqa():
    from orchestrate.campaign.experiment_protocol import protocol_for
    result = protocol_for({"acceptance": {"gate_module": protocol.GATE_MODULE}})
    assert result["id"] == "enginetailor.text_agent_pair.v2"
    assert result["metric_name"] == protocol.METRIC


def test_source_guard_protects_collector_protocol_and_suite():
    from orchestrate.change_policy import is_whole_file_protected
    for name in ("agent_text_eval.py", "agent_text_protocol.py", "gate_agent_text.py", "gate_semantic_agent_text.py"):
        assert is_whole_file_protected("enginetailor/models/mlx/" + name)
    assert is_whole_file_protected("targets/text-agent-eval-v1/cases.json")


def test_output_join_rejects_changed_measured_answers():
    row = {"id": "case", "token_ids": [1], "text": "answer", "raw_text": "answer", "finish_reason": "stop"}
    gate.join_outputs([row], [row])
    with pytest.raises(ValueError):
        gate.join_outputs([{**row, "text": "different"}], [row])


def memory_row():
    return {"runtime_preparation_memory": {"active_bytes": 1800, "cache_bytes": 900, "peak_bytes": 3000},
            "memory": {"before": {"active_bytes": 1500, "cache_bytes": 500, "peak_bytes": 2000},
                       "after": {"active_bytes": 1779564672, "cache_bytes": 9371964348, "peak_bytes": 7041889776}}}


def memory_snapshot(row, phase):
    return row["runtime_preparation_memory"] if phase == "preparation" else row["memory"][phase]


def test_resource_report_separates_active_peak_from_observed_active_plus_cache():
    observed = gate.memory_observations(memory_row())
    assert observed == {"peak_memory_bytes": 7041889776,
                        "max_observed_active_plus_cache_bytes": 11151529020,
                        "full_lifetime_reserved_peak_bytes": None}


@pytest.mark.parametrize("phase", ["preparation", "before", "after"])
@pytest.mark.parametrize("field", ["active_bytes", "cache_bytes", "peak_bytes"])
@pytest.mark.parametrize("value", [None, True, -1, 1.5, float("nan")])
def test_every_memory_snapshot_requires_nonnegative_integer_counters(phase, field, value):
    row = memory_row()
    memory_snapshot(row, phase)[field] = value
    with pytest.raises(ValueError, match="nonnegative integer"):
        gate.memory_observations(row)


@pytest.mark.parametrize("phase", ["preparation", "before", "after"])
def test_observed_active_plus_cache_limit_applies_to_each_snapshot(phase):
    row = memory_row()
    memory_snapshot(row, phase).update(active_bytes=1, cache_bytes=protocol.LIMIT, peak_bytes=100)
    with pytest.raises(ValueError, match="observed active\\+cache"):
        gate.memory_observations(row)


@pytest.mark.parametrize("phase", ["preparation", "before", "after"])
def test_original_active_peak_limit_still_applies(phase):
    row = memory_row()
    memory_snapshot(row, phase).update(active_bytes=1, cache_bytes=1, peak_bytes=protocol.LIMIT + 1)
    with pytest.raises(ValueError, match="active allocator peak"):
        gate.memory_observations(row)


def test_never_adds_active_peak_to_cache_from_a_different_time():
    row = memory_row()
    row["runtime_preparation_memory"] = {"active_bytes": protocol.LIMIT - 1, "cache_bytes": 0, "peak_bytes": protocol.LIMIT - 1}
    row["memory"]["after"] = {"active_bytes": 1, "cache_bytes": protocol.LIMIT - 1, "peak_bytes": 1}
    observed = gate.memory_observations(row)
    assert observed["peak_memory_bytes"] == protocol.LIMIT - 1
    assert observed["max_observed_active_plus_cache_bytes"] == protocol.LIMIT
    assert observed["full_lifetime_reserved_peak_bytes"] is None


def test_pair_decision_preserves_resource_names_and_rejects_missing_or_excessive_observed_total():
    result = protocol.decide_pairs(arms())
    assert result["peak_memory_bytes"] == 2000
    assert result["max_observed_active_plus_cache_bytes"] == 2500
    assert result["full_lifetime_reserved_peak_bytes"] is None
    for value in (None, True, -1, protocol.LIMIT + 1):
        data = arms()
        data[0]["rows"][0]["max_observed_active_plus_cache_bytes"] = value
        with pytest.raises(ValueError):
            protocol.decide_pairs(data)


def test_failed_or_incomplete_confirmation_forbids_favorable_redraw(tmp_path):
    previous = tmp_path / "confirm-1"
    previous.mkdir()
    with pytest.raises(ValueError, match="redraw forbidden"):
        gate.confirmations(tmp_path)
    (previous / "result.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="redraw forbidden"):
        gate.confirmations(tmp_path)
    (previous / "result.json").write_text(json.dumps({"passed": True}))
    assert gate.confirmations(tmp_path) == [previous]


def text_task(tmp_path, *, strategy=None, original_ids=None, numerical_ids=None,
              original_selection="public", completed=True):
    from test_task_contract import V2_TASK
    task = V2_TASK.replace("source_change_paths: \"enginetailor/ops/attention.py,tests/test_attention.py\"",
                          "source_change_paths: enginetailor/models/mlx/m4/engine.py")
    task = task.replace("primary_metric: aggregate_throughput_tok_s", "primary_metric: " + protocol.METRIC)
    task = task.replace("metric_direction: higher", "metric_direction: lower").replace("benchmark_repeats: 5", "benchmark_repeats: 6")
    task = task.replace("gate_module: enginetailor.models.qwen3.gate", "gate_module: " + protocol.GATE_MODULE)
    task = task.replace('gate_command: "python -m enginetailor.models.qwen3.gate 128"',
                        'gate_command: "python -m ' + protocol.GATE_MODULE + ' --mode=gain"')
    fields = ["lifecycle_policy_version: 1", "target_id: " + protocol.TARGET_ID]
    materialized_sha = None
    for name in ("manifest", "reference", "numerical"):
        relative = f"campaigns/test/{name}" + (".json" if name == "manifest" else "")
        path = tmp_path / relative
        bound = path if name == "manifest" else path / "receipt.json"
        bound.parent.mkdir(parents=True, exist_ok=True)
        if name == "manifest":
            bound.write_text(json.dumps({"rows": [{"id": case} for case in full_case_ids()]}))
            materialized_sha = hashlib.sha256(bound.read_bytes()).hexdigest()
        else:
            binding = {"case_ids": (original_ids if original_ids is not None else full_case_ids()) if name == "reference"
                       else (numerical_ids if numerical_ids is not None else protocol.round_case_ids(full_case_ids())),
                       "role": "behavioral_reference" if name == "reference" else "numerical_reference",
                       "selection": original_selection if name == "reference" else "pytorch_mps",
                       "materialized": {"manifest.json": materialized_sha},
                       "oracle_prefill": strategy or {"strategy": "full_prompt", "chunk_size": None}}
            manifest = path / "manifest.json"
            manifest.write_text(json.dumps({"binding": binding}))
            bound.write_text(json.dumps({"status": "completed" if completed else "incomplete",
                "artifacts": {"manifest.json": hashlib.sha256(manifest.read_bytes()).hexdigest()}}))
        suffix = "_sha256" if name == "manifest" else "_receipt_sha256"
        fields += [f"text_agent_{name}_path: {relative}", f"text_agent_{name}{suffix}: {hashlib.sha256(bound.read_bytes()).hexdigest()}"]
    task = task.replace("precision: bf16", "precision: bf16\n" + "\n".join(fields))
    target = tmp_path / "task.md"
    target.write_text(task)
    return target


def test_task_compiles_separate_frozen_corpora_and_fixed_protocol(tmp_path):
    path = text_task(tmp_path)
    result = compile_task_contract(path, strict=True, repo_root=tmp_path)
    pins = result["acceptance"]["text_agent"]
    assert pins["protocol_sha256"] == protocol.canonical_hash(protocol.PROTOCOL)
    assert pins["reference"]["path"] != pins["numerical"]["path"]
    assert pins["round_case_ids"] == protocol.round_case_ids(full_case_ids())
    (tmp_path / pins["reference"]["path"] / "receipt.json").write_text("changed")
    with pytest.raises(TaskContractError):
        compile_task_contract(path, strict=True, repo_root=tmp_path)


@pytest.mark.parametrize("failure", ["original32", "numeric212", "numeric_order", "fusion_original", "incomplete", "unbound_manifest", "old_target"])
def test_task_cannot_dispatch_with_an_unapproved_reference_scope(tmp_path, failure):
    options = {}
    if failure == "original32": options["original_ids"] = protocol.round_case_ids(full_case_ids())
    elif failure == "numeric212": options["numerical_ids"] = full_case_ids()
    elif failure == "numeric_order": options["numerical_ids"] = protocol.round_case_ids(full_case_ids())[::-1]
    elif failure == "fusion_original": options["original_selection"] = "fusion"
    elif failure == "incomplete": options["completed"] = False
    path = text_task(tmp_path, **options)
    if failure == "unbound_manifest":
        (tmp_path / "campaigns/test/numerical/manifest.json").write_text("{}")
    elif failure == "old_target":
        path.write_text(path.read_text().replace(protocol.TARGET_ID, "qwen3-06b-m4-bf16-text-agent-v1"))
    with pytest.raises(TaskContractError):
        compile_task_contract(path, strict=True, repo_root=tmp_path)


def test_chunked_reference_cannot_dispatch_without_review_pin(tmp_path):
    path = text_task(tmp_path, strategy={"strategy": "fixed_chunks", "chunk_size": 512})
    with pytest.raises(TaskContractError, match="requires a pinned oracle review"):
        compile_task_contract(path, strict=True, repo_root=tmp_path)


def test_candidate_cannot_select_readonly_gate_mode(tmp_path):
    path = text_task(tmp_path)
    path.write_text(path.read_text().replace("--mode=gain", "--mode=qualify"))
    with pytest.raises(TaskContractError, match="requires explicit gain"):
        compile_task_contract(path, strict=True, repo_root=tmp_path)


def test_draw_runs_only_fixed_perf8_and_roundtrips_all_twelve_arms(tmp_path, monkeypatch):
    from enginetailor.models.mlx import agent_text_eval as runner
    base, candidate = "a" * 40, "b" * 40
    reference_path = tmp_path / "reference"
    materialized = {"binding": {"manifest.json": "pinned"}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    paths = {"manifest": manifest, "reference": reference_path}
    snapshot = {"manifest_sha256": "weights"}
    stored, calls = {}, []
    environment = {"mlx_device": {"device_name": "Apple M4", "memory_size": protocol.LIMIT},
                   "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}}
    monkeypatch.setattr(gate, "source_pair", lambda *_: (base, candidate))
    monkeypatch.setattr(gate, "baseline_worktree", lambda *_: contextlib.nullcontext(tmp_path / "base"))
    def collect(tree, source, output, *_args, ids, warmup):
        assert list(ids) == list(protocol.PERFORMANCE_IDS) and warmup is True
        output = Path(output)
        output.mkdir(parents=True)
        (output / "receipt.json").write_text("{}")
        rows = arms(.999)[len(calls)]["rows"]
        for row in rows:
            row["finish_reason"] = "stop"
            row["memory"] = {"before": {"active_bytes": 1500, "cache_bytes": 500, "peak_bytes": 2000},
                             "after": {"active_bytes": 1200, "cache_bytes": 1300, "peak_bytes": 2000}}
            row["runtime_preparation_memory"] = {"active_bytes": 1800, "cache_bytes": 900, "peak_bytes": 3000}
            row["timing"]["non_eos_output_tokens"] = row["visible_tokens"]
            row["raw_text"] = row["text"] = "full answer"
            target = output / runner._case_filename(row["id"], "warmup")
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps({"row": row}))
        binding = {"source": {"commit": source, "runtime_bindings": {"source": source}},
            "role": "candidate", "selection": "fusion", "materialized": materialized["binding"],
            "case_ids": list(ids), "warmup": True, "collector_sha256": gate.sha256(Path(runner.__file__)),
            "reference_receipt_sha256": None, "environment": environment, "snapshot": snapshot, "versions": {}}
        binding["oracle_sha256"] = {name: gate.sha256(gate.CONTROL_ROOT / name) for name in
            ("enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py")}
        data = {"manifest": {"binding": binding}, "receipt": {"status": "completed"}, "rows": rows}
        stored[str(output)] = data
        calls.append(source)
        return data
    monkeypatch.setattr(gate, "collect_child", collect)
    monkeypatch.setattr(runner, "load_collection", lambda p: {"manifest": {"binding": {"snapshot": snapshot}}}
                        if Path(p) == reference_path else copy.deepcopy(stored[str(p)]))
    result = gate.run_draw(tmp_path, "gain", tmp_path / "draw", tmp_path, paths, materialized)
    reread, collections = gate.load_draw(tmp_path / "draw", tmp_path, "gain", materialized)
    assert result == reread and result["gain_passed"]
    assert len(calls) == len(collections) == 12
    assert calls == [base if letter == "A" else candidate for pair in protocol.PAIRS for letter in pair]
    with pytest.raises(FileExistsError):
        gate.run_draw(tmp_path, "gain", tmp_path / "draw", tmp_path, paths, materialized)


def test_independent_capture_binds_nested_originals_and_both_reference_roles(tmp_path):
    from orchestrate.campaign.verification_evidence import text_agent_inputs
    pins = {}
    for name in ("reference", "numerical"):
        root = tmp_path / "campaigns" / name
        (root / "cases").mkdir(parents=True)
        for path in (root / "receipt.json", root / "manifest.json", root / "cases/full-output.json"):
            path.write_text("{}")
        pins[name] = {"path": str(root.relative_to(tmp_path))}
    directory = tmp_path / "campaigns/materialized"
    directory.mkdir()
    for name in ("manifest.json", "requests.jsonl", "answer-key.json"):
        (directory / name).write_text("{}")
    pins["manifest"] = {"path": "campaigns/materialized/manifest.json"}
    paths = text_agent_inputs(tmp_path, {"acceptance": {"text_agent": pins}})
    assert len(paths) == 9
    assert {path.parent.parent.name for path in paths if path.name == "full-output.json"} == {"reference", "numerical"}
    pins["reference"]["path"] = "../outside"
    with pytest.raises(ValueError):
        text_agent_inputs(tmp_path, {"acceptance": {"text_agent": pins}})

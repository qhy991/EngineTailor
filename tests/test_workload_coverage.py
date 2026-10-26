"""Declared coverage is a dispatch prerequisite, not a performance verdict."""

import copy
import hashlib
import json
from unittest import mock

import pytest

from orchestrate.campaign import cli, dispatch, promotion, state
from orchestrate.task_contract import TaskContractError, compile_task_contract, main, verify_compiled_contract
from orchestrate.workload_coverage import STANDARD_INPUT_LENGTHS, WorkloadCoverageError, compile_workload_coverage
from tests.test_task_contract import V1_TASK, V2_TASK


def coverage():
    cases = []
    for index, length in enumerate(STANDARD_INPUT_LENGTHS):
        cases.append({
            "id": f"context-{length}", "role": "primary" if index < 2 else "guard",
            "weight": 0.5 if index < 2 else 0,
            "input_tokens": length, "output_tokens": 128, "max_context_tokens": 65536,
            "input_suite": f"targets/sample/frozen.json#context-{length}",
            "correctness_protocol": "registered gate and complete frozen-answer semantic review",
            "regression_rule": "paired per-case request latency ratio <= 1.02 with declared noise protocol",
            "batch": 1, "concurrency": 1, "cache_state": "cold KV, warm kernels",
        })
    return {
        "kind": "text", "scope": "single-user text generation within 64k capacity",
        "production_source": "targets/sample/request-distribution.json",
        "metrics": {key: {"protocol": f"paired {key} measurement at each case"}
                    for key in ("prefill", "ttft", "tpot", "request_latency", "peak_memory")},
        "cases": cases, "supported_input_lengths": list(STANDARD_INPUT_LENGTHS), "excluded_lengths": [],
    }


def front_matter(matrix=None, **fields):
    return {"workload_coverage_policy_version": "1", "workload_coverage": json.dumps(coverage() if matrix is None else matrix),
            "integration_policy": "automated", **fields}


def task_file(tmp_path, body=V2_TASK, fields=None):
    gate = tmp_path / "enginetailor/models/qwen3/gate.py"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text("")
    task = tmp_path / "TASK.md"
    if fields:
        body = body.replace("---\n", "---\n" + "".join(f"{key}: '{value}'\n" for key, value in fields.items()) , 1)
    task.write_text(body)
    return task


def test_complete_matrix_keeps_unchanged_guards_and_derives_qualification_scope():
    matrix = coverage()
    result = compile_workload_coverage(front_matter(matrix), required=True)
    assert result["cases"] == matrix["cases"]
    assert result["evaluation_case_ids"] == result["qualification_case_ids"] == [case["id"] for case in matrix["cases"]]


def test_single_case_scope_has_explicit_exclusions_and_custom_length():
    matrix = coverage()
    matrix["cases"] = [dict(matrix["cases"][0], input_tokens=512, weight=1)]
    matrix["scope"] = "512-input 128-output rehearsal only"
    matrix["supported_input_lengths"] = [512]
    matrix["excluded_lengths"] = [{"input_tokens": length, "reason": "outside fixed target request scope",
                                   "evidence": "targets/sample/reviewed-scope.md"} for length in STANDARD_INPUT_LENGTHS]
    assert compile_workload_coverage(front_matter(matrix))["supported_input_lengths"] == [512]


@pytest.mark.parametrize("mutation", [
    lambda m: m["cases"].append(copy.deepcopy(m["cases"][0])),
    lambda m: m["cases"].clear(),
    lambda m: m["supported_input_lengths"].pop(),
    lambda m: m["supported_input_lengths"].append(1024),
    lambda m: (m["cases"].pop(), m["supported_input_lengths"].pop()),
    lambda m: m["excluded_lengths"].append({"input_tokens": 1024, "reason": "excluded", "evidence": "scope.md"}),
    lambda m: m["cases"][0].update(weight=0.6),
    lambda m: m["cases"][0].update(weight=float("nan")),
    lambda m: m["cases"][0].update(weight=float("inf")),
    lambda m: m["cases"][0].update(weight=True),
    lambda m: m["cases"][0].update(weight=-1),
    lambda m: m["cases"][2].update(weight=0.1),
    lambda m: m["cases"][0].update(max_context_tokens=1024),
    lambda m: m["cases"][0].update(batch=True),
    lambda m: m["cases"][0].update(output_tokens=-1),
    lambda m: m["cases"][0].update(input_suite=""),
    lambda m: m["metrics"].pop("tpot"),
    lambda m: m["metrics"]["tpot"].update(not_applicable="prefill only"),
    lambda m: m.update(production_soruce="misspelled field"),
    lambda m: m.update(kind=[]),
    lambda m: m.update(evaluation_case_ids=["unknown"]),
    lambda m: m.update(evaluation_case_ids=[]),
])
def test_invalid_matrix_fails_closed(mutation):
    matrix = coverage()
    mutation(matrix)
    with pytest.raises(WorkloadCoverageError):
        compile_workload_coverage(front_matter(matrix))


@pytest.mark.parametrize("fields", [
    {}, {"workload_coverage_policy_version": "1"}, {"workload_coverage": "{}"},
    {"workload_coverage_policy_version": "true", "workload_coverage": "{}"},
    {"workload_coverage_policy_version": "2", "workload_coverage": "{}"},
    {"workload_coverage_policy_version": "1", "workload_coverage": "{broken}"},
    {"workload_coverage_policy_version": "1", "workload_coverage": '{"kind":"text","kind":"non_text"}'},
])
def test_missing_partial_or_malformed_policy_is_rejected(fields):
    with pytest.raises(WorkloadCoverageError):
        compile_workload_coverage(fields, required=True)


def test_screening_subset_is_archive_only_and_cannot_qualify():
    matrix = coverage()
    matrix["evaluation_case_ids"] = [matrix["cases"][0]["id"]]
    with pytest.raises(WorkloadCoverageError, match="screening only"):
        compile_workload_coverage(front_matter(matrix))
    screening = front_matter(matrix, integration_policy="archive_only", task_intent="exploration")
    result = compile_workload_coverage(screening)
    assert len(result["evaluation_case_ids"]) == 1 and len(result["qualification_case_ids"]) == 6
    for intent in ("final_qualification", "Final_Qualification"):
        with pytest.raises(WorkloadCoverageError, match="qualification requires every case"):
            compile_workload_coverage({**screening, "task_intent": intent})


def test_non_text_target_uses_actual_axes_and_explicit_metric_exemptions():
    matrix = coverage()
    matrix.update(kind="non_text", non_text_reason="image denoising has no token context", axes={"resolution": "input image dimensions"})
    del matrix["supported_input_lengths"], matrix["excluded_lengths"]
    case = matrix["cases"][0]
    for key in ("input_tokens", "output_tokens", "max_context_tokens"):
        del case[key]
    case.update(weight=1, shape={"resolution": "1024x1024"})
    matrix["cases"] = [case]
    matrix["metrics"]["tpot"] = {"not_applicable": "output is an image"}
    assert compile_workload_coverage(front_matter(matrix))["cases"][0]["shape"] == {"resolution": "1024x1024"}
    case["shape"] = {"tokens": 1024}
    with pytest.raises(WorkloadCoverageError, match="every declared non_text axis"):
        compile_workload_coverage(front_matter(matrix))


@pytest.mark.parametrize("body", [V1_TASK, V2_TASK])
def test_historical_compile_and_worker_recompute_preserve_shape(tmp_path, body):
    task = task_file(tmp_path, body)
    compiled = compile_task_contract(task, repo_root=tmp_path)
    assert "workload_coverage" not in compiled
    assert "workload_coverage_policy_version" not in compiled["policy"]
    stored = tmp_path / ".task-contract.json"
    stored.write_text(json.dumps(compiled))
    assert verify_compiled_contract(task, stored, repo_root=tmp_path) == compiled
    with pytest.raises(TaskContractError, match="workload coverage requires"):
        compile_task_contract(task, repo_root=tmp_path, require_workload_coverage=True)


def test_new_compiler_cli_and_worker_recompute_bind_matrix(tmp_path):
    task = task_file(tmp_path, fields=front_matter())
    compiled = tmp_path / ".task-contract.json"
    args = [str(task), "--strict", "--require-workload-coverage", "--repo-root", str(tmp_path), "--json-out", str(compiled)]
    assert main(args) == 0
    result = verify_compiled_contract(task, compiled, repo_root=tmp_path)
    assert result["policy"]["workload_coverage_policy_version"] == 1
    tampered = json.loads(compiled.read_text())
    tampered["workload_coverage"]["cases"][0]["weight"] = 0.9
    compiled.write_text(json.dumps(tampered))
    with pytest.raises(TaskContractError, match="stale or changed"):
        verify_compiled_contract(task, compiled, repo_root=tmp_path)


@pytest.mark.parametrize("body", [V1_TASK, V1_TASK.replace("task_contract_version: 1\n", "")])
@pytest.mark.parametrize("subset", [False, True])
def test_coverage_requires_enforced_integration_authority(tmp_path, body, subset):
    matrix = coverage()
    if subset:
        matrix["evaluation_case_ids"] = [matrix["cases"][0]["id"]]
    task = task_file(tmp_path, body, fields=front_matter(matrix, integration_policy="archive_only"))
    with pytest.raises(TaskContractError, match="workload coverage requires task_contract_version >= 2"):
        compile_task_contract(task, repo_root=tmp_path)


def test_historical_campaign_load_does_not_upgrade_or_rewrite_state(tmp_path, monkeypatch):
    campaign = state.CampaignState("historical")
    old = campaign.to_dict()
    assert "workload_coverage_policy_version" not in old
    saved = tmp_path / "state.json"
    saved.write_text(json.dumps(old))
    before = saved.read_bytes()
    monkeypatch.setattr(state, "state_path", lambda _: saved)
    restored = state.load("historical")
    assert restored.workload_coverage_policy_version == 0
    assert restored.to_dict() == old
    assert saved.read_bytes() == before
    for invalid in (True, "1", -1, 2):
        with pytest.raises(ValueError, match="workload_coverage_policy_version"):
            state.CampaignState.from_dict({**old, "workload_coverage_policy_version": invalid})


def test_campaign_init_requires_coverage_even_in_legacy_lifecycle(tmp_path, monkeypatch):
    objective, floor = tmp_path / "source-objective.md", tmp_path / "floor.md"
    objective.write_text("fixed target")
    floor.write_text("floor")
    monkeypatch.setattr(state, "exists", lambda _: False)
    monkeypatch.setattr(state, "campaign_dir", lambda _: tmp_path)
    monkeypatch.setattr(cli._direction_inventory, "sync", lambda _: {"total": 0, "snapshot_sha256": "a" * 64})
    with mock.patch.object(state, "save") as save:
        args = cli.build_parser().parse_args(["init", "--name", "new", "--objective", str(objective), "--floor", str(floor),
                                               "--lifecycle-policy", "legacy-main", "--ecosystem-policy", "optional"])
        assert cli.cmd_init(args) == 0
    campaign = save.call_args.args[0]
    assert campaign.workload_coverage_policy_version == campaign.to_dict()["workload_coverage_policy_version"] == 1
    assert state.CampaignState.from_dict(campaign.to_dict()).workload_coverage_policy_version == 1


def test_real_dispatch_validation_rejects_missing_coverage_before_worktree_or_gpu(tmp_path, monkeypatch):
    campaign = state.CampaignState("new-policy", workload_coverage_policy_version=1)
    source = task_file(tmp_path)
    monkeypatch.setattr(dispatch, "compose_task", lambda *args: source)
    with (mock.patch.object(dispatch, "_require_vendor_closure") as vendor,
          mock.patch.object(dispatch.gpu, "lease") as lease,
          mock.patch.object(dispatch, "worktree_path") as worktree):
        with pytest.raises(RuntimeError, match="workload coverage requires"):
            dispatch._prepare_dispatch_plan(campaign.name, campaign, "missing", task_src=source,
                gpu_prefer=None, worker="codex", model="model", effort="high", dispatch_base="a" * 40)
    vendor.assert_not_called()
    lease.assert_not_called()
    worktree.assert_not_called()


@pytest.mark.parametrize("subset", [False, True])
def test_promotion_checks_full_scope_from_pinned_dispatch_snapshot(tmp_path, subset):
    matrix = coverage()
    if subset:
        matrix["evaluation_case_ids"] = [matrix["cases"][0]["id"]]
    body = (V2_TASK.replace("change_class: candidate", "change_class: measurement")
            .replace('source_change_paths: "enginetailor/ops/attention.py,tests/test_attention.py"', 'source_change_paths: ""')
            .replace("integration_policy: automated", "integration_policy: archive_only"))
    task = task_file(tmp_path, body, fields=front_matter(matrix, integration_policy="archive_only"))
    compiled = compile_task_contract(task, strict=True, repo_root=tmp_path)
    snapshot = tmp_path / "contract-snapshot.json"
    snapshot.write_text(json.dumps(compiled))
    head = "a" * 40
    record = {
        "change_class": "measurement", "integration_policy": "archive_only",
        "base_commit": head, "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"}, "merge": {"archived": True, "action": "archive"},
        "task_material": {
            "task_snapshot": str(task), "task_sha256": compiled["source_sha256"],
            "contract_snapshot": str(snapshot),
            "contract_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
    }
    campaign = state.CampaignState("qualification", workload_coverage_policy_version=1)
    campaign.tasks["final"] = record
    if subset:
        with pytest.raises(promotion.PromotionError, match="screening subset"):
            promotion._qualification_task(campaign, "final", head, repo=tmp_path)
    else:
        assert promotion._qualification_task(campaign, "final", head, repo=tmp_path) is record
        snapshot.write_text(snapshot.read_text() + "\n")
        with pytest.raises(promotion.PromotionError, match="hash mismatch"):
            promotion._qualification_task(campaign, "final", head, repo=tmp_path)



def per_case_only(**aggregation):
    matrix = coverage()
    for case in matrix["cases"]:
        case["role"], case["weight"] = "guard", 0
    matrix["aggregation"] = {"kind": "per_case_only", "reason": "no production distribution is known",
                             "evidence": "targets/sample/OBJECTIVE.md", **aggregation}
    return matrix


def test_per_case_only_compiles_all_guard_cases_without_an_aggregate():
    result = compile_workload_coverage(front_matter(per_case_only()), required=True)
    assert result["aggregation"]["kind"] == "per_case_only"
    assert {case["role"] for case in result["cases"]} == {"guard"}
    assert result["qualification_case_ids"] == [case["id"] for case in result["cases"]]


def test_weighted_matrix_normalizes_without_an_aggregation_field():
    assert "aggregation" not in compile_workload_coverage(front_matter(coverage()), required=True)


@pytest.mark.parametrize("mutation", ["primary", "weight", "kind", "extra", "no_reason", "no_evidence"])
def test_per_case_only_fails_closed(mutation):
    matrix = per_case_only()
    if mutation == "primary":
        matrix["cases"][0]["role"], matrix["cases"][0]["weight"] = "primary", 1
    elif mutation == "weight":
        matrix["cases"][0]["weight"] = 0.5
    elif mutation == "kind":
        matrix["aggregation"]["kind"] = "weighted"
    elif mutation == "extra":
        matrix["aggregation"]["note"] = "x"
    elif mutation == "no_reason":
        matrix["aggregation"]["reason"] = " "
    else:
        del matrix["aggregation"]["evidence"]
    with pytest.raises(WorkloadCoverageError):
        compile_workload_coverage(front_matter(matrix), required=True)


def test_per_case_only_subset_stays_screening_only():
    matrix = per_case_only()
    matrix["evaluation_case_ids"] = [matrix["cases"][0]["id"]]
    with pytest.raises(WorkloadCoverageError, match="archive_only"):
        compile_workload_coverage(front_matter(matrix), required=True)
    assert compile_workload_coverage(front_matter(matrix, integration_policy="archive_only"),
                                     required=True)["evaluation_case_ids"] == [matrix["cases"][0]["id"]]

import json
from pathlib import Path
from unittest import mock

from orchestrate import reproduce_campaign as repro


CONFIG = Path(__file__).resolve().parents[1] / "targets/qwen3-06b-m4-bf16/optimization.json"


def test_explicit_agent_and_budget_arguments_reach_campaign():
    with mock.patch.object(repro, "run_campaign", return_value=0) as run:
        assert repro.main(["run", str(CONFIG), "--offline", "--detach",
                           "--agent", "codex", "--model", "gpt-6.1-sol", "--effort", "xhigh",
                           "--name", "ablation-a", "--max-tasks", "4", "--max-hours", "2",
                           "--semantic-review"]) == 0
    target = run.call_args.args[0]
    assert target.name == "ablation-a"
    assert target.budget == {"max_tasks": 4, "max_wall_hours": 2, "max_parallel_workers": 1}
    assert run.call_args.kwargs["model"] == "gpt-6.1-sol"
    assert run.call_args.kwargs["effort"] == "xhigh"
    assert run.call_args.kwargs["semantic_review"] is True
    assert run.call_args.kwargs["offline"] is True
    assert target.lock == str(Path.home() / ".cache/enginetailor/metal-measure.lock")


def test_shell_injection_and_unbounded_budget_are_rejected_before_launch():
    with mock.patch.object(repro, "run_campaign") as run:
        for extra in (["--model", "bad;touch /tmp/no"], ["--name", "../escape"],
                      ["--max-hours", "nan"], ["--max-tasks", "0"]):
            assert repro.main(["run", str(CONFIG), *extra]) == 1
        run.assert_not_called()


def test_review_environment_is_pinned_for_supervisor_not_stale_ambient():
    from orchestrate.campaign import supervisor
    keys = {"ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED", "ENGINETAILOR_SEMANTIC_BASELINE",
            "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "ENGINETAILOR_SEMANTIC_REFERENCE",
            "SDKROOT", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}
    assert keys <= supervisor._VERIFY_ENV_KEYS


def test_intake_exact_target_and_local_config_agree():
    from orchestrate.optimization_intake import load_intake
    target = repro.load_target(CONFIG)
    intake = load_intake(CONFIG.parent / "ecosystem/intake.json")
    raw = intake.to_dict()["target"]
    assert raw["model"] == target.repo_id
    assert raw["model_revision"] == target.revision
    assert raw["accelerator"] == target.device_name
    assert raw["workload"] == "chat-p512-o128-b1"
    assert raw["accelerator_count"] == target.budget["max_parallel_workers"] == 1

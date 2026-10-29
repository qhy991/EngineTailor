"""CPU-only generic feedback integrity checks, independent of model protocol modules."""
from __future__ import annotations

import pytest

from orchestrate.campaign import experiment_planning as planning
from test_campaign_experiment_planning import campaign, finish_task, plan_document, review_document


@pytest.mark.parametrize("mutation", ["changed", "missing", "symlink"])
def test_full_feedback_rechecks_evidence_without_relabeling_the_plan(campaign, mutation):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    planning.record_review(st, review_document(record, task), repo=repo)
    evidence = repo / "reports/profile.txt"
    if mutation == "changed":
        evidence.write_text("new evidence does not rewrite the historical forecast")
    else:
        evidence.unlink()
        if mutation == "symlink":
            evidence.symlink_to(repo / "missing-target")
    report = planning.feedback(st, repo=repo)
    row = report["records"][0]
    assert row["plan_binding"] == "current"
    assert row["evidence_binding"]["plan"]["status"] == "invalid"
    assert row["evidence_binding"]["review"]["status"] == "invalid"
    assert row["forecast_comparison"] is None
    assert row["independent_forecast_comparison"] is None
    assert len(report["errors"]) == 2

def test_orphan_review_evidence_is_still_checked(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    planning.record_review(st, review_document(record, task), repo=repo)
    (repo / f"campaigns/{st.name}/planning/plans/trial.json").unlink()
    (repo / "reports/profile.txt").unlink()
    st.tasks.clear()
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["status"] == "orphan_review"
    assert row["manager_interpretation"] is None
    assert row["evidence_binding"]["review"]["status"] == "invalid"

"""A worker that finalized without a handoff must not hold the slot to its deadline.

native-runtime-parity-a wrote ``finalization.json`` with ``handoff_passed: false``
at 13:02:17Z and held its slot until the dispatch-pinned deadline at 14:32:14Z --
90 minutes of an idle machine that the supervisor already had the evidence to end.
"""
import json
from pathlib import Path

import pytest

from orchestrate.campaign import state, supervisor


SLUG = "finalized-task"


def write_receipt(worktree: Path, slug: str, record: dict) -> None:
    directory = worktree / "runs" / slug / "humanize"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "finalization.json").write_text(json.dumps(record))


def task_for(worktree: Path, **extra) -> dict:
    return {"status": "running", "session": "worker-test", "gpu": 0, "gpus": [0],
            "worktree": str(worktree), **extra}


def test_helper_reads_the_workers_own_failed_handoff(tmp_path):
    write_receipt(tmp_path, SLUG, {"slug": SLUG, "handoff_passed": False,
                                   "handoff_reason": "recipes unassessed"})
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert ok
    assert "recipes unassessed" in reason


def test_helper_waits_for_a_worker_that_has_not_finalized(tmp_path):
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert not ok
    assert "not finalized" in reason


@pytest.mark.parametrize("record, expected", [
    ({"slug": SLUG, "handoff_passed": True}, "passed its handoff"),
    ({"slug": "someone-else", "handoff_passed": False}, "does not belong"),
    ({"handoff_passed": False}, "does not belong"),
    ({"slug": SLUG}, "passed its handoff"),
])
def test_helper_refuses_receipts_that_do_not_prove_a_failed_handoff(tmp_path, record, expected):
    write_receipt(tmp_path, SLUG, record)
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert not ok
    assert expected in reason


def test_helper_refuses_a_malformed_receipt(tmp_path):
    directory = tmp_path / "runs" / SLUG / "humanize"
    directory.mkdir(parents=True)
    (directory / "finalization.json").write_text("{not json")
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert not ok
    assert "cannot read" in reason


@pytest.mark.parametrize("slug", ["", "..", "a/b", "a b", "x" * 200])
def test_helper_refuses_an_unsafe_slug(tmp_path, slug):
    ok, _ = supervisor._worker_finalized_without_handoff(task_for(tmp_path), slug)
    assert not ok


def test_helper_refuses_a_task_without_a_worktree():
    ok, reason = supervisor._worker_finalized_without_handoff({}, SLUG)
    assert not ok
    assert "no worktree" in reason


def fixture_state(monkeypatch, st):
    monkeypatch.setattr(supervisor._state, "load", lambda _: st)
    monkeypatch.setattr(supervisor._state, "save", lambda _: None)
    monkeypatch.setattr(supervisor.coverage, "summarize",
                        lambda _: {"directions_unresolved": [], "memory_unresolved": []})
    monkeypatch.setattr(supervisor, "_check_stop_rules", lambda *args: None)
    def stop(task):
        # The real helper records this; a stub that does not would hide a bug.
        task["worker_stopped_utc"] = state.utcnow()
        return True, "stopped"
    monkeypatch.setattr(supervisor, "_stop_finished_worker_session", stop)
    monkeypatch.setattr(supervisor.gpu, "release_many", lambda *args, **kwargs: None)
    monkeypatch.setattr(supervisor.events, "append", lambda *args: None)
    monkeypatch.setattr(supervisor.notify, "notify_event", lambda *args: None)


def live_campaign(task: dict) -> state.CampaignState:
    st = state.CampaignState("finalized-release")
    st.created_utc = state.utcnow()
    st.budget["max_wall_hours"] = 18
    st.direction_policy_version = 1
    st.tasks[SLUG] = task
    return st


def test_tick_fails_the_task_instead_of_holding_the_slot(tmp_path, monkeypatch):
    write_receipt(tmp_path, SLUG, {
        "slug": SLUG, "handoff_passed": False,
        "handoff_reason": "RESULT front matter must declare recipe_outcomes for: recipe-a"})
    st = live_campaign(task_for(tmp_path, dispatched_utc=state.utcnow(),
                                worker_executor_deadline_utc="2030-01-01T00:00:00Z"))
    fixture_state(monkeypatch, st)
    emitted = supervisor._tick_locked(st.name, do_verify=False, do_merge=False)
    assert st.tasks[SLUG]["status"] == "failed"
    assert st.tasks[SLUG]["worker_stopped_utc"]
    summaries = [ev.get("summary", "") for ev in emitted]
    assert any("finalized without a passable handoff" in s for s in summaries)


def test_tick_still_waits_for_a_worker_that_has_not_finalized(tmp_path, monkeypatch):
    st = live_campaign(task_for(tmp_path, dispatched_utc=state.utcnow(),
                                worker_executor_deadline_utc="2030-01-01T00:00:00Z"))
    fixture_state(monkeypatch, st)
    supervisor._tick_locked(st.name, do_verify=False, do_merge=False)
    assert st.tasks[SLUG]["status"] == "running"
    assert st.tasks[SLUG]["waiting_reason"] == "waiting for RESULT.md"


def _launch(worktree: Path, slug: str, started_at: float) -> None:
    directory = worktree / "runs" / slug / "humanize"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "launch.json").write_text(json.dumps({"pid": 1, "started_at": started_at}))


def test_a_receipt_from_before_a_resume_is_stale(tmp_path):
    import os
    write_receipt(tmp_path, SLUG, {"slug": SLUG, "handoff_passed": False, "handoff_reason": "old run"})
    receipt = tmp_path / "runs" / SLUG / "humanize" / "finalization.json"
    os.utime(receipt, (1_000.0, 1_000.0))
    _launch(tmp_path, SLUG, 2_000.0)  # resumed after the old finalize
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert not ok and "predates the current worker launch" in reason


def test_a_receipt_written_after_the_current_launch_releases(tmp_path):
    import os
    _launch(tmp_path, SLUG, 1_000.0)
    write_receipt(tmp_path, SLUG, {"slug": SLUG, "handoff_passed": False, "handoff_reason": "this run"})
    os.utime(tmp_path / "runs" / SLUG / "humanize" / "finalization.json", (2_000.0, 2_000.0))
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert ok and "this run" in reason


def test_an_unreadable_launch_receipt_does_not_release(tmp_path):
    write_receipt(tmp_path, SLUG, {"slug": SLUG, "handoff_passed": False})
    (tmp_path / "runs" / SLUG / "humanize" / "launch.json").write_text("{broken")
    ok, reason = supervisor._worker_finalized_without_handoff(task_for(tmp_path), SLUG)
    assert not ok and "launch receipt" in reason

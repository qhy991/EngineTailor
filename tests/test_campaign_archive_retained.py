"""Evidence-only archive of retained failed tasks: no outcome, no direction change."""
from __future__ import annotations

import contextlib
import json
import subprocess
from pathlib import Path

import pytest

from orchestrate.campaign import cli, merge, state


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def lane(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "EXPERIENCE.md").write_text("# experience\n")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    _git(worktree, "init", "-q", "-b", "task/t")
    _git(worktree, "config", "user.email", "t@example.invalid")
    _git(worktree, "config", "user.name", "T")
    (worktree / "a.py").write_text("x = 1\n")
    _git(worktree, "add", "a.py")
    _git(worktree, "commit", "-qm", "base")
    base = _git(worktree, "rev-parse", "HEAD")
    for module in (state, merge, cli):
        monkeypatch.setattr(module, "REPO", root)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", root / "campaigns")
    monkeypatch.setattr(merge, "_merge_lock", contextlib.nullcontext)
    monkeypatch.setattr(merge, "_main_ready", lambda *a, **k: (True, "main is ready"))
    calls = []

    def fake_archive(slug, root=None, *, base_commit=None, candidate_commit=None):
        calls.append((slug, base_commit, candidate_commit))
        return True, "archived"

    monkeypatch.setattr(merge, "_archive", fake_archive)
    monkeypatch.setattr(merge, "_commit_provenance", lambda slug: (True, f"[main abc] archive: record campaign run {slug}"))
    st = state.CampaignState("lane")
    st.status = "running"
    st.counters.update(dispatched=3, stops=1, consecutive_stops=2, wins=1)
    st.tasks["timeout"] = {"status": "failed", "merge": None, "worktree": str(worktree),
                           "base_commit": base, "worker_stopped_utc": "2026-11-24T00:00:00Z"}
    state.save(st)
    return root, worktree, base, calls


def test_archives_a_never_pinned_timeout_without_counting(lane):
    root, worktree, base, calls = lane
    before = state.load("lane")
    out = merge.archive_retained("lane", "timeout", "worker_timeout; evidence salvaged")
    assert out["archived"] is True
    after = state.load("lane")
    task = after.tasks["timeout"]
    assert task["status"] == "archived"
    assert task["merge"]["archived"] is True and task["merge"]["evidence_only"] is True
    assert task["merge"]["archived_head"] == base
    assert after.counters == before.counters
    assert after.directions == before.directions
    assert "outcome_counted" not in task
    assert calls == [("timeout", base, base)]
    assert "campaign-archive **timeout** [evidence-only]" in (root / "EXPERIENCE.md").read_text()
    events = [json.loads(p.read_text()) for p in (root / "campaigns" / "lane" / "events").glob("*.json")]
    assert [e["type"] for e in events] == ["archived"]
    with pytest.raises(ValueError, match="failed, unarchived"):
        merge.archive_retained("lane", "timeout", "again")


def test_escalated_task_keeps_its_prior_decision_and_pin(lane):
    root, worktree, base, calls = lane
    st = state.load("lane")
    st.tasks["timeout"].update(merge={"action": "escalate", "reason": "WIN but guardrail regression flagged"},
                               candidate_commit=base)
    state.save(st)
    merge.archive_retained("lane", "timeout", "integrated through a confirmation task")
    task = state.load("lane").tasks["timeout"]
    assert task["merge"]["prior"]["action"] == "escalate"
    assert state.load("lane").counters["consecutive_stops"] == 2


@pytest.mark.parametrize("change,match", [
    ({"status": "archived"}, "failed, unarchived"),
    ({"merge": {"action": "merge", "archived": False}}, "merge action"),
    ({"worker_stopped_utc": None}, "worker shutdown"),
    ({"candidate_commit": "f" * 40}, "moved from its pinned"),
    ({"base_commit": None}, "base_commit"),
])
def test_refusals_leave_state_unchanged(lane, change, match):
    st = state.load("lane")
    st.tasks["timeout"].update(change)
    state.save(st)
    before = state.state_path("lane").read_bytes()
    with pytest.raises(ValueError, match=match):
        merge.archive_retained("lane", "timeout", "reason")
    assert state.state_path("lane").read_bytes() == before


def test_stop_early_refuses_a_null_merge_cleanly_then_accepts_after_archive(lane):
    root, worktree, base, calls = lane
    (root / "closure.md").write_text("closure\n")
    args = cli.build_parser().parse_args(["stop-early", "--name", "lane", "--reason", "done",
                                          "--evidence-path", "closure.md"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cli._notify, "notify_event", lambda *a, **k: None)
        assert cli.cmd_stop_early(args) == 1
        assert state.load("lane").status == "running"
        parsed = cli.build_parser().parse_args(["archive-retained", "--name", "lane", "--slug", "timeout",
                                                "--reason", "worker_timeout"])
        assert cli.cmd_archive_retained(parsed) == 0
        assert cli.cmd_stop_early(args) == 0
    stopped = state.load("lane")
    assert stopped.status == "stopped_incomplete"
    assert stopped.counters["consecutive_stops"] == 2

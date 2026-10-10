"""Regression contracts for the durable Codex Goal-mode control plane.

These tests intentionally avoid launching a real tmux/Codex session.  They
protect the launch invariants that prevent a campaign from degrading into a
stand-alone supervisor with no planning manager.
"""

from __future__ import annotations

from pathlib import Path
import datetime
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from orchestrate.codex_goal_state import goal_was_created


REPO = Path(__file__).resolve().parents[1]


class CampaignGoalLivenessTests(unittest.TestCase):
    def test_control_plane_shell_scripts_parse(self):
        for relative in (
            "orchestrate/spawn.sh",
            "orchestrate/campaign/manager_start.sh",
            "orchestrate/campaign/loop.sh",
            "orchestrate/campaign/loop_start.sh",
        ):
            with self.subTest(script=relative):
                check = subprocess.run(
                    ["bash", "-n", str(REPO / relative)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(check.returncode, 0, check.stderr)

    def test_durable_goal_check_requires_exact_fresh_record(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "goals_1.sqlite"
            connection = sqlite3.connect(database)
            connection.execute(
                """
                CREATE TABLE thread_goals (
                    thread_id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                )
                """
            )
            connection.executemany(
                "INSERT INTO thread_goals VALUES (?, ?, ?, ?)",
                [
                    ("old", "same task", "active", 99),
                    ("other", "other task", "active", 101),
                    ("fresh", "same task", "active", 102),
                ],
            )
            connection.commit()
            connection.close()

            self.assertTrue(
                goal_was_created(
                    database=database,
                    objective="same task",
                    created_after_ms=100,
                )
            )
            self.assertFalse(
                goal_was_created(
                    database=database,
                    objective="same task",
                    created_after_ms=103,
                )
            )
            self.assertFalse(
                goal_was_created(
                    database=database,
                    objective="missing task",
                    created_after_ms=0,
                )
            )

    def test_loop_requires_goal_mode_and_reconciles_replan(self):
        text = (REPO / "orchestrate/campaign/loop.sh").read_text()
        self.assertIn("ENGINETAILOR_REQUIRE_CODEX_GOAL=1", text)
        self.assertIn('bash "$REPO/orchestrate/campaign/manager_start.sh"', text)
        self.assertIn("failed to start manager", text)
        self.assertIn("manager exited during launch", text)
        self.assertIn("replan_required", text)
        self.assertIn("start_supervisor", text)
        self.assertIn("start_manager", text)
        self.assertIn("complete_with_skips", text)

    def test_expired_owner_window_keeps_supervisor_cleanup_without_manager_recovery(self):
        text = (REPO / "orchestrate/campaign/loop.sh").read_text()
        functions = text[text.index("campaign_status() {"):text.index("\nwhile true; do")]
        now = datetime.datetime.now(datetime.timezone.utc)
        stamp = lambda value: value.strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "campaign_state.json"
            for status, expired in (("running", True), ("replan_required", True),
                                    ("running", False), ("stopped_incomplete", True)):
                with self.subTest(status=status, expired=expired):
                    end = now + datetime.timedelta(hours=-1 if expired else 1)
                    state = {
                        "name": "test-deadline", "status": status,
                        "created_utc": stamp(now - datetime.timedelta(hours=2)),
                        "substrate_kind": "existing_target",
                        "budget": {"max_wall_hours": 12},
                        "original_window": {
                            "stage": "original", "start_utc": stamp(now - datetime.timedelta(hours=6)),
                            "deadline_utc": stamp(end),
                            "source_search_cutoff_utc": stamp(end - datetime.timedelta(hours=2)),
                        },
                    }
                    raw = json.dumps(state)
                    path.write_text(raw)
                    script = functions + '''
start_supervisor() { echo supervisor-cleanup; }
start_manager() { echo manager-start; }
reconcile_once
'''
                    result = subprocess.run(
                        ["bash", "-c", script], capture_output=True, text=True,
                        env={**os.environ, "REPO": str(REPO), "STATE": str(path),
                             "SUPERVISOR_PYTHON": sys.executable},
                    )
                    self.assertEqual(path.read_text(), raw)
                    if status == "stopped_incomplete":
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertNotIn("supervisor-cleanup", result.stdout)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("supervisor-cleanup", result.stdout)
                    self.assertEqual("manager-start" in result.stdout,
                                     status == "running" and not expired)

    def test_manager_goal_is_campaign_scoped_and_non_destructive_by_default(self):
        text = (REPO / "orchestrate/campaign/manager_start.sh").read_text()
        self.assertIn("The canonical operating contract is orchestrate/campaign/templates/MANAGER.md", text)
        self.assertIn("status --name $NAME --manager-json", text)
        self.assertIn("manager session already exists", text)
        self.assertIn("use --replace only for an intentional restart", text)
        self.assertIn("Codex /goal was not observed", text)
        self.assertIn("Pursuing goal", text)
        self.assertIn("codex_goal_state.py", text)
        self.assertNotIn(
            'ENGINETAILOR_MODEL_DIR:-/data/models/Qwen3-4B', text
        )
        self.assertIn('-e "ENGINETAILOR_MODEL_DIR=$MODEL_DIR"', text)
        self.assertIn('-e "ENGINETAILOR_MODEL_REPO=$MODEL_REPO"', text)
        self.assertIn('-e "ENGINETAILOR_CONDA_ENV=$CONDA_ENV"', text)
        self.assertIn('-e "CUDA_VISIBLE_DEVICES=$MANAGER_VISIBLE"', text)
        self.assertIn('if [ "$GPU_ALLOCATOR" = broker ]; then MANAGER_VISIBLE="-1"; fi', text)
        self.assertIn('"${SESSION_ENV[@]}"', text)
        self.assertNotIn("PROXY_EXPORT=", text)
        directive = next(
            line for line in text.splitlines() if line.startswith("DIRECTIVE=")
        )
        self.assertNotIn("`", directive)
        self.assertLess(len(directive), 700)

    def test_worker_launcher_keeps_target_artifacts_optional(self):
        text = (REPO / "orchestrate/spawn.sh").read_text()
        self.assertNotIn(
            'ENGINETAILOR_MODEL_DIR:-/data/models/Qwen3-4B', text
        )
        self.assertIn(
            "unset ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV", text
        )
        self.assertIn('SELECTED_CONDA_ENV="${CONDA_ENV:-sglang}"', text)

    def test_deadline_worker_goal_stays_short_and_directive_keeps_clock(self):
        text = (REPO / "orchestrate/spawn.sh").read_text()
        start = text.index('if [ -n "${ENGINETAILOR_TASK_DEADLINE_UTC:-}" ]; then')
        end = text.index('\nfi', start) + len('\nfi')
        clock_block = text[start:end]
        script = '''
SLUG=minicpm-prefill-last-position-head
GOAL_TEXT=historical-goal
DIRECTIVE=full-target-contract
'''
        for deadline in ("", "2026-10-05T10:33:40Z"):
            with self.subTest(deadline=deadline):
                check = subprocess.run(
                    ["bash", "-c", script + clock_block
                     + '\nprintf "%s\\n%s\\n" "$GOAL_TEXT" "$DIRECTIVE"'],
                    env={"ENGINETAILOR_TASK_DEADLINE_UTC": deadline},
                    capture_output=True, text=True, check=True,
                )
                goal, directive = check.stdout.splitlines()
                if deadline:
                    self.assertLess(len("/goal " + goal), 512)
                    self.assertIn("TASK.md", goal)
                    self.assertIn("worker_handoff", goal)
                    self.assertIn(deadline, goal)
                    self.assertIn("complete acceptance sets", goal)
                    self.assertTrue(directive.startswith("full-target-contract"))
                    self.assertIn(deadline, directive)
                    self.assertIn("supervisor-observed handoff", directive)
                    self.assertIn("Never extend this clock", directive)
                else:
                    self.assertEqual(goal, "historical-goal")
                    self.assertEqual(directive, "full-target-contract")

    def test_campaign_loop_honors_explicit_venv(self):
        loop = (REPO / "orchestrate/campaign/loop.sh").read_text()
        loop_start = (REPO / "orchestrate/campaign/loop_start.sh").read_text()
        self.assertIn('VENV="${ENGINETAILOR_VENV:-}"', loop)
        self.assertIn('SHELL_SETUP="source \'$VENV/bin/activate\'"', loop)
        self.assertIn(
            "unset ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV "
            "CUDA_VISIBLE_DEVICES",
            loop,
        )
        self.assertIn("ENGINETAILOR_MODEL_REPO", loop_start)

    def test_init_and_operator_docs_point_to_the_one_loop(self):
        cli = (REPO / "orchestrate/campaign/cli.py").read_text()
        readme = (REPO / "orchestrate/campaign/README.md").read_text()
        agents = (REPO / "AGENTS.md").read_text()
        self.assertIn("loop_start.sh {name}", cli)
        self.assertIn("start the one durable control-plane loop", readme)
        self.assertIn("Start every campaign with `python -m enginetailor campaign start", agents)


if __name__ == "__main__":
    unittest.main()

"""#561 第 128 轮：dispatch_restarter.sh 两个真缺陷的回归测试。

缺陷 1：`DSH_RESTARTER_DRY_RUN=1` 会写 state（把 armed 清 0、restarted 设为 now），
一次 dry-run 就把真实重启器解除武装。

缺陷 2：skip 判据 `find ~/.dsh/sessions -name '*.zstd' -mmin -20` 会把
`.../projects/engine-tailor/msa-orchestrator-*/session.v4.jsonl.zstd` 这种**项目会话**
算成活跃 worker；2026-11-19 02:31:07 它写过一次，于是 02:44:20 / 02:49:20 两个该重启的
tick 都 skip 了。判据现在只认 `msa-worker-*` 与 `--Users-*-EngineTailor-*` 工单会话。

每条用例自建临时 HOME（fake DB + fake sessions），**不碰真库、不碰真 dsh/tmux**。
"""
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "orchestrate" / "dispatch_restarter.sh"

PROJECT_STATE = "--Users-haiyan-mini-.dsh-state-multi-sa-projects-engine-tailor--"
ENGINETAILOR_WORKER = "--Users-haiyan-mini-src-EngineTailor-shell-channel-heal-9b5faaeba81c--"
ANE_WEAVE_WORKER = "--Users-haiyan-mini-src-ane-weave-hardware-lut-axis-380cb4a22ef1--"


@unittest.skipUnless(shutil.which("sqlite3"), "the restarter needs the sqlite3 CLI")
class RestarterRegressionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.state_dir = self.home / ".dsh/state/multi-sa/dispatch-restarter"
        self.state_dir.mkdir(parents=True)
        self.state = self.state_dir / "state"
        self.log = self.state_dir / "actions.log"
        self.db_dir = self.home / ".dsh/state/multi-sa/projects/engine-tailor"
        self.db_dir.mkdir(parents=True)
        self.sessions = self.home / ".dsh/sessions"
        self.sessions.mkdir(parents=True)
        self.now = int(time.time())
        self.make_db(rowid=538)

    def tearDown(self):
        self._tmp.cleanup()

    # ---- fixtures ---------------------------------------------------------
    def make_db(self, rowid: int) -> None:
        db = sqlite3.connect(self.db_dir / "orchestrator.sqlite")
        db.executescript(
            "CREATE TABLE trigger_thread (id TEXT, at TEXT);"
        )
        # The restarter only reads max(rowid); the at column keeps the fixture
        # same-shaped as the live table.
        db.execute(
            "insert into trigger_thread(rowid, id, at) values (?,?,?)",
            (rowid, "trig", "2026-11-18T18:23:05.000Z"),
        )
        db.commit()
        db.close()

    def write_state(self, rowid: int, changed_ago: int, armed: int = 1,
                    restarted_ago: int = 0) -> None:
        restarted = 0 if restarted_ago == 0 else self.now - restarted_ago
        self.state.write_text(
            f"{rowid} {self.now - changed_ago} {armed} {restarted}\n"
        )

    def session(self, project: str, session: str, minutes_ago: int) -> Path:
        path = self.sessions / project / session / "session.v4.jsonl.zstd"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        stamp = time.time() - minutes_ago * 60
        os.utime(path, (stamp, stamp))
        return path

    def run_tick(self, dry, now=None):
        env = dict(os.environ)
        env["HOME"] = str(self.home)
        env["DSH_RESTARTER_NOW"] = str(now if now is not None else int(time.time()))
        if dry:
            env["DSH_RESTARTER_DRY_RUN"] = "1"
        else:
            env.pop("DSH_RESTARTER_DRY_RUN", None)
        return subprocess.run(
            ["/bin/sh", str(SCRIPT)], env=env, capture_output=True, text=True
        )

    def actions(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    # ---- defect 1: dry-run must not mutate persistent state ----------------
    def test_dry_run_does_not_rewrite_state_of_a_would_restart(self):
        self.write_state(538, changed_ago=1260)
        self.session(PROJECT_STATE, "msa-orchestrator-0857", minutes_ago=5)
        before = self.state.read_bytes()

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(before, self.state.read_bytes())
        self.assertIn("action=would-restart", self.actions())

    def test_dry_run_does_not_arm_a_new_episode(self):
        self.write_state(537, changed_ago=3600, armed=0)
        before = self.state.read_bytes()

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(before, self.state.read_bytes())
        self.assertIn("armed=1 action=skip", self.actions())

    def test_dry_run_does_not_create_a_missing_state_file(self):
        self.assertFalse(self.state.exists())

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertFalse(self.state.exists())

    # ---- defect 2: project-state writes must not suppress a restart --------
    def test_incident_shape_project_session_does_not_suppress_restart(self):
        """2026-11-19 02:44:20 tick: project session 13m old, worker 21m old."""
        self.write_state(538, changed_ago=1260)
        self.session(PROJECT_STATE, "msa-orchestrator-0857", minutes_ago=13)
        self.session(ENGINETAILOR_WORKER, "msa-worker-9b5faa", minutes_ago=21)

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=would-restart", self.actions())

    def test_a_fresh_worker_session_still_suppresses_restart(self):
        self.write_state(538, changed_ago=1260)
        self.session(PROJECT_STATE, "msa-orchestrator-0857", minutes_ago=13)
        self.session(ENGINETAILOR_WORKER, "msa-worker-9b5faa", minutes_ago=5)

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=skip", self.actions())
        self.assertNotIn("would-restart", self.actions())

    def test_worker_sessions_outside_engine_tailor_still_count(self):
        """Restarting dsh also interrupts ane-weave workers, so they count too."""
        self.write_state(538, changed_ago=1260)
        self.session(ANE_WEAVE_WORKER, "msa-worker-380cb4", minutes_ago=5)

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=skip", self.actions())

    # ---- a real (non-dry-run) tick keeps the state machine semantics ------
    def test_real_tick_arms_without_restarting_when_rowid_changes(self):
        # A new rowid can never restart in the same tick: changed is set to now.
        self.write_state(537, changed_ago=3600, armed=0)
        before_log = len(self.actions())

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        rowid, changed, armed, restarted = self.state.read_text().split()
        self.assertEqual("538", rowid)
        self.assertEqual(1, int(armed))
        self.assertEqual(0, int(restarted))
        self.assertAlmostEqual(self.now, int(changed), delta=30)
        self.assertIn("armed=1 action=skip", self.actions()[before_log:])

    def test_real_tick_keeps_backoff_without_rewriting_armed(self):
        self.write_state(538, changed_ago=1260, armed=1, restarted_ago=300)

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        rowid, _changed, armed, restarted = self.state.read_text().split()
        self.assertEqual("538", rowid)
        self.assertEqual(1, int(armed))
        self.assertEqual(self.now - 300, int(restarted))
        self.assertIn("action=skip", self.actions())


if __name__ == "__main__":
    unittest.main()

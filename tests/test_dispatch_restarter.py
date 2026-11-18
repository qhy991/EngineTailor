"""#561/#565：dispatch_restarter.sh 的回归测试。

第 128 轮（#561）修两个真缺陷：
- `DSH_RESTARTER_DRY_RUN=1` 会写 state（把 armed 清 0、restarted 设为 now），一次 dry-run
  就把真实重启器解除武装。
- skip 判据 `find ~/.dsh/sessions -name '*.zstd' -mmin -20` 会把项目会话
  `.../projects/engine-tailor/msa-orchestrator-*/session.v4.jsonl.zstd` 算成活跃 worker。

第 130 轮（#565）把「通道是否真的停了」和「重启是否真的有效」落到 poller 自己的游标上：
- 只看 `trigger_thread.max(rowid)` 会把「GitHub 没有新事件（安静）」当成「poller 停了」，
  于是 19:54:22 那次重启其实发生在健康通道上。现在要求 `kv['github-since']` 也 20 分钟
  不前进；它每次成功轮询都会前进。
- 重启后 120s 内游标没前进 → 记 `restart-ineffective` 并重新武装（下个 tick 还能再试），
  不再把「进程起来了」当成成功。

每条用例自建临时 HOME（fake DB + fake sessions + stub tmux/pkill），**不碰真库、不碰真 dsh/tmux**。
"""
import datetime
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

STUB_TMUX = """#!/bin/sh
printf 'TMUX=%s %s\\n' "${TMUX:-<unset>}" "$*" >> "$TMUX_LOG"
if [ "$1" = new-session ] && [ "${STUB_FAIL:-0}" = 1 ]; then exit 1; fi
if [ "$1" = new-session ] && [ -n "${STUB_NEW_CURSOR:-}" ]; then
  sqlite3 "$STUB_DB" "update kv set value = '\\"' || '$STUB_NEW_CURSOR' || '\\"' where key = 'github-since'"
fi
exit 0
"""

STUB_PKILL = """#!/bin/sh
printf '%s\\n' "$*" >> "$PKILL_LOG"
exit 0
"""


def iso(epoch: int) -> str:
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.000Z"
    )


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
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.tmux = self.bin / "tmux"
        self.tmux.write_text(STUB_TMUX)
        self.tmux.chmod(0o755)
        (self.bin / "pkill").write_text(STUB_PKILL)
        (self.bin / "pkill").chmod(0o755)
        self.tmux_log = self.home / "tmux.log"
        self.pkill_log = self.home / "pkill.log"
        self.db = self.db_dir / "orchestrator.sqlite"
        self.make_db(rowid=538)

    def tearDown(self):
        self._tmp.cleanup()

    # ---- fixtures ---------------------------------------------------------
    def make_db(self, rowid: int, poll_age: int = 7200) -> None:
        db = sqlite3.connect(self.db)
        db.executescript(
            "CREATE TABLE trigger_thread (id TEXT, at TEXT);"
            "CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        )
        # The restarter reads max(rowid) and the GitHub poll cursor. A stale
        # default cursor keeps the older #561 expectations intact.
        db.execute(
            "insert into trigger_thread(rowid, id, at) values (?,?,?)",
            (rowid, "trig", "2026-11-18T18:23:05.000Z"),
        )
        db.execute(
            "insert into kv(key, value) values ('github-since', ?)",
            ('"%s"' % iso(self.now - poll_age),),
        )
        db.commit()
        db.close()

    def set_cursor(self, epoch: int) -> None:
        db = sqlite3.connect(self.db)
        db.execute("update kv set value=? where key='github-since'", ('"%s"' % iso(epoch),))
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

    def run_tick(self, dry, now=None, env_extra=None):
        env = dict(os.environ)
        env["HOME"] = str(self.home)
        env["PATH"] = f"{self.bin}:{env['PATH']}"
        env["DSH_RESTARTER_NOW"] = str(now if now is not None else int(time.time()))
        env["DSH_RESTARTER_TMUX"] = str(self.tmux)
        env["DSH_RESTARTER_VERIFY_WAIT"] = "0"
        env["TMUX_LOG"] = str(self.tmux_log)
        env["PKILL_LOG"] = str(self.pkill_log)
        env["STUB_DB"] = str(self.db)
        if dry:
            env["DSH_RESTARTER_DRY_RUN"] = "1"
        else:
            env.pop("DSH_RESTARTER_DRY_RUN", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["/bin/sh", str(SCRIPT)], env=env, capture_output=True, text=True
        )

    def actions(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def tmux_calls(self) -> str:
        return self.tmux_log.read_text() if self.tmux_log.exists() else ""

    # ---- defect 1: dry-run must not mutate persistent state ----------------
    def test_dry_run_does_not_rewrite_state_of_a_would_restart(self):
        self.write_state(538, changed_ago=1260)
        self.session(PROJECT_STATE, "msa-orchestrator-0857", minutes_ago=5)
        before = self.state.read_bytes()

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(before, self.state.read_bytes())
        self.assertIn("action=would-restart", self.actions())
        self.assertEqual("", self.tmux_calls())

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

    # ---- #565: quiet is not a stall; the poll cursor is the liveness proof --
    def test_quiet_but_polling_channel_is_not_restarted(self):
        """The 19:54:22Z restart fired on a healthy channel: rowid was quiet
        because GitHub had nothing new, and the poll cursor kept advancing."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 120)  # poller ran two minutes ago

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=skip", self.actions())
        self.assertNotIn("restart", self.actions())
        self.assertEqual("", self.tmux_calls())

    def test_poller_cursor_age_is_logged_every_tick(self):
        self.write_state(538, changed_ago=600)

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("poll_age=120m", self.actions())

    def test_stalled_poller_restarts_and_passes_when_cursor_advances(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1800)  # poller silent for 30 minutes

        result = self.run_tick(
            dry=False, env_extra={"STUB_NEW_CURSOR": iso(self.now + 30)}
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ok", self.actions())
        calls = self.tmux_calls()
        self.assertIn("new-session", calls)
        # The launch form is unchanged: the wrapper is what resolves both
        # projects' gh CLIs (ane-weave configures the bare name `gh-opencake`).
        self.assertIn("/Users/haiyan-mini/.local/bin/dsh --profile multi-sa", calls)
        rowid, _changed, armed, restarted = self.state.read_text().split()
        self.assertEqual(("538", "0"), (rowid, armed))
        self.assertAlmostEqual(self.now, int(restarted), delta=30)

    def test_exported_tmux_socket_is_not_overwritten_by_the_script(self):
        """#568: the restarter may itself run inside a tmux session, so TMUX is
        exported by tmux. The script used that name for the tmux binary; its
        assignment then replaced the client's socket with the binary path, so
        `new-session` failed with `error connecting to ... (Socket operation on
        non-socket)`, and `restart-failed` re-armed the episode."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1800)

        result = self.run_tick(
            dry=False,
            env_extra={
                "TMUX": "/tmp/restarter-sentinel.sock",
                "STUB_NEW_CURSOR": iso(self.now + 30),
            },
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ok", self.actions())
        self.assertIn(
            "TMUX=/tmp/restarter-sentinel.sock new-session", self.tmux_calls()
        )

    def test_restart_is_ineffective_when_cursor_stays_frozen(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1800)

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ineffective", self.actions())
        # A failed restart is not silently treated as success: it re-arms so a
        # later tick (after the 10-minute backoff) can try again.
        _rowid, _changed, armed, _restarted = self.state.read_text().split()
        self.assertEqual("1", armed)

    def test_failed_launch_is_recorded_and_rearms(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1800)

        result = self.run_tick(dry=False, env_extra={"STUB_FAIL": "1"})

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-failed", self.actions())
        _rowid, _changed, armed, _restarted = self.state.read_text().split()
        self.assertEqual("1", armed)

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

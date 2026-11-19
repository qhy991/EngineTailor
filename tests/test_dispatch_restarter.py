"""#561/#565/#579/#582：dispatch_restarter.sh 的回归测试。

第 128 轮（#561）修两个真缺陷：
- `DSH_RESTARTER_DRY_RUN=1` 会写 state（把 armed 清 0、restarted 设为 now），一次 dry-run
  就把真实重启器解除武装。
- skip 判据 `find ~/.dsh/sessions -name '*.zstd' -mmin -20` 会把项目会话
  `.../projects/engine-tailor/msa-orchestrator-*/session.v4.jsonl.zstd` 算成活跃 worker。

第 130 轮（#565）把「通道是否真的停了」和「重启是否真的有效」落到 poller 自己的游标上：
- 只看 `trigger_thread.max(rowid)` 会把「GitHub 没有新事件（安静）」当成「poller 停了」，
  于是 19:54:22 那次重启其实发生在健康通道上。现在要求 `kv['github-since']` 也 20 分钟
  不前进；它每次成功轮询都会前进。
- 重启后 120s 内游标没前进 → 记 `restart-ineffective`；不再把「进程起来了」当成成功。

第 134 轮（#579）去掉 `armed`，判据只剩 poller 游标（20 分钟不前进）+ 10 分钟退避 + kill switch：
- 旧的 `armed` 只在 rowid 变化时重新武装。通道安静（没有新 trigger）时一次重启后 `armed=0`
  就一直不再变，之后的停摆再久也不动作；今天 12:51:40Z 的游标冻结就是这个形状（state 里 armed=0）。
- `rowid` 静止与 worker 会话写入也不再是重启门槛：游标可读时 rowid 门是多余的，而且新 trigger
  会把重启再推迟 20 分钟；worker 在写也不证明 poller 活着（今天的窗口里 worker 写到 13:06Z，
  而游标 12:51:40–12:57:42Z 冻结）。
- 防循环只靠按时间的 600s 退避：每个 tick 5 分钟，所以最多每 10 分钟重试一次，不会每 5 分钟杀一次。

第 135 轮（#582）恢复 worker 会话门，阈值按 owner 复核后的 20 分钟保留：
- 完整 tick 分布里 12–15m 是常态；≥17m 的 tick 只出现在真停摆（20m×2 → `restart-ok`）或
  worker 在写的窗口（17m/18m/22m → `skip`）。owner 复核后决定保留 1200s。
- 但 11-18T22:09:27Z 的 22m 是健康通道（游标 22:10:27Z 前进），只有 worker 门挡住了它；
  所以 **worker 门是这条阈值的安全前提**：门失效且 20 分钟内没有 worker 写时，20m 会误杀
  健康通道（owner 明确接受这个残余风险，见 docs/DISPATCH-RESTARTER.md）。
- 门按文件 mtime（`-mmin 20`）、只看 worker 会话；命中记 `hold-worker`，不再静默 skip。

每条用例自建临时 HOME（fake DB + stub tmux/pkill），**不碰真库、不碰真 dsh/tmux**。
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

ENGINETAILOR_WORKER = "--Users-haiyan-mini-src-EngineTailor-shell-channel-heal-9b5faaeba81c--"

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


def ep(stamp: str) -> int:
    return int(
        datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        .replace(tzinfo=datetime.timezone.utc)
        .timestamp()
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

    def set_rowid(self, rowid: int) -> None:
        db = sqlite3.connect(self.db)
        db.execute("delete from trigger_thread")
        db.execute(
            "insert into trigger_thread(rowid, id, at) values (?,?,?)",
            (rowid, "trig", "2026-11-19T09:46:51.000Z"),
        )
        db.commit()
        db.close()

    def set_cursor(self, epoch: int) -> None:
        db = sqlite3.connect(self.db)
        db.execute("update kv set value=? where key='github-since'", ('"%s"' % iso(epoch),))
        db.commit()
        db.close()

    def write_state(self, rowid: int, changed_ago: int, restarted_ago: int = 0) -> None:
        restarted = 0 if restarted_ago == 0 else self.now - restarted_ago
        self.state.write_text(f"{rowid} {self.now - changed_ago} {restarted}\n")

    def write_legacy_state(self, rowid: int, changed_ago: int, armed: int,
                           restarted_ago: int = 0) -> None:
        """The pre-#579 state shape: rowid changed armed restarted."""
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
        # Keep the default-threshold tests independent of the caller's shell.
        env.pop("DSH_RESTARTER_STALE", None)
        env.pop("DSH_RESTARTER_WORKER_QUIET", None)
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

    # ---- dry-run stays read-only ------------------------------------------
    def test_dry_run_does_not_rewrite_state_of_a_would_restart(self):
        self.write_state(538, changed_ago=1260)
        before = self.state.read_bytes()

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(before, self.state.read_bytes())
        self.assertIn("action=would-restart", self.actions())
        self.assertEqual("", self.tmux_calls())

    def test_dry_run_does_not_create_a_missing_state_file(self):
        self.assertFalse(self.state.exists())

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertFalse(self.state.exists())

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

    def test_unreadable_cursor_does_not_restart(self):
        """Without a readable cursor the stall cannot be proved; do not restart
        blindly every backoff window."""
        self.write_state(538, changed_ago=1260)
        db = sqlite3.connect(self.db)
        db.execute("delete from kv where key='github-since'")
        db.commit()
        db.close()

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("poll_age=?m action=skip", self.actions())
        self.assertNotIn("restart", self.actions())
        self.assertEqual("", self.tmux_calls())

    def test_stalled_poller_restarts_and_passes_when_cursor_advances(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)  # poller silent for 25 minutes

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
        rowid, _changed, restarted = self.state.read_text().split()
        self.assertEqual("538", rowid)
        self.assertAlmostEqual(self.now, int(restarted), delta=30)
        self.assertNotIn("armed=", self.actions())

    def test_exported_tmux_socket_is_not_overwritten_by_the_script(self):
        """#568: the restarter may itself run inside a tmux session, so TMUX is
        exported by tmux. The script used that name for the tmux binary; its
        assignment then replaced the client's socket with the binary path, so
        `new-session` failed with `error connecting to ... (Socket operation on
        non-socket)`."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)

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

    # ---- #579: no armed; stale poll_age + 600s backoff are the whole gate --
    def test_armed_zero_episode_restarts_when_the_cursor_goes_stale(self):
        """The incident shape: rowid did not change, the legacy state had
        armed=0, and the cursor stopped advancing. The old gate skipped this
        forever; the poll cursor alone must trigger recovery."""
        self.set_rowid(562)
        self.write_legacy_state(562, changed_ago=7200, armed=0, restarted_ago=3600)
        self.set_cursor(self.now - 1500)

        result = self.run_tick(
            dry=False, env_extra={"STUB_NEW_CURSOR": iso(self.now + 30)}
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ok", self.actions())
        rowid, _changed, restarted = self.state.read_text().split()
        self.assertEqual("562", rowid)
        self.assertAlmostEqual(self.now, int(restarted), delta=30)

    def test_a_new_rowid_does_not_postpone_a_stalled_cursor(self):
        """A new trigger is not evidence that the poller is healthy: the cursor
        is. A rowid change no longer resets the 20-minute stall window."""
        self.write_state(537, changed_ago=3600)
        before = self.state.read_bytes()

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=would-restart", self.actions())
        self.assertEqual(before, self.state.read_bytes())

    def test_active_worker_session_holds_the_restart(self):
        """#582: killing a running worker costs tens of minutes of work; a worker
        session write inside the last 20 minutes holds the restart. The line is
        `hold-worker` so a real stall hidden behind a busy worker stays visible."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)
        self.session(ENGINETAILOR_WORKER, "msa-worker-9b5faa", minutes_ago=1)

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=hold-worker", self.actions())
        self.assertNotIn("restart", self.actions())
        self.assertEqual("", self.tmux_calls())
        # A hold is not a restart: the backoff clock is untouched.
        _rowid, _changed, restarted = self.state.read_text().split()
        self.assertEqual(0, int(restarted))

    def test_worker_write_older_than_twenty_minutes_does_not_hold(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)
        self.session(ENGINETAILOR_WORKER, "msa-worker-9b5faa", minutes_ago=21)

        result = self.run_tick(
            dry=False, env_extra={"STUB_NEW_CURSOR": iso(self.now + 30)}
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ok", self.actions())
        self.assertNotIn("hold-worker", self.actions())

    def test_project_session_is_not_a_worker_and_does_not_hold(self):
        """#561: the dsh main process writes the project session even while the
        dispatch channel is stalled; only worker sessions may hold a restart."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)
        self.session(
            "--Users-haiyan-mini-.dsh-state-multi-sa-projects-engine-tailor--",
            "msa-orchestrator-0857d8b61444efdbd41567cf7bcc092f",
            minutes_ago=1,
        )

        result = self.run_tick(
            dry=False, env_extra={"STUB_NEW_CURSOR": iso(self.now + 30)}
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-ok", self.actions())

    def test_worker_gate_saves_the_observed_healthy_twenty_two_minute_tick(self):
        """#582: the observed healthy tick 11-18T22:09:27Z had poll_age=22m and
        the cursor advanced a minute later (22:10:27Z). The worker gate is what
        kept it alive; with it restored the same shape is `hold-worker`."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1320)  # 22 minutes
        self.session(ENGINETAILOR_WORKER, "msa-worker-9b5faa", minutes_ago=1)

        result = self.run_tick(dry=False)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("poll_age=22m", self.actions())
        self.assertIn("action=hold-worker", self.actions())
        self.assertNotIn("restart", self.actions())
        self.assertEqual("", self.tmux_calls())

    def test_healthy_twenty_two_minute_gap_without_a_worker_write_restarts(self):
        """Owner-accepted residual risk: 20m is below a healthy 22m poller gap,
        so with no worker write inside 20 minutes the restarter cannot tell it
        from a stall. This test pins the accepted behaviour, not a desired one."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1320)  # 22 minutes, no worker sessions

        result = self.run_tick(dry=True)

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("poll_age=22m", self.actions())
        self.assertIn("action=would-restart", self.actions())

    def test_default_threshold_is_twenty_minutes(self):
        """The owner kept the 20-minute threshold after re-reading the full tick
        sequence. 1199s must skip; 1200s is the first restart tick."""
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1199)

        short = self.run_tick(dry=True)

        self.assertEqual(0, short.returncode, short.stderr)
        self.assertIn("action=skip", self.actions())
        self.assertNotIn("would-restart", self.actions())

        self.set_cursor(self.now - 1200)
        at_threshold = self.run_tick(dry=True)

        self.assertEqual(0, at_threshold.returncode, at_threshold.stderr)
        self.assertIn("action=would-restart", self.actions())

    def test_legacy_four_field_state_keeps_the_real_restarted_epoch(self):
        """Migration must read the 4th field as `restarted`, not the old 3rd
        `armed` (which would look like a fresh restart and defeat backoff)."""
        self.write_legacy_state(538, changed_ago=1260, armed=0, restarted_ago=300)
        self.set_cursor(self.now - 1500)

        first = self.run_tick(dry=True, now=self.now)

        self.assertEqual(0, first.returncode, first.stderr)
        self.assertIn("action=skip", self.actions())
        self.assertNotIn("would-restart", self.actions())

        second = self.run_tick(dry=True, now=self.now + 300)

        self.assertEqual(0, second.returncode, second.stderr)
        self.assertIn("action=would-restart", self.actions())

    def test_restart_is_ineffective_and_retries_only_after_ten_minutes(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)
        t0 = self.now

        first = self.run_tick(dry=False, now=t0)
        self.assertEqual(0, first.returncode, first.stderr)
        self.assertIn("action=restart-ineffective", self.actions())
        _rowid, _changed, restarted = self.state.read_text().split()
        self.assertEqual(t0, int(restarted))

        # The next 5-minute tick is inside the 600s backoff: no kill.
        at_next_tick = len(self.actions())
        backoff = self.run_tick(dry=False, now=t0 + 300)
        self.assertEqual(0, backoff.returncode, backoff.stderr)
        self.assertIn("action=skip", self.actions()[at_next_tick:])
        self.assertNotIn("restart", self.actions()[at_next_tick:])

        # 600s after the restart the poller is still frozen: retry once.
        at_retry = len(self.actions())
        retry = self.run_tick(dry=False, now=t0 + 600)
        self.assertEqual(0, retry.returncode, retry.stderr)
        self.assertIn("action=restart-ineffective", self.actions()[at_retry:])
        self.assertEqual(
            2, self.actions().count("action=restart-ineffective")
        )
        _rowid, _changed, restarted = self.state.read_text().split()
        self.assertEqual(t0 + 600, int(restarted))

    def test_failed_launch_is_recorded_and_backs_off(self):
        self.write_state(538, changed_ago=1260)
        self.set_cursor(self.now - 1500)

        result = self.run_tick(dry=False, env_extra={"STUB_FAIL": "1"})

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("action=restart-failed", self.actions())
        _rowid, _changed, restarted = self.state.read_text().split()
        self.assertAlmostEqual(self.now, int(restarted), delta=30)

    # ---- replay of the 2026-11-19 12:51:40Z freeze ------------------------
    def test_todays_cursor_freeze_replays_to_the_first_tick_after_twenty_minutes(self):
        """Counterfactual continuation of the real 12:51:40Z freeze: the owner's
        12:57:42Z manual restart is withheld, the cursor stays frozen, and no
        new trigger arrives (rowid stays 562). Ticks use the real phase from
        actions.log (12:53:58Z + 5 min). The first restart must be the first
        tick at/after freeze+1200s, and a still-frozen cursor must retry only
        600s later, not on the next 5-minute tick. No worker session is active,
        so the restored worker gate does not hold this one."""
        freeze = ep("2026-11-19T12:51:40Z")
        self.now = freeze
        self.set_rowid(562)
        self.set_cursor(freeze)
        self.write_legacy_state(562, changed_ago=7200, armed=0, restarted_ago=3600)
        ticks = [
            ep("2026-11-19T12:53:58Z"),
            ep("2026-11-19T12:58:58Z"),
            ep("2026-11-19T13:03:58Z"),
            ep("2026-11-19T13:08:58Z"),
            ep("2026-11-19T13:13:58Z"),
            ep("2026-11-19T13:18:58Z"),
            ep("2026-11-19T13:23:58Z"),
        ]
        seen = []
        for tick in ticks:
            before = len(self.actions())
            result = self.run_tick(dry=False, now=tick)
            self.assertEqual(0, result.returncode, result.stderr)
            seen.append(self.actions()[before:])

        restarts = [
            tick for tick, line in zip(ticks, seen) if "action=restart" in line
        ]
        self.assertEqual(
            [ep("2026-11-19T13:13:58Z"), ep("2026-11-19T13:23:58Z")], restarts
        )
        self.assertEqual(1338, restarts[0] - freeze)  # 22m18s >= 20m
        self.assertEqual(600, restarts[1] - restarts[0])  # 10-minute backoff
        # The 5-minute tick right after the first restart must not kill again.
        self.assertIn("action=skip", seen[5])
        self.assertNotIn("restart", seen[5])
        # No new trigger was needed: rowid never changed.
        self.assertEqual("562", self.state.read_text().split()[0])
        # The 20-minute floor is visible in the per-tick age log.
        self.assertIn("poll_age=2m", seen[0])
        self.assertIn("poll_age=17m", seen[3])
        self.assertIn("poll_age=22m", seen[4])
        self.assertEqual(3, len(self.state.read_text().split()))


if __name__ == "__main__":
    unittest.main()
